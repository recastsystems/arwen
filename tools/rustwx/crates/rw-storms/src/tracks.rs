//! Which updrafts of successive output times are the same storm, how a storm moves, and its smooth path.

use crate::fields::{Plane, interp, mean, median, percentile, slope};

/// m/s, no storm moves faster.
const SPEED_MAX: f64 = 40.0;
/// A storm's updraft, reflectivity and low-level rotation are the strongest within this distance of its middle.
pub const NEAR_KM: f64 = 6.0;

/// One rotating updraft at one time.
#[derive(Clone, Debug, Default)]
pub struct Point {
    /// What the place is valid at, seconds since 1970.
    pub t: f64,
    pub x: f64,
    pub y: f64,
    /// How far (km) the rotating updraft reaches from its middle.
    pub size: f64,
    /// Updraft helicity 2-5 km and 0-3 km, m2/s2 as a 3 km mean.
    pub uh25: f64,
    pub uh03: f64,
    /// The one its place was found with: what the linking compares.
    pub found: f64,
    pub w: f64,
    pub refl: f64,
    pub vort: f64,
    /// From the winds of the output time, 2-5 km: what turns as the storm does, and what turns the other way beside it.
    pub now: f64,
    pub now03: f64,
    pub other: f64,
    /// Its helicity is the maximum of every step since the last output, not that of the output time.
    pub maxima: bool,
    /// The 0-6 km mean wind there, m/s along the grid.
    pub wind: (f64, f64),
}

/// The strongest values since the last output, of steps far apart: whether a storm went from one place to the other.
pub struct Swath<'a> {
    pub uh25: &'a Plane,
    pub uh03: &'a Plane,
    pub w: &'a Plane,
}

/// (u, v) in cells per second over the last minutes of a track, None with too little to go on.
pub fn motion_of(points: &[Point], minutes: f64) -> Option<(f64, f64)> {
    let end = points.last()?.t;
    let recent: Vec<&Point> = points.iter().filter(|p| end - p.t <= minutes * 60.0).collect();
    if recent.len() < 2 || end - recent[0].t < 240.0 {
        return None;
    }
    let along = |of: fn(&Point) -> f64| slope(&recent.iter().map(|p| (p.t - end, of(p), 1.0)).collect::<Vec<_>>());
    Some((along(|p| p.x), along(|p| p.y)))
}

pub struct Linker {
    pub tracks: Vec<Vec<Point>>,
    live: Vec<usize>,
    before: Option<f64>,
    dx: f64,
    interval_s: f64,
    max_gap_s: f64,
}

struct Ahead {
    track: usize,
    x: f64,
    y: f64,
    reach: f64,
}

impl Linker {
    pub fn new(dx: f64, interval_s: f64, max_gap_s: f64) -> Self {
        Linker { tracks: Vec::new(), live: Vec::new(), before: None, dx, interval_s, max_gap_s }
    }

    /// How a storm moves that was just found: as the others near it, else with the mean wind around it.
    fn first_motion(&self, point: &Point) -> (f64, f64) {
        let near = |p: &Point| (p.t - point.t).abs() <= 3600.0 && (p.x - point.x).hypot(p.y - point.y) * self.dx < 150_000.0;
        let motions: Vec<_> =
            self.tracks.iter().filter(|t| t.last().is_some_and(near)).filter_map(|t| motion_of(t, 40.0)).collect();
        if motions.len() >= 2 {
            return middle_motion(&motions);
        }
        let (u, v) = point.wind;
        if u.hypot(v) < 0.5 { (0.0, 0.0) } else { (0.85 * u / self.dx, 0.85 * v / self.dx) }
    }

    /// Takes the updrafts of the next step. `swath`: with output far apart, when the files have the maxima since the last one.
    pub fn step(&mut self, t: f64, mut now: Vec<Point>, swath: Option<Swath>) {
        let dx_km = self.dx / 1000.0;
        let since = self.before.map_or(self.interval_s, |before| t - before);
        self.before = Some(t);
        let mut ahead = Vec::new();
        for &track in &self.live {
            let last = &self.tracks[track][self.tracks[track].len() - 1];
            let wait = t - last.t;
            if wait > self.max_gap_s.max(1.5 * since) {
                continue;
            }
            let own = motion_of(&self.tracks[track], 40.0);
            let motion = own.unwrap_or_else(|| self.first_motion(last));
            // km around the place its motion gives: 11 m/s of error, 30 km at most, more for one that is new
            let reach = (4.0 + 0.011 * wait).min(30.0) * if own.is_none() { 1.4 } else { 1.0 };
            ahead.push(Ahead { track, x: last.x + motion.0 * wait, y: last.y + motion.1 * wait, reach });
        }
        const NEVER: f64 = 1e6;
        let mut cost = vec![vec![NEVER; now.len()]; ahead.len()];
        for (row, a) in ahead.iter().enumerate() {
            let track = &self.tracks[a.track];
            let last = &track[track.len() - 1];
            for (column, p) in now.iter().enumerate() {
                let off = (p.x - a.x).hypot(p.y - a.y) * dx_km;
                let went = (p.x - last.x).hypot(p.y - last.y) * self.dx;
                if off > a.reach || went > SPEED_MAX * (t - last.t) + 5000.0 {
                    continue;
                }
                let change = ((p.found + 20.0) / (last.found + 20.0)).ln().abs();
                // An old strong storm keeps its name in a split or merger
                let mut costs = off / a.reach + 0.25 * change - 0.03 * track.len().min(10) as f64;
                // Not after a missing file, whose part of the way nobody knows
                if let Some(swath) = swath.as_ref().filter(|_| since <= 1.5 * self.interval_s) {
                    let joined = streak(swath, last, p, dx_km);
                    costs = if joined >= 0.3 { costs + 1.5 * (1.0 - joined) } else { NEVER };
                }
                cost[row][column] = costs;
            }
        }
        let mut goes_on: Vec<Option<usize>> = vec![None; now.len()];
        for (row, column) in cheapest(&cost) {
            if cost[row][column] < 1e5 {
                goes_on[column] = Some(ahead[row].track);
            }
        }
        self.live = ahead.iter().map(|a| a.track).collect();
        for (mut point, track) in now.drain(..).zip(goes_on) {
            match track {
                Some(track) => {
                    if let Some(swath) = &swath {
                        between(swath, &self.tracks[track][self.tracks[track].len() - 1], &mut point, dx_km);
                    }
                    self.tracks[track].push(point);
                }
                None => {
                    self.live.push(self.tracks.len());
                    self.tracks.push(vec![point]);
                }
            }
        }
    }
}

pub fn middle_motion(motions: &[(f64, f64)]) -> (f64, f64) {
    (median(&motions.iter().map(|m| m.0).collect::<Vec<_>>()), median(&motions.iter().map(|m| m.1).collect::<Vec<_>>()))
}

/// How well the maxima since the last output join two places, 0 to 1: a storm that went that way left a streak there.
fn streak(swath: &Swath, a: &Point, b: &Point, dx_km: f64) -> f64 {
    let least = (0.6 * a.found.min(b.found)).max(1.0);
    let way: Vec<f64> = (0..9)
        .map(|n| 0.1 + 0.1 * f64::from(n))
        .map(|part| swath.uh25.near(a.x + part * (b.x - a.x), a.y + part * (b.y - a.y), 5.0 / dx_km))
        .collect();
    (percentile(&way, 0.3) / least).min(1.0)
}

/// With output far apart: the strongest values on the way between two places, from the maxima since the last output.
fn between(swath: &Swath, a: &Point, b: &mut Point, dx_km: f64) {
    for n in 0..7 {
        let part = 0.1 + 0.8 * f64::from(n) / 6.0;
        let (x, y) = (a.x + part * (b.x - a.x), a.y + part * (b.y - a.y));
        let near = |field: &Plane| field.near(x, y, NEAR_KM / dx_km);
        b.uh25 = b.uh25.max(near(swath.uh25));
        b.uh03 = b.uh03.max(near(swath.uh03));
        b.w = b.w.max(near(swath.w));
    }
}

/// The pairs (row, column) that cost least all together, each row and column in one pair at most.
fn cheapest(cost: &[Vec<f64>]) -> Vec<(usize, usize)> {
    let (rows, columns) = (cost.len(), cost.first().map_or(0, Vec::len));
    if rows == 0 || columns == 0 {
        return Vec::new();
    }
    if rows > columns {
        let turned: Vec<Vec<f64>> = (0..columns).map(|c| cost.iter().map(|row| row[c]).collect()).collect();
        return cheapest(&turned).into_iter().map(|(a, b)| (b, a)).collect();
    }
    // Shortest augmenting ways; index 0 stands for "none"
    let (mut u, mut v) = (vec![0.0; rows + 1], vec![0.0; columns + 1]);
    let mut of = vec![0usize; columns + 1];
    for row in 1..=rows {
        let mut way = vec![0usize; columns + 1];
        let (mut least, mut used) = (vec![f64::INFINITY; columns + 1], vec![false; columns + 1]);
        of[0] = row;
        let mut j0 = 0;
        loop {
            used[j0] = true;
            let (i0, mut delta, mut j1) = (of[j0], f64::INFINITY, 0);
            for j in 1..=columns {
                if used[j] {
                    continue;
                }
                let now = cost[i0 - 1][j - 1] - u[i0] - v[j];
                if now < least[j] {
                    (least[j], way[j]) = (now, j0);
                }
                if least[j] < delta {
                    (delta, j1) = (least[j], j);
                }
            }
            for j in 0..=columns {
                if used[j] {
                    u[of[j]] += delta;
                    v[j] -= delta;
                } else {
                    least[j] -= delta;
                }
            }
            j0 = j1;
            if of[j0] == 0 {
                break;
            }
        }
        while j0 != 0 {
            of[j0] = of[way[j0]];
            j0 = way[j0];
        }
    }
    (1..=columns).filter(|&j| of[j] != 0).map(|j| (of[j] - 1, j - 1)).collect()
}

/// A place of something at a time, and how much it counts: for [`smooth`].
#[derive(Clone, Copy)]
pub struct Place {
    pub t: f64,
    pub x: f64,
    pub y: f64,
    pub uh: f64,
}

/// The smooth place at each of `times`. Between the first and the last point: a line fitted to the places within half an
/// hour or so, strong ones counting more. Before and after: straight on with the motion of the hour next to it.
pub fn smooth(track: &[Place], times: &[f64], usual: (f64, f64)) -> Vec<(f64, f64)> {
    let weights: Vec<f64> = track.iter().map(|p| p.uh.max(1.0).sqrt()).collect();
    let fit = |at: f64| -> ((f64, f64), (f64, f64)) {
        let mut width = 1800.0f64;
        if track.len() > 3 {
            let mut away: Vec<f64> = track.iter().map(|p| (p.t - at).abs()).collect();
            away.sort_by(f64::total_cmp);
            width = width.max(1.01 * away[3]);
        }
        let near: Vec<f64> = track
            .iter()
            .zip(&weights)
            .map(|(p, w)| w * (1.0 - ((p.t - at).abs() / (1.25 * width)).min(1.0).powi(3)).max(0.0).powi(3))
            .collect();
        let counts: Vec<&Place> = track.iter().zip(&near).filter(|(_, w)| **w > 1e-6).map(|(p, _)| p).collect();
        if counts.len() < 2 || counts[counts.len() - 1].t - counts[0].t < 240.0 {
            let nearest = track.iter().min_by(|a, b| (a.t - at).abs().total_cmp(&(b.t - at).abs())).expect("a track has points");
            return ((nearest.x, nearest.y), usual);
        }
        let total: f64 = near.iter().sum();
        let line = |of: fn(&Place) -> f64| {
            let tm = track.iter().zip(&near).map(|(p, w)| w * p.t).sum::<f64>() / total;
            let vm = track.iter().zip(&near).map(|(p, w)| w * of(p)).sum::<f64>() / total;
            let way = slope(&track.iter().zip(&near).map(|(p, w)| (p.t - at, of(p), *w)).collect::<Vec<_>>());
            (vm + way * (at - tm), way)
        };
        let (x, y) = (line(|p| p.x), line(|p| p.y));
        ((x.0, y.0), (x.1, y.1))
    };
    let end_motion = |at: f64| -> (f64, f64) {
        let near: Vec<(&Place, f64)> =
            track.iter().zip(&weights).filter(|(p, _)| (p.t - at).abs() <= 3600.0).map(|(p, w)| (p, w * w)).collect();
        if near.len() >= 3 && near[near.len() - 1].0.t - near[0].0.t >= 1200.0 {
            let along = |of: fn(&Place) -> f64| slope(&near.iter().map(|(p, w)| (p.t - at, of(p), *w)).collect::<Vec<_>>());
            (along(|p| p.x), along(|p| p.y))
        } else {
            fit(at).1
        }
    };
    let (first, last) = (track[0].t, track[track.len() - 1].t);
    let ends = (fit(first).0, end_motion(first), fit(last).0, end_motion(last));
    times
        .iter()
        .map(|&at| {
            if at < first {
                (ends.0.0 + ends.1.0 * (at - first), ends.0.1 + ends.1.1 * (at - first))
            } else if at > last {
                (ends.2.0 + ends.3.0 * (at - last), ends.2.1 + ends.3.1 * (at - last))
            } else {
                fit(at).0
            }
        })
        .collect()
}

pub fn places(points: &[Point]) -> Vec<Place> {
    points.iter().map(|p| Place { t: p.t, x: p.x, y: p.y, uh: p.uh25 }).collect()
}

/// The place of a track at a time between its points (its first or last one outside them).
pub fn place_at(points: &[Point], t: f64) -> (f64, f64) {
    let times: Vec<f64> = points.iter().map(|p| p.t).collect();
    let of = |f: fn(&Point) -> f64| interp(t, &times, &points.iter().map(f).collect::<Vec<_>>());
    (of(|p| p.x), of(|p| p.y))
}

// --- the life of a storm ---

/// Values with single dips and spikes evened out.
pub fn running(values: &[f64]) -> Vec<f64> {
    if values.len() < 3 {
        return values.to_vec();
    }
    let at = |n: i64| values[n.clamp(0, values.len() as i64 - 1) as usize];
    (0..values.len() as i64).map(|n| 0.25 * at(n - 1) + 0.5 * at(n) + 0.25 * at(n + 1)).collect()
}

pub fn largest(values: &[f64]) -> usize {
    let mut best = 0;
    for (n, v) in values.iter().enumerate() {
        if *v > values[best] {
            best = n;
        }
    }
    best
}

/// The mean of the strongest third.
pub fn strongest_third(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut v: Vec<f64> = values.into_iter().collect();
    v.sort_by(|a, b| b.total_cmp(a));
    let n = v.len().div_ceil(3).max(1);
    mean(v.into_iter().take(n))
}

/// Each value as the mean of those within five minutes of it.
pub fn evened(values: &[(f64, f64)]) -> Vec<f64> {
    values.iter().map(|(at, _)| mean(values.iter().filter(|(t, _)| (t - at).abs() <= 300.0).map(|(_, v)| *v))).collect()
}

/// So much rotation (2-5 km and 0-3 km updraft helicity together, m2/s2) makes a storm strong enough for a fine nest, or
/// this share of its strongest when that is less.
const ENOUGH: (f64, f64) = (800.0, 0.3);

/// From when on a storm is strong enough for a fine nest; values: rows of time and rotation. `strongest`: the most it has
/// elsewhere. None when it never is.
///
/// It begins so early that until the strongest time more minutes are strong than weak: a pause does not cut off what was
/// strong before it, but a short burst long before the storm grows does not count.
pub fn strong_from(values: &[(f64, f64)], strongest: f64) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let level = evened(values);
    let peak = largest(&level);
    let least = ENOUGH.0.min(ENOUGH.1 * level[peak].max(strongest));
    if level[peak] < least {
        return None;
    }
    let (mut more, mut most, mut start) = (0.0, 0.0, peak);
    for n in (0..peak).rev() {
        let way = values[n + 1].0 - values[n].0;
        more += if level[n].min(level[n + 1]) >= least { way } else { -way };
        if more > most {
            (most, start) = (more, n);
        }
    }
    Some(values[start].0)
}

/// The time of this length between first and last with the largest sum of values, so a rotation that lasts counts more than
/// one spike; of times within 1 % of it the one with the peak nearest its middle. All of it when that is not longer.
pub fn best_window(values: &[(f64, f64)], first: f64, last: f64, length: f64) -> (f64, f64) {
    if last - first <= length {
        return (first, last);
    }
    let starts: Vec<f64> = (0..=((last - first - length) / 60.0) as usize).map(|n| first + 60.0 * n as f64).collect();
    let inside = |start: f64| values.iter().filter(move |(t, _)| *t >= start && *t <= start + length);
    let sums: Vec<f64> = starts.iter().map(|&s| inside(s).map(|(_, v)| v).sum()).collect();
    let most = sums[largest(&sums)];
    let off = |start: f64| {
        let peak = inside(start).fold((start, f64::NEG_INFINITY), |a, b| if b.1 > a.1 { *b } else { a }).0;
        (peak - start - length / 2.0).abs()
    };
    let near = starts.iter().zip(&sums).filter(|(_, sum)| **sum >= 0.99 * most).map(|(s, _)| *s);
    let start = near.min_by(|a, b| off(*a).total_cmp(&off(*b))).unwrap_or(first);
    (start, start + length)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pairs_that_cost_least_together() {
        // Each row alone would take column 0; together it is dearer
        let cost = vec![vec![1.0, 2.0, 9.0], vec![1.0, 5.0, 9.0]];
        let mut pairs = cheapest(&cost);
        pairs.sort();
        assert_eq!(pairs, [(0, 1), (1, 0)]);
        let turned: Vec<Vec<f64>> = (0..3).map(|c| cost.iter().map(|r| r[c]).collect()).collect();
        let mut pairs = cheapest(&turned);
        pairs.sort();
        assert_eq!(pairs, [(0, 1), (1, 0)]);
        assert!(cheapest(&[]).is_empty());
    }

    #[test]
    fn a_short_burst_long_before_does_not_start_the_nest() {
        let at = |n: usize| n as f64 * 300.0;
        let mut values: Vec<(f64, f64)> = (0..30).map(|n| (at(n), 10.0)).collect();
        for v in &mut values[2..4] {
            v.1 = 900.0;
        }
        for v in &mut values[15..30] {
            v.1 = 1500.0;
        }
        let start = strong_from(&values, 0.0).unwrap();
        assert!((at(14)..=at(16)).contains(&start), "{start}");
        // Beside a much stronger one it is not strong
        assert_eq!(strong_from(&[(0.0, 20.0), (300.0, 20.0)], 900.0), None);
    }

    #[test]
    fn a_smooth_path_goes_straight_on_at_its_ends() {
        let track: Vec<Place> = (0..20).map(|n| Place { t: 300.0 * f64::from(n), x: 10.0 + 3.0 * f64::from(n), y: 50.0, uh: 200.0 }).collect();
        let way = smooth(&track, &[-600.0, 450.0, 20.0 * 300.0], (0.0, 0.0));
        for ((x, y), want) in way.iter().zip([4.0, 14.5, 70.0]) {
            assert!((x - want).abs() < 1e-6 && (y - 50.0).abs() < 1e-9, "{x} {want}");
        }
        // One point alone goes with the others of its forecast
        let way = smooth(&track[..1], &[600.0], (0.01, 0.0));
        assert!((way[0].0 - 16.0).abs() < 1e-9);
    }

    #[test]
    fn the_hour_with_the_most_rotation() {
        let values: Vec<(f64, f64)> = (0..240).map(|n| (60.0 * f64::from(n), if (100..160).contains(&n) { 5.0 } else { 1.0 })).collect();
        let (a, b) = best_window(&values, 0.0, 239.0 * 60.0, 3600.0);
        assert!((a - 6000.0).abs() <= 120.0, "{a}");
        assert_eq!(b - a, 3600.0);
        assert_eq!(best_window(&values, 0.0, 600.0, 3600.0), (0.0, 600.0));
    }
}

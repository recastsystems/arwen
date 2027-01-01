//! What a finer run says of its storm, for [`crate::again`] and [`crate::look`]: the looks at its files, the updraft that is
//! the storm's own, the way with the most rotation, and whether the storm still lives.

use std::path::{Path as File, PathBuf};
use std::sync::atomic::AtomicUsize;

use serde_json::{Value, json};

use crate::fields::{
    ALIVE_UH, Frame, Grid, KM_PER_DEGREE, Plane, Updraft, ground_vortices, guarded, interp, iso, median, parse_time, rotating_updrafts,
    round, wrap,
};

/// One output file in so many seconds is looked at.
pub const EVERY_S: f64 = 120.0;
/// A storm lives while there is a rotating updraft this near to it,
const ALIVE_NEAR_KM: f64 = 15.0;
/// with this part of the most helicity it has had (see [`ALIVE_UH`]).
const ALIVE_SHARE: f64 = 0.25;
/// After its last place on the best way a storm is followed this far from look to look.
const STEP_KM: f64 = 8.0;

// The way with the most rotation, chosen with 12 finished nests of 333 m on two days
/// An updraft this far from the storm's path counts exp(-1) = 0.37 of one on it.
const PATH_KM: f64 = 20.0;
/// and one farther than this does not count at all: before its own storm was there a nest went after one 45 km away.
const FAR_KM: f64 = 25.0;
/// What a km of a jump to another updraft costs, in minutes with the best one.
const JUMP_COST: f64 = 0.85;
/// A place is known to about this, and in a minute an updraft moves so far beside the storm's path: no jump.
const JUMP_FREE_KM: f64 = 1.0;
pub const DRIFT_KM: f64 = 0.3;

// The storm's own updraft, chosen with 14 finished nests of 333 m on two days
/// At the start it is one of those this near to the storm's path, and at least this strong (m2/s2),
const OWN_KM: f64 = 6.0;
pub const OWN_UH: f64 = 100.0;
/// or of the first ones seen within so many minutes.
pub const OWN_MINUTES: f64 = 10.0;
/// From look to look it moves no farther than this (and [`DRIFT_KM`] a minute).
pub const SAME_KM: f64 = 3.5;
/// It has ended when it is not seen for longer than this.
pub const LOST_MINUTES: f64 = 6.0;
/// Of several the one that lives longest, a minute this far from the path counting 0.37 of one on it.
const OWN_FADES_KM: f64 = 10.0;
/// The nest follows it when it lives for this share of the time, and else the way with the most rotation.
const OWN_SHARE: f64 = 0.5;

// --- the storm's path ---

/// Where a storm is at each time: `[[time, lat, lon], ..]` in the requests and answers.
#[derive(Clone)]
pub struct Path {
    pub t: Vec<f64>,
    lat: Vec<f64>,
    /// Goes on past 180 over the date line.
    lon: Vec<f64>,
}

impl Path {
    pub fn read(rows: &Value) -> Result<Path, String> {
        let mut path = Path { t: Vec::new(), lat: Vec::new(), lon: Vec::new() };
        for row in rows.as_array().ok_or("the request has no path")? {
            let (Some(t), Some(lat), Some(lon)) = (row[0].as_str().and_then(parse_time), row[1].as_f64(), row[2].as_f64()) else {
                return Err(format!("the path has a row that is not [time, lat, lon]: {row}"));
            };
            let before = path.lon.last().copied().unwrap_or(lon);
            if path.t.last().is_some_and(|last| *last >= t) {
                return Err(format!("the path goes back in time at {}", iso(t)));
            }
            path.t.push(t);
            path.lat.push(lat);
            path.lon.push(before + wrap(lon - before));
        }
        if path.t.is_empty() { Err("the path has no rows".into()) } else { Ok(path) }
    }

    pub fn at(&self, t: f64) -> (f64, f64) {
        (interp(t, &self.t, &self.lat), interp(t, &self.t, &self.lon))
    }

    /// How many km (east, north) a place at a time is from where the storm is then.
    pub fn offset(&self, t: f64, lat: f64, lon: f64) -> (f64, f64) {
        let here = self.at(t);
        (wrap(lon - here.1) * KM_PER_DEGREE * here.0.to_radians().cos(), (lat - here.0) * KM_PER_DEGREE)
    }

    pub fn from(&self, start: f64) -> Path {
        let n = self.t.partition_point(|t| *t < start).min(self.t.len() - 1);
        Path { t: self.t[n..].to_vec(), lat: self.lat[n..].to_vec(), lon: self.lon[n..].to_vec() }
    }

    /// Each row so far (km east, km north) from where it was.
    pub fn shifted(&self, by: impl Fn(f64) -> (f64, f64)) -> Path {
        let mut out = self.clone();
        for n in 0..self.t.len() {
            let (east, north) = by(self.t[n]);
            out.lat[n] += north / KM_PER_DEGREE;
            out.lon[n] += east / (KM_PER_DEGREE * self.lat[n].to_radians().cos());
        }
        out
    }

    /// This path until `other` begins, then that one.
    pub fn until(&self, other: &Path) -> Path {
        let n = self.t.partition_point(|t| *t < other.t[0]);
        let mut out = Path { t: self.t[..n].to_vec(), lat: self.lat[..n].to_vec(), lon: self.lon[..n].to_vec() };
        let turn = out.lon.last().map_or(0.0, |last| (last + wrap(other.lon[0] - last)) - other.lon[0]);
        out.t.extend(&other.t);
        out.lat.extend(&other.lat);
        out.lon.extend(other.lon.iter().map(|lon| lon + turn));
        out
    }

    pub fn rows(&self) -> Value {
        (0..self.t.len()).map(|n| json!([iso(self.t[n]), round(self.lat[n], 5), round(wrap(self.lon[n]), 5)])).collect()
    }
}

// --- a look at a file ---

#[derive(Clone)]
pub struct Look {
    pub t: f64,
    /// The rotating updrafts, the strongest first; None when the file could not be read.
    pub updrafts: Option<Vec<Updraft>>,
    /// The strongest vortex at the ground: 1/s as a 1 km mean, lat, lon.
    pub low: Option<(f64, f64, f64)>,
}

impl Look {
    pub fn read(row: &Value) -> Option<Look> {
        let number = |v: &Value, n: usize| v[n].as_f64();
        Some(Look {
            t: parse_time(row["time"].as_str()?)?,
            updrafts: row["updrafts"].as_array().map(|all| {
                all.iter()
                    .filter_map(|u| Some(Updraft { uh25: number(u, 0)?, lat: number(u, 1)?, lon: number(u, 2)?, uh03: number(u, 3).unwrap_or(0.0) }))
                    .collect()
            }),
            low: (|| Some((number(&row["low_vortex"], 0)?, number(&row["low_vortex"], 1)?, number(&row["low_vortex"], 2)?)))(),
        })
    }

    pub fn tell(&self) -> Value {
        let updrafts = self.updrafts.as_ref().map(|all| {
            all.iter().map(|u| json!([round(u.uh25, 1), round(u.lat, 4), round(u.lon, 4), round(u.uh03, 1)])).collect::<Vec<_>>()
        });
        let low = self.low.map(|(value, lat, lon)| json!([round(value, 4), round(lat, 4), round(lon, 4)]));
        json!({ "time": iso(self.t), "updrafts": updrafts, "low_vortex": low })
    }

    /// The same numbers as after a way through a file: a carried-on hunt then goes the same way.
    pub fn told(self) -> Look {
        Look::read(&self.tell()).expect("a look that was just written")
    }
}

/// The fields of one file, positive in the sense of the storm.
pub struct Fields {
    pub grid: Grid,
    pub uh25: Plane,
    pub uh03: Plane,
    pub ground: Plane,
}

/// What [`look_at`] saw: the look, vortices at the ground (1/s, lat, lon), and the fields unless the file cannot be read.
pub type Seen = (Look, Vec<(f64, f64, f64)>, Option<Fields>);

/// Looks at one file: its updrafts, and its strongest vortices at the ground (`most` of them, `apart_km` from each other).
pub fn look_at(t: f64, path: &File, sign: f64, levels: &AtomicUsize, most: usize, apart_km: f64) -> Seen {
    let read = guarded(|| {
        let frame = Frame::open(path)?;
        let grid = frame.grid()?;
        let turn = if grid.south() { -sign } else { sign };
        let state = frame.state(&frame.whole(), turn, levels, None)?;
        let found = (rotating_updrafts(&state, &grid), ground_vortices(&state.ground, &grid, most, apart_km));
        Ok((found, Fields { grid, uh25: state.uh25, uh03: state.uh03, ground: state.ground }))
    });
    match read {
        Ok(((updrafts, vortices), fields)) => {
            (Look { t, updrafts: Some(updrafts), low: vortices.first().copied() }.told(), vortices, Some(fields))
        }
        Err(_) => (Look { t, updrafts: None, low: None }, Vec::new(), None),
    }
}

/// One file every two minutes, from `after` on.
pub fn every_two_minutes(files: Vec<(f64, PathBuf)>, after: Option<f64>) -> Vec<(f64, PathBuf)> {
    let mut last = after;
    files
        .into_iter()
        .filter(|(t, _)| {
            let take = last.is_none_or(|last| t - last >= EVERY_S);
            if take {
                last = Some(*t);
            }
            take
        })
        .collect()
}

// --- which updraft ---

/// (time, km east, km north) from the storm's path.
pub type Way = Vec<(f64, f64, f64)>;

/// The place a way has at a time between its points.
pub fn way_at(way: &Way, t: f64) -> (f64, f64) {
    let times: Vec<f64> = way.iter().map(|w| w.0).collect();
    let of = |f: fn(&(f64, f64, f64)) -> f64| interp(t, &times, &way.iter().map(f).collect::<Vec<_>>());
    (of(|w| w.1), of(|w| w.2))
}

/// The way with the most rotation near the storm's path: of all ways through all updrafts the one with the most points over
/// the whole time. A minute with an updraft gives up to one point: more for a strong one, less the farther it is from the
/// path. A jump to another updraft costs points for every km, so it is only made to one that is better for long enough.
pub fn best_path(looks: &[Look], path: &Path) -> Way {
    struct Spot {
        look: usize,
        east: f64,
        north: f64,
        strength: f64,
        points: f64,
        before: Option<usize>,
    }
    let mut spots: Vec<Spot> = Vec::new();
    for (look, l) in looks.iter().enumerate() {
        for u in l.updrafts.iter().flatten() {
            let (east, north) = path.offset(l.t, u.lat, u.lon);
            if east.hypot(north) > FAR_KM {
                continue;
            }
            spots.push(Spot { look, east, north, strength: u.uh25 + u.uh03, points: 0.0, before: None });
        }
    }
    let near = |s: &Spot| (-(s.east.hypot(s.north) / PATH_KM).powi(2)).exp();
    let most = spots.iter().map(|s| s.strength * near(s)).fold(0.0, f64::max);
    if most <= 0.0 {
        return Way::new();
    }
    // The minutes one look stands for
    let minutes = |n: usize| {
        let (a, b) = (n.saturating_sub(1), (n + 1).min(looks.len() - 1));
        if a == b { 1.0 } else { (looks[b].t - looks[a].t) / 60.0 / (b - a) as f64 }
    };
    for n in 0..spots.len() {
        let here = &spots[n];
        let (look, east, north) = (here.look, here.east, here.north);
        let mut points = minutes(look) * near(here) * (here.strength / most).min(1.0).sqrt();
        let mut best = (0.0, None);
        for (k, past) in spots[..n].iter().enumerate().filter(|(_, past)| past.look < look) {
            let waited = (looks[look].t - looks[past.look].t) / 60.0;
            let jump = (east - past.east).hypot(north - past.north);
            let so_far = past.points - JUMP_COST * (jump - JUMP_FREE_KM - DRIFT_KM * waited).max(0.0);
            if so_far > best.0 {
                best = (so_far, Some(k));
            }
        }
        points += best.0;
        (spots[n].points, spots[n].before) = (points, best.1);
    }
    let mut at = (0..spots.len()).max_by(|&a, &b| spots[a].points.total_cmp(&spots[b].points).then(b.cmp(&a)));
    let mut way = Way::new();
    while let Some(n) = at {
        way.push((looks[spots[n].look].t, spots[n].east, spots[n].north));
        at = spots[n].before;
    }
    way.reverse();
    way
}

/// The updraft of the storm itself, as long as it lives; empty when it has none at the start. The updrafts near the path at
/// the start are followed from look to look, and where one splits, both parts. It is the one that lives longest, the time far
/// from the path counting less; how strong it is does not count, and nothing jumps to a neighbour.
pub fn own_updraft(looks: &[Look], path: &Path, start: f64) -> Way {
    let strong = |look: &Look| -> Vec<(f64, f64)> {
        look.updrafts.iter().flatten().filter(|u| u.uh25 >= OWN_UH).map(|u| path.offset(look.t, u.lat, u.lon)).collect()
    };
    let near = |p: &(f64, f64)| p.0.hypot(p.1) <= OWN_KM;
    let Some(first) = looks.iter().position(|l| l.t - start <= 60.0 * OWN_MINUTES && strong(l).iter().any(near)) else { return Way::new() };
    let steps: Vec<f64> = looks.windows(2).map(|p| (p[1].t - p[0].t) / 60.0).collect();
    let lost = LOST_MINUTES.max(1.5 * if steps.is_empty() { 0.0 } else { median(&steps) });
    let waited = |way: &Way, t: f64| (t - way[way.len() - 1].0) / 60.0;
    // (what it gives, its way)
    let mut alive: Vec<(f64, Way)> = strong(&looks[first]).into_iter().filter(near).map(|p| (0.0, vec![(looks[first].t, p.0, p.1)])).collect();
    let mut ended: Vec<(f64, Way)> = Vec::new();
    for look in &looks[first + 1..] {
        let (gone, still): (Vec<_>, Vec<_>) = alive.into_iter().partition(|one| waited(&one.1, look.t) > lost);
        ended.extend(gone);
        let places = strong(look);
        let same = |way: &Way, p: &(f64, f64)| {
            let last = way[way.len() - 1];
            (p.0 - last.1).hypot(p.1 - last.2) <= SAME_KM + DRIFT_KM * waited(way, look.t)
        };
        let mut goes_on = Vec::new();
        for place in &places {
            let mut best: Option<&(f64, Way)> = None;
            for one in still.iter().filter(|one| same(&one.1, place)) {
                if best.is_none_or(|b| one.0 > b.0) {
                    best = Some(one);
                }
            }
            if let Some((gives, way)) = best {
                let more = waited(way, look.t) * (-(place.0.hypot(place.1) / OWN_FADES_KM).powi(2)).exp();
                let mut way = way.clone();
                way.push((look.t, place.0, place.1));
                goes_on.push((gives + more, way));
            }
        }
        goes_on.extend(still.into_iter().filter(|one| !places.iter().any(|p| same(&one.1, p))));   // Not seen this time
        alive = goes_on;
    }
    ended.extend(alive);
    let mut best = 0;
    for n in 1..ended.len() {
        if ended[n].0 > ended[best].0 {
            best = n;
        }
    }
    ended.swap_remove(best).1
}

/// What the way of [`storm_way`] is when it is not the storm's own updraft.
pub struct Instead {
    /// When the own updraft ended; None: it had none at the start.
    pub ends: Option<f64>,
    /// The way goes with it until then.
    pub after: bool,
    /// How far the other one is from it (from the storm's path when it had none).
    pub off: (f64, f64),
}

/// The way of a storm through the updrafts of a finer run, for a nest in it. It is the storm's own updraft when that lives
/// for half of the nest's time, however strong a neighbour is; else the nest would be without a storm for most of its time,
/// and the way is [`best_path`].
pub fn storm_way(looks: &[Look], path: &Path, start: f64, minutes: f64) -> (Way, Option<Instead>) {
    let (own, way) = (own_updraft(looks, path, start), best_path(looks, path));
    let Some(&(ends, east, north)) = own.last() else {
        let instead = way.first().map(|w| Instead { ends: None, after: false, off: (w.1, w.2) });
        return (way, instead);
    };
    let later: Vec<_> = way.iter().filter(|w| w.0 > ends).collect();
    if (ends - start) / 60.0 >= OWN_SHARE * minutes || later.is_empty() {
        return (own, None);
    }
    let then = way_at(&way, ends);
    let far = |p: (f64, f64)| (p.0 - east).hypot(p.1 - north) > SAME_KM;
    let after = !far(then);
    let there = if after { later.iter().map(|w| (w.1, w.2)).find(|p| far(*p)) } else { Some(then) };
    let instead = there.map(|p| Instead { ends: Some(ends), after, off: (p.0 - east, p.1 - north) });
    (way, instead)
}

// --- does it live ---

/// Of each look the strongest rotating updraft near the storm (0 without one, None for a file that could not be read): near
/// its path or near where this run has it, so a new mesocyclone of the same storm keeps the nest going.
pub fn near_storm(looks: &[Look], path: &Path) -> Vec<(f64, Option<f64>)> {
    let way = best_path(looks, path);
    // The storm's own updraft goes on being the storm however far from the forecast's path it gets.
    let own = looks.first().map_or_else(Way::new, |l| own_updraft(looks, path, l.t));
    let mut off = (0.0, 0.0);
    looks
        .iter()
        .map(|look| {
            let Some(updrafts) = &look.updrafts else { return (look.t, None) };
            let places: Vec<(f64, f64, f64)> = updrafts
                .iter()
                .map(|u| {
                    let (e, n) = path.offset(look.t, u.lat, u.lon);
                    (u.uh25, e, n)
                })
                .collect();
            let away = |p: &(f64, f64, f64), off: (f64, f64)| (p.1 - off.0).hypot(p.2 - off.1);
            if way.last().is_some_and(|last| look.t <= last.0) {
                off = way_at(&way, look.t);
            } else {
                // After its last place there, the storm is what is nearest to it from look to look
                let worth = |p: &(f64, f64, f64)| p.0 * (-(away(p, off) / (0.6 * STEP_KM)).powi(2)).exp();
                let next = places.iter().filter(|p| away(p, off) <= STEP_KM).max_by(|a, b| worth(a).total_cmp(&worth(b)));
                off = next.map_or(off, |p| (p.1, p.2));
            }
            let own = own.last().filter(|last| look.t <= last.0).map(|_| way_at(&own, look.t));
            let near = places.iter().filter(|p| away(p, off).min(p.1.hypot(p.2)).min(own.map_or(f64::MAX, |o| away(p, o))) <= ALIVE_NEAR_KM);
            (look.t, Some(near.map(|p| p.0).fold(0.0, f64::max)))
        })
        .collect()
}

/// The updraft helicity that counts as a storm that lives, m2/s2.
pub fn asked(values: &[(f64, Option<f64>)]) -> f64 {
    let most = values.iter().filter_map(|v| v.1).fold(0.0, f64::max);
    (ALIVE_SHARE * most).clamp(ALIVE_UH.0, ALIVE_UH.1)
}

/// The times it was there. A file that could not be read counts as a storm that lives.
pub fn alive(values: &[(f64, Option<f64>)]) -> Vec<f64> {
    let least = asked(values);
    values.iter().filter(|v| v.1.is_none_or(|uh| uh >= least)).map(|v| v.0).collect()
}

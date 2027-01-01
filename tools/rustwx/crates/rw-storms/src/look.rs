//! One fast look at the new files of a running nest: is its storm alive, and where does the nest go next.
//!
//! Everything follows from the request alone, so a hunt that was stopped goes the same way when it goes on.

use std::sync::atomic::AtomicUsize;

use serde_json::{Value, json};

use crate::fields::{iso, parse_time, round, side_by_side};
use crate::find::files_of;
use crate::nest::{
    DRIFT_KM, LOST_MINUTES, Look, OWN_MINUTES, OWN_UH, Path, SAME_KM, Way, alive, asked, best_path, every_two_minutes, look_at, near_storm,
    own_updraft,
};

/// The storm's place in a nest that runs is the mean over so many minutes: from look to look an updraft's middle jumps by a
/// km or two.
const PLACE_MINUTES: f64 = 3.0;
/// It leaves its path when over so many minutes it went away from it on a straight line, faster than [`DRIFT_KM`] a minute,
/// and is this far off by now. The line then holds this much of what its places differ. With less it is a place that is not
/// known better, and a nest that ran ahead of that would only sway.
const LEAVES: (f64, f64, f64) = (10.0, 2.0, 0.7);
/// The strongest vortex at the ground belongs to the storm this near to its updraft.
const LOW_NEAR_KM: f64 = 15.0;
/// Files up to so long before a move say where it goes, so that the same run always gets the same path.
const LOOKED_BEFORE_S: f64 = 90.0;
/// A storm this near to where its nest goes with it already changes nothing.
const LEFT_ALONE_KM: f64 = 2.0;
/// A move goes this far at most for each of its minutes, beyond the path.
const MOST_KM_A_MINUTE: f64 = 0.7;
/// So far inside the box the updraft with the most rotation stays, and the strongest vortex at the ground near it.
const KEEPS_INSIDE_KM: f64 = 10.0;
const LOW_INSIDE_KM: f64 = 13.0;
/// The outer nest goes this far from its path at most.
const OUTER_GOES_KM: f64 = 10.0;

pub fn run(request: &Value) -> Result<Value, String> {
    let path = Path::read(&request["path"])?;
    let sign = request["sign"].as_f64().unwrap_or(1.0);
    let fine = request["stage"].as_str().unwrap_or("fine") == "fine";
    let time = |key: &str| request[key].as_str().and_then(parse_time);
    let begins = time("begins").unwrap_or(path.t[0]);
    let known = request["known"].as_array().map(|all| all.iter().filter_map(Look::read).collect::<Vec<_>>()).unwrap_or_default();
    let files = files_of(request)?.into_iter().filter(|f| known.last().is_none_or(|k| f.0 > k.t)).collect();
    let files = every_two_minutes(files, known.last().map(|k| k.t));
    let levels = AtomicUsize::new(usize::MAX);
    let new = side_by_side(&files, 2, None, |(t, file)| look_at(*t, file, sign, &levels, 1, 0.0).0);
    let told: Vec<Value> = new.iter().map(Look::tell).collect();
    let looks: Vec<Look> = known.into_iter().chain(new).collect();

    let values = near_storm(&looks, &path);
    let there = alive(&values);
    let last_alive = there.last().copied();
    let counts_from = begins.max(time("not_before").unwrap_or(begins));
    let dead_s = 60.0 * request["dead_minutes"].as_f64().unwrap_or(45.0);
    let over = values.last().map(|v| v.0).filter(|at| at - last_alive.unwrap_or(counts_from).max(counts_from) >= dead_s).map(|at| {
        let after = values.iter().filter(|v| last_alive.is_none_or(|since| v.0 > since)).filter_map(|v| v.1).fold(0.0, f64::max);
        json!({ "since": last_alive.map(iso), "at": iso(at), "strongest_after_m2s2": round(after, 0), "asked_m2s2": round(asked(&values), 0) })
    });

    let km = |v: &Value| (v["east_km"].as_f64().unwrap_or(0.0), v["north_km"].as_f64().unwrap_or(0.0));
    let last = km(&request["goes"]);
    let mut goes = last;
    let mut shifted = None;
    if let Some(next) = time("next_move") {
        let move_s = request["move_s"].as_f64().filter(|s| *s > 0.0).unwrap_or(300.0);
        let nest = Nest { path: &path, begins, half: request["half_box_km"].as_f64().unwrap_or(22.5), box_offset: km(&request["box_offset"]), fine };
        let used: Vec<Look> = looks.iter().filter(|l| l.updrafts.is_some() && next - l.t >= LOOKED_BEFORE_S).cloned().collect();
        let moves = (((path.t[path.t.len() - 1] - next) / move_s).ceil().max(1.0) as usize).min(2000);
        let way = nest.goes(&used, last, next, move_s, moves);
        goes = way[0];
        let from = path.from(next);
        shifted = Some(
            from.shifted(|t| {
                // A time between two moves belongs to both
                let at = ((t - next) / move_s).max(0.0);
                let n = (at as usize).min(way.len() - 1);
                if n > 0 && at == n as f64 {
                    (0.5 * (way[n - 1].0 + way[n].0), 0.5 * (way[n - 1].1 + way[n].1))
                } else {
                    way[n]
                }
            })
            .rows(),
        );
    }
    Ok(json!({
        "looks": told,
        "alive": values.last().is_none_or(|v| last_alive == Some(v.0)),
        "last_alive": last_alive.map(iso),
        "over": over,
        "goes": { "east_km": round(goes.0, 2), "north_km": round(goes.1, 2) },
        "path": shifted,
    }))
}

struct Nest<'a> {
    path: &'a Path,
    begins: f64,
    half: f64,
    box_offset: (f64, f64),
    fine: bool,
}

/// `value`, but no farther than `most` from `place` in each direction.
fn within(value: (f64, f64), place: (f64, f64), most: f64) -> (f64, f64) {
    (value.0.clamp(place.0 - most, place.0 + most), value.1.clamp(place.1 - most, place.1 + most))
}

impl Nest<'_> {
    /// How far (km east, km north) from its path each of the next moves goes, the first of them beginning at `next`.
    fn goes(&self, looks: &[Look], last: (f64, f64), next: f64, move_s: f64, moves: usize) -> Vec<(f64, f64)> {
        let way = self.way(looks);
        // Without a rotating updraft of its own it goes back to its path
        let (mut there, leaving) = self.place(looks, &way, next + move_s / 2.0).unwrap_or(((0.0, 0.0), false));
        if !self.fine {
            let part = (OUTER_GOES_KM / there.0.hypot(there.1).max(0.1)).min(1.0);
            there = (there.0 * part, there.1 * part);
        }
        let step = MOST_KM_A_MINUTE * move_s / 60.0;
        let far = (there.0 - last.0, there.1 - last.1);
        let length = far.0.hypot(far.1);
        // One that leaves its path steadily would be that much farther ahead in every move
        let left = if leaving { 0.0 } else { LEFT_ALONE_KM };
        let low = if self.fine { self.low(looks, &way) } else { None };
        (1..=moves)
            .map(|n| {
                let part = (length - left).clamp(0.0, step * n as f64) / length.max(0.1);
                let mut goes = (last.0 + far.0 * part, last.1 + far.1 * part);
                if let Some(low) = low {
                    // From there only as far as it takes to have that inside too, and the updraft still
                    let mut middle = (goes.0 + self.box_offset.0, goes.1 + self.box_offset.1);
                    for (place, inside) in [(low, LOW_INSIDE_KM), (there, KEEPS_INSIDE_KM)] {
                        middle = within(middle, place, (self.half - inside).max(0.0));
                    }
                    let far = (middle.0 - self.box_offset.0 - last.0, middle.1 - self.box_offset.1 - last.1);
                    let part = (step * n as f64 / far.0.hypot(far.1).max(0.1)).min(1.0);
                    goes = (last.0 + far.0 * part, last.1 + far.1 * part);
                }
                goes
            })
            .collect()
    }

    /// The updraft the nest goes with: the one it began with as long as that lives, however strong a neighbour is, and when it
    /// has ended the one the way with the most rotation goes with then. So it goes to no neighbour for a short time.
    fn way(&self, looks: &[Look]) -> Way {
        let mut way = Way::new();
        for n in 0..looks.len() {
            let (so_far, now) = (&looks[..=n], &looks[n]);
            if !way.is_empty() && now.t - self.begins > 60.0 * OWN_MINUTES {
                let last = way[way.len() - 1];
                let reach = SAME_KM + DRIFT_KM * (now.t - last.0) / 60.0;
                let off = |p: &(f64, f64)| (p.0 - last.1).hypot(p.1 - last.2);
                let near = now
                    .updrafts
                    .iter()
                    .flatten()
                    .filter(|u| u.uh25 >= OWN_UH)
                    .map(|u| self.path.offset(now.t, u.lat, u.lon))
                    .filter(|p| off(p) <= reach)
                    .min_by(|a, b| off(a).total_cmp(&off(b)));
                if let Some(p) = near {
                    way.push((now.t, p.0, p.1));
                    continue;
                }
                if !ended(&way, now.t) {
                    continue;   // Not seen this time
                }
            }
            let lives = |way: &Way| !way.is_empty() && !ended(way, now.t);
            way = Some(own_updraft(so_far, self.path, self.begins))
                .filter(lives)
                .or_else(|| Some(best_path(so_far, self.path)).filter(lives))
                .unwrap_or_default();
        }
        way
    }

    /// Where the storm is (km from the path) by `when`, and whether it leaves the path steadily.
    fn place(&self, looks: &[Look], way: &Way, when: f64) -> Option<((f64, f64), bool)> {
        let last = way.last()?.0;
        let now = looks[looks.len() - 1].t;
        let recent = |minutes: f64| way.iter().filter(move |w| w.0 >= last - 60.0 * minutes).copied().collect::<Vec<_>>();
        let (rows, near) = (recent(LEAVES.0), recent(PLACE_MINUTES));
        let count = near.len() as f64;
        let mean = |of: fn(&(f64, f64, f64)) -> f64| near.iter().map(of).sum::<f64>() / count;
        let (seen, mut there) = (mean(|w| w.0), (mean(|w| w.1), mean(|w| w.2)));
        let leaving = leaves(&rows, there);
        if let Some(speed) = leaving {
            let minutes = (when - seen) / 60.0;
            there = (there.0 + speed.0 * minutes, there.1 + speed.1 * minutes);
        }
        let best = best_path(looks, self.path);
        if let Some(top) = best.last().filter(|_| !ended(&best, now)) {
            there = within(there, (top.1, top.2), (self.half - KEEPS_INSIDE_KM).max(0.0));
        }
        Some((there, leaving.is_some()))
    }

    /// The strongest vortex at the ground, when it belongs to the storm: the last two looks have it at the same place, near
    /// the updraft the nest goes with.
    fn low(&self, looks: &[Look], way: &Way) -> Option<(f64, f64)> {
        let [.., a, b] = looks else { return None };
        let updraft = way.last()?;
        let at = |look: &Look| look.low.map(|(_, lat, lon)| self.path.offset(look.t, lat, lon));
        let (before, there) = (at(a)?, at(b)?);
        let far = SAME_KM + DRIFT_KM * (b.t - a.t) / 60.0;
        let same = (before.0 - there.0).hypot(before.1 - there.1) <= far;
        (same && (there.0 - updraft.1).hypot(there.1 - updraft.2) <= LOW_NEAR_KM).then_some(there)
    }
}

fn ended(way: &Way, t: f64) -> bool {
    way.last().is_none_or(|last| t - last.0 > 60.0 * LOST_MINUTES)
}

/// How a storm goes away from its path (km east, km north a minute), None when it does not: see [`LEAVES`].
fn leaves(rows: &[(f64, f64, f64)], there: (f64, f64)) -> Option<(f64, f64)> {
    if rows.len() < 4 || there.0.hypot(there.1) < LEAVES.1 {
        return None;
    }
    let count = rows.len() as f64;
    let mean = |of: fn(&(f64, f64, f64)) -> f64| rows.iter().map(of).sum::<f64>() / count;
    let (t0, e0, n0) = (mean(|r| r.0), mean(|r| r.1), mean(|r| r.2));
    let minutes: Vec<f64> = rows.iter().map(|r| (r.0 - t0) / 60.0).collect();
    let square: f64 = minutes.iter().map(|m| m * m).sum();
    let speed = (
        rows.iter().zip(&minutes).map(|(r, m)| m * (r.1 - e0)).sum::<f64>() / square,
        rows.iter().zip(&minutes).map(|(r, m)| m * (r.2 - n0)).sum::<f64>() / square,
    );
    let differ: f64 = rows.iter().map(|r| (r.1 - e0).powi(2) + (r.2 - n0).powi(2)).sum();
    let steady = (speed.0 * speed.0 + speed.1 * speed.1) * square >= LEAVES.2 * differ;
    (steady && speed.0.hypot(speed.1) >= DRIFT_KM && speed.0 * there.0 + speed.1 * there.1 > 0.0).then_some(speed)
}

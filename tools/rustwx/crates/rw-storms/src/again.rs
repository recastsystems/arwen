//! Looks for the storm again in the finished outer nest's files: the path and the time of the fine nest.
//!
//! A finer grid has the storm some kilometres from where the forecast had it, sometimes for only a part of its life. So one
//! file every two minutes is looked at, the storm's updraft is followed through them, and the path goes with its rotation.

use std::sync::atomic::AtomicUsize;

use serde_json::{Value, json};

use crate::fields::{
    EDGE_CELLS, Frame, Part, Plane, VORTEX_EDGE_CELLS, VORTEX_LEAST, apart, clock, compass, files_at_once, guarded, interp, iso, median,
    moved, odd_cells, parse_time, round, side_by_side,
};
use crate::find::files_of;
use crate::nest::{Fields, Look, Path, Way, alive, every_two_minutes, look_at, near_storm, storm_way, way_at};
use crate::tracks::{Place, best_window, evened, largest, smooth, strong_from};

/// The fine nest begins no sooner than this after the outer one.
const LEAD_S: f64 = 1800.0;
/// and, when its storm is strong only at the outer one's end, at least this long before it.
const SHORTEST_S: f64 = 1200.0;
/// Rotation is looked for this near to the storm's way.
const REACH_KM: f64 = 8.0;
/// So near to the path (km) rotation counts for the start: a neighbour does not start the nest. And what it is compared with.
const START_KM: (f64, f64) = (6.0, 15.0);
/// m2/s2, 2-5 km and 0-3 km together as a 1.5 km mean: less is no rotation to follow.
const KEEP_UH: f64 = 30.0;
/// The box goes this far at most towards the strongest rotation at the ground.
const LOW_KM: f64 = 6.0;
/// Shortest life of a vortex worth telling, and how far two of them are apart.
const VORTEX_S: f64 = 300.0;
const VORTEX_APART_KM: f64 = 3.0;

/// What was found near the storm's way in one file.
struct Found {
    t: f64,
    /// km from the path, and m2/s2.
    east: f64,
    north: f64,
    uh: f64,
    /// Within 3 km: 0-3 km helicity, and the vorticity of the lowest level as a 2 km mean (the thin edge of the storm's
    /// outflow counts little in it).
    uh03: f64,
    ground: f64,
    /// The strongest vorticity at the ground as a 1 km mean and where it is from the rotation above.
    low: (f64, f64, f64),
}

pub fn run(request: &Value) -> Result<Value, String> {
    let path = Path::read(&request["path"])?;
    let sign = request["sign"].as_f64().unwrap_or(1.0);
    let time = |key: &str| request[key].as_str().and_then(parse_time);
    let files: Vec<_> = files_of(request)?.into_iter().filter(|f| f.0 >= path.t[0] && f.0 <= path.t[path.t.len() - 1]).collect();
    if files.is_empty() {
        return Err("no output file of the outer nest is from the time of the storm's path".into());
    }
    let outer_start = time("outer_start").unwrap_or(files[0].0);
    let last = files[files.len() - 1].0;
    let output: Vec<f64> = files.iter().map(|f| f.0).collect();
    let chosen = every_two_minutes(files, None);
    let (cells, levels, dx_m) = chosen
        .iter()
        .find_map(|(_, file)| guarded(|| Frame::open(file).map(|f| (f.nx * f.ny, f.nz + 1, f.dx))).ok())
        .ok_or("none of the outer nest's output files can be read")?;
    let (at_once, levels) = (files_at_once(cells, levels), AtomicUsize::new(levels));
    let seen = side_by_side(&chosen, at_once, Some((0, chosen.len())), |(t, file)| look_at(*t, file, sign, &levels, 6, VORTEX_APART_KM));
    let (mut looks, mut vortices, mut fields) = (Vec::new(), Vec::new(), Vec::new());
    for (look, low, seen) in seen {
        fields.extend(seen.map(|seen| (look.t, seen)));
        looks.push(look);
        vortices.push(low);
    }

    // A finer grid sharpens what it starts from at once: the rotation of the first minutes counts less
    let settle = |minutes: [f64; 4]| 60.0 * interp(dx_m, &[200.0, 300.0, 350.0, 500.0], &minutes).round();
    let settled = (outer_start + settle([5.0, 10.0, 10.0, 15.0]), outer_start + settle([15.0, 30.0, 30.0, 40.0]));
    let counts = |t: f64| ((t - settled.0) / (settled.1 - settled.0).max(1.0)).clamp(0.0, 1.0);
    let latest = (last - SHORTEST_S).max(outer_start);
    let on_output = |t: f64| output.iter().copied().find(|o| *o >= t).unwrap_or(last);
    // Not before the storm is as far from the edge of the forecast's grid as the fine nest needs
    let soonest = (outer_start + LEAD_S).max(time("not_before").unwrap_or(outer_start)).min(latest);
    let near = rotation_near(&looks, &path, START_KM.0, soonest, counts);
    let around = rotation_near(&looks, &path, START_KM.1, soonest, counts);
    let strongest = evened(&around).into_iter().fold(0.0, f64::max);
    let planned = time("strong_from").unwrap_or(soonest).clamp(soonest, latest.max(soonest));
    let mut start = on_output(strong_from(&near, strongest).unwrap_or(planned).min(latest.max(soonest)));

    let minutes = request["minutes"].as_f64();
    let lasts = minutes.map_or(last - start, |m| (60.0 * m).min(last - start)) / 60.0;
    let later: Vec<Look> = looks.iter().filter(|l| l.t >= start).cloned().collect();
    let rest = path.from(start);
    let (way, instead) = storm_way(&later, &rest, start, lasts);
    let found = rotation_on(&fields, &rest, &way, start);
    let held = found.len() >= 3 && 3 * found.len() >= later.len();
    let (mut rows, mut off) = (rest.clone(), 0.0);
    if held {
        let places: Vec<Place> = found.iter().map(|f| Place { t: f.t, x: f.east, y: f.north, uh: f.uh }).collect();
        // Outside the times it was found at the shift stays as it is
        let ends = (found[0].t, found[found.len() - 1].t);
        rows = rest.shifted(|t| smooth(&places, &[t.clamp(ends.0, ends.1)], (0.0, 0.0))[0]);
        off = found.iter().map(|f| f.east.hypot(f.north)).sum::<f64>() / found.len() as f64;
        // On its own way it can be strong later than near the forecast's path
        let near = rotation_near(&later, &rows, START_KM.0, start, counts);
        if let Some(strong) = strong_from(&near, 0.0) {
            start = start.max(on_output(strong.min(latest)));
        }
    }

    let strength = low_strength(&found, counts);
    let (mut from, mut until) = (start, last);
    if let Some(minutes) = minutes {
        (from, until) = best_window(&strength, start, last, 60.0 * minutes);
        (from, until) = (on_output(from), on_output(until));
    }
    let best = best_window(&strength, from, until, 3600.0);
    let inside: Vec<_> = strength.iter().filter(|s| s.0 >= from && s.0 <= until).collect();
    let peak = (!inside.is_empty()).then(|| inside[largest(&inside.iter().map(|s| s.1).collect::<Vec<_>>())].0);
    let shift = if held { low_shift(&found, from, until) } else { (0.0, 0.0) };

    let values = near_storm(&looks, &path.until(&rows));
    let there = alive(&values);
    let lives = there.last().is_some_and(|t| *t >= from);
    let words = instead.map(|i| {
        let name = request["storm"].as_str().unwrap_or("the storm");
        let away = format!("{:.0} km to the {}", i.off.0.hypot(i.off.1), compass(i.off.0, i.off.1));
        match i.ends {
            None => format!("{name} has no rotating updraft of its own in the {dx_m:.0} m run at {}: the fine nest follows another one, {away} of its path", clock(start)),
            Some(t) if i.after => format!("{name}'s updraft ends at {} in the {dx_m:.0} m run: the fine nest follows it until then, and from then on one that lasts longer, {away}", clock(t)),
            Some(t) => format!("{name}'s updraft ends at {} in the {dx_m:.0} m run: the fine nest follows one that lasts longer, {away} of it", clock(t)),
        }
    });
    let own_way = path.until(&rows);
    Ok(json!({
        "schema": "gpuwm.hunt-again.v1",
        "looked": looks.len(), "found": found.len(), "off_km": round(off, 2),
        "start": lives.then(|| iso(from)), "end": lives.then(|| iso(until)),
        "best": [iso(best.0), iso(best.1)], "low_peak": peak.map(iso),
        "alive_from": there.first().map(|t| iso(*t)), "alive_until": there.last().map(|t| iso(*t)),
        "follows": { "own": words.is_none(), "words": words },
        "low_shift": { "east_km": round(shift.0, 1), "north_km": round(shift.1, 1) },
        "path": rows.from(from).rows(),
        "looks": looks.iter().map(Look::tell).collect::<Vec<_>>(),
        "vortices": tracks_at_ground(&looks, &vortices, &own_way),
    }))
}

/// The rotation (2-5 km and 0-3 km helicity) of the strongest updraft within reach of the path in each look from `start` on.
fn rotation_near(looks: &[Look], path: &Path, reach_km: f64, start: f64, counts: impl Fn(f64) -> f64) -> Vec<(f64, f64)> {
    looks
        .iter()
        .filter(|l| l.t >= start)
        .filter_map(|l| {
            let near = l.updrafts.as_ref()?.iter().filter(|u| {
                let (e, n) = path.offset(l.t, u.lat, u.lon);
                e.hypot(n) <= reach_km
            });
            Some((l.t, near.map(|u| u.uh25 + u.uh03).fold(0.0, f64::max) * counts(l.t)))
        })
        .collect()
}

/// Where the rotation is at each time from `start` on, near the storm's way.
fn rotation_on(fields: &[(f64, Fields)], path: &Path, way: &Way, start: f64) -> Vec<Found> {
    // Not at a time without an updraft of the storm
    let these: Vec<_> = fields.iter().filter(|(t, _)| *t >= start && way.iter().any(|w| (w.0 - t).abs() <= 300.0)).collect();
    side_by_side(&these, 8, None, |(t, fields)| rotation_in(*t, fields, path, way_at(way, *t))).into_iter().flatten().collect()
}

fn rotation_in(t: f64, Fields { grid, uh25, uh03, ground }: &Fields, path: &Path, at: (f64, f64)) -> Option<Found> {
    let there = moved(path.at(t), at);
    let (x, y) = grid.place(there.0, there.1);
    let part = Part::around(x, y, (2.0 * REACH_KM / grid.dx_km).ceil() as usize, grid.nx, grid.ny)?;
    let (uh25, uh03, ground) = (uh25.cut(&part), uh03.cut(&part), ground.cut(&part));
    // km from the way, and from the edge of the grid in cells
    let off = |i: usize, j: usize| {
        let cell = grid.cell(part.i0 + i, part.j0 + j);
        path.offset(t, cell.0, cell.1)
    };
    let edge = |i: usize, j: usize| {
        let (i, j) = (part.i0 + i, part.j0 + j);
        i.min(j).min(grid.nx - 1 - i).min(grid.ny - 1 - j)
    };
    let small = grid.nx.min(grid.ny) / 8;
    let up = |v: &Plane| v.map(|v| v.max(0.0));
    let mut both = up(&uh25);
    both.v.iter_mut().zip(&up(&uh03).v).for_each(|(a, b)| *a += b);
    let field = both.mean(odd_cells(1.5, grid.dx_km));
    let cells: Vec<(usize, usize, f64, f64)> = (0..field.ny)
        .flat_map(|j| (0..field.nx).map(move |i| (i, j)))
        .map(|(i, j)| {
            let (e, n) = off(i, j);
            (i, j, e, n)
        })
        .collect();
    let mut best = (0.0, 0, 0);
    for &(i, j, e, n) in cells.iter().filter(|c| edge(c.0, c.1) >= EDGE_CELLS.min(small)) {
        let away = (e - at.0).hypot(n - at.1);
        let worth = field.at(i, j) * (-(away / (0.5 * REACH_KM)).powi(2)).exp();
        if away <= REACH_KM && worth > best.0 {
            best = (worth, i, j);
        }
    }
    let (top, middle) = (field.at(best.1, best.2), off(best.1, best.2));
    if best.0 <= 0.0 || top < KEEP_UH {
        return None;
    }
    let (mut total, mut east, mut north) = (0.0, 0.0, 0.0);
    for &(i, j, e, n) in &cells {
        let value = field.at(i, j);
        if value >= 0.4 * top && (e - middle.0).hypot(n - middle.1) <= 2.5 {
            total += value;
            east += value * e;
            north += value * n;
        }
    }
    let (east, north) = (east / total, north / total);
    let vortex = up(&ground).mean(odd_cells(1.0, grid.dx_km));
    let ground = ground.map(f32::abs).mean(odd_cells(2.0, grid.dx_km));
    let (mut below, mut close, mut low) = (0.0f64, 0.0f64, (0.0, 0.0, 0.0));
    for &(i, j, e, n) in &cells {
        let away = (e - east).hypot(n - north);
        if away <= 3.0 {
            below = below.max(uh03.at(i, j));
            close = close.max(ground.at(i, j));
        }
        if away <= REACH_KM && edge(i, j) >= VORTEX_EDGE_CELLS.min(small) && vortex.at(i, j) > low.0 {
            low = (vortex.at(i, j), e - east, n - north);
        }
    }
    Some(Found { t, east, north, uh: top, uh03: below, ground: close, low })
}

/// Rotation near the ground, 0 to 1: 0-3 km helicity and the vorticity of the lowest level, each over about five minutes and
/// as a part of its own largest value.
fn low_strength(found: &[Found], counts: impl Fn(f64) -> f64) -> Vec<(f64, f64)> {
    let part = |of: fn(&Found) -> f64| -> Vec<f64> {
        let values: Vec<f64> = (0..found.len())
            .map(|n| {
                let near = &found[n.saturating_sub(1)..(n + 2).min(found.len())];
                near.iter().map(of).sum::<f64>() / near.len() as f64 * counts(found[n].t)
            })
            .collect();
        let most = values.iter().copied().fold(1e-9, f64::max);
        values.into_iter().map(|v| 0.5 * v / most).collect()
    };
    let (helicity, ground) = (part(|f| f.uh03), part(|f| f.ground));
    found.iter().zip(helicity).zip(ground).map(|((f, a), b)| (f.t, a + b)).collect()
}

/// (km east, km north): where the strongest rotation at the ground is from the updraft's, on average with the strong times
/// counting most. In a supercell it is to the rear, and it can form several kilometres off.
fn low_shift(found: &[Found], first: f64, last: f64) -> (f64, f64) {
    let rows: Vec<_> = found.iter().filter(|f| f.t >= first && f.t <= last && f.low.0 > 0.0).map(|f| f.low).collect();
    let total: f64 = rows.iter().map(|r| r.0 * r.0).sum();
    if total <= 0.0 {
        return (0.0, 0.0);
    }
    let (x, y) = (rows.iter().map(|r| r.1 * r.0 * r.0).sum::<f64>() / total, rows.iter().map(|r| r.2 * r.0 * r.0).sum::<f64>() / total);
    let part = (LOW_KM / x.hypot(y).max(1e-9)).min(1.0);
    (x * part, y * part)
}

/// The strong vortices at the ground that stay for a while, the strongest first.
///
/// Each goes on the track that would be nearest to it by now, not on the one that ended nearest to it: a strong vortex that
/// moves past a place where a weak one was a few minutes ago would take that one's track.
fn tracks_at_ground(looks: &[Look], vortices: &[Vec<(f64, f64, f64)>], own: &Path) -> Vec<Value> {
    type Row = (f64, f64, (f64, f64));   // time, 1/s, (lat, lon)
    let mut tracks: Vec<Vec<Row>> = Vec::new();
    let step = median(&looks.windows(2).map(|p| p[1].t - p[0].t).chain([120.0]).collect::<Vec<_>>());
    let gap = 240f64.max(1.5 * step);
    let km = |a: (f64, f64), b: (f64, f64)| {
        let off = apart(a, b);
        off.0.hypot(off.1)
    };
    let by_now = |track: &[Row], t: f64| {
        let last = track[track.len() - 1];
        let first = track.iter().find(|r| last.0 - r.0 <= gap).unwrap_or(&last);
        let seconds = last.0 - first.0;
        if seconds < 60.0 {
            return last.2;
        }
        let way = apart(first.2, last.2);
        let ahead = (t - last.0) / seconds;
        moved(last.2, (way.0 * ahead, way.1 * ahead))
    };
    for (look, found) in looks.iter().zip(vortices) {
        for &(value, lat, lon) in found {
            let here = (lat, lon);
            let mut best: Option<(f64, usize)> = None;
            for (n, track) in tracks.iter().enumerate() {
                let last = track[track.len() - 1];
                let seconds = look.t - last.0;
                if seconds > 0.0 && seconds <= gap && km(here, last.2) <= 1.0 + 0.04 * seconds {
                    let away = km(here, by_now(track, look.t));
                    if best.is_none_or(|b| away < b.0) {
                        best = Some((away, n));
                    }
                }
            }
            match best {
                Some((_, n)) => tracks[n].push((look.t, value, here)),
                None => tracks.push(vec![(look.t, value, here)]),
            }
        }
    }
    let peak = |track: &[Row]| track[largest(&track.iter().map(|r| r.1).collect::<Vec<_>>())];
    tracks.retain(|t| t[t.len() - 1].0 - t[0].0 >= VORTEX_S && peak(t).1 >= VORTEX_LEAST);
    tracks.sort_by(|a, b| peak(b).1.total_cmp(&peak(a).1));
    tracks
        .iter()
        .take(12)
        .map(|track| {
            let top = peak(track);
            let off = own.offset(top.0, top.2.0, top.2.1);
            json!({
                "first": iso(track[0].0), "last": iso(track[track.len() - 1].0),
                "peak": { "time": iso(top.0), "per_s": round(top.1, 4), "lat": round(top.2.0, 4), "lon": round(top.2.1, 4) },
                "own_storm": off.0.hypot(off.1) <= REACH_KM,
            })
        })
        .collect()
}

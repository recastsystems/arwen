//! Finds and ranks the storms of a finished forecast.
//!
//! Every five minutes the rotating updrafts are the local maxima of 2-5 km updraft helicity as a 3 km mean. They are linked
//! into tracks ([`crate::tracks`]); each track gets a score of 0 to 100: 70 for its strength, as a part of the strongest one
//! of the same forecast, and 30 for its life. When the files have the maxima of every step they are used, else the winds of
//! the output time. The same is done for updrafts that turn the other way, always from the winds: no file has their maxima.

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde::Deserialize;
use serde_json::{Value, json};

use crate::fields::{
    Frame, Grid, Part, Plane, State, compass, files_at_once, frame_time, guarded, iso, mean, median, parse_time,
    percentile, round, side_by_side, smooth_uh,
};
use crate::tracks::{
    Linker, NEAR_KM, Point, Swath, best_window, largest, middle_motion, motion_of, place_at, places, running, smooth,
    strong_from, strongest_third,
};

#[derive(Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Settings {
    /// 2-5 km updraft helicity (m2/s2, 3 km mean) a storm must reach.
    pub min_uh: f64,
    /// It is followed while it has at least this much.
    pub keep_uh: f64,
    pub min_minutes: f64,
    /// Shortest strong phase left when the forecast's start and end and the edges of its grid are cut off.
    pub min_mature_minutes: f64,
    /// Storms of the forecast's first minutes are its spin-up.
    pub skip_first_minutes: f64,
    /// Output more often than this is grouped.
    pub step_minutes: f64,
    /// A storm may be missing this long: weak for a while, or missing files.
    pub max_gap_minutes: f64,
    /// Updrafts nearer to each other are one storm.
    pub separation_km: f64,
    /// The strong phase has at least this part of the peak's helicity.
    pub mature_fraction: f64,
    /// This part of the score is for strength, the rest for life.
    pub intensity_share: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            min_uh: 75.0,
            keep_uh: 30.0,
            min_minutes: 30.0,
            min_mature_minutes: 20.0,
            skip_first_minutes: 45.0,
            step_minutes: 5.0,
            max_gap_minutes: 20.0,
            separation_km: 12.0,
            mature_fraction: 0.5,
            intensity_share: 0.7,
        }
    }
}

/// Of the 70 for strength: rotation in the middle of the storm, near the ground, and the updraft.
const STRENGTH: (f64, f64, f64) = (37.0, 24.0, 9.0);
/// A storm that lives this long has all the points for its life.
const LONG_LIFE_MINUTES: f64 = 180.0;
/// With output further apart than this the places come from the output time: the maximum since the last one is a long swath.
const SWATH_S: f64 = 360.0;
/// The hour with the most rotation near the ground.
const BEST_S: f64 = 3600.0;
/// So long before its first and after its last point a storm's path goes on.
const PATH_MORE_S: f64 = 2700.0;
/// Of two storms whose paths are nearer than this for half of the time, the nest of the better one has both.
const SAME_NEST_KM: f64 = 0.35 * 45.0;
/// m/s relative to the storm; with less low-level air towards it there is no inflow side.
const INFLOW_LEAST: f64 = 5.0;
/// With winds that agree less than this (1: all the same way) it is not clear where the air comes from.
const INFLOW_STEADY: f64 = 0.7;
/// The air a storm feeds on is looked for this far from it, and is within so many K of the best that comes towards it.
const INFLOW_KM: (f64, f64) = (8.0, 25.0);
const WARM_AIR_K: f64 = 8.0;
/// dBZ at the ground: a storm's core and hook, looked for this near to its rotation.
const STRONG_ECHO: f64 = 45.0;
const ECHO_KM: f64 = 8.0;
/// The inflow is worked out for so many of the best storms (and for those asked for).
const INFLOW_STORMS: usize = 12;
/// A place the user names is the storm within this distance and time, else one of its own that goes with the others.
const ASKED: (f64, f64) = (25.0, 1200.0);

struct Run {
    files: Vec<(f64, PathBuf)>,
    grid: Grid,
    dx: f64,
    dx_km: f64,
    interval_s: f64,
    /// +1 north of the equator, -1 south of it: positive rotation is a cyclone's.
    turn: f64,
    maxima: bool,
    levels: AtomicUsize,
    /// PHB of the whole grid, which stays; None when it would take much memory.
    base: Option<Vec<f32>>,
    /// How storms move here, cells per second.
    usual: (f64, f64),
}

impl Run {
    fn first(&self) -> f64 {
        self.files[0].0
    }
    fn last(&self) -> f64 {
        self.files[self.files.len() - 1].0
    }
}

/// What one step of the forecast has: the updrafts of both senses, and what the linking needs of its fields.
struct Step {
    cyclonic: View,
    other: View,
    strongest: f64,
}

struct View {
    t: f64,
    updrafts: Vec<Point>,
    swath: Option<[Plane; 3]>,
}

struct Storm {
    points: Vec<Point>,
    sign: f64,
    mature: (usize, usize),
    parts: [f64; 4],
    score: f64,
    asked: Option<usize>,
    /// Every place that means this storm.
    asked_all: Vec<usize>,
    by_hand: bool,
}

pub fn run(request: &Value) -> Result<Value, String> {
    let settings: Settings = match &request["settings"] {
        Value::Null => Settings::default(),
        given => serde_json::from_value(given.clone()).map_err(|e| format!("settings: {e}"))?,
    };
    let edge_km = request["edge_km"].as_f64().unwrap_or(34.0);
    let mut unreadable = Vec::new();
    let mut run = open(request, &mut unreadable)?;
    let (tracks, strongest) = tracks_of(&run, &settings, &mut unreadable)?;
    let mut storms: Vec<Storm> = tracks
        .into_iter()
        .map(|(points, sign)| {
            let mature = mature_phase(&points, &settings);
            Storm { points, sign, mature, parts: [0.0; 4], score: 0.0, asked: None, asked_all: Vec::new(), by_hand: false }
        })
        .collect();
    score(&run, &mut storms, &settings, edge_km);
    storms.sort_by(|a, b| {
        b.score.total_cmp(&a.score).then(a.points[0].t.total_cmp(&b.points[0].t)).then(a.points[0].x.total_cmp(&b.points[0].x))
    });
    let motions: Vec<_> = storms.iter().take(12).filter_map(|s| motion_of(&s.points, 1e6)).collect();
    if !motions.is_empty() {
        run.usual = middle_motion(&motions);
    }
    let found = storms.len();
    asked_for(&run, &mut storms, request)?;

    let windows: Vec<_> = storms.iter().map(|s| Window::of(&run, s, &settings, edge_km)).collect();
    let covered = covered(&run, &storms, &windows);
    let wanted: Vec<usize> = (0..storms.len()).filter(|&n| n < INFLOW_STORMS || storms[n].asked.is_some()).collect();
    let inflows = side_by_side(&wanted, 8, None, |&n| inflow(&run, &storms[n], &windows[n]));
    let mut inflow_of = vec![Value::Null; storms.len()];
    for (n, inflow) in wanted.into_iter().zip(inflows) {
        inflow_of[n] = inflow;
    }
    let name = |n: usize| if n < found { format!("S{}", n + 1) } else { format!("P{}", n - found + 1) };
    let rows: Vec<Value> = storms
        .iter()
        .enumerate()
        .map(|(n, storm)| {
            let mut row = tell(&run, storm, &windows[n]);
            row["id"] = json!(name(n));
            row["covered_by"] = json!(covered[n].map(name));
            row["inflow"] = inflow_of[n].take();
            row
        })
        .collect();
    Ok(json!({
        "schema": "gpuwm.hunt-storms.v1",
        "forecast": {
            "domain": request["domain"].as_u64().unwrap_or(1), "dx_m": round(run.dx, 2), "nx": run.grid.nx, "ny": run.grid.ny,
            "files": run.files.len(), "first": iso(run.first()), "last": iso(run.last()), "interval_s": run.interval_s,
            "maxima": run.maxima, "hemisphere": if run.turn < 0.0 { "south" } else { "north" },
        },
        "settings": {
            "min_uh": settings.min_uh, "min_minutes": settings.min_minutes, "edge_km": edge_km,
            "points": { "strength": round(100.0 * settings.intensity_share, 1), "lifetime": round(100.0 * (1.0 - settings.intensity_share), 1) },
        },
        "strongest_uh_2_5km_m2s2": round(strongest, 1),
        "unreadable": unreadable,
        "storms": rows,
    }))
}

/// The files of a request with their times, oldest first.
pub fn files_of(request: &Value) -> Result<Vec<(f64, PathBuf)>, String> {
    let mut files: Vec<(f64, PathBuf)> = request["files"]
        .as_array()
        .ok_or("the request has no files")?
        .iter()
        .filter_map(|f| f.as_str().map(PathBuf::from))
        .filter_map(|f| Some((frame_time(&f)?, f)))
        .collect();
    files.sort_by(|a, b| a.0.total_cmp(&b.0));
    files.dedup_by(|a, b| a.0 == b.0);
    Ok(files)
}

fn file_name(path: &std::path::Path) -> String {
    path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

fn open(request: &Value, unreadable: &mut Vec<String>) -> Result<Run, String> {
    let files = files_of(request)?;
    if files.len() < 3 {
        let have = if files.len() == 1 { "1 output file".into() } else { format!("{} output files", files.len()) };
        return Err(format!("the forecast has {have}; at least 3 are needed to follow a storm"));
    }
    let mut why = String::new();
    for (_, path) in &files {
        let opened = guarded(|| {
            let frame = Frame::open(path)?;
            let small = frame.nx * frame.ny * (frame.nz + 1) < 100_000_000;
            let base = if small { Some(frame.levels("PHB", 0, frame.nz + 1, &frame.whole(), (0, 0))?) } else { None };
            Ok((frame.grid()?, frame.dx, frame.nz + 1, frame.has("UP_HELI_MAX"), base))
        });
        match opened {
            Ok((grid, dx, levels, maxima, base)) => {
                let steps: Vec<f64> = files.windows(2).map(|p| p[1].0 - p[0].0).collect();
                let turn = if grid.south() { -1.0 } else { 1.0 };
                let interval_s = median(&steps);
                let usual = (12.0 / dx, turn * 5.0 / dx);   // Towards the pole on both halves of the globe
                return Ok(Run { grid, dx, dx_km: dx / 1000.0, interval_s, turn, maxima, levels: levels.into(), base, files, usual });
            }
            Err(error) => {
                if why.is_empty() {
                    why = format!("{}: {error}", file_name(path));
                }
                unreadable.push(file_name(path));
            }
        }
    }
    Err(format!("none of the forecast's output files can be read ({why})"))
}

type Tracks = Vec<(Vec<Point>, f64)>;

/// The tracks of both senses (+1: cyclones of this half of the globe), and the strongest rotation anywhere.
fn tracks_of(run: &Run, settings: &Settings, unreadable: &mut Vec<String>) -> Result<(Tracks, f64), String> {
    let often = run.interval_s <= SWATH_S && run.maxima;
    let mut groups: Vec<Vec<&(f64, PathBuf)>> = Vec::new();
    let mut key = f64::NEG_INFINITY;
    for file in &run.files {
        let now = if often { ((file.0 - run.first()) / (60.0 * settings.step_minutes)).ceil() } else { file.0 };
        if now > key || groups.is_empty() {
            groups.push(Vec::new());
            key = now;
        }
        groups.last_mut().expect("there is one").push(file);
    }
    let mut linkers = [0; 2].map(|_| Linker::new(run.dx, run.interval_s, 60.0 * settings.max_gap_minutes));
    let (mut readable, mut strongest) = (0, 0.0f64);
    let mut why = String::new();
    // In lots, so that the fields of a long forecast on a large grid never stand in the memory together. The first file alone:
    // it says how many levels are needed
    let (first, rest) = groups.split_at(1.min(groups.len()));
    let mut before = 0;
    for lot in std::iter::once(first).chain(rest.chunks(16)) {
        let at_once = files_at_once(run.grid.nx * run.grid.ny, run.levels.load(Ordering::Relaxed));
        let steps = side_by_side(lot, at_once, Some((before, groups.len())), |group| read_step(run, settings, group, often));
        before += lot.len();
        for (step, bad) in steps {
            for (name, error) in bad {
                if why.is_empty() {
                    why = format!("{name}: {error}");
                }
                if !unreadable.contains(&name) {
                    unreadable.push(name);
                }
            }
            let Some(step) = step else { continue };   // A gap, which the tracks step over
            readable += 1;
            strongest = strongest.max(step.strongest);
            for (linker, view) in linkers.iter_mut().zip([step.cyclonic, step.other]) {
                let swath = view.swath.as_ref().map(|[uh25, uh03, w]| Swath { uh25, uh03, w });
                linker.step(view.t, view.updrafts, swath);
            }
        }
    }
    if readable < 3 {
        return Err(format!("fewer than 3 of the forecast's output files can be read ({why})"));
    }
    let [cyclonic, other] = linkers.map(|l| l.tracks);
    // The maxima of every step are higher than what the winds of the output times say: by so much, in the storms that have both
    let more = |of: fn(&Point) -> f64, now: fn(&Point) -> f64| {
        let shares: Vec<f64> = cyclonic
            .iter()
            .chain(&other)
            .flatten()
            .filter(|p| p.maxima && p.uh25 >= settings.min_uh && now(p) >= 0.5 * settings.keep_uh)
            .map(|p| of(p) / now(p))
            .collect();
        if shares.len() < 5 { 1.0 } else { median(&shares).clamp(1.0, 3.0) }
    };
    let (more25, more03) = (more(|p| p.uh25, |p| p.now), more(|p| p.uh03, |p| p.now03));
    let mut tracks = Tracks::new();
    for (mut points, sign) in cyclonic.into_iter().map(|t| (t, 1.0)).chain(other.into_iter().map(|t| (t, -1.0))) {
        // Air turns the other way beside every strong updraft. What turns the other way and has a stronger cyclonic updraft
        // at it most of its time is only the flank of that one, no storm
        let flank = points.iter().filter(|p| p.other > p.now).count();
        if points.len() < 2 || sign < 0.0 && 2 * flank > points.len() {
            continue;
        }
        for p in points.iter_mut().filter(|p| !p.maxima) {
            p.uh25 *= more25;
            p.uh03 *= more03;
        }
        tracks.push((points, sign));
    }
    Ok((tracks, strongest))
}

type Bad = Vec<(String, String)>;

/// One step: the maxima since the last one from all of its files, the winds of the last file that can be read.
fn read_step(run: &Run, settings: &Settings, group: &[&(f64, PathBuf)], often: bool) -> (Option<Step>, Bad) {
    let mut bad = Bad::new();
    let mut maxima: Option<([Plane; 3], bool)> = None;   // (UP_HELI_MAX, UP_HELI_MAX03, W_UP_MAX), whether it has the second
    let mut echo: Option<Plane> = None;
    let mut last: Option<(f64, Frame)> = None;
    for (t, path) in group {
        let read = guarded(|| {
            let frame = Frame::open(path)?;
            if (frame.nx, frame.ny) != (run.grid.nx, run.grid.ny) {
                return Err("its grid is another one than the first file's".into());
            }
            let maxima = if run.maxima {
                let deep = frame.has("UP_HELI_MAX03");
                let of = |name: &str| if frame.has(name) { frame.plane(name) } else { Ok(Plane::new(frame.nx, frame.ny)) };
                Some(([of("UP_HELI_MAX")?, of("UP_HELI_MAX03")?, of("W_UP_MAX")?], deep))
            } else {
                None
            };
            Ok((maxima, frame.echo()?, frame))
        });
        match read {
            Ok((new, new_echo, frame)) => {
                match (&mut maxima, new) {
                    (Some((all, _)), Some((new, _))) => all.iter_mut().zip(&new).for_each(|(a, b)| a.raise(b)),
                    (_, new) => maxima = new,
                }
                match &mut echo {
                    Some(echo) => echo.raise(&new_echo),
                    None => echo = Some(new_echo),
                }
                last = Some((*t, frame));
            }
            Err(error) => bad.push((file_name(path), error)),
        }
    }
    let (Some((end, frame)), Some(echo)) = (last, echo) else { return (None, bad) };
    let state = match guarded(|| frame.state(&frame.whole(), run.turn, &run.levels, run.base.as_deref())) {
        Ok(state) => state,
        Err(error) => {
            bad.push((group.last().map(|f| file_name(&f.1)).unwrap_or_default(), error));
            return (None, bad);
        }
    };
    drop(frame);
    let step = views(run, settings, state, maxima, &echo, group[0].0, end, often);
    (Some(step), bad)
}

#[allow(clippy::too_many_arguments)]
fn views(run: &Run, settings: &Settings, state: State, maxima: Option<([Plane; 3], bool)>, echo: &Plane, first: f64, end: f64, often: bool) -> Step {
    let half = |field: &Plane, sign: f32| smooth_uh(&field.map(|v| (sign * v).max(0.0)), run.dx_km);
    let now25 = [half(&state.uh25, 1.0), half(&state.uh25, -1.0)];
    let now03 = [half(&state.uh03, 1.0), half(&state.uh03, -1.0)];
    let wind = (state.u06.mean(25), state.v06.mean(25));
    // gpuwm folds its maxima in the sense of each hemisphere's cyclones, WRF always the northern one: south of the equator
    // the winds of the same time say which it is
    let of_cyclones = run.turn > 0.0 || maxima.as_ref().is_none_or(|(all, _)| {
        let agrees = |now: &Plane| all[0].v.iter().zip(&now.v).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum::<f64>();
        agrees(&now25[0]) >= agrees(&now25[1])
    });
    let updraft = match &maxima {
        Some((all, _)) => {
            let mut w = state.w.clone();
            w.raise(&all[2]);
            w
        }
        None => state.w.clone(),
    };
    let view = |side: usize| {
        let sign = [1.0f32, -1.0][side];
        let has = maxima.as_ref().filter(|_| (side == 0) == of_cyclones);
        // The maximum since the last output is, on average, from the middle of that time
        let t = if often && has.is_some() { (end - (end - first + run.interval_s) / 2.0).max(run.first()) } else { end };
        let with = |now: &Plane, max: Option<&Plane>| match max {
            Some(max) if often => smooth_uh(max, run.dx_km),
            Some(max) => {
                let mut both = now.map(|v| (sign * v).max(0.0));
                both.raise(max);
                smooth_uh(&both, run.dx_km)
            }
            None => half(now, sign),
        };
        let uh25 = with(&state.uh25, has.map(|(all, _)| &all[0]));
        let uh03 = with(&state.uh03, has.filter(|(_, deep)| *deep).map(|(all, _)| &all[1]));
        let ground = state.ground.map(|v| sign * v);
        let seen = Seen {
            places: if often && has.is_some() { &uh25 } else { &now25[side] },
            uh25: &uh25,
            uh03: &uh03,
            w: &updraft,
            echo,
            ground: &ground,
            now: [&now25[side], &now03[side], &now25[1 - side]],
            wind: (&wind.0, &wind.1),
            maxima: has.is_some(),
        };
        let updrafts = seen.updrafts(t, run.dx_km, settings);
        let swath = (has.is_some() && !often).then(|| [uh25, uh03, updraft.clone()]);
        View { t, updrafts, swath }
    };
    let (cyclonic, other) = (view(0), view(1));
    let strongest = [&cyclonic, &other].iter().flat_map(|v| &v.updrafts).map(|p| p.uh25).fold(0.0, f64::max);
    let strongest = strongest.max(now25[0].top().0).max(now25[1].top().0);
    Step { cyclonic, other, strongest }
}

/// The fields of one step in one sense.
struct Seen<'a> {
    places: &'a Plane,
    uh25: &'a Plane,
    uh03: &'a Plane,
    w: &'a Plane,
    echo: &'a Plane,
    ground: &'a Plane,
    /// From the winds of the output time: 2-5 km, 0-3 km, and 2-5 km of what turns the other way.
    now: [&'a Plane; 3],
    wind: (&'a Plane, &'a Plane),
    maxima: bool,
}

impl Seen<'_> {
    /// The rotating updrafts, the strongest first, and what is within [`NEAR_KM`] of them.
    fn updrafts(&self, t: f64, dx_km: f64, settings: &Settings) -> Vec<Point> {
        let reach = settings.separation_km / dx_km;
        let window = 2 * (reach / 2.0).round_ties_even().max(1.0) as usize + 1;
        let mut cells: Vec<(f64, f64)> = Vec::new();
        let mut found = Vec::new();
        for (value, i, j) in self.places.peaks(window, settings.keep_uh) {
            if cells.iter().any(|c| (c.0 - i as f64).powi(2) + (c.1 - j as f64).powi(2) < reach * reach) {
                continue;   // Part of a stronger one
            }
            cells.push((i as f64, j as f64));
            let (x, y) = centre(self.places, i, j, dx_km);
            let near = |field: &Plane| field.near(x, y, NEAR_KM / dx_km);
            found.push(Point {
                t,
                x,
                y,
                size: radius(self.places, i, j, value, dx_km),
                uh25: near(self.uh25),
                uh03: near(self.uh03),
                found: near(self.uh25),
                w: near(self.w),
                refl: near(self.echo),
                vort: near(self.ground),
                now: near(self.now[0]),
                now03: near(self.now[1]),
                other: near(self.now[2]),
                wind: (self.wind.0.at(i, j), self.wind.1.at(i, j)),
                maxima: self.maxima,
            });
        }
        found
    }
}

/// The middle of the updraft with its maximum at (i, j), between the cells: the mean place of its helicity within a few km,
/// found in a few steps so that it does not lean to the cell of the maximum.
fn centre(field: &Plane, i: usize, j: usize, dx_km: f64) -> (f64, f64) {
    const WIDTH_KM: f64 = 4.0;
    let far = ((2.0 * WIDTH_KM / dx_km).ceil() as usize).max(2);
    let floor = 0.2 * field.at(i, j);
    let (mut x, mut y) = (i as f64, j as f64);
    for _ in 0..12 {
        let (mut total, mut sx, mut sy) = (0.0, 0.0, 0.0);
        for b in j.saturating_sub(far)..(j + far + 1).min(field.ny) {
            for a in i.saturating_sub(far)..(i + far + 1).min(field.nx) {
                let more = field.at(a, b) - floor;
                if more > 0.0 {
                    let away = (a as f64 - x).powi(2) + (b as f64 - y).powi(2);
                    let weight = more * (-away * (dx_km / WIDTH_KM).powi(2)).exp();
                    total += weight;
                    sx += weight * a as f64;
                    sy += weight * b as f64;
                }
            }
        }
        (x, y) = (sx / total, sy / total);
    }
    (x, y)
}

/// How far (km, 12 at most) the updraft with its maximum at (i, j) reaches: the farthest cell joined to it with 30 % of it.
fn radius(field: &Plane, i: usize, j: usize, value: f64, dx_km: f64) -> f64 {
    const MOST_KM: f64 = 12.0;
    let far = (MOST_KM / dx_km).ceil() as usize;
    let part = Part {
        i0: i.saturating_sub(far),
        i1: (i + far + 1).min(field.nx),
        j0: j.saturating_sub(far),
        j1: (j + far + 1).min(field.ny),
    };
    let cells = field.cut(&part).joined(i - part.i0, j - part.j0, 0.3 * value, false);
    let off = |c: &(usize, usize)| ((c.0 + part.i0) as f64 - i as f64).hypot((c.1 + part.j0) as f64 - j as f64);
    ((cells.iter().map(off).fold(0.0, f64::max) + 0.5) * dx_km).min(MOST_KM)
}

// --- how good a storm is ---

/// (first, last) point of the time around the peak with at least `mature_fraction` of it; one weaker time in between does
/// not end it.
fn mature_phase(points: &[Point], settings: &Settings) -> (usize, usize) {
    let values = running(&points.iter().map(|p| p.uh25).collect::<Vec<_>>());
    let peak = largest(&values);
    let floor = settings.keep_uh.max(settings.mature_fraction * values[peak]);
    let strong = |n: usize| values.get(n).is_some_and(|v| *v >= floor);
    let (mut first, mut last) = (peak, peak);
    while first > 0 && (strong(first - 1) || first > 1 && strong(first - 2)) {
        first -= 1;
    }
    while last + 1 < values.len() && (strong(last + 1) || strong(last + 2)) {
        last += 1;
    }
    (first, last)
}

/// Why a storm is too weak or too short for a nest.
fn too_small(storm: &Storm, settings: &Settings) -> Option<String> {
    let peak = storm.points.iter().map(|p| p.uh25).fold(0.0, f64::max);
    let minutes = (storm.points[storm.points.len() - 1].t - storm.points[0].t) / 60.0;
    if peak < settings.min_uh {
        Some(format!("its rotation is weak: {peak:.0} m2/s2, at least {}", settings.min_uh))
    } else if minutes < settings.min_minutes {
        Some(format!("it lasts {minutes:.0} minutes, at least {}", settings.min_minutes))
    } else {
        None
    }
}

fn strong_minutes(points: &[Point], settings: &Settings) -> f64 {
    let floor = 0.5 * settings.min_uh;
    points.windows(2).filter(|p| p[0].uh25.min(p[1].uh25) >= floor).map(|p| (p[1].t - p[0].t) / 60.0).sum()
}

/// 0 to 100. Strength counts as a part of the strongest one of the same forecast: in an outbreak all of the best ones are
/// far above any fixed number, and would be the same. Only storms that can get a nest are that strongest one.
fn score(run: &Run, storms: &mut [Storm], settings: &Settings, edge_km: f64) {
    let values: Vec<[f64; 4]> = storms
        .iter()
        .map(|s| [|p: &Point| p.uh25, |p: &Point| p.uh03, |p: &Point| p.vort, |p: &Point| p.w].map(|of| strongest_third(s.points.iter().map(of)).max(0.0)))
        .collect();
    // The strongest cyclones that can have a nest are the measure, also for what turns the other way
    let mut able: Vec<bool> = storms.iter().map(|s| Window::of(run, s, settings, edge_km).fit.is_none()).collect();
    if storms.iter().zip(&able).any(|(s, able)| *able && s.sign > 0.0) {
        storms.iter().zip(&mut able).for_each(|(s, able)| *able &= s.sign > 0.0);
    }
    let any = able.contains(&true);
    let mut most = [0.0f64; 4];
    for (own, able) in values.iter().zip(&able) {
        if *able || !any {
            most.iter_mut().zip(own).for_each(|(m, v)| *m = m.max(*v));
        }
    }
    let share = settings.intensity_share.clamp(0.0, 1.0);
    let unit = 100.0 * share / (STRENGTH.0 + STRENGTH.1 + STRENGTH.2);
    for (storm, own) in storms.iter_mut().zip(&values) {
        let part = |n: usize| if most[n] > 0.0 { (own[n] / most[n]).min(1.0) } else { 0.0 };
        storm.parts = [
            unit * STRENGTH.0 * part(0),
            unit * STRENGTH.1 * (0.7 * part(1) + 0.3 * part(2)),
            unit * STRENGTH.2 * part(3),
            100.0 * (1.0 - share) * (strong_minutes(&storm.points, settings) / LONG_LIFE_MINUTES).min(1.0),
        ];
        storm.score = storm.parts.iter().sum();
    }
}

/// The time a nest can have of a storm.
struct Window {
    /// Why it gets no nest.
    fit: Option<String>,
    strong_from: Option<f64>,
    /// The hour with the most rotation near the ground, well inside the grid when there is so much of it.
    best: Option<(f64, f64)>,
    /// So far (km) it stays from the edge of the grid for the shortest time a nest needs, and which edge that is.
    edge: (f64, &'static str),
    /// The longest part of its life in which it is as far from the edges as its nest needs.
    inside: Option<(f64, f64)>,
}

impl Window {
    fn of(run: &Run, storm: &Storm, settings: &Settings, edge_km: f64) -> Window {
        let points = &storm.points;
        let (first, last) = (points[0].t, points[points.len() - 1].t);
        let earliest = run.first() + 60.0 * settings.skip_first_minutes;
        let least = if storm.by_hand { 60.0 } else { 60.0 * settings.min_mature_minutes };
        let (start, end) = (points[storm.mature.0].t, points[storm.mature.1].t);
        let (mut begin, mut finish) = (start.max(earliest), end.min(run.last()));
        if end - start < least {
            // A short burst: the time around it, as long as the storm was there
            let middle = (start + end) / 2.0;
            begin = earliest.max(first).max(middle - least / 2.0);
            finish = last.min(run.last()).min(middle + least / 2.0);
        }
        let edges = |a: f64, b: f64| -> Vec<(f64, (f64, &'static str))> {
            let times: Vec<f64> = (0..=((b - a).max(0.0) / 60.0) as usize).map(|n| a + 60.0 * n as f64).collect();
            let way = smooth(&places(points), &times, run.usual);
            times.iter().zip(way).map(|(t, (x, y))| (*t, run.grid.edge(x, y))).collect()
        };
        let need = (least / 60.0) as usize;
        // The most it keeps for so long
        let kept = |rows: &[(f64, (f64, &'static str))]| {
            let nearest = |part: &[(f64, (f64, &'static str))]| {
                part.iter().map(|r| r.1).min_by(|a, b| a.0.total_cmp(&b.0)).unwrap_or((0.0, "west"))
            };
            let size = (need + 1).min(rows.len().max(1));
            rows.windows(size).map(nearest).max_by(|a, b| a.0.total_cmp(&b.0)).unwrap_or((0.0, "west"))
        };
        let strong = edges(begin, finish.max(begin));
        let edge = kept(&strong);
        let life = edges(first, last);
        let inside = life.split(|r| r.1.0 < edge_km).filter(|part| !part.is_empty()).max_by_key(|part| part.len());
        let inside = inside.map(|part| (part[0].0, part[part.len() - 1].0));
        let mut out = Window { fit: too_small(storm, settings).filter(|_| !storm.by_hand), strong_from: None, best: None, edge, inside };
        let mut why = None;
        if finish - begin < least {
            why = Some(if start < earliest {
                format!("it is strongest in the forecast's first {} minutes", settings.skip_first_minutes)
            } else {
                "its strong phase is too short".into()
            });
        } else if edge.0 < edge_km {
            let more = ((edge_km - edge.0) / 10.0).ceil() * 10.0;
            why = Some(format!(
                "it is {:.0} km from the {} edge of the forecast's grid while it is strong and its nest needs {edge_km:.0}; a grid {more:.0} km farther {} holds it",
                edge.0.max(0.0), edge.1, edge.1
            ));
        }
        if storm.by_hand {
            out.strong_from = Some(first);
            out.best = Some((first, last));
        } else {
            out.strong_from = strong_from(&points.iter().map(|p| (p.t, p.uh25 + p.uh03)).collect::<Vec<_>>(), 0.0);
            let (from, until) = (earliest.max(first), last.min(run.last()));
            if until - from >= least {
                let since = from.max(out.strong_from.unwrap_or(from).min(until - least));
                let spins = running(&points.iter().map(|p| p.uh03).collect::<Vec<_>>());
                let values: Vec<(f64, f64)> =
                    points.iter().zip(spins).filter(|(p, _)| p.t >= begin.min(since) && p.t <= until).map(|(p, v)| (p.t, v)).collect();
                let (a, b) = best_window(&values, since, until, BEST_S);
                // The longest stretch of it that is far enough from the edges
                let rows = edges(a, b);
                let stretch = rows
                    .split(|r| r.1.0 < edge_km)
                    .max_by_key(|part| part.len())
                    .filter(|part| part.len() > need)
                    .map(|part| (part[0].0, part[part.len() - 1].0));
                out.best = Some(stretch.unwrap_or((a, b)));
            }
        }
        out.fit = out.fit.or(why);
        out
    }
}

/// For each storm the better one whose nest has it too: their paths are close for at least half of its hour.
fn covered(run: &Run, storms: &[Storm], windows: &[Window]) -> Vec<Option<usize>> {
    let mut out: Vec<Option<usize>> = vec![None; storms.len()];
    let good = |n: usize| windows[n].fit.is_none() && !storms[n].by_hand;
    for n in (0..storms.len()).filter(|&n| good(n)) {
        let Some((a, b)) = windows[n].best else { continue };
        out[n] = (0..n).filter(|&m| good(m) && out[m].is_none()).find(|&m| {
            let Some((c, d)) = windows[m].best else { return false };
            let (from, until) = (a.max(c), b.min(d));
            if until - from < 0.5 * (b - a) || until <= from {
                return false;
            }
            let times: Vec<f64> = (0..5).map(|k| from + 0.25 * f64::from(k) * (until - from)).collect();
            let way = |s: &Storm| smooth(&places(&s.points), &times, run.usual);
            let away: Vec<f64> = way(&storms[n]).iter().zip(way(&storms[m])).map(|(p, q)| (p.0 - q.0).hypot(p.1 - q.1)).collect();
            median(&away) * run.dx_km < SAME_NEST_KM
        });
    }
    out
}

/// Marks the storms the user named by a place and a time; a place without one becomes a storm of its own, at the end.
fn asked_for(run: &Run, storms: &mut Vec<Storm>, request: &Value) -> Result<(), String> {
    for (n, at) in request["at"].as_array().into_iter().flatten().enumerate() {
        let (Some(t), Some(lat), Some(lon)) = (at["time"].as_str().and_then(parse_time), at["lat"].as_f64(), at["lon"].as_f64()) else {
            return Err(format!("the place {at} has no time, lat and lon"));
        };
        let here = run.grid.place(lat, lon);
        if !run.grid.holds(here.0, here.1) {
            return Err(format!("{} is outside of the forecast's grid", place_text(lat, lon)));
        }
        if t < run.first() || t > run.last() {
            return Err(format!("the forecast goes from {} to {}, and not to {}", iso(run.first()), iso(run.last()), iso(t)));
        }
        let away = |s: &Storm| {
            let (first, last) = (s.points[0].t, s.points[s.points.len() - 1].t);
            let (x, y) = place_at(&s.points, t);
            let km = (x - here.0).hypot(y - here.1) * run.dx_km;
            (first - ASKED.1 <= t && t <= last + ASKED.1 && km <= ASKED.0).then_some(km)
        };
        let nearest = (0..storms.len()).filter(|&k| !storms[k].by_hand).filter_map(|k| Some((away(&storms[k])?, k))).min_by(|a, b| a.0.total_cmp(&b.0));
        match nearest {
            Some((_, k)) => {
                storms[k].asked.get_or_insert(n + 1);
                storms[k].asked_all.push(n + 1);
            }
            None => {
                let point = |s: f64| Point { t: t + s, x: here.0 + run.usual.0 * s, y: here.1 + run.usual.1 * s, ..Point::default() };
                let points = [-1800.0, 0.0, 1800.0].into_iter().filter(|s| (run.first()..=run.last()).contains(&(t + s))).map(point).collect::<Vec<_>>();
                let mature = (0, points.len() - 1);
                storms.push(Storm { points, sign: 1.0, mature, parts: [0.0; 4], score: 0.0, asked: Some(n + 1), asked_all: vec![n + 1], by_hand: true });
            }
        }
    }
    Ok(())
}

/// `33.58N 97.75W`.
pub fn place_text(lat: f64, lon: f64) -> String {
    format!("{:.2}{} {:.2}{}", lat.abs(), if lat < 0.0 { 'S' } else { 'N' }, lon.abs(), if lon < 0.0 { 'W' } else { 'E' })
}

// --- what is said of a storm ---

/// When the storm was strongest the last time: the peak of its last strong phase. Before that its nest does not end.
fn strongest_last(points: &[Point], settings_share: f64) -> f64 {
    let values = running(&points.iter().map(|p| p.uh25).collect::<Vec<_>>());
    let floor = 50f64.max(settings_share * values[largest(&values)]);
    let strong: Vec<usize> = (0..values.len()).filter(|&n| values[n] >= floor).collect();
    let mut best = strong.first().copied().unwrap_or(largest(&values));
    for pair in strong.windows(2) {
        // One weaker time in between does not end a phase
        if pair[1] - pair[0] > 2 || values[pair[1]] > values[best] {
            best = pair[1];
        }
    }
    points[best].t
}

fn tell(run: &Run, storm: &Storm, window: &Window) -> Value {
    let points = &storm.points;
    let (first, last) = (points[0].t, points[points.len() - 1].t);
    let most = |of: fn(&Point) -> f64| points.iter().map(of).fold(0.0, f64::max);
    let peak = &points[if storm.by_hand { points.len() / 2 } else { largest(&points.iter().map(|p| p.uh25).collect::<Vec<_>>()) }];
    let place = run.grid.latlon(peak.x, peak.y);
    let motion = motion_of(points, 1e6).unwrap_or(run.usual);
    let (u, v) = run.grid.to_earth(peak.x, peak.y, motion.0 * run.dx, motion.1 * run.dx);
    let speed = u.hypot(v);
    let from = (first - PATH_MORE_S).max(run.first());
    let until = (last + PATH_MORE_S).min(run.last());
    let minutes: Vec<f64> = ((from / 60.0).ceil() as i64..=(until / 60.0).floor() as i64).map(|m| 60.0 * m as f64).collect();
    let path: Vec<Value> = minutes
        .iter()
        .zip(smooth(&places(points), &minutes, run.usual))
        .map(|(t, (x, y))| {
            let (lat, lon) = run.grid.latlon(x, y);
            json!([iso(*t), round(lat, 5), round(lon, 5)])
        })
        .collect();
    let track: Vec<Value> = points
        .iter()
        .map(|p| {
            let (lat, lon) = run.grid.latlon(p.x, p.y);
            json!({
                "time": iso(p.t), "lat": round(lat, 4), "lon": round(lon, 4), "uh_2_5km_m2s2": round(p.uh25, 1),
                "uh_0_3km_m2s2": round(p.uh03, 1), "uh_other_way_m2s2": round(p.other, 1), "updraft_ms": round(p.w, 1),
                "reflectivity_dbz": round(p.refl, 1), "vorticity_ground_per_s": round(p.vort, 5),
            })
        })
        .collect();
    let times = |t: Option<(f64, f64)>| t.map(|(a, b)| json!([iso(a), iso(b)]));
    let (from, until) = window.best.unwrap_or((first, last));
    let sizes: Vec<f64> = points.iter().filter(|p| p.size > 0.0 && p.t >= from && p.t <= until).map(|p| p.size).collect();
    json!({
        "id": null, "score": round(storm.score, 1),
        "parts": {
            "strength": round(storm.parts[0], 1), "low_level": round(storm.parts[1], 1), "updraft": round(storm.parts[2], 1),
            "lifetime": round(storm.parts[3], 1),
        },
        "turns": if storm.sign < 0.0 { "other" } else { "cyclonic" }, "sign": storm.sign as i64,
        "asked": storm.asked, "asked_all": storm.asked_all, "by_hand": storm.by_hand, "fit": window.fit, "covered_by": null,
        "first": iso(first), "last": iso(last), "minutes": ((last - first) / 60.0).round() as i64,
        "peak": {
            "time": iso(peak.t), "lat": round(place.0, 4), "lon": round(place.1, 4), "words": crate::sum::words::place(place.0, place.1),
        },
        "most": {
            "uh_2_5km_m2s2": round(most(|p| p.uh25), 1), "uh_0_3km_m2s2": round(most(|p| p.uh03), 1), "updraft_ms": round(most(|p| p.w), 1),
            "reflectivity_dbz": round(most(|p| p.refl), 1), "vorticity_ground_per_s": round(most(|p| p.vort), 5),
        },
        "mature": [iso(points[storm.mature.0].t), iso(points[storm.mature.1].t)],
        "motion": {
            "towards": if speed < 1.0 { Value::Null } else { json!(compass(u, v)) }, "speed_ms": round(speed, 1), "u_ms": round(u, 1), "v_ms": round(v, 1),
        },
        "strong_from": window.strong_from.map(iso), "best": times(window.best), "inside": times(window.inside),
        "strongest_last": iso(if storm.by_hand { peak.t } else { strongest_last(points, 0.5) }),
        "radius_km": round(if sizes.is_empty() { 5.0 } else { percentile(&sizes, 0.8) }, 1),
        "path_error_km": round(path_error(run, points, from, until), 1),
        "edge_km": round(window.edge.0, 1), "edge_side": window.edge.1,
        "inflow": null, "track": track, "path": path,
    })
}

/// How far (km) the rotation is off its smooth path most of the time: what a nest has to have to spare.
fn path_error(run: &Run, points: &[Point], start: f64, end: f64) -> f64 {
    let least = run.dx_km.max(1.5);
    let near: Vec<&Point> = points.iter().filter(|p| p.t >= start - 900.0 && p.t <= end + 900.0).collect();
    if near.len() < 3 {
        return least + 1.5;   // Too few places to say
    }
    let way = smooth(&places(points), &near.iter().map(|p| p.t).collect::<Vec<_>>(), run.usual);
    let off: Vec<f64> = near.iter().zip(way).map(|(p, (x, y))| (p.x - x).hypot(p.y - y) * run.dx_km).collect();
    percentile(&off, 0.9).max(least)
}

// --- where its air comes from ---

/// One direction for all of the storm's best hour, from at most seven files: a box that turned with the wind would swing
/// around its storm. Null when the air is slow, its side is not clear, or the files do not say.
fn inflow(run: &Run, storm: &Storm, window: &Window) -> Value {
    let points = &storm.points;
    let (start, end) = window.best.unwrap_or((points[0].t, points[points.len() - 1].t));
    let way = places(points);
    let ends = smooth(&way, &[start, end], run.usual);
    let seconds = (end - start).max(1.0);
    let motion = ((ends[1].0 - ends[0].0) * run.dx / seconds, (ends[1].1 - ends[0].1) * run.dx / seconds);
    let inside: Vec<usize> = (0..run.files.len()).filter(|&n| run.files[n].0 >= start && run.files[n].0 <= end).collect();
    if inside.is_empty() {
        return Value::Null;
    }
    let count = inside.len().min(7);
    let mut chosen: Vec<usize> =
        (0..count).map(|k| inside[(k as f64 * (inside.len() - 1) as f64 / (count - 1).max(1) as f64).round_ties_even() as usize]).collect();
    chosen.dedup();
    let looks = side_by_side(&chosen, 4, None, |&n| {
        let (x, y) = smooth(&way, &[run.files[n].0], run.usual)[0];
        guarded(|| {
            let frame = Frame::open(&run.files[n].1)?;
            Ok((low_air(run, &frame, x, y, motion)?, core_reach(run, &frame, x, y)?))
        })
    });
    let mut reach = [0.0f64; 4];
    let mut air = Vec::new();
    for (found, core) in looks.into_iter().flatten() {
        air.extend(found);
        reach.iter_mut().zip(core).for_each(|(a, b)| *a = a.max(b));
    }
    if air.is_empty() || 2 * air.len() < chosen.len() {
        return Value::Null;
    }
    let (u, v) = (mean(air.iter().map(|a| a.0)), mean(air.iter().map(|a| a.1)));
    let speed = u.hypot(v);
    let steady = mean(air.iter().map(|a| a.2)) * speed / mean(air.iter().map(|a| a.0.hypot(a.1)));
    if speed < INFLOW_LEAST || steady < INFLOW_STEADY {
        return Value::Null;
    }
    let middle = smooth(&way, &[(start + end) / 2.0], run.usual)[0];
    let (east, north) = run.grid.to_earth(middle.0, middle.1, -u / speed, -v / speed);
    json!({
        "towards_east": round(east, 3), "towards_north": round(north, 3), "from": compass(east, north),
        "speed_ms": round(speed, 1), "steady": round(steady, 2),
        "core_reach_km": { "west": round(reach[0], 1), "east": round(reach[1], 1), "south": round(reach[2], 1), "north": round(reach[3], 1) },
    })
}

/// The air of the lowest kilometre that comes towards the storm, as warm and moist as the best of that: its mean wind
/// relative to the storm along the grid, and how much of it goes the same way (0 to 1). Rain does not rule it out: the
/// inflow often lies under the forward flank.
fn low_air(run: &Run, frame: &Frame, x: f64, y: f64, motion: (f64, f64)) -> Result<Option<(f64, f64, f64)>, String> {
    let Some(part) = Part::around(x, y, (INFLOW_KM.1 / run.dx_km).ceil() as usize, frame.nx, frame.ny) else { return Ok(None) };
    let (nx, cells) = (part.nx(), part.cells());
    let mut count = 12.min(frame.nz + 1);
    let height = loop {
        let mut height = frame.levels("PHB", 0, count, &part, (0, 0))?;
        height.iter_mut().zip(frame.levels("PH", 0, count, &part, (0, 0))?).for_each(|(h, p)| *h = (*h + p) / 9.81);
        let enough = (0..cells).all(|n| height[(count - 1) * cells + n] - height[n] >= 1000.0);
        if enough || count == frame.nz + 1 {
            break height;
        }
        count = (2 * count).min(frame.nz + 1);
    };
    let layers = count - 1;
    let deep = |k: usize, n: usize| (f64::from(height[(k + 1) * cells + n] - height[n]).min(1000.0) - f64::from(height[k * cells + n] - height[n])).max(0.0);
    let layer_mean = |value: &dyn Fn(usize, usize) -> f64| -> Vec<f64> {
        (0..cells)
            .map(|n| {
                let (mut sum, mut total) = (0.0, 0.0);
                for k in 0..layers {
                    let d = deep(k, n);
                    if d > 0.0 {
                        sum += d * value(k, n);
                        total += d;
                    }
                }
                sum / total.max(1.0)
            })
            .collect()
    };
    let (u, v) = (frame.levels("U", 0, layers, &part, (1, 0))?, frame.levels("V", 0, layers, &part, (0, 1))?);
    let row = |n: usize| (n % nx, n / nx);
    let u = layer_mean(&|k, n| {
        let (i, j) = row(n);
        let at = (k * part.ny() + j) * (nx + 1) + i;
        0.5 * f64::from(u[at] + u[at + 1])
    });
    let v = layer_mean(&|k, n| {
        let at = k * nx * (part.ny() + 1) + n;
        0.5 * f64::from(v[at] + v[at + nx])
    });
    let echo = if frame.has("REFL_10CM") { frame.levels("REFL_10CM", 0, 1, &part, (0, 0))? } else { vec![0.0; cells] };
    let mut used: Vec<(usize, f64)> = Vec::new();   // (cell, m/s towards the storm)
    for n in 0..cells {
        let (i, j) = row(n);
        let (e, s) = ((part.i0 + i) as f64 - x, (part.j0 + j) as f64 - y);
        let away = e.hypot(s).max(1e-6);
        let comes = -((u[n] - motion.0) * e + (v[n] - motion.1) * s) / away;
        let km = away * run.dx_km;
        if km >= INFLOW_KM.0 && km <= INFLOW_KM.1 && comes > 2.0 && f64::from(echo[n]) < STRONG_ECHO {
            used.push((n, comes));
        }
    }
    if used.len() >= 12 && frame.has("T") && frame.has("QVAPOR") {
        // About the equivalent potential temperature, K
        let (t, q) = (frame.levels("T", 0, layers, &part, (0, 0))?, frame.levels("QVAPOR", 0, layers, &part, (0, 0))?);
        let energy = layer_mean(&|k, n| f64::from(t[k * cells + n]) + 2500.0 * f64::from(q[k * cells + n]));
        let best = percentile(&used.iter().map(|(n, _)| energy[*n]).collect::<Vec<_>>(), 0.95) - WARM_AIR_K;
        used.retain(|(n, _)| energy[*n] >= best);
    }
    // Twelve cells at 1 km; coarser grids have fewer of them in the ring
    if used.len() < (12.0 / run.dx_km.max(1.0).powi(2)).ceil().max(4.0) as usize {
        return Ok(None);
    }
    let total: f64 = used.iter().map(|r| r.1).sum();
    let (mut a, mut b, mut c, mut d) = (0.0, 0.0, 0.0, 0.0);
    for (n, comes) in used {
        let (weight, u, v) = (comes / total, u[n] - motion.0, v[n] - motion.1);
        let speed = u.hypot(v).max(1e-6);
        a += u * weight;
        b += v * weight;
        c += u / speed * weight;
        d += v / speed * weight;
    }
    Ok(Some((a, b, c.hypot(d))))
}

/// How far the storm's hook and core, and the forward flank next to them, reach from its rotation to the west, east, south
/// and north, km: the strong echo at the ground that is joined to the nearest one.
fn core_reach(run: &Run, frame: &Frame, x: f64, y: f64) -> Result<[f64; 4], String> {
    let far = Part::around(x, y, (ECHO_KM / run.dx_km).ceil() as usize, frame.nx, frame.ny);
    let Some(part) = far.filter(|_| frame.has("REFL_10CM")) else { return Ok([0.0; 4]) };
    let mut echo = Plane { nx: part.nx(), ny: part.ny(), v: frame.levels("REFL_10CM", 0, 1, &part, (0, 0))? };
    let off = |i: usize, j: usize| {
        let km = ((part.i0 + i) as f64 - x) * run.dx_km;
        run.grid.to_earth(x, y, km, ((part.j0 + j) as f64 - y) * run.dx_km)
    };
    let mut nearest = (f64::INFINITY, 0, 0);
    for j in 0..echo.ny {
        for i in 0..echo.nx {
            let (e, n) = off(i, j);
            let away = e.hypot(n);
            if away > ECHO_KM {
                echo.v[j * echo.nx + i] = -99.0;
            } else if echo.at(i, j) >= STRONG_ECHO && away < nearest.0 {
                nearest = (away, i, j);
            }
        }
    }
    if nearest.0.is_infinite() {
        return Ok([0.0; 4]);
    }
    let own: Vec<(f64, f64)> = echo.joined(nearest.1, nearest.2, STRONG_ECHO, true).into_iter().map(|(i, j)| off(i, j)).collect();
    let side = |of: fn(&(f64, f64)) -> f64| percentile(&own.iter().map(of).collect::<Vec<_>>(), 0.97).max(0.0);
    Ok([side(|p| -p.0), side(|p| p.0), side(|p| -p.1), side(|p| p.1)])
}

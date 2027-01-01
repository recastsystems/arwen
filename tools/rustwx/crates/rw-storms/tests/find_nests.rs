//! The look again in the outer nest and the watch of a nest that runs, on made-up nests that move.

mod sky;

use serde_json::{Value, json};
use sky::*;

/// A nest of 333 m around a storm that is 3 km south of where the forecast had it.
fn nest(storms: Vec<Storm>) -> Sky {
    let mut sky = Sky::new(1000.0 / 3.0, 56.0, storms);
    sky.moves = Some(|minute| (-20.0 + 0.48 * (5.0 * (minute / 5.0).floor()), 0.0));
    (sky.maxima, sky.domain) = (Maxima::None, 2);
    sky
}

const EAST: (f64, f64) = (8.0, 0.0);

/// The path the forecast's storm took: straight east.
fn path(sky: &Sky, to: f64) -> Value {
    let rows: Vec<Value> = (0..=to as usize)
        .map(|m| {
            let (lat, lon) = sky.latlon((-20.0 + 0.48 * m as f64, 0.0));
            json!([stamp(m as f64), lat, lon])
        })
        .collect();
    json!(rows)
}

fn again(files: &[std::path::PathBuf], path: &Value, more: Value) -> Value {
    let mut request = json!({
        "do": "again", "files": files, "path": path, "sign": 1, "storm": "S1", "strong_from": stamp(10.0), "outer_start": stamp(0.0),
        "dx_m": 333.33, "minutes": null,
    });
    for (key, value) in more.as_object().unwrap() {
        request[key] = value.clone();
    }
    rw_storms::again::run(&request).unwrap()
}

#[test]
fn the_fine_nest_follows_the_storm_of_the_outer_one() {
    let folder = Folder::new();
    let sky = nest(vec![Storm { from: -20.0, to: 130.0, at: (-20.0 - 0.48 * 20.0, -3.0), motion: EAST, spin: 25.0, updraft: 35.0 }]);
    let files = sky.files(&folder.0, &every(2.0, 100.0));
    let way = path(&sky, 100.0);
    let answer = again(&files, &way, json!({}));
    assert_eq!(answer["start"], stamp(30.0), "half an hour after the outer one: {answer}");
    assert_eq!((&answer["end"], &answer["alive_until"]), (&json!(stamp(100.0)), &json!(stamp(100.0))));
    assert_eq!(answer["follows"]["own"], true);
    for row in answer["path"].as_array().unwrap() {
        let off = sky.off(&sky.storms[0], minute_of(&row[0]), row[1].as_f64().unwrap(), row[2].as_f64().unwrap());
        assert!(off < 0.5, "{off} km off at {}", row[0]);
    }
    let shift = |key: &str| answer["low_shift"][key].as_f64().unwrap().abs();
    assert!(shift("east_km") < 0.5 && shift("north_km") < 0.5, "it stands upright");
    let vortex = &answer["vortices"][0];
    assert!(vortex["peak"]["per_s"].as_f64().unwrap() > 0.02 && vortex["own_storm"] == true, "{vortex}");

    // Near the edge of the forecast's grid for its first 50 minutes
    assert_eq!(again(&files, &way, json!({ "not_before": stamp(50.0) }))["start"], stamp(50.0));

    // Twenty minutes of it, on times of files
    let short = again(&files, &way, json!({ "minutes": 20 }));
    let (from, to) = (minute_of(&short["start"]), minute_of(&short["end"]));
    assert!(from >= 30.0 && (18.0..=22.0).contains(&(to - from)), "{from} {to}");

    // The same with a file that is cut and one that is gone
    let bytes = std::fs::read(&files[20]).unwrap();
    std::fs::write(&files[20], &bytes[..bytes.len() / 3]).unwrap();
    std::fs::remove_file(&files[25]).unwrap();
    let broken = again(&files, &way, json!({}));
    assert_eq!(broken["start"], answer["start"]);
    assert_eq!(broken["looks"].as_array().unwrap().iter().filter(|l| l["updrafts"].is_null()).count(), 2);
}

#[test]
fn a_storm_that_does_not_live_in_the_outer_nest_gets_no_fine_one() {
    let folder = Folder::new();
    let sky = nest(vec![Storm { from: -20.0, to: 22.0, at: (-29.6, -3.0), motion: EAST, spin: 25.0, updraft: 35.0 }]);
    let answer = again(&sky.files(&folder.0, &every(2.0, 80.0)), &path(&sky, 80.0), json!({}));
    assert!(answer["start"].is_null() && answer["end"].is_null(), "{answer}");
    assert_eq!(minute_of(&answer["alive_until"]).clamp(16.0, 22.0), minute_of(&answer["alive_until"]));
}

/// A nest of 40 km that follows its path in moves of five minutes, as the watch sees it.
struct Watch<'a> {
    files: &'a [std::path::PathBuf],
    path: &'a Value,
    known: Vec<Value>,
    goes: Value,
    sign: i32,
    stage: &'a str,
}

impl Watch<'_> {
    /// The answer to the files of up to `minute`, for the move that begins `next`.
    fn look(&mut self, upto: f64, next: Option<f64>) -> Value {
        let files: Vec<_> = self.files.iter().filter(|f| minute_of(&json!(name_time(f))) <= upto).collect();
        let answer = rw_storms::look::run(&json!({
            "do": "look", "files": files, "known": self.known, "path": self.path, "sign": self.sign, "stage": self.stage, "begins": stamp(0.0),
            "not_before": stamp(10.0), "dead_minutes": 45, "next_move": next.map(stamp), "move_s": 300, "half_box_km": 20.0,
            "box_offset": { "east_km": 0.0, "north_km": 0.0 }, "goes": self.goes,
        }))
        .unwrap();
        self.known.extend(answer["looks"].as_array().unwrap().iter().cloned());
        self.goes = answer["goes"].clone();
        answer
    }
}

fn name_time(path: &std::path::Path) -> String {
    let name = path.file_name().unwrap().to_str().unwrap();
    let (day, time) = name[11..].split_once('_').unwrap();
    format!("{day}T{}Z", time.replace('_', ":"))
}

#[test]
fn the_watch_goes_after_its_storm_and_ends_when_it_is_dead() {
    // It leaves the path to the north from the start, slowly or fast, and dies after half an hour. Under 2 km off nothing changes
    for (speed, near) in [(2.0, 2.6), (6.0, 1.6)] {
        goes_after(speed, near);
    }
}

fn goes_after(speed: f64, near: f64) {
    let folder = Folder::new();
    let one = Storm { from: -20.0, to: 32.0, at: (-29.6, -1.2 * speed), motion: (8.0, speed), spin: 25.0, updraft: 35.0 };
    let mut sky = nest(vec![one]);
    sky.maxima = Maxima::Cyclones;
    let files = sky.files(&folder.0, &every(2.0, 90.0));
    let way = path(&sky, 90.0);
    let mut watch = Watch { files: &files, path: &way, known: vec![], goes: json!({ "east_km": 0.0, "north_km": 0.0 }), sign: 1, stage: "fine" };
    let mut north = Vec::new();
    for n in 1..=6 {
        let next = 5.0 * n as f64;
        let answer = watch.look(next - 1.0, Some(next));
        assert_eq!((answer["alive"].as_bool(), answer["over"].is_null()), (Some(true), true));
        assert_eq!(answer["path"][0][0], stamp(next), "its path begins with the next move");
        north.push(answer["goes"]["north_km"].as_f64().unwrap());
        assert!(answer["goes"]["east_km"].as_f64().unwrap().abs() < 0.7, "{}", answer["goes"]);
    }
    assert!(north.windows(2).all(|p| p[1] - p[0] <= 3.51 && p[1] >= p[0] - 0.01), "at most 0.7 km a minute: {north:?}");
    let there = one.place(32.0).1;
    assert!((north[5] - there).abs() < near, "{north:?}, the storm is {there} km north of its path");

    // Dead 45 minutes after its last rotating updraft, and not sooner
    let answer = watch.look(74.0, None);
    assert!(answer["over"].is_null() && answer["alive"] == false && answer["path"].is_null(), "{answer}");
    let last = minute_of(&answer["last_alive"]);
    assert!((26.0..=32.0).contains(&last), "{last}");
    let answer = watch.look(90.0, None);
    assert_eq!(answer["over"]["since"], stamp(last));
    assert!((last + 45.0..=last + 47.0).contains(&minute_of(&answer["over"]["at"])) || minute_of(&answer["over"]["at"]) == 90.0, "{answer}");
}

/// Asked once with all files or after every one: the same way.
#[test]
fn a_watch_that_was_stopped_goes_the_same_way() {
    let folder = Folder::new();
    let storm = Storm { from: -20.0, to: 80.0, at: (-29.6, -5.0), motion: (8.0, 1.5), spin: 25.0, updraft: 35.0 };
    let sky = nest(vec![storm]);
    let files = sky.files(&folder.0, &every(1.0, 40.0));
    let way = path(&sky, 60.0);
    let watch = |goes: &Value| Watch { files: &files, path: &way, known: vec![], goes: goes.clone(), sign: 1, stage: "outer" };
    let still = json!({ "east_km": 0.0, "north_km": 0.0 });
    let mut small = watch(&still);
    for minute in [3.0, 7.0, 8.0, 21.0] {
        small.look(minute, None);
    }
    let (a, b) = (small.look(33.0, Some(35.0)), watch(&still).look(33.0, Some(35.0)));
    assert_eq!((&a["goes"], &a["path"], &a["last_alive"]), (&b["goes"], &b["path"], &b["last_alive"]));
    // Files of the last 90 seconds before a move do not count for it
    let c = watch(&still).look(35.0, Some(35.0));
    assert_eq!(b["goes"], c["goes"]);
}

/// A nest whose storm is not there yet stays on its path, whatever rotates 45 km away.
#[test]
fn the_watch_does_not_go_after_a_storm_far_away() {
    let sky = nest(vec![]);
    let way = path(&sky, 60.0);
    let looks = |km: f64| -> Vec<Value> {
        (0..6).map(|n| {
            let (lat, lon) = sky.latlon((-20.0 + 0.96 * n as f64, km));
            json!({ "time": stamp(2.0 * n as f64), "updrafts": [[600.0, lat, lon, 200.0]], "low_vortex": null })
        }).collect()
    };
    let goes = |km: f64| {
        let answer = rw_storms::look::run(&json!({
            "do": "look", "files": [], "known": looks(km), "path": way, "sign": 1, "stage": "outer", "begins": stamp(0.0), "not_before": stamp(30.0),
            "next_move": stamp(15.0), "move_s": 900, "half_box_km": 60.0, "box_offset": { "east_km": 0.0, "north_km": 0.0 },
            "goes": { "east_km": 0.0, "north_km": 0.0 },
        }))
        .unwrap();
        (answer["goes"]["east_km"].as_f64().unwrap(), answer["goes"]["north_km"].as_f64().unwrap())
    };
    assert_eq!(goes(45.0), (0.0, 0.0));
    assert!(goes(12.0).1 > 5.0, "{:?}", goes(12.0));
}

/// Its strongest updraft goes more than 25 km off the path the forecast gave it, and a weak one stays on that path: the storm
/// lives as long as either does.
#[test]
fn a_storm_that_leaves_its_path_lives_on_beside_a_weak_one() {
    let sky = nest(vec![]);
    let way = path(&sky, 200.0);
    let alive = |until: f64, weak: f64| {
        let looks: Vec<Value> = (0..100).map(|n| {
            let minute = 2.0 * n as f64;
            let at = |north: f64| sky.latlon((-20.0 + 0.48 * minute, north));
            let (strong, by) = (at(-0.4 * (minute - 30.0).max(0.0)), at(0.0));
            let mut updrafts = vec![json!([weak, by.0, by.1, 20.0])];
            if minute <= until { updrafts.insert(0, json!([800.0, strong.0, strong.1, 200.0])) }
            json!({ "time": stamp(minute), "updrafts": updrafts, "low_vortex": null })
        }).collect();
        rw_storms::look::run(&json!({
            "do": "look", "files": [], "known": looks, "path": way, "sign": 1, "stage": "outer", "begins": stamp(0.0), "not_before": stamp(0.0),
            "dead_minutes": 45, "next_move": null, "move_s": 900, "half_box_km": 60.0, "box_offset": { "east_km": 0.0, "north_km": 0.0 },
            "goes": { "east_km": 0.0, "north_km": 0.0 },
        }))
        .unwrap()
    };
    for weak in [40.0, 32.0] {
        let answer = alive(200.0, weak);
        assert!(answer["alive"] == true && answer["over"].is_null(), "{weak}: {answer}");
    }
    // Once the strong one has died, the weak one on the path does not keep the nest going.
    let answer = alive(58.0, 32.0);
    assert!(!answer["over"].is_null(), "{answer}");
}

/// A southern nest, and one that follows what turns the other way.
#[test]
fn the_watch_knows_the_sense_of_its_storm() {
    for (lat, spin, sign, there) in [(-35.0, -25.0, 1, true), (-35.0, 25.0, 1, false), (-35.0, 25.0, -1, true), (35.0, -25.0, -1, true), (35.0, -25.0, 1, false)] {
        let folder = Folder::new();
        let mut sky = nest(vec![Storm { from: -20.0, to: 60.0, at: (-29.6, 0.0), motion: EAST, spin, updraft: 35.0 }]);
        sky.middle = (lat, 20.0);
        let files = sky.files(&folder.0, &every(2.0, 10.0));
        let way = path(&sky, 60.0);
        let mut watch = Watch { files: &files, path: &way, known: vec![], goes: json!({ "east_km": 0.0, "north_km": 0.0 }), sign, stage: "fine" };
        let answer = watch.look(10.0, None);
        let own: Vec<_> = answer["looks"].as_array().unwrap().iter().filter(|l| l["updrafts"][0][0].as_f64().is_some_and(|uh| uh > 300.0)).collect();
        assert_eq!(own.len(), if there { 6 } else { 0 }, "{lat} {spin} {sign}: {answer}");
        let low = &answer["looks"][3]["low_vortex"];
        assert!(!there || low[0].as_f64().is_some_and(|v| v > 0.015), "{low}");
    }
}

#[test]
fn a_vortex_at_the_edge_is_not_trusted() {
    use rw_storms::fields::{Grid, Plane, VORTEX_EDGE_CELLS, ground_vortices};
    let (nx, ny) = (120, 100);
    let plane = |of: &dyn Fn(usize, usize) -> f64| Plane { nx, ny, v: (0..nx * ny).map(|n| of(n % nx, n / nx) as f32).collect() };
    let grid = Grid::new(&plane(&|_, j| 35.0 + 0.003 * j as f64), &plane(&|i, _| -97.0 + 0.0036 * i as f64), 0.333);
    let vortex = |i: usize, j: usize| move |a: usize, b: usize| -> f64 { if a.abs_diff(i) <= 2 && b.abs_diff(j) <= 2 { 0.08 } else { 0.0 } };
    let inside = VORTEX_EDGE_CELLS + 4;
    let near = ground_vortices(&plane(&vortex(inside, 50)), &grid, 6, 3.0);
    assert_eq!(near.len(), 1);
    let (lat, lon) = grid.cell(inside, 50);
    assert!((near[0].1 - lat).abs() < 0.004 && (near[0].2 - lon).abs() < 0.004);
    for (i, j) in [(VORTEX_EDGE_CELLS - 6, 50), (60, 8), (nx - 10, 50), (60, ny - 8)] {
        assert!(ground_vortices(&plane(&vortex(i, j)), &grid, 6, 3.0).is_empty(), "{i} {j}");
    }
}

//! The finder on made-up forecasts: the places, times and numbers are known, so nothing is compared with another program.

mod sky;

use serde_json::{Value, json};
use sky::*;

fn storms(answer: &Value) -> &Vec<Value> {
    answer["storms"].as_array().unwrap()
}

/// The largest distance (km) of a storm's points from where it was put. Points of the maxima since the last output are from
/// the middle of that time, so the middle of a swath is where it was then.
fn worst(sky: &Sky, storm: &Storm, found: &Value, steady: (f64, f64)) -> f64 {
    let rows = found["track"].as_array().unwrap();
    rows.iter()
        .map(|r| (minute_of(&r["time"]), r["lat"].as_f64().unwrap(), r["lon"].as_f64().unwrap()))
        .filter(|r| r.0 >= steady.0 && r.0 <= steady.1)
        .map(|(t, lat, lon)| sky.off(storm, t, lat, lon))
        .fold(0.0, f64::max)
}

#[test]
fn one_storm_is_where_it_was_put() {
    let folder = Folder::new();
    let sky = Sky::new(1000.0, 120.0, vec![storm(20.0, 160.0, (-35.0, -10.0))]);
    let answer = find(&sky.files(&folder.0, &every(5.0, 180.0)), json!({})).unwrap();
    let all = storms(&answer);
    assert_eq!(all.len(), 1, "{all:#?}");
    let one = &all[0];
    assert_eq!((one["id"].as_str(), one["turns"].as_str(), one["sign"].as_i64()), (Some("S1"), Some("cyclonic"), Some(1)));
    assert!(one["fit"].is_null(), "{}", one["fit"]);
    // Its files are of the end of each five minutes and the storm goes 2.5 km in them
    let off = worst(&sky, &sky.storms[0], one, (25.0, 155.0));
    assert!(off < 1.6, "{off} km off");
    let motion = &one["motion"];
    assert!((motion["u_ms"].as_f64().unwrap() - 8.0).abs() < 0.4 && (motion["v_ms"].as_f64().unwrap() - 2.0).abs() < 0.4, "{motion}");
    assert_eq!(motion["towards"], "ENE");
    // The only one is the measure: 70 for its strength, and 30 for 140 of 180 minutes
    let score = one["score"].as_f64().unwrap();
    assert!((88.0..=95.0).contains(&score), "{score}");
    // 3 km mean of (updraft) x (rotation) x (3 km), 1.1 for the maxima: 1.1 x 30 x 0.022 x 3000 x 0.6 at the most
    let uh = one["most"]["uh_2_5km_m2s2"].as_f64().unwrap();
    assert!((900.0..2300.0).contains(&uh), "{uh}");
    let path = one["path"].as_array().unwrap();
    assert_eq!(path[0][0].as_str().unwrap(), START, "45 minutes before the storm is before the forecast");
    assert!(minute_of(&path[path.len() - 1][0]) > 175.0);
    assert!(path.windows(2).all(|p| minute_of(&p[1][0]) - minute_of(&p[0][0]) == 1.0));
    for row in path {
        let off = sky.off(&sky.storms[0], minute_of(&row[0]), row[1].as_f64().unwrap(), row[2].as_f64().unwrap());
        assert!(off < 2.5, "the path is {off} km off at {}", row[0]);
    }
    // The air comes from the south-east quarter: 6 m/s from the south and 12 m/s from the east as the storm sees it
    let inflow = &one["inflow"];
    assert!(inflow["speed_ms"].as_f64().unwrap() > 8.0 && inflow["towards_east"].as_f64().unwrap() > 0.4, "{inflow}");
    assert!(one["peak"]["words"].is_string());
}

#[test]
fn the_stronger_one_is_first_and_a_place_of_ones_own_is_taken() {
    let folder = Folder::new();
    let weak = Storm { spin: 14.0, updraft: 20.0, ..storm(30.0, 150.0, (-30.0, 30.0)) };
    let sky = Sky::new(1000.0, 130.0, vec![weak, storm(30.0, 150.0, (-30.0, -20.0))]);
    let files = sky.files(&folder.0, &every(5.0, 170.0));
    let answer = find(&files, json!({})).unwrap();
    let all = storms(&answer);
    assert_eq!(all.len(), 2);
    assert!(all[0]["score"].as_f64().unwrap() > all[1]["score"].as_f64().unwrap() + 20.0);
    assert!(worst(&sky, &sky.storms[1], &all[0], (35.0, 145.0)) < 1.6 && worst(&sky, &sky.storms[0], &all[1], (35.0, 145.0)) < 1.6);
    assert!(all[1]["covered_by"].is_null(), "50 km apart is not in one nest");

    let place = |km: (f64, f64), minute: f64| {
        let (lat, lon) = sky.latlon(km);
        json!({ "time": stamp(minute), "lat": lat, "lon": lon })
    };
    let near = weak.place(90.0);
    let answer = find(&files, json!({ "at": [place((near.0 + 6.0, near.1), 90.0), place((40.0, 5.0), 100.0)] })).unwrap();
    let all = storms(&answer);
    assert_eq!(all.len(), 3);
    assert!(all[0]["asked"].is_null());
    assert_eq!(all[1]["asked"], 1, "the storm that is there is taken");
    let own = &all[2];
    assert_eq!((own["id"].as_str(), own["asked"].as_u64(), own["by_hand"].as_bool()), (Some("P1"), Some(2), Some(true)));
    let row = own["path"].as_array().unwrap().iter().find(|r| r[0] == stamp(100.0)).unwrap().clone();
    let (lat, lon) = sky.latlon((40.0, 5.0));
    assert!((row[1].as_f64().unwrap() - lat).abs() < 0.01 && (row[2].as_f64().unwrap() - lon).abs() < 0.01);
    // It goes as the storms there go
    let motion = &own["motion"];
    assert!((motion["u_ms"].as_f64().unwrap() - 8.0).abs() < 1.0, "{motion}");
    let outside = find(&files, json!({ "at": [place((400.0, 0.0), 90.0)] })).unwrap_err();
    assert!(outside.contains("grid"), "{outside}");
}

/// North and south, with the maxima of gpuwm, those of WRF and without any: a cyclone is a cyclone.
#[test]
fn a_cyclone_of_the_south_turns_with_the_clock() {
    for lat in [35.0, -35.0] {
        for maxima in [Maxima::Cyclones, Maxima::AgainstTheClock, Maxima::None] {
            let folder = Folder::new();
            let side = f64::signum(lat);
            let cyclone = Storm { spin: side * 20.0, motion: (8.0, side * 2.0), ..storm(20.0, 140.0, (-30.0, side * -22.0)) };
            let other = Storm { spin: side * -17.0, updraft: 26.0, ..storm(20.0, 140.0, (-30.0, side * 22.0)) };
            let mut sky = Sky::new(1000.0, 120.0, vec![cyclone, other]);
            (sky.middle, sky.maxima) = ((lat, 150.0), maxima);
            sky.wind = ((-4.0, side * 6.0), (24.0, side * 2.0));
            let answer = find(&sky.files(&folder.0, &every(5.0, 150.0)), json!({})).unwrap();
            let all = storms(&answer);
            assert_eq!(answer["forecast"]["hemisphere"], if lat < 0.0 { "south" } else { "north" });
            assert_eq!(all.len(), 2, "{lat} {:?}", all.iter().map(|s| (&s["turns"], &s["score"])).collect::<Vec<_>>());
            assert_eq!((all[0]["turns"].as_str(), all[0]["sign"].as_i64()), (Some("cyclonic"), Some(1)));
            assert_eq!((all[1]["turns"].as_str(), all[1]["sign"].as_i64()), (Some("other"), Some(-1)));
            assert!(worst(&sky, &cyclone, &all[0], (25.0, 135.0)) < 1.6 && worst(&sky, &other, &all[1], (25.0, 135.0)) < 1.6);
            let uh = |n: usize| all[n]["most"]["uh_2_5km_m2s2"].as_f64().unwrap();
            assert!(uh(0) > 700.0 && uh(1) > 450.0 && uh(0) > uh(1), "{} {}", uh(0), uh(1));
            assert!(all[1]["most"]["vorticity_ground_per_s"].as_f64().unwrap() > 0.005);
        }
    }
}

#[test]
fn over_the_date_line() {
    let folder = Folder::new();
    let mut sky = Sky::new(1000.0, 120.0, vec![storm(20.0, 160.0, (-35.0, 0.0))]);
    sky.middle = (-17.0, 179.95);
    sky.storms[0].spin = -20.0;
    let files = sky.files(&folder.0, &every(5.0, 170.0));
    let (lat, lon) = sky.latlon(sky.storms[0].place(90.0));
    let answer = find(&files, json!({ "at": [{ "time": stamp(90.0), "lat": lat, "lon": if lon < 0.0 { lon + 360.0 } else { lon } }] })).unwrap();
    let all = storms(&answer);
    assert_eq!(all.len(), 1);
    assert_eq!(all[0]["asked"], 1);
    assert!(worst(&sky, &sky.storms[0], &all[0], (25.0, 155.0)) < 1.6);
    let lons: Vec<f64> = all[0]["path"].as_array().unwrap().iter().map(|r| r[2].as_f64().unwrap()).collect();
    assert!(lons.iter().any(|l| *l > 179.0) && lons.iter().any(|l| *l < -179.0) && lons.iter().all(|l| l.abs() <= 180.0));
    assert!((all[0]["motion"]["u_ms"].as_f64().unwrap() - 8.0).abs() < 0.4);
}

#[test]
fn missing_broken_and_unfinished_files_are_gaps() {
    let folder = Folder::new();
    let sky = Sky::new(1000.0, 120.0, vec![storm(20.0, 160.0, (-35.0, 0.0))]);
    let mut files = sky.files(&folder.0, &every(5.0, 170.0));
    let whole = find(&files, json!({})).unwrap();
    // One is cut in the middle, one is empty, one is no such file at all, two are not there
    let bytes = std::fs::read(&files[12]).unwrap();
    std::fs::write(&files[12], &bytes[..bytes.len() / 2]).unwrap();
    std::fs::write(&files[18], b"").unwrap();
    std::fs::write(&files[22], b"this is a text").unwrap();
    std::fs::write(&files[0], &bytes[..200]).unwrap();
    for n in [26, 25] {
        std::fs::remove_file(files.remove(n)).unwrap();
    }
    let answer = find(&files, json!({})).unwrap();
    assert_eq!(answer["unreadable"].as_array().unwrap().len(), 4, "{}", answer["unreadable"]);
    let (all, before) = (storms(&answer), storms(&whole));
    assert_eq!((all.len(), before.len()), (1, 1), "a gap does not break the storm in two");
    assert_eq!((&all[0]["first"], &all[0]["last"]), (&before[0]["first"], &before[0]["last"]));
    assert!(worst(&sky, &sky.storms[0], &all[0], (25.0, 155.0)) < 1.6);

    for file in &files {
        std::fs::write(file, b"nothing").unwrap();
    }
    let error = find(&files, json!({})).unwrap_err();
    assert!(error.contains("none of the forecast's output files can be read"), "{error}");
    let error = find(&files[..2], json!({})).unwrap_err();
    assert!(error.contains("2 output files") && error.contains("at least 3"), "{error}");
}

#[test]
fn a_quiet_forecast_has_no_storm() {
    let folder = Folder::new();
    let faint = Storm { spin: 2.0, updraft: 8.0, ..storm(20.0, 100.0, (-20.0, 0.0)) };
    let sky = Sky::new(2000.0, 120.0, vec![faint]);
    let answer = find(&sky.files(&folder.0, &every(5.0, 120.0)), json!({})).unwrap();
    assert!(storms(&answer).iter().all(|s| !s["fit"].is_null()), "{answer}");
    let strongest = answer["strongest_uh_2_5km_m2s2"].as_f64().unwrap();
    assert!((5.0..75.0).contains(&strongest), "{strongest}");
    let (lat, lon) = sky.latlon((0.0, 0.0));
    let answer = find(&sky.files(&folder.0, &every(5.0, 120.0)), json!({ "at": [{ "time": stamp(60.0), "lat": lat, "lon": lon }] })).unwrap();
    let asked: Vec<_> = storms(&answer).iter().filter(|s| !s["asked"].is_null()).collect();
    assert_eq!(asked.len(), 1);
    assert_eq!(asked[0]["path"].as_array().unwrap().len(), 121);
}

#[test]
fn not_a_number_does_not_hide_the_storm() {
    let folder = Folder::new();
    let mut sky = Sky::new(1000.0, 120.0, vec![storm(20.0, 160.0, (-35.0, 0.0))]);
    for maxima in [Maxima::Cyclones, Maxima::None] {
        (sky.holes, sky.maxima) = (true, maxima);
        let answer = find(&sky.files(&folder.0, &every(5.0, 170.0)), json!({})).unwrap();
        let all = storms(&answer);
        assert_eq!(all.len(), 1);
        assert!(all[0]["fit"].is_null() && worst(&sky, &sky.storms[0], &all[0], (25.0, 155.0)) < 1.6);
        assert!(!answer.to_string().contains("null,null"), "no number is missing");
    }
}

/// The same storm on grids of 500 m to 4 km: the same place, the same life and about the same rotation.
#[test]
fn spacings_from_500_m_to_4_km() {
    let mut seen = Vec::new();
    for dx in [500.0, 1000.0, 1500.0, 3000.0, 4000.0] {
        let folder = Folder::new();
        let sky = Sky::new(dx, if dx < 1000.0 { 100.0 } else { 160.0 }, vec![storm(20.0, 140.0, (-25.0, 0.0))]);
        let answer = find(&sky.files(&folder.0, &every(5.0, 150.0)), json!({})).unwrap();
        let all = storms(&answer);
        assert_eq!(all.len(), 1, "{dx} m");
        assert!(all[0]["fit"].is_null(), "{dx} m: {}", all[0]["fit"]);
        let off = worst(&sky, &sky.storms[0], &all[0], (25.0, 135.0));
        assert!(off < 1.6_f64.max(0.75 * dx / 1000.0), "{dx} m: {off} km off");
        seen.push((dx, all[0]["most"]["uh_2_5km_m2s2"].as_f64().unwrap()));
    }
    let (least, most) = seen.iter().fold((f64::INFINITY, 0.0f64), |a, s| (a.0.min(s.1), a.1.max(s.1)));
    assert!(most < 1.8 * least, "{seen:?}");
}

#[test]
fn output_every_minute_to_every_quarter_of_an_hour() {
    for (step, maxima) in [(1.0, Maxima::Cyclones), (2.0, Maxima::None), (10.0, Maxima::Cyclones), (15.0, Maxima::Cyclones), (15.0, Maxima::None)] {
        let folder = Folder::new();
        let two = [storm(20.0, 170.0, (-35.0, -20.0)), Storm { spin: 16.0, ..storm(20.0, 170.0, (-35.0, 15.0)) }];
        let mut sky = Sky::new(1500.0, 135.0, two.to_vec());
        sky.maxima = maxima;
        let answer = find(&sky.files(&folder.0, &every(step, 180.0)), json!({})).unwrap();
        let all = storms(&answer);
        assert_eq!(all.len(), 2, "every {step} minutes");
        for (storm, found) in two.iter().zip(all) {
            let off = worst(&sky, storm, found, (30.0, 160.0));
            assert!(off < 1.8, "every {step} minutes: {off} km off");
            assert!(found["fit"].is_null());
        }
    }
}

#[test]
fn a_storm_at_the_edge_says_which_way_to_move_the_grid() {
    let folder = Folder::new();
    let sky = Sky::new(1000.0, 120.0, vec![Storm { motion: (1.0, 0.0), ..storm(20.0, 160.0, (0.0, -40.0)) }]);
    let answer = find(&sky.files(&folder.0, &every(5.0, 170.0)), json!({ "edge_km": 34.0 })).unwrap();
    let one = &storms(&answer)[0];
    assert_eq!(one["edge_side"], "south");
    let (why, km) = (one["fit"].as_str().unwrap(), one["edge_km"].as_f64().unwrap());
    assert!((18.0..=21.0).contains(&km), "{km}");
    assert!(why.contains("south edge") && why.contains("20 km farther south"), "{why}");
}

#[test]
fn a_storm_that_comes_in_over_the_edge_says_when_it_is_inside() {
    let folder = Folder::new();
    // From 10 km inside the south edge, 8 m/s to the north: 34 km after 50 minutes
    let sky = Sky::new(1000.0, 120.0, vec![Storm { motion: (0.0, 8.0), ..storm(20.0, 160.0, (0.0, -50.0)) }]);
    let answer = find(&sky.files(&folder.0, &every(5.0, 170.0)), json!({ "edge_km": 34.0 })).unwrap();
    let one = &storms(&answer)[0];
    assert!(one["fit"].is_null(), "{}", one["fit"]);
    let (from, until) = (minute_of(&one["inside"][0]), minute_of(&one["inside"][1]));
    assert!((67.0..=73.0).contains(&from) && until >= minute_of(&one["last"]) - 1.0, "{from} {until}");
    // One that stays in the middle is inside all its life
    let folder = Folder::new();
    let sky = Sky::new(1000.0, 120.0, vec![Storm { motion: (0.0, 1.0), ..storm(20.0, 160.0, (0.0, 0.0)) }]);
    let answer = find(&sky.files(&folder.0, &every(5.0, 170.0)), json!({ "edge_km": 34.0 })).unwrap();
    let one = &storms(&answer)[0];
    assert_eq!(one["inside"][0], one["first"]);
}

#[test]
fn a_wrong_setting_is_named() {
    let error = find(&[], json!({ "settings": { "min_uhh": 3 } })).unwrap_err();
    assert!(error.contains("min_uhh"), "{error}");
}

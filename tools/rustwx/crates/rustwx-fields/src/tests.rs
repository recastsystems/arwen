use super::*;
fn built_in() -> Table { Table::with(None).unwrap() }

#[test]
fn units_of_every_spelling_are_turned() {
    let t = built_in();
    let go = |a: &str, b: &str, v: f64| { let (k, c) = t.units.turn(a, b, false).unwrap_or_else(|| panic!("{a} to {b}")); v * k + c };
    let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-3 * b.abs().max(1.0), "{a} {b}");
    for s in ["m s^{-1}", "m/s", "m s-1", "m s**-1", "m s^-1", "m s⁻¹"] { near(go(s, "mph", 10.0), 22.3694) }
    near(go("K", "°F", 300.0), 80.33);
    near(go("degC", "°F", -40.0), -40.0);
    near(go("kg m^{-2}", "inches", 25.4), 1.0);
    near(go("mm s^{-1}", "in/h", 25.4), 3600.0);
    near(go("kg kg^{-1}", "g/kg", 0.012), 12.0);
    near(go("s^{-1}", "10⁻⁵ s⁻¹", 2e-4), 20.0);
    near(go("10-3 s-1", "10⁻³ s⁻¹", 7.0), 7.0);
    near(go("m^{2} s^{-1}", "10³ m² s⁻¹", 5000.0), 5.0);
    near(go("m3 s-1", "ft³/s", 1.0), 35.3147);
    near(go("m3", "acre-ft", 1233.48), 1.0);
    near(go("J kg^{-1}", "m² s⁻²", 150.0), 150.0);
    near(go("ug m-3", "µg/m³", 12.0), 12.0);
    near(go("1", "%", 0.5), 50.0);
    near(go("nb kg^{-1}", "10⁶ kg⁻¹", 3e8), 300.0);
    near(go("kg kg-1 s-1", "g/kg/h", 1e-6), 3.6);
    assert!(t.units.turn("m", "K", false).is_none() && t.units.turn("s", "inches", false).is_none());
    // A difference of ten kelvins is eighteen degrees, not 441 below zero.
    assert_eq!(t.units.turn("K", "°F", true).map(|q| ((q.0 * 10.0 * 1e6).round() / 1e6, q.1)), Some((18.0, 0.0)));
}
#[test]
fn every_row_is_whole_and_no_product_stands_twice() {
    let t = built_in();
    let mut seen = std::collections::HashSet::new();
    let mut apart = Vec::new();
    for r in &t.rows {
        for p in &r.products { assert!(seen.insert(p.clone()), "{p} stands twice") }
        assert!(!r.title.is_empty() && !r.title.contains('!'), "{:?}", r.products);
        // A row without a unit takes the file's numbers as they come.
        for (n, g) in &r.given { if !r.unit.is_empty() && t.units.turn(&g.unit, &r.unit, r.difference).is_none() { apart.push(format!("{n}: {} is not {}", g.unit, r.unit)) } }
        assert!(["", "max", "min", "size", "mean"].contains(&r.pool.as_str()) && ["", "at", "most"].contains(&r.towns.as_str()), "{:?}", r.products);
        assert!(["", "max", "min", "mean", "total"].contains(&r.over.trim_start_matches("run ")), "{:?}", r.products);
        for m in r.made.keys() { assert!(["speed", "dewpoint", "minus"].contains(&m.as_str())) }
        if r.loose() { assert!(!r.fitted(&t, &[1.0, 5.0, 9.0]).unwrap().loose()) }
        r.changed(&t, &[0.1, -2.0]);
        assert!(r.apart().1.is_empty() == r.unit.is_empty() || r.title.contains('('), "{}: the title has no unit", r.title);
    }
    assert!(apart.is_empty(), "{apart:#?}");
}
#[test]
fn a_name_and_unit_find_their_row() {
    let t = built_in();
    let row = |n: &str, u: &str| t.find(n, u, "").unwrap_or_else(|| panic!("{n}")).row.products[0].clone();
    assert_eq!(row("snow", "kg m^{-2}"), "snow_water_equivalent");
    assert_eq!(row("snow", "m"), "snow_depth");
    assert_eq!(row("tp", "s"), "wave_period");
    assert_eq!(row("tp360", ""), "rain_total");
    assert_eq!(row("refc180", ""), "radar_echo");
    let f = t.find("temperature_850hPa", "K", "").unwrap();
    assert_eq!(f.row.title, "850 mb Temperature (°C)".to_owned());
    let f = t.find("inc_t2m", "K", "").unwrap();
    assert!(f.change && t.turn(&f).unwrap() == (1.0 / 0.5555555555555556, 0.0));
    let f = t.find("chg_radar_theta", "K", "").unwrap();
    assert_eq!((f.row.products[0].as_str(), f.words.as_str()), ("theta", "Radar"));
    assert!(t.find("something_new", "K", "").is_none());
    // A file that names no unit takes the one behind the name; one that names a wrong one is overruled.
    assert_eq!(t.find("vis_mi", "", "").unwrap().from, "mi");
    assert_eq!(t.find("cryo_drift_flux", "kg m-1 s-1", "").unwrap().from, "g/m/s");
    // A share between 0 and 1 becomes a percentage.
    assert_eq!(t.turn(&t.find("bolt_dry_prob", "1", "").unwrap()).unwrap().0, 100.0);
}
#[test]
fn a_new_row_needs_no_new_program() {
    let new = r#"[{"products": ["frost"], "variables": ["frost_depth [cm]"], "title": "Frost Depth (in)", "unit": "inches", "levels": [1, 2, 5, 10], "ramp": "ice"},
        {"products": ["temperature_2m"], "variables": ["t2m [K]"], "title": "Mine (K)", "unit": "K", "levels": [200, 300], "ramp": "heat"},
        {"products": ["frost_max"], "variables": ["frost_max [cm]"], "title": "Frost Depth (in)", "like": "frost", "unit": "inches", "over": "run max"}]"#;
    let t = Table::read(&[new, BUILT_IN], "a test").unwrap();
    assert_eq!(t.find("frost_depth", "", "").unwrap().row.stops.len(), 4);
    assert_eq!(t.find("frost_max", "", "").unwrap().row.stops.len(), 4);
    assert_eq!(t.product("temperature_2m").unwrap().title, "Mine (K)");
    assert_eq!(t.find("d2m", "K", "").unwrap().row.products[0], "dewpoint_2m");
    // What is wrong in a file is said with the row's name.
    for (bad, say) in [(r##"[{"products": ["a"], "title": "A", "unit": "K", "levels": [2, 1]}]"##, "must rise"), (r##"[{"products": ["a"], "title": "A", "colour": 1}]"##, "unknown field"), (r##"[{"products": ["a"], "title": "A", "like": "b"}]"##, "no row"), (r##"[{"products": ["a"], "title": "A", "ramp": "nothing"}]"##, "no ramp")] {
        let e = Table::read(&[bad, BUILT_IN], "a test").err().unwrap();
        assert!(e.contains(say) && e.contains('A'), "{e}");
    }
}
#[test]
fn a_variable_without_a_row_gets_one_that_reads_back() {
    let t = built_in();
    let u = |name, unit, long, change| auto::Unknown { name, unit, long, change };
    let rain: Vec<f32> = (0..1000).map(|k| if k < 700 { 0.0 } else { (k - 700) as f32 * 0.0002 }).collect();
    let both: Vec<f32> = (-500..500).map(|k| k as f32 * 0.01).collect();
    let warm: Vec<f32> = (0..1000).map(|k| 280.0 + k as f32 * 0.02).collect();
    let tiny: Vec<f32> = (0..1000).map(|k| 2e-6 + k as f32 * 1e-9).collect();
    let code: Vec<f32> = (0..1000).map(|k| (k % 4) as f32).collect();
    for (n, un, v) in [("new_depth", "m", &rain), ("new_wind", "m s^{-1}", &both), ("new_t", "K", &warm), ("tiny_bare", "1", &tiny), ("tiny_named", "m^2 s^{-1}", &tiny), ("new_kind", "1", &code), ("same", "Pa", &vec![5.0; 9]), ("none", "", &vec![f32::NAN; 9]), ("zero", "K", &vec![0.0; 9])] {
        let (r, _) = auto::row(&t, &u(n, un, "a new thing", false), v).unwrap();
        let line = format!("[{}]", r.line());
        let back = Table::read(&[&line, BUILT_IN], "a test").unwrap_or_else(|e| panic!("{e}: {line}"));
        let f = back.find(n, un, "").unwrap();
        let mine = r.finished(&t).unwrap();
        assert_eq!((&f.row.stops, &f.row.unit, &f.row.title), (&mine.stops, &mine.unit, &mine.title), "{line}");
        assert!(back.turn(&f).is_ok());
    }
    let (r, q) = auto::row(&t, &u("new_t", "K", "", false), &warm).unwrap();
    assert!(r.unit == "°F" && (280.0 * q.0 + q.1 - 44.33).abs() < 0.01 && r.levels[0] >= 40.0 && r.levels.len() < 16);
    let (r, q) = auto::row(&t, &u("tiny_named", "m^2 s^{-1}", "", false), &tiny).unwrap();
    assert_eq!((r.unit.as_str(), (q.0 / 1e6).round()), ("10⁻⁶ m²/s", 1.0));
    // One cell in ten thousand has a value: the bar is not a row of zeros.
    let one: Vec<f32> = (0..10_000).map(|k| if k == 77 { 6e-5 } else { 0.0 }).collect();
    assert_eq!(auto::row(&t, &u("one_cell", "m^2 s^{-1}", "", false), &one).unwrap().0.unit, "10⁻⁶ m²/s");
    let line = format!("[{}]", r.line());
    let back = Table::read(&[&line, BUILT_IN], "a test").unwrap();
    let k = back.turn(&back.find("tiny_named", "m^2 s^{-1}", "").unwrap()).unwrap().0;
    assert!((k / 1e6 - 1.0).abs() < 1e-6, "{k}");
    let (r, _) = auto::row(&t, &u("tiny_bare", "", "", false), &tiny).unwrap();
    let line = format!("[{}]", r.line());
    let back = Table::read(&[&line, BUILT_IN], "a test").unwrap();
    let k = back.turn(&back.find("tiny_bare", "", "").unwrap()).unwrap().0;
    assert!((k / 1e6 - 1.0).abs() < 1e-6, "{k} {line}");
    assert_eq!(auto::title("x", "Convective available potential energy"), "Convective Available Potential Energy");
    assert_eq!(auto::pretty("W m^{-2}"), "W/m²");
}
#[test]
fn a_height_is_read_and_taken() {
    assert_eq!(Level::parse("850 hPa"), Ok(Level::Pressure(850.0)));
    assert_eq!(Level::parse("1km"), Ok(Level::Height(1000.0)));
    assert!(Level::parse("high").is_err());
    let c = [1.0, -5.0, 3.0];
    assert_eq!((Level::Max.of(&c, &[]), Level::Size.of(&c, &[]), Level::Lowest.of(&c, &[]), Level::K(3).of(&c, &[])), (3.0, -5.0, 1.0, 3.0));
    assert_eq!(Level::Height(150.0).of(&c, &[100.0, 200.0, 300.0]), -2.0);
    assert!(Level::Height(900.0).of(&c, &[100.0, 200.0, 300.0]).is_nan());
}
#[test]
fn the_words_of_a_title_are_in_order() {
    let t = built_in();
    let r = t.product("cloud_water").unwrap();
    assert_eq!(r.named("Column Max", &[]), "Cloud Water, Column Max (g/kg)");
    assert_eq!(t.product("wind_eastward").unwrap().named("1 km", &["Analysis"]), "1 km Eastward Wind, Analysis (mph)");
    let r = t.product("updraft_helicity_max").unwrap();
    assert_eq!(r.running(Some(15)), "15-min Max");
    assert_eq!(t.product("wind_gust_max").unwrap().running(None), "Run Max");
    assert_eq!(r.changed(&t, &[]).title, "2-5 km Updraft Helicity Change");
}
/// Every name of the list, with its unit.
#[test]
fn every_announced_name_has_a_row() {
    let t = built_in();
    let mut missing = Vec::new();
    for l in include_str!("../data/announced.txt").lines().filter(|l| !l.starts_with('#') && !l.is_empty()) {
        let (name, unit) = l.split_once('\t').unwrap_or((l, ""));
        for unit in [unit, ""] { match t.find(name, unit, "") { None => missing.push(format!("{name} [{unit}]")), Some(f) => assert!(t.turn(&f).is_ok(), "{name}") } }
    }
    assert!(missing.is_empty(), "no row for {}", missing.join(", "));
}
#[test]
fn levels_may_lie_around_the_middle_of_the_first_map() {
    let t = Table::with(None).unwrap();
    let row = t.product("nest_sea_level_pressure").unwrap();
    assert!(row.loose() && row.unit == "mb");
    let quiet: Vec<f32> = (0..1001).map(|k| 1003.0 + k as f32 * 0.003).collect();
    let r = row.fitted(&t, &quiet).unwrap();
    // 1004.5 is the middle; the steps are a millibar there and the scale reaches 30 mb down.
    assert!(r.levels.contains(&1005.0) && r.levels.contains(&1004.0) && r.levels[0] == 975.0 && r.range == Some((975.0, 1011.0)), "{:?}", r.levels);
    let f = fit::Fit::of(&r, "", (1.0, 0.0));
    // The vortex that comes an hour later lies on the same scale.
    let mut later = quiet.clone();
    later[7] = 972.0;
    assert!(f.serves(&later) && f.onto(row, &t).unwrap().levels == r.levels && f.onto(row, &t).unwrap().range == r.range);
}

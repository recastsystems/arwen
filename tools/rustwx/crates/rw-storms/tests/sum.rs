//! What `sum` says of nests whose storm is known, because it was made here.
use netcdf_writer::{AttrValue, NcFormat, NcType, NcWriter, Schema, VarData};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

const N: usize = 100;
const LEVELS: usize = 12;
const DX: f64 = 300.0;

/// A vortex: metres east and north of the lattice's corner, turning (m/s, cyclonic of the north positive), radius (m).
#[derive(Clone, Copy)]
struct Vortex { x: f64, y: f64, turn: f64, r: f64 }

struct Made { dir: PathBuf, south: bool }
impl Made {
    fn new(name: &str, south: bool) -> Self {
        let dir = std::env::temp_dir().join(format!("rw-sum-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Self { dir, south }
    }
    fn place(&self, x: f64, y: f64) -> (f64, f64) {
        let lat0 = if self.south { -34.0 } else { 33.0 };
        (lat0 + y / 111_200.0, -98.0 + x / (111_200.0 * 33f64.to_radians().cos()))
    }
    /// The nest with its corner cell at column `i0`, row `j0` of the lattice, `minute` minutes after 23:00.
    fn file(&self, minute: usize, (i0, j0): (usize, usize), vortices: &[Vortex], drop: f64) -> String {
        let path = self.dir.join(format!("wrfout_d03_2024-05-25_23_{minute:02}_00"));
        let mut s = Schema::new(NcFormat::Offset64);
        let dim = |s: &mut Schema, n: &str, l: usize| s.def_dim(n, l, false).unwrap();
        let (t, y, x) = (dim(&mut s, "Time", 1), dim(&mut s, "south_north", N), dim(&mut s, "west_east", N));
        let (ys, xs) = (dim(&mut s, "south_north_stag", N + 1), dim(&mut s, "west_east_stag", N + 1));
        let (z, zs, c) = (dim(&mut s, "bottom_top", LEVELS), dim(&mut s, "bottom_top_stag", LEVELS + 1), dim(&mut s, "DateStrLen", 19));
        s.put_global_attr("DX", AttrValue::Floats(vec![DX as f32])).unwrap();
        let times = s.def_var("Times", NcType::Char, &[t, c]).unwrap();
        let mut ids = std::collections::BTreeMap::new();
        for (n, d) in [("XLAT", vec![t, y, x]), ("XLONG", vec![t, y, x]), ("U", vec![t, z, y, xs]), ("V", vec![t, z, ys, x]), ("PH", vec![t, zs, y, x]), ("PHB", vec![t, zs, y, x]),
            ("P", vec![t, z, y, x]), ("PB", vec![t, z, y, x]), ("T", vec![t, z, y, x]), ("QVAPOR", vec![t, z, y, x]), ("U10", vec![t, y, x]), ("V10", vec![t, y, x]), ("WSPD10MAX", vec![t, y, x]),
            ("W_UP_MAX", vec![t, y, x]), ("W", vec![t, zs, y, x]), ("UP_HELI_MAX", vec![t, y, x]), ("UH25_MIN", vec![t, y, x]), ("HGT", vec![t, y, x]), ("PSFC", vec![t, y, x])] { ids.insert(n, s.def_var(n, NcType::Float, &d).unwrap()); }
        let mut w = NcWriter::create(&path, s).unwrap();
        w.write_var(times, VarData::Char(format!("2024-05-25_23:{minute:02}:00").as_bytes())).unwrap();
        let at = |i: f64, j: f64| ((i + i0 as f64) * DX, (j + j0 as f64) * DX);
        let wind = |i: f64, j: f64| vortices.iter().fold((2.0, 1.0), |s, v| {
            let p = at(i, j);
            let (dx, dy) = (p.0 - v.x, p.1 - v.y);
            let k = 2.0 * v.turn * v.r / (dx * dx + dy * dy + v.r * v.r);
            (s.0 - k * dy, s.1 + k * dx)
        });
        let near = |i: usize, j: usize| { let p = at(i as f64, j as f64); vortices.first().map_or(0.0, |v| (-((p.0 - v.x).powi(2) + (p.1 - v.y).powi(2)) / (2.0 * 1500f64.powi(2))).exp()) };
        let flat = |f: &dyn Fn(usize, usize) -> f64| (0..N * N).map(|c| f(c % N, c / N) as f32).collect::<Vec<f32>>();
        let deep = |n: usize, f: &dyn Fn(usize, usize, usize) -> f64| (0..n).flat_map(|k| flat(&|i, j| f(k, i, j))).collect::<Vec<f32>>();
        let mut put = |n: &str, v: Vec<f32>| w.write_var(ids[n], VarData::F32(&v)).unwrap();
        put("XLAT", flat(&|i, j| { let p = at(i as f64, j as f64); self.place(p.0, p.1).0 }));
        put("XLONG", flat(&|i, j| { let p = at(i as f64, j as f64); self.place(p.0, p.1).1 }));
        put("U", (0..LEVELS).flat_map(|_| (0..N).flat_map(|j| (0..=N).map(move |i| (i, j))).map(|(i, j)| wind(i as f64 - 0.5, j as f64).0 as f32).collect::<Vec<_>>()).collect());
        put("V", (0..LEVELS).flat_map(|_| (0..=N).flat_map(|j| (0..N).map(move |i| (i, j))).map(|(i, j)| wind(i as f64, j as f64 - 0.5).1 as f32).collect::<Vec<_>>()).collect());
        // Levels of 150 m over ground at sea level, a column of 300 K potential temperature.
        let high = |k: f64| 150.0 * k;
        put("PHB", deep(LEVELS + 1, &|k, _, _| 9.81 * high(k as f64)));
        put("PH", deep(LEVELS + 1, &|_, _, _| 0.0));
        let ground: f64 = 100_500.0;
        put("PB", deep(LEVELS, &|k, _, _| ground * (1.0 - 0.0065 * high(k as f64 + 0.5) / 300.0).powf(5.256)));
        put("P", deep(LEVELS, &|_, i, j| -100.0 * drop * near(i, j)));
        put("T", deep(LEVELS, &|k, _, _| (300.0 - 0.0065 * high(k as f64 + 0.5)) * (100_000.0 / (ground * (1.0 - 0.0065 * high(k as f64 + 0.5) / 300.0).powf(5.256))).powf(287.0 / 1004.5) - 300.0));
        // The weight of the column is 11 hPa more in the storm, and is not the pressure at the ground.
        put("HGT", flat(&|_, _| 0.0));
        put("PSFC", flat(&|i, j| ground + 1_100.0 * near(i, j)));
        put("QVAPOR", deep(LEVELS, &|_, _, _| 0.0));
        put("U10", flat(&|i, j| 0.8 * wind(i as f64, j as f64).0));
        put("V10", flat(&|i, j| 0.8 * wind(i as f64, j as f64).1));
        put("WSPD10MAX", flat(&|i, j| 40.0 * near(i, j)));
        put("W_UP_MAX", flat(&|i, j| 55.0 * near(i, j)));
        // Above 400 hPa, where W_UP_MAX does not look, the updraft is stronger.
        put("W", deep(LEVELS + 1, &|k, i, j| if k == LEVELS - 1 { 72.0 * near(i, j) } else { 0.0 }));
        put("UP_HELI_MAX", flat(&|i, j| 900.0 * near(i, j)));
        put("UH25_MIN", flat(&|i, j| -700.0 * near(i, j)));
        w.finish().unwrap();
        path.display().to_string()
    }
}
impl Drop for Made { fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.dir); } }

const V: Vortex = Vortex { x: 0.0, y: 0.0, turn: 30.0, r: 700.0 };
/// The vortex goes 900 m east and 300 m north a minute; the nest is moved after it once.
fn at(minute: usize) -> Vortex { Vortex { x: 14_000.0 + 900.0 * minute as f64, y: 15_000.0 + 300.0 * minute as f64, ..V } }
fn corner(minute: usize) -> (usize, usize) { if minute < 4 { (0, 0) } else { (11, 5) } }
fn ask(m: &Made, files: Vec<String>, sign: i32, swaths: Option<&Path>) -> Value {
    let path: Vec<Value> = (0..9).map(|k| { let v = at(k); let p = m.place(v.x, v.y); json!([format!("2024-05-25T23:{k:02}:00Z"), p.0, p.1]) }).collect();
    rw_storms::sum::run(&json!({"do": "sum", "files": files, "path": path, "sign": sign, "stage": "fine", "settle_s": 60, "moves": [], "swaths": swaths.map(|p| p.display().to_string())})).unwrap()
}
fn close(a: &Value, b: f64, by: f64) { let a = a.as_f64().unwrap_or(f64::NAN); assert!((a - b).abs() <= by, "{a} is not {b} within {by}") }

#[test]
fn the_vortex_is_found_followed_and_left_on_the_ground_it_passed() {
    let m = Made::new("whole", false);
    let mut files: Vec<String> = (0..8).map(|k| m.file(k, corner(k), &[at(k)], if k == 0 { 40.0 } else { 9.0 + k as f64 })).collect();
    // A file that is no file stops nothing.
    let broken = m.dir.join("wrfout_d03_2024-05-25_23_30_00");
    std::fs::write(&broken, b"nothing").unwrap();
    files.push(broken.display().to_string());
    let out = m.dir.join("swaths.nc");
    let a = ask(&m, files, 1, Some(&out));
    assert_eq!((a["files"].as_u64(), a["files_named"].as_u64(), a["stage"].as_str()), (Some(8), Some(9), Some("fine")));
    assert_eq!((a["first"].as_str(), a["last"].as_str()), (Some("2024-05-25T23:00:00Z"), Some("2024-05-25T23:07:00Z")));
    // In the middle 4 v / r = 0.17 1/s; the mean over a kilometre is a little less, and so are differences over two cells.
    let peak = 4.0 * V.turn / V.r;
    close(&a["rotation"]["raw_per_s"], peak * 0.86, peak * 0.08);
    let mean = a["rotation"]["mean_1km_per_s"].as_f64().unwrap();
    assert!(mean > 0.5 * peak && mean < a["rotation"]["raw_per_s"].as_f64().unwrap(), "{mean}");
    // The lowest pressure is that of the last file, not the 40 hPa of the first, in which the nest has not settled.
    assert_eq!(a["pressure"]["time"], "2024-05-25T23:07:00Z");
    close(&a["pressure"]["below_surroundings_hpa"], 16.0, 3.5);
    close(&a["pressure"]["lowest_sea_level_hpa"], 1005.0 - 16.0, 0.6);
    let end = m.place(at(7).x, at(7).y);
    close(&a["pressure"]["lat"], end.0, 0.003);
    close(&a["pressure"]["lon"], end.1, 0.003);
    close(&a["wind"]["ten_m_ms"], 40.0, 0.5);
    close(&a["updraft"]["ms"], 72.0, 0.8);
    assert!(a["updraft"]["from_storm_km"].as_f64().unwrap() < 0.5, "{}", a["updraft"]);
    let one = a["vortices"].as_array().unwrap();
    assert_eq!(one.len(), 1);
    assert_eq!(one[0]["path"].as_array().unwrap().len(), 8);

    let f = netcrust::open(&out).unwrap();
    let shape = f.variable("rotation_max").unwrap().shape();
    assert_eq!(shape, [1, N + 5, N + 11]);
    let v = |n: &str| f.read_array::<f32>(n).unwrap().iter().copied().collect::<Vec<f32>>();
    let (rot, sea) = (v("rotation_max"), v("pressure_min"));
    // Everywhere on its way, also half way between two outputs, the vortex left nearly all of its strength, and nowhere more.
    for step in 0..=28 {
        let t = step as f64 / 4.0;
        let (i, j) = (((14_000.0 + 900.0 * t) / DX).round() as usize, ((15_000.0 + 300.0 * t) / DX).round() as usize);
        let here = f64::from(rot[j * shape[2] + i]);
        assert!(here > 0.85 * mean && here < 1.0001 * mean + 0.0006, "{t}: {here} of {mean}");
    }
    let most = rot.iter().filter(|v| **v < 1.0e30).copied().fold(0.0, f32::max);
    assert!(f64::from(most) <= mean + 0.0006);
    // The corner no output covers holds nothing, yet has its place.
    let bare = shape[2] - 1;
    assert!(rot[bare] > 1.0e30 && sea[bare] > 1.0e30);
    let p = m.place((shape[2] - 1) as f64 * DX, 0.0);
    assert!((f64::from(v("lat")[bare]) - p.0).abs() < 1e-3 && (f64::from(v("lon")[bare]) - p.1).abs() < 1e-3);
}

#[test]
fn south_of_the_equator_and_for_a_storm_that_turns_the_other_way_the_sign_is_turned() {
    let back = |v: Vortex| Vortex { turn: -v.turn, ..v };
    let south = Made::new("south", true);
    let files: Vec<String> = (0..3).map(|k| south.file(k, (0, 0), &[back(at(k))], 9.0)).collect();
    let a = ask(&south, files.clone(), 1, None);
    assert!(a["rotation"]["mean_1km_per_s"].as_f64().unwrap() > 0.08);
    // gpuwm keeps the helicity of cyclones positive on both sides of the equator.
    let uh = a["uh_2_5km_m2s2"].as_f64().unwrap(); assert!(uh > 800.0 && uh < 901.0, "{uh}");
    assert!(ask(&south, files, -1, None)["rotation"]["mean_1km_per_s"].as_f64().unwrap() < 0.02);
    let north = Made::new("other", false);
    // Beside the storm's own vortex one of nearly twice its strength that turns against it: both are told, each with its place.
    let beside = |k: usize| Vortex { y: at(k).y - 7_000.0, turn: 55.0, ..at(k) };
    let files: Vec<String> = (0..3).map(|k| north.file(k, (0, 0), &[back(at(k)), beside(k)], 9.0)).collect();
    let a = ask(&north, files, -1, None);
    let (own, other) = (&a["rotation"], &a["rotation_other_way"]);
    assert!(own["mean_1km_per_s"].as_f64().unwrap() > 0.08);
    assert!(other["mean_1km_per_s"].as_f64().unwrap() > 1.6 * own["mean_1km_per_s"].as_f64().unwrap(), "{own} {other}");
    let apart = own["lat"].as_f64().unwrap() - other["lat"].as_f64().unwrap();
    assert!((apart - 7_000.0 / 111_200.0).abs() < 0.012, "{apart}");
}

/// An outer nest is wide enough for the storm next door, and its values are not this storm's.
#[test]
fn the_storm_next_door_is_left_out() {
    let m = Made::new("next", false);
    // 18 km farther to the north and three times as strong; `near` puts updraft and pressure on the first vortex.
    let other = Vortex { x: 14_000.0, y: 18_000.0, turn: 90.0, r: 700.0 };
    let own = Vortex { x: 9_000.0, y: 0.0, ..V };
    let files: Vec<String> = (0..3).map(|k| m.file(k, (0, 0), &[other], 9.0)).collect();
    let ask = |km: f64| {
        let p = m.place(own.x, other.y - km * 1000.0);
        rw_storms::sum::run(&json!({"do": "sum", "files": files, "path": [["2024-05-25T23:00:00Z", p.0, p.1]], "sign": 1, "settle_s": 60})).unwrap()
    };
    let (near, far) = (ask(2.0), ask(40.0));
    assert!(near["rotation"]["mean_1km_per_s"].as_f64().unwrap() > 0.2 && near["updraft"]["ms"].as_f64().unwrap() > 60.0, "{near}");
    for key in ["rotation", "pressure", "wind", "updraft"] { assert!(far[key].is_null(), "{key}: {far}") }
}

#[test]
fn what_the_border_makes_is_not_the_strongest_and_a_short_vortex_did_not_last() {
    let m = Made::new("border", false);
    // Three times as strong, ten cells from the western border.
    let wrong = Vortex { x: 3_000.0, y: 15_000.0, turn: 90.0, r: 700.0 };
    let a = ask(&m, (0..4).map(|k| m.file(k, (0, 0), &[at(k), wrong], 9.0)).collect(), 1, None);
    let v = at(3);
    let end = m.place(v.x, v.y);
    assert!((a["rotation"]["lon"].as_f64().unwrap() - end.1).abs() < 0.04, "{}", a["rotation"]);
    assert!(a["vortices"].as_array().unwrap().is_empty());
    assert!(rw_storms::sum::run(&json!({"do": "sum", "files": []})).is_err());
}

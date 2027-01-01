//! A real forecast mirrored at the equator has the same storms, south of it.
//!
//! `GPUWM_STORMS_CASE=FOLDER_OF_WRFOUT_FILES cargo test --release -p rw-storms --test find_mirrored -- --ignored`

use std::path::{Path, PathBuf};

use netcdf_writer::{AttrValue, NcFormat, NcType, NcWriter, Schema, VarData};
use rw_storms::fields::Frame;
use serde_json::{Value, json};

const FLAT: [&str; 5] = ["XLAT", "XLONG", "UP_HELI_MAX", "UP_HELI_MAX03", "W_UP_MAX"];
/// Name, rows more than cells to the north, to the east, upwards.
const DEEP: [(&str, usize, usize, usize); 8] = [
    ("U", 0, 1, 0), ("V", 1, 0, 0), ("W", 0, 0, 1), ("PH", 0, 0, 1), ("PHB", 0, 0, 1), ("T", 0, 0, 0), ("QVAPOR", 0, 0, 0), ("REFL_10CM", 0, 0, 0),
];

fn mirror(from: &Path, to: &Path) {
    let frame = Frame::open(from).unwrap();
    let (nx, ny, nz) = (frame.nx, frame.ny, frame.nz);
    let mut schema = Schema::new(NcFormat::Offset64);
    let t = schema.def_dim("Time", 0, true).unwrap();
    let mut dim = |name: &str, n: usize| schema.def_dim(name, n, false).unwrap();
    let x = [dim("west_east", nx), dim("west_east_stag", nx + 1)];
    let y = [dim("south_north", ny), dim("south_north_stag", ny + 1)];
    let z = [dim("bottom_top", nz), dim("bottom_top_stag", nz + 1)];
    schema.put_global_attr("DX", AttrValue::Floats(vec![frame.dx as f32])).unwrap();
    let mut all: Vec<(usize, Vec<f32>)> = Vec::new();
    for name in FLAT.into_iter().filter(|name| frame.has(name)) {
        let sign = if name == "XLAT" { -1.0 } else { 1.0 };
        let field = frame.plane(name).unwrap();
        let id = schema.def_var(name, NcType::Float, &[t, y[0], x[0]]).unwrap();
        all.push((id, field.v.chunks_exact(nx).rev().flatten().map(|v| sign * v).collect()));
    }
    for (name, north, east, up) in DEEP {
        let sign = if name == "V" { -1.0 } else { 1.0 };
        let field = frame.levels(name, 0, nz + up, &frame.whole(), (east, north)).unwrap();
        let (wide, high) = (nx + east, ny + north);
        let id = schema.def_var(name, NcType::Float, &[t, z[up], y[north], x[east]]).unwrap();
        let turned = field.chunks_exact(wide * high).flat_map(|level| level.chunks_exact(wide).rev().flatten()).map(|v| sign * v).collect();
        all.push((id, turned));
    }
    let mut file = NcWriter::create(to, schema).unwrap();
    for (id, v) in &all {
        file.write_record(0, *id, VarData::F32(v)).unwrap();
    }
    file.finish().unwrap();
}

fn find(files: &[PathBuf]) -> Value {
    rw_storms::find::run(&json!({ "do": "find", "files": files, "domain": 1, "edge_km": 34.0 })).unwrap()
}

#[test]
#[ignore = "needs GPUWM_STORMS_CASE, a folder of output files, and room for them in the temporary folder"]
fn the_south_has_the_same_storms() {
    let case = PathBuf::from(std::env::var("GPUWM_STORMS_CASE").expect("GPUWM_STORMS_CASE"));
    let mut files: Vec<PathBuf> = std::fs::read_dir(case).unwrap().map(|f| f.unwrap().path()).collect();
    files.retain(|f| f.file_name().unwrap().to_str().unwrap().starts_with("wrfout_d"));
    files.sort();
    let folder = std::env::temp_dir().join(format!("rw-storms-south-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let south: Vec<PathBuf> = files.iter().map(|f| folder.join(f.file_name().unwrap())).collect();
    std::thread::scope(|scope| {
        for n in 0..6 {
            let (files, south) = (&files, &south);
            scope.spawn(move || (n..files.len()).step_by(6).for_each(|k| mirror(&files[k], &south[k])));
        }
    });
    let (north, south) = (find(&files), find(&south));
    // The two answers stay when they differ
    files.iter().for_each(|f| std::fs::remove_file(folder.join(f.file_name().unwrap())).unwrap());
    std::fs::write(folder.join("north.json"), north.to_string()).unwrap();
    std::fs::write(folder.join("south.json"), south.to_string()).unwrap();
    assert_eq!((&north["forecast"]["hemisphere"], &south["forecast"]["hemisphere"]), (&json!("north"), &json!("south")));
    let (a, b) = (north["storms"].as_array().unwrap(), south["storms"].as_array().unwrap());
    let near = |a: &Value, b: &Value, within: f64| (a.as_f64().unwrap() - b.as_f64().unwrap()).abs() <= within;
    let same = |a: &Value, b: &Value| {
        let numbers = ["uh_2_5km_m2s2", "uh_0_3km_m2s2", "updraft_ms", "vorticity_ground_per_s"];
        let (rows, other) = (a["path"].as_array().unwrap(), b["path"].as_array().unwrap());
        ["turns", "sign", "first", "last", "mature", "best"].iter().all(|key| a[key] == b[key])
            && near(&a["score"], &b["score"], 0.11)
            && numbers.iter().all(|key| near(&a["most"][key], &b["most"][key], 1e-3 * a["most"][key].as_f64().unwrap().abs() + 0.11))
            && rows.len() == other.len()
            && rows.iter().zip(other).all(|(p, q)| near(&p[1], &json!(-q[1].as_f64().unwrap()), 0.002) && near(&p[2], &q[2], 0.002))
    };
    for (a, b) in a.iter().zip(b).take(20) {
        assert!(a["id"] == b["id"] && a["covered_by"] == b["covered_by"] && same(a, b), "{} is another one in the south", a["id"]);
    }
    // The sums are rounded in another order, so of a thousand updrafts one at the very limit of a rule can be in one only
    let lost: Vec<&Value> = a.iter().filter(|a| !b.iter().any(|b| same(a, b))).map(|a| &a["id"]).collect();
    println!("only in the north: {lost:?}");
    assert!(50 * lost.len() <= a.len(), "{lost:?}");
    std::fs::remove_dir_all(&folder).unwrap();
    let count = |all: &[Value], turns: &str| all.iter().filter(|s| s["turns"] == turns).count();
    println!("{} storms, {} the other way round", a.len(), count(a, "other"));
}

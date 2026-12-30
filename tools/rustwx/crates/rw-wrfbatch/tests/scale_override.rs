//! A product drawn on a user's value range or colour ladder, through the
//! renderer's command line, its environment spelling and a theme file.
//!
//! THE BREAKAGE THIS PREVENTS: a map could not be drawn to match a reference
//! figure.  `1km_reflectivity` stayed on the renderer's own 10-85 dBZ bar: no
//! flag set a range or a ladder, and a theme's `colormaps.levels` named
//! `1km_reflectivity` changed nothing, because the product's scale is keyed
//! by its field name (`radar_reflectivity_1km_agl`), not by the name a user
//! types.
use std::{fs, path::{Path, PathBuf}, process::Command};

use netcdf_writer::{AttrValue, NcFormat, NcType, NcWriter, Schema, VarData};

mod support;
use support::Scratch;

const NX: usize = 48;
const NY: usize = 36;
const NZ: usize = 2;

/// A lat-lon frame carrying the model's own 1 km reflectivity, rising from
/// 0 dBZ in the south-west corner to 80 dBZ in the north-east.
fn frame(dir: &Path) -> PathBuf {
    let cells = NX * NY;
    let mut schema = Schema::new(NcFormat::Offset64);
    for name in ["START_DATE", "SIMULATION_START_DATE"] {
        schema.put_global_attr(name, AttrValue::Text("2012-03-02_12:00:00".into())).unwrap();
    }
    for (name, value) in [("MAP_PROJ", 6), ("GRID_ID", 1)] {
        schema.put_global_attr(name, AttrValue::Ints(vec![value])).unwrap();
    }
    for name in ["DX", "DY"] {
        schema.put_global_attr(name, AttrValue::Floats(vec![3000.0])).unwrap();
    }
    let time = schema.def_dim("Time", 0, true).unwrap();
    let strlen = schema.def_dim("DateStrLen", 19, false).unwrap();
    let z = schema.def_dim("bottom_top", NZ, false).unwrap();
    let y = schema.def_dim("south_north", NY, false).unwrap();
    let x = schema.def_dim("west_east", NX, false).unwrap();
    let times = schema.def_var("Times", NcType::Char, &[time, strlen]).unwrap();
    let theta = schema.def_var("T", NcType::Float, &[time, z, y, x]).unwrap();
    let lat = schema.def_var("XLAT", NcType::Float, &[time, y, x]).unwrap();
    let lon = schema.def_var("XLONG", NcType::Float, &[time, y, x]).unwrap();
    let refl = schema.def_var("MPAS_REFL10CM_1KM", NcType::Float, &[time, y, x]).unwrap();
    let rain = schema.def_var("RAINNC", NcType::Float, &[time, y, x]).unwrap();
    schema.put_var_attr(rain, "units", AttrValue::Text("mm".into())).unwrap();
    let path = dir.join("wrfout_d01_2012-03-02_22_00_00");
    let mut writer = NcWriter::create(&path, schema).unwrap();
    writer.write_record(0, times, VarData::Char(b"2012-03-02_22:00:00")).unwrap();
    writer.write_record(0, theta, VarData::F32(&vec![0.0; NZ * cells])).unwrap();
    let lats: Vec<f32> = (0..cells).map(|i| 36.0 + (i / NX) as f32 * 0.05).collect();
    let lons: Vec<f32> = (0..cells).map(|i| -86.0 + (i % NX) as f32 * 0.05).collect();
    writer.write_record(0, lat, VarData::F32(&lats)).unwrap();
    writer.write_record(0, lon, VarData::F32(&lons)).unwrap();
    let values: Vec<f32> = (0..cells)
        .map(|i| 80.0 * ((i % NX) as f32 / (NX - 1) as f32 + (i / NX) as f32 / (NY - 1) as f32) / 2.0)
        .collect();
    writer.write_record(0, refl, VarData::F32(&values)).unwrap();
    // 5 mm in the west, 30 mm in the middle, 90 mm in the east.
    let fallen: Vec<f32> = (0..cells).map(|i| [5.0, 30.0, 90.0][(i % NX) * 3 / NX]).collect();
    writer.write_record(0, rain, VarData::F32(&fallen)).unwrap();
    writer.finish().unwrap();
    path
}

/// The PNG one render writes, as bytes.
fn render(root: &Path, arm: &str, input: &Path, args: &[&str], env: &[(&str, &str)]) -> Vec<u8> {
    let out = root.join(arm);
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_rw_wrfbatch"));
    cmd.args(["--products", "1km_reflectivity", "--layout", "fixed", "--width", "900", "--height", "700"])
        .arg("--store-root")
        .arg(root.join(format!("store-{arm}")))
        .arg("--out-dir")
        .arg(&out)
        .args(args)
        .env_remove("RUSTWX_THEME")
        .env_remove("RUSTWX_RANGES")
        .env_remove("RUSTWX_LADDERS");
    for (name, value) in env {
        cmd.env(name, value);
    }
    let output = cmd.arg(input).output().unwrap();
    assert!(
        output.status.success(),
        "{arm}: {}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let mut pngs: Vec<PathBuf> = walk(&out).into_iter().filter(|p| p.extension().is_some_and(|e| e == "png")).collect();
    pngs.sort();
    assert_eq!(pngs.len(), 1, "{arm}: one map, got {pngs:?}");
    if let Some(keep) = std::env::var_os("RW_SCALE_FIXTURE_DIR") {
        let keep = PathBuf::from(keep);
        fs::create_dir_all(&keep).unwrap();
        fs::copy(&pngs[0], keep.join(format!("{arm}.png"))).unwrap();
    }
    fs::read(&pngs[0]).unwrap()
}

fn walk(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = entry.path();
        if path.is_dir() {
            out.extend(walk(&path));
        } else {
            out.push(path);
        }
    }
    out
}

#[test]
fn a_range_or_ladder_redraws_the_bar_from_every_door_and_nothing_else_moves() {
    let scratch = Scratch::new("scale-override", "");
    let root = scratch.0.clone();
    let input = frame(&root);
    let theme = root.join("theme.json");
    fs::write(&theme, r#"{"colormaps":{"levels":{"1km_reflectivity":[5,15,25,35,45,55,65,75]}}}"#).unwrap();
    let ladder = root.join("ladder.txt");
    fs::write(&ladder, "# two bands\n5 #202020\n40 #e0e0e0\n75\n").unwrap();

    let default = render(&root, "default", &input, &[], &[]);
    let again = render(&root, "default-again", &input, &[], &[]);
    assert_eq!(default, again, "a plain render is deterministic");

    let range = render(&root, "range", &input, &["--range", "1km_reflectivity=5:75:5"], &[]);
    assert_ne!(range, default, "--range moves the bar");
    let by_env = render(&root, "range-env", &input, &[], &[("RUSTWX_RANGES", "1km_reflectivity=5:75:5")]);
    assert_eq!(by_env, range, "the environment spelling draws the same map");
    let other = render(&root, "range-other-product", &input, &["--range", "composite_reflectivity=5:75"], &[]);
    assert_eq!(other, default, "a range for another product leaves this one alone");

    let nws = render(&root, "ladder-nws", &input, &["--ladder", "1km_reflectivity=nws-reflectivity"], &[]);
    assert_ne!(nws, default);
    assert_ne!(nws, range);
    let file = render(&root, "ladder-file", &input, &["--ladder", &format!("1km_reflectivity={}", ladder.display())], &[]);
    assert_ne!(file, nws);
    let both = render(
        &root,
        "ladder-and-range",
        &input,
        &["--ladder", "1km_reflectivity=nws-reflectivity", "--range", "1km_reflectivity=0:70"],
        &[],
    );
    assert_ne!(both, nws, "a range spreads a ladder over itself");

    let themed = render(&root, "theme-levels", &input, &["--theme", theme.to_str().unwrap()], &[]);
    assert_ne!(themed, default, "a theme keyed by the product's slug reaches the product");
}

/// The PNG a render of `product` writes.
fn render_product(root: &Path, arm: &str, input: &Path, product: &str, args: &[&str]) -> Vec<u8> {
    render_product_in(root, arm, input, product, args, "us")
}

/// [`render_product`] in the units `RUSTWX_UNITS` names.
fn render_product_in(root: &Path, arm: &str, input: &Path, product: &str, args: &[&str], units: &str) -> Vec<u8> {
    render_said(root, arm, input, product, args, units).0
}

/// [`render_product_in`], with what the program said on stderr.
fn render_said(root: &Path, arm: &str, input: &Path, product: &str, args: &[&str], units: &str) -> (Vec<u8>, String) {
    let out = root.join(arm);
    let output = Command::new(env!("CARGO_BIN_EXE_rw_wrfbatch"))
        .args(["--products", product, "--layout", "fixed", "--width", "900", "--height", "700"])
        .arg("--store-root")
        .arg(root.join(format!("store-{arm}")))
        .arg("--out-dir")
        .arg(&out)
        .args(args)
        .env_remove("RUSTWX_THEME")
        .env_remove("RUSTWX_RANGES")
        .env_remove("RUSTWX_LADDERS")
        .env("RUSTWX_UNITS", units)
        .arg(input)
        .output()
        .unwrap();
    assert!(output.status.success(), "{arm}: {}", String::from_utf8_lossy(&output.stderr));
    let pngs: Vec<PathBuf> = walk(&out).into_iter().filter(|p| p.extension().is_some_and(|e| e == "png")).collect();
    assert_eq!(pngs.len(), 1, "{arm}: one map, got {pngs:?}\n{}", String::from_utf8_lossy(&output.stdout));
    (fs::read(&pngs[0]).unwrap(), String::from_utf8_lossy(&output.stderr).into_owned())
}

#[test]
fn a_range_reaches_a_generic_product_whose_name_is_spelled_with_escapes() {
    // `var:T@k1` (the lowest model level of T) is filed by the generic lane
    // as `var_-54-40k1`; a range named the way the user typed it must reach it.
    let scratch = Scratch::new("scale-override-var", "");
    let root = scratch.0.clone();
    let input = frame(&root);
    let plain = render_product(&root, "plain", &input, "var:T@k1", &[]);
    let ranged = render_product(&root, "ranged", &input, "var:T@k1", &["--range", "var:T@k1=-5:5"]);
    assert_ne!(plain, ranged, "the range reached var:T@k1");
}

/// THE BREAKAGE THIS PREVENTS (22 Dec 2026): a theme's rain steps in inches were the steps of a map in millimetres, so
/// a storm outside the United States was one patch of the last colour.
#[test]
fn a_themes_inch_steps_colour_a_metric_rain_map_as_they_colour_the_us_one() {
    let scratch = Scratch::new("scale-override-units", "");
    let root = scratch.0.clone();
    let input = frame(&root);
    let theme = root.join("theme.json");
    let steps = "[0.01,0.05,0.1,0.25,0.5,0.75,1.0,1.5,2.0,3.0,4.0,5.0,6.0,8.0]";
    fs::write(&theme, format!(r#"{{"extends":"woof-light","colormaps":{{"levels":{{"total_precipitation_surface":{steps}}}}}}}"#))
        .unwrap();
    let args = ["--theme", theme.to_str().unwrap()];
    let map = |arm: &str, units: &str| {
        let (png, said) = render_said(&root, arm, &input, "total_qpf", &args, units);
        (image::load_from_memory(&png).unwrap().to_rgb8(), said.matches("names no units").count())
    };
    let ((us, us_lines), (metric, metric_lines)) = (map("us", "us"), map("metric", "metric"));
    assert_eq!((us_lines, metric_lines), (0, 1), "one line, for the converted map alone");
    assert_eq!(us.dimensions(), metric.dimensions());
    assert_ne!(us, metric, "the title and the bar name another unit");
    // The middle of the map, clear of the title and the bar.
    let (width, height) = us.dimensions();
    let middle = |image: &image::RgbImage| {
        image::imageops::crop_imm(image, width / 5, height * 2 / 5, width * 2 / 5, height / 5).to_image()
    };
    let (us, metric) = (middle(&us), middle(&metric));
    let colours: std::collections::BTreeSet<[u8; 3]> = us.pixels().map(|pixel| pixel.0).collect();
    assert!(colours.len() > 2, "the map shows its rain: {colours:?}");
    let other = us.pixels().zip(metric.pixels()).filter(|(us, metric)| us != metric).count();
    assert!(other * 20 < us.pixels().len(), "{other} of {} pixels have another colour in mm", us.pixels().len());
}

#[test]
fn a_bad_range_or_ladder_is_refused_before_any_work() {
    let scratch = Scratch::new("scale-override-bad", "");
    for (flag, value, want) in [
        ("--range", "1km_reflectivity=75:5", "LOW must be below HIGH"),
        ("--range", "5:75", "PRODUCT=VALUE"),
        ("--ladder", "1km_reflectivity=no-such-ladder", "nws-reflectivity"),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_rw_wrfbatch"))
            .args(["--products", "1km_reflectivity", "--store-root"])
            .arg(scratch.0.join("store"))
            .arg("--out-dir")
            .arg(scratch.0.join("out"))
            .args([flag, value, "frame.nc"])
            .env_remove("RUSTWX_RANGES")
            .env_remove("RUSTWX_LADDERS")
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(2), "{flag} {value}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains(want), "{flag} {value}: {stderr}");
    }
}

/// Two files with one field each, the second with larger values, drawn with one range: the same table on both maps, on
/// the bar and on the ground, for a stored field, a named product and a `--cf` field.
mod one_range_on_two_maps {
    use super::*;

    const SIDE: usize = 60;

    /// A wrfout frame whose wind at 10 m is `top` m/s at its strongest and whose 2 m temperature reaches `warm` K.
    fn weather(dir: &Path, name: &str, top: f32, warm: f32) -> PathBuf {
        let cells = SIDE * SIDE;
        let mut schema = Schema::new(NcFormat::Offset64);
        for name in ["START_DATE", "SIMULATION_START_DATE"] {
            schema.put_global_attr(name, AttrValue::Text("2012-03-02_12:00:00".into())).unwrap();
        }
        for (name, value) in [("MAP_PROJ", 6), ("GRID_ID", 1)] {
            schema.put_global_attr(name, AttrValue::Ints(vec![value])).unwrap();
        }
        for name in ["DX", "DY"] {
            schema.put_global_attr(name, AttrValue::Floats(vec![1000.0])).unwrap();
        }
        let time = schema.def_dim("Time", 0, true).unwrap();
        let strlen = schema.def_dim("DateStrLen", 19, false).unwrap();
        let z = schema.def_dim("bottom_top", NZ, false).unwrap();
        let y = schema.def_dim("south_north", SIDE, false).unwrap();
        let x = schema.def_dim("west_east", SIDE, false).unwrap();
        let times = schema.def_var("Times", NcType::Char, &[time, strlen]).unwrap();
        let mut plane = |name: &str, units: &str| {
            let var = schema.def_var(name, NcType::Float, &[time, y, x]).unwrap();
            schema.put_var_attr(var, "units", AttrValue::Text(units.into())).unwrap();
            var
        };
        let (lat, lon) = (plane("XLAT", "degree_north"), plane("XLONG", "degree_east"));
        let (gust, warmth, water) = (plane("GUSTY", "m s-1"), plane("T2", "K"), plane("WETNESS", "kg kg-1"));
        let refl = plane("MPAS_REFL10CM_1KM", "dBZ");
        let theta = schema.def_var("T", NcType::Float, &[time, z, y, x]).unwrap();
        fs::create_dir_all(dir.join(name)).unwrap();
        let path = dir.join(name).join("wrfout_d01_2012-03-02_22_00_00");
        let mut writer = NcWriter::create(&path, schema).unwrap();
        writer.write_record(0, times, VarData::Char(b"2012-03-02_22:00:00")).unwrap();
        writer.write_record(0, theta, VarData::F32(&vec![0.0; NZ * cells])).unwrap();
        let of = |f: &dyn Fn(f32, f32) -> f32| -> Vec<f32> {
            (0..cells).map(|k| f((k % SIDE) as f32 / (SIDE - 1) as f32, (k / SIDE) as f32 / (SIDE - 1) as f32)).collect()
        };
        writer.write_record(0, lat, VarData::F32(&of(&|_, v| 36.0 + 0.6 * v))).unwrap();
        writer.write_record(0, lon, VarData::F32(&of(&|u, _| -86.0 + 0.7 * u))).unwrap();
        // The west half is the same in both files, 0 to 20 m/s; the east half is the stronger file's own.
        writer.write_record(0, gust, VarData::F32(&of(&|u, _| if u < 0.5 { 40.0 * u } else { top }))).unwrap();
        writer.write_record(0, warmth, VarData::F32(&of(&|u, _| if u < 0.5 { 280.0 + 10.0 * u } else { warm }))).unwrap();
        writer.write_record(0, water, VarData::F32(&of(&|u, _| if u < 0.5 { 1.0e-3 * u } else { 1.0e-4 * top }))).unwrap();
        writer.write_record(0, refl, VarData::F32(&of(&|u, _| if u < 0.5 { 60.0 * u } else { top }))).unwrap();
        writer.finish().unwrap();
        path
    }

    /// A CF file with one plane `variable`: the same west half in every file, `top` in the east half.
    fn cf(dir: &Path, name: &str, variable: &str, units: &str, low: f32, top: f32) -> PathBuf {
        let mut schema = Schema::new(NcFormat::Classic);
        schema.put_global_attr("source", AttrValue::Text("probe".into())).unwrap();
        let t = schema.def_dim("time", 1, false).unwrap();
        let y = schema.def_dim("lat", SIDE, false).unwrap();
        let x = schema.def_dim("lon", SIDE, false).unwrap();
        let time = schema.def_var("time", NcType::Double, &[t]).unwrap();
        schema.put_var_attr(time, "units", AttrValue::Text("hours since 2024-05-21 00:00:00".into())).unwrap();
        let mut axis = |name: &str, dim, units: &str| {
            let var = schema.def_var(name, NcType::Float, &[dim]).unwrap();
            schema.put_var_attr(var, "units", AttrValue::Text(units.into())).unwrap();
            var
        };
        let (lat, lon) = (axis("lat", y, "degrees_north"), axis("lon", x, "degrees_east"));
        let field = schema.def_var(variable, NcType::Float, &[t, y, x]).unwrap();
        schema.put_var_attr(field, "units", AttrValue::Text(units.into())).unwrap();
        fs::create_dir_all(dir.join(name)).unwrap();
        let path = dir.join(name).join("field.nc");
        let mut writer = NcWriter::create(&path, schema).unwrap();
        writer.write_var(time, VarData::F64(&[12.0])).unwrap();
        writer.write_var(lat, VarData::F32(&(0..SIDE).map(|k| 36.0 + 0.01 * k as f32).collect::<Vec<_>>())).unwrap();
        writer.write_var(lon, VarData::F32(&(0..SIDE).map(|k| -86.0 + 0.01 * k as f32).collect::<Vec<_>>())).unwrap();
        let values: Vec<f32> = (0..SIDE * SIDE)
            .map(|k| if k % SIDE < SIDE / 2 { low * (1.0 - 2.0 * (k % SIDE) as f32 / SIDE as f32) } else { top })
            .collect();
        writer.write_var(field, VarData::F32(&values)).unwrap();
        writer.finish().unwrap();
        path
    }

    fn draw(out: &Path, args: &[&str], env: &[(&str, &str)]) -> image::RgbaImage {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_rw_wrfbatch"));
        for name in ["RUSTWX_THEME", "RUSTWX_RANGES", "RUSTWX_LADDERS", "RUSTWX_SCALES", "RUSTWX_SCALE_HOLD", "RUSTWX_SCALE_HOLD_FIELDS"] {
            cmd.env_remove(name);
        }
        cmd.args(args).arg("--out-dir").arg(out).envs(env.iter().copied()).env("RUSTWX_RASTER_DEVICE", "cpu");
        let output = cmd.output().unwrap();
        let said = format!("{args:?}\n{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        assert!(output.status.success(), "{said}");
        let pngs: Vec<PathBuf> = walk(out).into_iter().filter(|p| p.extension().is_some_and(|e| e == "png")).collect();
        assert_eq!(pngs.len(), 1, "{said}\n{pngs:?}");
        if let Some(keep) = std::env::var_os("RW_SCALE_FIXTURE_DIR") {
            fs::create_dir_all(&keep).unwrap();
            fs::copy(&pngs[0], PathBuf::from(keep).join(format!("{}.png", out.file_name().unwrap().to_str().unwrap()))).unwrap();
        }
        image::open(&pngs[0]).unwrap().to_rgba8()
    }

    /// The map's frame in a picture: left, right, top, bottom. Its upper and lower side are the longest dark lines.
    fn frame(image: &image::RgbaImage) -> (u32, u32, u32, u32) {
        let (w, h) = image.dimensions();
        let longest = |y: u32| {
            let (mut best, mut start) = ((0, 0), None);
            for x in 0..=w {
                let dark = x < w && image.get_pixel(x, y).0[..3].iter().all(|c| *c < 60);
                match (dark, start) {
                    (true, None) => start = Some(x),
                    (false, Some(from)) => {
                        if x - from > best.1 - best.0 {
                            best = (from, x);
                        }
                        start = None;
                    }
                    _ => {}
                }
            }
            best
        };
        let (left, right) = (0..h).map(&longest).max_by_key(|(from, to)| to - from).unwrap();
        assert!(right - left > w / 3, "no map frame: {left} to {right}");
        let sides: Vec<u32> = (0..h).filter(|y| longest(*y) == (left, right)).collect();
        (left, right - 1, sides[0], sides[sides.len() - 1])
    }

    /// The share of pixels that are the same in two maps, in the west half of the ground, where the two files hold the
    /// same values, and right of the map, where the bar and its numbers stand.
    fn alike(a: &image::RgbaImage, b: &image::RgbaImage) -> (f64, f64) {
        assert_eq!(a.dimensions(), b.dimensions());
        let (left, right, top, bottom) = frame(a);
        assert_eq!((left, right, top, bottom), frame(b));
        let share = |columns: std::ops::Range<u32>, rows: std::ops::Range<u32>| {
            let (mut same, mut all) = (0u32, 0u32);
            let mut colours = std::collections::BTreeSet::new();
            for x in columns {
                for y in rows.clone() {
                    let (p, q) = (a.get_pixel(x, y).0, b.get_pixel(x, y).0);
                    same += u32::from(p == q);
                    all += 1;
                    if p[..3].iter().max().unwrap() - p[..3].iter().min().unwrap() > 60 {
                        colours.insert(p);
                    }
                }
            }
            // An empty margin is alike on every map and says nothing.
            assert!(colours.len() >= 5, "no map and no bar here: {} colours", colours.len());
            f64::from(same) / f64::from(all)
        };
        (share(left + 2..left + (right - left) * 9 / 20, top + 2..bottom - 1), share(right + 2..a.width(), 0..a.height()))
    }

    /// The colours of the bar right of the map, from its foot to its top.
    fn bar(image: &image::RgbaImage) -> Vec<[u8; 4]> {
        let (_, right, _, _) = frame(image);
        let coloured = |x: u32, y: u32| {
            let p = image.get_pixel(x, y).0;
            p[..3].iter().max().unwrap() - p[..3].iter().min().unwrap() > 60
        };
        let count = |x: &u32| (0..image.height()).filter(|y| coloured(*x, *y)).count();
        let columns: Vec<u32> = (right + 2..image.width()).filter(|x| count(x) > image.height() as usize / 2).collect();
        let x = columns[columns.len() / 2];
        let rows: Vec<u32> = (0..image.height()).filter(|y| coloured(x, *y)).collect();
        (rows[0]..=rows[rows.len() - 1]).rev().map(|y| image.get_pixel(x, y).0).collect()
    }

    #[test]
    fn a_stored_field_a_named_product_and_a_cf_field_keep_one_table() {
        let scratch = Scratch::new("one-range", "");
        let root = scratch.0.clone();
        let files = [weather(&root, "calm", 24.0, 288.0), weather(&root, "strong", 61.0, 309.0)];
        let size = ["--layout", "fixed", "--width", "900", "--height", "700"];
        let run = |tag: &str, product: &str, extra: &[&str], env: &[(&str, &str)]| -> [image::RgbaImage; 2] {
            [0, 1].map(|k| {
                let (store, file) = (root.join(format!("store-{tag}-{k}")), files[k].to_str().unwrap());
                let mut args = vec!["--products", product, "--store-root", store.to_str().unwrap()];
                args.extend(size);
                args.extend(extra);
                args.push(file);
                draw(&root.join(format!("{tag}-{k}")), &args, env)
            })
        };
        let mut wrong: Vec<String> = Vec::new();
        let mut one_table = |tag: &str, maps: [image::RgbaImage; 2]| {
            let (ground, bar) = alike(&maps[0], &maps[1]);
            if !(ground > 0.995 && bar == 1.0) {
                let found = format!("{tag}: {:.1} % of the ground and {:.1} % of the bar alike", 100.0 * ground, 100.0 * bar);
                eprintln!("{found}");
                wrong.push(found);
            }
        };
        // Without a range each stored field has the bar of its own values: the two maps differ, bar and ground.
        let [a, b] = run("gust-own", "var:wrf_gusty", &[], &[]);
        assert!(alike(&a, &b).0 < 0.5, "{:?}", alike(&a, &b));
        for (tag, product, extra, env) in [
            ("gust-range", "var:wrf_gusty", &["--range", "var:wrf_gusty=0:70:5"][..], &[][..]),
            ("gust-plain-range", "var:wrf_gusty", &["--range", "var:wrf_gusty=0:70"], &[]),
            ("gust-scale", "var:wrf_gusty", &[], &[("RUSTWX_SCALES", "var:wrf_gusty=0:70:5")]),
            // Its unit would follow the field too: 0.0024 and 0.0061 kg/kg here, thousandths on a drier map.
            ("wet-range", "var:wrf_wetness", &["--range", "var:wrf_wetness=0:8:0.5"], &[]),
            ("warm-range", "2m_temperature", &["--range", "2m_temperature=20:110:5"], &[]),
            ("warm-plain-range", "2m_temperature", &["--range", "2m_temperature=20:110"], &[]),
            ("warm-scale", "2m_temperature", &[], &[("RUSTWX_SCALES", "2m_temperature=20:110:5")]),
            ("dbz-range", "1km_reflectivity", &["--range", "1km_reflectivity=5:75:5"], &[]),
        ] {
            one_table(tag, run(tag, product, extra, env));
        }
        // A value has the same colour on the ground as on the map's own bar: in the west half the gust is 40 m/s times
        // the way across the map.
        for map in run("gust-read", "var:wrf_gusty", &["--range", "var:wrf_gusty=0:70:5"], &[]) {
            let ((left, right, top, bottom), bar) = (frame(&map), bar(&map));
            for value in [4.0f64, 8.0, 12.0, 16.0] {
                let x = left + (f64::from(right - left) * value / 40.0).round() as u32;
                let ground = map.get_pixel(x, top + (bottom - top) / 6).0;
                let on_bar = bar[(value / 70.0 * (bar.len() - 1) as f64).round() as usize];
                let apart = (0..3).map(|k| on_bar[k].abs_diff(ground[k])).max().unwrap();
                assert!(apart <= 6, "{value} m/s is {ground:?} on the map and {on_bar:?} on its bar");
            }
        }
        // The held bar: the first map sets it, the second is drawn on it.
        let hold = root.join("held");
        let held = [("RUSTWX_SCALE_HOLD", hold.to_str().unwrap()), ("RUSTWX_SCALE_HOLD_FIELDS", "1")];
        one_table("gust-held", run("gust-held", "var:wrf_gusty", &[], &held));
        // The run's own hold, without the word for fields, leaves each stored field its own bar.
        let [a, b] = run("gust-run", "var:wrf_gusty", &[], &held[..1]);
        assert!(alike(&a, &b).0 < 0.5, "{:?}", alike(&a, &b));

        // `--cf`: a product with a fixed ladder, and one whose bar reaches as far as its field about zero.
        let mut wrong_cf: Vec<String> = Vec::new();
        for (variable, units, low, tops, range) in [
            ("refc", "dBZ", 20.0, [30.0, 65.0], "0:70:5"),
            ("temperature_difference", "K", -3.0, [1.0, 14.0], "-6:6:1"),
        ] {
            let files = [0, 1].map(|k| cf(&root, &format!("cf-{variable}-{k}"), variable, units, low, tops[k]));
            let both = |tag: &str, extra: &[&str], env: &[(&str, &str)]| {
                [0, 1].map(|k| {
                    let mut args = vec!["--cf", files[k].to_str().unwrap(), "--variable", variable, "--width", "900", "--height", "700"];
                    args.extend(extra);
                    draw(&root.join(format!("cf-{variable}-{tag}-{k}")), &args, env)
                })
            };
            let row = format!("{variable}={range}");
            let [own, _] = both("own", &[], &[]);
            // The environment's row is the one `gpuwm render --cf` hands over.
            for (tag, extra, env) in [
                ("env", &[][..], &[("RUSTWX_RANGES", row.as_str())][..]),
                ("scale", &[], &[("RUSTWX_SCALES", row.as_str())]),
                ("range", &["--range", row.as_str()], &[]),
            ] {
                let maps = both(tag, extra, env);
                if maps[0] == own {
                    eprintln!("cf {variable} {tag}: the bar did not move");
                    wrong_cf.push(format!("cf {variable} {tag}: the bar did not move"));
                }
                one_table(&format!("cf {variable} {tag}"), maps);
            }
        }
        wrong.append(&mut wrong_cf);
        assert!(wrong.is_empty(), "one range, two tables:\n{}", wrong.join("\n"));
    }
}

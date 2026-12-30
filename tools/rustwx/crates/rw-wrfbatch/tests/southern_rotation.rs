//! Earth-relative wind of southern Lambert and polar frames, whichever sign their SINALPHA has.  WPS geogrid
//! writes the northern formula south of the equator too (WPS 4.7.0 process_tile_module.F get_rotang), WRF and
//! gpuwm's strict numerics carry it into wrfout, and gpuwm's default writes the true angle.  Read as it stood,
//! the first kind turned the wind by twice the map angle the wrong way (gpuwm 3.1.0, 25 Dec 2026).

use netcdf_writer::{AttrValue, NcFormat, NcType, NcWriter, Schema, VarData};
use std::path::PathBuf;
use wrf_core::{ComputeOpts, WrfFile, getvar};

const N: usize = 6;
const LON: [f32; N] = [-75.0, -66.0, -60.0, -54.0, -45.0, 179.0];
const U: [f32; N] = [10.0, 5.0, 3.0, -4.0, 0.0, 6.0];
const V: [f32; N] = [0.0, -5.0, 3.0, 8.0, 12.0, -6.0];

fn history(tag: &str, map_proj: i32, truelat1: f32, sin: &[f32; N], cos: &[f32; N]) -> (PathBuf, PathBuf) {
    let folder = std::env::temp_dir().join(format!("rw-southern-rotation-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let path = folder.join("wrfout_d01_2026-12-24_13_00_00");
    let mut schema = Schema::new(NcFormat::Offset64);
    let time = schema.def_dim("Time", 0, true).unwrap();
    let strlen = schema.def_dim("DateStrLen", 19, false).unwrap();
    let bottom_top = schema.def_dim("bottom_top", 1, false).unwrap();
    let south_north = schema.def_dim("south_north", 1, false).unwrap();
    let west_east = schema.def_dim("west_east", N, false).unwrap();
    schema.put_global_attr("START_DATE", AttrValue::Text("2026-12-24_12:00:00".into())).unwrap();
    schema.put_global_attr("MAP_PROJ", AttrValue::Ints(vec![map_proj])).unwrap();
    for (name, value) in [("DX", 12000.0), ("DY", 12000.0), ("TRUELAT1", truelat1), ("STAND_LON", -60.0)] {
        schema.put_global_attr(name, AttrValue::Floats(vec![value])).unwrap();
    }
    let times = schema.def_var("Times", NcType::Char, &[time, strlen]).unwrap();
    let mut planes = vec![];
    for (name, values) in [("U10", &U), ("V10", &V), ("XLONG", &LON), ("SINALPHA", sin), ("COSALPHA", cos)] {
        planes.push((schema.def_var(name, NcType::Float, &[time, south_north, west_east]).unwrap(), values));
    }
    let theta = schema.def_var("T", NcType::Float, &[time, bottom_top, south_north, west_east]).unwrap();
    let mut writer = NcWriter::create(&path, schema).unwrap();
    writer.write_record(0, times, VarData::Char(b"2026-12-24_13:00:00")).unwrap();
    for (id, values) in planes {
        writer.write_record(0, id, VarData::F32(values)).unwrap();
    }
    writer.write_record(0, theta, VarData::F32(&[0.0; N])).unwrap();
    writer.finish().unwrap();
    (folder, path)
}

/// geogrid's own words: `alpha = cone (STAND_LON - lon)`, in either hemisphere.
fn geogrid(cone: f32) -> ([f32; N], [f32; N]) {
    let alpha = LON.map(|lon| {
        let mut west = -60.0 - lon;
        if west > 180.0 { west -= 360.0 }
        if west < -180.0 { west += 360.0 }
        (west * cone).to_radians()
    });
    (alpha.map(f32::sin), alpha.map(f32::cos))
}

/// What the file says to wrf-core and to netcrust: the sines both read, and wrf-core's 10 m wind.
fn read(tag: &str, map_proj: i32, truelat1: f32, sin: &[f32; N], cos: &[f32; N]) -> (Vec<f32>, Vec<f64>) {
    let (folder, path) = history(tag, map_proj, truelat1, sin, cos);
    let file = WrfFile::open(&path).unwrap();
    let core: Vec<f32> = file.sinalpha(0).unwrap().iter().map(|v| *v as f32).collect();
    let wind = getvar(&file, "uvmet10", Some(0), &ComputeOpts::default()).unwrap().data;
    let nc = netcrust::open(&path).unwrap();
    let mut crust = *sin;
    nc.earth_sines(&mut crust, LON.iter().map(|v| f64::from(*v)));
    drop((file, nc));
    let _ = std::fs::remove_dir_all(&folder);
    assert_eq!(core.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), crust.map(f32::to_bits).to_vec(), "{tag}: the two readers");
    (core, wind)
}

#[test]
fn a_southern_frame_gives_the_same_earth_wind_with_either_sign() {
    for (tag, map_proj, truelat1, cone) in [("lambert", 1, -25.0, 0.5703), ("polar", 2, -60.0, 1.0)] {
        let (northern, cos) = geogrid(cone);
        let truth = northern.map(|s| -s);
        let (from_wps, wind_wps) = read(&format!("{tag}-wps"), map_proj, truelat1, &northern, &cos);
        let (from_true, wind_true) = read(&format!("{tag}-true"), map_proj, truelat1, &truth, &cos);
        assert_eq!(from_true, truth.to_vec(), "{tag}: the true sign stays as it is");
        assert_eq!(from_wps, truth.to_vec(), "{tag}: geogrid's sign is turned");
        assert_eq!(wind_wps, wind_true, "{tag}");
        // A westerly along the grid, 15 degrees west of STAND_LON: the meridian leans to the east going north there,
        // so east of grid north lies true north and the wind has a southward part.
        assert!(wind_true[0] > 0.0 && wind_true[N] < 0.0, "{tag}: {} {}", wind_true[0], wind_true[N]);
    }
}

#[test]
fn northern_and_unrotated_frames_are_read_as_they_stand() {
    let (sin, cos) = geogrid(0.6225);
    assert_eq!(read("north", 1, 38.5, &sin, &cos).0, sin.to_vec());
    // Earth-relative winds on a southern Lambert grid (hex exports): no rotation, before and after.
    let (none, wind) = read("earth", 1, -25.0, &[0.0; N], &[1.0; N]);
    assert_eq!(none, vec![0.0; N]);
    assert_eq!(wind[..N].iter().map(|v| *v as f32).collect::<Vec<_>>(), U.to_vec());
}

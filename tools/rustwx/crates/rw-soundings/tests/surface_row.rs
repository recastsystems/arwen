//! The surface row of a sounding stands at the ground under the column's own levels, at every door a column comes in.
//!
//! The breakage this prevents: the row carried PSFC, the weight of the air column. In a storm on a 111 m grid that is up to
//! 11 hPa off the pressure at the ground: 10 to 15 soundings of 100 lost their lowest level or more, taken to lie below
//! the ground, and the others had a gap under it that no air of the model fills.
use rustwx_sounding::SoundingColumn;
use rw_soundings::analysis::to_column;
use rw_soundings::columns::write_file;
use rw_soundings::input::{self, Point, RunInfo, Source};
use rw_soundings::store::{RawColumn, Sfc};
use std::path::{Path, PathBuf};

const G: f64 = 9.80665;
const RD: f64 = 287.04;

fn vapour_pressure(td_c: f64) -> f64 {
    6.112 * (17.67 * td_c / (243.5 + td_c)).exp()
}

/// A column on ground `ground_m` high whose pressure there is `ground_hpa`, 40 levels, the lowest `first_m` up; the file's PSFC
/// is the weight of the column, `weight_less_ground` hPa away from it. `push` (hPa) is what the storm adds to the pressure of
/// every level, fading out over the lowest 3 km, as under an updraft or a downdraft.
fn column(ground_m: f64, ground_hpa: f64, first_m: f64, push: f64, weight_less_ground: f64) -> RawColumn {
    let mut c = RawColumn::default();
    let (t0, lapse) = (24.0, 0.0065);
    let mut agl = first_m;
    let (mut p, mut below) = (ground_hpa - push, 0.0);
    for k in 0..40 {
        let t = t0 - lapse * agl;
        let td = t - 4.0;
        // The mean of the layer passed, dry air's constant and the vapour of the level.
        let e = vapour_pressure(td);
        let tv = (t + 0.5 * lapse * (agl - below) + 273.15) * (1.0 + 0.608 * 0.622 * e / (p - e));
        p *= (-G * (agl - below) / (RD * tv)).exp();
        c.p.push(p + push * (1.0 - agl / 3000.0).max(0.0) + 1e-6);
        c.z.push(ground_m + agl);
        c.t.push(t);
        c.td.push(td);
        c.u.push(2.0 + 0.4 * k as f64);
        c.v.push(5.0 - 0.1 * k as f64);
        c.omega.push(0.1);
        below = agl;
        agl += 2.0 * first_m + 12.0 * k as f64;
    }
    let weight = ground_hpa + weight_less_ground;
    c.sfc = Sfc { psfc_hpa: weight, orog_m: ground_m, t2_c: t0 + 0.5, td2_c: t0 - 3.5, u10: 1.5, v10: 5.0 };
    c
}

fn sounding(c: &RawColumn) -> SoundingColumn {
    to_column(c, Default::default()).unwrap()
}

fn vapour(p_hpa: f64, td_c: f64) -> f64 {
    let e = vapour_pressure(td_c);
    0.622 * e / (p_hpa - e)
}

#[test]
fn a_column_in_balance_keeps_its_surface_row() {
    for (ground, hpa) in [(-80.0, 1022.3), (0.0, 1013.2), (350.0, 972.4), (1600.0, 838.1), (3900.0, 622.7)] {
        for first in [4.0, 12.0, 30.0] {
            let filed = column(ground, hpa, first, 0.0, 0.0);
            let mut c = filed.clone();
            c.stand_on_the_lowest_level();
            assert!((c.sfc.psfc_hpa - hpa).abs() < 0.02, "{ground} m, level {first} m up: {} for {hpa}", c.sfc.psfc_hpa);
            assert!((c.sfc.td2_c - filed.sfc.td2_c).abs() < 1e-3);
            let (old, new) = (sounding(&filed), sounding(&c));
            assert_eq!((old.len(), new.len()), (41, 41));
            assert_eq!(old.pressure_hpa[1..], new.pressure_hpa[1..]);
        }
    }
}

#[test]
fn no_level_is_lost_under_an_updraft_or_a_downdraft() {
    // The pressure at the ground is 980 hPa in all of them; the weight says something else, to either side.
    let mut lost = vec![];
    for (push, weight_less_ground) in [(-6.0, 6.3), (-6.0, -3.0), (7.0, -7.4), (7.0, 2.5), (0.0, -11.0), (0.0, 11.0)] {
        let filed = column(300.0, 980.0, 10.0, push, weight_less_ground);
        let mut c = filed.clone();
        c.stand_on_the_lowest_level();
        assert!((c.sfc.psfc_hpa - 980.0).abs() < 0.05, "push {push}: {}", c.sfc.psfc_hpa);
        let new = sounding(&c);
        assert_eq!(new.len(), 41, "every level and the surface row");
        // The row stands where the first level's air puts it: 10 m under it, 1.1 hPa more.
        assert!((new.pressure_hpa[0] - new.pressure_hpa[1] - 1.12).abs() < 0.05, "{:?}", &new.pressure_hpa[..2]);
        // The 2 m vapour is the model's, whatever pressure stands beside it; the other values are the file's.
        let (was, is) = (vapour(filed.sfc.psfc_hpa, filed.sfc.td2_c), vapour(c.sfc.psfc_hpa, c.sfc.td2_c));
        assert!((is / was - 1.0).abs() < 2e-3, "{was} {is}");
        assert_eq!((c.sfc.t2_c, c.sfc.orog_m, c.sfc.u10, c.sfc.v10), (filed.sfc.t2_c, filed.sfc.orog_m, filed.sfc.u10, filed.sfc.v10));
        lost.push(41 - sounding(&filed).len());
    }
    assert_eq!((lost[0], lost[5]), (0, 0), "a column heavier than the pressure loses none");
    assert!(lost[1] >= 1 && lost[2] >= 2 && lost[4] >= 3, "the weight lost levels here: {lost:?}");
}

#[test]
fn a_column_without_model_levels_of_its_own_keeps_the_files_surface_pressure() {
    // On pressure levels: a file that has no P and PB.
    let mut c = column(300.0, 980.0, 10.0, 0.0, -4.0);
    c.p = (0..40).map(|k| 975.0 - 20.0 * k as f64).collect();
    let before = c.sfc;
    c.stand_on_the_lowest_level();
    assert_eq!((c.sfc.psfc_hpa, c.sfc.td2_c), (before.psfc_hpa, before.td2_c));
    // The lowest level too far up, under the ground, missing; no level at all.
    type Spoil = fn(&mut RawColumn);
    let spoils: [Spoil; 4] = [|c| c.z[0] = 900.0, |c| c.z[0] = 295.0, |c| c.p[0] = f64::NAN, |c| c.p.clear()];
    for spoil in spoils {
        let mut c = column(300.0, 980.0, 10.0, 0.0, -4.0);
        spoil(&mut c);
        c.stand_on_the_lowest_level();
        assert_eq!(c.sfc.psfc_hpa, 976.0);
    }
    // A frame that holds no PSFC, or no 2 m vapour, has its pressure at the ground all the same.
    let mut c = column(300.0, 980.0, 10.0, 0.0, f64::NAN);
    c.stand_on_the_lowest_level();
    assert!((c.sfc.psfc_hpa - 980.0).abs() < 0.05 && c.sfc.td2_c == 20.5);
}

fn scratch(name: &str) -> PathBuf {
    let folder = std::env::temp_dir().join(format!("rw-soundings-surface-row-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    folder.join(name)
}

fn at(path: &Path, points: &[Point]) -> Vec<RawColumn> {
    let source = Source { path: path.to_path_buf(), domain: "d01".into(), member: "det".into() };
    input::read(&source, points).unwrap().remove(0).columns.into_iter().map(Option::unwrap).collect()
}

/// A history file, the column store made from it (old ones too: nothing in the store has changed) and a column handed over as
/// JSON give one surface row, at the ground under the levels.
#[test]
fn every_door_gives_the_same_surface_row() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/iowa_20260728_06z.nc");
    let f = wrf_core::WrfFile::open(&path).unwrap();
    let grid = input::wrf_grid(&f, &path, 0).unwrap();
    let n = grid.nx * grid.ny;
    let cells: Vec<usize> = (0..n).filter(|i| (1..grid.nx - 1).contains(&(i % grid.nx)) && (1..grid.ny - 1).contains(&(i / grid.nx))).step_by(3).collect();
    let points: Vec<Point> = cells.iter().map(|&i| Point { label: format!("c{i}"), lat: grid.lat[i], lon: grid.lon[i] }).collect();
    let from_file = at(&path, &points);

    let store = scratch("frame.wcol");
    write_file(&store, &grid, "d01", "det", 1_785_218_400, 16, true, &RunInfo::default()).unwrap();
    let from_store = at(&store, &points);

    let bare: Vec<RawColumn> = cells.iter().zip(&from_file).map(|(&i, c)| RawColumn { sfc: Sfc { psfc_hpa: grid.ps[i] / 100.0, td2_c: grid.td2(i), ..c.sfc }, ..c.clone() }).collect();
    let json = scratch("frame.json");
    std::fs::write(&json, serde_json::to_vec(&serde_json::json!({"valid": "2026-07-28T06:00:00Z", "columns": bare})).unwrap()).unwrap();
    let from_json = at(&json, &points);
    let _ = std::fs::remove_dir_all(json.parent().unwrap());

    let mut moved = 0.0_f64;
    for (k, &i) in cells.iter().enumerate() {
        let above = grid.above[i];
        let tv = (grid.t[i] + 273.15) * (1.0 + 0.608 * vapour(grid.p[i] / 100.0, grid.td[i])) + 0.00325 * above;
        let want = grid.p[i] / 100.0 * (G * above / (RD * tv)).exp();
        for (door, c) in [("file", &from_file[k]), ("store", &from_store[k]), ("json", &from_json[k])] {
            // A point is found on the grid through 32-bit coordinates, a few metres off the cell's middle.
            assert!((c.sfc.psfc_hpa - want).abs() < 0.03, "{door}, cell {i}: {} for {want}", c.sfc.psfc_hpa);
            assert!((c.sfc.td2_c - from_file[k].sfc.td2_c).abs() < 0.01, "{door}, cell {i}");
            assert_eq!(sounding(c).len(), grid.nz + 1, "{door}, cell {i}: a level was lost");
        }
        let direct = grid.column((i % grid.nx) as f64, (i / grid.nx) as f64);
        assert!((direct.sfc.psfc_hpa - want).abs() < 1e-3);
        moved = moved.max((want - grid.ps[i] / 100.0).abs());
    }
    assert!(moved > 0.01 && moved < 3.0, "{moved} hPa: the frame's weight and pressure are near each other and not one");
}

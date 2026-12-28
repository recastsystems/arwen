//! landuse_init and real.exe's land and soil categories on the host (gpuwm/core/landuse.py).  Each entry gives the
//! values of the NumPy statements it replaced (tests/numpy_references.py), rounding for rounding.
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use crate::parallel::run_ranges;
use crate::soil_fields::{guarded, Shared};
use crate::{ERR_DIMENSION, ERR_NONFINITE, ERR_NULL, OK};

/// Whole-number categories of a f64 field; `ERR_NONFINITE` when one is not a finite whole number.
///
/// # Safety
/// `values` and `out` hold `cells` values.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_integer_categories(values: *const f64, cells: usize, out: *mut i32, workers: usize) -> i32 {
    guarded(|| {
        if cells == 0 { return OK; }
        if values.is_null() || out.is_null() { return ERR_NULL; }
        if workers == 0 { return ERR_DIMENSION; }
        let (values, out, bad) = (Shared::of(values), Shared(out), AtomicU64::new(0));
        run_ranges(cells, workers, |start, stop| {
            let mut broken = 0;
            for i in start..stop {
                let value = values.at(i);
                broken += (!value.is_finite() || value != value.round_ties_even()) as u64;
                out.put(i, value as i32);
            }
            bad.fetch_add(broken, Ordering::Relaxed);
        });
        if bad.into_inner() > 0 { ERR_NONFINITE } else { OK }
    })
}

/// The soil category matched to the land mask: silty clay loam (8) on land whose soil is water, water soil off land.
///
/// # Safety
/// Every field holds `cells` values.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_match_soil(
    soil: *const i32, land: *const u8, cells: usize, water_soil: i32, out: *mut i32, workers: usize) -> i32 {
    guarded(|| {
        if cells == 0 { return OK; }
        if soil.is_null() || land.is_null() || out.is_null() { return ERR_NULL; }
        if workers == 0 { return ERR_DIMENSION; }
        let (soil, land, out) = (Shared::of(soil), Shared::of(land), Shared(out));
        run_ranges(cells, workers, |start, stop| for i in start..stop {
            let own = soil.at(i);
            out.put(i, if land.at(i) == 0 { water_soil } else if own == water_soil { 8 } else { own });
        });
        OK
    })
}

/// Vegetation category, land, lake, sea ice (XICE at the threshold) and the cells given the ice category (sea ice or
/// `ice`), from the raw land use.  `codes` is water, lake, ice.
///
/// # Safety
/// Every field holds `cells` values; `ice` may be null.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_land_categories(
    raw: *const i32, xice: *const f32, ice: *const u8, cells: usize, codes: *const i32, threshold: f64,
    category: *mut i32, land: *mut u8, lake: *mut u8, seaice: *mut u8, iced: *mut u8, workers: usize) -> i32 {
    guarded(|| {
        if cells == 0 { return OK; }
        if raw.is_null() || xice.is_null() || codes.is_null() || category.is_null() || land.is_null() || lake.is_null()
            || seaice.is_null() || iced.is_null() { return ERR_NULL; }
        if workers == 0 { return ERR_DIMENSION; }
        let (water_code, lake_code, ice_code) = (*codes, *codes.add(1), *codes.add(2));
        let threshold = threshold as f32;
        let (raw, xice, ice) = (Shared::of(raw), Shared::of(xice), Shared::of(ice));
        let (category, land, lake) = (Shared(category), Shared(land), Shared(lake));
        let (seaice, iced) = (Shared(seaice), Shared(iced));
        run_ranges(cells, workers, |start, stop| for i in start..stop {
            let own = raw.at(i);
            let frozen = xice.at(i) >= threshold;
            let taken = frozen || (!ice.is_null() && ice.at(i) != 0);
            let kind = if taken { ice_code } else if own == 0 || own == lake_code { water_code } else { own };
            category.put(i, kind);
            land.put(i, (kind != water_code) as u8);
            lake.put(i, (own == lake_code) as u8);
            seaice.put(i, frozen as u8);
            iced.put(i, taken as u8);
        });
        OK
    })
}

/// real.exe's last pass: a column whose land and soil categories disagree becomes land where its soil temperature is
/// above 1 K, else water where its sea temperature is.  `counts` is (disagreeing, unresolved, first unresolved cell);
/// nothing is written while a column is unresolved.
///
/// # Safety
/// Every field holds `cells` values, `counts` three; `soil_temperature` and `sea` may be null.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_reconcile_land(
    category: *mut i32, soil: *mut i32, land: *const u8, soil_temperature: *const f64, sea: *const f64, cells: usize,
    water: i32, water_soil: i32, counts: *mut u64, workers: usize) -> i32 {
    guarded(|| {
        if counts.is_null() { return ERR_NULL; }
        let counts = std::slice::from_raw_parts_mut(counts, 3);
        counts.fill(0);
        if cells == 0 { return OK; }
        if category.is_null() || soil.is_null() || land.is_null() { return ERR_NULL; }
        if workers == 0 { return ERR_DIMENSION; }
        let (category, soil, land) = (Shared(category), Shared(soil), Shared::of(land));
        let (warm, sea) = (Shared::of(soil_temperature), Shared::of(sea));
        let differ = |i: usize| (land.at(i) != 0) == (soil.at(i) == water_soil);
        let to_land = |i: usize| !warm.is_null() && warm.at(i) > 1.0;
        let to_water = |i: usize| !sea.is_null() && sea.at(i) > 1.0;
        let (all, open, first) = (AtomicU64::new(0), AtomicU64::new(0), AtomicUsize::new(usize::MAX));
        run_ranges(cells, workers, |start, stop| for i in start..stop {
            if differ(i) {
                all.fetch_add(1, Ordering::Relaxed);
                if !to_land(i) && !to_water(i) {
                    open.fetch_add(1, Ordering::Relaxed);
                    first.fetch_min(i, Ordering::Relaxed);
                }
            }
        });
        (counts[0], counts[1]) = (all.into_inner(), open.into_inner());
        if counts[1] > 0 { counts[2] = first.into_inner() as u64; return OK; }
        if counts[0] > 0 {
            run_ranges(cells, workers, |start, stop| for i in start..stop {
                if differ(i) {
                    let ground = to_land(i);
                    category.put(i, if ground { 5 } else { water });
                    soil.put(i, if ground { 8 } else { water_soil });
                }
            });
        }
        OK
    })
}

/// The first cell (of `land`, when given) whose category is not among the `count` allowed flags (category 1 first);
/// `cells` when there is none.
///
/// # Safety
/// `category` and `land` (which may be null) hold `cells` values, `allowed` `count` flags.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_first_other_category(
    category: *const i32, land: *const u8, cells: usize, allowed: *const u8, count: usize, first: *mut u64,
    workers: usize) -> i32 {
    guarded(|| {
        if first.is_null() { return ERR_NULL; }
        *first = cells as u64;
        if cells == 0 { return OK; }
        if category.is_null() || allowed.is_null() { return ERR_NULL; }
        if workers == 0 { return ERR_DIMENSION; }
        let allowed = std::slice::from_raw_parts(allowed, count);
        let (category, land, found) = (Shared::of(category), Shared::of(land), AtomicUsize::new(cells));
        run_ranges(cells, workers, |start, stop| {
            let bad = |&i: &usize| {
                let kind = category.at(i);
                (land.is_null() || land.at(i) != 0) && !(kind >= 1 && kind as usize <= count && allowed[kind as usize - 1] != 0)
            };
            if let Some(i) = (start..stop).find(bad) { found.fetch_min(i, Ordering::Relaxed); }
        });
        *first = found.into_inner() as u64;
        OK
    })
}

/// landuse_init's fields.  `table` holds, a category, ALBBCK, its value under snow, MAVAIL, EMBCK, Z0 and THC; `out`
/// takes SNOWC, MAVAIL, Z0, ALBBCK, ALBEDO, EMBCK, EMISS, THC, LANDMASK, XLAND and LAKEMASK one after another.  With
/// `monthly` and `snow_albedo` the background albedo is real.exe's monthly one off the ice and a snow cell takes the
/// latter.
///
/// # Safety
/// Fields hold `cells` values, `table` categories*6, `out` 11*cells; every category lies in 1..=categories.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_landuse_fields(
    category: *const i32, land: *const u8, lake: *const u8, seaice: *const u8, snow: *const f32, xice: *const f32,
    monthly: *const f32, snow_albedo: *const f32, cells: usize, table: *const f32, categories: usize, water_albedo: f64,
    fractional: u32, out: *mut f32, workers: usize) -> i32 {
    guarded(|| {
        if cells == 0 { return OK; }
        if category.is_null() || land.is_null() || lake.is_null() || seaice.is_null() || snow.is_null() || xice.is_null()
            || table.is_null() || out.is_null() || monthly.is_null() != snow_albedo.is_null() { return ERR_NULL; }
        if workers == 0 { return ERR_DIMENSION; }
        let table = std::slice::from_raw_parts(table, categories * 6);
        let water_albedo = water_albedo as f32;
        let (category, land, lake, seaice) = (Shared::of(category), Shared::of(land), Shared::of(lake), Shared::of(seaice));
        let (snow, xice, monthly, snow_albedo) =
            (Shared::of(snow), Shared::of(xice), Shared::of(monthly), Shared::of(snow_albedo));
        let out = Shared(out);
        run_ranges(cells, workers, |start, stop| for i in start..stop {
            let row = &table[(category.at(i) as usize - 1) * 6..][..6];
            let (ice, covered) = (seaice.at(i) != 0, snow.at(i) >= 10.0);
            let mut background = row[0];
            let mut albedo = if covered { row[1] } else { row[0] };
            if !monthly.is_null() {
                if !ice { background = monthly.at(i); }
                albedo = if covered { snow_albedo.at(i) } else { background };
            }
            let mut emission = row[3];
            if ice {
                let part = xice.at(i);
                albedo = background;
                if fractional != 0 {
                    albedo = part * background + (1.0 - part) * water_albedo;
                    emission = part * row[3] + (1.0 - part) * 0.98;
                }
            }
            let land = land.at(i) != 0;
            let fields = [covered as u8 as f32, row[2], row[4], background, albedo, row[3], emission, row[5],
                          land as u8 as f32, if land { 1.0 } else { 2.0 }, lake.at(i) as f32];
            for (k, value) in fields.into_iter().enumerate() { out.put(k * cells + i, value); }
        });
        OK
    })
}

/// `values / divisor` over land, `water` where `landmask` is below 0.5.
///
/// # Safety
/// Fields hold `cells` values.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_land_share_f32(
    values: *const f32, divisor: f64, landmask: *const f32, cells: usize, water: f64, out: *mut f32, workers: usize) -> i32 {
    guarded(|| {
        if cells == 0 { return OK; }
        if values.is_null() || landmask.is_null() || out.is_null() { return ERR_NULL; }
        if workers == 0 { return ERR_DIMENSION; }
        let (divisor, water) = (divisor as f32, water as f32);
        let (values, landmask, out) = (Shared::of(values), Shared::of(landmask), Shared(out));
        run_ranges(cells, workers, |start, stop| for i in start..stop {
            out.put(i, if landmask.at(i) < 0.5 { water } else { values.at(i) / divisor });
        });
        OK
    })
}

//! The start's soil on the host: columns between depths, a donor's land under a grid, soil water on another land
//! model's hydraulics, and real.exe's column under sea ice.  Each entry gives the values of the NumPy statements it
//! replaced (tests/numpy_references.py), rounding for rounding.
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::parallel::run_ranges;
use crate::{ERR_DIMENSION, ERR_NULL, ERR_PANIC, OK};

pub(crate) fn guarded(body: impl FnOnce() -> i32) -> i32 { catch_unwind(AssertUnwindSafe(body)).unwrap_or(ERR_PANIC) }

#[derive(Clone, Copy)]
pub(crate) struct Shared<T>(pub(crate) *mut T);
unsafe impl<T> Send for Shared<T> {}
unsafe impl<T> Sync for Shared<T> {}
impl<T: Copy> Shared<T> {
    pub(crate) fn of(p: *const T) -> Self { Shared(p as *mut T) }
    #[inline(always)]
    pub(crate) fn at(self, i: usize) -> T { unsafe { *self.0.add(i) } }
    #[inline(always)]
    pub(crate) fn put(self, i: usize, value: T) { unsafe { *self.0.add(i) = value } }
    #[inline(always)]
    pub(crate) fn is_null(self) -> bool { self.0.is_null() }
    pub(crate) unsafe fn block<'a>(self, start: usize, stop: usize) -> &'a [T] { std::slice::from_raw_parts(self.0.add(start), stop - start) }
    pub(crate) unsafe fn block_mut<'a>(self, start: usize, stop: usize) -> &'a mut [T] { std::slice::from_raw_parts_mut(self.0.add(start), stop - start) }
}

impl Shared<u8> {
    #[inline(always)]
    pub(crate) fn of_bytes(self, at: usize) -> *mut u8 { unsafe { self.0.add(at) } }
}

/// A f32 or f64 field, read as f64.
#[derive(Clone, Copy)]
pub(crate) struct Field { pub(crate) at: *const u8, pub(crate) kind: u32 }
unsafe impl Send for Field {}
unsafe impl Sync for Field {}
impl Field {
    #[inline(always)]
    pub(crate) fn get(self, i: usize) -> f64 {
        unsafe { if self.kind == 4 { *(self.at as *const f32).add(i) as f64 } else { *(self.at as *const f64).add(i) } }
    }
}

// NumPy's maximum and minimum of two values: a NaN wins, and of two equal ones the second.
pub(crate) fn most(a: f64, b: f64) -> f64 { if a > b || a.is_nan() { a } else { b } }
pub(crate) fn least(a: f64, b: f64) -> f64 { if a < b || a.is_nan() { a } else { b } }

/// Fields between two of a stack's: `(s[first] * w0 + s[second] * w1) / w2` for each asked one, each step in the stack's
/// own precision.
///
/// # Safety
/// `samples` holds have*cells values of `kind` (4 or 8) bytes, `out` want*cells; `first` and `second` hold `want` places
/// in the stack and `weights` want*3 values.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_blend_fields(
    samples: *const u8, kind: u32, have: usize, cells: usize, first: *const i64, second: *const i64, weights: *const f64,
    want: usize, out: *mut u8, workers: usize) -> i32 {
    guarded(|| {
        if want * cells == 0 { return OK; }
        if samples.is_null() || first.is_null() || second.is_null() || weights.is_null() || out.is_null() { return ERR_NULL; }
        let (first, second) = (std::slice::from_raw_parts(first, want), std::slice::from_raw_parts(second, want));
        let weights = std::slice::from_raw_parts(weights, want * 3);
        if workers == 0 || first.iter().chain(second).any(|&l| l < 0 || l as usize >= have) { return ERR_DIMENSION; }
        macro_rules! blend { ($t:ty) => {{
            let (samples, out) = (Shared::of(samples as *const $t), Shared(out as *mut $t));
            run_ranges(cells, workers, |start, stop| for k in 0..want {
                let (a, b) = (first[k] as usize * cells, second[k] as usize * cells);
                let w: [$t; 3] = std::array::from_fn(|n| weights[3 * k + n] as $t);
                for i in start..stop { out.put(k * cells + i, (samples.at(a + i) * w[0] + samples.at(b + i) * w[1]) / w[2]); }
            });
        }}; }
        match kind { 4 => blend!(f32), 8 => blend!(f64), _ => return ERR_DIMENSION }
        OK
    })
}

/// The mean of a raster's finite values within a target cell's footprint: `up` rows and `across[cell]` columns each
/// side of its own pixel; NaN and not found where there is none.
///
/// # Safety
/// `raster` holds rows*columns values of `kind` (4 or 8) bytes; `row`, `column`, `across`, `out` and `found` one a cell.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_footprint_mean(
    raster: *const u8, kind: u32, rows: usize, columns: usize, row: *const i64, column: *const i64, up: i64, across: *const i64,
    cells: usize, out: *mut f64, found: *mut u8, workers: usize) -> i32 {
    guarded(|| {
        if cells == 0 { return OK; }
        if raster.is_null() || row.is_null() || column.is_null() || across.is_null() || out.is_null() || found.is_null() {
            return ERR_NULL;
        }
        if workers == 0 || rows * columns == 0 { return ERR_DIMENSION; }
        let (row, column, across) = (Shared::of(row), Shared::of(column), Shared::of(across));
        let (out, found) = (Shared(out), Shared(found));
        let (last_j, last_i) = (rows as i64 - 1, columns as i64 - 1);
        macro_rules! mean { ($t:ty) => {{
            let raster = Shared::of(raster as *const $t);
            run_ranges(cells, workers, |start, stop| for at in start..stop {
                let (j, i, reach) = (row.at(at), column.at(at), across.at(at));
                let (mut total, mut count) = (0.0f64, 0u64);
                if (0..=last_j).contains(&j) && (0..=last_i).contains(&i) {
                    for dj in -up..=up {
                        let line = (j + dj).clamp(0, last_j) * (last_i + 1);
                        for di in -reach..=reach {
                            let value = raster.at((line + (i + di).clamp(0, last_i)) as usize);
                            if value.is_finite() { total += value as f64; count += 1; }
                        }
                    }
                }
                out.put(at, if count > 0 { total / count as f64 } else { f64::NAN });
                found.put(at, (count > 0) as u8);
            });
        }}; }
        match kind { 4 => mean!(f32), 8 => mean!(f64), _ => return ERR_DIMENSION }
        OK
    })
}

/// A donor grid's land under a grid's points: bilinear among the donor's land points, else the nearest donor land
/// point within `radius` cells; NaN and not found where there is none.
///
/// # Safety
/// `values` holds levels*donor_rows*donor_columns values of `kind` (4 or 8) bytes, `land` one flag a donor point; `x`
/// and `y` `cells` places on the donor grid from 0; `out` levels*cells, `found` `cells`.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_sample_land(
    values: *const u8, kind: u32, land: *const u8, levels: usize, donor_rows: usize, donor_columns: usize, x: *const f64,
    y: *const f64, cells: usize, radius: usize, out: *mut f32, found: *mut u8, workers: usize) -> i32 {
    guarded(|| {
        if cells == 0 { return OK; }
        if values.is_null() || land.is_null() || x.is_null() || y.is_null() || out.is_null() || found.is_null() {
            return ERR_NULL;
        }
        if workers == 0 || !matches!(kind, 4 | 8) || donor_rows * donor_columns == 0 { return ERR_DIMENSION; }
        let (values, land, x, y) = (Field { at: values, kind }, Shared::of(land), Shared::of(x), Shared::of(y));
        let (out, found) = (Shared(out), Shared(found));
        let plane = donor_rows * donor_columns;
        let (last_j, last_i) = (donor_rows as i64 - 1, donor_columns as i64 - 1);
        let reach = radius as i64;
        let mut offsets: Vec<(i64, i64)> = (-reach..=reach).flat_map(|dj| (-reach..=reach).map(move |di| (dj, di))).collect();
        offsets.sort_by_key(|&(dj, di)| dj * dj + di * di);
        let place = |j: i64, i: i64| (j.clamp(0, last_j) * (last_i + 1) + i.clamp(0, last_i)) as usize;
        run_ranges(cells, workers, |start, stop| for at in start..stop {
            let (x, y) = (x.at(at), y.at(at));
            let inside = x >= 0.0 && x <= last_i as f64 && y >= 0.0 && y <= last_j as f64;
            let (px, py) = if inside { (x, y) } else { (0.0, 0.0) };
            let (i0, j0) = (px.floor(), py.floor());
            let (fx, fy) = (px - i0, py - j0);
            let (i0, j0) = (i0 as i64, j0 as i64);
            let corners = [(0, 0, (1.0 - fx) * (1.0 - fy)), (0, 1, fx * (1.0 - fy)), (1, 0, (1.0 - fx) * fy), (1, 1, fx * fy)]
                .map(|(dj, di, w)| {
                    let donor = place(j0 + dj, i0 + di);
                    (donor, if inside && land.at(donor) != 0 && w > 0.0 { w } else { 0.0 })
                });
            let weight = corners.iter().fold(0.0, |sum, corner| sum + corner.1);
            let mut known = weight > 0.0;
            if known {
                for k in 0..levels {
                    let total = corners.iter().fold(0.0, |sum, &(donor, w)| sum + values.get(k * plane + donor) * w);
                    out.put(k * cells + at, (total / weight) as f32);
                }
            } else {
                let near = if inside && radius > 0 {
                    let (ci, cj) = (x.round_ties_even() as i64, y.round_ties_even() as i64);
                    offsets.iter().map(|&(dj, di)| place(cj + dj, ci + di)).find(|&donor| land.at(donor) != 0)
                } else { None };
                known = near.is_some();
                for k in 0..levels { out.put(k * cells + at, near.map_or(f32::NAN, |donor| values.get(k * plane + donor) as f32)); }
            }
            found.put(at, known as u8);
        });
        OK
    })
}

/// Soil water moved between two land models' hydraulics on the cells of `usable` (with `whole`, those of them whose
/// whole column is finite):
/// `WP_t + (theta - WP_s) / (FC_s - WP_s) * (FC_t - WP_t)`, with the source's saturation the water above field capacity
/// between field capacity and saturation; bounded by the target's air-dry and saturation values.
///
/// # Safety
/// `theta` and `out` hold levels*cells values of `kind` (4 or 8) bytes; `source` 3*cells (wilting point, field capacity,
/// saturation or NaN; `saturated` says whether it has one), `target` 4*cells (wilting point, field capacity, air dry,
/// saturation), `usable` and `cells_out` one flag a cell.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_soil_water_remap(
    theta: *const u8, kind: u32, levels: usize, cells: usize, usable: *const u8, source: *const f64, saturated: u32,
    target: *const f64, whole: u32, out: *mut u8, cells_out: *mut u8, bounded: *mut u64, workers: usize) -> i32 {
    guarded(|| {
        if theta.is_null() || usable.is_null() || source.is_null() || target.is_null() || out.is_null()
            || cells_out.is_null() || bounded.is_null() { return ERR_NULL; }
        if workers == 0 || !matches!(kind, 4 | 8) { return ERR_DIMENSION; }
        let (theta, usable, source, target) = (Field { at: theta, kind }, Shared::of(usable), Shared::of(source), Shared::of(target));
        let (out32, out64, chosen, count) = (Shared(out as *mut f32), Shared(out as *mut f64), Shared(cells_out), AtomicU64::new(0));
        run_ranges(cells, workers, |start, stop| {
            let mut moved = 0;
            for at in start..stop {
                let taken = usable.at(at) != 0 && (whole == 0 || (0..levels).all(|k| theta.get(k * cells + at).is_finite()));
                chosen.put(at, taken as u8);
                let [wp_s, fc_s, sat_s] = [0, 1, 2].map(|n| source.at(n * cells + at));
                let [wp_t, fc_t, dry_t, sat_t] = [0, 1, 2, 3].map(|n| target.at(n * cells + at));
                for k in 0..levels {
                    let place = k * cells + at;
                    let old = theta.get(place);
                    let mut value = old;
                    if taken {
                        let mut raw = wp_t + (old - wp_s) / (fc_s - wp_s) * (fc_t - wp_t);
                        if saturated != 0 && old > fc_s {
                            let room = if sat_s > fc_s { sat_s - fc_s } else { 1.0 };
                            raw = fc_t + least((old - fc_s) / room, 1.0) * (sat_t - fc_t);
                        }
                        value = least(most(raw, dry_t), sat_t);
                        moved += (value != raw) as u64;
                    }
                    if kind == 4 { out32.put(place, value as f32) } else { out64.put(place, value) }
                }
            }
            count.fetch_add(moved, Ordering::Relaxed);
        });
        *bounded = count.into_inner();
        OK
    })
}

/// real.exe's skin and column under sea ice (adjust_for_seaice_post, the RUC arm), in f32.
///
/// # Safety
/// `xice`, `tsk`, `sst` (or null) and `deep` hold `cells` values, `ice` one flag a cell (or null: ice where XICE > 0);
/// `skin` receives `cells`; the soil fields hold levels*cells and change on the ice cells.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_sea_ice_column_f32(
    xice: *const f32, tsk: *const f32, sst: *const f32, deep: *const f32, ice: *const u8, levels: usize, cells: usize,
    skin: *mut f32, temperature: *mut f32, moisture: *mut f32, liquid: *mut f32, workers: usize) -> i32 {
    guarded(|| {
        if [xice, tsk, deep].iter().any(|p| p.is_null()) || skin.is_null() || temperature.is_null() || moisture.is_null()
            || liquid.is_null() { return ERR_NULL; }
        if workers == 0 || levels < 2 { return ERR_DIMENSION; }
        let (xice, tsk, sst, deep, ice) = (Shared::of(xice), Shared::of(tsk), Shared::of(sst), Shared::of(deep), Shared::of(ice));
        let (skin, temperature, moisture, liquid) = (Shared(skin), Shared(temperature), Shared(moisture), Shared(liquid));
        let layer = 3.0f32 / levels as f32;
        run_ranges(cells, workers, |start, stop| for at in start..stop {
            let (share, own) = (xice.at(at), tsk.at(at));
            if !(if ice.is_null() { share > 0.0 } else { ice.at(at) != 0 }) { skin.put(at, own); continue; }
            let sea = if sst.is_null() { own } else { sst.at(at) };
            let water = if (170.0..=400.0).contains(&sea) { sea } else { own };
            let cold = if 271.4 < own { 271.4 } else { own };
            let surface = share * cold + (1.0 - share) * water;
            skin.put(at, surface);
            let bottom = deep.at(at);
            for k in 0..levels {
                let value = if k + 1 == levels { bottom } else if k == 0 { surface } else {
                    let middle = layer / 4.0 + (k as f32 - 1.0) * layer;
                    ((3.0 - middle) * surface + middle * bottom) / 3.0
                };
                temperature.put(k * cells + at, value);
                moisture.put(k * cells + at, 1.0);
                liquid.put(k * cells + at, 0.0);
            }
        });
        OK
    })
}

//! What the surface of a start is decided with: tests of a field against numbers, columns drawn between two depths, what a
//! flagged part of a field holds, and the weights that carry a high-resolution field onto its baseline.  Each entry gives
//! the values of the NumPy statements it replaced (tests/numpy_references.py), rounding for rounding.
use std::sync::atomic::{AtomicU64, Ordering};

use crate::parallel::run_ranges;
use crate::snow_points::share;
use crate::soil_fields::{guarded, least, most, Field, Shared};
use crate::soil_mesh::pairwise;
use crate::{ERR_DIMENSION, ERR_NONFINITE as REFUSED, ERR_NULL, OK};

/// Flag (`out`, or null for the count alone) and count the cells of a field that pass a test: 0 at least `low`, 1 above
/// it, 2 below it, 3 at most it, 4 within `low..=high`, 5 zero or one, 6 finite.  A NaN passes none.
///
/// # Safety
/// `values` holds `cells` values of `kind` (4 or 8) bytes, `out` as many bytes or null.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_compare(
    values: *const u8, kind: u32, op: u32, low: f64, high: f64, cells: usize, out: *mut u8, count: *mut u64,
    workers: usize) -> i32 {
    guarded(|| {
        if count.is_null() || (cells > 0 && values.is_null()) { return ERR_NULL; }
        if !matches!(kind, 4 | 8) || op > 6 { return ERR_DIMENSION; }
        let (values, out, keep) = (Field { at: values, kind }, Shared(out), !out.is_null());
        let total = AtomicU64::new(0);
        let pass = |x: f64| match op {
            0 => x >= low,
            1 => x > low,
            2 => x < low,
            3 => x <= low,
            4 => x >= low && x <= high,
            5 => x == 0.0 || x == 1.0,
            _ => x.is_finite(),
        };
        run_ranges(cells, share(cells, workers), |start, stop| {
            let mut here = 0u64;
            for at in start..stop {
                let yes = pass(values.get(at));
                here += u64::from(yes);
                if keep { out.put(at, u8::from(yes)); }
            }
            total.fetch_add(here, Ordering::Relaxed);
        });
        *count = total.load(Ordering::Relaxed);
        OK
    })
}

/// `(value / divisor) * factor` in f64; no division for a divisor of one.
///
/// # Safety
/// `values` holds `cells` values of `kind` (4 or 8) bytes, `out` `cells` values.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_scaled(
    values: *const u8, kind: u32, divisor: f64, factor: f64, cells: usize, out: *mut f64, workers: usize) -> i32 {
    guarded(|| {
        if cells == 0 { return OK; }
        if values.is_null() || out.is_null() { return ERR_NULL; }
        if !matches!(kind, 4 | 8) { return ERR_DIMENSION; }
        let (values, out) = (Field { at: values, kind }, Shared(out));
        run_ranges(cells, share(cells, workers), |start, stop| for at in start..stop {
            let value = values.get(at);
            out.put(at, if divisor == 1.0 { value * factor } else { value / divisor * factor });
        });
        OK
    })
}

/// A column drawn straight between its top value and the one at `reach`: `(top*(reach - z) + bottom*z)/reach` at each depth.
///
/// # Safety
/// `depths` holds `levels` values, `top` and `bottom` `columns`, `out` levels*columns.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_depth_line_f64(
    depths: *const f64, levels: usize, reach: f64, top: *const f64, bottom: *const f64, columns: usize, out: *mut f64,
    workers: usize) -> i32 {
    guarded(|| {
        if levels * columns == 0 { return OK; }
        if depths.is_null() || top.is_null() || bottom.is_null() || out.is_null() { return ERR_NULL; }
        let depths = std::slice::from_raw_parts(depths, levels);
        let (top, bottom, out) = (Shared::of(top), Shared::of(bottom), Shared(out));
        run_ranges(columns, share(levels * columns, workers), |start, stop| for (k, &z) in depths.iter().enumerate() {
            for at in start..stop { out.put(k * columns + at, (top.at(at) * (reach - z) + bottom.at(at) * z) / reach); }
        });
        OK
    })
}

/// What the flagged columns of a volume hold, in `out`: values, not finite, below `low` or above `high`, least and
/// greatest of the finite ones, their sum over the first level (NumPy's pairwise order).
///
/// # Safety
/// `values` holds levels*columns values of `kind` (4 or 8) bytes, `flag` `columns` bytes, `out` six values.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_flagged_range(
    values: *const u8, kind: u32, levels: usize, columns: usize, flag: *const u8, low: f64, high: f64, out: *mut f64) -> i32 {
    guarded(|| {
        if out.is_null() || (levels * columns > 0 && (values.is_null() || flag.is_null())) { return ERR_NULL; }
        if !matches!(kind, 4 | 8) { return ERR_DIMENSION; }
        let values = Field { at: values, kind };
        let places: Vec<usize> = (0..if levels == 0 { 0 } else { columns }).filter(|&at| *flag.add(at) != 0).collect();
        let mut told = [(places.len() * levels) as f64, 0.0, 0.0, f64::INFINITY, f64::NEG_INFINITY, 0.0];
        for k in 0..levels {
            for &at in &places {
                let value = values.get(k * columns + at);
                if !value.is_finite() { told[1] += 1.0 } else { (told[3], told[4]) = (told[3].min(value), told[4].max(value)) }
                if value < low || value > high { told[2] += 1.0; }
            }
        }
        told[5] = pairwise(&places.iter().map(|&at| values.get(at)).collect::<Vec<_>>());
        std::slice::from_raw_parts_mut(out, 6).copy_from_slice(&told);
        OK
    })
}

/// The flagged columns of a field or volume side by side (`back` false), or such a block put back on them (`back` true).
///
/// # Safety
/// `field` holds levels*columns items of `item` (1, 2, 4 or 8) bytes, `flag` `columns` bytes, `packed` `levels` items for
/// each flagged one.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_flagged_columns(
    field: *mut u8, item: usize, levels: usize, columns: usize, flag: *const u8, packed: *mut u8, back: u32,
    workers: usize) -> i32 {
    guarded(|| {
        if levels == 0 || columns == 0 { return OK; }
        if field.is_null() || flag.is_null() { return ERR_NULL; }
        if !matches!(item, 1 | 2 | 4 | 8) { return ERR_DIMENSION; }
        let places: Vec<usize> = (0..columns).filter(|&at| *flag.add(at) != 0).collect();
        if places.is_empty() { return OK; }
        if packed.is_null() { return ERR_NULL; }
        let (field, packed) = (Shared(field), Shared(packed));
        run_ranges(levels, share(levels * columns, workers), |start, stop| for k in start..stop {
            for (n, &at) in places.iter().enumerate() {
                let (whole, small) = ((field, (k * columns + at) * item), (packed, (k * places.len() + n) * item));
                let (from, to) = if back != 0 { (small, whole) } else { (whole, small) };
                std::ptr::copy_nonoverlapping(from.0.of_bytes(from.1), to.0.of_bytes(to.1), item);
            }
        });
        OK
    })
}

/// The smallest block that holds every flagged cell: first and last row, first and last column; -1 without one.
///
/// # Safety
/// `flag` holds rows*columns bytes, `out` four values.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_flag_box(flag: *const u8, rows: usize, columns: usize, out: *mut i64) -> i32 {
    guarded(|| {
        if out.is_null() || (rows * columns > 0 && flag.is_null()) { return ERR_NULL; }
        let mut found = [i64::MAX, -1, i64::MAX, -1];
        for at in 0..rows * columns {
            if *flag.add(at) == 0 { continue; }
            for (n, place) in [(at / columns) as i64, (at % columns) as i64].into_iter().enumerate() {
                (found[2 * n], found[2 * n + 1]) = (found[2 * n].min(place), found[2 * n + 1].max(place));
            }
        }
        if found[1] < 0 { found = [-1; 4]; }
        std::slice::from_raw_parts_mut(out, 4).copy_from_slice(&found);
        OK
    })
}

/// The `limit` smallest different finite values of the flagged cells, in order; `count` is how many there were to give.
///
/// # Safety
/// `values` and `flag` hold `cells` values, `out` `limit`.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_flagged_distinct_f64(
    values: *const f64, flag: *const u8, cells: usize, limit: usize, out: *mut f64, count: *mut u64) -> i32 {
    guarded(|| {
        if count.is_null() || out.is_null() || (cells > 0 && (values.is_null() || flag.is_null())) { return ERR_NULL; }
        let mut kept: Vec<f64> = Vec::with_capacity(limit + 1);
        for at in 0..cells {
            let value = *values.add(at);
            if *flag.add(at) == 0 || !value.is_finite() { continue; }
            let place = kept.partition_point(|&have| have < value);
            if place < limit && kept.get(place) != Some(&value) { kept.insert(place, value); kept.truncate(limit); }
        }
        for (n, value) in kept.iter().enumerate() { *out.add(n) = *value; }
        *count = kept.len() as u64;
        OK
    })
}

/// The least and the greatest value of every column (a NaN is both).
///
/// # Safety
/// `values` holds levels*columns values, `low` and `high` `columns`.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_column_extremes_f64(
    values: *const f64, levels: usize, columns: usize, low: *mut f64, high: *mut f64, workers: usize) -> i32 {
    guarded(|| {
        if levels * columns == 0 { return if columns == 0 { OK } else { ERR_DIMENSION }; }
        if values.is_null() || low.is_null() || high.is_null() { return ERR_NULL; }
        let (values, low, high) = (Shared::of(values), Shared(low), Shared(high));
        run_ranges(columns, share(levels * columns, workers), |start, stop| for at in start..stop {
            let first = values.at(at);
            let (a, b) = (1..levels).map(|k| values.at(k * columns + at))
                .fold((first, first), |(a, b), value| (least(a, value), most(b, value)));
            low.put(at, a);
            high.put(at, b);
        });
        OK
    })
}

/// The weight of a covered field near the edge of its cover: 0 off it, `ring/(width + 1)` on the ring-th square ring of
/// covered cells in from the nearest cell off it, 1 beyond and where nothing or everything is covered.
///
/// # Safety
/// `covered` holds rows*columns bytes, `out` as many values.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_coverage_weight(covered: *const u8, rows: usize, columns: usize, width: usize, out: *mut f64) -> i32 {
    guarded(|| {
        let cells = rows * columns;
        if cells == 0 { return OK; }
        if covered.is_null() || out.is_null() { return ERR_NULL; }
        let covered = std::slice::from_raw_parts(covered, cells);
        let out = std::slice::from_raw_parts_mut(out, cells);
        for (out, &yes) in out.iter_mut().zip(covered) { *out = f64::from(yes != 0); }
        if !covered.contains(&0) || covered.iter().all(|&yes| yes == 0) { return OK; }
        // Steps to the nearest cell off the cover, a diagonal one counted as one step.
        let far = width as u32 + 1;
        let mut steps: Vec<u32> = covered.iter().map(|&yes| if yes == 0 { 0 } else { far }).collect();
        let last = (rows as i64, columns as i64);
        let around = |steps: &[u32], at: usize, beside: [(i64, i64); 4]| {
            let (row, column) = ((at / columns) as i64, (at % columns) as i64);
            beside.iter().map(|&(j, i)| (row + j, column + i))
                .filter(|&(j, i)| (0..last.0).contains(&j) && (0..last.1).contains(&i))
                .map(|(j, i)| steps[j as usize * columns + i as usize] + 1).min().unwrap_or(far)
        };
        for at in 0..cells { steps[at] = steps[at].min(around(&steps, at, [(0, -1), (-1, -1), (-1, 0), (-1, 1)])); }
        for at in (0..cells).rev() { steps[at] = steps[at].min(around(&steps, at, [(0, 1), (1, 1), (1, 0), (1, -1)])); }
        for (out, &ring) in out.iter_mut().zip(&steps) {
            if ring > 0 && ring < far { *out = f64::from(ring) / (width as f64 + 1.0); }
        }
        OK
    })
}

/// `weight*first + (1 - weight)*second` on every level.
///
/// # Safety
/// `weight` holds `columns` values, the volumes levels*columns.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_mix_f64(
    weight: *const f64, first: *const f64, second: *const f64, levels: usize, columns: usize, out: *mut f64,
    workers: usize) -> i32 {
    guarded(|| {
        if levels * columns == 0 { return OK; }
        if weight.is_null() || first.is_null() || second.is_null() || out.is_null() { return ERR_NULL; }
        let (weight, first, second, out) = (Shared::of(weight), Shared::of(first), Shared::of(second), Shared(out));
        run_ranges(levels * columns, share(levels * columns, workers), |start, stop| for at in start..stop {
            let w = weight.at(at % columns);
            out.put(at, w * first.at(at) + (1.0 - w) * second.at(at));
        });
        OK
    })
}

/// Where a point lies on the plane of the parallels, `(cos lat cos lon, cos lat sin lon)` in f32, from f64 degrees: what a
/// longitude is interpolated by where a grid crosses 180 degrees.
///
/// # Safety
/// Every field holds `cells` values.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_parallel_plane(
    latitude: *const f64, longitude: *const f64, cells: usize, x: *mut f32, y: *mut f32, workers: usize) -> i32 {
    guarded(|| {
        if cells == 0 { return OK; }
        if latitude.is_null() || longitude.is_null() || x.is_null() || y.is_null() { return ERR_NULL; }
        let (latitude, longitude, x, y) = (Shared::of(latitude), Shared::of(longitude), Shared(x), Shared(y));
        run_ranges(cells, share(8 * cells, workers), |start, stop| for at in start..stop {
            let (lat, lon) = (latitude.at(at) * (std::f64::consts::PI / 180.0), longitude.at(at) * (std::f64::consts::PI / 180.0));
            x.put(at, (libm::cos(lat) * libm::cos(lon)) as f32);
            y.put(at, (libm::cos(lat) * libm::sin(lon)) as f32);
        });
        OK
    })
}

/// The longitude (f32 degrees) of a point on the plane of the parallels.
///
/// # Safety
/// Every field holds `cells` values.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_plane_longitude(x: *const f32, y: *const f32, cells: usize, out: *mut f32, workers: usize) -> i32 {
    guarded(|| {
        if cells == 0 { return OK; }
        if x.is_null() || y.is_null() || out.is_null() { return ERR_NULL; }
        let (x, y, out) = (Shared::of(x), Shared::of(y), Shared(out));
        run_ranges(cells, share(8 * cells, workers), |start, stop| for at in start..stop {
            out.put(at, (libm::atan2(f64::from(y.at(at)), f64::from(x.at(at))) * (180.0 / std::f64::consts::PI)) as f32);
        });
        OK
    })
}

/// A boundary table under its rational law at `t` seconds: `value + t*(rate + t*q)/(1 + t*d)` and its derivative; code 3
/// where the denominator is not positive.
///
/// # Safety
/// Every field holds `cells` values.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_time_law_f64(
    value: *const f64, rate: *const f64, quadratic: *const f64, denominator: *const f64, t: f64, cells: usize,
    now: *mut f64, slope: *mut f64, workers: usize) -> i32 {
    guarded(|| {
        if cells == 0 { return OK; }
        if [value, rate, quadratic, denominator].iter().any(|p| p.is_null()) || now.is_null() || slope.is_null() { return ERR_NULL; }
        let [value, rate, quadratic, denominator] = [value, rate, quadratic, denominator].map(Shared::of);
        let (now, slope, refused) = (Shared(now), Shared(slope), AtomicU64::new(0));
        run_ranges(cells, share(4 * cells, workers), |start, stop| for at in start..stop {
            let (rate, q, d) = (rate.at(at), quadratic.at(at), denominator.at(at));
            let under = 1.0 + t * d;
            if under <= 0.0 { refused.store(1, Ordering::Relaxed); }
            now.put(at, value.at(at) + t * (rate + t * q) / under);
            slope.put(at, (rate + 2.0 * t * q + t * t * q * d) / (under * under));
        });
        if refused.load(Ordering::Relaxed) != 0 { REFUSED } else { OK }
    })
}

/// The heights of the half levels from a geopotential on full levels: `0.5*(phi[k] + phi[k+1])/gravity`.
///
/// # Safety
/// `phi` holds (levels+1)*columns values, `out` levels*columns.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_half_heights_f64(
    phi: *const f64, levels: usize, columns: usize, gravity: f64, out: *mut f64, workers: usize) -> i32 {
    guarded(|| {
        if levels * columns == 0 { return OK; }
        if phi.is_null() || out.is_null() { return ERR_NULL; }
        let (phi, out) = (Shared::of(phi), Shared(out));
        run_ranges(levels * columns, share(levels * columns, workers), |start, stop| for at in start..stop {
            out.put(at, 0.5 * (phi.at(at) + phi.at(at + columns)) / gravity);
        });
        OK
    })
}

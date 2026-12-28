//! Field arithmetic of a state held in host memory: the FP32 equation of state, numbers lost beside their mass, the
//! boundary tendencies, values that sit on a bound, and the soil report.  Each entry gives the values of the NumPy
//! statements it replaced (tests/numpy_references.py).
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::glibc239_math::powf;
use crate::parallel::run_ranges;
use crate::real_init::log1pf;
use crate::{ERR_DIMENSION, ERR_NULL, ERR_PANIC, OK};

fn guarded(body: impl FnOnce() -> i32) -> i32 { catch_unwind(AssertUnwindSafe(body)).unwrap_or(ERR_PANIC) }

#[derive(Clone, Copy)]
struct Shared<T>(*mut T);
unsafe impl<T> Send for Shared<T> {}
unsafe impl<T> Sync for Shared<T> {}
impl<T: Copy> Shared<T> {
    fn of(p: *const T) -> Self { Shared(p as *mut T) }
    #[inline(always)]
    fn at(self, i: usize) -> T { unsafe { *self.0.add(i) } }
    #[inline(always)]
    fn put(self, i: usize, value: T) { unsafe { *self.0.add(i) = value } }
}

/// A f32 field by element strides; a stride of 0 repeats the value along that axis.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Strided { at: *mut f32, k: isize, j: isize, i: isize }
unsafe impl Send for Strided {}
unsafe impl Sync for Strided {}
impl Strided {
    #[inline(always)]
    fn get(self, k: usize, j: usize, i: usize) -> f32 {
        unsafe { *self.at.offset(k as isize * self.k + j as isize * self.j + i as isize * self.i) }
    }
    #[inline(always)]
    fn put(self, k: usize, j: usize, i: usize, value: f32) {
        unsafe { *self.at.offset(k as isize * self.k + j as isize * self.j + i as isize * self.i) = value }
    }
}

/// Pressure, inverse density and its perturbation of a host state (`calc_p_rho_phi`, every operation in f32).
///
/// # Safety
/// `fields` holds thb, thp, qv, phb, php, resid, alb, mub, mup, p, al, alt; a null qv is a dry state.  `profiles` holds
/// c3f, c4f (levels + 1 values), c3h, c4h, dc3f, dc4f, rdnw, c1h, c2h (levels values); `scalars` p_top, Rd, P0, gamma
/// and Rv/Rd.  The three outputs overlap nothing.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_state_eos_f32(
    fields: *const Strided, profiles: *const *const f32, scalars: *const f32, option: u32,
    levels: usize, rows: usize, columns: usize, workers: usize) -> i32 {
    guarded(|| {
        if levels * rows * columns == 0 { return OK; }
        if fields.is_null() || profiles.is_null() || scalars.is_null() { return ERR_NULL; }
        if workers == 0 || !(1..=2).contains(&option) { return ERR_DIMENSION; }
        let fields: [Strided; 12] = std::array::from_fn(|n| *fields.add(n));
        if fields.iter().enumerate().any(|(n, field)| n != 2 && field.at.is_null()) { return ERR_NULL; }
        let [thb, thp, qv, phb, php, resid, alb, mub, mup, p, al, alt] = fields;
        let moist = !qv.at.is_null();
        let mut lines: [&[f32]; 9] = [&[]; 9];
        for (n, line) in lines.iter_mut().enumerate() {
            let at = *profiles.add(n);
            if at.is_null() {
                if (n < 6) == (option == 2) { return ERR_NULL; }
                continue;
            }
            *line = std::slice::from_raw_parts(at, if n < 2 { levels + 1 } else { levels });
        }
        let [c3f, c4f, c3h, c4h, dc3f, dc4f, rdnw, c1h, c2h] = lines;
        let [p_top, rd, p0, gamma, rvovrd]: [f32; 5] = std::array::from_fn(|n| *scalars.add(n));
        run_ranges(rows, workers.min(rows), |start, stop| {
            for j in start..stop {
                for k in 0..levels {
                    for i in 0..columns {
                        let mu = mub.get(0, j, i) + mup.get(0, j, i);
                        let mut theta = thb.get(k, j, i) + thp.get(k, j, i);
                        if moist { theta *= 1.0 + rvovrd * qv.get(k, j, i); }
                        let thickness = (phb.get(k + 1, j, i) - phb.get(k, j, i)) + resid.get(k, j, i);
                        let dphi = thickness + (php.get(k + 1, j, i) - php.get(k, j, i));
                        let base = alb.get(k, j, i);
                        let (volume, perturbation) = if option == 2 {
                            let pfu = c3f[k + 1] * mu + c4f[k + 1] + p_top;
                            let dpf = dc3f[k] * mu + dc4f[k];
                            let phm = c3h[k] * mu + c4h[k] + p_top;
                            let perturbation = dphi / phm / log1pf(dpf / pfu) - base;
                            (perturbation + base, perturbation)
                        } else {
                            let volume = -dphi * rdnw[k] / (c1h[k] * mu + c2h[k]);
                            (volume, volume - base)
                        };
                        p.put(k, j, i, p0 * powf((rd * theta) / (p0 * volume), gamma));
                        al.put(k, j, i, perturbation);
                        alt.put(k, j, i, volume);
                    }
                }
            }
        });
        OK
    })
}

/// Numbers under `half` of the mass (half of what the largest particle needs) become 0, or `least` of the mass.
///
/// # Safety
/// `mass` and `number` hold `length` values and do not overlap; `count` one.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_drop_lost_numbers_f32(
    mass: *const f32, number: *mut f32, length: usize, half: f32, least: f32, seeded: u32, count: *mut u64,
    workers: usize) -> i32 {
    guarded(|| {
        if mass.is_null() || number.is_null() || count.is_null() { return ERR_NULL; }
        if workers == 0 { return ERR_DIMENSION; }
        let (mass, number, found) = (Shared::of(mass), Shared(number), AtomicU64::new(0));
        run_ranges(length, workers, |start, stop| {
            let mut here = 0;
            for i in start..stop {
                let (q, n) = (mass.at(i), number.at(i));
                if n > 0.0 && n < half * q {
                    number.put(i, if seeded != 0 { 0.0 } else { least * q });
                    here += 1;
                }
            }
            found.fetch_add(here, Ordering::Relaxed);
        });
        *count = found.into_inner();
        OK
    })
}

/// `(after - before) / seconds`, in the fields' own precision.
///
/// # Safety
/// The three fields hold `length` values of `kind` (4 or 8) bytes; `out` overlaps neither input.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_boundary_tendency(
    before: *const u8, after: *const u8, kind: u32, length: usize, seconds: f64, out: *mut u8, workers: usize) -> i32 {
    guarded(|| {
        if length == 0 { return OK; }
        if before.is_null() || after.is_null() || out.is_null() { return ERR_NULL; }
        if workers == 0 || !matches!(kind, 4 | 8) { return ERR_DIMENSION; }
        if kind == 4 {
            let (a, b, out) = (Shared::of(before as *const f32), Shared::of(after as *const f32), Shared(out as *mut f32));
            let seconds = seconds as f32;
            run_ranges(length, workers, |start, stop| for i in start..stop { out.put(i, (b.at(i) - a.at(i)) / seconds) });
        } else {
            let (a, b, out) = (Shared::of(before as *const f64), Shared::of(after as *const f64), Shared(out as *mut f64));
            run_ranges(length, workers, |start, stop| for i in start..stop { out.put(i, (b.at(i) - a.at(i)) / seconds) });
        }
        OK
    })
}

/// A copy of `values` with those that pass a bound by no more than its tolerance put on it (as `low_written` or
/// `high_written`); `count` of them, `worst` the widest excursion.  A bound that is not finite moves nothing.
///
/// # Safety
/// `values` and `out` hold `length` values and may be the same field.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_clamp_to_bounds_f64(
    values: *const f64, length: usize, low: f64, high: f64, low_tolerance: f64, high_tolerance: f64, low_written: f64,
    high_written: f64, out: *mut f64, count: *mut u64, worst: *mut f64, workers: usize) -> i32 {
    guarded(|| {
        if values.is_null() || out.is_null() || count.is_null() || worst.is_null() { return ERR_NULL; }
        if workers == 0 { return ERR_DIMENSION; }
        let (values, out, moved, widest) = (Shared::of(values), Shared(out), AtomicU64::new(0), AtomicU64::new(0));
        run_ranges(length, workers, |start, stop| {
            let (mut here, mut wide) = (0, 0.0f64);
            for i in start..stop {
                let mut value = values.at(i);
                if value.is_finite() {
                    let (bound, tolerance, written) = if value < low { (low, low_tolerance, low_written) }
                        else { (high, high_tolerance, high_written) };
                    if (value < low || value > high) && bound.is_finite() && (value - bound).abs() <= tolerance {
                        wide = wide.max((value - bound).abs());
                        value = written;
                        here += 1;
                    }
                }
                out.put(i, value);
            }
            moved.fetch_add(here, Ordering::Relaxed);
            // The bits of non-negative f64 values order as the values do.
            widest.fetch_max(wide.to_bits(), Ordering::Relaxed);
        });
        *count = moved.into_inner();
        *worst = f64::from_bits(widest.into_inner());
        OK
    })
}

fn least(a: f64, b: f64) -> f64 { if a < b || a.is_nan() { a } else { b } }
fn greatest(a: f64, b: f64) -> f64 { if a > b || a.is_nan() { a } else { b } }

/// Least, greatest and mean of each level's selected values, in reading order; the count selected.
///
/// # Safety
/// `values` holds levels*columns values, `selected` `columns` flags, `out` 3*levels values (least, greatest, mean).
#[no_mangle]
pub unsafe extern "C" fn gpuwm_level_statistics_f64(
    values: *const f64, selected: *const u8, levels: usize, columns: usize, out: *mut f64, count: *mut u64) -> i32 {
    guarded(|| {
        if values.is_null() || selected.is_null() || out.is_null() || count.is_null() { return ERR_NULL; }
        if levels == 0 || columns == 0 { return ERR_DIMENSION; }
        let values = std::slice::from_raw_parts(values, levels * columns);
        let selected = std::slice::from_raw_parts(selected, columns);
        let out = std::slice::from_raw_parts_mut(out, 3 * levels);
        let held = selected.iter().filter(|&&flag| flag != 0).count();
        *count = held as u64;
        if held == 0 { return OK; }
        for (k, level) in values.chunks_exact(columns).enumerate() {
            let mut picked = level.iter().zip(selected).filter(|(_, &flag)| flag != 0).map(|(&value, _)| value);
            let first = picked.next().unwrap_or(f64::NAN);
            let (mut low, mut high, mut sum) = (first, first, first);
            for value in picked {
                low = least(low, value);
                high = greatest(high, value);
                sum += value;
            }
            out[k] = low;
            out[levels + k] = high;
            out[2 * levels + k] = sum / held as f64;
        }
        OK
    })
}

/// How many of each level's selected values lie under `low` or over `high` of that level.
///
/// # Safety
/// `values` holds levels*columns values, `selected` `columns` flags, `low`, `high` and `out` `levels` values.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_level_outside_f64(
    values: *const f64, selected: *const u8, levels: usize, columns: usize, low: *const f64, high: *const f64,
    out: *mut u64) -> i32 {
    guarded(|| {
        if [values, low, high].iter().any(|p| p.is_null()) || selected.is_null() || out.is_null() { return ERR_NULL; }
        if levels == 0 || columns == 0 { return ERR_DIMENSION; }
        let values = std::slice::from_raw_parts(values, levels * columns);
        let selected = std::slice::from_raw_parts(selected, columns);
        for (k, level) in values.chunks_exact(columns).enumerate() {
            let (low, high) = (*low.add(k), *high.add(k));
            *out.add(k) = level.iter().zip(selected)
                .filter(|(&value, &flag)| flag != 0 && (value < low || value > high)).count() as u64;
        }
        OK
    })
}

/// Columns with a value outside `low..high` where `land` is set, and values outside it elsewhere.
///
/// # Safety
/// `values` holds levels*columns values, `land` `columns` flags; `land_columns`, `elsewhere` one value.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_soil_outside_f64(
    values: *const f64, land: *const u8, levels: usize, columns: usize, low: f64, high: f64, land_columns: *mut u64,
    elsewhere: *mut u64) -> i32 {
    guarded(|| {
        if values.is_null() || land.is_null() || land_columns.is_null() || elsewhere.is_null() { return ERR_NULL; }
        let values = std::slice::from_raw_parts(values, levels * columns);
        let land = std::slice::from_raw_parts(land, columns);
        let outside = |value: f64| value < low || value > high;
        *land_columns = (0..columns)
            .filter(|&at| land[at] != 0 && (0..levels).any(|k| outside(values[k * columns + at]))).count() as u64;
        *elsewhere = values.iter().enumerate().filter(|(at, &value)| land[at % columns] == 0 && outside(value)).count() as u64;
        OK
    })
}

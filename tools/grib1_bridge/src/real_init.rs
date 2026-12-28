//! The start state's arithmetic on the host: WRF real.exe's conversions, moisture integral, analytic base state and
//! geopotential, column by column, value for value what gpuwm/ingest/real.py's NumPy references compute.
//!
//! Every function keeps the reference's order of operations in the reference's precision.  Constants come from the
//! caller (gpuwm/core/constants.py), so there is one copy of them.  A value the reference refuses makes the function
//! return ERR_NONFINITE; the caller then lets the reference word the refusal.
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use crate::portable_math::{host_exp, host_log, host_pow};
use crate::{ERR_DIMENSION, ERR_NONFINITE, ERR_NULL, ERR_PANIC, OK};

/// Columns a level loop handles at a time: small enough for the cache, long enough to vectorize.
const BLOCK: usize = 512;

fn guarded(body: impl FnOnce() -> i32) -> i32 {
    catch_unwind(AssertUnwindSafe(body)).unwrap_or(ERR_PANIC)
}

/// A raw array shared by the workers, each of which reads anything and writes its own range.
#[derive(Clone, Copy)]
struct In<T>(*const T);
#[derive(Clone, Copy)]
struct Out<T>(*mut T);
unsafe impl<T> Send for In<T> {}
unsafe impl<T> Sync for In<T> {}
unsafe impl<T> Send for Out<T> {}
unsafe impl<T> Sync for Out<T> {}
// The closures take the whole wrapper through `ptr`, not the bare pointer inside it.
impl<T> In<T> { fn ptr(self) -> *const T { self.0 } }
impl<T> Out<T> { fn ptr(self) -> *mut T { self.0 } }
impl<T: Copy> In<T> {
    #[inline(always)]
    fn at(self, i: usize) -> T { unsafe { *self.0.add(i) } }
}
impl<T: Copy> Out<T> {
    #[inline(always)]
    fn put(self, i: usize, value: T) { unsafe { *self.0.add(i) = value } }
    #[inline(always)]
    fn at(self, i: usize) -> T { unsafe { *self.0.add(i) } }
}

/// NumPy's maximum and minimum: a NaN operand is the answer.
#[inline(always)]
fn np_max(a: f64, b: f64) -> f64 { if a > b || a.is_nan() { a } else { b } }
#[inline(always)]
fn np_min(a: f64, b: f64) -> f64 { if a < b || a.is_nan() { a } else { b } }
#[inline(always)]
fn clip(x: f64, low: f64, high: f64) -> f64 { np_min(np_max(x, low), high) }

/// Split `0..length` over the workers and, inside each, over blocks.
fn blocks(length: usize, workers: usize, body: impl Fn(usize, usize) + Sync) {
    // A block is some tens of microseconds; below two of them a second thread costs more than it brings.
    let workers = workers.max(1).min(length.div_ceil(BLOCK));
    crate::parallel::run_ranges(length, workers, |start, stop| {
        let mut at = start;
        while at < stop {
            let end = (at + BLOCK).min(stop);
            body(at, end);
            at = end;
        }
    });
}

/// One elementwise conversion over up to five operands.
///
/// `op` 0 temperature to potential temperature (T, p; P0, RCP); 1 back (theta, p; P0, RCP); 2 moist specific volume
/// (theta, qv, p; P0, RCP, RD, RVOVRD); 3 saturation mixing ratio (T, p, RH; SVP1, SVP2, SVP3, SVPT0); 4 the
/// stratospheric cap (qv, p); 5 relative humidity of a mixing ratio (T, p, qv; SVP1, SVP2, SVP3, SVPT0, least qv);
/// 6 specific humidity to mixing ratio (q; least q); 7 the 2 m relative humidity of a dewpoint (Td, T; SVP2, SVP3,
/// SVPT0); 8 the same in ungrib's form (Td, T; Lv/Rv); 9 WRF's sfcprs2 (psfc, source height, target height, T, qv;
/// G, RD); 10 vertical velocity of omega (omega, T, qv, p; Rd/g, 0.608); 11 real.exe's qv floor (qv; floor);
/// 12 assembled_surface_pressure (surface, lowest level; the source's own gap); 13 dry column mass (ps, vapour's weight;
/// p_top), refused where not positive; 14 a difference.
///
/// # Safety
/// `inputs` holds `input_count` pointers to `lengths[i]` f64 values, each `length` or 1; `out` holds `length` values
/// and is one of the operands of full length or overlaps none.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_real_convert_f64(
    op: u32, inputs: *const *const f64, lengths: *const usize, input_count: usize, constants: *const f64,
    constant_count: usize, out: *mut f64, length: usize, workers: usize) -> i32 {
    guarded(|| {
        let (operands, needed) = match op {
            0 | 1 => (2, 2), 2 => (3, 4), 3 => (3, 4), 4 => (2, 0), 5 => (3, 5), 6 => (1, 1), 7 => (2, 3), 8 => (2, 1),
            9 => (5, 2), 10 => (4, 2), 11 => (1, 1), 12 => (2, 1), 13 => (2, 1),
            14 => (2, 0), _ => return ERR_DIMENSION };
        if input_count != operands || constant_count != needed || workers == 0 { return ERR_DIMENSION; }
        if length == 0 { return OK; }
        if inputs.is_null() || lengths.is_null() || out.is_null() || (needed > 0 && constants.is_null()) {
            return ERR_NULL;
        }
        let mut a = [In(std::ptr::null::<f64>()); 5];
        let mut step = [0usize; 5];
        for i in 0..operands {
            a[i] = In(*inputs.add(i));
            if a[i].0.is_null() { return ERR_NULL; }
            let n = *lengths.add(i);
            if n != length && n != 1 { return ERR_DIMENSION; }
            step[i] = usize::from(n == length);
        }
        let mut c = [0.0f64; 5];
        for (i, value) in c.iter_mut().enumerate().take(needed) { *value = *constants.add(i); }
        let out = Out(out);
        let bad = AtomicBool::new(false);
        let x = |i: usize, e: usize| a[i].at(e * step[i]);
        // One closure per operation, so that the branch on it is outside the loop.
        macro_rules! each {
            (|$e:ident| $value:expr) => {
                blocks(length, workers, |start, stop| for $e in start..stop { out.put($e, $value) })
            };
        }
        macro_rules! checked {
            (|$e:ident, $wrong:ident| $value:expr) => {
                blocks(length, workers, |start, stop| {
                    let mut $wrong = false;
                    for $e in start..stop { out.put($e, $value) }
                    if $wrong { bad.store(true, Ordering::Relaxed) }
                })
            };
        }
        match op {
            0 => each!(|e| x(0, e) * libm::pow(c[0] / x(1, e), c[1])),
            1 => each!(|e| x(0, e) * libm::pow(x(1, e) / c[0], c[1])),
            2 => each!(|e| {
                let p = x(2, e);
                let theta_m = x(0, e) * (1.0 + c[3] * x(1, e));
                c[2] * theta_m * libm::pow(p / c[0], c[1]) / p
            }),
            3 => {
                let ten_svp1 = 10.0 * c[0];
                each!(|e| {
                    let (t, p, rh) = (x(0, e), x(1, e), clip(x(2, e), 0.0, 100.0));
                    let es = (rh * 0.01) * ten_svp1 * libm::exp(c[1] * (t - c[3]) / (t - c[2]));
                    let hpa = p / 100.0;
                    if t != 0.0 && es.is_finite() && es < hpa { np_max(0.622 * es / (hpa - es), 1.0e-6) } else { 1.0e-6 }
                })
            }
            4 => each!(|e| { let q = x(0, e); if x(1, e) < 10000.0 && q > 1.0e-5 { 3.0e-6 } else { q } }),
            5 => {
                let ten_svp1 = 10.0 * c[0];
                checked!(|e, wrong| {
                    let (t, p, q) = (x(0, e), x(1, e), x(2, e));
                    wrong |= !t.is_finite() || !p.is_finite() || !q.is_finite() || p <= 0.0 || q < c[4];
                    let es = ten_svp1 * libm::exp(c[1] * (t - c[3]) / (t - c[2]));
                    let rh = 100.0 * (q * (p / 100.0) / (q + 0.622)) / es;
                    wrong |= !rh.is_finite();
                    rh
                })
            }
            6 => checked!(|e, wrong| {
                let s = x(0, e);
                wrong |= !s.is_finite() || s < c[0] || s >= 1.0;
                s / (1.0 - s)
            }),
            7 => each!(|e| {
                let (d, t) = (x(0, e), x(1, e));
                100.0 * libm::exp(c[0] * (d - c[2]) / (d - c[1]) - c[0] * (t - c[2]) / (t - c[1]))
            }),
            8 => each!(|e| 100.0 * libm::exp(c[0] * (1.0 / x(1, e) - 1.0 / x(0, e)))),
            9 => checked!(|e, wrong| {
                let tv = x(3, e) * (1.0 + 0.608 * x(4, e));
                let value = x(0, e) * libm::exp(c[0] * (x(1, e) - x(2, e)) / (c[1] * tv));
                wrong |= !tv.is_finite() || tv <= 0.0 || !value.is_finite() || value <= 0.0;
                value
            }),
            10 => checked!(|e, wrong| {
                let tv = x(1, e) * (1.0 + c[1] * x(2, e));
                let value = -(x(0, e) * c[0]) * tv / x(3, e);
                wrong |= !value.is_finite();
                value
            }),
            11 => each!(|e| { let q = x(0, e); if q < 0.0 { c[0] } else { q } }),
            12 => each!(|e| {
                let (surface, lowest) = (x(0, e), x(1, e) as f32 as f64);
                let gap = lowest * c[0];
                if surface - lowest < 0.5 * gap { lowest + gap } else { surface }
            }),
            13 => checked!(|e, wrong| {
                let mass = x(0, e) - x(1, e) - c[0];
                wrong |= mass <= 0.0;
                mass
            }),
            _ => each!(|e| x(0, e) - x(1, e)),
        }
        if bad.load(Ordering::Relaxed) { ERR_NONFINITE } else { OK }
    })
}

/// WRF's integ_moist (module_initialize_real.F): dry pressure on the source levels and the vapour's weight.
///
/// `order` lists the source levels from the ground up.  `below` receives the first column whose levels all lie at or
/// under its surface (the function then returns ERR_NONFINITE), else `columns`.
///
/// # Safety
/// The four volumes and `dry_pressure` hold levels*columns values, the four surface fields and `weight` columns.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_real_integrate_moisture_f64(
    qv: *const f64, pressure: *const f64, temperature: *const f64, height: *const f64, surface_pressure: *const f64,
    surface_temperature: *const f64, surface_qv: *const f64, surface_height: *const f64, order: *const i64,
    levels: usize, columns: usize, g: f64, rd: f64, dry_pressure: *mut f64, weight: *mut f64, below: *mut usize,
    workers: usize) -> i32 {
    guarded(|| {
        if levels == 0 || columns == 0 || workers == 0 { return ERR_DIMENSION; }
        if [qv, pressure, temperature, height, surface_pressure, surface_temperature, surface_qv, surface_height,
            dry_pressure as *const f64, weight as *const f64].iter().any(|p| p.is_null())
            || order.is_null() || below.is_null() { return ERR_NULL; }
        let order: Vec<usize> = (0..levels).map(|k| *order.add(k) as usize).collect();
        if order.iter().any(|&k| k >= levels) { return ERR_DIMENSION; }
        let (q, p, t, z) = (In(qv), In(pressure), In(temperature), In(height));
        let (ps, ts, qs, zs) = (In(surface_pressure), In(surface_temperature), In(surface_qv), In(surface_height));
        let (pd, intq) = (Out(dry_pressure), Out(weight));
        let first_bad = AtomicUsize::new(columns);
        let order = &order[..];
        blocks(columns, workers, |start, stop| {
            let n = stop - start;
            let mut first = [levels; BLOCK];
            let mut running = [0.0f64; BLOCK];
            let mut surface = [0.0f64; BLOCK];
            for (k, &source) in order.iter().enumerate() {
                let row = source * columns + start;
                for i in 0..n {
                    if first[i] == levels && p.at(row + i) < ps.at(start + i) { first[i] = k; }
                }
            }
            if let Some(i) = first[..n].iter().position(|&k| k == levels) {
                first_bad.fetch_min(start + i, Ordering::Relaxed);
                return;
            }
            let top = order[levels - 1] * columns + start;
            for i in 0..n { pd.put((levels - 1) * columns + start + i, p.at(top + i)); }
            for k in (0..levels - 1).rev() {
                let (row, above) = (order[k] * columns + start, order[k + 1] * columns + start);
                for i in 0..n {
                    let (pk, pa) = (p.at(row + i), p.at(above + i));
                    let rhobar = 0.5 * (pk / (rd * t.at(row + i)) + pa / (rd * t.at(above + i)));
                    let qbar = 0.5 * (q.at(row + i) + q.at(above + i));
                    let dz = z.at(above + i) - z.at(row + i);
                    let increment = g * qbar * rhobar / (1.0 + qbar) * dz;
                    let sum = running[i] + if dz > 0.0 { increment } else { 0.0 };
                    running[i] = if first[i] <= k { sum } else { 0.0 };
                    pd.put(k * columns + start + i, pk - running[i]);
                    if first[i] == k { surface[i] = running[i]; }
                }
            }
            for i in 0..n {
                let c = start + i;
                let row = order[first[i]] * columns + c;
                let rhobar = 0.5 * (ps.at(c) / (rd * ts.at(c)) + p.at(row) / (rd * t.at(row)));
                let qbar = 0.5 * (qs.at(c) + q.at(row));
                let dz = z.at(row) - zs.at(c);
                let increment = g * qbar * rhobar / (1.0 + qbar) * dz;
                if dz > 0.1 { surface[i] += increment; }
                intq.put(c, surface[i]);
            }
            for (k, &source) in order.iter().enumerate() {
                for i in 0..n {
                    if k < first[i] {
                        pd.put(k * columns + start + i, p.at(source * columns + start + i) - surface[i]);
                    }
                }
            }
        });
        *below = first_bad.load(Ordering::Relaxed);
        if *below < columns { ERR_NONFINITE } else { OK }
    })
}

/// WRF real.exe's analytic hydrostatic base state from the terrain.
///
/// `constants`: p_top, base temperature, lapse, isothermal temperature, (base temperature / lapse) squared, G, RD, P0,
/// RCP.  ERR_NONFINITE is a terrain outside the analytic range or a pressure ladder that is not monotonic.
///
/// # Safety
/// `half` holds c1h, c2h, c3h, c4h and dnw, each `levels` values, one after the other; `full` c3f and c4f, each
/// `levels + 1`.  `terrain` and `mass` hold `columns` values, the others levels (`geopotential` levels + 1) * columns.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_real_base_state_f64(
    terrain: *const f64, half: *const f64, full: *const f64, constants: *const f64, hypsometric: u32, levels: usize,
    columns: usize, mass: *mut f64, pressure: *mut f64, volume: *mut f64, theta: *mut f64, geopotential: *mut f64,
    workers: usize) -> i32 {
    guarded(|| {
        if levels == 0 || columns == 0 || workers == 0 || !(1..=2).contains(&hypsometric) { return ERR_DIMENSION; }
        if [terrain, half, full, constants, mass as *const f64, pressure as *const f64, volume as *const f64,
            theta as *const f64, geopotential as *const f64].iter().any(|p| p.is_null()) { return ERR_NULL; }
        let k9 = std::slice::from_raw_parts(constants, 9);
        let (p_top, base, lapse, iso, squared, g, rd, p0, rcp) =
            (k9[0], k9[1], k9[2], k9[3], k9[4], k9[5], k9[6], k9[7], k9[8]);
        let half = std::slice::from_raw_parts(half, 5 * levels);
        let full = std::slice::from_raw_parts(full, 2 * (levels + 1));
        let (c1h, c2h, c3h, c4h, dnw) = (&half[..levels], &half[levels..2 * levels], &half[2 * levels..3 * levels],
                                         &half[3 * levels..4 * levels], &half[4 * levels..]);
        let (c3f, c4f) = full.split_at(levels + 1);
        let (z, mub, pb, alb, thb, phb) = (In(terrain), Out(mass), Out(pressure), Out(volume), Out(theta),
                                           Out(geopotential));
        let bad = AtomicBool::new(false);
        blocks(columns, workers, |start, stop| {
            let mut wrong = false;
            for c in start..stop {
                let root = squared - (2.0 * g * z.at(c) / (lapse * rd));
                // a NaN terrain passes the reference's range test and is refused by its pressure test
                wrong |= root <= 0.0;
                let ps = p0 * libm::exp(-base / lapse + root.sqrt());
                mub.put(c, ps - p_top);
                phb.put(c, g * z.at(c));
            }
            for k in 0..levels {
                for c in start..stop {
                    let mu = mub.at(c);
                    let here = k * columns + c;
                    let p = c3h[k] * mu + c4h[k] + p_top;
                    let (upper, lower) = (c3f[k + 1] * mu + c4f[k + 1] + p_top, c3f[k] * mu + c4f[k] + p_top);
                    wrong |= p <= 0.0 || !(upper - lower < 0.0);
                    if k > 0 { wrong |= !(p - pb.at(here - columns) < 0.0); }
                    pb.put(here, p);
                    let t = np_max(iso, base + lapse * libm::log(p / p0));
                    let th = t * libm::pow(p0 / p, rcp);
                    let al = rd * th * libm::pow(p / p0, rcp) / p;
                    thb.put(here, th);
                    alb.put(here, al);
                    let below = phb.at(here);
                    phb.put(here + columns, if hypsometric == 1 {
                        below - dnw[k] * (c1h[k] * mu + c2h[k]) * al
                    } else {
                        below + al * p * libm::log(lower / upper)
                    });
                }
            }
            if wrong { bad.store(true, Ordering::Relaxed); }
        });
        if bad.load(Ordering::Relaxed) { ERR_NONFINITE } else { OK }
    })
}

const LN2_HI: f32 = f32::from_bits(0x3F31_7180);
const LN2_LO: f32 = f32::from_bits(0x3717_F7D1);
const LP: [f32; 7] = [f32::from_bits(0x3F2A_AAAB), f32::from_bits(0x3ECC_CCCD), f32::from_bits(0x3E92_4925),
                      f32::from_bits(0x3E63_8E29), f32::from_bits(0x3E3A_3325), f32::from_bits(0x3E1C_D04F),
                      f32::from_bits(0x3E17_8897)];

/// glibc's log1pf (sysdeps/ieee754/flt-32/s_log1pf.c, seven terms), the one gpuwm/core/noahmp_libm.py and the
/// kernels transcribe.  The libm crate's has four terms and other last bits.
pub fn log1pf(x: f32) -> f32 {
    let hx = x.to_bits() as i32;
    let ax = hx & 0x7fff_ffff;
    if ax > 0x7f80_0000 { return f32::from_bits(hx as u32 | 0x0040_0000); }
    let (mut k, mut hu, mut f, mut c) = (1i32, 0i32, 0.0f32, 0.0f32);
    if hx < 0x3ed4_13d7 {
        if ax >= 0x3f80_0000 {
            return if x == -1.0 { f32::NEG_INFINITY } else { f32::from_bits(0xffc0_0000) };
        }
        if ax < 0x3100_0000 { return x; }
        if hx > 0 || hx <= 0xbe95_f61fu32 as i32 { k = 0; f = x; hu = 1; }
    } else if hx >= 0x7f80_0000 {
        return x + x;
    }
    if k != 0 {
        let mut u;
        if hx < 0x5a00_0000 {
            u = 1.0 + x;
            hu = u.to_bits() as i32;
            k = (hu >> 23) - 127;
            c = if k > 0 { 1.0 - (u - x) } else { x - (u - 1.0) };
            c /= u;
        } else {
            u = x;
            hu = u.to_bits() as i32;
            k = (hu >> 23) - 127;
        }
        hu &= 0x007f_ffff;
        if hu < 0x3504f7 {
            u = f32::from_bits((hu | 0x3f80_0000) as u32);
        } else {
            k += 1;
            u = f32::from_bits((hu | 0x3f00_0000) as u32);
            hu = (0x0080_0000 - hu) >> 2;
        }
        f = u - 1.0;
    }
    let hfsq = 0.5 * f * f;
    let kf = k as f32;
    if hu == 0 {
        if f == 0.0 {
            if k == 0 { return 0.0; }
            c += kf * LN2_LO;
            return kf * LN2_HI + c;
        }
        let r = hfsq * (1.0 - LP[0] * f);
        if k == 0 { return f - r; }
        return kf * LN2_HI - ((r - (kf * LN2_LO + c)) - f);
    }
    let s = f / (2.0 + f);
    let z = s * s;
    let mut r = z * LP[6];
    for &term in LP[1..6].iter().rev() { r = z * (r + term); }
    r = z * (r + LP[0]);
    if k == 0 { return f - (hfsq - s * (hfsq + r)); }
    kf * LN2_HI - ((hfsq - (s * (hfsq + r) + (kf * LN2_LO + c))) - f)
}

/// log1pf over an array.
///
/// # Safety
/// `input` and `output` hold `length` values and are the same array or do not overlap.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_glibc_log1pf(input: *const f32, output: *mut f32, length: usize, workers: usize) -> i32 {
    guarded(|| {
        if length == 0 { return OK; }
        if input.is_null() || output.is_null() { return ERR_NULL; }
        if workers == 0 { return ERR_DIMENSION; }
        let (a, b) = (In(input), Out(output));
        blocks(length, workers, |start, stop| for i in start..stop { b.put(i, log1pf(a.at(i))) });
        OK
    })
}

/// The perturbation geopotential in f32 whose layers best keep the f64 hydrostatic ones: at each level the nearest
/// value and its two neighbours are tried against the runtime's own equation of state.
///
/// # Safety
/// `half` holds c1h, c2h, c3h, c4h, dnw and rdnw (f64, `levels` values each), `full` c3f and c4f (`levels + 1` each).
/// `mass` holds `columns` values, `volume` levels*columns, `base` and `out` (levels + 1)*columns.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_real_geopotential_split_f32(
    base: *const f64, half: *const f64, full: *const f64, mass: *const f64, volume: *const f64, p_top: f64,
    hypsometric: u32, levels: usize, columns: usize, out: *mut f32, workers: usize) -> i32 {
    guarded(|| {
        if levels == 0 || columns == 0 || workers == 0 || !(1..=2).contains(&hypsometric) { return ERR_DIMENSION; }
        if [base, half, full, mass, volume, out as *const f64].iter().any(|p| p.is_null()) { return ERR_NULL; }
        let half = std::slice::from_raw_parts(half, 6 * levels);
        let full = std::slice::from_raw_parts(full, 2 * (levels + 1));
        let row = |which: usize, k: usize| half[which * levels + k];
        let (c3f, c4f) = full.split_at(levels + 1);
        let (phb, mu, alpha, php) = (In(base), In(mass), In(volume), Out(out));
        let top = p_top as f32;
        blocks(columns, workers, |start, stop| {
            for c in start..stop { php.put(c, 0.0); }
            for k in 0..levels {
                let (c1h, c2h) = (row(0, k), row(1, k));
                let (c3h, c4h) = (row(2, k) as f32, row(3, k) as f32);
                let (dnw, rdnw) = (row(4, k) as f32, row(5, k) as f32);
                let (c3u, c4u) = (c3f[k + 1] as f32, c4f[k + 1] as f32);
                let (dc3, dc4) = ((c3f[k] - c3f[k + 1]) as f32, (c4f[k] - c4f[k + 1]) as f32);
                for c in start..stop {
                    let here = k * columns + c;
                    let (low, high) = (phb.at(here), phb.at(here + columns));
                    let rounded = high as f32 - low as f32;
                    let resid = ((high - low) - rounded as f64) as f32;
                    let dphb = rounded + resid;
                    let target = alpha.at(here) as f32;
                    let (desired, scale, log_ratio);
                    if hypsometric == 2 {
                        let m = mu.at(c) as f32;
                        let pfu = c3u * m + c4u + top;
                        scale = c3h * m + c4h + top;
                        log_ratio = log1pf((dc3 * m + dc4) / pfu);
                        desired = target * scale * log_ratio;
                    } else {
                        scale = (c1h * mu.at(c) + c2h) as f32;
                        log_ratio = 0.0;
                        desired = -dnw * scale * target;
                    }
                    let below = php.at(here);
                    let centre = below + (desired - dphb);
                    let error = |candidate: f32| {
                        let dphi = dphb + (candidate - below);
                        let diagnosed = if hypsometric == 2 { dphi / scale / log_ratio } else { -dphi * rdnw / scale };
                        (diagnosed as f64 - target as f64).abs()
                    };
                    let mut best = centre.next_down();
                    let mut best_error = error(best);
                    for candidate in [centre, centre.next_up()] {
                        let e = error(candidate);
                        if e < best_error { best = candidate; best_error = e; }
                    }
                    php.put(here + columns, best);
                }
            }
        });
        OK
    })
}

/// Height of the mass levels above the ground, m, of a hydrostatic column in f64.
///
/// # Safety
/// `half` and `full` as in [`gpuwm_real_geopotential_split_f32`]; `mass` holds `columns` values, `volume` and `out`
/// levels*columns.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_real_half_level_height_f64(
    half: *const f64, full: *const f64, mass: *const f64, volume: *const f64, p_top: f64, g: f64, hypsometric: u32,
    levels: usize, columns: usize, out: *mut f64, workers: usize) -> i32 {
    guarded(|| {
        if levels == 0 || columns == 0 || workers == 0 || !(1..=2).contains(&hypsometric) { return ERR_DIMENSION; }
        if [half, full, mass, volume, out as *const f64].iter().any(|p| p.is_null()) { return ERR_NULL; }
        let half = std::slice::from_raw_parts(half, 6 * levels);
        let full = std::slice::from_raw_parts(full, 2 * (levels + 1));
        let row = |which: usize, k: usize| half[which * levels + k];
        let (c3f, c4f) = full.split_at(levels + 1);
        let (mu, alpha, height) = (In(mass), In(volume), Out(out));
        crate::parallel::run_ranges(columns, workers, |start, stop| for c in start..stop {
            let m = mu.at(c);
            let mut below = 0.0;
            for k in 0..levels {
                let here = k * columns + c;
                let dphi = if hypsometric == 2 {
                    let pfu = c3f[k + 1] * m + c4f[k + 1] + p_top;
                    let pfd = c3f[k] * m + c4f[k] + p_top;
                    let phm = row(2, k) * m + row(3, k) + p_top;
                    alpha.at(here) * phm * libm::log(pfd / pfu)
                } else {
                    -row(4, k) * (row(0, k) * m + row(1, k)) * alpha.at(here)
                };
                let above = if k == 0 { dphi } else { below + dphi };
                height.put(here, 0.5 * (below + above) / g);
                below = above;
            }
        });
        OK
    })
}

/// `c3*mass + c4 + p_top` on every level, f64; ERR_NONFINITE where the pressure does not fall with height.
///
/// # Safety
/// `c3` and `c4` hold `levels` values, `mass` `columns`, `out` levels*columns.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_real_pressure_ladder_f64(
    c3: *const f64, c4: *const f64, mass: *const f64, p_top: f64, levels: usize, columns: usize, out: *mut f64,
    workers: usize) -> i32 {
    guarded(|| {
        if levels == 0 || columns == 0 || workers == 0 { return ERR_DIMENSION; }
        if c3.is_null() || c4.is_null() || mass.is_null() || out.is_null() { return ERR_NULL; }
        let (a, b, mu, p) = (In(c3), In(c4), In(mass), Out(out));
        let bad = AtomicBool::new(false);
        blocks(columns, workers, |start, stop| {
            let mut wrong = false;
            for k in 0..levels {
                let (ak, bk) = (a.at(k), b.at(k));
                for c in start..stop {
                    let value = ak * mu.at(c) + bk + p_top;
                    if k > 0 { wrong |= !(value - p.at((k - 1) * columns + c) < 0.0); }
                    p.put(k * columns + c, value);
                }
            }
            if wrong { bad.store(true, Ordering::Relaxed); }
        });
        if bad.load(Ordering::Relaxed) { ERR_NONFINITE } else { OK }
    })
}

/// The start's air near the ground on an isobaric source, column by column (gpuwm/ingest/real.py, the functions named
/// below).  The logarithms and powers are the C library's, as the references took them.
///
/// `op` 0 two_metre_temperature_on_our_ground (surface: T2, source ps, our ps; volume: T, p from the ground up);
/// 1 ground_values_under_mixed_air (T2, q2, ps, T, q, p; two answers); 2 inversion_above_the_ground (T2, T, ps, p);
/// 3 wind_above_ten_metres (10 m wind, first wind, first p, ps, inversion; volume: the column, the target p; the column
/// changes in place); 4 temperature_under_an_inversion (T2, skin, first T, first p, ps, inversion; volume: the column,
/// the target p; a new column); 5 the surface relative humidity that goes with new ground values (RH, q2, new q, T2,
/// new T).  `constants`: P0, RCP, RD, G, then the operation's own.
///
/// # Safety
/// `surface` holds pointers to `columns` values each, `volume` to levels*columns; `out` levels*columns for 3 and 4,
/// else `columns` per answer.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_real_near_ground_f64(
    op: u32, surface: *const *const f64, surface_count: usize, volume: *const *const f64, volume_count: usize,
    constants: *const f64, constant_count: usize, levels: usize, columns: usize, out: *const *mut f64,
    out_count: usize, workers: usize) -> i32 {
    guarded(|| {
        let needed = match op { 0 => (3, 2, 4, 1), 1 => (6, 0, 6, 2), 2 => (4, 0, 4, 1), 3 => (5, 2, 5, 1),
                                4 => (6, 2, 5, 1), 5 => (5, 0, 7, 1), _ => return ERR_DIMENSION };
        if (surface_count, volume_count, constant_count, out_count) != needed || workers == 0 { return ERR_DIMENSION; }
        if columns == 0 { return OK; }
        if surface.is_null() || constants.is_null() || out.is_null() || (volume_count > 0 && volume.is_null()) {
            return ERR_NULL;
        }
        let mut s = [In(std::ptr::null::<f64>()); 6];
        for (i, slot) in s.iter_mut().enumerate().take(surface_count) { *slot = In(*surface.add(i)); }
        let mut v = [In(std::ptr::null::<f64>()); 2];
        for (i, slot) in v.iter_mut().enumerate().take(volume_count) { *slot = In(*volume.add(i)); }
        let mut o = [Out(std::ptr::null_mut::<f64>()); 2];
        for (i, slot) in o.iter_mut().enumerate().take(out_count) { *slot = Out(*out.add(i)); }
        if s[..surface_count].iter().chain(&v[..volume_count]).any(|p| p.0.is_null())
            || o[..out_count].iter().any(|p| p.0.is_null()) { return ERR_NULL; }
        let k = std::slice::from_raw_parts(constants, constant_count);
        let (p0, rcp, rd, g) = (k[0], k[1], k[2], k[3]);
        let to_theta = |p: f64| host_pow(p0 / p, rcp);
        let each = |body: &(dyn Fn(usize) + Sync)| blocks(columns, workers, |a, b| for c in a..b { body(c) });
        match op {
            0 => {
                let lapse = rd * 0.0065 / g;
                each(&|c| {
                    let lower = v[1].at(c);
                    let profile = |at: f64| {
                        let top = (levels - 1) * columns + c;
                        let mut value = if at > lower { v[0].at(c) * host_pow(at / lower, lapse) } else { v[0].at(top) };
                        let depth = host_log(at);
                        for level in 0..levels - 1 {
                            let (here, above) = (level * columns + c, (level + 1) * columns + c);
                            let (a, b) = (host_log(v[1].at(here)), host_log(v[1].at(above)));
                            if depth <= a && depth > b {
                                let share = (a - depth) / (a - b);
                                value = (1.0 - share) * v[0].at(here) + share * v[0].at(above);
                            }
                        }
                        value
                    };
                    o[0].put(c, s[0].at(c) + profile(s[2].at(c)) - profile(s[1].at(c)));
                });
            }
            1 => {
                let (left, per_k) = (k[4], k[5]);
                let gone = 1.0 - left;
                each(&|c| {
                    let (t2, q2, ps, t, q, p) = (s[0].at(c), s[1].at(c), s[2].at(c), s[3].at(c), s[4].at(c), s[5].at(c));
                    let excess = t2 * to_theta(ps) - t * to_theta(p);
                    let unstable = excess > 0.0 && p < ps;
                    let warm = np_max(excess, 0.0);
                    let moist = clip(q2 - q, -per_k * warm, per_k * warm);
                    o[0].put(c, if unstable { t2 - gone * warm / to_theta(ps) } else { t2 });
                    o[1].put(c, if unstable { q2 - gone * moist } else { q2 });
                });
            }
            2 => each(&|c| {
                let warmer = s[1].at(c) * to_theta(s[3].at(c)) - s[0].at(c) * to_theta(s[2].at(c));
                o[0].put(c, clip(warmer / 5.0, 0.0, 1.0));
            }),
            3 => {
                let scale = k[4];
                each(&|c| {
                    let (ten, first, p1, ps, inversion) = (s[0].at(c), s[1].at(c), s[2].at(c), s[3].at(c), s[4].at(c));
                    let height = |p: f64| scale * host_log(ps / p);
                    let top = np_max(height(p1), 11.0);
                    let far = clip((top - 150.0) / 250.0, 0.0, 1.0);
                    let bend = 0.7 + (1.0 - inversion) * clip(top / 900.0 - 0.7, 0.0, 0.3);
                    let growth = 0.08 + 0.12 * inversion;
                    for level in 0..levels {
                        let here = level * columns + c;
                        let p = v[1].at(here);
                        // Pressure falls with height, but only the reference's own test decides each level.
                        if !(p > p1) { continue; }
                        let z = clip(height(p), 10.0, top);
                        let logarithm = host_log(z / 10.0);
                        let near = logarithm / host_log(top / 10.0);
                        let gives_way = host_pow(z / top, bend);
                        let own = (1.0 - far) * (1.0 - near)
                            + far * (1.0 - gives_way) * (1.0 + np_min(growth * logarithm, 0.6));
                        let share = (1.0 - far) * near + far * gives_way;
                        o[0].put(here, own * ten + share * first);
                    }
                });
            }
            4 => {
                let scale = k[4];
                each(&|c| {
                    let (t2, skin, t1, p1, ps, inversion) =
                        (s[0].at(c), s[1].at(c), s[2].at(c), s[3].at(c), s[4].at(c), s[5].at(c));
                    let share = inversion * clip((t2 - skin) / 0.5, 0.0, 1.0);
                    let cold = t2 * to_theta(ps);
                    let warm = t1 * to_theta(p1);
                    let height = |p: f64| scale * host_log(ps / p);
                    let top = host_log(np_max(height(p1), 11.0) / 2.0);
                    for level in 0..levels {
                        let here = level * columns + c;
                        let (p, line) = (v[1].at(here), v[0].at(here));
                        o[0].put(here, if p > p1 && p < ps && share > 0.0 {
                            let part = clip(host_log(np_max(height(p), 2.0) / 2.0) / top, 0.0, 1.0);
                            let left = 1.0 - part * part;
                            let curve = (warm + (cold - warm) * left) * host_pow(p / p0, rcp);
                            (1.0 - share) * line + share * curve
                        } else { line });
                    }
                });
            }
            _ => {
                let (svp2, svp3, svpt0) = (k[4], k[5], k[6]);
                let saturation = |t: f64| host_exp(svp2 * (t - svpt0) / (t - svp3));
                let vapour = |q: f64| q / (q + 0.622);
                each(&|c| {
                    let (rh, q2, q, t2, t) = (s[0].at(c), s[1].at(c), s[2].at(c), s[3].at(c), s[4].at(c));
                    o[0].put(c, if t != t2 && q2 > 0.0 && q > 0.0 {
                        rh * (vapour(q) / vapour(np_max(q2, 1.0e-12))) * (saturation(t2) / saturation(t))
                    } else { rh });
                });
            }
        }
        OK
    })
}

/// Relative humidity where the temperature moved off the line: the vapour stays what it was.
///
/// # Safety
/// All arrays hold `length` values; `humidity` changes in place.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_real_keep_vapour_f64(
    line: *const f64, temperature: *const f64, humidity: *mut f64, svp2: f64, svp3: f64, svpt0: f64, length: usize,
    workers: usize) -> i32 {
    guarded(|| {
        if length == 0 { return OK; }
        if line.is_null() || temperature.is_null() || humidity.is_null() { return ERR_NULL; }
        if workers == 0 { return ERR_DIMENSION; }
        let (a, b, rh) = (In(line), In(temperature), Out(humidity));
        let saturation = |t: f64| host_exp(svp2 * (t - svpt0) / (t - svp3));
        blocks(length, workers, |start, stop| for i in start..stop {
            if b.at(i) != a.at(i) {
                rh.put(i, clip(rh.at(i), 0.0, 100.0) * (saturation(a.at(i)) / saturation(b.at(i))));
            }
        });
        OK
    })
}

/// Each column's value at its first level (from the ground up) whose pressure is less than `limit`; level 0 where none.
///
/// # Safety
/// `values` (f32 when `kind` is 4, f64 when 8) and `pressure` (`pressure_kind` alike) hold levels*columns values,
/// `limit` `columns` f64; `out` `columns` values of `values`' kind.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_real_first_level_above(
    values: *const u8, kind: u32, pressure: *const u8, pressure_kind: u32, limit: *const f64, levels: usize,
    columns: usize, out: *mut u8, workers: usize) -> i32 {
    guarded(|| {
        if levels == 0 || workers == 0 || !matches!(kind, 4 | 8) || !matches!(pressure_kind, 4 | 8) {
            return ERR_DIMENSION;
        }
        if columns == 0 { return OK; }
        if values.is_null() || pressure.is_null() || limit.is_null() || out.is_null() { return ERR_NULL; }
        let (value, p, bound, target) = (In(values), In(pressure), In(limit), Out(out));
        blocks(columns, workers, |start, stop| for c in start..stop {
            let level = (0..levels).find(|k| {
                let at = k * columns + c;
                let here = if pressure_kind == 4 { *(p.ptr() as *const f32).add(at) as f64 }
                           else { *(p.ptr() as *const f64).add(at) };
                here < bound.at(c)
            }).unwrap_or(0);
            let at = level * columns + c;
            if kind == 4 { *(target.ptr() as *mut f32).add(c) = *(value.ptr() as *const f32).add(at); }
            else { *(target.ptr() as *mut f64).add(c) = *(value.ptr() as *const f64).add(at); }
        });
        OK
    })
}

/// Copy a strided volume into a contiguous one, widening or narrowing f32 and f64.
///
/// # Safety
/// `source` addresses shape[0]*shape[1]*shape[2] values of `source_kind` (4 or 8) at the byte strides given; `target`
/// holds as many contiguous values of `target_kind` and does not overlap them.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_field_gather(
    source: *const u8, source_kind: u32, strides: *const isize, shape: *const usize, target: *mut u8,
    target_kind: u32, workers: usize) -> i32 {
    guarded(|| {
        if source.is_null() || strides.is_null() || shape.is_null() || target.is_null() { return ERR_NULL; }
        if !matches!(source_kind, 4 | 8) || !matches!(target_kind, 4 | 8) || workers == 0 { return ERR_DIMENSION; }
        let shape = std::slice::from_raw_parts(shape, 3);
        let step = std::slice::from_raw_parts(strides, 3);
        let (nz, ny, nx) = (shape[0], shape[1], shape[2]);
        let Some(size) = nz.checked_mul(ny).and_then(|n| n.checked_mul(nx)) else { return ERR_DIMENSION };
        if size == 0 { return OK; }
        let (from, to) = (In(source), Out(target));
        let workers = workers.min(size.div_ceil(16384));
        crate::parallel::run_ranges(nz * ny, workers, |start, stop| for row in start..stop {
            let (k, j) = (row / ny, row % ny);
            let base = from.ptr().offset(k as isize * step[0] + j as isize * step[1]);
            macro_rules! line {
                ($a:ty, $b:ty) => {{
                    let out = (to.ptr() as *mut $b).add(row * nx);
                    if step[2] == std::mem::size_of::<$a>() as isize {
                        let line = base as *const $a;
                        for i in 0..nx { *out.add(i) = *line.add(i) as $b; }
                    } else {
                        for i in 0..nx { *out.add(i) = *(base.offset(i as isize * step[2]) as *const $a) as $b; }
                    }
                }};
            }
            match (source_kind, target_kind) {
                (4, 4) => line!(f32, f32), (4, _) => line!(f32, f64), (_, 4) => line!(f64, f32), _ => line!(f64, f64),
            }
        });
        OK
    })
}

/// What a check or a receipt asks of a field.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FieldScan {
    pub non_finite: u64,
    pub zero: u64,
    pub negative: u64,
    pub not_positive: u64,
    /// Values above `above` and below `under`, the two bounds asked for.
    pub above: u64,
    pub under: u64,
    /// Least and greatest finite value; NaN when there is none.
    pub least: f64,
    pub greatest: f64,
    /// Index of the first non-finite value and of the first least one, or the length.
    pub first_non_finite: u64,
    pub first_least: u64,
}

/// One pass over a contiguous field of f32 (`kind` 4) or f64 (8).
///
/// # Safety
/// `field` holds `length` values and `out` is writable.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_field_scan(field: *const u8, kind: u32, length: usize, above: f64, under: f64,
                                          out: *mut FieldScan, workers: usize) -> i32 {
    guarded(|| {
        if out.is_null() || (field.is_null() && length > 0) { return ERR_NULL; }
        if !matches!(kind, 4 | 8) || workers == 0 { return ERR_DIMENSION; }
        let empty = FieldScan { non_finite: 0, zero: 0, negative: 0, not_positive: 0, above: 0, under: 0,
                                least: f64::NAN, greatest: f64::NAN, first_non_finite: length as u64,
                                first_least: length as u64 };
        let parts = std::sync::Mutex::new(Vec::new());
        let field = In(field);
        crate::parallel::run_ranges(length, workers.min(length.div_ceil(65536)).max(1), |start, stop| {
            let mut s = empty;
            macro_rules! pass {
                ($t:ty) => {{
                    let a = field.ptr() as *const $t;
                    for i in start..stop {
                        let v = *a.add(i) as f64;
                        if !v.is_finite() {
                            if s.non_finite == 0 { s.first_non_finite = i as u64; }
                            s.non_finite += 1;
                        } else {
                            if !(v >= s.least) { s.least = v; s.first_least = i as u64; }
                            if !(v <= s.greatest) { s.greatest = v; }
                        }
                        s.zero += u64::from(v == 0.0);
                        s.negative += u64::from(v < 0.0);
                        s.not_positive += u64::from(v <= 0.0);
                        s.above += u64::from(v > above);
                        s.under += u64::from(v < under);
                    }
                }};
            }
            if kind == 4 { pass!(f32) } else { pass!(f64) }
            parts.lock().unwrap().push((start, s));
        });
        let mut parts = parts.into_inner().unwrap();
        parts.sort_by_key(|part| part.0);
        let mut total = empty;
        for (_, s) in parts {
            total.non_finite += s.non_finite;
            total.zero += s.zero;
            total.negative += s.negative;
            total.not_positive += s.not_positive;
            total.above += s.above;
            total.under += s.under;
            total.first_non_finite = total.first_non_finite.min(s.first_non_finite);
            if !s.least.is_nan() && !(s.least >= total.least) {
                total.least = s.least;
                total.first_least = s.first_least;
            }
            if !s.greatest.is_nan() && !(s.greatest <= total.greatest) { total.greatest = s.greatest; }
        }
        *out = total;
        OK
    })
}

/// Levels of a volume in a new order, each copied whole.
///
/// # Safety
/// `source` holds source_levels*level_bytes bytes, `target` levels*level_bytes; `order` holds `levels` indices.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_field_take_levels(
    source: *const u8, order: *const i64, source_levels: usize, levels: usize, level_bytes: usize, target: *mut u8,
    workers: usize) -> i32 {
    guarded(|| {
        if levels == 0 || level_bytes == 0 { return OK; }
        if source.is_null() || order.is_null() || target.is_null() { return ERR_NULL; }
        if workers == 0 || (0..levels).any(|k| *order.add(k) < 0 || *order.add(k) as usize >= source_levels) {
            return ERR_DIMENSION;
        }
        let (from, index, to) = (In(source), In(order), Out(target));
        // Copied in pieces of 256 kB, so that a few large levels still spread over the workers.
        let piece = 1 << 18;
        let pieces = level_bytes.div_ceil(piece);
        crate::parallel::run_ranges(levels * pieces, workers, |start, stop| for at in start..stop {
            let (k, part) = (at / pieces, at % pieces);
            let offset = part * piece;
            let size = piece.min(level_bytes - offset);
            std::ptr::copy_nonoverlapping(from.ptr().add(index.at(k) as usize * level_bytes + offset),
                                          to.ptr().add(k * level_bytes + offset), size);
        });
        OK
    })
}

/// Values along the last axis in a new order, for every line of a field.
///
/// # Safety
/// `source` holds lines*width values of `size` bytes, `target` lines*taken; `order` holds `taken` indices below `width`.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_field_take_columns(
    source: *const u8, size: usize, lines: usize, width: usize, order: *const i64, taken: usize, target: *mut u8,
    workers: usize) -> i32 {
    guarded(|| {
        if lines == 0 || taken == 0 || size == 0 { return OK; }
        if source.is_null() || order.is_null() || target.is_null() { return ERR_NULL; }
        let order = std::slice::from_raw_parts(order, taken);
        if workers == 0 || order.iter().any(|&i| i < 0 || i as usize >= width) { return ERR_DIMENSION; }
        // Runs of neighbours are copied whole: (first place in the source, first in the target, count).
        let mut runs: Vec<(usize, usize, usize)> = Vec::new();
        for (to, &from) in order.iter().enumerate() {
            match runs.last_mut() {
                Some(run) if run.0 + run.2 == from as usize => run.2 += 1,
                _ => runs.push((from as usize, to, 1)),
            }
        }
        let (source, target) = (In(source), Out(target));
        crate::parallel::run_ranges(lines, workers, |start, stop| for line in start..stop {
            for &(from, to, count) in &runs {
                std::ptr::copy_nonoverlapping(source.ptr().add((line * width + from) * size),
                                              target.ptr().add((line * taken + to) * size), count * size);
            }
        });
        OK
    })
}

/// How far a model-level source's lowest level lies below its surface: the median of (psfc - p) / p on the level of
/// greatest pressure.  `answer` is NaN when a value is.
///
/// # Safety
/// `pressure` (f32 when `kind` is 4, f64 when 8) holds levels*columns values, `surface` `columns` f64.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_real_lowest_level_gap(
    pressure: *const u8, kind: u32, surface: *const f64, levels: usize, columns: usize, answer: *mut f64) -> i32 {
    guarded(|| {
        if levels == 0 || columns == 0 || !matches!(kind, 4 | 8) { return ERR_DIMENSION; }
        if pressure.is_null() || surface.is_null() || answer.is_null() { return ERR_NULL; }
        let at = |i: usize| if kind == 4 { *(pressure as *const f32).add(i) as f64 }
                            else { *(pressure as *const f64).add(i) };
        let mut best = (0usize, f64::NAN);
        for k in 0..levels {
            let mut most = f64::NEG_INFINITY;
            for i in k * columns..(k + 1) * columns { most = np_max(most, at(i)); }
            // Python's max over the levels: the first greatest, a NaN first level staying.
            if k == 0 || most > best.1 { best = (k, most); }
        }
        let mut gap: Vec<f64> = (0..columns).map(|i| {
            let p = at(best.0 * columns + i);
            (*surface.add(i) - p) / p
        }).collect();
        *answer = if gap.iter().any(|v| v.is_nan()) { f64::NAN } else {
            let middle = columns / 2;
            let (lower, value, _) = gap.select_nth_unstable_by(middle, f64::total_cmp);
            let value = *value;
            if columns % 2 == 1 { value } else {
                (lower.iter().copied().fold(f64::NEG_INFINITY, f64::max) + value) / 2.0
            }
        };
        OK
    })
}

/// W on the interfaces from W on the mass levels, f32: the mean of the two around an interior interface, 0 at the
/// ground and at the top.
///
/// # Safety
/// `mass` holds levels*columns values, `out` (levels + 1)*columns.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_real_interface_w_f32(mass: *const f32, levels: usize, columns: usize, out: *mut f32,
                                                    workers: usize) -> i32 {
    guarded(|| {
        if levels < 2 || workers == 0 { return ERR_DIMENSION; }
        if columns == 0 { return OK; }
        if mass.is_null() || out.is_null() { return ERR_NULL; }
        let (w, o) = (In(mass), Out(out));
        blocks(columns, workers, |start, stop| for k in 0..=levels {
            for c in start..stop {
                o.put(k * columns + c, if k == 0 || k == levels { 0.0 } else {
                    0.5 * (w.at((k - 1) * columns + c) + w.at(k * columns + c))
                });
            }
        });
        OK
    })
}

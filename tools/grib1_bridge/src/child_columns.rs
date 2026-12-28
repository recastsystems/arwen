//! A finer grid's columns made from an archived parent: WRF ndown's `rebalance` onto the child's own terrain, the
//! base state that an interpolated pressure and geopotential imply, and the coupling of a boundary frame with the
//! child's own mass (gpuwm/offline_child_geography.py, gpuwm/offline_child.py).  Each entry gives the values of the
//! NumPy statements it replaced (tests/numpy_references.py), rounding for rounding.
use std::sync::atomic::{AtomicU32, Ordering};

use crate::parallel::run_ranges;
use crate::snow_points::share;
use crate::soil_fields::{guarded, Field, Shared};
use crate::soil_mesh::pairwise;
use crate::{ERR_DIMENSION, ERR_NONFINITE, ERR_NULL, OK};

/// Columns a level loop handles at a time.
const BLOCK: usize = 512;

fn blocks(columns: usize, workers: usize, body: impl Fn(usize, usize) + Sync) {
    let parts = columns.div_ceil(BLOCK);
    run_ranges(parts, workers.min(parts), |first, last| {
        for part in first..last { body(part * BLOCK, ((part + 1) * BLOCK).min(columns)); }
    });
}

/// A vertical coordinate's half- and full-level coefficients, `levels` and `levels + 1` values each, laid end to end:
/// c1h, c2h, c3h, c4h, dnw, rdnw, rdn and c1f, c2f, c3f, c4f.
struct Ladder<'a> { half: &'a [f64], full: &'a [f64], levels: usize }
impl Ladder<'_> {
    fn half(&self, which: usize, k: usize) -> f64 { self.half[which * self.levels + k] }
    fn full(&self, which: usize, k: usize) -> f64 { self.full[which * (self.levels + 1) + k] }
}

/// WRF's `rebalance` of an interpolated column onto another terrain, in float64 and with dry potential temperature.
///
/// `theta` (minus t0) and `vapour` are f32 or f64 by `kinds`; `mass` is the perturbation column mass; `theta_before` is
/// null or the reference theta on the interpolated terrain, whose difference from `base_theta` the new theta takes.
/// `constants`: p_top, RD, P0, T0, -CV/CP, RV/RD, G.
///
/// # Safety
/// Volumes hold levels * columns values, `base_phi` and `phi` (levels + 1) * columns, the others `columns`; `half` seven
/// and `full` four coefficient lists.  The outputs overlap nothing.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_child_rebalance_f64(
    theta: *const u8, vapour: *const u8, kinds: *const u32, mass: *const f64, base_mass: *const f64,
    base_pressure: *const f64, base_volume: *const f64, base_theta: *const f64, base_phi: *const f64,
    theta_before: *const f64, half: *const f64, full: *const f64, constants: *const f64, hypsometric: u32,
    levels: usize, columns: usize, theta_out: *mut f64, pressure: *mut f64, volume: *mut f64, phi: *mut f64,
    surface: *mut f64, shift: *mut f64, workers: usize) -> i32 {
    guarded(|| {
        if levels < 2 || columns == 0 || workers == 0 || !(1..=2).contains(&hypsometric) { return ERR_DIMENSION; }
        if theta.is_null() || vapour.is_null() || kinds.is_null() || [mass, base_mass, base_pressure, base_volume,
            base_theta, base_phi, half, full, constants, theta_out, pressure, volume, phi, surface, shift]
            .iter().any(|p| p.is_null()) { return ERR_NULL; }
        let (theta, vapour) = (Field { at: theta, kind: *kinds }, Field { at: vapour, kind: *kinds.add(1) });
        let ladder = Ladder { half: std::slice::from_raw_parts(half, 7 * levels),
                              full: std::slice::from_raw_parts(full, 4 * (levels + 1)), levels };
        let c = std::slice::from_raw_parts(constants, 7);
        let (p_top, rd, p0, t0, cvpm, rvovrd, g) = (c[0], c[1], c[2], c[3], c[4], c[5], c[6]);
        let (mu, mub, pb, alb, thb, phb) = (Shared::of(mass), Shared::of(base_mass), Shared::of(base_pressure),
            Shared::of(base_volume), Shared::of(base_theta), Shared::of(base_phi));
        let before = Shared::of(theta_before);
        let (tn, p, alt, ph, psfc, moved) = (Shared(theta_out), Shared(pressure), Shared(volume), Shared(phi),
                                             Shared(surface), Shared(shift));
        blocks(columns, workers, |start, stop| {
            for k in 0..levels {
                for at in k * columns + start..k * columns + stop {
                    let by = if before.is_null() { 0.0 } else { thb.at(at) - before.at(at) };
                    moved.put(at, by);
                    tn.put(at, theta.get(at) + by);
                }
            }
            for h in (0..levels).rev() {
                let top = h + 1 == levels;
                let (c1, c2) = (ladder.full(0, h + 1), ladder.full(1, h + 1));
                for i in start..stop {
                    let at = h * columns + i;
                    let above = if top { at } else { at + columns };
                    let first = 0.5 * (vapour.get(at) + vapour.get(above));
                    let second = 1.0 / (1.0 + first);
                    let first = first * second;
                    let load = c1 * mu.at(i) + first * (c1 * mub.at(i) + c2);
                    p.put(at, if top { -0.5 * load / ladder.half(5, h) / second }
                              else { p.at(above) - load / second / ladder.half(6, h + 1) });
                    alt.put(at, rd / p0 * (tn.at(at) + t0) * (1.0 + rvovrd * vapour.get(at))
                                * libm::pow((p.at(at) + pb.at(at)) / p0, cvpm));
                }
            }
            for i in start..stop { ph.put(i, if hypsometric == 1 { 0.0 } else { phb.at(i) }); }
            for h in 0..levels {
                let of = |which| ladder.half(which, h);
                for i in start..stop {
                    let (at, column) = (h * columns + i, mub.at(i) + mu.at(i));
                    let below = ph.at(at);
                    ph.put(at + columns, if hypsometric == 1 {
                        below - of(4) * (((of(0) * mub.at(i) + of(1)) + of(0) * mu.at(i)) * (alt.at(at) - alb.at(at))
                                         + of(0) * mu.at(i) * alb.at(at))
                    } else {
                        let upper = ladder.full(2, h + 1) * column + ladder.full(3, h + 1) + p_top;
                        let lower = ladder.full(2, h) * column + ladder.full(3, h) + p_top;
                        let middle = of(2) * column + of(3) + p_top;
                        below + alt.at(at) * middle * libm::log(lower / upper)
                    });
                }
            }
            if hypsometric == 2 {
                for f in 0..=levels {
                    for at in f * columns + start..f * columns + stop { ph.put(at, ph.at(at) - phb.at(at)); }
                }
            }
            for i in start..stop {
                let whole = |f: usize| ph.at(f * columns + i) + phb.at(f * columns + i);
                let (z0, z1, z2) = (whole(0) / g, 0.5 * (whole(0) + whole(1)) / g, 0.5 * (whole(1) + whole(2)) / g);
                let w1 = (z0 - z2) / (z1 - z2);
                let w2 = 1.0 - w1;
                psfc.put(i, w1 * (p.at(i) + pb.at(i)) + w2 * (p.at(columns + i) + pb.at(columns + i)));
            }
        });
        OK
    })
}

/// Base inverse density and potential temperature from a base mass, pressure and geopotential.
///
/// `constants`: p_top, RD, P0, RCP.  ERR_NONFINITE names the first of three refusals in `wrong`: 1 an increment that is
/// not positive, 2 an inverse density and 3 a potential temperature that is not a positive number.
///
/// # Safety
/// As [`gpuwm_child_rebalance_f64`]; `wrong` is one value.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_child_base_from_columns_f64(
    mass: *const f64, pressure: *const f64, phi: *const f64, half: *const f64, full: *const f64, constants: *const f64,
    hypsometric: u32, levels: usize, columns: usize, volume: *mut f64, theta: *mut f64, wrong: *mut u32,
    workers: usize) -> i32 {
    guarded(|| {
        if levels == 0 || columns == 0 || workers == 0 || !(1..=2).contains(&hypsometric) { return ERR_DIMENSION; }
        if [mass, pressure, phi, half, full, constants, volume, theta].iter().any(|p| p.is_null()) || wrong.is_null() {
            return ERR_NULL;
        }
        let ladder = Ladder { half: std::slice::from_raw_parts(half, 7 * levels),
                              full: std::slice::from_raw_parts(full, 4 * (levels + 1)), levels };
        let c = std::slice::from_raw_parts(constants, 4);
        let (p_top, rd, p0, rcp) = (c[0], c[1], c[2], c[3]);
        let (mub, pb, phb, alb, thb) = (Shared::of(mass), Shared::of(pressure), Shared::of(phi), Shared(volume),
                                        Shared(theta));
        let bad = AtomicU32::new(0);
        blocks(columns, workers, |start, stop| {
            let mut found = 0;
            for k in 0..levels {
                let of = |which| ladder.half(which, k);
                for i in start..stop {
                    let (at, mu) = (k * columns + i, mub.at(i));
                    let increment = if hypsometric == 1 { -of(4) * (of(0) * mu + of(1)) } else {
                        let upper = ladder.full(2, k + 1) * mu + ladder.full(3, k + 1) + p_top;
                        let lower = ladder.full(2, k) * mu + ladder.full(3, k) + p_top;
                        (of(2) * mu + of(3) + p_top) * libm::log(lower / upper)
                    };
                    if increment <= 0.0 { found |= 1; }
                    let al = (phb.at(at + columns) - phb.at(at)) / increment;
                    if !(al.is_finite() && al > 0.0) { found |= 2; }
                    let th = al * pb.at(at) / (rd * libm::pow(pb.at(at) / p0, rcp));
                    if !(th.is_finite() && th > 0.0) { found |= 4; }
                    alb.put(at, al);
                    thb.put(at, th);
                }
            }
            bad.fetch_or(found, Ordering::Relaxed);
        });
        let bad = bad.load(Ordering::Relaxed);
        *wrong = if bad == 0 { 0 } else { bad.trailing_zeros() + 1 };
        if bad == 0 { OK } else { ERR_NONFINITE }
    })
}

/// Column mass at the faces of a row (`along` 1: rows*(columns+1)) or of a column ((rows+1)*columns), the outer faces
/// holding their cell's own.
///
/// # Safety
/// The fields hold the counts named and do not overlap.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_face_mass_f64(
    mass: *const f64, rows: usize, columns: usize, along: u32, out: *mut f64) -> i32 {
    guarded(|| {
        if rows == 0 || columns == 0 { return ERR_DIMENSION; }
        if mass.is_null() || out.is_null() { return ERR_NULL; }
        let (mass, out) = (Shared::of(mass), Shared(out));
        let (wide, high) = if along == 1 { (columns + 1, rows) } else { (columns, rows + 1) };
        for j in 0..high {
            for i in 0..wide {
                let (here, before, edge) = if along == 1 {
                    (j * columns + i.min(columns - 1), j * columns + i.saturating_sub(1), i == 0 || i == columns)
                } else { (j.min(rows - 1) * columns + i, j.saturating_sub(1) * columns + i, j == 0 || j == rows) };
                out.put(j * wide + i, if edge { mass.at(here) } else { 0.5 * (mass.at(here) + mass.at(before)) });
            }
        }
        OK
    })
}

/// `(c1[k] * mass + c2[k]) * field / divisor` in float64, stored as f32: one coupled field of a boundary frame.
///
/// # Safety
/// `field` (f32 or f64 by `kind`) and `out` hold levels * cells values; `mass` and `divisor` (f32 or f64 by
/// `divisor_kind`, or null) hold `cells`; `c1` and `c2` hold `levels`.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_couple_f32(
    field: *const u8, kind: u32, c1: *const f64, c2: *const f64, mass: *const f64, divisor: *const u8,
    divisor_kind: u32, levels: usize, cells: usize, out: *mut f32, workers: usize) -> i32 {
    guarded(|| {
        if levels * cells == 0 { return OK; }
        if field.is_null() || c1.is_null() || c2.is_null() || mass.is_null() || out.is_null() { return ERR_NULL; }
        let (field, by, plain) = (Field { at: field, kind }, Field { at: divisor, kind: divisor_kind }, divisor.is_null());
        let (c1, c2, mass, out) = (Shared::of(c1), Shared::of(c2), Shared::of(mass), Shared(out));
        run_ranges(levels * cells, share(levels * cells, workers), |start, stop| {
            for at in start..stop {
                let (k, i) = (at / cells, at % cells);
                let coupled = (c1.at(k) * mass.at(i) + c2.at(k)) * field.get(at);
                out.put(at, (if plain { coupled } else { coupled / by.get(i) }) as f32);
            }
        });
        OK
    })
}

/// Moist from dry potential temperature (`moist` 1) or back, both minus 300 K, every operation in f32.
///
/// # Safety
/// Every field holds `cells` values.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_moist_theta_f32(
    theta: *const f32, vapour: *const f32, cells: usize, ratio: f32, moist: u32, out: *mut f32, workers: usize) -> i32 {
    guarded(|| {
        if cells == 0 { return OK; }
        if theta.is_null() || vapour.is_null() || out.is_null() { return ERR_NULL; }
        let (theta, vapour, out) = (Shared::of(theta), Shared::of(vapour), Shared(out));
        run_ranges(cells, share(cells, workers), |start, stop| {
            for at in start..stop {
                let (whole, factor) = (theta.at(at) + 300.0f32, 1.0f32 + ratio * vapour.at(at));
                out.put(at, (if moist == 1 { whole * factor } else { whole / factor }) - 300.0f32);
            }
        });
        OK
    })
}

/// What a new terrain changed: the greatest rise, the deepest drop and the mean of the size, then each terrain's top.
///
/// # Safety
/// Both terrains hold `cells` values and `out` five.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_terrain_change(
    before: *const f64, after: *const f64, cells: usize, out: *mut f64) -> i32 {
    guarded(|| {
        if cells == 0 { return ERR_DIMENSION; }
        if before.is_null() || after.is_null() || out.is_null() { return ERR_NULL; }
        let (before, after) = (std::slice::from_raw_parts(before, cells), std::slice::from_raw_parts(after, cells));
        let greatest = |values: &mut dyn Iterator<Item = f64>| {
            values.fold(f64::NEG_INFINITY, |top, value| if value > top || value.is_nan() || top.is_nan() {
                if top.is_nan() { top } else { value } } else { top })
        };
        let size: Vec<f64> = after.iter().zip(before).map(|(a, b)| (a - b).abs()).collect();
        *out = greatest(&mut after.iter().zip(before).map(|(a, b)| a - b));
        *out.add(1) = greatest(&mut after.iter().zip(before).map(|(a, b)| -(a - b)));
        *out.add(2) = pairwise(&size) / cells as f64;
        *out.add(3) = greatest(&mut before.iter().copied());
        *out.add(4) = greatest(&mut after.iter().copied());
        OK
    })
}

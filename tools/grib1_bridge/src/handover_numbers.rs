//! Particle numbers a handed-over state lacks beside a mass, each under the taking scheme's own relation, and
//! Thompson's entry clamps on the numbers it holds (gpuwm/ingest/handover_numbers.py).  Each entry gives the values of
//! the NumPy statements it replaced (tests/numpy_references.py), rounding for rounding; the constants come from there.
use std::sync::atomic::{AtomicU64, Ordering};

use crate::cold_start::{cloud_seed, ice_entry, ice_seed, rain_entry, rain_seed};
use crate::parallel::run_ranges;
use crate::portable_math::{host_exp, host_log10, host_pow};
use crate::snow_points::share;
use crate::soil_fields::{guarded, Field, Shared};
use crate::{ERR_DIMENSION, ERR_NONFINITE, ERR_NULL, OK};

/// What a cell's density and temperature are read from.  The temperature is a field, or formed from the potential
/// temperature over `offset` and the pressure (one field, or a perturbation and its base), or of no interest (neither
/// given).  The density is a field, the inverse of one, or the moist gas law's.  Kinds are 4 or 8.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Air {
    density: *const u8, inverse: *const u8, temperature: *const u8, theta: *const u8, pressure: *const u8,
    base: *const u8, vapour: *const u8, kinds: [u32; 7], offset: f64,
}
unsafe impl Send for Air {}
unsafe impl Sync for Air {}
impl Air {
    fn whole(&self) -> bool {
        let formed = !self.theta.is_null() && !self.pressure.is_null();
        (!self.density.is_null() || !self.inverse.is_null() || formed && !self.vapour.is_null())
            && (self.theta.is_null() || formed)
    }
    /// Density and temperature, in float64.
    #[inline(always)]
    fn at(&self, i: usize) -> (f64, f64) {
        let of = |at, kind| Field { at, kind }.get(i);
        let k = self.kinds;
        let mut pressure = 0.0;
        let temperature = if !self.temperature.is_null() { of(self.temperature, k[2]) }
            else if self.theta.is_null() { 0.0 } else {
                pressure = of(self.pressure, k[4]);
                if !self.base.is_null() { pressure += of(self.base, k[5]); }
                (of(self.theta, k[3]) + self.offset) * host_pow(pressure / 1.0e5, 287.0 / 1004.5)
            };
        let density = if !self.density.is_null() { of(self.density, k[0]) }
            else if !self.inverse.is_null() { 1.0 / of(self.inverse, k[1]) }
            else { pressure / (287.0 * temperature * (1.0 + 0.608 * of(self.vapour, k[6]))) };
        (density, temperature)
    }
}

/// The relations of [`gpuwm_handover_numbers_f32`].
const RAIN: u32 = 0;
const ICE: u32 = 1;
const CLOUD: u32 = 2;
const MORRISON_RAIN: u32 = 3;
const MORRISON_ICE: u32 = 4;
const MORRISON_INTERCEPT: u32 = 5;
const MORRISON_CLOUD: u32 = 6;
const GRAUPEL: u32 = 7;

fn over(value: f64, least: f64) -> f64 { if value.is_nan() || value > least { value } else { least } }

/// Morrison's lambda limiter on an inverse exponential: `rule` holds lammin, lammax and pi times the density.
fn bounded(mass: f64, number: f64, rule: &[f64]) -> f64 {
    let lam = (rule[2] * number / mass).cbrt().clamp(rule[0], rule[1]);
    lam * lam * lam * mass / rule[2]
}

/// Gives `number` its scheme's value where a mass stands beside none, in place; a Morrison species with bounds also
/// where the number lies under half the least the limiter allows.
///
/// `relation`: 0..2 Thompson's rain, ice and droplets by `constants` (28 values), `radii` (95) and `ratios` (15);
/// 3..6 Morrison's rain, ice, fixed-intercept species and droplets; 7 a scheme's graupel relation.  `rule` for
/// Morrison: lammin, lammax, pi*density, the least number per mass (its factor and divisor, f32; a factor of 0 asks no
/// bound), then for ice Cooper's coefficient, slope and cap, for an intercept N0 and pi*density*N0, for droplets their
/// count.  `rule` for graupel: intercept at 1e-8, exponent, least and greatest intercept, 6 times pi*density/6.
/// `aerosol` is null or a field, `land` null or a plane of `plane` cells that repeats.  `counts`: cells seeded, cells of a
/// trace mass left as they were.  ERR_NONFINITE is a cell above the scheme's mass floor without a number.
///
/// # Safety
/// The fields hold `cells` values and overlap nothing.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_handover_numbers_f32(
    relation: u32, mass: *const f32, number: *mut f32, air: *const Air, aerosol: *const f32, land: *const f32,
    plane: usize, cells: usize, constants: *const f64, radii: *const f32, ratios: *const f32, rule: *const f64,
    floor: f64, counts: *mut u64, workers: usize) -> i32 {
    guarded(|| {
        if counts.is_null() { return ERR_NULL; }
        *counts = 0;
        *counts.add(1) = 0;
        if cells == 0 { return OK; }
        if relation > GRAUPEL || (!land.is_null() && (plane == 0 || cells % plane != 0)) { return ERR_DIMENSION; }
        if mass.is_null() || number.is_null() || air.is_null() || constants.is_null() || radii.is_null()
            || ratios.is_null() || rule.is_null() || !(*air).whole() { return ERR_NULL; }
        let air = *air;
        let (mass, number, aerosol, land) = (Shared::of(mass), Shared(number), Shared::of(aerosol), Shared::of(land));
        let (c, radii, ratios) = (std::slice::from_raw_parts(constants, 28), std::slice::from_raw_parts(radii, 95),
                                  std::slice::from_raw_parts(ratios, 15));
        let rule = std::slice::from_raw_parts(rule, 8);
        let bounds = (MORRISON_RAIN..=MORRISON_INTERCEPT).contains(&relation);
        let (factor, divisor, trace) = (rule[3] as f32, rule[4] as f32, c[4] as f32);
        let (seeded, left, broken) = (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
        run_ranges(cells, share(cells, workers), |start, stop| {
            let mut found = [0u64; 3];
            for at in start..stop {
                let (q, n) = (mass.at(at), number.at(at));
                if !(q > 0.0) { continue; }
                if !(n <= 0.0 || bounds && n < 0.5f32 * (factor * q / divisor)) { continue; }
                found[0] += 1;
                let (rho, temperature) = air.at(at);
                let value = if relation <= CLOUD {
                    let density = rho as f32;
                    let volume = q * density;
                    (match relation {
                        RAIN => rain_seed(volume, temperature as f32, c),
                        ICE => ice_seed(volume, temperature as f32, c, radii),
                        _ => cloud_seed(volume, if aerosol.is_null() { 0.0 } else { aerosol.at(at) * density },
                                        if land.is_null() { 1.0 } else { land.at(at % plane) }, c, ratios),
                    }) / density
                } else {
                    let volume = q as f64 * rho;
                    let per_volume = match relation {
                        MORRISON_RAIN => bounded(volume, rain_seed(volume as f32, temperature as f32, c) as f64, rule),
                        MORRISON_ICE => {
                            let cooper = rule[5] * host_exp(rule[6] * (273.15 - temperature));
                            bounded(volume, if cooper.is_nan() { cooper } else { cooper.min(rule[7]) }, rule)
                        }
                        MORRISON_INTERCEPT => bounded(volume, rule[5] / host_pow(rule[6] / volume, 0.25), rule),
                        MORRISON_CLOUD => rule[5],
                        _ => {
                            let intercept = host_pow(10.0, rule[0] + rule[1] * (host_log10(over(volume, 1.0e-9)) + 8.0))
                                .clamp(rule[2], rule[3]);
                            intercept * host_pow(volume / (rule[4] * intercept), 0.25)
                        }
                    };
                    over(per_volume / rho, floor) as f32
                };
                if value.is_finite() && value > 0.0 { number.put(at, value); }
                else if q > trace { found[2] += 1; }
                else { found[1] += 1; }
            }
            for (count, found) in [&seeded, &left, &broken].into_iter().zip(found) {
                count.fetch_add(found, Ordering::Relaxed);
            }
        });
        *counts = seeded.into_inner();
        *counts.add(1) = left.into_inner();
        if broken.into_inner() == 0 { OK } else { ERR_NONFINITE }
    })
}

/// A graupel volume, `mass / density`, wherever a mass has none; `count` is how many cells took one.
///
/// # Safety
/// Both fields hold `cells` values.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_handover_volume_f32(
    mass: *const f32, volume: *mut f32, cells: usize, density: f64, floor: f64, count: *mut u64, workers: usize) -> i32 {
    guarded(|| {
        if count.is_null() { return ERR_NULL; }
        *count = 0;
        if cells == 0 { return OK; }
        if mass.is_null() || volume.is_null() { return ERR_NULL; }
        let (mass, volume, found) = (Shared::of(mass), Shared(volume), AtomicU64::new(0));
        run_ranges(cells, share(cells, workers), |start, stop| {
            let mut here = 0;
            for at in start..stop {
                if mass.at(at) > 0.0 && volume.at(at) <= 0.0 {
                    volume.put(at, over(mass.at(at) as f64 / density, floor) as f32);
                    here += 1;
                }
            }
            found.fetch_add(here, Ordering::Relaxed);
        });
        *count = found.into_inner();
        OK
    })
}

/// Thompson's entry clamps on rain (`species` 0) and cloud ice (1) numbers beside a mass, in place, where they move a
/// number by more than a thousandth.  `counts`: cells with a mass and a number, cells moved.
///
/// # Safety
/// As [`gpuwm_handover_numbers_f32`].
#[no_mangle]
pub unsafe extern "C" fn gpuwm_handover_clamp_f32(
    species: u32, mass: *const f32, number: *mut f32, air: *const Air, cells: usize, constants: *const f64,
    counts: *mut u64, workers: usize) -> i32 {
    guarded(|| {
        if counts.is_null() { return ERR_NULL; }
        *counts = 0;
        *counts.add(1) = 0;
        if cells == 0 { return OK; }
        if species > 1 { return ERR_DIMENSION; }
        if mass.is_null() || number.is_null() || air.is_null() || constants.is_null() || !(*air).whole() {
            return ERR_NULL;
        }
        let air = *air;
        let c = std::slice::from_raw_parts(constants, 28);
        let (mass, number) = (Shared::of(mass), Shared(number));
        let (live, moved) = (AtomicU64::new(0), AtomicU64::new(0));
        run_ranges(cells, share(cells, workers), |start, stop| {
            let mut found = [0u64; 2];
            for at in start..stop {
                let (q, n) = (mass.at(at), number.at(at));
                if !(q > c[4] as f32 && n > 0.0) { continue; }
                found[0] += 1;
                let rho = air.at(at).0;
                let held = if q as f64 > c[4] {
                    let (m, was) = ((q as f64 * rho) as f32, (n as f64 * rho) as f32);
                    (if species == 0 { rain_entry(m, was, c) } else { ice_entry(m, was, c) }) as f64 / rho
                } else { 0.0 };
                if (held - n as f64).abs() > (1.0e-3f32 * n.max(1.0e-30)) as f64 {
                    number.put(at, held as f32);
                    found[1] += 1;
                }
            }
            live.fetch_add(found[0], Ordering::Relaxed);
            moved.fetch_add(found[1], Ordering::Relaxed);
        });
        *counts = live.into_inner();
        *counts.add(1) = moved.into_inner();
        OK
    })
}

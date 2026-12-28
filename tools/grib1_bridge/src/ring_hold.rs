//! The boundary ring's hydrometeors as the forecast serves them (gpuwm/ingest/lateral_bc.py): each frame of an interval
//! no higher than the median, along the edge, of the two frames' mean.  Each entry gives the values of the NumPy
//! statements it replaced (tests/numpy_references.py), rounding for rounding.
use std::ops::{Add, Div, Mul, Sub};

use crate::parallel::run_ranges;
use crate::soil_fields::{guarded, Shared};
use crate::{ERR_DIMENSION, ERR_NULL, OK};

trait Real: Copy + PartialOrd + Default + Send + Sync + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self>
    + Div<Output = Self> {
    fn wide(self) -> f64;
    fn of(value: f64) -> Self;
}
impl Real for f32 { fn wide(self) -> f64 { self as f64 } fn of(value: f64) -> f32 { value as f32 } }
impl Real for f64 { fn wide(self) -> f64 { self } fn of(value: f64) -> f64 { value } }

/// NumPy's maximum with zero and minimum of two: a NaN on the left stays.
fn some<T: Real>(a: T) -> T { if a <= T::default() { T::default() } else { a } }
fn least<T: Real>(a: T, b: T) -> T { if a >= b || b.wide().is_nan() && !a.wide().is_nan() { b } else { a } }

/// A served moment: its own positive amount times the share of its mass that is kept, none where there was no mass.
fn moment<T: Real>(own: T, kept: T, mass: T) -> T {
    if mass > T::default() { some(own) * (kept / mass) } else { T::default() }
}

/// The medians of a line's clipped windows, `radius` places each side (the mean of the middle two of an even count);
/// zeros for a line with nothing above zero.
fn medians(line: &[f64], radius: usize, window: &mut Vec<f64>, out: &mut [f64]) {
    if !line.iter().any(|&v| v > 0.0) { out.fill(0.0); return; }
    let before = |a: f64, b: f64| !a.is_nan() && (b.is_nan() || a < b);
    let n = line.len();
    window.clear();
    let enter = |window: &mut Vec<f64>, v: f64| window.insert(window.partition_point(|&x| before(x, v)), v);
    for &v in &line[..radius.min(n)] { enter(window, v); }
    for j in 0..n {
        if j + radius < n { enter(window, line[j + radius]); }
        if j > radius {
            let gone = line[j - radius - 1];
            window.remove(window.partition_point(|&x| before(x, gone)));
        }
        let m = window.len();
        out[j] = 0.5 * (window[(m - 1) / 2] + window[m / 2]);
    }
}

unsafe fn hold<T: Real>(tables: [*const T; 4], shape: [usize; 3], radius: usize, span: T, out: [*mut T; 4], workers: usize) {
    let [value, tendency, number, slope] = tables.map(Shared::of);
    let [o_value, o_tendency, o_number, o_slope] = out.map(Shared);
    let [outer, along, inner] = shape;
    run_ranges(outer * inner, workers, |start, stop| {
        let (mut mean, mut cap, mut window) = (vec![0.0; along], vec![0.0; along], Vec::with_capacity(2 * radius + 2));
        let mut frames = vec![[T::default(); 2]; along];
        for line in start..stop {
            let first = line / inner * along * inner + line % inner;
            for j in 0..along {
                let i = first + j * inner;
                let (now, change) = (value.at(i), tendency.at(i));
                frames[j] = [some(now), some(now + change * span)];
                mean[j] = 0.5 * (frames[j][0].wide() + frames[j][1].wide());
            }
            medians(&mean, radius, &mut window, &mut cap);
            for j in 0..along {
                let i = first + j * inner;
                let served = frames[j].map(|frame| least(frame, T::of(cap[j])));
                if !number.is_null() {
                    let (own, change) = (number.at(i), slope.at(i));
                    let kept = [moment(own, served[0], frames[j][0]), moment(own + change * span, served[1], frames[j][1])];
                    o_slope.put(i, (kept[1] - kept[0]) / span);
                    o_number.put(i, kept[0]);
                }
                if !o_value.is_null() {
                    o_tendency.put(i, (served[1] - served[0]) / span);
                    o_value.put(i, served[0]);
                }
            }
        }
    });
}

/// One mass table of an edge, held; `number` is a moment cut as its mass is in the same frame.  The tables are
/// outer*along*inner with the edge on the middle axis; an output may be its own input.
///
/// # Safety
/// Every table holds outer*along*inner values of `kind` (4 or 8) bytes; `number`, `slope` and their outputs may be null
/// together, as may the mass outputs.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_hold_ring(
    kind: u32, value: *const u8, tendency: *const u8, number: *const u8, slope: *const u8, outer: usize, along: usize,
    inner: usize, radius: usize, span: f64, out_value: *mut u8, out_tendency: *mut u8, out_number: *mut u8,
    out_slope: *mut u8, workers: usize) -> i32 {
    guarded(|| {
        if outer * along * inner == 0 { return OK; }
        if value.is_null() || tendency.is_null() || number.is_null() != slope.is_null()
            || out_value.is_null() != out_tendency.is_null()
            || !number.is_null() && (out_number.is_null() || out_slope.is_null()) { return ERR_NULL; }
        if workers == 0 { return ERR_DIMENSION; }
        let (tables, out) = ([value, tendency, number, slope], [out_value, out_tendency, out_number, out_slope]);
        let shape = [outer, along, inner];
        match kind {
            4 => hold::<f32>(tables.map(|p| p as _), shape, radius, span as f32, out.map(|p| p as _), workers),
            8 => hold::<f64>(tables.map(|p| p as _), shape, radius, span, out.map(|p| p as _), workers),
            _ => return ERR_DIMENSION,
        }
        OK
    })
}

/// A volume cut in each frame as its mass was: `mass` and `change` before the hold, `held` and `held_change` after it.
///
/// # Safety
/// Every table holds `cells` f32 or f64 values (`kind` 4 or 8 bytes); `volume` and `slope` are rewritten in place.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_ring_volume(
    kind: u32, mass: *const u8, change: *const u8, held: *const u8, held_change: *const u8, volume: *mut u8,
    slope: *mut u8, cells: usize, span: f64, workers: usize) -> i32 {
    guarded(|| {
        if cells == 0 { return OK; }
        if [mass, change, held, held_change, volume as *const u8, slope as *const u8].iter().any(|p| p.is_null()) {
            return ERR_NULL;
        }
        if workers == 0 { return ERR_DIMENSION; }
        macro_rules! cut { ($t:ty) => {{
            let [mass, change, held, held_change] = [mass, change, held, held_change].map(|p| Shared::of(p as *const $t));
            let (volume, slope, span) = (Shared(volume as *mut $t), Shared(slope as *mut $t), span as $t);
            run_ranges(cells, workers, |start, stop| for i in start..stop {
                let (now, step) = (mass.at(i), change.at(i));
                let (kept, kept_step, own, own_step) = (held.at(i), held_change.at(i), volume.at(i), slope.at(i));
                let first = moment(own, kept, some(now));
                let last = moment(own + own_step * span, kept + kept_step * span, some(now + step * span));
                slope.put(i, (last - first) / span);
                volume.put(i, first);
            });
        }}; }
        match kind { 4 => cut!(f32), 8 => cut!(f64), _ => return ERR_DIMENSION }
        OK
    })
}

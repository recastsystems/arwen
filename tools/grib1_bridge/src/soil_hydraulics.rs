//! What a source's own soils hold under a target's cells (gpuwm/ingest/land_state.py): the wilting point, field capacity
//! and saturation of a packaged class map, blended as the source's water was.  Each entry gives the values of the NumPy
//! statements it replaced (tests/numpy_references.py), rounding for rounding.
use crate::parallel::run_ranges;
use crate::snow_points::floor_mod;
use crate::soil_fields::{guarded, Shared};
use crate::{ERR_DIMENSION, ERR_NULL, OK};

/// A map of soil classes from 90N southward and 0E eastward, and what each class holds; a class without all three
/// values is no soil.
struct Soils<'a> { classes: &'a [u8], rows: i64, columns: i64, holds: Vec<Option<[f64; 3]>> }

impl Soils<'_> {
    fn at(&self, j: f64, i: f64) -> Option<[f64; 3]> {
        let whole = |x: f64| if x.is_nan() { i64::MIN } else { x.round_ties_even() as i64 };
        let place = whole(j).clamp(0, self.rows - 1) * self.columns + whole(i).rem_euclid(self.columns);
        self.holds[usize::from(self.classes[place as usize])]
    }
}

/// The map points round each source point `first..=last + 1` of one axis: for each offset its place and weight there.
fn round_points(first: i64, last: i64, spacing: f64, step: f64) -> Vec<Vec<(f64, f64)>> {
    let reach = (spacing / step).ceil() as i64;
    (first..=last + 1).map(|k| {
        let centre = k as f64 * spacing / step;
        let near = centre.floor();
        (-reach..=reach + 1).map(|offset| {
            let place = near + offset as f64;
            let weight = (1.0 - (place - centre).abs() * step / spacing).clamp(0.0, 1.0);
            (place, (weight * 1e9).round_ties_even() / 1e9)
        }).collect()
    }).collect()
}

/// The hydraulics at target points between the four points of a source's mesh (`dlat` by `dlon` degrees), each point's
/// class or, `between`, the mean of the map's soils round it; a point with no soil at any of the four takes the nearest
/// soil within `reach` map points.  Not a number where nothing is found; `known` says where something is.
///
/// # Safety
/// `classes` holds rows*columns bytes, `values` kinds*3 values, `latitude` and `longitude` `cells` values, `out` 3*cells
/// values and `known` `cells` bytes.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_mapped_hydraulics(
    classes: *const u8, rows: usize, columns: usize, step: f64, values: *const f64, kinds: usize, latitude: *const f64,
    longitude: *const f64, cells: usize, dlat: f64, dlon: f64, between: u32, reach: usize, out: *mut f64, known: *mut u8,
    workers: usize) -> i32 {
    guarded(|| {
        if cells == 0 { return OK; }
        if classes.is_null() || values.is_null() || latitude.is_null() || longitude.is_null() || out.is_null() || known.is_null() {
            return ERR_NULL;
        }
        if workers == 0 || rows * columns == 0 || !(step > 0.0 && dlat > 0.0 && dlon > 0.0) { return ERR_DIMENSION; }
        let classes = std::slice::from_raw_parts(classes, rows * columns);
        let mut holds: Vec<Option<[f64; 3]>> = std::slice::from_raw_parts(values, kinds * 3).as_chunks::<3>().0.iter()
            .map(|&held| held.iter().all(|x| x.is_finite()).then_some(held)).collect();
        if usize::from(classes.iter().copied().max().unwrap_or(0)) >= kinds { return ERR_DIMENSION; }
        holds.resize(256.max(kinds), None);
        let soils = Soils { classes, rows: rows as i64, columns: columns as i64, holds };
        let (latitude, longitude) = (Shared::of(latitude), Shared::of(longitude));
        let place = |at: usize| ((90.0 - latitude.at(at)) / dlat, floor_mod(longitude.at(at), 360.0) / dlon);
        // Each source point's mean once, however many target cells share it.
        let (mut first, mut wide, mut means) = ((0, 0), 0, Vec::new());
        if between != 0 {
            let (mut low, mut high) = ((i64::MAX, i64::MAX), (i64::MIN, i64::MIN));
            for at in 0..cells {
                let (y, x) = place(at);
                if !(y.is_finite() && x.is_finite()) { return ERR_DIMENSION; }
                let (j, i) = (y.floor() as i64, x.floor() as i64);
                low = (low.0.min(j), low.1.min(i));
                high = (high.0.max(j), high.1.max(i));
            }
            let (down, across) = (round_points(low.0, high.0, dlat, step), round_points(low.1, high.1, dlon, step));
            (first, wide) = (low, across.len());
            means = vec![([0f64; 3], false); down.len() * wide];
            let into = Shared(means.as_mut_ptr());
            run_ranges(down.len(), workers, |start, stop| for j in start..stop {
                for (i, cross) in across.iter().enumerate() {
                    let (mut mean, mut soil) = ([0f64; 3], 0f64);
                    for &(row, along) in &down[j] {
                        for &(column, cross) in cross {
                            if let Some(held) = soils.at(row, column) {
                                let share = along * cross;
                                (0..3).for_each(|k| mean[k] += held[k] * share);
                                soil += share;
                            }
                        }
                    }
                    if soil > 0.0 { mean.iter_mut().for_each(|x| *x /= soil); }
                    into.put(j * wide + i, (mean, soil > 0.0));
                }
            });
        }
        let reach = reach as i64;
        let mut offsets: Vec<(i64, i64)> = (-reach..=reach).flat_map(|dj| (-reach..=reach).map(move |di| (dj, di))).collect();
        offsets.sort_by_key(|&(dj, di)| dj * dj + di * di);
        let (out, known) = (Shared(out), Shared(known));
        run_ranges(cells, workers, |start, stop| for at in start..stop {
            let (y, x) = place(at);
            let (j0, i0) = (y.floor(), x.floor());
            let (fy, fx) = (y - j0, x - i0);
            let (mut total, mut weight) = ([0f64; 3], 0f64);
            for (dj, di, w) in [(0i64, 0i64, (1.0 - fy) * (1.0 - fx)), (0, 1, (1.0 - fy) * fx), (1, 0, fy * (1.0 - fx)), (1, 1, fy * fx)] {
                let held = if between != 0 {
                    let (mean, soil) = means[(j0 as i64 + dj - first.0) as usize * wide + (i0 as i64 + di - first.1) as usize];
                    soil.then_some(mean)
                } else {
                    soils.at((j0 + dj as f64) * dlat / step, (i0 + di as f64) * dlon / step)
                };
                if let Some(held) = held {
                    (0..3).for_each(|k| total[k] += held[k] * w);
                    weight += w;
                }
            }
            let found = if weight > 1e-9 {
                Some(total.map(|x| x / weight))
            } else {
                let (j, i) = (y * dlat / step, x * dlon / step);
                offsets.iter().find_map(|&(dj, di)| soils.at(j + dj as f64, i + di as f64))
            };
            known.put(at, u8::from(found.is_some()));
            (0..3).for_each(|k| out.put(k * cells + at, found.map_or(f64::NAN, |held| held[k])));
        });
        OK
    })
}

/// A class whose saturation lies more than `tolerance` under the wettest layer `peak` of a cell gives way to the first of
/// `order` that can hold it, else to the last; `replaced` says where.
///
/// # Safety
/// `peak` and `replaced` hold `cells` values, `out` 3*cells, `values` kinds*3 and `order` `count` class numbers.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_class_that_holds(
    peak: *const f64, cells: usize, values: *const f64, kinds: usize, order: *const i64, count: usize, tolerance: f64,
    out: *mut f64, replaced: *mut u8, workers: usize) -> i32 {
    guarded(|| {
        if cells == 0 { return OK; }
        if peak.is_null() || values.is_null() || order.is_null() || out.is_null() || replaced.is_null() { return ERR_NULL; }
        let (values, order) = (std::slice::from_raw_parts(values, kinds * 3).as_chunks::<3>().0, std::slice::from_raw_parts(order, count));
        if workers == 0 || order.iter().any(|&class| class < 0 || class as usize >= kinds) { return ERR_DIMENSION; }
        let (peak, out, replaced) = (Shared::of(peak), Shared(out), Shared(replaced));
        run_ranges(cells, workers, |start, stop| for at in start..stop {
            let (held, most) = (out.at(2 * cells + at), peak.at(at));
            let most = if most.is_finite() { most } else { f64::NEG_INFINITY };
            let holds = |class: &&i64| values[**class as usize][2] + tolerance >= most;
            let other = if held.is_finite() && most > held + tolerance { order.iter().find(holds).or(order.last()) } else { None };
            if let Some(&class) = other {
                (0..3).for_each(|k| out.put(k * cells + at, values[class as usize][k]));
            }
            replaced.put(at, u8::from(other.is_some()));
        });
        OK
    })
}

/// The values of a field where a flag stands, one after another in reading order; how many.
///
/// # Safety
/// `values` holds `cells` values of `item` bytes, `flags` `cells` bytes and `out` room for as many values as flags stand.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_selected(
    values: *const u8, item: usize, flags: *const u8, cells: usize, out: *mut u8, room: usize) -> i32 {
    unsafe fn pick<T: Copy>(values: *const u8, flags: &[u8], out: *mut u8) {
        let (values, out) = (values.cast::<T>(), out.cast::<T>());
        for (n, (at, _)) in flags.iter().enumerate().filter(|(_, &flag)| flag != 0).enumerate() { *out.add(n) = *values.add(at); }
    }
    guarded(|| {
        if cells == 0 { return OK; }
        if values.is_null() || flags.is_null() || out.is_null() { return ERR_NULL; }
        let flags = std::slice::from_raw_parts(flags, cells);
        if flags.iter().filter(|&&flag| flag != 0).count() != room { return ERR_DIMENSION; }
        match item {
            4 => pick::<u32>(values, flags, out),
            8 => pick::<u64>(values, flags, out),
            _ => return ERR_DIMENSION,
        }
        OK
    })
}

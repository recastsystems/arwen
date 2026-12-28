//! Per-cell rules of a start's surface: a terrain's slope at every face, the lapse a soil column takes from the
//! model's height, soil moisture put on its range and on its floor, an analysed snow laid over the source's, a
//! stored geometry against its replay, and longitudes on -180..180 (gpuwm/acoustic_adaptation.py,
//! gpuwm/ingest/soil.py, gpuwm/ingest/snow_analysis.py, gpuwm/native_wrf_contract.py).  Each entry gives the values
//! of the NumPy statements it replaced (tests/numpy_references.py), rounding for rounding.
use crate::parallel::run_ranges;
use crate::snow_points::{floor_mod, number, share};
use crate::soil_fields::{guarded, most, Shared};
use crate::soil_mesh::pairwise;
use crate::{ERR_DIMENSION, ERR_NULL, OK};

/// Two-point slopes of a line's cell: centred inside, one-sided at the two ends.
#[inline(always)]
fn gradient(here: impl Fn(usize) -> f64, at: usize, length: usize, step: f64) -> f64 {
    if at == 0 { (here(1) - here(0)) / step }
    else if at + 1 == length { (here(at) - here(at - 1)) / step }
    else { (here(at + 1) - here(at - 1)) / (2.0 * step) }
}

/// The slope at every face between two cells of a row (`x`: rows*(columns-1)) and of a column (`y`: (rows-1)*columns).
/// `map_u` (rows*(columns+1)) and `map_v` ((rows+1)*columns) are null or the map factors the slopes are multiplied by.
///
/// # Safety
/// The fields hold the counts named; `x` may be null for one column, `y` for one row.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_face_slopes(
    height: *const f64, rows: usize, columns: usize, dx: f64, dy: f64, map_u: *const f64, map_v: *const f64,
    x: *mut f64, y: *mut f64, workers: usize) -> i32 {
    guarded(|| {
        if height.is_null() || (columns > 1 && x.is_null()) || (rows > 1 && y.is_null()) { return ERR_NULL; }
        if rows == 0 || columns == 0 { return ERR_DIMENSION; }
        let height = Shared::of(height);
        let (map_u, map_v, x, y) = (Shared::of(map_u), Shared::of(map_v), Shared(x), Shared(y));
        let along = |j: usize, i: usize| {
            if columns > 1 { gradient(|k| height.at(j * columns + k), i, columns, dx) } else { 0.0 }
        };
        let across = |j: usize, i: usize| {
            if rows > 1 { gradient(|k| height.at(k * columns + i), j, rows, dy) } else { 0.0 }
        };
        run_ranges(rows, share(rows * columns, workers).min(rows), |start, stop| {
            for j in start..stop {
                for i in 0..columns - 1 {
                    let rise = (height.at(j * columns + i + 1) - height.at(j * columns + i)) / dx;
                    let slope = rise.hypot(0.5 * (across(j, i + 1) + across(j, i)));
                    x.put(j * (columns - 1) + i,
                          if map_u.is_null() { slope } else { slope * map_u.at(j * (columns + 1) + i + 1) });
                }
                if j + 1 == rows { continue; }
                for i in 0..columns {
                    let rise = (height.at((j + 1) * columns + i) - height.at(j * columns + i)) / dy;
                    let slope = rise.hypot(0.5 * (along(j + 1, i) + along(j, i)));
                    y.put(j * columns + i, if map_v.is_null() { slope } else { slope * map_v.at((j + 1) * columns + i) });
                }
            }
        });
        OK
    })
}

/// `rate` times the model's height above the source's, on flagged cells whose source height lies in `low..high` and no
/// more than `reach` away; zero elsewhere.
///
/// # Safety
/// Every field holds `cells` values.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_height_lapse(
    height: *const f64, source: *const f64, flag: *const u8, cells: usize, low: f64, high: f64, reach: f64, rate: f64,
    out: *mut f64, workers: usize) -> i32 {
    guarded(|| {
        if cells == 0 { return OK; }
        if height.is_null() || source.is_null() || flag.is_null() || out.is_null() { return ERR_NULL; }
        let (height, source, flag, out) = (Shared::of(height), Shared::of(source), Shared::of(flag), Shared(out));
        run_ranges(cells, share(cells, workers), |start, stop| {
            for at in start..stop {
                let (below, difference) = (source.at(at), height.at(at) - source.at(at));
                let used = flag.at(at) != 0 && below >= low && below <= high && difference.abs() <= reach;
                out.put(at, if used { rate * difference } else { 0.0 });
            }
        });
        OK
    })
}

/// Values outside 0..1 put on it.  `told` receives how many there were, how many on flagged columns (all of them
/// without `flag`), and of those how many lie outside `low..high`, the least and greatest of these, and the greatest
/// distance from 0..1.  A value that is not finite is left alone.
///
/// # Safety
/// `values` and `out` hold levels*columns f64, `flag` is null or `columns` bytes, `told` holds six f64.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_put_on_unit_range(
    values: *const f64, flag: *const u8, levels: usize, columns: usize, low: f64, high: f64, out: *mut f64,
    told: *mut f64, workers: usize) -> i32 {
    guarded(|| {
        if told.is_null() { return ERR_NULL; }
        for (k, first) in [0.0, 0.0, 0.0, f64::INFINITY, f64::NEG_INFINITY, 0.0].into_iter().enumerate() { *told.add(k) = first; }
        let cells = levels * columns;
        if cells == 0 { return OK; }
        if values.is_null() || out.is_null() { return ERR_NULL; }
        let (given, flag, out) = (Shared::of(values), Shared::of(flag), Shared(out));
        run_ranges(cells, share(cells, workers), |start, stop| {
            for at in start..stop {
                let value = given.at(at);
                out.put(at, if value.is_finite() && value < 0.0 { 0.0 } else if value.is_finite() && value > 1.0 { 1.0 } else { value });
            }
        });
        let mut sums = [0.0, 0.0, 0.0, f64::INFINITY, f64::NEG_INFINITY, 0.0f64];
        for at in 0..cells {
            let value = given.at(at);
            if !value.is_finite() || (value >= 0.0 && value <= 1.0) { continue; }
            sums[0] += 1.0;
            if !flag.is_null() && flag.at(at % columns) == 0 { continue; }
            sums[1] += 1.0;
            sums[5] = sums[5].max(-value).max(value - 1.0);
            if value < low || value > high {
                sums[2] += 1.0;
                (sums[3], sums[4]) = (sums[3].min(value), sums[4].max(value));
            }
        }
        for (k, sum) in sums.into_iter().enumerate() { *told.add(k) = sum; }
        OK
    })
}

trait Soil: Copy + Send + Sync { fn wide(self) -> f64; fn of(value: f64) -> Self; }
impl Soil for f32 { fn wide(self) -> f64 { self as f64 } fn of(value: f64) -> Self { value as f32 } }
impl Soil for f64 { fn wide(self) -> f64 { self } fn of(value: f64) -> Self { value } }

unsafe fn raise<T: Soil>(soil: Shared<T>, before: Shared<f64>, floor: Shared<f64>, own: Shared<u8>, land: Shared<u8>,
                         levels: usize, columns: usize, told: *mut f64, workers: usize) {
    let told = Shared(told);
    run_ranges(levels, share(levels * columns, workers).min(levels), |start, stop| {
        for k in start..stop {
            let mut sums = [0.0, 0.0, f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY];
            for c in 0..columns {
                let at = k * columns + c;
                if land.at(c) == 0 || !(soil.at(at).wide() < floor.at(c)) { continue; }
                sums[0] += 1.0;
                sums[1] += (own.at(c) == 0) as u8 as f64;
                let was = before.at(at);
                sums[2] = if was.is_nan() || sums[2].is_nan() { f64::NAN } else { sums[2].min(was) };
                (sums[3], sums[4]) = (sums[3].min(floor.at(c)), sums[4].max(floor.at(c)));
                soil.put(at, T::of(floor.at(c)));
            }
            for (n, sum) in sums.into_iter().enumerate() { told.put(5 * k + n, sum); }
        }
    });
}

/// Soil moisture of flagged columns raised, in place, to the floor of its soil category, or to `other` where the
/// category has none.  `table` holds the floor of categories 1..=`categories`.  `told` receives five values a level:
/// the cells raised, those of them raised to `other`, the least value `before` held there, the least and greatest floor.
///
/// # Safety
/// `soil` holds levels*columns values of `width` bytes, `before` as many f64, `category` and `land` `columns` values.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_moisture_floor(
    soil: *mut u8, width: u32, before: *const f64, category: *const f64, land: *const u8, levels: usize, columns: usize,
    table: *const f64, categories: usize, other: f64, told: *mut f64, workers: usize) -> i32 {
    guarded(|| {
        if levels * columns == 0 { return OK; }
        if [before, category, table].iter().any(|p| p.is_null()) || soil.is_null() || land.is_null() || told.is_null() {
            return ERR_NULL;
        }
        if width != 4 && width != 8 { return ERR_DIMENSION; }
        let (mut floor, mut own) = (vec![other; columns], vec![0u8; columns]);
        for c in 0..columns {
            let value = *category.add(c);
            if value.is_finite() && value == value.floor() && value >= 1.0 && value <= categories as f64 {
                let driest = *table.add(value as usize - 1);
                if driest > 0.0 { (floor[c], own[c]) = (driest, 1); }
            }
        }
        let (floor, own) = (Shared(floor.as_mut_ptr()), Shared(own.as_mut_ptr()));
        let (before, land) = (Shared::of(before), Shared::of(land));
        if width == 4 { raise(Shared(soil as *mut f32), before, floor, own, land, levels, columns, told, workers) }
        else { raise(Shared(soil as *mut f64), before, floor, own, land, levels, columns, told, workers) }
        OK
    })
}

/// The mean of the two middle values, or the middle one; NaN when a value is one.
pub(crate) fn median(values: &mut [f64]) -> f64 {
    if values.is_empty() || values.iter().any(|value| value.is_nan()) { return f64::NAN; }
    let (half, odd) = (values.len() / 2, values.len() % 2 == 1);
    let (below, middle, _) = values.select_nth_unstable_by(half, f64::total_cmp);
    if odd { *middle } else { (below.iter().copied().fold(f64::NEG_INFINITY, f64::max) + *middle) / 2.0 }
}

/// An analysis's snow water and depth made one another's: neither below zero nor missing, no depth without water, and
/// the depth of `divisor` and `factor` where the pair is denser than water.  Laid over the source's (`snow`, `snow_depth`)
/// on flagged cells into `laid`, `laid_depth`.  `told` receives the flagged cells' mean water before and after, how many
/// took the rule's depth, how many hold more than 5 cm, and the median density of these.
///
/// # Safety
/// Every field holds `cells` values and `told` five.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_analysed_snow(
    water: *const f64, depth: *const f64, covered: *const u8, snow: *const f64, snow_depth: *const f64, cells: usize,
    divisor: f64, factor: f64, new_water: *mut f64, new_depth: *mut f64, laid: *mut f64, laid_depth: *mut f64,
    told: *mut f64, workers: usize) -> i32 {
    guarded(|| {
        if [water, depth, snow, snow_depth].iter().any(|p| p.is_null()) || covered.is_null() || told.is_null()
            || [new_water, new_depth, laid, laid_depth].iter().any(|p| p.is_null()) { return ERR_NULL; }
        let given = [water, depth, snow, snow_depth].map(|p| Shared::of(p));
        let out = [new_water, new_depth, laid, laid_depth].map(Shared);
        let covered = Shared::of(covered);
        let mut thin = vec![0u8; cells];
        let mark = Shared(thin.as_mut_ptr());
        run_ranges(cells, share(cells, workers), |start, stop| {
            for at in start..stop {
                let [water, depth, snow, snow_depth] = given.map(|field| field.at(at));
                let now = most(number(water), 0.0);
                let mut deep = if now > 0.0 { most(number(depth), 0.0) } else { 0.0 };
                let dense = now > 0.0 && deep * 1000.0 < now;
                if dense { deep = now / divisor * factor; }
                mark.put(at, dense as u8);
                let on = covered.at(at) != 0;
                for (field, value) in out.iter().zip([now, deep, if on { now } else { snow }, if on { deep } else { snow_depth }]) {
                    field.put(at, value);
                }
            }
        });
        let on: Vec<usize> = (0..cells).filter(|&at| covered.at(at) != 0).collect();
        let mean = |field: Shared<f64>| {
            pairwise(&on.iter().map(|&at| field.at(at)).collect::<Vec<f64>>()) / on.len() as f64
        };
        *told = mean(given[2]);
        *told.add(1) = mean(out[0]);
        *told.add(2) = on.iter().filter(|&&at| thin[at] != 0).count() as f64;
        let mut density: Vec<f64> = on.iter().filter(|&&at| out[1].at(at) > 0.05).map(|&at| out[0].at(at) / out[1].at(at)).collect();
        *told.add(3) = density.len() as f64;
        *told.add(4) = median(&mut density);
        OK
    })
}

/// A stored field against its replay within `units` times the spacing of numbers at the greater of the two, or at 1
/// when `at_one` is set and they are smaller.  `told` receives 1 when every cell is, 1 when every cell of the replay's
/// negative is, the greatest difference and the number of cells that differ.
///
/// # Safety
/// Both fields hold `cells` values and `told` four.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_replay_within(stored: *const f64, replay: *const f64, cells: usize, units: f64,
                                             at_one: u32, told: *mut f64) -> i32 {
    guarded(|| {
        if told.is_null() || (cells > 0 && (stored.is_null() || replay.is_null())) { return ERR_NULL; }
        let (stored, replay) = (Shared::of(stored), Shared::of(replay));
        let (mut same, mut turned, mut greatest, mut differ) = (true, true, f64::NEG_INFINITY, 0usize);
        for at in 0..cells {
            let (a, b) = (stored.at(at), replay.at(at));
            let mut scale = most(a.abs(), b.abs());
            if at_one != 0 { scale = most(1.0, scale); }
            let bound = units * if scale.is_finite() { f64::from_bits(scale.to_bits() + 1) - scale } else { f64::NAN };
            let apart = (a - b).abs();
            same &= apart <= bound;
            turned &= (a + b).abs() <= bound;
            greatest = most(greatest, apart);
            differ += (apart != 0.0) as usize;
        }
        for (k, value) in [same as u8 as f64, turned as u8 as f64, greatest, differ as f64].into_iter().enumerate() { *told.add(k) = value; }
        OK
    })
}

/// Bit 0 set when every level of a volume lies below the one before it, bit 1 when every level lies above.
///
/// # Safety
/// `volume` holds levels*columns values and `order` one byte.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_level_order_f32(volume: *const f32, levels: usize, columns: usize, order: *mut u8,
                                               workers: usize) -> i32 {
    guarded(|| {
        if order.is_null() || (levels * columns > 0 && volume.is_null()) { return ERR_NULL; }
        let steps = levels.saturating_sub(1) * columns;
        let mut found = vec![3u8; steps.div_ceil(65536)];
        let (volume, place) = (Shared::of(volume), Shared(found.as_mut_ptr()));
        run_ranges(found.len(), share(steps, workers).min(found.len().max(1)), |start, stop| {
            for part in start..stop {
                let (mut down, mut up) = (true, true);
                for at in part * 65536..((part + 1) * 65536).min(steps) {
                    down &= volume.at(at) > volume.at(at + columns);
                    up &= volume.at(at) < volume.at(at + columns);
                }
                place.put(part, down as u8 | (up as u8) << 1);
            }
        });
        *order = found.iter().fold(3, |all, part| all & part);
        OK
    })
}

/// Longitudes on -180..180.
///
/// # Safety
/// Both fields hold `cells` values.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_wrap_longitude(longitude: *const f64, cells: usize, out: *mut f64, workers: usize) -> i32 {
    guarded(|| {
        if cells == 0 { return OK; }
        if longitude.is_null() || out.is_null() { return ERR_NULL; }
        let (longitude, out) = (Shared::of(longitude), Shared(out));
        run_ranges(cells, share(cells, workers), |start, stop| {
            for at in start..stop { out.put(at, floor_mod(longitude.at(at) + 180.0, 360.0) - 180.0); }
        });
        OK
    })
}

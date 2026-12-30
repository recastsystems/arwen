//! An analysed snow raster's pixels under a target grid, and the snow carried from its hour to the start
//! (gpuwm/ingest/snow_analysis.py); a column field added to a volume; columns whose values leave a band
//! (gpuwm/ingest/soil.py).  Each entry gives the values of the NumPy statements it replaced
//! (tests/numpy_references.py), rounding for rounding.
use crate::parallel::run_ranges;
use crate::soil_fields::{guarded, least, most, Shared};
use crate::soil_mesh::pairwise;
use crate::{ERR_DIMENSION, ERR_NULL, OK};

const RADIANS: f64 = std::f64::consts::PI / 180.0;

pub(crate) fn share(length: usize, workers: usize) -> usize { workers.max(1).min(length.div_ceil(8192)) }

/// The median distance in metres between neighbours of a row of a target grid.
///
/// # Safety
/// `latitude` and `longitude` hold rows*columns values, `out` one.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_cell_spacing(latitude: *const f64, longitude: *const f64, rows: usize, columns: usize,
                                            out: *mut f64, workers: usize) -> i32 {
    guarded(|| {
        if latitude.is_null() || longitude.is_null() || out.is_null() { return ERR_NULL; }
        if rows == 0 || columns < 2 { return ERR_DIMENSION; }
        let mut far = vec![0.0f64; rows * (columns - 1)];
        let (latitude, longitude, place) = (Shared::of(latitude), Shared::of(longitude), Shared(far.as_mut_ptr()));
        run_ranges(far.len(), share(far.len(), workers), |start, stop| {
            for at in start..stop {
                let here = at / (columns - 1) * columns + at % (columns - 1);
                let (p1, p2) = (latitude.at(here) * RADIANS, latitude.at(here + 1) * RADIANS);
                let along = (longitude.at(here + 1) - longitude.at(here)) * RADIANS;
                let cosine = p1.sin() * p2.sin() + p1.cos() * p2.cos() * along.cos();
                place.put(at, 6371000.0 * least(most(cosine, -1.0), 1.0).acos());
            }
        });
        *out = crate::surface_rules::median(&mut far);
        OK
    })
}

/// The size class of every cell, the nearest power of `ratio` to its spacing (metres, at least one), and for each class
/// met, in rising order, its number and the median spacing of its cells.  `classes` counts them all, `least_of` and
/// `middle_of` hold the first `room`.
///
/// # Safety
/// `spacing` and `class` hold `cells` values, `least_of` and `middle_of` `room`, `classes` one.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_size_classes(spacing: *const f64, cells: usize, ratio: f64, class: *mut i64, room: usize,
                                            least_of: *mut i64, middle_of: *mut f64, classes: *mut u64, workers: usize) -> i32 {
    guarded(|| {
        if classes.is_null() { return ERR_NULL; }
        *classes = 0;
        if cells == 0 { return OK; }
        if spacing.is_null() || class.is_null() || least_of.is_null() || middle_of.is_null() { return ERR_NULL; }
        let (step, given, place) = (ratio.ln(), Shared::of(spacing), Shared(class));
        run_ranges(cells, share(cells, workers), |start, stop| {
            for at in start..stop { place.put(at, (most(given.at(at), 1.0).ln() / step).round_ties_even() as i64); }
        });
        let mut held = std::collections::BTreeMap::<i64, Vec<f64>>::new();
        for at in 0..cells { held.entry(*class.add(at)).or_default().push(*spacing.add(at)); }
        for (at, (one, values)) in held.iter_mut().enumerate().take(room) {
            *least_of.add(at) = *one;
            *middle_of.add(at) = crate::surface_rules::median(values);
        }
        *classes = held.len() as u64;
        OK
    })
}

/// The pixel of a regular latitude-longitude raster nearest each target cell, and how many pixels the cell reaches to
/// each side along a row.  `raster` is its first longitude and latitude and its steps.
///
/// # Safety
/// The five fields hold `cells` values each and `raster` four.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_footprint_cells(
    latitude: *const f64, longitude: *const f64, cells: usize, raster: *const f64, spacing: f64, column: *mut i64,
    row: *mut i64, across: *mut i64, workers: usize) -> i32 {
    guarded(|| {
        if cells == 0 { return OK; }
        if latitude.is_null() || longitude.is_null() || raster.is_null() || column.is_null() || row.is_null()
            || across.is_null() { return ERR_NULL; }
        let [x0, y0, rx, ry]: [f64; 4] = std::array::from_fn(|k| *raster.add(k));
        let (latitude, longitude) = (Shared::of(latitude), Shared::of(longitude));
        let (column, row, across) = (Shared(column), Shared(row), Shared(across));
        run_ranges(cells, share(cells, workers), |start, stop| {
            for at in start..stop {
                let lat = latitude.at(at);
                let lon = floor_mod(longitude.at(at) + 180.0, 360.0) - 180.0;
                column.put(at, ((lon - x0) / rx).round_ties_even() as i64);
                row.put(at, ((y0 - lat) / ry).round_ties_even() as i64);
                let pixel = rx * RADIANS * 6371000.0 * most((lat * RADIANS).cos(), 0.05);
                across.put(at, (spacing / (2.0 * pixel)).floor() as i64);
            }
        });
        OK
    })
}

/// NumPy's remainder: the divisor's sign, and a zero with it.
pub(crate) fn floor_mod(a: f64, b: f64) -> f64 {
    let rest = a % b;
    if rest != 0.0 { if (b < 0.0) != (rest < 0.0) { rest + b } else { rest } } else { 0.0f64.copysign(b) }
}

pub(crate) fn number(value: f64) -> f64 {
    if value.is_nan() { 0.0 } else if value == f64::INFINITY { f64::MAX } else if value == f64::NEG_INFINITY { f64::MIN }
    else { value }
}

/// The snow of an analysis carried on: what melted taken off, what fell laid on, the depth kept between two densities.
/// `rules` is the light density, the heavy one, and the divisor and factor of the depth a bare amount is given.
/// `told` receives the cells with an analysis, those melting, melted bare and with new snow, and the sums of what
/// melted and of what fell.
///
/// # Safety
/// Every field holds `cells` values, `rules` four and `told` six; the two results overlap nothing.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_snow_carry(
    water: *const f64, depth: *const f64, melt: *const f64, fresh: *const f64, fresh_depth: *const f64,
    found: *const u8, cells: usize, rules: *const f64, new_water: *mut f64, new_depth: *mut f64, told: *mut f64,
    workers: usize) -> i32 {
    guarded(|| {
        if [water, depth, melt, fresh, fresh_depth, rules].iter().any(|p| p.is_null()) || found.is_null()
            || new_water.is_null() || new_depth.is_null() || told.is_null() { return ERR_NULL; }
        let [light, heavy, divisor, factor]: [f64; 4] = std::array::from_fn(|k| *rules.add(k));
        let given = [water, depth, melt, fresh, fresh_depth].map(|p| Shared::of(p));
        let (found, out_water, out_depth) = (Shared::of(found), Shared(new_water), Shared(new_depth));
        let (mut lost, mut fell, mut marks) = (vec![0.0f64; cells], vec![0.0f64; cells], vec![0u8; cells]);
        let (lost_at, fell_at, mark) = (Shared(lost.as_mut_ptr()), Shared(fell.as_mut_ptr()), Shared(marks.as_mut_ptr()));
        run_ranges(cells, share(cells, workers), |start, stop| {
            for at in start..stop {
                let [water, depth, mut melt, mut fresh, mut fresh_depth] = given.map(|field| field.at(at));
                if found.at(at) == 0 { (melt, fresh, fresh_depth) = (0.0, 0.0, 0.0); }
                let (old, old_depth) = (most(number(water), 0.0), most(number(depth), 0.0));
                let left = most(old - melt, 0.0);
                let now = left + fresh;
                let mut deep = old_depth * left / (if old > 0.0 { old } else { 1.0 }) + fresh_depth;
                deep = if deep > 0.0 { least(most(deep, now / heavy), now / light) } else { now / divisor * factor };
                let held = water.is_finite();
                let changed = held && now != old;
                out_water.put(at, if changed { now } else { water });
                out_depth.put(at, if changed { deep } else { depth });
                lost_at.put(at, old - left);
                fell_at.put(at, if held { fresh } else { 0.0 });
                mark.put(at, held as u8 | ((changed && left < old) as u8) << 1
                    | ((changed && old > 0.0 && now <= 0.0) as u8) << 2 | ((changed && fresh > 0.0) as u8) << 3);
            }
        });
        for bit in 0..4 { *told.add(bit) = marks.iter().filter(|&&m| m >> bit & 1 != 0).count() as f64; }
        *told.add(4) = pairwise(&lost);
        *told.add(5) = pairwise(&fell);
        OK
    })
}

unsafe fn field_at(field: Shared<u8>, width: u32, at: usize) -> f64 {
    if width == 4 { *(field.0 as *const f32).add(at) as f64 } else { *(field.0 as *const f64).add(at) }
}

/// A f64 column field added to every level of a f32 or f64 volume.
///
/// # Safety
/// `volume` holds levels*columns values of `width` bytes, `column` `columns`, `out` levels*columns f64.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_add_column(volume: *const u8, width: u32, column: *const f64, levels: usize,
                                          columns: usize, out: *mut f64, workers: usize) -> i32 {
    guarded(|| {
        if levels * columns == 0 { return OK; }
        if volume.is_null() || column.is_null() || out.is_null() { return ERR_NULL; }
        if width != 4 && width != 8 { return ERR_DIMENSION; }
        let (volume, column, out) = (Shared::of(volume), Shared::of(column), Shared(out));
        run_ranges(levels * columns, share(levels * columns, workers), |start, stop| {
            for at in start..stop { out.put(at, field_at(volume, width, at) + column.at(at % columns)); }
        });
        OK
    })
}

/// What a column of a volume holds: bit 0 set when a value is not finite, bit 1 when a finite one lies outside
/// `low..high`.
///
/// # Safety
/// `volume` holds levels*columns values of `width` bytes and `out` `columns` bytes.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_column_band(volume: *const u8, width: u32, levels: usize, columns: usize, low: f64,
                                           high: f64, out: *mut u8, workers: usize) -> i32 {
    guarded(|| {
        if columns == 0 { return OK; }
        if (volume.is_null() && levels > 0) || out.is_null() { return ERR_NULL; }
        if width != 4 && width != 8 { return ERR_DIMENSION; }
        let (volume, out) = (Shared::of(volume), Shared(out));
        run_ranges(columns, share(levels * columns, workers), |start, stop| {
            for c in start..stop { out.put(c, 0); }
            for k in 0..levels {
                for c in start..stop {
                    let value = field_at(volume, width, k * columns + c);
                    let bits = !value.is_finite() as u8 | ((value.is_finite() && (value < low || value > high)) as u8) << 1;
                    if bits != 0 { out.put(c, out.at(c) | bits); }
                }
            }
        });
        OK
    })
}

/// `values - shift` rounded to 1/`parts`, halves to even.
///
/// # Safety
/// Both fields hold `points` values.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_rounded(values: *const f64, points: usize, shift: f64, parts: f64, out: *mut f64,
                                       workers: usize) -> i32 {
    guarded(|| {
        if points == 0 { return OK; }
        if values.is_null() || out.is_null() { return ERR_NULL; }
        let (values, out) = (Shared::of(values), Shared(out));
        run_ranges(points, share(points, workers), |start, stop| {
            for at in start..stop { out.put(at, ((values.at(at) - shift) * parts).round_ties_even() / parts); }
        });
        OK
    })
}

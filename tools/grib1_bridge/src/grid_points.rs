//! Where a target's points lie in a source's window, and plain moves of blocks of values (gpuwm/ingest/hrrr.py,
//! wif_climatology.py, snow_analysis.py).  Each entry gives the values of the NumPy statements it replaced
//! (tests/numpy_references.py), rounding for rounding; sine and cosine are the C library's, as NumPy's are.
use crate::parallel::run_ranges;
use crate::soil_fields::{guarded, Shared};
use crate::{ERR_DIMENSION, ERR_NONFINITE, ERR_NULL, OK};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

const LEAST: usize = 1 << 15; // values a worker is started for

fn share(length: usize, workers: usize) -> usize { workers.max(1).min(length.div_ceil(LEAST)) }

/// `count` blocks of `bytes` bytes, one after the other in `out`.
///
/// # Safety
/// `parts` holds `count` addresses of `bytes` readable bytes; `out` holds all of them and overlaps none.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_stack(parts: *const *const u8, count: usize, bytes: usize, out: *mut u8,
                                     workers: usize) -> i32 {
    guarded(|| {
        if count == 0 || bytes == 0 { return OK; }
        if parts.is_null() || out.is_null() { return ERR_NULL; }
        let from: Vec<Shared<u8>> = (0..count).map(|k| Shared::of(*parts.add(k))).collect();
        if from.iter().any(|part| part.is_null()) { return ERR_NULL; }
        let out = Shared(out);
        run_ranges(count, workers.max(1).min((count * bytes).div_ceil(LEAST * 8)), |start, stop| {
            for k in start..stop {
                let out = out;
                std::ptr::copy_nonoverlapping(from[k].0 as *const u8, out.0.add(k * bytes), bytes);
            }
        });
        OK
    })
}

unsafe fn choose<T: Copy + Send + Sync>(flag: *const u8, first: (*const u8, usize, usize),
                                        second: (*const u8, usize, usize), levels: usize, columns: usize, out: *mut u8,
                                        workers: usize) {
    let (flag, a, b, out) = (Shared::of(flag), Shared::of(first.0 as *const T), Shared::of(second.0 as *const T),
                             Shared(out as *mut T));
    run_ranges(levels * columns, share(levels * columns, workers), |start, stop| {
        for at in start..stop {
            let (k, c) = (at / columns, at % columns);
            let value = if flag.at(c) != 0 { a.at(k * first.1 + c * first.2) } else { b.at(k * second.1 + c * second.2) };
            out.put(at, value);
        }
    });
}

/// One value where a cell is flagged and another where it is not, for every level.  Each operand is a block with the
/// step between its levels and between its columns, 0 where one value serves them all.
///
/// # Safety
/// `flag` holds `columns` bytes, `out` levels*columns values of `width` bytes, and each operand what its steps reach.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_choose(
    flag: *const u8, first: *const u8, first_level: usize, first_column: usize, second: *const u8, second_level: usize,
    second_column: usize, width: u32, levels: usize, columns: usize, out: *mut u8, workers: usize) -> i32 {
    guarded(|| {
        if levels * columns == 0 { return OK; }
        if flag.is_null() || first.is_null() || second.is_null() || out.is_null() { return ERR_NULL; }
        let (a, b) = ((first, first_level, first_column), (second, second_level, second_column));
        match width {
            1 => choose::<u8>(flag, a, b, levels, columns, out, workers),
            4 => choose::<u32>(flag, a, b, levels, columns, out, workers),
            8 => choose::<u64>(flag, a, b, levels, columns, out, workers),
            _ => return ERR_DIMENSION,
        }
        OK
    })
}

/// `bits` flags from a block packed eight to a byte, the first in the lowest bit; code 3 when a bit past them is set.
///
/// # Safety
/// `packed` holds ceil(bits/8) bytes and `out` `bits` bytes.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_unpack_bits(packed: *const u8, bits: usize, out: *mut u8, workers: usize) -> i32 {
    guarded(|| {
        if bits == 0 { return OK; }
        if packed.is_null() || out.is_null() { return ERR_NULL; }
        let (packed, out) = (Shared::of(packed), Shared(out));
        run_ranges(bits, share(bits, workers), |start, stop| {
            for at in start..stop { out.put(at, packed.at(at / 8) >> (at % 8) & 1); }
        });
        if bits % 8 != 0 && packed.at(bits / 8) >> (bits % 8) != 0 { return ERR_NONFINITE; }
        OK
    })
}

/// Flags packed eight to a byte, the first in the lowest bit.
///
/// # Safety
/// `flags` holds `bits` bytes and `packed` ceil(bits/8).
#[no_mangle]
pub unsafe extern "C" fn gpuwm_pack_bits(flags: *const u8, bits: usize, packed: *mut u8, workers: usize) -> i32 {
    guarded(|| {
        if bits == 0 { return OK; }
        if packed.is_null() || flags.is_null() { return ERR_NULL; }
        let (flags, packed) = (Shared::of(flags), Shared(packed));
        run_ranges(bits.div_ceil(8), share(bits, workers), |start, stop| for byte in start..stop {
            packed.put(byte, (8 * byte..bits.min(8 * byte + 8)).fold(0, |held, at| held | u8::from(flags.at(at) != 0) << (at % 8)));
        });
        OK
    })
}

unsafe fn take<T: Copy + Send + Sync>(field: *const u8, levels: usize, rows: usize, columns: usize, y: Shared<i32>,
                                      x: Shared<i32>, points: usize, out: *mut u8, workers: usize) -> i32 {
    let (field, out, outside) = (Shared::of(field as *const T), Shared(out as *mut T), AtomicBool::new(false));
    run_ranges(points, share(points * levels, workers), |start, stop| {
        for at in start..stop {
            let (j, i) = (y.at(at), x.at(at));
            if j < 0 || i < 0 || j as usize >= rows || i as usize >= columns {
                outside.store(true, Ordering::Relaxed);
                return;
            }
            let cell = j as usize * columns + i as usize;
            for k in 0..levels { out.put(k * points + at, field.at(k * rows * columns + cell)); }
        }
    });
    if outside.load(Ordering::Relaxed) { ERR_DIMENSION } else { OK }
}

/// A field's values at whole cells, for every level.
///
/// # Safety
/// `field` holds levels*rows*columns values of `width` bytes, `y` and `x` `points` indices, `out` levels*points values.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_take_points(
    field: *const u8, width: u32, levels: usize, rows: usize, columns: usize, y: *const i32, x: *const i32,
    points: usize, out: *mut u8, workers: usize) -> i32 {
    guarded(|| {
        if levels * points == 0 { return OK; }
        if field.is_null() || y.is_null() || x.is_null() || out.is_null() { return ERR_NULL; }
        let (y, x) = (Shared::of(y), Shared::of(x));
        match width {
            1 => take::<u8>(field, levels, rows, columns, y, x, points, out, workers),
            4 => take::<u32>(field, levels, rows, columns, y, x, points, out, workers),
            8 => take::<u64>(field, levels, rows, columns, y, x, points, out, workers),
            _ => ERR_DIMENSION,
        }
    })
}

/// The one-based positions of a window's cells: `x_first + i` and `y_first + j`, each `rows` by `columns`.
///
/// # Safety
/// `x` and `y` hold rows*columns values each.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_mesh(x_first: f64, y_first: f64, rows: usize, columns: usize, x: *mut f64, y: *mut f64,
                                    workers: usize) -> i32 {
    guarded(|| {
        if rows * columns == 0 { return OK; }
        if x.is_null() || y.is_null() { return ERR_NULL; }
        let (x, y) = (Shared(x), Shared(y));
        run_ranges(rows * columns, share(rows * columns, workers), |start, stop| {
            for at in start..stop {
                x.put(at, (at % columns) as f64 + x_first);
                y.put(at, (at / columns) as f64 + y_first);
            }
        });
        OK
    })
}

/// The sine and cosine of the angle between a grid's north and true north: `factor` times the longitude west of
/// `standard`, wrapped at half a turn.
///
/// # Safety
/// The three fields hold `points` values each.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_wind_angle(longitude: *const f64, points: usize, standard: f64, factor: f64,
                                          sine: *mut f64, cosine: *mut f64, workers: usize) -> i32 {
    guarded(|| {
        if points == 0 { return OK; }
        if longitude.is_null() || sine.is_null() || cosine.is_null() { return ERR_NULL; }
        let (longitude, sine, cosine) = (Shared::of(longitude), Shared(sine), Shared(cosine));
        run_ranges(points, workers.max(1).min(points.div_ceil(4096)), |start, stop| {
            for at in start..stop {
                let mut west = standard - longitude.at(at);
                if west > 180.0 { west -= 360.0; }
                if west < -180.0 { west += 360.0; }
                let angle = factor * west;
                sine.put(at, angle.sin());
                cosine.put(at, angle.cos());
            }
        });
        OK
    })
}

/// Every point put on its own place of a lattice: `x_first + i` and `y_first + j`, kept inside `x_last` and `y_last`.
/// `distance` is the farthest any point lay from its place before; NaN when one had no place.
///
/// # Safety
/// `x` and `y` hold rows*columns values each and are written in place.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_snap_lattice(x: *mut f64, y: *mut f64, rows: usize, columns: usize, shift: *const f64,
                                            origin: *const f64, x_last: f64, y_last: f64, distance: *mut f64,
                                            workers: usize) -> i32 {
    guarded(|| {
        if x.is_null() || y.is_null() || shift.is_null() || origin.is_null() || distance.is_null() { return ERR_NULL; }
        if rows * columns == 0 { return ERR_DIMENSION; }
        let (x, y, farthest) = (Shared(x), Shared(y), Mutex::new(0.0f64));
        let (shift_x, shift_y, first_x, first_y) = (*shift, *shift.add(1), *origin, *origin.add(1));
        run_ranges(rows * columns, share(rows * columns, workers), |start, stop| {
            let mut most = 0.0f64;
            for at in start..stop {
                let place_x = (at % columns) as f64 + shift_x + first_x;
                let place_y = (at / columns) as f64 + shift_y + first_y;
                for far in [(place_x - x.at(at)).abs(), (place_y - y.at(at)).abs()] {
                    if far > most || far.is_nan() { most = far; }
                    if most.is_nan() { break; }
                }
                x.put(at, place_x.max(0.0).min(x_last));
                y.put(at, place_y.max(0.0).min(y_last));
            }
            let mut farthest = farthest.lock().unwrap();
            if most > *farthest || most.is_nan() { *farthest = most; }
        });
        *distance = farthest.into_inner().unwrap();
        OK
    })
}

/// Zero-based positions `x`, `y` in a source grid, as cells of its window that starts at `i_start`, `j_start`.
/// `cells` receives the window's cell in x and in y and the nearest cell in x and in y, one block after the other;
/// `reach` the least and greatest cell in x, then in y; `x` and `y` become positions in the window.  With `whole`, a
/// point on the window's last cell is counted from the cell before it.
///
/// # Safety
/// `x` and `y` hold `points` values, `cells` 4*points and `reach` 4.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_window_cells(
    x: *mut f64, y: *mut f64, points: usize, i_start: i64, j_start: i64, columns: i64, rows: i64, whole: u32,
    cells: *mut i64, reach: *mut i64, workers: usize) -> i32 {
    guarded(|| {
        if points == 0 { return ERR_DIMENSION; }
        if x.is_null() || y.is_null() || cells.is_null() || reach.is_null() { return ERR_NULL; }
        let (x, y, cells) = (Shared(x), Shared(y), Shared(cells));
        let (total, lost) = (Mutex::new([i64::MAX, i64::MIN, i64::MAX, i64::MIN]), AtomicBool::new(false));
        run_ranges(points, share(points, workers), |start, stop| {
            let mut mine = [i64::MAX, i64::MIN, i64::MAX, i64::MIN];
            for at in start..stop {
                let (here_x, here_y) = (x.at(at), y.at(at));
                if !(here_x.abs() < 1e15 && here_y.abs() < 1e15) {
                    lost.store(true, Ordering::Relaxed);
                    return;
                }
                let (mut ix, mut iy) = (here_x.floor() as i64 - i_start, here_y.floor() as i64 - j_start);
                mine = [mine[0].min(ix), mine[1].max(ix), mine[2].min(iy), mine[3].max(iy)];
                if whole != 0 {
                    ix -= (ix >= columns - 1) as i64;
                    iy -= (iy >= rows - 1) as i64;
                }
                cells.put(at, ix);
                cells.put(points + at, iy);
                cells.put(2 * points + at, (here_x + 0.5).floor() as i64 - i_start);
                cells.put(3 * points + at, (here_y + 0.5).floor() as i64 - j_start);
                x.put(at, here_x - i_start as f64);
                y.put(at, here_y - j_start as f64);
            }
            let mut total = total.lock().unwrap();
            *total = [total[0].min(mine[0]), total[1].max(mine[1]), total[2].min(mine[2]), total[3].max(mine[3])];
        });
        if lost.load(Ordering::Relaxed) { return ERR_NONFINITE; }
        std::ptr::copy_nonoverlapping(total.into_inner().unwrap().as_ptr(), reach, 4);
        OK
    })
}

/// The fraction of a cell a position lies past `cell`, with the window's start put back first, in f32.
///
/// # Safety
/// The three fields hold `points` values each.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_cell_fraction(position: *const f64, cell: *const i64, start: i64, points: usize,
                                             out: *mut f32, workers: usize) -> i32 {
    guarded(|| {
        if points == 0 { return OK; }
        if position.is_null() || cell.is_null() || out.is_null() { return ERR_NULL; }
        let (position, cell, out) = (Shared::of(position), Shared::of(cell), Shared(out));
        run_ranges(points, share(points, workers), |from, to| {
            for at in from..to {
                out.put(at, ((position.at(at) + start as f64) - (cell.at(at) + start) as f64) as f32);
            }
        });
        OK
    })
}

/// i64 cells as i32.  Code 3 when one does not fit.
///
/// # Safety
/// Both fields hold `points` values.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_narrow_cells(cells: *const i64, points: usize, out: *mut i32, workers: usize) -> i32 {
    guarded(|| {
        if points == 0 { return OK; }
        if cells.is_null() || out.is_null() { return ERR_NULL; }
        let (cells, out, wide) = (Shared::of(cells), Shared(out), AtomicBool::new(false));
        run_ranges(points, share(points, workers), |start, stop| {
            for at in start..stop {
                match i32::try_from(cells.at(at)) {
                    Ok(value) => out.put(at, value),
                    Err(_) => { wide.store(true, Ordering::Relaxed); return; }
                }
            }
        });
        if wide.load(Ordering::Relaxed) { ERR_NONFINITE } else { OK }
    })
}

/// Points whose four-point stencil (one cell before to two after) leaves a window; `count` says how many.
///
/// # Safety
/// `ix`, `iy` and `out` hold `points` values.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_stencil_leaves(ix: *const i64, iy: *const i64, points: usize, columns: i64, rows: i64,
                                              out: *mut u8, count: *mut u64, workers: usize) -> i32 {
    guarded(|| {
        if count.is_null() { return ERR_NULL; }
        *count = 0;
        if points == 0 { return OK; }
        if ix.is_null() || iy.is_null() || out.is_null() { return ERR_NULL; }
        let (ix, iy, out, total) = (Shared::of(ix), Shared::of(iy), Shared(out), Mutex::new(0u64));
        run_ranges(points, share(points, workers), |start, stop| {
            let mut mine = 0;
            for at in start..stop {
                let (i, j) = (ix.at(at), iy.at(at));
                let leaves = i - 1 < 0 || i + 2 > columns - 1 || j - 1 < 0 || j + 2 > rows - 1;
                out.put(at, leaves as u8);
                mine += leaves as u64;
            }
            *total.lock().unwrap() += mine;
        });
        *count = total.into_inner().unwrap();
        OK
    })
}

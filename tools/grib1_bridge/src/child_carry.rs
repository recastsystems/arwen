//! A following child's fields carried onto its next place (gpuwm/offline_child_carry.py): which cells are new ground,
//! the nearest old column of each, and the words both places share.  Each entry gives the values of the NumPy statements
//! it replaced (tests/numpy_references.py).
use crate::parallel::run_ranges;
use crate::snow_points::share;
use crate::soil_fields::{guarded, Shared};
use crate::{ERR_DIMENSION, ERR_NONFINITE as REFUSED, ERR_NULL, OK};
use std::sync::atomic::{AtomicU64, Ordering};

/// Where one place's window lies in the other's, an axis: first cell in the new, first in the old, how many.
#[derive(Clone, Copy)]
struct Window { to: usize, from: usize, count: usize }

impl Window {
    /// # Safety
    /// `three` holds three values.
    unsafe fn read(three: *const usize, length: usize) -> Option<Self> {
        let window = Window { to: *three, from: *three.add(1), count: *three.add(2) };
        (window.to + window.count <= length && window.from + window.count <= length).then_some(window)
    }
    fn holds(self, at: usize) -> bool { at >= self.to && at < self.to + self.count }
}

/// The cells of the new place that hold no word of the old one: those outside the window both share, and the `ring`
/// outermost cells of the old place, which its physics never stepped.
///
/// # Safety
/// `windows` holds six values (rows, then columns; a count of 0 where nothing is shared), `mask` ny * nx.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_carry_strip(ny: usize, nx: usize, shift_j: i64, shift_i: i64, ring: usize,
                                           windows: *const usize, mask: *mut u8, workers: usize) -> i32 {
    guarded(|| {
        if windows.is_null() || mask.is_null() { return ERR_NULL; }
        let (Some(rows), Some(columns)) = (Window::read(windows, ny), Window::read(windows.add(3), nx)) else { return ERR_DIMENSION; };
        let mask = Shared(mask);
        let on_ring = |at: i64, length: usize| at < ring as i64 || at >= length as i64 - ring as i64;
        run_ranges(ny, share(ny * nx, workers), |start, stop| for j in start..stop {
            let old_j = j as i64 + shift_j;
            for i in 0..nx {
                let old_i = i as i64 + shift_i;
                let inside = old_j >= 0 && old_j < ny as i64 && old_i >= 0 && old_i < nx as i64;
                mask.put(j * nx + i, u8::from(!(rows.holds(j) && columns.holds(i))
                                              || ring > 0 && inside && (on_ring(old_j, ny) || on_ring(old_i, nx))));
            }
        });
        OK
    })
}

/// The nearest cell of a row's donors for each of its cells, the left one of two as near; -1 in a row without a donor.
fn along_rows(donor: &[bool], nx: usize, workers: usize) -> Vec<i64> {
    let mut nearest = vec![-1i64; donor.len()];
    let place = Shared(nearest.as_mut_ptr());
    run_ranges(donor.len() / nx, share(donor.len(), workers), |start, stop| for j in start..stop {
        let row = &donor[j * nx..(j + 1) * nx];
        let mut last = None;
        for i in 0..nx {
            if row[i] { last = Some(i); }
            if let Some(left) = last { place.put(j * nx + i, left as i64); }
        }
        last = None;
        for i in (0..nx).rev() {
            if row[i] { last = Some(i); }
            if let Some(right) = last {
                let left = place.at(j * nx + i);
                if left < 0 || (right - i) < i - left as usize { place.put(j * nx + i, right as i64); }
            }
        }
    });
    nearest
}

/// For every cell the flat place of the old column it takes: its own where `inside`, else the nearest one inside of the
/// same surface (`land` or not), the first in row order of several as near.  A surface without a column inside takes the
/// nearest of any.  Refused when no cell is inside.
///
/// # Safety
/// Every field holds ny * nx values.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_carry_donors(inside: *const u8, land: *const u8, ny: usize, nx: usize, donors: *mut i64,
                                            workers: usize) -> i32 {
    guarded(|| {
        if inside.is_null() || land.is_null() || donors.is_null() { return ERR_NULL; }
        let cells = ny * nx;
        if cells == 0 { return ERR_DIMENSION; }
        let (inside, land) = (std::slice::from_raw_parts(inside, cells), std::slice::from_raw_parts(land, cells));
        if inside.iter().all(|&flag| flag == 0) { return REFUSED; }
        let out = Shared(donors);
        for at in 0..cells { out.put(at, at as i64); }
        for surface in [true, false] {
            let wanted = |at: usize| inside[at] == 0 && (land[at] != 0) == surface;
            if !(0..cells).any(wanted) { continue; }
            let mut donor: Vec<bool> = (0..cells).map(|at| inside[at] != 0 && (land[at] != 0) == surface).collect();
            if !donor.contains(&true) { donor = inside.iter().map(|&flag| flag != 0).collect(); }
            let nearest = along_rows(&donor, nx, workers);
            run_ranges(ny, share(cells, workers), |start, stop| for j in start..stop {
                for i in (0..nx).filter(|&i| wanted(j * nx + i)) {
                    // (square of the distance, flat place): the least pair is the first of the nearest.
                    let mut best = (i64::MAX, i64::MAX);
                    for away in 0..ny {
                        let apart = (away * away) as i64;
                        if apart > best.0 { break; }
                        for row in [j.checked_sub(away), (away > 0).then_some(j + away).filter(|&row| row < ny)].into_iter().flatten() {
                            let column = nearest[row * nx + i];
                            if column >= 0 {
                                let along = column - i as i64;
                                best = best.min((apart + along * along, (row * nx) as i64 + column));
                            }
                        }
                    }
                    out.put(j * nx + i, best.1);
                }
            });
        }
        OK
    })
}

/// The flat place in the old field of every cell of the new one.  With `donors` (given on this very grid) a cell takes
/// its donor's place moved by the shift; without, its own.  Both stay `ring` cells (with donors none) inside the old
/// field.  A window with a count lies over that word for word.
///
/// # Safety
/// `donors` is null or holds ny * nx values, `windows` six, `places` ny * nx.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_carry_places(donors: *const i64, ny: usize, nx: usize, shift_j: i64, shift_i: i64, ring: usize,
                                            windows: *const usize, places: *mut i64, workers: usize) -> i32 {
    guarded(|| {
        if windows.is_null() || places.is_null() { return ERR_NULL; }
        if ny * nx == 0 { return ERR_DIMENSION; }
        let (Some(rows), Some(columns)) = (Window::read(windows, ny), Window::read(windows.add(3), nx)) else { return ERR_DIMENSION; };
        // numpy.clip: the lower bound first, then the upper.
        let held = |at: i64, length: usize, ring: usize| at.max(ring as i64).min(length as i64 - 1 - ring as i64);
        if donors.is_null() && (2 * ring >= ny + 1 || 2 * ring >= nx + 1) { return ERR_DIMENSION; }
        let (given, donors, out) = (!donors.is_null(), Shared::of(donors), Shared(places));
        run_ranges(ny, share(ny * nx, workers), |start, stop| for j in start..stop {
            for i in 0..nx {
                let (y, x) = if rows.holds(j) && columns.holds(i) {
                    ((j - rows.to + rows.from) as i64, (i - columns.to + columns.from) as i64)
                } else if given {
                    let donor = donors.at(j * nx + i);
                    (held(donor / nx as i64 + shift_j, ny, 0), held(donor % nx as i64 + shift_i, nx, 0))
                } else {
                    (held(j as i64 + shift_j, ny, ring), held(i as i64 + shift_i, nx, ring))
                };
                out.put(j * nx + i, y * nx as i64 + x);
            }
        });
        OK
    })
}

/// The shared window's words of the old field put into the new one, level by level; with `only`, on its flagged cells alone.
///
/// # Safety
/// `source` and `target` hold levels * ny * nx values of `size` bytes and do not overlap, `windows` six, `only` is null or
/// holds ny * nx.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_carry_window(source: *const u8, target: *mut u8, size: usize, levels: usize, ny: usize, nx: usize,
                                            windows: *const usize, only: *const u8, workers: usize) -> i32 {
    guarded(|| {
        if levels * ny * nx * size == 0 { return OK; }
        if source.is_null() || target.is_null() || windows.is_null() { return ERR_NULL; }
        let (Some(rows), Some(columns)) = (Window::read(windows, ny), Window::read(windows.add(3), nx)) else { return ERR_DIMENSION; };
        let (source, target, some, only) = (Shared::of(source), Shared(target), !only.is_null(), Shared::of(only));
        let copy = |level: usize, row: usize, first: usize, count: usize| {
            let from = ((level * ny + rows.from + row) * nx + columns.from + first) * size;
            let to = ((level * ny + rows.to + row) * nx + columns.to + first) * size;
            std::ptr::copy_nonoverlapping(source.of_bytes(from), target.of_bytes(to), count * size);
        };
        run_ranges(levels * rows.count, share(levels * rows.count * columns.count, workers), |start, stop| for line in start..stop {
            let (level, row) = (line / rows.count, line % rows.count);
            if !some { copy(level, row, 0, columns.count); continue; }
            let flags = (rows.to + row) * nx + columns.to;
            let mut at = 0;
            while at < columns.count {
                let first = at;
                let flag = only.at(flags + at) != 0;
                while at < columns.count && (only.at(flags + at) != 0) == flag { at += 1; }
                if flag { copy(level, row, first, at - first); }
            }
        });
        OK
    })
}

/// For every target the nearest cell of one `value` within a window of a field of categories, the first in row order of
/// several as near (gpuwm/ingest/moved_ground.py).  Refused when the window holds none.
///
/// # Safety
/// `kinds` holds ny * nx values, `window` four (first and end row, first and end column), the others `targets`.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_nearest_of_kind(kinds: *const i8, ny: usize, nx: usize, window: *const usize, value: i8,
                                               target_j: *const i64, target_i: *const i64, targets: usize,
                                               row: *mut i64, column: *mut i64, workers: usize) -> i32 {
    guarded(|| {
        if targets == 0 { return OK; }
        if kinds.is_null() || window.is_null() || target_j.is_null() || target_i.is_null() || row.is_null() || column.is_null() {
            return ERR_NULL;
        }
        let (j0, j1, i0, i1) = (*window, *window.add(1), *window.add(2), *window.add(3));
        if j0 >= j1 || j1 > ny || i0 >= i1 || i1 > nx { return ERR_DIMENSION; }
        let kinds = std::slice::from_raw_parts(kinds, ny * nx);
        let (rows, columns) = (j1 - j0, i1 - i0);
        let donor: Vec<bool> = (0..rows * columns).map(|at| kinds[(j0 + at / columns) * nx + i0 + at % columns] == value).collect();
        if !donor.contains(&true) { return REFUSED; }
        let nearest = along_rows(&donor, columns, workers);
        let (target_j, target_i, row, column) = (Shared::of(target_j), Shared::of(target_i), Shared(row), Shared(column));
        run_ranges(targets, share(targets * 64, workers), |start, stop| for at in start..stop {
            let (y, x) = (target_j.at(at) - j0 as i64, target_i.at(at) - i0 as i64);
            let beside = x.clamp(0, columns as i64 - 1) as usize;
            let mut best = (i64::MAX, i64::MAX, i64::MAX);
            for line in 0..rows as i64 {
                let apart = (line - y) * (line - y);
                if apart > best.0 { if line > y { break; } else { continue; } }
                let found = nearest[line as usize * columns + beside];
                if found >= 0 { best = best.min((apart + (found - x) * (found - x), line, found)); }
            }
            row.put(at, best.1 + j0 as i64);
            column.put(at, best.2 + i0 as i64);
        });
        OK
    })
}

/// One field of a set of windows: `a` and `b` point at the first value of the window in either field; the window has
/// `rows` rows of `columns` values on each of `levels` levels.  A step counts values from one row or level to the next.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct WindowPair {
    a: *mut u8, b: *const u8, kind: usize, levels: usize, rows: usize, columns: usize,
    a_row: usize, a_level: usize, b_row: usize, b_level: usize,
}
// Each row of a window has one reader or writer, and the caller holds the fields for the whole call.
unsafe impl Sync for WindowPair {}

/// The rows of every pair in one line: (pair, first row of the pair in the line).
fn rows_of(pairs: &[WindowPair]) -> (Vec<usize>, usize) {
    let mut first = Vec::with_capacity(pairs.len());
    let mut total = 0;
    for pair in pairs { first.push(total); total += pair.levels * pair.rows; }
    (first, total)
}

/// Copy `b`'s window of every pair into `a`'s, for a whole set of fields; `kind` is the size of a value in bytes.
///
/// # Safety
/// `pairs` holds `n` rows whose windows lie inside their fields; no `a` overlaps another field of the set.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_copy_windows(pairs: *const WindowPair, n: usize, workers: usize) -> i32 {
    guarded(|| {
        if n == 0 { return OK; }
        if pairs.is_null() { return ERR_NULL; }
        let pairs = std::slice::from_raw_parts(pairs, n);
        if pairs.iter().any(|p| p.a.is_null() || p.b.is_null()) { return ERR_NULL; }
        let (first, total) = rows_of(pairs);
        let bytes: usize = pairs.iter().map(|p| p.levels * p.rows * p.columns * p.kind).sum();
        run_ranges(total, share(bytes / 8, workers), |start, stop| for at in start..stop {
            let which = first.partition_point(|&begin| begin <= at) - 1;
            let (p, row) = (&pairs[which], at - first[which]);
            let (level, row) = (row / p.rows, row % p.rows);
            std::ptr::copy_nonoverlapping(p.b.add((level * p.b_level + row * p.b_row) * p.kind),
                                          p.a.add((level * p.a_level + row * p.a_row) * p.kind), p.columns * p.kind);
        });
        OK
    })
}

/// How many values of a row differ: (by more than one step to the next number of their kind, by exactly one).  A NaN
/// differs from everything by more; the two zeros are one number.
unsafe fn row_differs(p: &WindowPair, a: *const u8, b: *const u8) -> (u64, u64) {
    macro_rules! real { ($float:ty, $int:ty) => {{
        let (a, b) = (a as *const $float, b as *const $float);
        let place = |v: $float| { let bits = v.to_bits() as $int; if bits < 0 { <$int>::MIN - bits } else { bits } };
        let (mut beyond, mut within) = (0u64, 0u64);
        for i in 0..p.columns {
            let (x, y) = (*a.add(i), *b.add(i));
            if x == y { continue; }
            if !x.is_nan() && !y.is_nan() && (place(x) as i128 - place(y) as i128).abs() == 1 { within += 1 } else { beyond += 1 }
        }
        (beyond, within)
    }}; }
    macro_rules! whole { ($int:ty) => {{
        let (a, b) = (a as *const $int, b as *const $int);
        ((0..p.columns).filter(|&i| *a.add(i) != *b.add(i)).count() as u64, 0)
    }}; }
    match p.kind {
        0..=2 => whole!(u8),
        3 | 4 => whole!(u16),
        5 | 6 => whole!(u32),
        7 => whole!(u64),
        8 => real!(f32, i32),
        _ => real!(f64, i64),
    }
}

/// For every pair of windows how many values differ: `counts` receives two a pair, those more than one step apart and
/// those exactly one (real numbers alone).  `kind` is the code of a value's type (0 flags, 1 and 2 bytes, 3 and 4 two,
/// 5 and 6 four, 7 eight bytes, 8 f32, 9 f64).
///
/// # Safety
/// `pairs` holds `n` rows whose windows lie inside their fields, `counts` 2 * n values.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_windows_differ(pairs: *const WindowPair, n: usize, counts: *mut u64, workers: usize) -> i32 {
    guarded(|| {
        if n == 0 { return OK; }
        if pairs.is_null() || counts.is_null() { return ERR_NULL; }
        let pairs = std::slice::from_raw_parts(pairs, n);
        if pairs.iter().any(|p| p.a.is_null() || p.b.is_null()) { return ERR_NULL; }
        if pairs.iter().any(|p| p.kind > 9) { return ERR_DIMENSION; }
        let (first, total) = rows_of(pairs);
        let sums: Vec<[AtomicU64; 2]> = (0..n).map(|_| Default::default()).collect();
        let sizes = [1, 1, 1, 2, 2, 4, 4, 8, 4, 8];
        let values: usize = pairs.iter().map(|p| p.levels * p.rows * p.columns).sum();
        run_ranges(total, share(values, workers), |start, stop| for at in start..stop {
            let which = first.partition_point(|&begin| begin <= at) - 1;
            let (p, row) = (&pairs[which], at - first[which]);
            let (level, row, size) = (row / p.rows, row % p.rows, sizes[p.kind]);
            let (beyond, within) = row_differs(p, p.a.add((level * p.a_level + row * p.a_row) * size),
                                               p.b.add((level * p.b_level + row * p.b_row) * size));
            if beyond > 0 { sums[which][0].fetch_add(beyond, Ordering::Relaxed); }
            if within > 0 { sums[which][1].fetch_add(within, Ordering::Relaxed); }
        });
        for (at, pair) in sums.iter().enumerate() {
            for side in 0..2 { *counts.add(2 * at + side) = pair[side].load(Ordering::Relaxed); }
        }
        OK
    })
}

/// The cells of a window that hold `value`, their flat numbers in order into `cells` and how many into `count`.  The
/// window (ny by nx) is put together from `n` parts of a plane of `rows` by `columns` numbers of `size` bytes whose rows
/// begin every `step` numbers; a part is (row, column of the plane, row, column of the window, rows, columns).  A cell
/// that no part covers holds nothing, one that two cover holds the later one's.
///
/// # Safety
/// `plane` holds its rows, `parts` 6 * n values, `cells` room for ny * nx.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_cells_that_hold(plane: *const u8, size: usize, rows: usize, columns: usize, step: usize, value: f64,
                                            parts: *const i64, n: usize, ny: usize, nx: usize, cells: *mut i32, count: *mut u64) -> i32 {
    guarded(|| {
        if plane.is_null() || cells.is_null() || count.is_null() || (parts.is_null() && n > 0) { return ERR_NULL; }
        if !matches!(size, 4 | 8) || step < columns || ny.checked_mul(nx).is_none_or(|all| all > i32::MAX as usize) { return ERR_DIMENSION; }
        let mut held = vec![false; ny * nx];
        for part in std::slice::from_raw_parts(if n == 0 { std::ptr::NonNull::dangling().as_ptr() } else { parts }, 6 * n).chunks_exact(6) {
            let ends = [(part[0], part[4], rows), (part[1], part[5], columns), (part[2], part[4], ny), (part[3], part[5], nx)];
            if ends.iter().any(|&(first, many, all)| first < 0 || many < 0 || first + many > all as i64) { return ERR_DIMENSION; }
            let [y, x, to_y, to_x, height, width] = std::array::from_fn(|at| part[at] as usize);
            for j in 0..height {
                let from = (y + j) * step + x;
                for i in 0..width {
                    held[(to_y + j) * nx + to_x + i] = value == if size == 4 { *(plane as *const f32).add(from + i) as f64 }
                                                                else { *(plane as *const f64).add(from + i) };
                }
            }
        }
        let mut found = 0;
        for (at, _) in held.iter().enumerate().filter(|(_, &holds)| holds) {
            *cells.add(found) = at as i32;
            found += 1;
        }
        *count = found as u64;
        OK
    })
}

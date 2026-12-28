//! The winds a domain's lateral boundary tables hold, side by side: a table's value at an instant, the wind freed of
//! the column mass on the cells of a side, the strongest wind under a crest and the largest `|u| + |v|`
//! (gpuwm/terrain_clock.py, gpuwm/terrain_clock_local.py, gpuwm/ingest/lateral_bc.py).  Each entry gives the values of
//! the NumPy statements it replaced (tests/numpy_references.py), rounding for rounding.
use crate::soil_fields::{guarded, Field, Shared};
use crate::parallel::run_ranges;
use crate::snow_points::share;
use crate::{ERR_DIMENSION, ERR_NULL, OK};

/// A f32 or f64 field of up to three dimensions by byte strides, read as f64.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct View { at: *const u8, kind: u32, k: isize, j: isize, i: isize }
unsafe impl Send for View {}
unsafe impl Sync for View {}
impl View {
    #[inline(always)]
    fn get(self, k: usize, j: usize, i: usize) -> f64 {
        unsafe {
            let at = self.at.offset(k as isize * self.k + j as isize * self.j + i as isize * self.i);
            if self.kind == 4 { *(at as *const f32) as f64 } else { *(at as *const f64) }
        }
    }
    fn is_null(self) -> bool { self.at.is_null() }
}

/// `value + seconds * tendency` in float64.
///
/// # Safety
/// The three fields hold `cells` values; `kinds` two.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_table_at(
    value: *const u8, tendency: *const u8, kinds: *const u32, seconds: f64, cells: usize, out: *mut f64,
    workers: usize) -> i32 {
    guarded(|| {
        if cells == 0 { return OK; }
        if value.is_null() || tendency.is_null() || kinds.is_null() || out.is_null() { return ERR_NULL; }
        let (value, tendency) = (Field { at: value, kind: *kinds }, Field { at: tendency, kind: *kinds.add(1) });
        let out = Shared(out);
        run_ranges(cells, share(cells, workers), |start, stop| {
            for at in start..stop { out.put(at, value.get(at) + seconds * tendency.get(at)); }
        });
        OK
    })
}

/// The wind across and along one side and the mass levels' heights, on the side's mass cells.
///
/// Every view is laid as an x-side: rows along the side, columns across it in grid order.  `views` holds the coupled
/// wind across (levels, rows, width), the wind along (levels, rows + 1, width), the perturbation mass (1, rows, width),
/// the coupled geopotential perturbation (levels + 1, rows, width; may be null), the base mass, the base geopotential
/// and the two map factors (either may be null).  `low` is 1 where the side's first column is the domain's edge.
/// `profiles`: c1h, c2h (levels values), c1f, c2f (levels + 1).
///
/// # Safety
/// The views hold the shapes named; each output levels * rows * (width - 1) values.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_side_winds_f64(
    views: *const View, profiles: *const *const f64, gravity: f64, low: u32, levels: usize, rows: usize, width: usize,
    normal: *mut f64, along: *mut f64, heights: *mut f64, workers: usize) -> i32 {
    guarded(|| {
        if levels == 0 || rows == 0 || width == 0 { return ERR_DIMENSION; }
        if views.is_null() || profiles.is_null() { return ERR_NULL; }
        if width == 1 { return OK; }
        if normal.is_null() || along.is_null() || heights.is_null() { return ERR_NULL; }
        let [u, v, mu, phi, mub, phb, across, beside]: [View; 8] = std::array::from_fn(|n| *views.add(n));
        if [u, v, mu, mub, phb].iter().any(|view| view.is_null()) { return ERR_NULL; }
        let [c1h, c2h, c1f, c2f] = std::array::from_fn(|n| Shared::of(*profiles.add(n)));
        let low = low == 1;
        let mut total = vec![0.0; rows * width];
        for j in 0..rows { for i in 0..width { total[j * width + i] = mub.get(0, j, i) + mu.get(0, j, i); } }
        let total = &total[..];
        // the mass on the side's faces and on its staggered rows, the outer ones holding their cell's own
        let face = |j: usize, i: usize| {
            let row = &total[j * width..(j + 1) * width];
            if low { if i == 0 { row[0] } else { 0.5 * (row[i - 1] + row[i]) } }
            else if i + 1 == width { row[i] } else { 0.5 * (row[i] + row[i + 1]) }
        };
        let stagger = |j: usize, i: usize| {
            if j == 0 { total[i] } else if j == rows { total[(rows - 1) * width + i] }
            else { 0.5 * (total[(j - 1) * width + i] + total[j * width + i]) }
        };
        let (cells, first) = (width - 1, usize::from(!low));
        let (normal, along, heights) = (Shared(normal), Shared(along), Shared(heights));
        run_ranges(levels, share(levels * rows * width, workers).min(levels), |start, stop| {
            for k in start..stop {
                let wind = |view: View, factor: View, mass: f64, j: usize, i: usize| {
                    let value = view.get(k, j, i) / (c1h.at(k) * mass + c2h.at(k));
                    if factor.is_null() { value } else { value * factor.get(0, j, i) }
                };
                let height = |f: usize, j: usize, i: usize| {
                    let moved = if phi.is_null() { 0.0 } else {
                        let weight = c1f.at(f) * total[j * width + i] + c2f.at(f);
                        if weight != 0.0 { phi.get(f, j, i) / weight } else { 0.0 }
                    };
                    (phb.get(f, j, i) + moved) / gravity
                };
                for j in 0..rows {
                    for i in 0..cells {
                        let (at, cell) = ((k * rows + j) * cells + i, first + i);
                        normal.put(at, 0.5 * (wind(u, across, face(j, i), j, i)
                                              + wind(u, across, face(j, i + 1), j, i + 1)));
                        along.put(at, 0.5 * (wind(v, beside, stagger(j, cell), j, cell)
                                             + wind(v, beside, stagger(j + 1, cell), j + 1, cell)));
                        heights.put(at, 0.5 * (height(k, j, cell) + height(k + 1, j, cell)));
                    }
                }
            }
        });
        OK
    })
}

/// The strongest wind of a side under `crest`: each column's lowest level, and every level whose lower neighbour lies
/// under it.  `out`: the speed (minus infinity for none) and its height.
///
/// # Safety
/// The three fields hold levels * cells values, `out` two.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_side_strongest(
    normal: *const f64, along: *const f64, heights: *const f64, levels: usize, cells: usize, crest: f64,
    out: *mut f64) -> i32 {
    guarded(|| {
        if levels * cells == 0 { return ERR_DIMENSION; }
        if [normal, along, heights].iter().any(|p| p.is_null()) || out.is_null() { return ERR_NULL; }
        let (normal, along, heights) = (Shared::of(normal), Shared::of(along), Shared::of(heights));
        let mut best = (f64::NEG_INFINITY, 0);
        for at in 0..levels * cells {
            if at >= cells && !(heights.at(at - cells) < crest) { continue; }
            let speed = normal.at(at).hypot(along.at(at));
            if speed.is_finite() && speed > best.0 { best = (speed, at); }
        }
        *out = best.0;
        *out.add(1) = heights.at(best.1);
        OK
    })
}

/// The largest finite `|normal| + |along|`, zero for none.
///
/// # Safety
/// Both fields hold `cells` values.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_side_jet(normal: *const f64, along: *const f64, cells: usize, out: *mut f64) -> i32 {
    guarded(|| {
        if out.is_null() || (cells > 0 && (normal.is_null() || along.is_null())) { return ERR_NULL; }
        let (normal, along) = (Shared::of(normal), Shared::of(along));
        *out = (0..cells).map(|at| normal.at(at).abs() + along.at(at).abs()).filter(|both| both.is_finite())
            .fold(0.0, f64::max);
        OK
    })
}

/// Raises each domain column of `best` to the strongest wind of a side's column from the ground up to the first level
/// at or above `tops` there.  A side's cell (row j, column i) is the domain's (j, start + i), or with `turned` 1 its
/// (start + i, j).
///
/// # Safety
/// The side's fields hold levels * rows * cells values; `tops` and `best` the domain's ny * nx.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_side_column_band(
    normal: *const f64, along: *const f64, heights: *const f64, levels: usize, rows: usize, cells: usize,
    start: usize, turned: u32, tops: *const f64, best: *mut f64, ny: usize, nx: usize) -> i32 {
    guarded(|| {
        if levels * rows * cells == 0 { return OK; }
        if [normal, along, heights, tops].iter().any(|p| p.is_null()) || best.is_null() { return ERR_NULL; }
        let (high, wide) = if turned == 1 { (start + cells, rows) } else { (rows, start + cells) };
        if high > ny || wide > nx { return ERR_DIMENSION; }
        let (normal, along, heights) = (Shared::of(normal), Shared::of(along), Shared::of(heights));
        let (tops, best) = (Shared::of(tops), Shared(best));
        for j in 0..rows {
            for i in 0..cells {
                let to = if turned == 1 { (start + i) * nx + j } else { j * nx + start + i };
                let mut most = best.at(to);
                for k in 0..levels {
                    let at = (k * rows + j) * cells + i;
                    if k > 0 && !(heights.at(at - rows * cells) < tops.at(to)) { continue; }
                    let speed = normal.at(at).hypot(along.at(at));
                    if speed.is_finite() && speed > most { most = speed; }
                }
                best.put(to, most);
            }
        }
        OK
    })
}

/// One decoded forcing's pressure-level wind and heights on its own grid, and the part of it a domain reads: the levels
/// from the ground up by `order`, and the grid's `rows` and `columns`.  Heights and ground are divided by their
/// divisors; `ground` may be null.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Forcing {
    u: *const u8, v: *const u8, heights: *const u8, ground: *const u8, kinds: [u32; 4], divisors: [f64; 2],
    ny: usize, nx: usize, order: *const i64, levels: usize, rows: *const i64, high: usize, columns: *const i64,
    wide: usize, grid_levels: usize,
}
unsafe impl Send for Forcing {}
unsafe impl Sync for Forcing {}
impl Forcing {
    unsafe fn whole(&self) -> bool {
        let within = |list: *const i64, length: usize, most: usize| {
            !list.is_null() && std::slice::from_raw_parts(list, length).iter().all(|&at| at >= 0 && (at as usize) < most)
        };
        !self.u.is_null() && !self.v.is_null() && !self.heights.is_null() && within(self.order, self.levels, self.grid_levels)
            && within(self.rows, self.high, self.ny) && within(self.columns, self.wide, self.nx)
    }
    /// The wind speed (NaN under the ground) and the height of one cell of the part.
    #[inline(always)]
    unsafe fn at(&self, k: usize, j: usize, i: usize) -> (f64, f64) {
        let plane = *self.rows.add(j) as usize * self.nx + *self.columns.add(i) as usize;
        let cell = *self.order.add(k) as usize * self.ny * self.nx + plane;
        let of = |at, kind, cell| Field { at, kind }.get(cell);
        let height = of(self.heights, self.kinds[2], cell) / self.divisors[0];
        if !self.ground.is_null() && !(height >= of(self.ground, self.kinds[3], plane) / self.divisors[1]) {
            return (f64::NAN, height);
        }
        (of(self.u, self.kinds[0], cell).hypot(of(self.v, self.kinds[1], cell)), height)
    }
}

/// The strongest wind of a forcing's part under `crest`, as [`gpuwm_side_strongest`].
///
/// # Safety
/// `forcing` describes fields of grid_levels * ny * nx values, `out` holds two.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_forcing_strongest(forcing: *const Forcing, crest: f64, out: *mut f64) -> i32 {
    guarded(|| {
        if forcing.is_null() || out.is_null() { return ERR_NULL; }
        let f = *forcing;
        if f.levels * f.high * f.wide == 0 || !f.whole() { return ERR_DIMENSION; }
        let mut best = (f64::NEG_INFINITY, 0.0);
        for k in 0..f.levels {
            for j in 0..f.high {
                for i in 0..f.wide {
                    if k > 0 && !(f.at(k - 1, j, i).1 < crest) { continue; }
                    let (speed, height) = f.at(k, j, i);
                    if speed.is_finite() && speed > best.0 { best = (speed, height); }
                }
            }
        }
        *out = best.0;
        *out.add(1) = best.1;
        OK
    })
}

/// Raises `best` at every domain column to the strongest wind of the four columns of a forcing's part around it, each
/// read up to the highest of `tops` of the domain columns that read it.  `rows` and `columns` are each the two indices
/// around a domain column.
///
/// # Safety
/// `rows`, `columns` hold 2 * cells values, `tops` and `best` `cells`.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_forcing_column_band(
    forcing: *const Forcing, rows: *const i64, columns: *const i64, tops: *const f64, best: *mut f64, cells: usize,
    workers: usize) -> i32 {
    guarded(|| {
        if forcing.is_null() || rows.is_null() || columns.is_null() || tops.is_null() || best.is_null() { return ERR_NULL; }
        let f = *forcing;
        if f.levels * f.high * f.wide == 0 || !f.whole() { return ERR_DIMENSION; }
        let (rows, columns) = (std::slice::from_raw_parts(rows, 2 * cells), std::slice::from_raw_parts(columns, 2 * cells));
        if rows.iter().any(|&j| j < 0 || j as usize >= f.high) || columns.iter().any(|&i| i < 0 || i as usize >= f.wide) {
            return ERR_DIMENSION;
        }
        let (tops, best) = (Shared::of(tops), Shared(best));
        let around = |cell: usize| [(0, 0), (0, 1), (1, 0), (1, 1)]
            .map(|(a, b)| rows[a * cells + cell] as usize * f.wide + columns[b * cells + cell] as usize);
        let mut top = vec![f64::NEG_INFINITY; f.high * f.wide];
        for cell in 0..cells {
            for at in around(cell) { if tops.at(cell) > top[at] || tops.at(cell).is_nan() { top[at] = tops.at(cell); } }
        }
        let mut most = vec![f64::NEG_INFINITY; f.high * f.wide];
        let (read, top) = (Shared(most.as_mut_ptr()), &top[..]);
        run_ranges(f.high * f.wide, share(f.levels * f.high * f.wide, workers), |start, stop| {
            for at in start..stop {
                let (j, i) = (at / f.wide, at % f.wide);
                for k in 0..f.levels {
                    if k > 0 && !(f.at(k - 1, j, i).1 < top[at]) { continue; }
                    let speed = f.at(k, j, i).0;
                    if speed.is_finite() && speed > read.at(at) { read.put(at, speed); }
                }
            }
        });
        for cell in 0..cells {
            for at in around(cell) { if most[at] > best.at(cell) { best.put(cell, most[at]); } }
        }
        OK
    })
}

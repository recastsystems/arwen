//! WRF's masked nest interpolator of surface and soil fields (`interp_mask_field`), in the field's own precision
//! (gpuwm/core/nest_interp.py), and the sums a host state is made ready with.  Each entry gives the values of the NumPy
//! statements it replaced (tests/numpy_references.py), rounding for rounding.
use std::ops::{Add, Div, Mul, Sub};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::parallel::run_ranges;
use crate::snow_points::share;
use crate::soil_fields::{guarded, Field, Shared};
use crate::{ERR_DIMENSION, ERR_NULL, OK};

/// The masks of [`gpuwm_mask_interp`]: the parent's and child's land-use categories, then four optional planes of
/// flags (null for none): child land, parent land, child lake, parent water.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Masks { parent: *const u8, child: *const u8, kinds: [u32; 2], flag: f64, planes: [*const u8; 4] }
unsafe impl Send for Masks {}
unsafe impl Sync for Masks {}
impl Masks {
    /// Whether a parent cell (`child` false) or a child column is of the flag's category.
    #[inline(always)]
    fn flagged(&self, child: bool, i: usize) -> bool {
        let field = if child { Field { at: self.child, kind: self.kinds[1] } }
            else { Field { at: self.parent, kind: self.kinds[0] } };
        field.get(i).round_ties_even() == self.flag
    }
    #[inline(always)]
    fn plane(&self, which: usize, i: usize) -> bool {
        let plane = self.planes[which];
        !plane.is_null() && unsafe { *plane.add(i) != 0 }
    }
}

trait Real: Copy + Send + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Div<Output = Self> {
    fn of(value: f64) -> Self;
}
impl Real for f32 { fn of(value: f64) -> f32 { value as f32 } }
impl Real for f64 { fn of(value: f64) -> f64 { value } }

/// A child column's corners, first cell of the parent's 4-point square and what each corner counts as.
#[derive(Clone, Copy)]
struct Column { at: usize, wx: f64, wy: f64, keep: [bool; 4], mixed: bool }

unsafe fn fill<T: Real>(field: *const u8, out: *mut u8, layers: usize, parent: (usize, usize), columns: &[Column],
                        workers: usize) {
    let (field, out) = (Shared::of(field as *const T), Shared(out as *mut T));
    let (plane, across, cells) = (parent.0 * parent.1, parent.1, columns.len());
    run_ranges(layers * cells, share(layers * cells, workers), |start, stop| {
        for n in start..stop {
            let (layer, column) = (n / cells, columns[n % cells]);
            let first = layer * plane + column.at;
            // f00, f10 (one cell across), f01 (one row up), f11, the order of WRF's sum
            let corner = [field.at(first), field.at(first + 1), field.at(first + across), field.at(first + across + 1)];
            out.put(n, if column.mixed {
                let (mut total, mut tally) = (T::of(0.0), 0.0);
                for (value, keep) in corner.into_iter().zip(column.keep) {
                    total = total + if keep { value } else { T::of(0.0) };
                    tally += f64::from(u8::from(keep));
                }
                total / T::of(if tally > 0.0 { tally } else { 1.0 })
            } else {
                let (one, wx, wy) = (T::of(1.0), T::of(column.wx), T::of(column.wy));
                (one - wx) * ((one - wy) * corner[0] + wy * corner[2])
                    + wx * ((one - wy) * corner[1] + wy * corner[3])
            });
        }
    });
}

/// Interpolates `layers` planes of a parent field onto a child's columns.  `ci`, `cj` and `dx`, `dy` are each child
/// column's and row's first donor cell and its distance from it.  `counts`: columns in the flag's class, of one class
/// with their four donors, mixed, of the other class.
///
/// # Safety
/// The field holds layers * ny_parent * nx_parent values of `kind` 4 or 8 bytes, `out` layers * ny * nx of the same; the
/// parent's planes ny_parent * nx_parent, the child's ny * nx.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_mask_interp(
    field: *const u8, kind: u32, layers: usize, ny_parent: usize, nx_parent: usize, masks: *const Masks,
    ci: *const i64, dx: *const f64, nx: usize, cj: *const i64, dy: *const f64, ny: usize, out: *mut u8,
    counts: *mut u64, workers: usize) -> i32 {
    guarded(|| {
        if [field, masks as *const u8, ci as *const u8, dx as *const u8, cj as *const u8, dy as *const u8, out,
            counts as *const u8].iter().any(|p| p.is_null()) { return ERR_NULL; }
        if (kind != 4 && kind != 8) || layers * nx * ny == 0 { return ERR_DIMENSION; }
        let masks = *masks;
        if masks.parent.is_null() || masks.child.is_null() { return ERR_NULL; }
        let (ci, dx) = (std::slice::from_raw_parts(ci, nx), std::slice::from_raw_parts(dx, nx));
        let (cj, dy) = (std::slice::from_raw_parts(cj, ny), std::slice::from_raw_parts(dy, ny));
        if ci.iter().any(|&i| i < 0 || i as usize + 1 >= nx_parent)
            || cj.iter().any(|&j| j < 0 || j as usize + 1 >= ny_parent) { return ERR_DIMENSION; }
        let blank = Column { at: 0, wx: 0.0, wy: 0.0, keep: [false; 4], mixed: false };
        let mut columns = vec![blank; ny * nx];
        let found: [AtomicU64; 4] = std::array::from_fn(|_| AtomicU64::new(0));
        let to = Shared(columns.as_mut_ptr());
        run_ranges(ny, share(ny * nx, workers).min(ny), |start, stop| {
            let mut here = [0u64; 4];
            for j in start..stop {
                for i in 0..nx {
                    let (cell, at) = (j * nx + i, cj[j] as usize * nx_parent + ci[i] as usize);
                    let corners = [at, at + 1, at + nx_parent, at + nx_parent + 1];
                    let (land, lake) = (masks.plane(0, cell), masks.plane(2, cell));
                    let mut flagged = corners.map(|p| masks.flagged(false, p) || land && !masks.plane(1, p));
                    let mut own = masks.flagged(true, cell);
                    if lake {
                        let water = corners.map(|p| masks.plane(3, p));
                        if water.contains(&true) { (flagged, own) = (water, true); }
                    }
                    let count = flagged.iter().filter(|&&flag| flag).count();
                    let mixed = count != 0 && count != 4;
                    here[0] += u64::from(own);
                    here[if mixed { 2 } else if own == (count == 4) { 1 } else { 3 }] += 1;
                    to.put(cell, Column { at, wx: dx[i], wy: dy[j], keep: flagged.map(|flag| flag == own), mixed });
                }
            }
            for (total, here) in found.iter().zip(here) { total.fetch_add(here, Ordering::Relaxed); }
        });
        for (n, total) in found.iter().enumerate() { *counts.add(n) = total.load(Ordering::Relaxed); }
        if kind == 4 { fill::<f32>(field, out, layers, (ny_parent, nx_parent), &columns, workers) }
        else { fill::<f64>(field, out, layers, (ny_parent, nx_parent), &columns, workers) }
        OK
    })
}

/// `a + b` (`minus` 0) or `a - b` in f32; `b` null takes `scalar` in every cell.
///
/// # Safety
/// The fields hold `cells` values.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_sum_f32(
    a: *const f32, b: *const f32, scalar: f32, minus: u32, cells: usize, out: *mut f32, workers: usize) -> i32 {
    guarded(|| {
        if cells == 0 { return OK; }
        if a.is_null() || out.is_null() { return ERR_NULL; }
        let (a, b, out) = (Shared::of(a), Shared::of(b), Shared(out));
        run_ranges(cells, share(cells, workers), |start, stop| {
            let (single, less) = (b.is_null(), minus == 1);
            for at in start..stop {
                let second = if single { scalar } else { b.at(at) };
                out.put(at, if less { a.at(at) - second } else { a.at(at) + second });
            }
        });
        OK
    })
}

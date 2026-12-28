//! The root's hydrometeor ring moved with the wind between two forcing frames (gpuwm/ingest/lateral_bc.py, RingMotion):
//! the mean wind of a frame's band along an edge, and the ring at the times between the frames.  The ring's values are
//! those of the NumPy statements they were first written as (tests/numpy_references.py), rounding for rounding.
use crate::parallel::run_ranges;
use crate::soil_fields::{guarded, Shared};
use crate::{ERR_DIMENSION, ERR_NULL, OK};

/// A f32 or f64 array read as f64 by its own strides in bytes (level, along the edge, inward); a stride may be negative.
#[derive(Clone, Copy)]
struct View { at: *const u8, kind: u32, strides: [isize; 3] }
unsafe impl Send for View {}
unsafe impl Sync for View {}
impl View {
    #[inline(always)]
    unsafe fn get(self, k: usize, j: usize, i: usize) -> f64 {
        let p = self.at.offset(k as isize * self.strides[0] + j as isize * self.strides[1] + i as isize * self.strides[2]);
        if self.kind == 4 { (p as *const f32).read_unaligned() as f64 } else { (p as *const f64).read_unaligned() }
    }
}

/// The band's mean wind toward the interior (times `sign`) and along the edge at each level and place, in columns per
/// second: `normal` has `depth`+1 faces inward, `tangent` `along`+1 faces along the edge, `factor` is the map factor of
/// the mass points (null: 1; its level stride is not used).
///
/// # Safety
/// The views hold levels*along*(depth+1), levels*(along+1)*depth and along*depth values of `kind` (4 or 8) bytes under
/// their strides; the outputs levels*along f64 values.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_ring_band_wind(
    normal: *const u8, normal_kind: u32, normal_strides: *const isize, tangent: *const u8, tangent_kind: u32,
    tangent_strides: *const isize, factor: *const u8, factor_kind: u32, factor_strides: *const isize, levels: usize,
    along: usize, depth: usize, spacing: f64, sign: f64, inward: *mut f64, sideways: *mut f64, workers: usize) -> i32 {
    guarded(|| {
        if levels * along == 0 { return OK; }
        if normal.is_null() || tangent.is_null() || normal_strides.is_null() || tangent_strides.is_null()
            || factor.is_null() != factor_strides.is_null() || inward.is_null() || sideways.is_null() { return ERR_NULL; }
        if workers == 0 || depth == 0 || !(spacing > 0.0) || [normal_kind, tangent_kind].iter().any(|k| *k != 4 && *k != 8)
            || !factor.is_null() && factor_kind != 4 && factor_kind != 8 { return ERR_DIMENSION; }
        let view = |at, kind, strides: *const isize| View { at, kind, strides: *(strides as *const [isize; 3]) };
        let (normal, tangent) = (view(normal, normal_kind, normal_strides), view(tangent, tangent_kind, tangent_strides));
        let factor = if factor.is_null() { None } else { Some(view(factor, factor_kind, factor_strides)) };
        let (inward, sideways) = (Shared(inward), Shared(sideways));
        run_ranges(levels * along, workers, |start, stop| for cell in start..stop {
            let (k, j) = (cell / along, cell % along);
            let (mut toward, mut beside) = (0.0, 0.0);
            for i in 0..depth {
                let scale = factor.map_or(1.0, |m| m.get(0, j, i)) / spacing;
                toward += 0.5 * (normal.get(k, j, i) + normal.get(k, j, i + 1)) * scale;
                beside += 0.5 * (tangent.get(k, j, i) + tangent.get(k, j + 1, i)) * scale;
            }
            inward.put(cell, sign * toward / depth as f64);
            sideways.put(cell, beside / depth as f64);
        });
        OK
    })
}

/// A band's value between its points and whether the place inward lies in the domain; past the band its inner edge is
/// read, past the edge's ends the ends.
#[inline(always)]
fn sample(band: &[f32], length: usize, depth: usize, x: f64, y: f64) -> (f64, bool) {
    let inside = x >= 0.0;
    let x = x.max(0.0).min((depth - 1) as f64);
    let y = y.max(0.0).min((length - 1) as f64);
    let i0 = (x.floor() as usize).min(depth.saturating_sub(2));
    let j0 = (y.floor() as usize).min(length.saturating_sub(2));
    let (fx, fy) = (x - i0 as f64, y - j0 as f64);
    let (i1, j1) = ((i0 + 1).min(depth - 1), (j0 + 1).min(length - 1));
    let at = |j: usize, i: usize| band[j * depth + i] as f64;
    ((1.0 - fy) * ((1.0 - fx) * at(j0, i0) + fx * at(j0, i1)) + fy * ((1.0 - fx) * at(j1, i0) + fx * at(j1, i1)), inside)
}

/// The ring's outermost `width` rows at the `pieces`-1 times between two frames: the earlier frame's band read upwind,
/// the later one's downwind, weighted by time where both places are in the domain.
///
/// `first` and `second` are levels*length*depth bands (null: none of the field in it), the winds levels*length of
/// [`gpuwm_ring_band_wind`] in each frame.  `out` is (pieces-1)*levels*length*width, or with `rows_first` not 0
/// (pieces-1)*levels*width*length.
///
/// # Safety
/// Every array holds as many values as is said above.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_ring_knots(
    first: *const f32, second: *const f32, winds: *const *const f64, levels: usize, length: usize, depth: usize,
    width: usize, pieces: usize, duration: f64, rows_first: u32, out: *mut f32, workers: usize) -> i32 {
    guarded(|| {
        if levels * length * width == 0 || pieces < 2 { return OK; }
        if winds.is_null() || out.is_null() || (0..4).any(|i| (*winds.add(i)).is_null()) { return ERR_NULL; }
        if workers == 0 || depth == 0 { return ERR_DIMENSION; }
        let winds: [Shared<f64>; 4] = std::array::from_fn(|i| Shared::of(*winds.add(i)));
        let (first, second, out) = (Shared::of(first), Shared::of(second), Shared(out));
        run_ranges((pieces - 1) * levels, workers, |start, stop| for part in start..stop {
            let (piece, level) = (part / levels, part % levels);
            let s = (piece + 1) as f64 / pieces as f64;
            let band = |frame: Shared<f32>| if frame.is_null() { None } else {
                Some(frame.block(level * length * depth, (level + 1) * length * depth)) };
            let (before, after) = (band(first), band(second));
            for j in 0..length {
                let cell = level * length + j;
                let reach = 0.5 * (winds[0].at(cell) + winds[2].at(cell)) * duration;
                let drift = 0.5 * (winds[1].at(cell) + winds[3].at(cell)) * duration;
                let (y0, y1) = (j as f64 - s * drift, j as f64 + (1.0 - s) * drift);
                for row in 0..width {
                    let (x0, x1) = (row as f64 - s * reach, row as f64 + (1.0 - s) * reach);
                    let (a, upwind) = before.map_or((0.0, x0 >= 0.0), |b| sample(b, length, depth, x0, y0));
                    let (b, downwind) = after.map_or((0.0, x1 >= 0.0), |b| sample(b, length, depth, x1, y1));
                    let value = if upwind && downwind { (1.0 - s) * a + s * b } else if upwind { a } else { b };
                    let place = part * length * width + if rows_first == 0 { j * width + row } else { row * length + j };
                    out.put(place, if value > 0.0 { value as f32 } else { 0.0 });
                }
            }
        });
        OK
    })
}

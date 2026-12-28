//! A coarse source's soil rebuilt below its own mesh (gpuwm/ingest/soil_downscale.py), and a sea-ice analysis onto a
//! grid (gpuwm/ingest/ice_share.py).  Each entry gives the values of the NumPy statements it replaced
//! (tests/numpy_references.py), rounding for rounding.
use crate::parallel::run_ranges;
use crate::soil_fields::{guarded, least, most, Shared};
use crate::{ERR_DIMENSION, ERR_NULL, OK};

/// NumPy's sum of a contiguous block: pairwise above 128 values, eight running sums below.
pub(crate) fn pairwise<T: Copy + Default + std::ops::Add<Output = T> + std::ops::AddAssign>(values: &[T]) -> T {
    let n = values.len();
    if n < 8 { return values.iter().fold(T::default(), |sum, value| sum + *value); }
    if n > 128 {
        let half = n / 2 - (n / 2) % 8;
        return pairwise(&values[..half]) + pairwise(&values[half..]);
    }
    let mut r: [T; 8] = std::array::from_fn(|k| values[k]);
    let whole = n - n % 8;
    for block in values[8..whole].chunks_exact(8) { for (r, value) in r.iter_mut().zip(block) { *r += *value; } }
    let sum = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    values[whole..].iter().fold(sum, |sum, value| sum + *value)
}

/// A window's sums along one line: `width` cells, the two at its edges by the share the whole cells leave over.
struct Window { core: usize, edge: f64 }

impl Window {
    fn of(width: f64) -> Self {
        let half = (width.max(1.0) - 1.0) / 2.0;
        Window { core: half.floor() as usize, edge: half - half.floor() }
    }

    fn sums(&self, line: &[f64], running: &mut Vec<f64>, out: &mut [f64]) {
        let n = line.len();
        running.clear();
        running.push(0.0);
        running.extend(line.iter().enumerate().scan(0.0, |sum, (k, &value)| {
            *sum = if k == 0 { value } else { *sum + value };
            Some(*sum)
        }));
        for i in 0..n {
            let mut sum = running[(i + self.core + 1).min(n)] - running[i.saturating_sub(self.core)];
            if self.edge > 0.0 {
                let before = if i > self.core { line[i - self.core - 1] } else { 0.0 };
                let after = if i + self.core + 1 < n { line[i + self.core + 1] } else { 0.0 };
                sum = (sum + self.edge * before) + self.edge * after;
            }
            out[i] = sum;
        }
    }
}

/// The mean of a field's valid cells in a window of `width_y` by `width_x` cells; NaN where it holds none.
///
/// # Safety
/// Every field holds rows*columns values; `out` overlaps none of them.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_box_mean(
    values: *const f64, valid: *const u8, rows: usize, columns: usize, width_x: f64, width_y: f64, out: *mut f64,
    workers: usize) -> i32 {
    guarded(|| {
        let cells = rows * columns;
        if cells == 0 { return OK; }
        if values.is_null() || valid.is_null() || out.is_null() { return ERR_NULL; }
        if workers == 0 { return ERR_DIMENSION; }
        let (values, valid, out) = (Shared::of(values), Shared::of(valid), Shared(out));
        let mut held = vec![0.0f64; cells];
        let (down, share) = (Shared(held.as_mut_ptr()), out);
        let (tall, wide) = (Window::of(width_y), Window::of(width_x));
        // `down` takes the sums down the columns, `share` the valid cells' own.
        run_ranges(columns, workers, |start, stop| {
            let (mut line, mut sums, mut running) = (vec![0.0; rows], vec![0.0; rows], Vec::with_capacity(rows + 1));
            for i in start..stop {
                for part in 0..2 {
                    for j in 0..rows {
                        let at = j * columns + i;
                        let there = valid.at(at) != 0;
                        line[j] = if !there { 0.0 } else if part == 0 { values.at(at) } else { 1.0 };
                    }
                    tall.sums(&line, &mut running, &mut sums);
                    let target = if part == 0 { down } else { share };
                    for j in 0..rows { target.put(j * columns + i, sums[j]); }
                }
            }
        });
        run_ranges(rows, workers, |start, stop| {
            let mut running = Vec::with_capacity(columns + 1);
            let (mut line, mut top, mut under) = (vec![0.0; columns], vec![0.0; columns], vec![0.0; columns]);
            for j in start..stop {
                for (source, sums) in [(down, &mut top), (share, &mut under)] {
                    for i in 0..columns { line[i] = source.at(j * columns + i); }
                    wide.sums(&line, &mut running, sums);
                }
                for i in 0..columns {
                    out.put(j * columns + i, if under[i] > 1e-9 { top[i] / most(under[i], 1e-30) } else { f64::NAN });
                }
            }
        });
        OK
    })
}

/// Soil water rebuilt on each cell's own texture from its source cell's: the place between air-dry and saturation is
/// kept.  `texture` is dry, wet, the source cell's dry and wet; `figures` takes, a level, the mean and greatest change,
/// the mean place and the counts clipped dry and wet; `water` (with `thickness`) the column sums before and after.
///
/// # Safety
/// `values` and `out` hold levels*cells values, `texture` 4*cells, `active` `cells`, `figures` 5*levels, `water` two.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_texture_downscale(
    values: *const f64, active: *const u8, texture: *const f64, levels: usize, cells: usize, thickness: *const f64,
    out: *mut f64, figures: *mut f64, water: *mut f64, workers: usize) -> i32 {
    guarded(|| {
        if levels * cells == 0 { return OK; }
        if [values, texture, out, figures, water].iter().any(|p| p.is_null()) || active.is_null() { return ERR_NULL; }
        if workers == 0 { return ERR_DIMENSION; }
        let thickness = (!thickness.is_null()).then(|| std::slice::from_raw_parts(thickness, levels));
        let active = std::slice::from_raw_parts(active, cells);
        let taken: Vec<usize> = (0..cells).filter(|&i| active[i] != 0).collect();
        let (values, texture, out, figures) = (Shared::of(values), Shared::of(texture), Shared(out), Shared(figures));
        run_ranges(levels, workers, |start, stop| {
            let (mut change, mut place) = (vec![0.0; taken.len()], vec![0.0; taken.len()]);
            for l in start..stop {
                for i in 0..cells { out.put(l * cells + i, values.at(l * cells + i)); }
                let (mut widest, mut dry_side, mut wet_side) = (0.0f64, 0u64, 0u64);
                for (k, &i) in taken.iter().enumerate() {
                    let [dry, wet, dry_cell, wet_cell] = std::array::from_fn(|n| texture.at(n * cells + i));
                    let value = values.at(l * cells + i);
                    let own = (value - dry_cell) / (wet_cell - dry_cell);
                    dry_side += (own < 0.0) as u64;
                    wet_side += (own > 1.0) as u64;
                    let own = least(most(own, 0.0), 1.0);
                    let rebuilt = dry + own * (wet - dry);
                    out.put(l * cells + i, rebuilt);
                    let moved = (rebuilt - value).abs();
                    widest = most(moved, widest);
                    change[k] = moved;
                    place[k] = own;
                }
                let n = taken.len() as f64;
                let row = [pairwise(&change) / n, widest, pairwise(&place) / n, dry_side as f64, wet_side as f64];
                for (n, value) in row.into_iter().enumerate() { figures.put(5 * l + n, value); }
            }
        });
        if let Some(thickness) = thickness {
            for (n, field) in [values, out].into_iter().enumerate() {
                let columns: Vec<f64> = taken.iter().map(|&i| thickness.iter().enumerate()
                    .fold(0.0, |sum, (l, depth)| sum + depth * field.at(l * cells + i))).collect();
                *water.add(n) = pairwise(&columns);
            }
        }
        OK
    })
}

/// Soil temperature given the part of the deep temperature its source cell cannot hold, by each level's `weights`.
/// `figures` takes, a level, the root mean square and greatest change, then the anomaly's standard deviation.
///
/// # Safety
/// `values` and `out` hold levels*cells values, the other fields `cells`, `weights` `levels`, `figures` 2*levels + 1.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_deep_soil_downscale(
    values: *const f64, active: *const u8, deep: *const f64, cell_mean: *const f64, weights: *const f64, levels: usize,
    cells: usize, out: *mut f64, figures: *mut f64, workers: usize) -> i32 {
    guarded(|| {
        if levels * cells == 0 { return OK; }
        if [values, deep, cell_mean, weights, out, figures].iter().any(|p| p.is_null()) || active.is_null() {
            return ERR_NULL;
        }
        if workers == 0 { return ERR_DIMENSION; }
        let active = std::slice::from_raw_parts(active, cells);
        let taken: Vec<usize> = (0..cells).filter(|&i| active[i] != 0).collect();
        let anomaly: Vec<f64> = taken.iter().map(|&i| *deep.add(i) - *cell_mean.add(i)).collect();
        let n = taken.len() as f64;
        let (values, weights, out, figures) = (Shared::of(values), Shared::of(weights), Shared(out), Shared(figures));
        run_ranges(levels, workers, |start, stop| {
            let mut squares = vec![0.0; taken.len()];
            for l in start..stop {
                for i in 0..cells { out.put(l * cells + i, values.at(l * cells + i)); }
                let mut widest = 0.0f64;
                for (k, &i) in taken.iter().enumerate() {
                    let step = weights.at(l) * anomaly[k];
                    out.put(l * cells + i, values.at(l * cells + i) + step);
                    widest = most(step.abs(), widest);
                    squares[k] = step * step;
                }
                figures.put(2 * l, (pairwise(&squares) / n).sqrt());
                figures.put(2 * l + 1, widest);
            }
        });
        let mean = pairwise(&anomaly) / n;
        let spread: Vec<f64> = anomaly.iter().map(|value| (value - mean) * (value - mean)).collect();
        figures.put(2 * levels, (pairwise(&spread) / n).sqrt());
        OK
    })
}

/// A sea-ice analysis' share and thickness at given places (`y`, `x` in its rows and columns): the four cells around
/// that hold ice, by nearness, else the nearest of the sixteen around.  `stretch` is the cosine of the latitude.
///
/// # Safety
/// The analysis fields hold rows*columns f64 values, the rest `cells`.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_ice_onto(
    share: *const f64, thickness: *const f64, rows: usize, columns: usize, y: *const f64, x: *const f64,
    stretch: *const f64, cells: usize, out_share: *mut f64, out_thickness: *mut f64, found: *mut u8, workers: usize) -> i32 {
    guarded(|| {
        if cells == 0 { return OK; }
        if [share, thickness, y, x, stretch, out_share, out_thickness].iter().any(|p| p.is_null()) || found.is_null() {
            return ERR_NULL;
        }
        if workers == 0 || rows * columns == 0 { return ERR_DIMENSION; }
        let fields = [Shared::of(share), Shared::of(thickness)];
        let (y, x, stretch) = (Shared::of(y), Shared::of(x), Shared::of(stretch));
        let (out, found) = ([Shared(out_share), Shared(out_thickness)], Shared(found));
        run_ranges(cells, workers, |start, stop| for at in start..stop {
            let (y, x, stretch) = (y.at(at), x.at(at), stretch.at(at));
            let (y0, x0) = (y.floor(), x.floor());
            let (mut total, mut near, mut sums, mut nearest) = (0.0, f64::INFINITY, [0.0; 2], [0.0; 2]);
            for dy in -1..3i64 {
                for dx in -1..3i64 {
                    let j = (y0 as i64 + dy).clamp(0, rows as i64 - 1) as usize;
                    let i = (x0 as i64 + dx).rem_euclid(columns as i64) as usize;
                    let own = fields[0].at(j * columns + i);
                    if !(own.is_finite() && own > 0.0 && own <= 1.0) { continue; }
                    let (down, across) = (y - y0 - dy as f64, x - x0 - dx as f64);
                    let weight = most(1.0 - down.abs(), 0.0) * most(1.0 - across.abs(), 0.0);
                    let far = down.hypot(across * stretch);
                    let closer = far < near;
                    if closer { near = far; }
                    total += weight;
                    for (k, field) in fields.iter().enumerate() {
                        let value = field.at(j * columns + i);
                        let value = if value.is_nan() { 0.0 } else { value.clamp(f64::MIN, f64::MAX) };
                        sums[k] += weight * value;
                        if closer { nearest[k] = value; }
                    }
                }
            }
            for k in 0..2 { out[k].put(at, if total > 1e-6 { sums[k] / total } else { nearest[k] }); }
            found.put(at, near.is_finite() as u8);
        });
        OK
    })
}

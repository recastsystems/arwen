//! The centre of a storm in the window a following nest looks at (gpuwm/core/storm_tracking.py `weighted_centroid`,
//! where its rules are explained).  The values are those of the NumPy statements it replaced
//! (tests/numpy_references.py), rounding for rounding: every sum over the window is one pairwise sum of all its cells.
use crate::soil_fields::guarded;
use crate::soil_mesh::pairwise;
use crate::{ERR_DIMENSION, ERR_NULL, OK};

trait Real: Copy + Default + PartialOrd + std::ops::Add<Output = Self> + std::ops::AddAssign + std::ops::Sub<Output = Self> {
    fn of(value: f64) -> Self;
    fn wide(self) -> f64;
}
impl Real for f32 {
    fn of(value: f64) -> Self { value as f32 }
    fn wide(self) -> f64 { f64::from(self) }
}
impl Real for f64 {
    fn of(value: f64) -> Self { value }
    fn wide(self) -> f64 { self }
}

struct Signal<'a, T> {
    values: &'a [T],
    /// What a cell exceeds the threshold by, 0 where it does not reach it.
    excess: Vec<T>,
    qualifies: Vec<bool>,
    columns: usize,
}

/// Where an iteration came to rest.
struct Rest { row: f64, column: f64, cells: Vec<usize>, weight: f64, steps: usize, converged: bool }

impl<T: Real> Signal<'_, T> {
    /// The centre of `cells` (in their order) by their excess, or by their number where that is nothing.
    fn centre(&self, cells: &[usize], weight: f64) -> (f64, f64) {
        let flat = weight <= 0.0;
        let total = if flat { cells.len() as f64 } else { weight };
        let along = |place: &dyn Fn(usize) -> usize| {
            let moments: Vec<f64> =
                cells.iter().map(|&at| place(at) as f64 * if flat { 1.0 } else { self.excess[at].wide() }).collect();
            pairwise(&moments) / total
        };
        (along(&|at| at / self.columns), along(&|at| at % self.columns))
    }

    /// The first of the greatest values among the cells a rule takes.
    fn greatest(&self, takes: impl Fn(usize) -> bool) -> Option<usize> {
        (0..self.values.len()).filter(|&at| takes(at)).fold(None, |best: Option<usize>, at| match best {
            Some(held) if !(self.values[at] > self.values[held]) => best,
            _ => Some(at),
        })
    }

    /// The centre of the excess within a radius of itself, from `seed` on.
    fn settle(&self, seed: (f64, f64), radius: f64, square: f64, limit: usize, tolerance: f64) -> Rest {
        let rows = self.values.len() / self.columns;
        let reach = radius.ceil();
        let span = |centre: f64, size: usize| {
            let first = (centre.floor() - reach).max(0.0) as usize;
            (first, ((centre.ceil() + reach + 1.0).max(0.0) as usize).min(size))
        };
        let mut rest = Rest { row: seed.0, column: seed.1, cells: Vec::new(), weight: f64::NEG_INFINITY, steps: 0, converged: false };
        let mut held = vec![T::default(); self.values.len()];
        for step in 1..=limit {
            rest.steps = step;
            let ((top, bottom), (left, right)) = (span(rest.row, rows), span(rest.column, self.columns));
            let mut cells = Vec::new();
            for j in top..bottom {
                let down = j as f64 - rest.row;
                for i in left..right {
                    let across = i as f64 - rest.column;
                    let at = j * self.columns + i;
                    if self.qualifies[at] && down * down + across * across <= square { cells.push(at); }
                }
            }
            if cells.is_empty() { break; }
            for &at in &rest.cells { held[at] = T::default(); }
            for &at in &cells { held[at] = self.excess[at]; }
            rest.weight = pairwise(&held).wide();
            let (row, column) = self.centre(&cells, rest.weight);
            let moved = (row - rest.row).hypot(column - rest.column);
            (rest.row, rest.column, rest.cells) = (row, column, cells);
            if moved < tolerance {
                rest.converged = true;
                break;
            }
        }
        rest
    }
}

fn find<T: Real>(values: &[T], columns: usize, threshold: f64, rule: &[f64; 4], out: &mut [f64; 11]) {
    let limit = T::of(threshold);
    let qualifies: Vec<bool> = values.iter().map(|&v| v.wide().is_finite() && v >= limit).collect();
    let excess = values.iter().zip(&qualifies).map(|(&v, &takes)| if takes { v - limit } else { T::default() }).collect();
    let signal = Signal { values, excess, qualifies, columns };
    let all: Vec<usize> = (0..values.len()).filter(|&at| signal.qualifies[at]).collect();
    out.fill(f64::NAN);
    out[0] = all.len() as f64;
    let Some(peak) = signal.greatest(|at| signal.qualifies[at]) else { return };
    let whole = signal.centre(&all, pairwise(&signal.excess).wide());
    let [radius, square, steps, tolerance] = *rule;
    if radius.is_nan() || all.len() == 1 {
        (out[1], out[2], out[3], out[4]) = (whole.0, whole.1, values[peak].wide(), f64::NAN);
        return;
    }
    let settle = |seed| signal.settle(seed, radius, square, steps as usize, tolerance);
    let (first, second) = (settle(((peak / columns) as f64, (peak % columns) as f64)), settle(whole));
    let best = if second.weight > first.weight { second } else { first };
    out[4] = best.cells.len() as f64;
    if best.cells.is_empty() { return; }
    let mut core = vec![false; values.len()];
    for &at in &best.cells { core[at] = true; }
    let top = signal.greatest(|at| core[at]).map_or(f64::NAN, |at| values[at].wide());
    (out[1], out[2], out[3], out[5], out[6]) = (best.row, best.column, top, best.steps as f64, f64::from(best.converged));
    let rival = signal.greatest(|at| signal.qualifies[at] && !core[at]);
    out[7] = f64::from(rival.is_some());
    if let Some(at) = rival { (out[8], out[9], out[10]) = (values[at].wide(), (at / columns) as f64, (at % columns) as f64); }
}

/// The centre of what reaches `threshold` in a window of `rows` by `columns` values of `kind` (4 or 8) bytes.
///
/// `rule`: the radius in cells (NaN: the whole window at once), its square, the most steps, the shift that ends them.
/// `out`: the qualifying cells (0: nothing else is set); row, column and greatest value of the centre; its cells (NaN
/// where no radius was used, 0 where it has none); the steps; whether they came to rest; whether cells qualify beside
/// it, and of those the greatest value, its row and its column.
///
/// # Safety
/// `values` holds rows*columns values, `rule` four and `out` eleven.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_storm_centre(
    values: *const u8, kind: u32, rows: usize, columns: usize, threshold: f64, rule: *const f64, out: *mut f64,
) -> i32 {
    guarded(|| {
        if values.is_null() || rule.is_null() || out.is_null() { return ERR_NULL; }
        if rows == 0 || columns == 0 { return ERR_DIMENSION; }
        let (cells, rule, out) = (rows * columns, &*rule.cast::<[f64; 4]>(), &mut *out.cast::<[f64; 11]>());
        match kind {
            4 => find(std::slice::from_raw_parts(values.cast::<f32>(), cells), columns, threshold, rule, out),
            8 => find(std::slice::from_raw_parts(values.cast::<f64>(), cells), columns, threshold, rule, out),
            _ => return ERR_DIMENSION,
        }
        OK
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn found(values: &[f64], columns: usize, threshold: f64, radius: f64) -> [f64; 11] {
        let mut out = [0.0; 11];
        let rule = [radius, radius * radius, 60.0, 0.02];
        let code = unsafe {
            gpuwm_storm_centre(values.as_ptr().cast(), 8, values.len() / columns, columns, threshold, rule.as_ptr(), out.as_mut_ptr())
        };
        assert_eq!(code, OK);
        out
    }

    #[test]
    fn the_heavier_of_two_storms_is_the_centre_and_the_other_is_named() {
        let mut plane = vec![0.0; 40 * 50];
        for (j, i, v) in [(10, 12, 60.0), (10, 13, 50.0), (11, 12, 50.0), (30, 40, 58.0), (3, 3, f64::NAN), (4, 4, f64::INFINITY)] {
            plane[j * 50 + i] = v;
        }
        let out = found(&plane, 50, 40.0, 5.0);
        assert_eq!((out[0], out[3], out[4], out[6], out[7]), (4.0, 60.0, 3.0, 1.0, 1.0));
        assert_eq!((out[1], out[2]), ((10.0 * 20.0 + 10.0 * 10.0 + 11.0 * 10.0) / 40.0, (12.0 * 20.0 + 13.0 * 10.0 + 12.0 * 10.0) / 40.0));
        assert_eq!((out[8], out[9], out[10]), (58.0, 30.0, 40.0));
        assert_eq!(found(&plane, 50, 70.0, 5.0)[0], 0.0);
        let one = found(&plane, 50, 59.0, f64::NAN);
        assert_eq!((one[0], one[1], one[2], one[3]), (1.0, 10.0, 12.0, 60.0));
    }

    #[test]
    fn cells_that_only_reach_the_threshold_count_alike() {
        let mut plane = vec![0.0; 9 * 9];
        for at in [3 * 9 + 3, 3 * 9 + 5, 5 * 9 + 3, 5 * 9 + 5] { plane[at] = 40.0; }
        let out = found(&plane, 9, 40.0, 4.0);
        assert_eq!((out[1], out[2], out[4], out[7]), (4.0, 4.0, 4.0, 0.0));
    }
}

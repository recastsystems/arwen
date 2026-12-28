//! What a start is read for: the winds below a crest, the highest ground around a cell, the nearest points of another
//! grid, and the snow beyond an analysis's edge.  Each entry gives the values of the NumPy and SciPy statements it
//! replaced (tests/numpy_references.py); of points at exactly one distance the lower number comes first.
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use crate::parallel::run_ranges;
use crate::{ERR_DIMENSION, ERR_NULL, ERR_PANIC, OK};

fn guarded(body: impl FnOnce() -> i32) -> i32 { catch_unwind(AssertUnwindSafe(body)).unwrap_or(ERR_PANIC) }

#[derive(Clone, Copy)]
struct Shared<T>(*mut T);
unsafe impl<T> Send for Shared<T> {}
unsafe impl<T> Sync for Shared<T> {}
impl<T: Copy> Shared<T> {
    fn of(p: *const T) -> Self { Shared(p as *mut T) }
    #[inline(always)]
    fn at(self, i: usize) -> T { unsafe { *self.0.add(i) } }
    #[inline(always)]
    fn put(self, i: usize, value: T) { unsafe { *self.0.add(i) = value } }
    fn line<'a>(self, begin: usize, length: usize) -> &'a [T] { unsafe { std::slice::from_raw_parts(self.0.add(begin), length) } }
}

/// A f32 or f64 field, read as f64.
#[derive(Clone, Copy)]
struct Field { at: *const u8, kind: u32 }
unsafe impl Send for Field {}
unsafe impl Sync for Field {}
impl Field {
    #[inline(always)]
    fn get(self, i: usize) -> f64 {
        unsafe { if self.kind == 4 { *(self.at as *const f32).add(i) as f64 } else { *(self.at as *const f64).add(i) } }
    }
}

/// The greatest value within `radius` places of each place of one line, the ends included as they are.
fn sliding(line: &[f64], radius: usize, held: &mut Vec<usize>, mut put: impl FnMut(usize, f64)) {
    held.clear();
    let mut first = 0;
    let mut next = 0;
    for at in 0..line.len() {
        while next < line.len() && next <= at + radius {
            while held.len() > first && line[held[held.len() - 1]] <= line[next] { held.pop(); }
            held.push(next);
            next += 1;
        }
        while held[first] + radius < at { first += 1; }
        put(at, line[held[first]]);
    }
}

/// The greatest value in the square of `2 radius + 1` cells around each cell, cut at the grid's edge.
///
/// # Safety
/// `field` and `out` hold rows*columns values and do not overlap.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_window_max_f64(
    field: *const f64, rows: usize, columns: usize, radius: usize, out: *mut f64, workers: usize) -> i32 {
    guarded(|| {
        if rows * columns == 0 { return OK; }
        if field.is_null() || out.is_null() { return ERR_NULL; }
        if workers == 0 { return ERR_DIMENSION; }
        let (field, out) = (Shared::of(field), Shared(out));
        run_ranges(rows, workers, |start, stop| {
            let mut held = Vec::with_capacity(columns);
            for j in start..stop {
                let line = field.line(j * columns, columns);
                sliding(line, radius, &mut held, |i, value| out.put(j * columns + i, value));
            }
        });
        run_ranges(columns, workers, |start, stop| {
            let (mut held, mut line) = (Vec::with_capacity(rows), vec![0.0; rows]);
            for i in start..stop {
                for (j, value) in line.iter_mut().enumerate() { *value = out.at(j * columns + i); }
                sliding(&line, radius, &mut held, |j, value| out.put(j * columns + i, value));
            }
        });
        OK
    })
}

/// The strongest wind between the ground and the first mass level at or above a height: of each column (`out`, NaN
/// where none; the height is `tops`), or of the domain (`strongest`: speed and its level's height; the height is
/// `crest`; NaN where none).
///
/// # Safety
/// `phb` and `php` hold (levels + 1)*rows*columns values, `u` levels*rows*(columns + 1), `v` levels*(rows + 1)*columns,
/// each of its `kinds` (4 or 8) bytes; `tops` and `out` rows*columns values or null together; `strongest` two values.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_crest_band_wind(
    phb: *const u8, php: *const u8, u: *const u8, v: *const u8, kinds: *const u32, levels: usize, rows: usize,
    columns: usize, gravity: f64, tops: *const f64, crest: f64, out: *mut f64, strongest: *mut f64,
    workers: usize) -> i32 {
    guarded(|| {
        if [phb, php, u, v].iter().any(|p| p.is_null()) || kinds.is_null() || strongest.is_null()
            || tops.is_null() != out.is_null() { return ERR_NULL; }
        let kinds = std::slice::from_raw_parts(kinds, 4);
        if workers == 0 || rows * columns * levels == 0 || kinds.iter().any(|kind| !matches!(kind, 4 | 8)) {
            return ERR_DIMENSION;
        }
        let [phb, php, u, v] = [(phb, kinds[0]), (php, kinds[1]), (u, kinds[2]), (v, kinds[3])]
            .map(|(at, kind)| Field { at, kind });
        let (tops, out, whole) = (Shared::of(tops), Shared(out), !tops.is_null());
        let plane = rows * columns;
        let best = Mutex::new((f64::NEG_INFINITY, usize::MAX, 0.0));
        run_ranges(rows, workers.min(rows), |start, stop| {
            let mut here = (f64::NEG_INFINITY, usize::MAX, 0.0);
            for j in start..stop {
                for i in 0..columns {
                    let at = j * columns + i;
                    let top = if whole { tops.at(at) } else { crest };
                    let mut column = f64::NEG_INFINITY;
                    let mut previous = f64::NEG_INFINITY;
                    for k in 0..levels {
                        if k > 0 && !(previous < top) { break; }
                        let height = |k: usize| phb.get(k * plane + at) + php.get(k * plane + at);
                        let z = 0.5 * (height(k) + height(k + 1)) / gravity;
                        let east = 0.5 * (u.get((k * rows + j) * (columns + 1) + i) + u.get((k * rows + j) * (columns + 1) + i + 1));
                        let north = 0.5 * (v.get((k * (rows + 1) + j) * columns + i) + v.get((k * (rows + 1) + j + 1) * columns + i));
                        let speed = east.hypot(north);
                        if speed.is_finite() {
                            if speed > column { column = speed; }
                            let place = k * plane + at;
                            if z.is_finite() && (speed > here.0 || (speed == here.0 && place < here.1)) { here = (speed, place, z); }
                        }
                        previous = z;
                    }
                    if whole { out.put(at, if column.is_finite() { column } else { f64::NAN }); }
                }
            }
            let mut best = best.lock().unwrap();
            if here.0 > best.0 || (here.0 == best.0 && here.1 < best.1) { *best = here; }
        });
        let best = best.into_inner().unwrap();
        let found = best.0.is_finite();
        *strongest = if found { best.0 } else { f64::NAN };
        *strongest.add(1) = if found { best.2 } else { f64::NAN };
        OK
    })
}

/// The greatest `|u| + |v|` of a C grid's cells, in the fields' own precision; 0 where none is finite.
///
/// # Safety
/// `u` holds levels*rows*(columns + 1) values, `v` levels*(rows + 1)*columns, both of `kind` (4 or 8) bytes.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_strongest_courant_wind(
    u: *const u8, v: *const u8, kind: u32, levels: usize, rows: usize, columns: usize, out: *mut f64,
    workers: usize) -> i32 {
    guarded(|| {
        if u.is_null() || v.is_null() || out.is_null() { return ERR_NULL; }
        if workers == 0 || !matches!(kind, 4 | 8) { return ERR_DIMENSION; }
        let (u, v, best) = (Field { at: u, kind }, Field { at: v, kind }, AtomicU64::new(0));
        run_ranges(levels * rows, workers, |start, stop| {
            let mut here = 0.0f64;
            for line in start..stop {
                let (k, j) = (line / rows, line % rows);
                let (east, south) = (line * (columns + 1), (k * (rows + 1) + j) * columns);
                for i in 0..columns {
                    let (a, b) = (u.get(east + i).abs(), u.get(east + i + 1).abs());
                    let (c, d) = (v.get(south + i).abs(), v.get(south + columns + i).abs());
                    let mut both = (if a > b || a.is_nan() { a } else { b }) + (if c > d || c.is_nan() { c } else { d });
                    if kind == 4 { both = both as f32 as f64; }
                    if both.is_finite() && both > here { here = both; }
                }
            }
            // The bits of non-negative f64 values order as the values do.
            best.fetch_max(here.to_bits(), Ordering::Relaxed);
        });
        *out = f64::from_bits(best.into_inner());
        OK
    })
}

/// A k-d tree over points of up to three coordinates.
struct Tree<'a> { points: &'a [f64], width: usize, order: Vec<u32>, nodes: Vec<Node> }
enum Node { Leaf(usize, usize), Split { axis: usize, at: f64, low: usize, high: usize } }

impl<'a> Tree<'a> {
    fn new(points: &'a [f64], width: usize) -> Self {
        let mut tree = Tree { points, width, order: (0..(points.len() / width) as u32).collect(), nodes: Vec::new() };
        let mut order = std::mem::take(&mut tree.order);
        tree.grow(&mut order, 0);
        tree.order = order;
        tree
    }
    fn grow(&mut self, order: &mut [u32], begin: usize) -> usize {
        let at = self.nodes.len();
        self.nodes.push(Node::Leaf(begin, begin + order.len()));
        let value = |point: u32, axis: usize| self.points[point as usize * self.width + axis];
        let spread = |axis: usize| {
            let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
            for &point in order.iter() { low = low.min(value(point, axis)); high = high.max(value(point, axis)); }
            high - low
        };
        let axis = (0..self.width).max_by(|&a, &b| spread(a).total_cmp(&spread(b))).unwrap();
        if order.len() <= 16 || spread(axis) <= 0.0 { return at; }
        let middle = order.len() / 2;
        order.select_nth_unstable_by(middle, |&a, &b| value(a, axis).total_cmp(&value(b, axis)));
        let split = value(order[middle], axis);
        let (left, right) = order.split_at_mut(middle);
        let low = self.grow(left, begin);
        let high = self.grow(right, begin + middle);
        self.nodes[at] = Node::Split { axis, at: split, low, high };
        at
    }
    /// The `k` nearest within the square root of `limit`, by distance then number, into `found`.
    fn nearest(&self, from: &[f64], k: usize, limit: f64, found: &mut Vec<(f64, u32)>) {
        found.clear();
        if !self.order.is_empty() { self.visit(0, from, k, limit, 0.0, &mut [0.0; 3], found); }
    }
    #[allow(clippy::too_many_arguments)]
    fn visit(&self, node: usize, from: &[f64], k: usize, limit: f64, away: f64, sides: &mut [f64; 3], found: &mut Vec<(f64, u32)>) {
        // `away` is a lower bound; the slack keeps rounding from hiding a point at the bound.
        if away * (1.0 - 1e-12) > if found.len() == k { found[k - 1].0 } else { limit } { return; }
        match self.nodes[node] {
            Node::Leaf(begin, end) => for &point in &self.order[begin..end] {
                let place = &self.points[point as usize * self.width..][..self.width];
                let mut square = 0.0;
                for (a, b) in from.iter().zip(place) { let d = a - b; square += d * d; }
                if !(square < limit) { continue; }
                let item = (square, point);
                if found.len() == k {
                    if item >= found[k - 1] { continue; }
                    found.pop();
                }
                let slot = found.partition_point(|held| *held < item);
                found.insert(slot, item);
            },
            Node::Split { axis, at, low, high } => {
                let d = from[axis] - at;
                let (near, far) = if d < 0.0 { (low, high) } else { (high, low) };
                self.visit(near, from, k, limit, away, sides, found);
                let kept = sides[axis];
                sides[axis] = d * d;
                self.visit(far, from, k, limit, away - kept + d * d, sides, found);
                sides[axis] = kept;
            }
        }
    }
}

/// The `k` points nearest each query and closer than `reach`: distances (infinite where there are fewer) and numbers
/// (`count` where there are fewer).
///
/// # Safety
/// `points` holds count*width values, `queries` asked*width, `away` and `which` asked*k.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_nearest_points(
    points: *const f64, count: usize, queries: *const f64, asked: usize, width: usize, k: usize, reach: f64,
    away: *mut f64, which: *mut i64, workers: usize) -> i32 {
    guarded(|| {
        if asked == 0 { return OK; }
        if points.is_null() || queries.is_null() || away.is_null() || which.is_null() { return ERR_NULL; }
        if workers == 0 || k == 0 || !(1..=3).contains(&width) || count >= u32::MAX as usize { return ERR_DIMENSION; }
        let tree = Tree::new(std::slice::from_raw_parts(points, count * width), width);
        let (queries, away, which) = (Shared::of(queries), Shared(away), Shared(which));
        run_ranges(asked, workers, |start, stop| {
            let mut found = Vec::with_capacity(k + 1);
            for at in start..stop {
                let from = queries.line(at * width, width);
                tree.nearest(from, k, reach * reach, &mut found);
                for slot in 0..k {
                    let (square, point) = found.get(slot).map_or((f64::INFINITY, count as i64), |&(d, n)| (d, n as i64));
                    away.put(at * k + slot, square.sqrt());
                    which.put(at * k + slot, point);
                }
            }
        });
        OK
    })
}

/// NumPy's sum of up to 128 contiguous values.
fn pairwise(values: &[f64]) -> f64 {
    if values.len() < 8 { return values.iter().fold(0.0, |sum, value| sum + value); }
    let mut r: [f64; 8] = std::array::from_fn(|n| values[n]);
    let whole = values.len() - values.len() % 8;
    for block in values[8..whole].chunks_exact(8) { for (r, value) in r.iter_mut().zip(block) { *r += value; } }
    let sum = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    values[whole..].iter().fold(sum, |sum, value| sum + value)
}

fn most(a: f64, b: f64) -> f64 { if a > b || a.is_nan() { a } else { b } }
fn least(a: f64, b: f64) -> f64 { if a < b || a.is_nan() { a } else { b } }
fn clip(value: f64, low: f64, high: f64) -> f64 { least(most(value, low), high) }

/// Covered cells with an uncovered one within `steps` steps along the grid's axes.
///
/// # Safety
/// `covered` and `rim` hold rows*columns flags and do not overlap.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_covered_rim(covered: *const u8, rows: usize, columns: usize, steps: usize, rim: *mut u8) -> i32 {
    guarded(|| {
        if rows * columns == 0 { return OK; }
        if covered.is_null() || rim.is_null() { return ERR_NULL; }
        let covered = std::slice::from_raw_parts(covered, rows * columns);
        let rim = std::slice::from_raw_parts_mut(rim, rows * columns);
        let mut reached: Vec<bool> = covered.iter().map(|&flag| flag == 0).collect();
        for _ in 0..steps {
            let before = reached.clone();
            for j in 0..rows {
                for i in 0..columns {
                    let at = j * columns + i;
                    reached[at] |= (i > 0 && before[at - 1]) || (i + 1 < columns && before[at + 1])
                        || (j > 0 && before[at - columns]) || (j + 1 < rows && before[at + columns]);
                }
            }
        }
        for ((out, &covered), reached) in rim.iter_mut().zip(covered).zip(reached) { *out = (covered != 0 && reached) as u8; }
        OK
    })
}

/// A snow analysis's correction faded out over the source's snow beyond the analysis's edge (snow_analysis._ease_edge).
///
/// # Safety
/// Fields hold `cells` values: `lat`, `lon` in degrees, `open` and `rim` flags, `old` and `new` water then depth
/// (2*cells), `out` 2*cells.  `rules` holds reach (m), the most a cell may grow, and the light and heavy densities.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_snow_ease_edge(
    lat: *const f64, lon: *const f64, open: *const u8, rim: *const u8, old: *const f64, new: *const f64, cells: usize,
    rules: *const f64, out: *mut f64, moved: *mut u64, workers: usize) -> i32 {
    guarded(|| {
        if [lat, lon, old, new, rules].iter().any(|p| p.is_null()) || open.is_null() || rim.is_null() || out.is_null()
            || moved.is_null() { return ERR_NULL; }
        if workers == 0 { return ERR_DIMENSION; }
        let [reach, grow, light, heavy]: [f64; 4] = std::array::from_fn(|n| *rules.add(n));
        std::ptr::copy_nonoverlapping(new, out, 2 * cells);
        *moved = 0;
        let (lat, lon, old, new) = (Shared::of(lat), Shared::of(lon), Shared::of(old), Shared::of(new));
        let place = |at: usize| {
            let (p, q) = (lat.at(at) * (std::f64::consts::PI / 180.0), lon.at(at) * (std::f64::consts::PI / 180.0));
            [6371000.0 * (p.cos() * q.cos()), 6371000.0 * (p.cos() * q.sin()), 6371000.0 * p.sin()]
        };
        let edge: Vec<usize> = (0..cells).filter(|&at| *rim.add(at) != 0).collect();
        let asked: Vec<usize> = (0..cells).filter(|&at| *open.add(at) != 0 && old.at(at) > 0.0).collect();
        let k = edge.len().min(16);
        if k == 0 || asked.is_empty() { return OK; }
        let points: Vec<f64> = edge.iter().flat_map(|&at| place(at)).collect();
        let tree = Tree::new(&points, 3);
        let (out, count) = (Shared(out), AtomicU64::new(0));
        run_ranges(asked.len(), workers, |start, stop| {
            let mut found = Vec::with_capacity(k + 1);
            let mut held = [0.0f64; 16];
            for &at in &asked[start..stop] {
                tree.nearest(&place(at), k, reach * reach, &mut found);
                let share = found.first().map_or(0.0, |near| clip(1.0 - near.0.sqrt() / reach, 0.0, 1.0));
                for part in 0..2 {
                    let shift = part * cells;
                    held[..k].fill(0.0);
                    for (slot, near) in held.iter_mut().zip(&found) {
                        let cell = shift + edge[near.1 as usize];
                        *slot = new.at(cell) - old.at(cell);
                    }
                    let mean = pairwise(&held[..k]) / found.len().max(1) as f64;
                    let before = old.at(shift + at);
                    out.put(shift + at, clip(before + share * mean, 0.0, grow * before));
                }
                let water = out.at(at);
                if water != old.at(at) {
                    out.put(cells + at, clip(out.at(cells + at), water / heavy, water / light));
                    count.fetch_add(1, Ordering::Relaxed);
                }
            }
        });
        *moved = count.into_inner();
        OK
    })
}

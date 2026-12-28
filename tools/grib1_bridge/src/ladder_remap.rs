//! A child's own vertical ladder (gpuwm/vertical_remap.py and gpuwm/offline_child.py): layer means and interface values
//! moved between two sets of dry-mass edges, and the geopotential rebuilt on the child's.  Each entry gives the values
//! of the NumPy statements it replaced (tests/numpy_references.py), rounding for rounding.
use crate::parallel::run_ranges;
use crate::portable_math::{host_log, host_pow};
use crate::snow_points::share;
use crate::soil_fields::{guarded, Shared};
use crate::soil_mesh::pairwise;
use crate::{ERR_DIMENSION, ERR_NULL, OK};

/// NumPy's `minimum` and `maximum`: a NaN of either side stays.
fn least(a: f64, b: f64) -> f64 { if a <= b || a.is_nan() { a } else { b } }
fn most(a: f64, b: f64) -> f64 { if a >= b || a.is_nan() { a } else { b } }

/// One column of a source ladder: its edges measured up from the surface, and room for what a remap needs of it.
struct Column { edges: Vec<f64>, values: Vec<f64>, sums: Vec<f64>, slopes: Vec<f64> }

impl Column {
    fn new(layers: usize) -> Self {
        Column { edges: vec![0.0; layers + 1], values: vec![0.0; layers + 1], sums: vec![0.0; layers + 1],
                 slopes: vec![0.0; layers] }
    }
    fn layers(&self) -> usize { self.slopes.len() }
    /// The last edge at or under `x`, held to `0..=top`.
    fn under(&self, x: f64, top: usize) -> usize {
        self.edges.iter().filter(|&&edge| edge <= x).count().saturating_sub(1).min(top)
    }
    /// The integral up to every edge, and with `linear` each layer's limited slope.
    fn ready(&mut self, linear: bool) {
        let n = self.layers();
        let width = |c: &Self, k: usize| c.edges[k + 1] - c.edges[k];
        for k in 0..n {
            let part = self.values[k] * width(self, k);
            self.sums[k + 1] = if k == 0 { part } else { self.sums[k] + part };
        }
        self.slopes.fill(0.0);
        if !linear { return; }
        let centre = |c: &Self, k: usize| 0.5 * (c.edges[k + 1] + c.edges[k]);
        for k in 1..n.max(1) - 1 {
            let (below, above) = (self.values[k] - self.values[k - 1], self.values[k + 1] - self.values[k]);
            let slope = (self.values[k + 1] - self.values[k - 1]) / (centre(self, k + 1) - centre(self, k - 1));
            let bound = 2.0 * least(below.abs(), above.abs()) / width(self, k);
            let sign = if slope > 0.0 { 1.0 } else if slope < 0.0 { -1.0 } else { slope * 0.0 };
            if below * above > 0.0 { self.slopes[k] = sign * least(slope.abs(), bound); }
        }
    }
    /// The mean of the reconstructed field over `a..b`.
    fn mean(&self, a: f64, b: f64, linear: bool) -> f64 {
        let n = self.layers();
        let (ia, ib) = (self.under(a, n - 1), self.under(b, n - 1));
        let (x, s) = (&self.edges, &self.sums);
        let up_to = |x_at: f64, i: usize| s[i] + (s[i + 1] - s[i]) * (x_at - x[i]) / (x[i + 1] - x[i]);
        let contained = x[ia] <= a && b <= x[ia + 1];
        if contained {
            // One source layer: its value with no arithmetic, or the profile at the target layer's middle.
            if !linear || (a == x[ia] && b == x[ia + 1]) { return self.values[ia]; }
            return self.values[ia] + self.slopes[ia] * 0.5 * ((a + b) - (x[ia] + x[ia + 1]));
        }
        let (mut lower, mut upper) = (up_to(a, ia), up_to(b, ib));
        if linear {
            lower -= 0.5 * self.slopes[ia] * (a - x[ia]) * (x[ia + 1] - a);
            upper -= 0.5 * self.slopes[ib] * (b - x[ib]) * (x[ib + 1] - b);
        }
        (upper - lower) / (b - a)
    }
    /// An interface field at `x`, linear between edges and exact on one.
    fn between(&self, x: f64) -> f64 {
        let n = self.layers();
        let at = self.under(x, n);
        if self.edges[at] == x { return self.values[at]; }
        let i = at.min(n - 1);
        self.values[i] + (self.values[i + 1] - self.values[i]) * (x - self.edges[i]) / (self.edges[i + 1] - self.edges[i])
    }
}

/// Moves a field between two ladders of dry mass above each interface.  `way`: 0 layer means, 1 layer means with a
/// limited slope, 2 interface values.
///
/// # Safety
/// The edges hold (ns + 1) * cells and (nd + 1) * cells values; the field ns (`way` 2: ns + 1) and `out` nd (nd + 1).
#[no_mangle]
pub unsafe extern "C" fn gpuwm_remap_columns_f64(
    source: *const f64, values: *const f64, target: *const f64, ns: usize, nd: usize, cells: usize, way: u32,
    out: *mut f64, workers: usize) -> i32 {
    guarded(|| {
        if source.is_null() || values.is_null() || target.is_null() || out.is_null() { return ERR_NULL; }
        if ns == 0 || nd == 0 || way > 2 { return ERR_DIMENSION; }
        let (source, values, target, out) = (Shared::of(source), Shared::of(values), Shared::of(target), Shared(out));
        run_ranges(cells, share((ns + nd) * cells, workers), |start, stop| {
            let mut column = Column::new(ns);
            for at in start..stop {
                for k in 0..=ns { column.edges[k] = source.at(at) - source.at(k * cells + at); }
                for k in 0..ns + usize::from(way == 2) { column.values[k] = values.at(k * cells + at); }
                let x = |k: usize| target.at(at) - target.at(k * cells + at);
                if way == 2 {
                    for k in 0..=nd { out.put(k * cells + at, column.between(x(k))); }
                } else {
                    column.ready(way == 1);
                    for k in 0..nd { out.put(k * cells + at, column.mean(x(k), x(k + 1), way == 1)); }
                }
            }
        });
        OK
    })
}

/// `a[k] * mass + b[k]` at every level, plus `top` where `with_top`, and the least difference from one level to the next
/// (not a number where one is).
///
/// # Safety
/// `a` and `b` hold `levels` values, `mass` `cells`, `out` levels * cells.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_ladder_f64(
    a: *const f64, b: *const f64, levels: usize, mass: *const f64, cells: usize, top: f64, with_top: u32, out: *mut f64,
    thinnest: *mut f64, workers: usize) -> i32 {
    guarded(|| {
        if a.is_null() || b.is_null() || mass.is_null() || out.is_null() || thinnest.is_null() { return ERR_NULL; }
        let (a, b) = (std::slice::from_raw_parts(a, levels), std::slice::from_raw_parts(b, levels));
        let (mass, out) = (Shared::of(mass), Shared(out));
        run_ranges(levels * cells, share(levels * cells, workers), |start, stop| {
            for n in start..stop {
                let (k, at) = (n / cells, n % cells);
                let value = a[k] * mass.at(at) + b[k];
                out.put(n, if with_top == 1 { value + top } else { value });
            }
        });
        let mut thin = f64::INFINITY;
        for n in 0..levels.max(1).saturating_sub(1) * cells { thin = least(out.at(n) - out.at(n + cells), thin); }
        *thinnest = thin;
        OK
    })
}

/// What a remap did to a field: the sums over all columns of its integral before and after, the greatest relative
/// change of a column's, the thinnest layer of either ladder and the least value after.
///
/// # Safety
/// As [`gpuwm_remap_columns_f64`] for layer fields; `out` holds six values.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_remap_receipt_f64(
    source: *const f64, values: *const f64, target: *const f64, remapped: *const f64, ns: usize, nd: usize, cells: usize,
    out: *mut f64) -> i32 {
    guarded(|| {
        if [source, values, target, remapped, out].iter().any(|p| p.is_null()) { return ERR_NULL; }
        if ns == 0 || nd == 0 || cells == 0 { return ERR_DIMENSION; }
        let integral = |edges: *const f64, field: *const f64, layers: usize| {
            let (edges, field) = (Shared::of(edges), Shared::of(field));
            let (mut sums, mut thin) = (vec![0.0; cells], f64::INFINITY);
            for k in 0..layers {
                for (at, sum) in sums.iter_mut().enumerate() {
                    let n = k * cells + at;
                    let mass = edges.at(n) - edges.at(n + cells);
                    let part = field.at(n) * mass;
                    *sum = if k == 0 { part } else { *sum + part };
                    thin = least(mass, thin);
                }
            }
            (sums, thin)
        };
        let ((before, thin), (after, thin_after)) = (integral(source, values, ns), integral(target, remapped, nd));
        let mut drift = f64::NEG_INFINITY;
        for (b, a) in before.iter().zip(&after) {
            let scale = if b.abs() > 0.0 { b.abs() } else { 1.0 };
            drift = most(((a - b) / scale).abs(), drift);
        }
        let lowest = std::slice::from_raw_parts(remapped, nd * cells).iter().fold(f64::INFINITY, |low, &v| least(v, low));
        for (n, value) in [pairwise(&before), pairwise(&after), drift, thin, thin_after, lowest].into_iter().enumerate() {
            *out.add(n) = value;
        }
        OK
    })
}

/// `way` 0: the geopotential's rise over each layer divided by the layer's mass; 1: the geopotential of `surface` and
/// such rises, from the ground up.
///
/// # Safety
/// `edges` holds (layers + 1) * cells values, the geopotential (`field` or `out`) the same, the other layers * cells,
/// `surface` `cells`.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_layer_rise_f64(
    way: u32, field: *const f64, surface: *const f64, edges: *const f64, layers: usize, cells: usize, out: *mut f64,
    workers: usize) -> i32 {
    guarded(|| {
        if field.is_null() || edges.is_null() || out.is_null() || (way == 1 && surface.is_null()) { return ERR_NULL; }
        let (field, surface, edges, out) = (Shared::of(field), Shared::of(surface), Shared::of(edges), Shared(out));
        run_ranges(cells, share(layers * cells, workers), |start, stop| {
            if way == 1 { for at in start..stop { out.put(at, surface.at(at)); } }
            for k in 0..layers {
                for n in k * cells + start..k * cells + stop {
                    let mass = edges.at(n) - edges.at(n + cells);
                    if way == 1 { out.put(n + cells, out.at(n) + field.at(n) * mass); }
                    else { out.put(n, (field.at(n + cells) - field.at(n)) / mass); }
                }
            }
        });
        OK
    })
}

/// A ladder's profiles (c3f, c4f of its interfaces, c3h, c4h of its layers), and on it the potential temperature, the
/// vapour (null for none) and the weight of all water in a column's cells.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Ladder { profiles: [*const f64; 4], theta: *const f64, vapour: *const f64, water: *const f64, layers: usize }
unsafe impl Send for Ladder {}
unsafe impl Sync for Ladder {}

/// One column's dry pressures at its interfaces and layers and its water.
struct Dry { full: Vec<f64>, half: Vec<f64>, water: Vec<f64> }

impl Ladder {
    fn whole(&self) -> bool {
        self.layers > 0 && !self.theta.is_null() && !self.water.is_null() && self.profiles.iter().all(|p| !p.is_null())
    }
    fn room(&self) -> Dry {
        Dry { full: vec![0.0; self.layers + 1], half: vec![0.0; self.layers], water: vec![0.0; self.layers] }
    }
    unsafe fn read(&self, dry: &mut Dry, mass: f64, top: f64, at: usize, cells: usize) {
        let of = |profile: usize, k: usize| *self.profiles[profile].add(k);
        for k in 0..=self.layers { dry.full[k] = of(0, k) * mass + of(1, k) + top; }
        for k in 0..self.layers {
            dry.half[k] = of(2, k) * mass + of(3, k) + top;
            dry.water[k] = *self.water.add(k * cells + at);
        }
    }
    /// The gas constant times the virtual potential temperature.
    unsafe fn warmth(&self, k: usize, at: usize, cells: usize, rd: f64, rvovrd: f64) -> f64 {
        let vapour = if self.vapour.is_null() { 0.0 } else { *self.vapour.add(k * cells + at) };
        rd * *self.theta.add(k * cells + at) * (1.0 + rvovrd * vapour)
    }
}

impl Dry {
    /// What a layer's inverse density is multiplied with to give its thickness.
    fn thickness(&self, k: usize, hypsometric: u32) -> f64 {
        if hypsometric == 2 { self.half[k] * host_log(self.full[k] / self.full[k + 1]) } else { self.full[k] - self.full[k + 1] }
    }
    /// The moist hydrostatic pressure of every layer.
    fn hydrostatic(&self, top: f64, out: &mut [f64]) {
        let last = self.half.len() - 1;
        out[last] = top + (self.half[last] - top) * (1.0 + self.water[last]);
        for k in (0..last).rev() {
            out[k] = out[k + 1] + (self.half[k] - self.half[k + 1]) * (1.0 + 0.5 * (self.water[k] + self.water[k + 1]));
        }
    }
}

/// The geopotential and pressure of columns moved onto a child's ladder: the parent's departure from its moist
/// hydrostatic pressure is moved, the child's hydrostatic pressure integrated with its own water.  `constants`: p0, rd,
/// rv/rd, cp/cv, -cv/cp and the pressure of the top.
///
/// # Safety
/// `phi` and `out` hold a ladder's interfaces times cells, `pressure` the child's layers, `mass` `cells`.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_balanced_geopotential_f64(
    phi: *const f64, mass: *const f64, cells: usize, parent: *const Ladder, child: *const Ladder, constants: *const f64,
    hypsometric: u32, out: *mut f64, pressure: *mut f64, workers: usize) -> i32 {
    guarded(|| {
        if [phi, mass, constants, out, pressure].iter().any(|p| p.is_null()) || parent.is_null() || child.is_null() {
            return ERR_NULL;
        }
        let (parent, child) = (*parent, *child);
        if !parent.whole() || !child.whole() { return ERR_DIMENSION; }
        let [p0, rd, rvovrd, stiff, soft, top]: [f64; 6] = std::array::from_fn(|n| *constants.add(n));
        let (phi, mass, out, pressure) = (Shared::of(phi), Shared::of(mass), Shared(out), Shared(pressure));
        run_ranges(cells, share(8 * (parent.layers + child.layers) * cells, workers), |start, stop| {
            let (parent, child) = (&parent, &child);
            let (mut above, mut here, mut column) = (parent.room(), child.room(), Column::new(parent.layers));
            let (mut still, mut own) = (vec![0.0; parent.layers], vec![0.0; child.layers]);
            for at in start..stop {
                parent.read(&mut above, mass.at(at), top, at, cells);
                above.hydrostatic(top, &mut still);
                for k in 0..parent.layers {
                    let n = k * cells + at;
                    let alt = (phi.at(n + cells) - phi.at(n)) / above.thickness(k, hypsometric);
                    let total = p0 * host_pow(parent.warmth(k, at, cells, rd, rvovrd) / (p0 * alt), stiff);
                    column.values[k] = total - still[k];
                }
                let surface = above.full[0] - top;
                for k in 0..=parent.layers { column.edges[k] = surface - (above.full[k] - top); }
                column.ready(true);
                child.read(&mut here, mass.at(at), top, at, cells);
                here.hydrostatic(top, &mut own);
                let (ground, mut rise) = (phi.at(at), 0.0);
                let x = |k: usize| (here.full[0] - top) - (here.full[k] - top);
                out.put(at, ground);
                for k in 0..child.layers {
                    let total = own[k] + column.mean(x(k), x(k + 1), true);
                    pressure.put(k * cells + at, total);
                    let alt = child.warmth(k, at, cells, rd, rvovrd) / p0 * host_pow(total / p0, soft);
                    let part = alt * here.thickness(k, hypsometric);
                    rise = if k == 0 { part } else { rise + part };
                    out.put((k + 1) * cells + at, ground + rise);
                }
            }
        });
        OK
    })
}

/// A f64 field divided by (`way` 0) or multiplied with (1) the layer mass `c1[k] * mass + c2[k]`.
///
/// # Safety
/// `field` and `out` hold levels * cells values, the profiles `levels`, `mass` `cells`.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_weigh_f64(
    field: *const f64, c1: *const f64, c2: *const f64, levels: usize, mass: *const f64, cells: usize, way: u32,
    out: *mut f64, workers: usize) -> i32 {
    guarded(|| {
        if [field, c1, c2, mass, out].iter().any(|p| p.is_null()) { return ERR_NULL; }
        let (c1, c2) = (std::slice::from_raw_parts(c1, levels), std::slice::from_raw_parts(c2, levels));
        let (field, mass, out) = (Shared::of(field), Shared::of(mass), Shared(out));
        run_ranges(levels * cells, share(levels * cells, workers), |start, stop| {
            for n in start..stop {
                let weight = c1[n / cells] * mass.at(n % cells) + c2[n / cells];
                out.put(n, if way == 1 { field.at(n) * weight } else { field.at(n) / weight });
            }
        });
        OK
    })
}

/// `a + b` (`minus` 0) or `a - b` in f64; `b` null takes `scalar` in every cell.
///
/// # Safety
/// The fields hold `cells` values.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_sum_f64(
    a: *const f64, b: *const f64, scalar: f64, minus: u32, cells: usize, out: *mut f64, workers: usize) -> i32 {
    guarded(|| {
        if cells == 0 { return OK; }
        if a.is_null() || out.is_null() { return ERR_NULL; }
        let (single, a, b, out) = (b.is_null(), Shared::of(a), Shared::of(b), Shared(out));
        run_ranges(cells, share(cells, workers), |start, stop| {
            for at in start..stop {
                let second = if single { scalar } else { b.at(at) };
                out.put(at, if minus == 1 { a.at(at) - second } else { a.at(at) + second });
            }
        });
        OK
    })
}

/// `theta / (1 + ratio * vapour) - 300`: a moist potential temperature as the dry one's departure from 300 K.
///
/// # Safety
/// The fields hold `cells` values.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_dry_theta_f64(
    theta: *const f64, vapour: *const f64, ratio: f64, cells: usize, out: *mut f64, workers: usize) -> i32 {
    guarded(|| {
        if theta.is_null() || vapour.is_null() || out.is_null() { return ERR_NULL; }
        let (theta, vapour, out) = (Shared::of(theta), Shared::of(vapour), Shared(out));
        run_ranges(cells, share(cells, workers), |start, stop| {
            for at in start..stop { out.put(at, theta.at(at) / (1.0 + ratio * vapour.at(at)) - 300.0); }
        });
        OK
    })
}

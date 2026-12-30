//! Which place on the earth each pixel shows. Projections are on the unit sphere; longitudes inside are degrees east
//! of the map's middle meridian and may run past 180, so a shape that crosses the date line stays in one piece.
use rayon::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Projection {
    /// Conformal cone through two latitudes: middle latitudes.
    Lambert { n: f64, f: f64, lon0: f64 },
    Mercator { lon0: f64 },
    /// Degrees as they are: the whole earth flat.
    Geographic { lon0: f64 },
    /// The earth from far away.
    Globe { lat0: f64, lon0: f64 },
    /// Conformal, seen from over the pole; `south` for the southern one.
    Polar { south: bool, lon0: f64 },
    /// The whole earth with true areas and rounded sides (Equal Earth: Savric, Patterson and Jenny 2018).
    EqualEarth { lon0: f64 },
    /// Seen from over one place: distances and bearings from it are true (azimuthal equidistant).
    Aeqd { lat0: f64, lon0: f64 },
}
const EE: [f64; 4] = [1.340264, -0.081106, 0.000893, 0.003796];

fn half(lat: f64) -> f64 { (std::f64::consts::FRAC_PI_4 + lat * 0.5).tan() }

impl Projection {
    pub fn lambert(lat1: f64, lat2: f64, lon0: f64) -> Self {
        let (a, b) = (lat1.to_radians(), lat2.to_radians());
        let n = if (a - b).abs() < 1e-6 { a.sin() } else { (a.cos() / b.cos()).ln() / (half(b) / half(a)).ln() };
        Self::Lambert { n, f: a.cos() * half(a).powf(n) / n, lon0 }
    }
    /// The one that bends a map of these bounds (west, east, south, north) least.
    pub fn for_bounds(b: [f64; 4]) -> Self {
        let (lon0, lat0) = ((b[0] + b[1]) * 0.5, (b[2] + b[3]) * 0.5);
        if b[1] - b[0] > 170.0 { return Self::Geographic { lon0 } }
        if lat0.abs() > 72.0 { return Self::Polar { south: lat0 < 0.0, lon0 } }
        if lat0.abs() < 18.0 || b[2] * b[3] < 0.0 { return Self::Mercator { lon0 } }
        let d = (b[3] - b[2]) / 6.0;
        Self::lambert(b[2] + d, b[3] - d, lon0)
    }
    pub fn lon0(&self) -> f64 {
        match *self {
            Self::Lambert { lon0, .. } | Self::Mercator { lon0 } | Self::Geographic { lon0 } | Self::Globe { lon0, .. } | Self::Polar { lon0, .. } | Self::EqualEarth { lon0 } | Self::Aeqd { lon0, .. } => lon0,
        }
    }
    /// `dlon` is degrees east of the middle meridian. The flag is false on the far side of the globe.
    #[inline]
    pub fn forward(&self, dlon: f64, lat: f64) -> (f64, f64, bool) {
        let (l, p) = (dlon.to_radians(), lat.to_radians());
        match *self {
            Self::Lambert { n, f, .. } => {
                let r = f / half(p.clamp(-1.5, 1.5707)).powf(n);
                let (s, c) = (n * l).sin_cos();
                (r * s, -r * c, true)
            }
            Self::Mercator { .. } => (l, half(p.clamp(-1.5, 1.5)).ln(), true),
            Self::Geographic { .. } => (l, p, true),
            Self::Globe { lat0, .. } => {
                let (s0, c0) = lat0.to_radians().sin_cos();
                let ((sp, cp), (sl, cl)) = (p.sin_cos(), l.sin_cos());
                let (x, y) = (cp * sl, c0 * sp - s0 * cp * cl);
                if s0 * sp + c0 * cp * cl >= 0.0 { (x, y, true) } else {
                    let r = x.hypot(y).max(1e-9);
                    (x / r, y / r, false)
                }
            }
            Self::Aeqd { lat0, .. } => {
                let (s0, c0) = lat0.to_radians().sin_cos();
                let ((sp, cp), (sl, cl)) = (p.sin_cos(), l.sin_cos());
                let (x, y) = (cp * sl, c0 * sp - s0 * cp * cl);
                let r = x.hypot(y);
                let k = if r < 1e-12 { 1.0 } else { r.atan2(s0 * sp + c0 * cp * cl) / r };
                (x * k, y * k, true)
            }
            Self::Polar { south, .. } => {
                let g = if south { -1.0 } else { 1.0 };
                let r = 2.0 / half((p * g).max(-1.4));
                let (s, c) = l.sin_cos();
                (r * s, -r * c * g, true)
            }
            Self::EqualEarth { .. } => {
                let m = 3f64.sqrt() * 0.5;
                let t = (m * p.sin()).asin();
                let (t2, t6) = (t * t, t.powi(6));
                (l * t.cos() / (m * (EE[0] + 3.0 * EE[1] * t2 + t6 * (7.0 * EE[2] + 9.0 * EE[3] * t2))), t * (EE[0] + EE[1] * t2 + t6 * (EE[2] + EE[3] * t2)), true)
            }
        }
    }
    pub fn inverse(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        use std::f64::consts::{FRAC_PI_2, PI};
        let (l, p) = match *self {
            Self::Lambert { n, f, .. } => {
                let g = n.signum();
                let r = x.hypot(y) * g;
                let a = (g * x).atan2(-g * y);
                (a / n, 2.0 * (f / r).powf(1.0 / n).atan() - FRAC_PI_2)
            }
            Self::Mercator { .. } => (x, 2.0 * y.exp().atan() - FRAC_PI_2),
            Self::Geographic { .. } => (x, y),
            Self::Globe { lat0, .. } => {
                let r = x.hypot(y);
                if r > 1.0 { return None }
                if r < 1e-12 { return Some((0.0, lat0)) }
                let (s0, c0) = lat0.to_radians().sin_cos();
                let c = (1.0 - r * r).sqrt();
                (x.atan2(c * c0 - y * s0), (c * s0 + y * c0).asin())
            }
            Self::Aeqd { lat0, .. } => {
                let r = x.hypot(y);
                if r > PI { return None }
                if r < 1e-12 { return Some((0.0, lat0)) }
                let ((s0, c0), (s, c)) = (lat0.to_radians().sin_cos(), r.sin_cos());
                ((x * s).atan2(r * c0 * c - y * s0 * s), (c * s0 + y * s * c0 / r).clamp(-1.0, 1.0).asin())
            }
            Self::Polar { south, .. } => {
                let g = if south { -1.0 } else { 1.0 };
                (x.atan2(-y * g), g * (FRAC_PI_2 - 2.0 * (x.hypot(y) * 0.5).atan()))
            }
            Self::EqualEarth { .. } => {
                let m = 3f64.sqrt() * 0.5;
                let mut t = y / EE[0];
                for _ in 0..8 {
                    let (t2, t6) = (t * t, t.powi(6));
                    t -= (t * (EE[0] + EE[1] * t2 + t6 * (EE[2] + EE[3] * t2)) - y) / (EE[0] + 3.0 * EE[1] * t2 + t6 * (7.0 * EE[2] + 9.0 * EE[3] * t2));
                }
                let s = t.sin() / m;
                if !(s.abs() <= 1.0) { return None }
                let (t2, t6) = (t * t, t.powi(6));
                (m * x * (EE[0] + 3.0 * EE[1] * t2 + t6 * (7.0 * EE[2] + 9.0 * EE[3] * t2)) / t.cos(), s.asin())
            }
        };
        (l.abs() <= PI + 1e-9 && p.abs() <= FRAC_PI_2 + 1e-9).then(|| (l.to_degrees(), p.to_degrees()))
    }
}

#[derive(Clone, Debug)]
pub struct View {
    pub proj: Projection,
    pub w: usize,
    pub h: usize,
    x0: f64,
    y0: f64,
    /// Pixels in one earth radius.
    pub k: f64,
    /// West and east (degrees from the middle meridian), south and north of what is in the picture.
    pub reach: [f64; 4],
}

impl View {
    /// A map of `w` by `h` pixels that shows all of `bounds` (west, east, south, north), and more of the earth on the
    /// sides where the picture's shape leaves room, so there is no empty margin.
    pub fn new(proj: Projection, bounds: [f64; 4], w: usize, h: usize) -> Result<Self, String> {
        let [west, east, south, north] = bounds;
        if !(west < east && south < north && w > 1 && h > 1) { return Err(format!("a map needs west < east, south < north and a size, got {bounds:?} {w} x {h}")) }
        let (mut a, mut b) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        for i in 0..=40 {
            for j in 0..=40 {
                if i % 40 != 0 && j % 40 != 0 { continue }
                let lon = west + (east - west) * f64::from(i) / 40.0 - proj.lon0();
                let (x, y, _) = proj.forward(lon, south + (north - south) * f64::from(j) / 40.0);
                a = [a[0].min(x), a[1].min(y)];
                b = [b[0].max(x), b[1].max(y)];
            }
        }
        if matches!(proj, Projection::Globe { .. }) { a = [-1.0, -1.0]; b = [1.0, 1.0] }
        let k = (w as f64 / (b[0] - a[0])).min(h as f64 / (b[1] - a[1]));
        let (x0, y0) = ((a[0] + b[0]) * 0.5 - w as f64 * 0.5 / k, (a[1] + b[1]) * 0.5 + h as f64 * 0.5 / k);
        let mut v = Self { proj, w, h, x0, y0, k, reach: [0.0; 4] };
        v.reach = v.find_reach();
        Ok(v)
    }
    /// A map with its left and upper edge and its scale (pixels in one earth radius) given in the projection's own plane.
    pub fn exact(proj: Projection, corner: [f64; 2], k: f64, w: usize, h: usize) -> Self {
        let mut v = Self { proj, w, h, x0: corner[0], y0: corner[1], k, reach: [0.0; 4] };
        v.reach = v.find_reach();
        v
    }
    /// Where the projection's own plane (`Projection::forward`, in earth radii) lies in the picture: left edge, upper edge, pixels a radius.
    pub fn corner(&self) -> (f64, f64, f64) { (self.x0, self.y0, self.k) }
    fn find_reach(&self) -> [f64; 4] {
        let mut r = [f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY];
        let mut lost = false;
        for i in 0..=64 {
            for j in 0..=64 {
                match self.inverse(self.w as f64 * f64::from(i) / 64.0, self.h as f64 * f64::from(j) / 64.0) {
                    Some((l, p)) => r = [r[0].min(l), r[1].max(l), r[2].min(p), r[3].max(p)],
                    None => lost = true,
                }
            }
        }
        for (pole, near) in [(90.0, r[3] > 80.0), (-90.0, r[2] < -80.0)] {
            let (x, y, front) = self.forward(0.0, pole);
            if front && near && x >= 0.0 && y >= 0.0 && x <= self.w as f64 && y <= self.h as f64 {
                r = [-180.0, 180.0, r[2].min(pole), r[3].max(pole)];
            }
        }
        if lost && matches!(self.proj, Projection::Globe { .. } | Projection::EqualEarth { .. }) { return [-180.0, 180.0, -90.0, 90.0] }
        let (a, b) = ((r[1] - r[0]) * 0.03, (r[3] - r[2]) * 0.03);
        [r[0] - a, r[1] + a, r[2] - b, r[3] + b]
    }
    /// The pixel of a place, from its longitude counted from the middle meridian.
    #[inline]
    pub fn forward(&self, dlon: f64, lat: f64) -> (f64, f64, bool) {
        let (x, y, front) = self.proj.forward(dlon, lat);
        ((x - self.x0) * self.k, (self.y0 - y) * self.k, front)
    }
    /// The pixel of the projection's own origin: the middle of the globe.
    pub fn forward_centre(&self) -> (f64, f64) { (-self.x0 * self.k, self.y0 * self.k) }
    /// The pixel of a place from its ordinary longitude; none on the far side of the globe.
    pub fn place(&self, lon: f64, lat: f64) -> Option<(f64, f64)> {
        let d = (lon - self.proj.lon0() + 180.0).rem_euclid(360.0) - 180.0;
        let (x, y, front) = self.forward(d, lat);
        front.then_some((x, y))
    }
    /// Longitude from the middle meridian and latitude at a pixel position.
    #[inline]
    pub fn inverse(&self, px: f64, py: f64) -> Option<(f64, f64)> { self.proj.inverse(self.x0 + px / self.k, self.y0 - py / self.k) }

    /// Degrees of latitude in one pixel at the middle of the map.
    pub fn degrees(&self) -> f64 {
        let (x, y) = (self.w as f64 * 0.5, self.h as f64 * 0.5);
        match (self.inverse(x, y - 0.5), self.inverse(x, y + 0.5)) {
            (Some(a), Some(b)) => {
                let c = ((a.1 + b.1) * 0.5).to_radians().cos();
                (a.1 - b.1).hypot((a.0 - b.0) * c)
            }
            _ => (1.0 / self.k).to_degrees(),
        }
    }
    pub fn km(&self) -> f64 { self.degrees() * 111.195 }

    /// Which way is north at a pixel: the turn, in radians clockwise, from up.
    pub fn north(&self, dlon: f64, lat: f64) -> f64 {
        let (a, b) = (self.forward(dlon, lat - 0.01), self.forward(dlon, lat + 0.01));
        (b.0 - a.0).atan2(a.1 - b.1)
    }
}

fn torn(jump: f64, a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> bool { (a[0] - b[0]).abs().max((a[0] - c[0]).abs()).max((a[0] - d[0]).abs()) > jump }

/// A smooth function of the pixel position, known exactly on a lattice and read between by straight lines. The lattice is
/// made finer until its squares agree with the function to `tolerance` at their middles; the few that do not (the rim
/// of the globe, a seam such as the date line, where nodes differ by more than `jump`) are worked out point by point.
pub struct Lattice { step: usize, nx: usize, nodes: Vec<[f64; 2]>, exact: Vec<bool> }

impl Lattice {
    pub fn new(w: usize, h: usize, tolerance: f64, jump: f64, f: impl Fn(f64, f64) -> Option<[f64; 2]> + Sync) -> Self {
        let mut step = 32;
        loop {
            let (nx, ny) = (w / step + 2, h / step + 2);
            let at = |i: usize, j: usize| f((i * step) as f64, (j * step) as f64).unwrap_or([f64::NAN; 2]);
            let nodes: Vec<[f64; 2]> = (0..nx * ny).into_par_iter().with_min_len(256).map(|k| at(k % nx, k / nx)).collect();
            let exact: Vec<bool> = (0..nx * ny).into_par_iter().with_min_len(256).map(|k| {
                let (i, j) = (k % nx, k / nx);
                if i + 1 == nx || j + 1 == ny { return false }
                let q = |a, b| nodes[(j + b) * nx + i + a];
                let (a, b, c, d) = (q(0, 0), q(1, 0), q(0, 1), q(1, 1));
                if torn(jump, a, b, c, d) { return true }
                // The middle, and the middles of two sides: a saddle hides from the first alone.
                let (x, y, s) = ((i * step) as f64, (j * step) as f64, step as f64);
                let miss = |m: Option<[f64; 2]>, g: &dyn Fn(usize) -> f64| m.is_some_and(|m| (0..2).any(|e| !((g(e) - m[e]).abs() <= tolerance)));
                miss(f(x + s * 0.5, y + s * 0.5), &|e| (a[e] + b[e] + c[e] + d[e]) * 0.25)
                    || miss(f(x + s * 0.5, y), &|e| (a[e] + b[e]) * 0.5) || miss(f(x, y + s * 0.5), &|e| (a[e] + c[e]) * 0.5)
            }).collect();
            let bad = exact.iter().filter(|e| **e).count();
            if step <= 4 || bad * 40 <= exact.len() { return Self { step, nx, nodes, exact } }
            step /= 2;
        }
    }
    /// The function at `x + sx`, `y + sy`; none where the lattice has a hole.
    pub fn at(&self, x: usize, y: usize, sx: f64, sy: f64) -> Option<[f64; 2]> {
        let s = self.step;
        let (u, v) = (((x % s) as f64 + sx) / s as f64, ((y % s) as f64 + sy) / s as f64);
        let q = |a: usize, b: usize| self.nodes[(y / s + b) * self.nx + x / s + a];
        let (a, b, c, d) = (q(0, 0), q(1, 0), q(0, 1), q(1, 1));
        if self.exact[y / s * self.nx + x / s] { return None }
        let m = |e: usize| { let (l, r) = (a[e] + (c[e] - a[e]) * v, b[e] + (d[e] - b[e]) * v); l + (r - l) * u };
        let p = [m(0), m(1)];
        (p[0] + p[1]).is_finite().then_some(p)
    }
    /// The function along pixel row `y` (at position `y + sy`, columns at `x + sx`), one pair a pixel.
    pub fn row(&self, y: usize, sx: f64, sy: f64, out: &mut [[f32; 2]], f: impl Fn(f64, f64) -> Option<[f64; 2]>) {
        let s = self.step as f64;
        let j = y / self.step;
        let v = ((y % self.step) as f64 + sy) / s;
        for (i, cell) in out.chunks_mut(self.step).enumerate() {
            let q = |a: usize, b: usize| self.nodes[(j + b) * self.nx + i + a];
            let (a, b, c, d) = (q(0, 0), q(1, 0), q(0, 1), q(1, 1));
            let l = [a[0] + (c[0] - a[0]) * v, a[1] + (c[1] - a[1]) * v];
            let r = [b[0] + (d[0] - b[0]) * v, b[1] + (d[1] - b[1]) * v];
            if (l[0] + r[0]).is_finite() && !self.exact[j * self.nx + i] {
                let g = [(r[0] - l[0]) / s, (r[1] - l[1]) / s];
                for (x, o) in cell.iter_mut().enumerate() {
                    let u = x as f64 + sx;
                    *o = [(l[0] + g[0] * u) as f32, (l[1] + g[1] * u) as f32];
                }
            } else {
                for (x, o) in cell.iter_mut().enumerate() {
                    let p = f((i * self.step + x) as f64 + sx, y as f64 + sy).unwrap_or([f64::NAN; 2]);
                    *o = [p[0] as f32, p[1] as f32];
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn every_projection_comes_back() {
        for p in [Projection::lambert(28.0, 45.0, -97.0), Projection::lambert(-40.0, -25.0, 150.0), Projection::Mercator { lon0: 10.0 },
                  Projection::Globe { lat0: 30.0, lon0: -80.0 }, Projection::Polar { south: false, lon0: 0.0 }, Projection::Polar { south: true, lon0: 0.0 }, Projection::EqualEarth { lon0: 0.0 }, Projection::Aeqd { lat0: 28.54, lon0: -80.6 }] {
            let lat = if matches!(p, Projection::Polar { south: true, .. }) { -70.0 } else if matches!(p, Projection::Lambert { n, .. } if n < 0.0) { -30.0 } else { 33.0 };
            let (x, y, _) = p.forward(12.5, lat);
            let (l, b) = p.inverse(x, y).unwrap();
            assert!((l - 12.5).abs() < 1e-9 && (b - lat).abs() < 1e-9, "{p:?} {l} {b}");
        }
    }
}

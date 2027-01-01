//! Reading the fields of an output file: grid, updraft helicity, vorticity of the lowest level, averages.
//!
//! Every rotation here counts in one sense: `turn` is +1 for a grid of the northern half of the globe and -1 for the
//! southern one, so positive is what a cyclone does there, and a storm that turns the other way is looked for in the
//! same fields with its sign.

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use netcrust::{File, NcSliceInfo, NcSliceInfoElem};

pub const KM_PER_DEGREE: f64 = 111.2;
/// Updraft helicity is averaged over a square this wide, so that a number means the same storm at 1 km and at 3 km.
pub const SMOOTH_KM: f64 = 3.0;
/// The outermost cells, the boundary zone of a forecast, are not searched.
pub const EDGE_CELLS: usize = 10;
/// So near the edge of a moving nest a vortex can be made by the edge: it is never the strongest one, and not followed.
pub const VORTEX_EDGE_CELLS: usize = 25;
/// 1/s as a 1 km mean: a strong vortex at the ground in a run of a few hundred metres.
pub const VORTEX_LEAST: f64 = 0.02;
/// What is asked for of a rotating updraft in a nest, m2/s2 (3 km mean) at least and at most, and of its updraft, m/s.
pub const ALIVE_UH: (f64, f64) = (30.0, 50.0);
pub const ALIVE_UPDRAFT: f64 = 10.0;

// --- times ---

fn days(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    era * 146_097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719_468
}

/// Seconds since 1970 of `2024-05-25T21:00:00Z`; a blank or `_` for the T, no seconds and no Z are taken too.
pub fn parse_time(text: &str) -> Option<f64> {
    let digits: Vec<i64> = text
        .trim()
        .trim_end_matches(['Z', 'z'])
        .split(['-', 'T', 't', ' ', '_', ':'])
        .map(|part| part.parse().ok())
        .collect::<Option<_>>()?;
    let [y, m, d, rest @ ..] = digits.as_slice() else { return None };
    let part = |n: usize| rest.get(n).copied().unwrap_or(0);
    let good = (1..=12).contains(m) && (1..=31).contains(d) && (0..24).contains(&part(0)) && (0..60).contains(&part(1)) && (0..61).contains(&part(2));
    (good && rest.len() <= 3).then(|| (days(*y, *m, *d) * 86_400 + part(0) * 3600 + part(1) * 60 + part(2)) as f64)
}

pub fn iso(t: f64) -> String {
    let t = t.round() as i64;
    let (z, s) = (t.div_euclid(86_400) + 719_468, t.rem_euclid(86_400));
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{:02}T{:02}:{:02}:{:02}Z", doy - (153 * mp + 2) / 5 + 1, s / 3600, s / 60 % 60, s % 60)
}

/// `23:05`, for a sentence.
pub fn clock(t: f64) -> String {
    iso(t)[11..16].to_string()
}

/// The time in the name of an output file (`wrfout_d02_2024-05-25_22_01_00`, with `:` too).
pub fn frame_time(path: &Path) -> Option<f64> {
    let name = path.file_name()?.to_str()?;
    let stamp = name.strip_prefix("wrfout_d")?.get(3..)?;
    (stamp.len() == 19).then(|| parse_time(stamp)).flatten()
}

// --- planes ---

/// A horizontal field, rows from south to north.
#[derive(Clone, Debug)]
pub struct Plane {
    pub nx: usize,
    pub ny: usize,
    pub v: Vec<f32>,
}

impl Plane {
    pub fn new(nx: usize, ny: usize) -> Self {
        Plane { nx, ny, v: vec![0.0; nx * ny] }
    }

    #[inline]
    pub fn at(&self, i: usize, j: usize) -> f64 {
        f64::from(self.v[j * self.nx + i])
    }

    pub fn map(&self, change: impl Fn(f32) -> f32) -> Plane {
        Plane { nx: self.nx, ny: self.ny, v: self.v.iter().map(|&v| change(v)).collect() }
    }

    pub fn raise(&mut self, other: &Plane) {
        for (a, b) in self.v.iter_mut().zip(&other.v) {
            *a = a.max(*b);
        }
    }

    /// The largest value and its cell.
    pub fn top(&self) -> (f64, usize, usize) {
        let mut best = (f32::NEG_INFINITY, 0);
        for (n, &v) in self.v.iter().enumerate() {
            if v > best.0 {
                best = (v, n);
            }
        }
        (f64::from(best.0), best.1 % self.nx, best.1 / self.nx)
    }

    /// The mean over a square of `size` (odd) cells; beyond the edge its value goes on.
    pub fn mean(&self, size: usize) -> Plane {
        if size <= 1 {
            return self.clone();
        }
        let across = running_mean(&self.v, self.nx, self.ny, size);
        // The other way over the turned field, so both passes run along the memory
        let turned = turn_over(&across, self.nx, self.ny);
        let both = running_mean(&turned, self.ny, self.nx, size);
        Plane { nx: self.nx, ny: self.ny, v: turn_over(&both, self.ny, self.nx) }
    }

    /// The largest value of a square of `size` (odd) cells.
    pub fn highest(&self, size: usize) -> Plane {
        let across = running_top(&self.v, self.nx, self.ny, size);
        let turned = turn_over(&across, self.nx, self.ny);
        let both = running_top(&turned, self.ny, self.nx, size);
        Plane { nx: self.nx, ny: self.ny, v: turn_over(&both, self.ny, self.nx) }
    }

    pub fn clear_edge(&mut self, cells: usize) {
        for j in 0..self.ny {
            for i in 0..self.nx {
                if i < cells || j < cells || i + cells >= self.nx || j + cells >= self.ny {
                    self.v[j * self.nx + i] = 0.0;
                }
            }
        }
    }

    /// The strongest value within `radius` cells of a place, 0 outside the grid.
    pub fn near(&self, x: f64, y: f64, radius: f64) -> f64 {
        let mut most: Option<f64> = None;
        let (i0, i1) = ((x - radius).max(0.0) as usize, (x + radius + 2.0).clamp(0.0, self.nx as f64) as usize);
        let (j0, j1) = ((y - radius).max(0.0) as usize, (y + radius + 2.0).clamp(0.0, self.ny as f64) as usize);
        let far = radius.max(1.0).powi(2);
        for j in j0..j1 {
            for i in i0..i1 {
                if (i as f64 - x).powi(2) + (j as f64 - y).powi(2) <= far {
                    most = Some(most.map_or(self.at(i, j), |m| m.max(self.at(i, j))));
                }
            }
        }
        most.unwrap_or(0.0)
    }

    /// The cells that are the highest of the square of `size` cells around them, from `least` on, highest first.
    pub fn peaks(&self, size: usize, least: f64) -> Vec<(f64, usize, usize)> {
        let highest = self.highest(size);
        let mut found: Vec<_> = (0..self.v.len())
            .filter(|&n| f64::from(self.v[n]) >= least && self.v[n] == highest.v[n])
            .map(|n| (f64::from(self.v[n]), n % self.nx, n / self.nx))
            .collect();
        found.sort_by(|a, b| b.0.total_cmp(&a.0).then(b.1.cmp(&a.1)).then(b.2.cmp(&a.2)));
        found
    }

    /// The cells with at least `least` that are joined to (i, j), side by side or, with `corners`, also over a corner.
    pub fn joined(&self, i: usize, j: usize, least: f64, corners: bool) -> Vec<(usize, usize)> {
        let (mut seen, mut wait, mut cells) = (vec![false; self.v.len()], vec![(i, j)], Vec::new());
        if self.at(i, j) < least {
            return cells;
        }
        seen[j * self.nx + i] = true;
        while let Some((i, j)) = wait.pop() {
            cells.push((i, j));
            for (di, dj) in [(-1i64, 0i64), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)] {
                if di != 0 && dj != 0 && !corners {
                    continue;
                }
                let (a, b) = (i as i64 + di, j as i64 + dj);
                if a < 0 || b < 0 || a >= self.nx as i64 || b >= self.ny as i64 {
                    continue;
                }
                let n = b as usize * self.nx + a as usize;
                if !seen[n] && f64::from(self.v[n]) >= least {
                    seen[n] = true;
                    wait.push((a as usize, b as usize));
                }
            }
        }
        cells
    }

    pub fn cut(&self, part: &Part) -> Plane {
        let mut v = Vec::with_capacity(part.cells());
        for j in part.j0..part.j1 {
            v.extend_from_slice(&self.v[j * self.nx + part.i0..j * self.nx + part.i1]);
        }
        Plane { nx: part.nx(), ny: part.ny(), v }
    }
}

fn turn_over(v: &[f32], nx: usize, ny: usize) -> Vec<f32> {
    let mut out = vec![0.0; v.len()];
    for (j, row) in v.chunks_exact(nx).enumerate() {
        for (i, &value) in row.iter().enumerate() {
            out[i * ny + j] = value;
        }
    }
    out
}

fn running_mean(v: &[f32], nx: usize, ny: usize, size: usize) -> Vec<f32> {
    let (half, mut out) = (size / 2, vec![0.0; nx * ny]);
    for (row, to) in v.chunks_exact(nx).zip(out.chunks_exact_mut(nx)) {
        let value = |i: i64| f64::from(row[i.clamp(0, nx as i64 - 1) as usize]);
        let mut sum: f64 = (-(half as i64)..=half as i64).map(value).sum();
        for i in 0..nx {
            to[i] = (sum / size as f64) as f32;
            sum += value((i + half + 1) as i64) - value(i as i64 - half as i64);
        }
    }
    out
}

fn running_top(v: &[f32], nx: usize, ny: usize, size: usize) -> Vec<f32> {
    let (half, mut out) = (size / 2, vec![0.0; nx * ny]);
    for (row, to) in v.chunks_exact(nx).zip(out.chunks_exact_mut(nx)) {
        for i in 0..nx {
            to[i] = row[i.saturating_sub(half)..(i + half + 1).min(nx)].iter().copied().fold(f32::NEG_INFINITY, f32::max);
        }
    }
    out
}

/// A width as an odd number of cells: the mean over an even number moves everything by half a cell.
pub fn odd_cells(width_km: f64, dx_km: f64) -> usize {
    2 * ((width_km / dx_km - 1.0) / 2.0).round_ties_even().max(0.0) as usize + 1
}

/// Updraft helicity as its [`SMOOTH_KM`] mean, the boundary zone left out.
pub fn smooth_uh(field: &Plane, dx_km: f64) -> Plane {
    let mut field = field.mean(odd_cells(SMOOTH_KM, dx_km));
    field.clear_edge(EDGE_CELLS.min(field.nx.min(field.ny) / 8));
    field
}

/// A part of a grid: rows j0..j1, columns i0..i1.
#[derive(Clone, Debug, PartialEq)]
pub struct Part {
    pub i0: usize,
    pub i1: usize,
    pub j0: usize,
    pub j1: usize,
}

impl Part {
    pub fn nx(&self) -> usize {
        self.i1 - self.i0
    }
    pub fn ny(&self) -> usize {
        self.j1 - self.j0
    }
    pub fn cells(&self) -> usize {
        self.nx() * self.ny()
    }
    /// The square `far` cells around a place, None when it is not on the grid.
    pub fn around(x: f64, y: f64, far: usize, nx: usize, ny: usize) -> Option<Part> {
        let far = far as f64;
        let low = |at: f64| (at - far).max(0.0) as usize;
        let high = |at: f64, n: usize| (at + far + 2.0).clamp(0.0, n as f64) as usize;
        let part = Part { i0: low(x), i1: high(x, nx), j0: low(y), j1: high(y, ny) };
        (part.i1 >= part.i0 + 3 && part.j1 >= part.j0 + 3).then_some(part)
    }
}

// --- the grid ---

/// The latitudes and longitudes of a grid; x and y are cells from 0, between two cells too.
#[derive(Clone, Debug)]
pub struct Grid {
    pub nx: usize,
    pub ny: usize,
    pub dx_km: f64,
    lat: Vec<f64>,
    /// Goes on past 180 over the date line instead of jumping.
    lon: Vec<f64>,
}

pub fn wrap(lon: f64) -> f64 {
    (lon + 180.0).rem_euclid(360.0) - 180.0
}

impl Grid {
    pub fn new(lat: &Plane, lon: &Plane, dx_km: f64) -> Self {
        let (nx, ny) = (lat.nx, lat.ny);
        let middle = lon.at(nx / 2, ny / 2);
        Grid {
            nx,
            ny,
            dx_km,
            lat: lat.v.iter().map(|&v| f64::from(v)).collect(),
            lon: lon.v.iter().map(|&v| middle + wrap(f64::from(v) - middle)).collect(),
        }
    }

    pub fn south(&self) -> bool {
        self.lat.iter().sum::<f64>() < 0.0
    }

    pub fn cell(&self, i: usize, j: usize) -> (f64, f64) {
        (self.lat[j * self.nx + i], wrap(self.lon[j * self.nx + i]))
    }

    /// (lat, lon) of a place; outside the grid it goes on with the spacing at the edge.
    pub fn latlon(&self, x: f64, y: f64) -> (f64, f64) {
        let i = (x.floor().max(0.0) as usize).min(self.nx - 2);
        let j = (y.floor().max(0.0) as usize).min(self.ny - 2);
        let (a, b, n) = (x - i as f64, y - j as f64, j * self.nx + i);
        let of = |f: &[f64]| {
            (1.0 - b) * ((1.0 - a) * f[n] + a * f[n + 1]) + b * ((1.0 - a) * f[n + self.nx] + a * f[n + self.nx + 1])
        };
        (of(&self.lat), wrap(of(&self.lon)))
    }

    /// The (x, y) of a latitude and longitude, also when it is outside.
    pub fn place(&self, lat: f64, lon: f64) -> (f64, f64) {
        let middle = self.lon[self.ny / 2 * self.nx + self.nx / 2];
        let (lon, scale) = (middle + wrap(lon - middle), lat.to_radians().cos());
        let mut best = (f64::INFINITY, 0);
        for (n, (a, o)) in self.lat.iter().zip(&self.lon).enumerate() {
            let off = (a - lat).powi(2) + ((o - lon) * scale).powi(2);
            if off < best.0 {
                best = (off, n);
            }
        }
        let (mut x, mut y) = ((best.1 % self.nx) as f64, (best.1 / self.nx) as f64);
        for _ in 0..3 {
            let here = self.latlon(x, y);
            let ((xe, xn), (ye, yn)) = self.axes(x, y);
            let (e, n) = (wrap(lon - here.1) * scale * KM_PER_DEGREE, (lat - here.0) * KM_PER_DEGREE);
            let det = xe * yn - ye * xn;
            if det.abs() < 1e-12 {
                break;
            }
            x += (e * yn - ye * n) / det;
            y += (xe * n - e * xn) / det;
        }
        (x, y)
    }

    pub fn holds(&self, x: f64, y: f64) -> bool {
        (-0.5..=self.nx as f64 - 0.5).contains(&x) && (-0.5..=self.ny as f64 - 0.5).contains(&y)
    }

    /// (km east, km north) of one cell along x, and of one along y, at a place.
    fn axes(&self, x: f64, y: f64) -> ((f64, f64), (f64, f64)) {
        let i = (x.max(0.0) as usize).min(self.nx - 2);
        let j = (y.max(0.0) as usize).min(self.ny - 2);
        let n = j * self.nx + i;
        let scale = self.lat[n].to_radians().cos() * KM_PER_DEGREE;
        let to = |m: usize| ((self.lon[m] - self.lon[n]) * scale, (self.lat[m] - self.lat[n]) * KM_PER_DEGREE);
        (to(n + 1), to(n + self.nx))
    }

    /// A direction along the grid (or a wind on it) as true east and north: the grid turned by its angle at the place.
    pub fn to_earth(&self, x: f64, y: f64, u: f64, v: f64) -> (f64, f64) {
        let (along, up) = self.axes(x, y);
        // The mean of what both axes say: a cell's edges are known to a few digits only
        let angle = (along.1.atan2(along.0).sin() - up.0.atan2(up.1).sin()).atan2(along.1.atan2(along.0).cos() + up.0.atan2(up.1).cos());
        (u * angle.cos() - v * angle.sin(), u * angle.sin() + v * angle.cos())
    }

    /// How far a place is from the nearest edge, km, and which edge that is.
    pub fn edge(&self, x: f64, y: f64) -> (f64, &'static str) {
        let sides = [(x, "west"), (y, "south"), (self.nx as f64 - 1.0 - x, "east"), (self.ny as f64 - 1.0 - y, "north")];
        let least = sides.into_iter().min_by(|a, b| a.0.total_cmp(&b.0)).unwrap_or((0.0, "west"));
        (least.0 * self.dx_km, least.1)
    }
}

pub const COMPASS: [&str; 16] =
    ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"];

pub fn compass(east: f64, north: f64) -> &'static str {
    COMPASS[(east.atan2(north).to_degrees() / 22.5).round().rem_euclid(16.0) as usize % 16]
}

/// (km east, km north) from a to b, both (lat, lon).
pub fn apart(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    (wrap(b.1 - a.1) * KM_PER_DEGREE * ((a.0 + b.0) / 2.0).to_radians().cos(), (b.0 - a.0) * KM_PER_DEGREE)
}

/// A place so far (km east, km north) from another one.
pub fn moved(from: (f64, f64), km: (f64, f64)) -> (f64, f64) {
    (from.0 + km.1 / KM_PER_DEGREE, wrap(from.1 + km.0 / (KM_PER_DEGREE * from.0.to_radians().cos())))
}

// --- one output file ---

pub struct Frame {
    file: File,
    pub nx: usize,
    pub ny: usize,
    /// Layers of the model; heights and the vertical wind have one level more.
    pub nz: usize,
    pub dx: f64,
}

/// What the winds of an output time say. Helicity is that of rising air, net of what turns the other way.
pub struct State {
    pub uh25: Plane,
    pub uh03: Plane,
    /// The 0-6 km mean wind along the grid, m/s.
    pub u06: Plane,
    pub v06: Plane,
    pub w: Plane,
    /// Vorticity of the lowest level.
    pub ground: Plane,
}

fn clean(v: f64) -> f32 {
    if v.is_finite() && v.abs() < 1e10 { v as f32 } else { 0.0 }
}

impl Frame {
    /// Err with the reason when the file cannot be read, also when it is not whole.
    pub fn open(path: &Path) -> Result<Frame, String> {
        let file = netcrust::open(path).map_err(|e| e.to_string())?;
        let size = |name: &str| file.dimension(name).map(|d| d.len()).filter(|n| *n > 1).ok_or(format!("it has no dimension {name}"));
        let (nx, ny, nz) = (size("west_east")?, size("south_north")?, size("bottom_top")?);
        let dx = file.attribute("DX").and_then(|a| a.as_f64()).filter(|dx| *dx > 0.0).ok_or("it has no DX")?;
        Ok(Frame { file, nx, ny, nz, dx })
    }

    pub fn has(&self, name: &str) -> bool {
        self.file.variable(name).is_some()
    }

    fn values(&self, name: &str, selection: Vec<NcSliceInfoElem>) -> Result<Vec<f32>, String> {
        let wanted: u64 = selection.iter().map(|s| if let NcSliceInfoElem::Slice { start, end, .. } = s { end - start } else { 1 }).product();
        let array = self.file.read_array_f64_slice(name, &NcSliceInfo { selections: selection }).map_err(|e| format!("{name}: {e}"))?;
        if array.len() as u64 != wanted {
            return Err(format!("{name} has {} values, not {wanted}", array.len()));
        }
        Ok(array.values().iter().map(|&v| clean(v)).collect())
    }

    pub fn plane(&self, name: &str) -> Result<Plane, String> {
        let v = self.values(name, vec![NcSliceInfoElem::Index(0), all(0, self.ny), all(0, self.nx)])?;
        Ok(Plane { nx: self.nx, ny: self.ny, v })
    }

    /// Levels from `k0` to before `k1` of a part of the grid, with `more` columns or rows on a staggered grid.
    pub fn levels(&self, name: &str, k0: usize, k1: usize, part: &Part, more: (usize, usize)) -> Result<Vec<f32>, String> {
        self.values(name, vec![NcSliceInfoElem::Index(0), all(k0, k1), all(part.j0, part.j1 + more.1), all(part.i0, part.i1 + more.0)])
    }

    pub fn whole(&self) -> Part {
        Part { i0: 0, i1: self.nx, j0: 0, j1: self.ny }
    }

    pub fn grid(&self) -> Result<Grid, String> {
        Ok(Grid::new(&self.plane("XLAT")?, &self.plane("XLONG")?, self.dx / 1000.0))
    }

    /// The strongest reflectivity of each column.
    pub fn echo(&self) -> Result<Plane, String> {
        for name in ["REFD_MAX", "REFD_COM", "REFL_COM"] {
            if self.has(name) {
                return self.plane(name);
            }
        }
        let mut most = Plane::new(self.nx, self.ny);
        if self.has("REFL_10CM") {
            let all = self.levels("REFL_10CM", 0, self.nz, &self.whole(), (0, 0))?;
            for level in all.chunks_exact(self.nx * self.ny) {
                for (a, b) in most.v.iter_mut().zip(level) {
                    *a = a.max(*b);
                }
            }
        }
        Ok(most)
    }

    /// The vorticity of the lowest level alone, 1/s.
    pub fn ground_vorticity(&self, turn: f64) -> Result<Plane, String> {
        let part = self.whole();
        let u = centred_u(&self.levels("U", 0, 1, &part, (1, 0))?, self.nx);
        let v = centred_v(&self.levels("V", 0, 1, &part, (0, 1))?, self.nx);
        let mut out = Plane::new(self.nx, self.ny);
        spin(&u, &v, self.nx, self.ny, self.dx, turn, &mut out.v);
        Ok(out)
    }

    /// Updraft helicity of 2 to 5 and of 0 to 3 km above the ground, the wind up to 6 km, the updraft and the vorticity of
    /// the lowest level, in a part of the grid. `levels`: how many a file of this run needed before (nz + 1 at first);
    /// `base`: PHB when it is known, of a grid that stays and of all of it.
    pub fn state(&self, part: &Part, turn: f64, levels: &AtomicUsize, base: Option<&[f32]>) -> Result<State, String> {
        let (nx, ny) = (part.nx(), part.ny());
        let cells = nx * ny;
        let mut count = levels.load(Ordering::Relaxed).clamp(2, self.nz + 1);
        let (mut height, top) = loop {
            let mut height = match base {
                Some(base) => base[..count * cells].to_vec(),
                None => self.levels("PHB", 0, count, part, (0, 0))?,
            };
            for (h, p) in height.iter_mut().zip(self.levels("PH", 0, count, part, (0, 0))?) {
                *h = (*h + p) / 9.81;
            }
            // The first level that is above 6 km everywhere, asked in every eighth cell
            let above = |k: usize| {
                (0..ny).step_by(8).all(|j| (0..nx).step_by(8).all(|i| {
                    let n = j * nx + i;
                    height[k * cells + n] - height[n] > 6000.0
                }))
            };
            if let Some(top) = (1..count).find(|&k| above(k)) {
                break (height, top);
            }
            if count == self.nz + 1 {
                break (height, self.nz);
            }
            count = self.nz + 1;
        };
        levels.store((top + 2).min(self.nz + 1), Ordering::Relaxed);
        let ground: Vec<f32> = height[..cells].to_vec();
        for level in height.chunks_exact_mut(cells) {
            for (h, g) in level.iter_mut().zip(&ground) {
                *h -= g;
            }
        }
        let w = self.levels("W", 0, top + 1, part, (0, 0))?;
        let (u, v) = (self.levels("U", 0, top, part, (1, 0))?, self.levels("V", 0, top, part, (0, 1))?);
        let plane = || Plane::new(nx, ny);
        let mut out = State { uh25: plane(), uh03: plane(), u06: plane(), v06: plane(), w: plane(), ground: plane() };
        let (mut weight, mut turning) = (vec![0.0f32; cells], vec![0.0f32; cells]);
        for k in 0..=top {
            for (most, w) in out.w.v.iter_mut().zip(&w[k * cells..]) {
                *most = most.max(*w);
            }
            if k == top {
                break;
            }
            let u = centred_u(&u[k * (nx + 1) * ny..(k + 1) * (nx + 1) * ny], nx);
            let v = centred_v(&v[k * nx * (ny + 1)..(k + 1) * nx * (ny + 1)], nx);
            spin(&u, &v, nx, ny, self.dx, turn, &mut turning);
            if k == 0 {
                out.ground.v.copy_from_slice(&turning);
            }
            for n in 0..cells {
                let (below, above) = (height[k * cells + n], height[(k + 1) * cells + n]);
                let deep = if above <= 6500.0 { above - below } else { 0.0 };
                weight[n] += deep;
                out.u06.v[n] += u[n] * deep;
                out.v06.v[n] += v[n] * deep;
                let rising = 0.5 * (w[k * cells + n] + w[(k + 1) * cells + n]);
                if rising > 0.0 {
                    let gives = rising * turning[n];
                    out.uh25.v[n] += gives * (above.min(5000.0) - below.max(2000.0)).max(0.0);
                    out.uh03.v[n] += gives * (above.min(3000.0) - below).max(0.0);
                }
            }
        }
        for n in 0..cells {
            out.u06.v[n] /= weight[n].max(1.0);
            out.v06.v[n] /= weight[n].max(1.0);
        }
        Ok(out)
    }
}

fn all(start: usize, end: usize) -> NcSliceInfoElem {
    NcSliceInfoElem::Slice { start: start as u64, end: end as u64, step: 1 }
}

fn centred_u(u: &[f32], nx: usize) -> Vec<f32> {
    u.chunks_exact(nx + 1).flat_map(|row| row.windows(2).map(|p| 0.5 * (p[0] + p[1]))).collect()
}

fn centred_v(v: &[f32], nx: usize) -> Vec<f32> {
    v.iter().zip(&v[nx..]).map(|(a, b)| 0.5 * (a + b)).collect()
}

/// dv/dx - du/dy, times `turn`; one-sided in the outermost cells.
fn spin(u: &[f32], v: &[f32], nx: usize, ny: usize, dx: f64, turn: f64, out: &mut [f32]) {
    let (one, two) = ((turn / dx) as f32, (turn / (2.0 * dx)) as f32);
    for j in 0..ny {
        let (jm, jp) = (j.saturating_sub(1), (j + 1).min(ny - 1));
        let by = if jp - jm == 2 { two } else { one };
        let row = j * nx;
        for i in 0..nx {
            let (im, ip) = (i.saturating_sub(1), (i + 1).min(nx - 1));
            let bx = if ip - im == 2 { two } else { one };
            out[row + i] = (v[row + ip] - v[row + im]) * bx - (u[jp * nx + i] - u[jm * nx + i]) * by;
        }
    }
}

// --- what a nest's output file has ---

/// One rotating updraft of a nest: 2-5 km updraft helicity (3 km mean), where, and the 0-3 km one there.
#[derive(Clone, Copy, Debug)]
pub struct Updraft {
    pub uh25: f64,
    pub lat: f64,
    pub lon: f64,
    pub uh03: f64,
}

/// The rotating updrafts, the strongest first, from `ALIVE_UH.0` on and where air rises with [`ALIVE_UPDRAFT`].
///
/// Air that turns the other way counts against it, in the columns around it too: on a grid of 100 m the eddies of an
/// updraft that does not rotate turn both ways, and the one half alone looks like a storm.
pub fn rotating_updrafts(state: &State, grid: &Grid) -> Vec<Updraft> {
    let field = smooth_uh(&state.uh25, grid.dx_km);
    let below = smooth_uh(&state.uh03.map(|v| v.max(0.0)), grid.dx_km);
    let cells = SMOOTH_KM / grid.dx_km;
    let size = 2 * (cells.round_ties_even() as usize).max(1) + 1;
    field
        .peaks(size, ALIVE_UH.0)
        .into_iter()
        .filter(|&(_, i, j)| state.w.near(i as f64, j as f64, cells) >= ALIVE_UPDRAFT)
        .map(|(uh25, i, j)| {
            let (lat, lon) = grid.cell(i, j);
            Updraft { uh25, lat, lon, uh03: below.near(i as f64, j as f64, cells) }
        })
        .collect()
}

/// The strongest vortices at the ground in one file, as a 1 km mean and well inside the grid: (1/s, lat, lon).
pub fn ground_vortices(ground: &Plane, grid: &Grid, most: usize, apart_km: f64) -> Vec<(f64, f64, f64)> {
    let mut field = ground.map(|v| v.max(0.0)).mean(odd_cells(1.0, grid.dx_km));
    field.clear_edge(VORTEX_EDGE_CELLS.min(field.nx.min(field.ny) / 4));
    let (mut found, far) = (Vec::new(), (apart_km / grid.dx_km).round() as usize);
    while found.len() < most {
        let (value, i, j) = field.top();
        if value < 0.5 * VORTEX_LEAST {
            break;
        }
        let (lat, lon) = grid.cell(i, j);
        found.push((value, lat, lon));
        for b in j.saturating_sub(far)..(j + far + 1).min(field.ny) {
            field.v[b * field.nx + i.saturating_sub(far)..b * field.nx + (i + far + 1).min(field.nx)].fill(0.0);
        }
    }
    found
}

// --- many files at once ---

/// Does `work` for every item, at most `at_once` at a time, and says `PROGRESS n of m` on stderr. The order stays.
pub fn side_by_side<T: Sync, R: Send>(items: &[T], at_once: usize, say: Option<(usize, usize)>, work: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let (next, done) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let slots: Vec<std::sync::Mutex<Option<R>>> = items.iter().map(|_| std::sync::Mutex::new(None)).collect();
    std::thread::scope(|scope| {
        for _ in 0..at_once.clamp(1, items.len().max(1)) {
            scope.spawn(|| {
                loop {
                    let n = next.fetch_add(1, Ordering::Relaxed);
                    let Some(item) = items.get(n) else { break };
                    let result = work(item);
                    *slots[n].lock().unwrap() = Some(result);
                    let so_far = done.fetch_add(1, Ordering::Relaxed) + 1;
                    if let Some((before, of)) = say {
                        eprintln!("PROGRESS {} of {of}", before + so_far);
                    }
                }
            });
        }
    });
    slots.into_iter().map(|slot| slot.into_inner().unwrap().expect("every item was done")).collect()
}

/// How many files are read at once: a third of the threads and eight at most, fewer when their fields would take more than 4 GB.
pub fn files_at_once(cells: usize, levels: usize) -> usize {
    let one = cells as u64 * levels as u64 * 4 * 7;
    (4_000_000_000 / one.max(1)).clamp(1, (rayon::current_num_threads() / 3).clamp(2, 8) as u64) as usize
}

/// A file that breaks the reader counts as one that cannot be read.
pub fn guarded<T>(work: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)).unwrap_or_else(|_| Err("it is not whole".into()))
}

// --- small numbers ---

pub fn interp(at: f64, t: &[f64], v: &[f64]) -> f64 {
    let n = t.partition_point(|x| *x <= at);
    if n == 0 {
        v[0]
    } else if n == t.len() {
        v[n - 1]
    } else {
        v[n - 1] + (v[n] - v[n - 1]) * (at - t[n - 1]) / (t[n] - t[n - 1])
    }
}

/// The value below which `share` of the values are, between two of them too.
pub fn percentile(values: &[f64], share: f64) -> f64 {
    let mut v = values.to_vec();
    v.sort_by(f64::total_cmp);
    let at = share * (v.len() - 1) as f64;
    let n = at.floor() as usize;
    v[n] + (v[(n + 1).min(v.len() - 1)] - v[n]) * (at - n as f64)
}

pub fn median(values: &[f64]) -> f64 {
    percentile(values, 0.5)
}

pub fn mean(values: impl IntoIterator<Item = f64>) -> f64 {
    let (mut sum, mut n) = (0.0, 0usize);
    for v in values {
        sum += v;
        n += 1;
    }
    sum / n.max(1) as f64
}

/// The slope of the straight line through (t, v), each point counting with its weight.
pub fn slope(rows: &[(f64, f64, f64)]) -> f64 {
    let total: f64 = rows.iter().map(|r| r.2).sum();
    let tm = rows.iter().map(|r| r.0 * r.2).sum::<f64>() / total;
    let vm = rows.iter().map(|r| r.1 * r.2).sum::<f64>() / total;
    let spread: f64 = rows.iter().map(|r| r.2 * (r.0 - tm).powi(2)).sum();
    if spread <= 0.0 { 0.0 } else { rows.iter().map(|r| r.2 * (r.0 - tm) * (r.1 - vm)).sum::<f64>() / spread }
}

pub fn round(v: f64, digits: i32) -> f64 {
    let f = 10f64.powi(digits);
    (v * f).round() / f + 0.0
}

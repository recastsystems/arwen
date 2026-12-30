//! The value under each pixel, straight from the model's own cells.
use crate::canvas::{over, Canvas, Rect, Rgba};
use crate::palette::Palette;
use crate::view::{Lattice, View};
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};

/// How the space between cell centres is drawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Monotone curves between centres: each centre has its own value, nothing leaves the range of the cells around.
    Smooth,
    /// Every cell is one flat piece with its true edges.
    Cells,
    /// Straight between the four centres round a place: what a pixel that holds several cells takes, where curves cannot be seen.
    Straight,
}

pub enum Grid {
    /// Rows and columns with a longitude and latitude for every cell centre (any projection, or plain axes).
    Rows { nx: usize, ny: usize, lat: Vec<f32>, lon: Vec<f32>, axes: Option<Axes> },
    /// Cells known by their centres alone, the hexagons of a Voronoi mesh.
    Centres(Mesh),
}
/// Even or uneven axes of a plain longitude and latitude grid.
pub struct Axes { lon: Vec<f64>, lat: Vec<f64>, round: bool }

impl Grid {
    pub fn rows(nx: usize, ny: usize, lat: Vec<f32>, lon: Vec<f32>) -> Result<Self, String> {
        if nx < 2 || ny < 2 || lat.len() != nx * ny || lon.len() != nx * ny { return Err("a grid needs two rows and columns and one latitude and longitude a cell".into()) }
        // Plain axes when every row repeats the longitudes and every column the latitudes.
        let plain = (0..ny).into_par_iter().all(|j| (0..nx).all(|i| lat[j * nx + i] == lat[j * nx] && lon[j * nx + i] == lon[i]));
        let axes = plain.then(|| {
            let mut x = vec![f64::from(lon[0])];
            for i in 1..nx {
                let d = (f64::from(lon[i]) - x[i - 1] + 180.0).rem_euclid(360.0) - 180.0;
                x.push(x[i - 1] + d);
            }
            let y: Vec<f64> = (0..ny).map(|j| lat[j * nx].into()).collect();
            let step = (x[nx - 1] - x[0]) / (nx - 1) as f64;
            let round = ((x[nx - 1] - x[0] + step).abs() - 360.0).abs() < step.abs() * 0.25;
            Axes { lon: x, lat: y, round }
        }).filter(|a| [&a.lon, &a.lat].iter().all(|v| v.windows(2).all(|p| p[1] > p[0]) || v.windows(2).all(|p| p[1] < p[0])));
        Ok(Self::Rows { nx, ny, lat, lon, axes })
    }
    pub fn len(&self) -> usize { match self { Self::Rows { nx, ny, .. } => nx * ny, Self::Centres(m) => m.lat.len() } }
    pub fn is_empty(&self) -> bool { self.len() == 0 }
    pub fn centre(&self, k: usize) -> (f64, f64) {
        match self { Self::Rows { lat, lon, .. } => (lon[k].into(), lat[k].into()), Self::Centres(m) => (m.lon[k].into(), m.lat[k].into()) }
    }
}

/// Where along `axis` the value lies: a fractional index, straight on past the ends.
fn along(axis: &[f64], v: f64) -> f64 {
    let n = axis.len();
    let up = axis[1] > axis[0];
    let k = axis.partition_point(|a| if up { *a <= v } else { *a >= v }).clamp(1, n - 1) - 1;
    k as f64 + (v - axis[k]) / (axis[k + 1] - axis[k])
}

/// A placed grid: the grid's own (column, row) position under every pixel of one view. Made once, used for every
/// variable and every time on that grid.
pub struct Placed<'a> { grid: &'a Grid, view: &'a View, kind: std::sync::Arc<Kind> }
/// What was worked out for one grid in one view, without the two themselves: kept, it serves the next field at once.
#[derive(Clone)]
pub struct Fit(std::sync::Arc<Kind>);
enum Kind { Rows { lattice: Lattice, solve: Solve, per_pixel: f64 }, Centres(Bins) }

/// Column and row at a pixel position.
enum Solve {
    Axes,
    /// Cell centres in pixels; the position is found by Newton steps inside the grid's own quadrilaterals.
    Net { x: Vec<f64>, y: Vec<f64>, seeds: Vec<(f64, f64, usize, usize)> },
}

impl<'a> Placed<'a> {
    pub fn new(grid: &'a Grid, view: &'a View) -> Self {
        let kind = match grid {
            Grid::Centres(mesh) => Kind::Centres(Bins::new(mesh, view)),
            Grid::Rows { nx, ny, lat, lon, axes } => {
                let solve = if axes.is_some() { Solve::Axes } else {
                    let p: Vec<(f64, f64)> = (0..nx * ny).into_par_iter().with_min_len(1024).map(|k| {
                        let d = (f64::from(lon[k]) - view.proj.lon0() + 180.0).rem_euclid(360.0) - 180.0;
                        let (x, y, front) = view.forward(d, lat[k].into());
                        if front { (x, y) } else { (f64::NAN, f64::NAN) }
                    }).collect();
                    let (x, y): (Vec<f64>, Vec<f64>) = p.into_iter().unzip();
                    let (sx, sy) = ((nx / 10).max(1), (ny / 10).max(1));
                    let mut seeds = Vec::new();
                    for j in (0..ny - 1).step_by(sy) { for i in (0..nx - 1).step_by(sx) {
                        let k = j * nx + i;
                        if x[k].is_finite() { seeds.push((x[k], y[k], i, j)) }
                    } }
                    Solve::Net { x, y, seeds }
                };
                let f = |px: f64, py: f64| solve_at(grid, view, &solve, px, py);
                let lattice = Lattice::new(view.w, view.h, if axes.is_some() { 0.005 } else { 0.02 }, *nx as f64 * 0.4, f);
                // Cells in one pixel, at the middle of the map: more than one, and a pixel must look at several.
                let (mx, my) = (view.w as f64 * 0.5, view.h as f64 * 0.5);
                let per_pixel = match (f(mx, my), f(mx + 1.0, my), f(mx, my + 1.0)) {
                    (Some(a), Some(b), Some(c)) => {
                        let g = |k: usize| (b[k] - a[k]).hypot(c[k] - a[k]);
                        g(0).max(g(1))
                    }
                    _ => 1.0,
                };
                Kind::Rows { lattice, solve, per_pixel }
            }
        };
        Self { grid, view, kind: std::sync::Arc::new(kind) }
    }
    pub fn fit(&self) -> Fit { Fit(self.kind.clone()) }
    /// The same grid in the same view again.
    pub fn again(grid: &'a Grid, view: &'a View, fit: &Fit) -> Self { Self { grid, view, kind: fit.0.clone() } }
    /// The grid's cells in one pixel's width.
    pub fn cells_per_pixel(&self) -> f64 { match &*self.kind { Kind::Rows { per_pixel, .. } => *per_pixel, Kind::Centres(b) => 1.0 / b.spacing } }

    /// The cell a pixel position lies in, if the grid is there.
    pub fn cell(&self, px: f64, py: f64) -> Option<usize> {
        match (&*self.kind, self.grid) {
            (Kind::Rows { solve, .. }, Grid::Rows { nx, ny, axes, .. }) => {
                let p = solve_at(self.grid, self.view, solve, px, py)?;
                nearest(p[0] as f32, p[1] as f32, *nx, *ny, axes.as_ref().is_some_and(|a| a.round))
            }
            (Kind::Centres(b), _) => b.nearest(px as f32, py as f32).map(|k| b.cells[k].id as usize),
            _ => None,
        }
    }

    fn lean(&self, values: &[f32], mode: Mode) -> Vec<[f32; 2]> {
        match &*self.kind { Kind::Centres(b) if mode == Mode::Smooth => b.slopes(values), _ => Vec::new() }
    }

    /// The value at (`x + sx`, `y + sy`) for every column x of pixel row `y`. NaN where there is none.
    fn sample_row(&self, values: &[f32], lean: &[[f32; 2]], mode: Mode, base: f32, y: usize, sx: f64, sy: f64, at: &mut Vec<[f32; 2]>, out: &mut [f32]) {
        match (&*self.kind, self.grid) {
            (Kind::Rows { lattice, solve, .. }, Grid::Rows { nx, ny, axes, .. }) => {
                at.resize(out.len(), [0.0; 2]);
                lattice.row(y, sx, sy, at, |x, y| solve_at(self.grid, self.view, solve, x, y));
                let round = axes.as_ref().is_some_and(|a| a.round);
                match mode {
                    Mode::Cells => for (o, p) in out.iter_mut().zip(at.iter()) {
                        *o = nearest(p[0], p[1], *nx, *ny, round).map_or(f32::NAN, |k| values[k]);
                    },
                    Mode::Smooth => for (o, p) in out.iter_mut().zip(at.iter()) { *o = smooth(values, *nx, *ny, round, base, p[0], p[1]) },
                    Mode::Straight => for (o, p) in out.iter_mut().zip(at.iter()) { *o = straight(values, *nx, *ny, round, base, p[0], p[1]) },
                }
            }
            (Kind::Centres(b), _) => {
                let mut last = u32::MAX;
                for (x, o) in out.iter_mut().enumerate() {
                    let (px, py) = (x as f32 + sx as f32, y as f32 + sy as f32);
                    match b.nearest_from(px, py, last) {
                        Some(k) => {
                            last = k as u32;
                            *o = if mode == Mode::Cells { values[b.cells[k].id as usize] } else { b.blend(k, px, py, values, lean, base) };
                        }
                        None => { *o = f32::NAN; last = u32::MAX }
                    }
                }
            }
            _ => unreachable!("a placed grid keeps its kind"),
        }
    }

    /// The value at every pixel's middle, for contour lines and numbers. NaN where there is none.
    pub fn raster(&self, values: &[f32]) -> Vec<f32> {
        let w = self.view.w;
        let mut out = vec![0.0f32; w * self.view.h];
        let lean = self.lean(values, Mode::Smooth);
        out.par_chunks_mut(w).with_min_len(8).enumerate()
            .for_each_init(Vec::new, |at, (y, row)| self.sample_row(values, &lean, Mode::Smooth, f32::NEG_INFINITY, y, 0.5, 0.5, at, row));
        out
    }

    /// The field with each empty cell beside a filled one given the largest value next to it. A model's shore is made of
    /// its own cells and lies up to one of them off the true one; the largest neighbour never makes the sea calmer.
    pub fn to_shore(&self, values: &[f32]) -> Vec<f32> {
        let pick = |k: usize, near: &mut dyn Iterator<Item = usize>| if values[k].is_nan() { near.map(|n| values[n]).fold(f32::NAN, f32::max) } else { values[k] };
        match (&*self.kind, self.grid) {
            (_, Grid::Rows { nx, ny, .. }) => (0..nx * ny).into_par_iter().map(|k| {
                let (i, j) = ((k % nx) as i64, (k / nx) as i64);
                pick(k, &mut (0..9).map(|n| (i + n % 3 - 1, j + n / 3 - 1)).filter(|(a, b)| *a >= 0 && *b >= 0 && *a < *nx as i64 && *b < *ny as i64).map(|(a, b)| b as usize * nx + a as usize))
            }).collect(),
            (Kind::Centres(b), _) => {
                let mut out = values.to_vec();
                for (c, ring) in b.cells.iter().zip(&b.ring) {
                    out[c.id as usize] = pick(c.id as usize, &mut ring.iter().filter(|n| **n != u32::MAX).map(|&n| b.cells[n as usize].id as usize));
                }
                out
            }
            _ => values.to_vec(),
        }
    }

    /// Paint the field into `r` of the canvas; `r` has the view's size. `opacity` 0 to 1. Where there is no value the
    /// ground gets the colour `void`, so that "not forecast here" never looks like "nothing here"; the answer says
    /// whether there was such a place.
    pub fn fill(&self, canvas: &mut Canvas, r: Rect, values: &[f32], palette: &Palette, mode: Mode, opacity: f32, void: Option<Rgba>) -> bool {
        assert_eq!((r.w, r.h), (self.view.w, self.view.h), "the field is placed for another map size");
        let cw = canvas.w;
        let empty = AtomicBool::new(false);
        self.paint(&mut canvas.px[r.y * cw..(r.y + r.h) * cw], cw, r.x, values, palette, mode, |p, c| blend(p, c, opacity),
            |p| if let Some(c) = void { over(p, c, c.3); empty.store(true, Ordering::Relaxed) });
        empty.into_inner()
    }
    /// The field's own colour at every pixel, premultiplied (red, green, blue 0 to 255, alpha 0 to 1), for a design that
    /// lights or mixes it itself. An alpha of -1 says that there is no value at all.
    pub fn layer(&self, values: &[f32], palette: &Palette, mode: Mode) -> Vec<[f32; 4]> {
        let mut out = vec![[0.0f32; 4]; self.view.w * self.view.h];
        self.paint(&mut out, self.view.w, 0, values, palette, mode, |p, c| *p = c, |p| p[3] = -1.0);
        out
    }
    #[allow(clippy::too_many_arguments)]
    fn paint<P: Send>(&self, px: &mut [P], cw: usize, left: usize, values: &[f32], palette: &Palette, mode: Mode, blend: impl Fn(&mut P, [f32; 4]) + Sync, hole: impl Fn(&mut P) + Sync) {
        assert_eq!(values.len(), self.grid.len(), "one value a cell");
        let (w, h) = (self.view.w, self.view.h);
        let ss = (self.cells_per_pixel().ceil() as usize).clamp(1, 4);
        // Under the palette's floor nothing is drawn. How far under a value lies ("no echo" is written -30, -99 or 0)
        // must not pull the drawn edge about, so everything well under the floor counts as one value just below it;
        // no drawn cell is touched, and patches of that value need no work.
        let skip = palette.floor();
        let base = skip - 0.12 * (palette.levels[palette.levels.len() - 1] - palette.levels[0]);
        let values: Vec<f32> = values.iter().map(|v| if *v < base { base } else { *v }).collect();
        let values = values.as_slice();
        let lean = self.lean(values, mode);
        const B: usize = 16;
        px.par_chunks_mut(cw * B).enumerate().for_each_init(|| (Vec::new(), vec![0.0f32; w * (B + 2)], vec![[0.0f32; 4]; w]), |(at, v, sums), (b, rows)| {
            let (y0, n) = (b * B, rows.len() / cw);
            if ss > 1 {
                // Several cells in a pixel: each is looked at, and their colours are averaged.
                let (g, cut) = (ss as f64, 1.0 / (ss * ss) as f32); let mode = if mode == Mode::Smooth && matches!(*self.kind, Kind::Rows { .. }) { Mode::Straight } else { mode };
                for y in 0..n {
                    sums.fill([0.0; 4]);
                    for s in 0..ss * ss {
                        self.sample_row(values, &lean, mode, base, y0 + y, ((s % ss) as f64 + 0.5) / g, ((s / ss) as f64 + 0.5) / g, at, &mut v[..w]);
                        for (s, v) in sums.iter_mut().zip(&v[..w]) {
                            if *v >= skip { let c = palette.at(*v); for k in 0..4 { s[k] += c[k] } }
                        }
                    }
                    for ((p, s), v) in rows[y * cw + left..][..w].iter_mut().zip(sums.iter()).zip(&v[..w]) {
                        if s[3] > 0.0 { blend(p, s.map(|x| x * cut)) } else if v.is_nan() { hole(p) }
                    }
                }
                return;
            }
            for k in 0..n + 2 {
                let y = (y0 + k).saturating_sub(1).min(h - 1);
                self.sample_row(values, &lean, mode, base, y, 0.5, 0.5, at, &mut v[k * w..(k + 1) * w]);
            }
            for y in 0..n {
                let (up, rest) = v[y * w..].split_at(w);
                let (mid, down) = rest.split_at(w);
                let row = &mut rows[y * cw + left..][..w];
                for x in 0..w {
                    let (a, b) = (mid[x.saturating_sub(1)], mid[(x + 1).min(w - 1)]);
                    let (c, d, m) = (up[x], down[x], mid[x]);
                    if mode == Mode::Cells {
                        if m == a && m == b && m == c && m == d {
                            if m >= skip { blend(&mut row[x], palette.at(m)) }
                            continue;
                        }
                        if m.is_nan() && a.is_nan() && b.is_nan() && c.is_nan() && d.is_nan() { hole(&mut row[x]); continue }
                        let far = !(m >= skip || a >= skip || b >= skip || c >= skip || d >= skip);
                        if far { continue }
                        // A cell's edge runs near: the pixel is divided by true area, 5 by 5 samples.
                        let mut s = [0.0f32; 4];
                        for j in 0..5 { for i in 0..5 {
                            let q = self.one(values, x as f64 + 0.1 + 0.2 * f64::from(i), (y0 + y) as f64 + 0.1 + 0.2 * f64::from(j));
                            if q >= skip { let c = palette.at(q); for k in 0..4 { s[k] += c[k] } }
                        } }
                        if s[3] > 0.0 { blend(&mut row[x], s.map(|x| x / 25.0)) }
                        continue;
                    }
                    if m.is_nan() { hole(&mut row[x]); continue }
                    // How far the value runs inside this pixel, from its neighbours. At the edge of the data the side
                    // that is there counts.
                    let slope = |lo: f32, hi: f32| match (lo.is_nan(), hi.is_nan()) {
                        (false, false) => (hi - lo) * 0.5,
                        (true, false) => hi - m,
                        (false, true) => m - lo,
                        _ => 0.0,
                    };
                    let (gx, gy) = (slope(a, b), slope(c, d));
                    let span = gx.abs().max(gy.abs()) + 0.4 * gx.abs().min(gy.abs());
                    if m + span < skip { continue }
                    let c = if span > 0.0 { palette.mean(m, span) } else { palette.at(m) };
                    if c[3] > 0.0 { blend(&mut row[x], c) }
                }
            }
        });
    }
    /// The value drawn at one pixel position, by the same steps as a whole map.
    pub fn value(&self, values: &[f32], mode: Mode, px: f64, py: f64) -> f32 {
        let (x, y) = (px.floor(), py.floor());
        match (&*self.kind, self.grid, mode) {
            (_, _, Mode::Cells) => self.one(values, px, py),
            (Kind::Rows { lattice, solve, .. }, Grid::Rows { nx, ny, axes, .. }, _) => {
                let mut p = [0.0f32; 2];
                lattice.point(x as usize, y as usize, px - x, py - y, &mut p, |x, y| solve_at(self.grid, self.view, solve, x, y));
                smooth(values, *nx, *ny, axes.as_ref().is_some_and(|a| a.round), f32::NEG_INFINITY, p[0], p[1])
            }
            (Kind::Centres(b), ..) => b.nearest(px as f32, py as f32).map_or(f32::NAN, |k| b.blend(k, px as f32, py as f32, values, &self.lean(values, mode), f32::NEG_INFINITY)),
            _ => f32::NAN,
        }
    }
    /// How the drawn map keeps to the model's numbers: see `Proof`.
    pub fn prove(&self, values: &[f32]) -> Proof {
        let (w, h) = (self.view.w, self.view.h);
        let lean = self.lean(values, Mode::Smooth);
        let at = |k: usize| { let (lon, lat) = self.grid.centre(k); self.view.place(lon, lat).filter(|p| p.0 >= 1.0 && p.1 >= 1.0 && p.0 < w as f64 - 1.0 && p.1 < h as f64 - 1.0) };
        let inside: Vec<(usize, (f64, f64))> = (0..self.grid.len()).into_par_iter().filter(|k| !values[*k].is_nan()).filter_map(|k| at(k).map(|p| (k, p))).collect();
        let centre = inside.par_iter().map(|&(k, (x, y))| {
            let v = match &*self.kind {
                Kind::Centres(b) => b.nearest(x as f32, y as f32).map_or(f32::NAN, |c| b.blend(c, x as f32, y as f32, values, &lean, f32::NEG_INFINITY)),
                _ => self.value(values, Mode::Smooth, x, y),
            };
            let own = self.cell(x, y) == Some(k);
            ((v - values[k]).abs(), usize::from(!own))
        }).fold(|| (0.0f32, 0.0f64, 0usize), |a, d| (a.0.max(d.0), a.1 + f64::from(d.0), a.2 + d.1)).reduce(|| (0.0, 0.0, 0), |a, b| (a.0.max(b.0), a.1 + b.1, a.2 + b.2));
        let raster = self.raster(values);
        let lim = |v: &mut dyn Iterator<Item = f32>| v.filter(|v| !v.is_nan()).fold((f32::INFINITY, f32::NEG_INFINITY), |a, v| (a.0.min(v), a.1.max(v)));
        // Against the cells round the one a pixel lies in.
        let outside = (0..w * h).into_par_iter().step_by(7).filter(|&p| {
            let v = raster[p];
            if v.is_nan() { return false }
            let Some(k) = self.cell((p % w) as f64 + 0.5, (p / w) as f64 + 0.5) else { return false };
            let r = match (&*self.kind, self.grid) {
                (_, Grid::Rows { nx, ny, .. }) => {
                    let (i, j) = ((k % nx) as i64, (k / nx) as i64);
                    lim(&mut (-1..=1).flat_map(|b| (-1..=1).map(move |a| (a, b))).filter(|(_, b)| j + b >= 0 && j + b < *ny as i64)
                        .map(|(a, b)| values[(j + b) as usize * nx + (i + a).rem_euclid(*nx as i64) as usize]))
                }
                (Kind::Centres(b), _) => {
                    let c = b.nearest((p % w) as f32 + 0.5, (p / w) as f32 + 0.5).unwrap_or(0);
                    let near = b.ring[c].iter().filter(|n| **n != u32::MAX).flat_map(|&n| b.ring[n as usize].iter().filter(|m| **m != u32::MAX)).map(|&m| m as usize);
                    lim(&mut near.chain([c]).map(|m| values[b.cells[m].id as usize]))
                }
                _ => (f32::NEG_INFINITY, f32::INFINITY),
            };
            v < r.0 - 1e-2 || v > r.1 + 1e-2
        }).count();
        Proof { cells: inside.len(), worst: centre.0, mean: (centre.1 / inside.len().max(1) as f64) as f32, wrong_cell: centre.2, pixels: (w * h).div_ceil(7), outside,
            data: lim(&mut inside.iter().map(|k| values[k.0])), drawn: lim(&mut raster.iter().copied()) }
    }
    fn one(&self, values: &[f32], px: f64, py: f64) -> f32 {
        match (&*self.kind, self.grid) {
            (Kind::Rows { lattice, solve, .. }, Grid::Rows { nx, ny, axes, .. }) => {
                let mut p = [[0.0f32; 2]];
                let (x, y) = (px.floor(), py.floor());
                lattice.point(x as usize, y as usize, px - x, py - y, &mut p[0], |x, y| solve_at(self.grid, self.view, solve, x, y));
                nearest(p[0][0], p[0][1], *nx, *ny, axes.as_ref().is_some_and(|a| a.round)).map_or(f32::NAN, |k| values[k])
            }
            (Kind::Centres(b), _) => b.nearest(px as f32, py as f32).map_or(f32::NAN, |k| values[b.cells[k].id as usize]),
            _ => f32::NAN,
        }
    }
}

/// `worst` and `mean`: how far the drawn value at a cell's centre is from the cell's own. `wrong_cell`: centres whose pixel
/// is given to another cell. `outside`: of `pixels` looked at, those whose value leaves the range of the cells around.
#[derive(Debug)]
pub struct Proof { pub cells: usize, pub worst: f32, pub mean: f32, pub wrong_cell: usize, pub pixels: usize, pub outside: usize, pub data: (f32, f32), pub drawn: (f32, f32) }

#[inline(always)]
fn blend(p: &mut [u8; 4], c: [f32; 4], opacity: f32) {
    let i = 1.0 / c[3];
    over(p, Rgba(c[0] * i, c[1] * i, c[2] * i, 1.0), c[3].min(1.0) * opacity);
}

#[inline(always)]
fn nearest(i: f32, j: f32, nx: usize, ny: usize, round: bool) -> Option<usize> {
    let (a, b) = ((i + 0.5).floor(), (j + 0.5).floor());
    if !(b >= 0.0 && b < ny as f32) { return None }
    let a = if round { (a as i64).rem_euclid(nx as i64) as usize } else {
        if !(a >= 0.0 && a < nx as f32) { return None }
        a as usize
    };
    Some(b as usize * nx + a)
}

/// Monotone cubic through b (t = 0) and c (t = 1): slopes are the harmonic mean of the two sides, none at a turn.
#[inline(always)]
fn curve(a: f32, b: f32, c: f32, d: f32, t: f32) -> f32 {
    let (l, m, r) = (b - a, c - b, d - c);
    let h = |p: f32, q: f32| { let k = p * q; if k > 0.0 { 2.0 * k / (p + q) } else { 0.0 } };
    let (s, e) = (h(l, m), h(m, r));
    let u = 1.0 - t;
    // Hermite form; with these slopes the curve stays between b and c.
    b + m * t * t * (3.0 - 2.0 * t) + t * u * (s * u - e * t)
}

#[inline(always)]
fn straight(v: &[f32], nx: usize, ny: usize, round: bool, base: f32, i: f32, j: f32) -> f32 {
    // inside the grid and with four values; the rim and the holes go the long way
    if i >= 0.0 && j >= 0.0 && i < (nx - 1) as f32 && j < (ny - 1) as f32 {
        let (a, b) = (i as usize, j as usize); let (s, t) = (i - a as f32, j - b as f32); let k = b * nx + a;
        let (p, q, m, n) = (v[k], v[k + 1], v[k + nx], v[k + nx + 1]); let (u, d) = (p + (q - p) * s, m + (n - m) * s); let r = u + (d - u) * t;
        if !r.is_nan() { return r }
    }
    smooth(v, nx, ny, round, base, i, j)
}

fn smooth(v: &[f32], nx: usize, ny: usize, round: bool, base: f32, i: f32, j: f32) -> f32 {
    // Half a cell beyond the outer centres still belongs to the outer cells.
    if !(j >= -0.5 && j <= ny as f32 - 0.5) { return f32::NAN }
    if !round && !(i >= -0.5 && i <= nx as f32 - 0.5) { return f32::NAN }
    let (i, j) = (if round { i } else { i.clamp(0.0, (nx - 1) as f32) }, j.clamp(0.0, (ny - 1) as f32));
    let (a, b) = (i.floor(), (j as usize).min(ny - 2));
    let (s, t) = (i - a, j - b as f32);
    let a = a as i64;
    let col = |k: i64| if round { (a + k).rem_euclid(nx as i64) as usize } else { (a + k).clamp(0, nx as i64 - 1) as usize };
    let x = [col(-1), col(0), col(1), col(2)];
    let row = |k: i64| (b as i64 + k).clamp(0, ny as i64 - 1) as usize * nx;
    let (r1, r2) = (&v[row(0)..], &v[row(1)..]);
    let (p, q, m, n) = (r1[x[1]], r1[x[2]], r2[x[1]], r2[x[2]]);
    if p == base && q == base && m == base && n == base { return base }
    if (p + q + m + n).is_nan() {
        // A missing cell keeps its half of the ground; the others are joined without it.
        let w = [(1.0 - s) * (1.0 - t), s * (1.0 - t), (1.0 - s) * t, s * t];
        let c = [p, q, m, n];
        let (mut sum, mut all) = (0.0, 0.0);
        for k in 0..4 { if !c[k].is_nan() { sum += w[k] * c[k]; all += w[k] } }
        return if all >= 0.5 { sum / all } else { f32::NAN };
    }
    let (r0, r3) = (&v[row(-1)..], &v[row(2)..]);
    // Outside the four corners a missing cell counts as level ground.
    let g = |v: f32, or: f32| if v.is_nan() { or } else { v };
    let line = |r: &[f32]| { let (b, c) = (r[x[1]], r[x[2]]); curve(g(r[x[0]], b), b, c, g(r[x[3]], c), s) };
    let (l1, l2) = (line(r1), line(r2));
    let (l0, l3) = (line(r0), line(r3));
    curve(g(l0, l1), l1, l2, g(l3, l2), t)
}

fn solve_at(grid: &Grid, view: &View, solve: &Solve, px: f64, py: f64) -> Option<[f64; 2]> {
    let Grid::Rows { nx, ny, axes, .. } = grid else { return None };
    match solve {
        Solve::Axes => {
            let a = axes.as_ref()?;
            let (dlon, lat) = view.inverse(px, py)?;
            let lon = dlon + view.proj.lon0();
            let n = a.lon.len();
            let i = if a.round {
                // One turn of the earth is nx columns; keep the turn, so neighbours stay neighbours.
                let step = (a.lon[n - 1] - a.lon[0]) / (n - 1) as f64;
                (lon - a.lon[0]) / step
            } else {
                let mid = (a.lon[0] + a.lon[n - 1]) * 0.5;
                along(&a.lon, lon - 360.0 * ((lon - mid) / 360.0).round())
            };
            Some([i, along(&a.lat, lat)])
        }
        Solve::Net { x, y, seeds } => {
            let (nx, ny) = (*nx, *ny);
            let s = seeds.iter().min_by(|a, b| {
                let d = |s: &(f64, f64, usize, usize)| (s.0 - px).powi(2) + (s.1 - py).powi(2);
                d(a).total_cmp(&d(b))
            })?;
            let (mut i, mut j) = (s.2 as f64, s.3 as f64);
            for step in 0..40 {
                let (a, b) = ((i.max(0.0) as usize).min(nx - 2), (j.max(0.0) as usize).min(ny - 2));
                let (s, t) = (i - a as f64, j - b as f64);
                let k = b * nx + a;
                let q = |v: &[f64]| (v[k], v[k + 1] - v[k], v[k + nx] - v[k], v[k + nx + 1] - v[k + nx] - v[k + 1] + v[k]);
                let ((x0, xs, xt, xx), (y0, ys, yt, yy)) = (q(x), q(y));
                // Beyond the grid's edge its outer cells go straight on.
                let (cs, ct) = (s.clamp(-0.5, 1.5), t.clamp(-0.5, 1.5));
                let (jx, jy) = ((xs + xx * ct, xt + xx * cs), (ys + yy * ct, yt + yy * cs));
                let fx = x0 + jx.0 * cs + xt * ct + jx.0 * (s - cs) + jx.1 * (t - ct) - px;
                let fy = y0 + jy.0 * cs + yt * ct + jy.0 * (s - cs) + jy.1 * (t - ct) - py;
                let det = jx.0 * jy.1 - jx.1 * jy.0;
                if !det.is_finite() || det == 0.0 { return None }
                let (di, dj) = ((fx * jy.1 - fy * jx.1) / det, (fy * jx.0 - fx * jy.0) / det);
                let cap = if step < 20 { f64::from(nx.max(ny) as u32) } else { 1.0 };
                i = (i - di.clamp(-cap, cap)).clamp(-(nx as f64), 2.0 * nx as f64);
                j = (j - dj.clamp(-cap, cap)).clamp(-(ny as f64), 2.0 * ny as f64);
                if di.abs().max(dj.abs()) < 1e-6 { break }
            }
            Some([i, j])
        }
    }
}

impl Lattice {
    fn point(&self, x: usize, y: usize, sx: f64, sy: f64, out: &mut [f32; 2], f: impl Fn(f64, f64) -> Option<[f64; 2]>) {
        let p = self.at(x, y, sx, sy).or_else(|| f(x as f64 + sx, y as f64 + sy)).unwrap_or([f64::NAN; 2]);
        *out = [p[0] as f32, p[1] as f32];
    }
}

/// Cells given by their centres.
pub struct Mesh { pub lat: Vec<f32>, pub lon: Vec<f32> }

/// A stretch of the tree that is gone through one by one.
const LEAF: usize = 8;
/// Puts the cells in the order of the tree: the middle one of every stretch parts it across its longer side.
fn part(cells: &mut [Cell], axis: &mut [bool]) {
    if cells.len() <= LEAF { return }
    let lim = |f: fn(&Cell) -> f32| cells.iter().map(f).fold((f32::INFINITY, f32::NEG_INFINITY), |a, v| (a.0.min(v), a.1.max(v)));
    let (x, y) = (lim(|c| c.x), lim(|c| c.y));
    let tall = y.1 - y.0 > x.1 - x.0;
    let m = cells.len() / 2;
    cells.select_nth_unstable_by(m, |a, b| if tall { a.y.total_cmp(&b.y) } else { a.x.total_cmp(&b.x) }.then(a.id.cmp(&b.id)));
    axis[m] = tall;
    let (cl, cr) = cells.split_at_mut(m); let (al, ar) = axis.split_at_mut(m);
    if cr.len() > 4096 { rayon::join(|| part(cl, al), || part(&mut cr[1..], &mut ar[1..])); } else { part(cl, al); part(&mut cr[1..], &mut ar[1..]) }
}
struct Cell { id: u32, x: f32, y: f32 }
/// Centres of the cells near the map, in pixels, sorted in square bins, with each cell's neighbours in turn.
struct Bins { cells: Vec<Cell>, /// The cells stand as a tree: the middle one of a stretch parts it across this axis.
    axis: Vec<bool>, /// The box round all centres: x from, to, y from, to.
    rim: [f32; 4], /// No cell reaches farther than this from its centre, squared.
    most: f32, size: f32, ring: Vec<Vec<u32>>, spacing: f64 }

fn gap_of(c: &[Cell], k: usize, n: usize) -> f32 { (c[k].x - c[n].x).powi(2) + (c[k].y - c[n].y).powi(2) }
impl Bins {
    fn new(mesh: &Mesh, view: &View) -> Self {
        let lon0 = view.proj.lon0();
        let mut cells: Vec<Cell> = mesh.lat.par_iter().zip(&mesh.lon).enumerate().with_min_len(1024).filter_map(|(k, (&lat, &lon))| {
            let d = (f64::from(lon) - lon0 + 180.0).rem_euclid(360.0) - 180.0;
            let r = view.reach;
            let (mx, my) = ((r[1] - r[0]) * 0.1 + 0.5, (r[3] - r[2]) * 0.1 + 0.5);
            if d < r[0] - mx || d > r[1] + mx || f64::from(lat) < r[2] - my || f64::from(lat) > r[3] + my { return None }
            let (x, y, front) = view.forward(d, lat.into());
            front.then_some(Cell { id: k as u32, x: x as f32, y: y as f32 })
        }).collect();
        if cells.is_empty() { return Self { cells, axis: vec![], rim: [0.0; 4], most: 0.0, size: 1.0, ring: vec![], spacing: 1.0 } }
        let lim = |f: fn(&Cell) -> f32| cells.iter().map(f).fold((f32::INFINITY, f32::NEG_INFINITY), |a, v| (a.0.min(v), a.1.max(v)));
        let (ax, ay) = (lim(|c| c.x), lim(|c| c.y));
        let area = f64::from(ax.1 - ax.0) * f64::from(ay.1 - ay.0);
        let size = (area / cells.len() as f64).sqrt().max(1e-3) as f32 * 1.1;
        let mut axis = vec![false; cells.len()];
        part(&mut cells, &mut axis);
        let mut b = Self { cells, axis, rim: [ax.0, ax.1, ay.0, ay.1], most: f32::INFINITY, size, ring: vec![], spacing: 1.0 };
        b.ring = (0..b.cells.len()).into_par_iter().with_min_len(256).map(|k| b.neighbours(k)).collect();
        // Sizes change little from cell to cell. A side whose other cell lies more than three and a half spacings away has a gap in the mesh
        // between them, high ground that the model left out or its rim: it is open.
        let gap = |k: usize, n: usize| gap_of(&b.cells, k, n);
        let own: Vec<f32> = b.ring.par_iter().enumerate().map(|(k, r)| r.iter().filter(|n| **n != u32::MAX).map(|&n| gap(k, n as usize)).fold(f32::INFINITY, f32::min)).collect();
        let open: Vec<Vec<u32>> = b.ring.par_iter().enumerate().map(|(k, r)| r.iter().map(|&n| if n != u32::MAX && gap(k, n as usize) > 12.25 * own[k].min(own[n as usize]) { u32::MAX } else { n }).collect()).collect();
        b.ring = open;
        // the farthest corner of a cell lies no farther than its farthest neighbour, at a rim no farther than twice its nearest one
        b.most = b.ring.par_iter().enumerate().map(|(k, r)| r.iter().filter(|n| **n != u32::MAX).map(|&n| gap_of(&b.cells, k, n as usize)).fold(size * size, f32::max)).reduce(|| 0.0, f32::max) * 4.0;
        let mut gaps: Vec<f32> = b.ring.iter().enumerate().step_by((b.ring.len() / 500).max(1)).filter(|(_, r)| !r.is_empty() && !r.contains(&u32::MAX))
            .map(|(k, r)| r.iter().map(|&n| { let (p, q) = (&b.cells[k], &b.cells[n as usize]); (p.x - q.x).hypot(p.y - q.y) }).sum::<f32>() / r.len() as f32).collect();
        gaps.sort_by(f32::total_cmp);
        b.spacing = gaps.get(gaps.len() / 2).copied().unwrap_or(1.0).into();
        b
    }
    /// Goes through the cells round a position, the near half of every stretch first, and leaves out what lies farther than `f` still asks for:
    /// `f` is told a cell and its distance squared, and gives back how far it wants to hear of more.
    fn near(&self, x: f32, y: f32, mut far: f32, mut f: impl FnMut(usize, f32) -> f32) {
        let r = &self.rim;
        // a stretch, and how far the position lies from its box across and down
        let mut todo = [(0usize, 0usize, 0f32, 0f32); 64]; let mut n = 1;
        todo[0] = (0, self.cells.len(), (r[0] - x).max(x - r[1]).max(0.0), (r[2] - y).max(y - r[3]).max(0.0));
        while n > 0 {
            n -= 1; let (from, to, dx, dy) = todo[n];
            if dx * dx + dy * dy > far { continue }
            if to - from <= LEAF { for k in from..to { let c = &self.cells[k]; far = far.min(f(k, (c.x - x).powi(2) + (c.y - y).powi(2))); } continue }
            let m = (from + to) / 2; let c = &self.cells[m];
            far = far.min(f(m, (c.x - x).powi(2) + (c.y - y).powi(2)));
            let side = if self.axis[m] { y - c.y } else { x - c.x };
            let (low, high) = ((from, m), (m + 1, to));
            let (first, last) = if side < 0.0 { (low, high) } else { (high, low) };
            todo[n] = if self.axis[m] { (last.0, last.1, dx, dy.max(side.abs())) } else { (last.0, last.1, dx.max(side.abs()), dy) }; todo[n + 1] = (first.0, first.1, dx, dy); n += 2;
        }
    }
    /// The `n` cells nearest to cell `k`, the nearest first.
    fn around(&self, k: usize, n: usize) -> Vec<(f32, usize)> {
        let c = &self.cells[k];
        let mut list: Vec<(f32, usize)> = Vec::with_capacity(2 * n + LEAF);
        let mut far = f32::INFINITY;
        let by = |a: &(f32, usize), b: &(f32, usize)| a.0.total_cmp(&b.0).then(self.cells[a.1].id.cmp(&self.cells[b.1].id));
        self.near(c.x, c.y, f32::INFINITY, |m, d| {
            // no cell has another one's centre under its own
            if m != k && d > 0.0 && d <= far {
                list.push((d, m));
                if list.len() >= 2 * n { list.select_nth_unstable_by(n - 1, by); list.truncate(n); far = list[n - 1].0 }
            }
            far
        });
        list.sort_unstable_by(by); list.truncate(n);
        list
    }
    /// The cells whose edges touch cell `k`, in turn round it: the sides of its Voronoi polygon, cut out of the plane by
    /// the middle lines to the centres around it.
    fn neighbours(&self, k: usize) -> Vec<u32> {
        // As many centres are looked at as the polygon needs, however far they lie: in a mesh that is a hundred times finer at the coast than
        // off shore a search of a fixed width found nothing round a wide cell, and a cell without an edge was drawn to the rim of the map.
        let mut n = 24;
        loop {
            let (ring, whole) = self.sides(k, n);
            if whole || n >= 1536 { return ring }
            n *= 2;
        }
    }
    /// The sides of cell `k` from the `n` nearest centres, and whether a farther centre could change nothing.
    fn sides(&self, k: usize, n: usize) -> (Vec<u32>, bool) {
        let c = &self.cells[k];
        let list = self.around(k, n);
        if list.is_empty() { return (vec![u32::MAX], true) }
        let reach = if list.len() < n { f32::INFINITY } else { list[n - 1].0.sqrt() };
        let far = list[0].0.sqrt() * 3.0;
        // Corner points with the cell on the side that starts there; u32::MAX is the open edge of the data.
        let mut poly: Vec<([f32; 2], u32)> = vec![([-far, -far], u32::MAX), ([far, -far], u32::MAX), ([far, far], u32::MAX), ([-far, far], u32::MAX)];
        for &(d, n) in &list {
            if d > 4.0 * poly.iter().map(|p| p.0[0].powi(2) + p.0[1].powi(2)).fold(0.0, f32::max) { break }
            let q = [self.cells[n].x - c.x, self.cells[n].y - c.y];
            let side = |p: [f32; 2]| p[0] * q[0] + p[1] * q[1] - d * 0.5;
            if poly.iter().all(|p| side(p.0) <= 0.0) { continue }
            let mut cut = Vec::with_capacity(poly.len() + 1);
            for i in 0..poly.len() {
                let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
                let (sa, sb) = (side(a.0), side(b.0));
                let mix = || { let t = sa / (sa - sb); [a.0[0] + (b.0[0] - a.0[0]) * t, a.0[1] + (b.0[1] - a.0[1]) * t] };
                if sa <= 0.0 { cut.push(a); if sb > 0.0 { cut.push((mix(), n as u32)) } } else if sb <= 0.0 { cut.push((mix(), a.1)) }
            }
            poly = cut;
        }
        // a centre farther than twice the farthest corner cuts nothing off; an open side is the rim of the data
        let corner = poly.iter().filter(|p| p.1 != u32::MAX).map(|p| p.0[0].hypot(p.0[1])).fold(0.0, f32::max);
        let open = poly.iter().any(|p| p.1 == u32::MAX);
        let whole = if open { reach >= far } else { reach >= 2.0 * corner };
        // Where the rim bends inwards two sides meet far outside, in a thorn: a corner farther away than both the centres that make it lies in the open.
        let long = |n: u32| gap_of(&self.cells, k, n as usize); let mut ring = Vec::with_capacity(poly.len() + 1);
        for (i, p) in poly.iter().enumerate() {
            let before = poly[(i + poly.len() - 1) % poly.len()].1;
            if before != u32::MAX && p.1 != u32::MAX && p.0[0].powi(2) + p.0[1].powi(2) > 1.44 * long(before).max(long(p.1)) { ring.push(u32::MAX) }
            ring.push(p.1);
        }
        (ring, whole)
    }
    fn nearest(&self, x: f32, y: f32) -> Option<usize> { self.nearest_from(x, y, u32::MAX) }
    /// The cell a position lies in. From the cell of the pixel before, it walks from neighbour to neighbour.
    #[inline]
    fn nearest_from(&self, x: f32, y: f32, last: u32) -> Option<usize> {
        let dist = |k: usize| { let c = &self.cells[k]; (c.x - x).powi(2) + (c.y - y).powi(2) };
        let mut best = (f32::INFINITY, usize::MAX);
        let walk = |k: u32| {
            let mut best = (dist(k as usize), k as usize);
            loop {
                let from = best;
                for &n in &self.ring[from.1] { if n != u32::MAX { let d = dist(n as usize); if d < best.0 { best = (d, n as usize) } } }
                if best.1 == from.1 { return best }
            }
        };
        if last != u32::MAX { best = walk(last) } else { self.near(x, y, self.most, |k, d| { if d < best.0 { best = (d, k) } best.0 }) }
        if best.1 == usize::MAX { return None }
        // At the rim a cell ends where it would if the cells across from it lay on its open side too: a grid's edge is then straight, a
        // hexagon a hexagon. A side that has a real cell across is left to that one.
        let ring = self.ring.get(best.1)?;
        // A walk along a rim can stop at a cell that has all its sides and lies far off: nothing farther than twice its farthest neighbour is its own.
        if !ring.contains(&u32::MAX) {
            let wide = ring.iter().map(|&n| gap_of(&self.cells, best.1, n as usize)).fold(0.0, f32::max);
            if best.0 > wide * 4.0 { return if last == u32::MAX { None } else { self.nearest_from(x, y, u32::MAX) } }
        } else {
            let c = &self.cells[best.1]; let (px, py) = (x - c.x, y - c.y);
            let real = || ring.iter().filter(|n| **n != u32::MAX).map(|&n| { let q = &self.cells[n as usize]; (q.x - c.x, q.y - c.y) });
            let near = real().map(|q| q.0 * q.0 + q.1 * q.1).fold(f32::INFINITY, f32::min);
            // a cell alone reaches no farther than a usual one
            if best.0 > if near.is_finite() { near * 4.0 } else { self.size * self.size } { return if last == u32::MAX { None } else { self.nearest_from(x, y, u32::MAX) } }
            for (qx, qy) in real() {
                let d = qx * qx + qy * qy;
                if -(px * qx + py * qy) > d * 0.5 && !real().any(|r| -(r.0 * qx + r.1 * qy) > 0.8 * (d * (r.0 * r.0 + r.1 * r.1)).sqrt()) { return if last == u32::MAX { None } else { self.nearest_from(x, y, u32::MAX) } }
            }
        }
        Some(best.1)
    }
    /// Smooth value at a position in cell `k`: in the triangle of centres round it, each centre's value goes out along
    /// its own limited slope, and the three are joined so that each side depends on its two ends alone.
    #[inline]
    fn blend(&self, k: usize, x: f32, y: f32, values: &[f32], lean: &[[f32; 2]], base: f32) -> f32 {
        let (c, ring) = (&self.cells[k], &self.ring[k]);
        let v0 = values[c.id as usize];
        let (px, py) = (x - c.x, y - c.y);
        let n = ring.len();
        let mut top = v0;
        for &r in ring { if r != u32::MAX { top = top.max(values[self.cells[r as usize].id as usize]) } }
        if top <= base { return base }
        for i in 0..n {
            let (a, b) = (ring[i], ring[(i + 1) % n]);
            if a == u32::MAX || b == u32::MAX { continue }
            let (p, q) = (&self.cells[a as usize], &self.cells[b as usize]);
            let (ax, ay, bx, by) = (p.x - c.x, p.y - c.y, q.x - c.x, q.y - c.y);
            let det = ax * by - ay * bx;
            if det.abs() < 1e-9 { continue }
            let (s, t) = ((px * by - py * bx) / det, (ax * py - ay * px) / det);
            if s < -1e-4 || t < -1e-4 { continue }
            let (va, vb) = (values[p.id as usize], values[q.id as usize]);
            if (v0 + va + vb).is_nan() { return v0 }
            let w = [(1.0 - s - t).max(0.0), s.max(0.0), t.max(0.0)];
            let e = [(k, v0, px, py), (a as usize, va, px - ax, py - ay), (b as usize, vb, px - bx, py - by)];
            let (mut sum, mut all) = (0.0, 0.0);
            for (w, (cell, v, dx, dy)) in w.into_iter().zip(e) {
                let w = w * w * (3.0 - 2.0 * w);
                if w > 0.0 { sum += w * (v + lean[cell][0] * dx + lean[cell][1] * dy); all += w }
            }
            return sum / all;
        }
        v0
    }
    /// Every cell's slope from its neighbours, limited so that it carries the value past none of them.
    fn slopes(&self, values: &[f32]) -> Vec<[f32; 2]> {
        (0..self.cells.len()).into_par_iter().with_min_len(1024).map(|k| {
            let c = &self.cells[k];
            let v = values[c.id as usize];
            let (mut xx, mut xy, mut yy, mut xv, mut yv) = (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let (mut lo, mut hi) = (0.0f32, 0.0f32);
            for &n in &self.ring[k] {
                if n == u32::MAX { return [0.0; 2] }
                let q = &self.cells[n as usize];
                let d = values[q.id as usize] - v;
                if d.is_nan() { return [0.0; 2] }
                let (x, y) = (q.x - c.x, q.y - c.y);
                xx += x * x; xy += x * y; yy += y * y; xv += x * d; yv += y * d;
                lo = lo.min(d); hi = hi.max(d);
            }
            let det = xx * yy - xy * xy;
            if det <= 0.0 { return [0.0; 2] }
            let (gx, gy) = ((xv * yy - yv * xy) / det, (yv * xx - xv * xy) / det);
            let run = gx.hypot(gy) * ((xx + yy) / self.ring[k].len() as f32).sqrt();
            if run <= 0.0 { return [0.0; 2] }
            let f = (hi.min(-lo) / run).clamp(0.0, 1.0);
            [gx * f, gy * f]
        }).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// A mesh a hundred times finer at the coast than off shore, with a gap and a cell alone: every pixel has the cell that is nearest, and
    /// none beyond the rim. Before, a cell that found no other within three bins was drawn to the edge of the map.
    #[test]
    fn cells_of_very_different_size() {
        let mut s = 11u32; let mut r = || { s = s.wrapping_mul(1664525).wrapping_add(1013904223); (s >> 16) as f32 / 65536.0 - 0.5 };
        let mut p: Vec<(f32, f32)> = Vec::new();
        for j in 0..150 { for i in 0..150 { p.push((27.40 + 0.002 * (j as f32 + 0.3 * r()), -82.70 + 0.002 * (i as f32 + 0.3 * r()))) } }
        for j in 0..30 { for i in 0..15 { p.push((26.0 + 0.1 * (j as f32 + 0.3 * r()), -84.3 + 0.1 * (i as f32 + 0.3 * r()))) } }
        p.push((26.2, -81.0));
        let mesh = Mesh { lat: p.iter().map(|q| q.0).collect(), lon: p.iter().map(|q| q.1).collect() }; let (q, area) = (crate::Projection::for_bounds([-85.0, -80.0, 25.5, 29.5]), [-85.0, -80.0, 25.5, 29.5]); let view = View::new(q, area, 500, 400).unwrap(); let b = Bins::new(&mesh, &view);
        let (mut some, mut wrong) = (0, 0); let (mut last, mut right) = (u32::MAX, 0);
        for y in 0..400 { last = u32::MAX; for x in 0..500 {
            let (px, py) = (x as f32 + 0.5, y as f32 + 0.5); let k = b.nearest_from(px, py, last); last = k.map_or(u32::MAX, |k| k as u32);
            let Some(k) = k else { continue }; some += 1; let d = |c: &Cell| (c.x - px).hypot(c.y - py);
            let best = b.cells.iter().map(d).fold(f32::INFINITY, f32::min); if d(&b.cells[k]) > best + 1e-3 { wrong += 1 }
            let (lon, _) = view.inverse(px.into(), py.into()).unwrap(); if lon + view.proj.lon0() > -82.0 { right += 1 }
        } }
        let _ = last; assert_eq!(wrong, 0); assert!((35_000..60_000).contains(&some) && right < 60, "{some} pixels, {right} of them east of the mesh");
    }
    /// A mesh out of a file (latitudes, then longitudes, f32) named by MESH, drawn over MESH_BOX: no pixel far from its cell, each with its nearest cell.
    #[test]
    fn a_mesh_of_a_file() {
        let Ok(f) = std::env::var("MESH") else { return };
        let v: Vec<f32> = std::fs::read(f).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(); let n = v.len() / 2;
        let mesh = Mesh { lat: v[..n].to_vec(), lon: v[n..].to_vec() }; let a: Vec<f64> = std::env::var("MESH_BOX").unwrap().split(',').map(|x| x.parse().unwrap()).collect(); let area = [a[0], a[1], a[2], a[3]];
        let t = std::time::Instant::now(); let view = View::new(crate::Projection::for_bounds(area), area, 1600, 1010).unwrap(); let b = Bins::new(&mesh, &view); eprintln!("cells laid in {:.1} s", t.elapsed().as_secs_f64());
        let t = std::time::Instant::now(); let (mut some, mut wrong, mut far) = (0, 0, 0f32);
        for y in (0..1010).step_by(2) { let mut last = u32::MAX; for x in 0..1600 {
            let (px, py) = (x as f32 + 0.5, y as f32 + 0.5); let k = b.nearest_from(px, py, last); last = k.map_or(u32::MAX, |k| k as u32); let Some(k) = k else { continue }; some += 1;
            let d = gap_at(&b.cells[k], px, py); far = far.max(d.sqrt()); let mut best = f32::INFINITY; b.near(px, py, f32::INFINITY, |_, e| { best = best.min(e); best }); if d > best + 1e-2 { wrong += 1 }
        } }
        eprintln!("{some} pixels in {:.1} s, {wrong} not with their nearest cell, the farthest {far:.1} pixels from its centre", t.elapsed().as_secs_f64()); assert!(wrong * 1000 < some, "{wrong} of {some}");
    }
    fn gap_at(c: &Cell, x: f32, y: f32) -> f32 { (c.x - x).powi(2) + (c.y - y).powi(2) }
    #[test]
    fn the_curve_never_leaves_its_two_ends() {
        let mut s = 7u32;
        let mut r = || { s = s.wrapping_mul(1664525).wrapping_add(1013904223); (s >> 16) as f32 / 65536.0 * 80.0 - 20.0 };
        for _ in 0..20000 {
            let (a, b, c, d, t) = (r(), r(), r(), r(), (r() + 20.0) / 80.0);
            let v = curve(a, b, c, d, t);
            assert!(v >= b.min(c) - 1e-3 && v <= b.max(c) + 1e-3, "{a} {b} {c} {d} {t} {v}");
            assert_eq!(curve(a, b, c, d, 0.0), b);
        }
    }
}

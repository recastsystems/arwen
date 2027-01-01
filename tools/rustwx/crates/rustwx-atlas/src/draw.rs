//! The weather on the ground: the field's own colours, lines of equal value, arrows, marks, and the towns.
use crate::look::{Look, Scale};
use crate::scene::{Scene, lit, mix, smooth};
use image::RgbaImage;
use rayon::prelude::*;
use rustwx_fast::field::{Mesh, Placed};
use rustwx_fast::{Grid, Mode, Palette};
use rustwx_radarscreen::data::Polar;
use rustwx_radarscreen::geo::{MILE_KM, Proj};
use rustwx_render::relief::letters::{self, Box2, Room};
use rustwx_render::relief::look::{Rgb, hex};
use rustwx_render::relief::{ink, number};
use std::borrow::Cow;

/// Where the values lie. Cells much smaller than a pixel are put together in square blocks first, so that the largest
/// value (or the mean) of each block is drawn and none falls between two pixels.
#[derive(Clone)]
pub struct Cells { grid: std::sync::Arc<Grid>, block: Option<(usize, usize, usize)>, pool: Pool }
/// Which of several cells in one pixel is drawn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Pool { Mean, Max, Min, /// the largest of either sign
    Size }
impl Pool { pub fn of(l: &Look) -> Self { match l.pool.as_str() { "max" => Self::Max, "min" => Self::Min, "size" => Self::Size, _ => Self::Mean } } }
impl Cells {
    pub fn rows(scene: &Scene, nx: usize, ny: usize, lat: &[f32], lon: &[f32], pool: Pool) -> Result<Self, String> {
        if nx < 2 || ny < 2 || lat.len() != nx * ny || lon.len() != nx * ny { return Err("a field needs rows and columns with a place for every cell".into()) }
        // The size of a cell on the picture: the middle of many, since a corner may lie off the map.
        let mut size: Vec<f64> = (0..400).filter_map(|n| {
            let (i, j) = ((n % 20) * (nx - 2) / 19, (n / 20) * (ny - 2) / 19);
            let k = j * nx + i;
            let at = |k: usize| scene.view.place(lon[k].into(), lat[k].into());
            let (a, b, c) = (at(k)?, at(k + 1)?, at(k + nx)?);
            Some((b.0 - a.0).hypot(b.1 - a.1).min((c.0 - a.0).hypot(c.1 - a.1)))
        }).collect();
        size.sort_by(f64::total_cmp);
        let cell = size.get(size.len() / 2).copied().unwrap_or(1.0).max(1e-6);
        let g = if cell < 0.75 { (1.0 / cell).round().max(2.0) as usize } else { 1 };
        if g == 1 || nx <= 2 * g || ny <= 2 * g { return Ok(Self { grid: Grid::rows(nx, ny, lat.to_vec(), lon.to_vec())?.into(), block: None, pool }) }
        let (px, py) = (nx / g, ny / g);
        // The middle of a block, between its two middle cells.
        let mid = |v: &[f32], k: usize| { let (i, j) = (k % px * g, k / px * g); let (a, b) = ((g - 1) / 2, g / 2); (v[(j + a) * nx + i + a] + v[(j + b) * nx + i + b]) * 0.5 };
        let la: Vec<f32> = (0..px * py).into_par_iter().map(|k| mid(lat, k)).collect();
        let lo: Vec<f32> = (0..px * py).into_par_iter().map(|k| mid(lon, k)).collect();
        Ok(Self { grid: Grid::rows(px, py, la, lo)?.into(), block: Some((g, nx, px)), pool })
    }
    pub fn mesh(lat: Vec<f32>, lon: Vec<f32>) -> Self { Self { grid: Grid::Centres(Mesh { lat, lon }).into(), block: None, pool: Pool::Max } }
    pub fn values<'a>(&self, v: &'a [f32]) -> Cow<'a, [f32]> { self.pooled(v, self.pool) }
    /// The mean of each block: for the parts of the wind, whose largest value would not be a wind that blows.
    pub fn mean<'a>(&self, v: &'a [f32]) -> Cow<'a, [f32]> { self.pooled(v, Pool::Mean) }
    fn pooled<'a>(&self, v: &'a [f32], pool: Pool) -> Cow<'a, [f32]> {
        let Some((g, nx, px)) = self.block else { return Cow::Borrowed(v) };
        Cow::Owned((0..self.grid.len()).into_par_iter().map(|k| {
            let (i, j) = (k % px * g, k / px * g);
            let (mut s, mut n, mut m) = (0.0, 0, f32::NAN);
            for b in j..j + g { for &q in &v[b * nx + i..b * nx + i + g] { if q.is_finite() { s += q; n += 1; m = match pool { Pool::Min => m.min(q), Pool::Size if q.abs() < m.abs() => m, Pool::Size => q, _ => m.max(q) } } } }
            if n == 0 { f32::NAN } else if pool == Pool::Mean { s / n as f32 } else { m }
        }).collect())
    }
    /// The same cells for a field that takes another one of several in a pixel.
    pub fn taking(&self, pool: Pool) -> Self { Self { pool, ..self.clone() } }
    pub fn place_again<'a>(&'a self, scene: &'a Scene, fit: &rustwx_fast::field::Fit) -> Placed<'a> { Placed::again(&self.grid, &scene.view, fit) }
    pub fn place<'a>(&'a self, scene: &'a Scene) -> Placed<'a> { Placed::new(&self.grid, &scene.view) }
    pub fn centre(&self, k: usize) -> (f64, f64) { self.grid.centre(k) }
    pub fn len(&self) -> usize { self.grid.len() }
    pub fn is_empty(&self) -> bool { self.len() == 0 }
}

pub enum Field<'a> {
    Cells { cells: &'a Cells, placed: &'a Placed<'a>, values: Cow<'a, [f32]> },
    /// A radar scan, or a forecast scanned the same way, in its own gates.
    Scan(&'a Polar),
}
pub struct Lines<'a> {
    pub placed: &'a Placed<'a>,
    pub values: Cow<'a, [f32]>,
    /// At these values, or at every multiple of `step`; every `every`-th is heavier and carries its number.
    pub levels: Vec<f32>,
    pub step: f32,
    pub every: i64,
    pub color: Rgb,
    pub width: f32,
    /// Write H and L where the field has its tops and bottoms.
    pub centres: bool,
}
pub struct Arrows<'a> { pub placed: &'a Placed<'a>, pub u: Cow<'a, [f32]>, pub v: Cow<'a, [f32]>, pub least: f32, pub full: f32 }
#[derive(Default)]
pub struct Marks {
    /// The radar: place and name, with rings of distance round it.
    pub radar: Option<(f64, f64, String)>,
    /// Longitude, latitude and radius in miles of a circle round what the picture is about.
    pub circle: Option<(f64, f64, f64)>,
    pub track: Vec<(f64, f64)>,
    pub stations: Vec<(f64, f64, String)>,
    /// Observations: longitude, latitude, value in the unit of the map, and whether it was used.
    pub dots: Vec<(f64, f64, f32, bool)>,
    /// Lines given from outside, such as the path of a storm or the frame of a nest, and names on the map.
    pub traces: Vec<Trace>,
    pub names: Vec<Name>,
}
/// A line through longitude and latitude, `width` pixels wide on a page of 1050.
#[derive(Clone, Debug, PartialEq)]
pub struct Trace { pub points: Vec<(f64, f64)>, pub closed: bool, pub width: f32, pub color: Rgb }
/// A name with its middle at longitude and latitude, `size` times as large as a town's.
#[derive(Clone, Debug, PartialEq)]
pub struct Name { pub lon: f64, pub lat: f64, pub text: String, pub size: f32, pub color: Rgb }
pub struct Panel<'a> {
    pub field: Field<'a>,
    pub look: &'a Look,
    pub scale: &'a Scale,
    pub mode: Mode,
    pub lines: Vec<Lines<'a>>,
    pub arrows: Option<Arrows<'a>>,
    pub marks: Marks,
}
/// What the picture shows, for the bar and the receipt.
#[derive(Clone, Debug, Default)]
pub struct Seen { pub range: Option<(f32, f32)>, pub top: Option<(f32, f64, f64)>, pub veiled: bool, pub towns: Vec<(String, Option<f32>)>, /// Of a field of codes: those that are on the map.
    pub codes: Vec<i32> }

/// The scan's colours. Every pixel takes the gate it lies in; a pixel cut by a gate's edge is split in nine.
fn scan_layer(scene: &Scene, p: &Polar, palette: &Palette) -> Vec<[f32; 4]> {
    let (w, h) = (scene.view.w, scene.view.h);
    let proj = Proj::new(p.lat, p.lon);
    let gate = |lon: f64, lat: f64| -> u32 {
        let (e, n) = proj.fwd(lat, lon);
        if !p.covers(e, n) { return u32::MAX }
        p.at(e, n).filter(|i| p.v[*i].is_finite()).map_or(u32::MAX - 1, |i| i as u32)
    };
    let mid: Vec<u32> = scene.places.par_iter().map(|q| if q[0].is_nan() { u32::MAX } else { gate(q[0].into(), q[1].into()) }).collect();
    let color = |g: u32| match g { u32::MAX => [0.0, 0.0, 0.0, -1.0], k if k == u32::MAX - 1 => [0.0; 4], k => palette.at(p.v[k as usize]) };
    let lon0 = scene.view.proj.lon0();
    let mut out = vec![[0f32; 4]; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| for (x, o) in row.iter_mut().enumerate() {
        let k = y * w + x;
        let edge = (x > 0 && mid[k - 1] != mid[k]) || (x + 1 < w && mid[k + 1] != mid[k]) || (y > 0 && mid[k - w] != mid[k]) || (y + 1 < h && mid[k + w] != mid[k]);
        *o = color(mid[k]);
        if edge && mid[k] != u32::MAX {
            let mut s = [0f32; 4];
            for j in 0..3 { for i in 0..3 {
                let q = scene.view.inverse(x as f64 + (f64::from(i) + 0.5) / 3.0, y as f64 + (f64::from(j) + 0.5) / 3.0).map_or(u32::MAX, |p| gate(p.0 + lon0, p.1));
                let c = color(q);
                if c[3] > 0.0 { for n in 0..4 { s[n] += c[n] / 9.0 } }
            } }
            *o = s;
        }
    });
    out
}

/// The ground with its map lines and no weather.
pub fn bare(scene: &Scene) -> Vec<Rgb> {
    let mut rgb = scene.under.clone();
    for l in &scene.lines { rgb.par_iter_mut().zip(&l.mask).for_each(|(o, m)| if *m > 0 { *o = mix(*o, l.color, f32::from(*m) / 255.0 * l.alpha) }) }
    rgb
}

/// Ground, field, map lines and lines of equal value.
pub fn paint(scene: &Scene, panel: &Panel) -> (Vec<Rgb>, Seen, Vec<Label>) {
    let (w, h, u) = (scene.view.w, scene.view.h, scene.u);
    let look = panel.look;
    let mut seen = Seen::default();
    let (mut layer, cell) = match &panel.field {
        Field::Scan(p) => (scan_layer(scene, p, &panel.scale.palette), 1.0),
        Field::Cells { placed, values, .. } => {
            // A model's shore is made of its own cells; at sea the true shore cuts them, with nothing missing in between.
            let grown = look.sea.then(|| placed.to_shore(values));
            (placed.layer(grown.as_deref().unwrap_or(values), &panel.scale.palette, panel.mode), 1.0 / placed.cells_per_pixel().max(1e-6))
        }
    };
    if let (true, Field::Cells { placed, .. }) = (look.standing, &panel.field) {
        let c = if scene.theme.dark { hex("#14283a") } else { hex("#d3dde2") };
        layer.par_iter_mut().enumerate().for_each(|(k, o)| if o[3] < 0.0 && placed.cell((k % w) as f64 + 0.5, (k / w) as f64 + 0.5).is_some() {
            *o = if scene.water[k] > 0.5 { [0.0; 4] } else { [c[0] * 255.0, c[1] * 255.0, c[2] * 255.0, 1.0] };
        });
    }
    // ---- where there is no value ----
    let missing = layer.par_iter().zip(&scene.places).filter(|(c, p)| c[3] < 0.0 && !p[0].is_nan()).count();
    let veil = look.veil.unwrap_or(true) || matches!(panel.field, Field::Scan(_));
    let hidden = |k: usize| look.sea && (scene.water[k] < 0.5 || scene.lake[k] > 0.5) || look.land && scene.water[k] > 0.5;
    let missed = if look.sea || look.land { layer.par_iter().enumerate().filter(|(k, c)| c[3] < 0.0 && !scene.places[*k][0].is_nan() && !hidden(*k)).count() } else { missing };
    // A few pixels beside the grid are its rim. A cell of the grid without a value is said however small it is.
    let hole = |k: usize| layer[k][3] < 0.0 && !scene.places[k][0].is_nan() && !hidden(k)
        && matches!(&panel.field, Field::Cells { placed, values, .. } if placed.cell((k % w) as f64 + 0.5, (k / w) as f64 + 0.5).is_some_and(|c| !values[c].is_finite()));
    seen.veiled = veil && (missed * 400 > w * h || missed > 0 && (0..w * h).into_par_iter().any(hole));
    // The rim of a round region is drawn round: the stairs of its cells are smoothed, nothing inside moves.
    let cover: Vec<f32> = if seen.veiled {
        let mask: Vec<f32> = layer.par_iter().map(|c| f32::from(u8::from(c[3] >= 0.0))).collect();
        let r = (cell as f32 * 1.1).clamp(1.0, 14.0) as usize;
        ink::blur(&mask, w, h, r).into_par_iter().map(|v| smooth(0.42, 0.58, v)).collect()
    } else { Vec::new() };
    if let (false, Field::Cells { placed, values, .. }) = (look.classes.is_empty(), &panel.field) {
        let mut all: Vec<i32> = (0..h / 2).into_par_iter().flat_map_iter(|y| { let mut row: Vec<i32> = (0..w / 2).filter(|x| layer[y * 2 * w + x * 2][3] >= 0.0).filter_map(|x| placed.cell(x as f64 * 2.0 + 0.5, y as f64 * 2.0 + 0.5)).map(|c| values[c].round() as i32).collect(); row.sort_unstable(); row.dedup(); row }).collect();
        all.sort_unstable();
        all.dedup();
        seen.codes = all;
    }
    // Cells large enough to be seen one by one get a thin edge.
    let edges: Vec<u8> = match &panel.field {
        Field::Cells { placed, .. } if panel.mode == Mode::Cells && cell > 9.0 * f64::from(u) => {
            let id: Vec<u32> = (0..w * h).into_par_iter().map(|k| if layer[k][3] > 0.0 { placed.cell((k % w) as f64 + 0.5, (k / w) as f64 + 0.5).map_or(u32::MAX, |c| c as u32) } else { u32::MAX }).collect();
            (0..w * h).into_par_iter().map(|k| u8::from(k % w + 1 < w && id[k + 1] != id[k]) + u8::from(k + w < w * h && id[k + w] != id[k])).collect()
        }
        _ => Vec::new(),
    };
    let (dry_light, sea_light) = match (look.light, scene.theme.dark) { (Some(l), _) => (l, l * 0.4), (None, true) => (0.12, 0.05), (None, false) => (0.2, 0.0) };
    let mut rgb = scene.under.clone();
    rgb.par_iter_mut().enumerate().for_each(|(k, o)| {
        if scene.places[k][0].is_nan() { return }
        let (c, wet) = (&layer[k], scene.water[k]);
        // Smoothing the rim would close a small hole and leave bare ground in it, as if there were nothing there.
        let held = if cover.is_empty() { 1.0 } else if c[3] < 0.0 { 0.0 } else { cover[k] };
        if held < 1.0 {
            let mut hold = 1.0 - held;
            if look.sea { hold *= wet }
            if look.land { hold *= 1.0 - wet }
            *o = mix(*o, scene.theme.veil, hold * if scene.theme.dark { 0.55 } else { 0.42 });
        }
        if c[3] <= 0.0 { return }
        let c = &if edges.is_empty() || edges[k] == 0 { *c } else { let d = 1.0 - f32::from(edges[k]) * 0.14; [c[0] * d, c[1] * d, c[2] * d, c[3]] };
        let mut a = c[3].min(1.0) * held;
        if look.land { a *= 1.0 - wet }
        if look.sea { a *= wet * (1.0 - scene.lake[k]) }
        let i = 1.0 / c[3] / 255.0;
        let s = (scene.sun[k] - 1.0) * (dry_light * (1.0 - wet) + sea_light * wet) * scene.theme.manner.light;
        *o = mix(*o, lit([c[0] * i, c[1] * i, c[2] * i], 1.0 + s), a);
    });
    for l in &scene.lines {
        rgb.par_iter_mut().zip(&l.mask).for_each(|(o, m)| if *m > 0 { *o = mix(*o, l.color, f32::from(*m) / 255.0 * l.alpha) });
    }
    let mut labels = Vec::new();
    for l in &panel.lines { contour(scene, l, &mut rgb, &mut labels, u) }
    (rgb, seen, labels)
}

/// A number on a line, or the H and L of a pressure map, waiting for a free place.
pub struct Label { x: f32, y: f32, text: String, size: f32, color: Rgb, under: Option<String> }

fn even(v: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    let held: Vec<f32> = v.par_iter().map(|q| if q.is_finite() { *q } else { 0.0 }).collect();
    let there: Vec<f32> = v.par_iter().map(|q| f32::from(u8::from(q.is_finite()))).collect();
    let (a, b) = (ink::blur(&held, w, h, r), ink::blur(&there, w, h, r));
    (0..v.len()).into_par_iter().map(|k| if v[k].is_finite() && b[k] > 0.05 { a[k] / b[k] } else { f32::NAN }).collect()
}

fn contour(scene: &Scene, l: &Lines, rgb: &mut [Rgb], labels: &mut Vec<Label>, u: f32) {
    let (w, h) = (scene.view.w, scene.view.h);
    // The raster of coarse or rough values makes ragged lines: they are drawn from its smooth form, holes kept.
    let raw = l.placed.raster(&l.values);
    let soft = ((7.0 * u) as usize).max(2);
    let v = even(&raw, w, h, soft);
    let near = |q: f32| -> (f32, bool) {
        if l.levels.is_empty() { let n = (q / l.step).round(); (n * l.step, (n as i64).rem_euclid(l.every.max(1)) == 0) }
        else { (l.levels.iter().copied().min_by(|a, b| (a - q).abs().total_cmp(&(b - q).abs())).unwrap_or(f32::NAN), true) }
    };
    let slope = |x: usize, y: usize| ((v[y * w + x + 1] - v[y * w + x - 1]) * 0.5, (v[(y + 1) * w + x] - v[(y - 1) * w + x]) * 0.5);
    rgb.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        if y == 0 || y + 1 >= h { return }
        for x in 1..w - 1 {
            let q = v[y * w + x];
            let (gx, gy) = slope(x, y);
            let g = gx.hypot(gy);
            if !(g > 0.0) { continue }
            let (level, heavy) = near(q);
            // A line is where the value truly passes the level, not where a flat place comes close to it.
            let d = (q - level).abs() / g;
            // At the rim of a globe the lines would run into one black band.
            let step = if l.levels.is_empty() { l.step } else { 0.0 };
            let faint = if step > 0.0 { smooth(2.4 * u, 4.6 * u, step / g) } else { 1.0 };
            if faint <= 0.0 { continue }
            let half = l.width * u * if heavy && l.every > 1 { 0.75 } else { 0.5 };
            if d > half + if l.width > 3.0 { 3.2 } else { 2.4 } * u { continue }
            let r = (half + if l.width > 3.0 { 2.8 } else { 2.0 } * u).ceil() as usize;
            let (x0, x1, y0, y1) = (x.saturating_sub(r), (x + r).min(w - 1), y.saturating_sub(r), (y + r).min(h - 1));
            let (mut below, mut above) = (false, false);
            for (a, b) in [(x0, y), (x1, y), (x, y0), (x, y1), (x0, y0), (x1, y1), (x0, y1), (x1, y0)] { let t = v[b * w + a]; below |= t < level; above |= t >= level }
            if !(below && above) { continue }
            // A line of more than 3 pixels wants a white edge that shows.
            let (edge, most) = if l.width > 3.0 { (2.2, 0.95) } else { (1.5, 0.38) };
            let case = (half + edge * u + 0.5 - d).clamp(0.0, 1.0) * most * faint;
            row[x] = mix(row[x], scene.theme.halo, case);
            row[x] = mix(row[x], l.color, (half + 0.5 - d).clamp(0.0, 1.0) * faint);
        }
    });
    let (edge, step) = ((70.0 * u) as usize, (22.0 * u) as usize);
    let mut own: Vec<(f32, f32, f32)> = Vec::new();
    // A line that nowhere runs across gets its number where it stands upright.
    for (upright, y) in [false, true].into_iter().flat_map(|k| (edge..h.saturating_sub(edge)).step_by(step.max(1)).map(move |y| (k, y))) {
        let have: Vec<f32> = if upright { own.iter().map(|o| o.2).collect() } else { Vec::new() };
        for x in edge..w.saturating_sub(edge) {
            let (a, b) = (v[y * w + x], v[y * w + x + 1]);
            if !(a.is_finite() && b.is_finite()) { continue }
            let (level, heavy) = near((a + b) * 0.5);
            if !heavy || !(a.min(b) <= level && a.max(b) > level) { continue }
            let (gx, gy) = slope(x, y);
            // Letters stand upright, so they want a line that runs across.
            if !upright && gy.abs() < gx.abs() * 1.6 || have.contains(&level) { continue }
            if own.iter().any(|o| (o.0 - x as f32).hypot(o.1 - y as f32) < if o.2 == level { 420.0 * u } else { 90.0 * u }) { continue }
            own.push((x as f32, y as f32, level));
            labels.push(Label { x: x as f32, y: y as f32, text: number(level), size: 18.0 * u, color: l.color, under: None });
        }
    }
    if l.centres {
        let r = (85.0 * u) as i64;
        let s = (r / 9).max(1);
        for y in (r..h as i64 - r).step_by(6) { for x in (r..w as i64 - r).step_by(6) {
            let c = v[y as usize * w + x as usize];
            if !c.is_finite() { continue }
            let (mut hi, mut lo, mut most) = (true, true, 0f32);
            'ring: for j in -9..=9 { for i in -9..=9 {
                if (i, j) == (0, 0) || i * i + j * j > 81 { continue }
                let q = v[(y + j * s) as usize * w + (x + i * s) as usize];
                if !q.is_finite() { (hi, lo) = (false, false); break 'ring }
                hi &= q <= c; lo &= q >= c; most = most.max((q - c).abs());
                if !hi && !lo { break 'ring }
            } }
            if !(hi || lo) || most < l.step { continue }
            // The number is the field's own top or bottom beside the letter: the smooth form is up to several millibars too weak.
            let own = (-(soft as i64) * 3..=soft as i64 * 3).flat_map(|j| (-(soft as i64) * 3..=soft as i64 * 3).map(move |i| (i, j)))
                .filter_map(|(i, j)| Some(raw[usize::try_from(y + j).ok().filter(|v| *v < h)? * w + usize::try_from(x + i).ok().filter(|v| *v < w)?]))
                .filter(|q| q.is_finite()).fold(c, |a, q| if hi { a.max(q) } else { a.min(q) });
            let (x, y) = (x as f32, y as f32);
            if labels.iter().any(|q| q.under.is_some() && (q.x - x).hypot(q.y - y) < 110.0 * u) { continue }
            labels.push(Label { x, y, text: if hi { "H" } else { "L" }.into(), size: 46.0 * u, color: if hi { hex("#1546b0") } else { hex("#c01818") }, under: Some(format!("{own:.0}")) });
        } }
    }
}

fn blend(img: &mut RgbaImage, x0: usize, y0: usize, w: usize, mask: &[u8], c: Rgb, a: f32) {
    let cw = img.width() as usize;
    let raw: &mut [u8] = img;
    raw.par_chunks_mut(cw * 4).skip(y0).zip(mask.par_chunks(w)).for_each(|(row, m)| for (p, m) in row[x0 * 4..(x0 + w) * 4].chunks_mut(4).zip(m) {
        if *m > 0 { let k = f32::from(*m) / 255.0 * a; for n in 0..3 { p[n] = (f32::from(p[n]) * (1.0 - k) + c[n] * 255.0 * k + 0.5) as u8 } }
    });
}

/// Everything written on the map, largest things first; nothing touches anything else.
pub fn write(img: &mut RgbaImage, ox: usize, oy: usize, scene: &Scene, panel: &Panel, seen: &mut Seen, labels: &[Label]) {
    let (w, h, u) = (scene.view.w, scene.view.h, scene.u);
    let (look, t) = (panel.look, &scene.theme);
    let (fx, fy) = (ox as f32, oy as f32);
    let halo = |r: f32| Some((t.halo, r * u));
    let mut room = Room { nx: w as f32, ny: h as f32, taken: Vec::new() };
    let stroke = |img: &mut RgbaImage, l: &[Vec<(f32, f32)>], width: f32, c: Rgb, a: f32| blend(img, ox, oy, w, &ink::stroke(l, width, 1.0, w, h), c, a);
    let circle = |x: f32, y: f32, r: f32| -> Vec<(f32, f32)> { (0..=120).map(|k| { let a = k as f32 * std::f32::consts::TAU / 120.0; (x + r * a.sin(), y + r * a.cos()) }).collect() };

    // ---- scale of miles ----
    let across = scene.km * w as f64 / MILE_KM;
    let bar = [1.0, 2.0, 5.0, 10.0, 20.0, 25.0, 50.0, 100.0, 200.0].into_iter().rfind(|b| *b < across * 0.2).unwrap_or(1.0);
    if scene.span < 14.0 {
        let long = (bar * MILE_KM / scene.km) as f32;
        let (x, y) = (w as f32 - long - 22.0 * u, h as f32 - 16.0 * u);
        let text = if bar == 1.0 { "1 mile".into() } else { format!("{bar:.0} miles") };
        let l = [vec![(x, y - 6.0 * u), (x, y), (x + long, y), (x + long, y - 6.0 * u)]];
        stroke(img, &l, 4.6 * u, t.halo, 0.8);
        stroke(img, &l, 1.9 * u, t.ink, 1.0);
        let tw = letters::width(&text, 19.0 * u, false);
        letters::put(img, &text, fx + x + (long - tw) * 0.5, fy + y - 28.0 * u, 19.0 * u, false, t.ink, halo(2.2));
        room.taken.push(Box2 { x: x - 12.0 * u, y: y - 32.0 * u, w: long + 30.0 * u, h: 50.0 * u });
    }

    // ---- radar and its rings, track and circle ----
    if let Some((lon, lat, name)) = &panel.marks.radar {
        let p = Proj::new(*lat, *lon);
        let step = if across > 330.0 { 50.0 } else if across > 110.0 { 25.0 } else if across > 28.0 { 10.0 } else { 5.0 };
        let (mut rings, mut names) = (Vec::new(), Vec::new());
        for n in 1..=(260.0 / step) as usize {
            let r = n as f64 * step * MILE_KM;
            let mut run = Vec::new();
            let (mut best, mut here) = ((0usize, 0usize), 0usize);
            for a in 0..=360 {
                let (s, c) = f64::from(a).to_radians().sin_cos();
                let (la, lo) = p.inv(r * s, r * c);
                let q = scene.view.place(lo, la).map_or((f32::NAN, f32::NAN), |q| (q.0 as f32, q.1 as f32));
                let inside = q.0 > 40.0 * u && q.1 > 24.0 * u && q.0 < w as f32 - 60.0 * u && q.1 < h as f32 - 50.0 * u;
                if inside { here += 1; if here > best.1 { best = (a as usize, here) } } else { here = 0 }
                run.push(q);
            }
            if best.1 > 6 { names.push((run[best.0 - best.1 / 2], format!("{:.0} mi", n as f64 * step))) }
            if run.iter().any(|q| q.0 >= 0.0 && q.1 >= 0.0 && q.0 < w as f32 && q.1 < h as f32) { rings.push(run) }
        }
        stroke(img, &rings, 1.1 * u, t.grey, 0.5);
        for (q, text) in names {
            let tw = letters::width(&text, 17.0 * u, false);
            let b = Box2 { x: q.0 - tw * 0.5, y: q.1 - 9.0 * u, w: tw, h: 18.0 * u };
            if room.taken.iter().all(|k| !k.meets(&b, 4.0)) { letters::put(img, &text, fx + b.x, fy + b.y, 17.0 * u, false, t.grey, halo(2.0)); room.taken.push(b) }
        }
        if let Some((x, y)) = scene.px(*lon, *lat) {
            for (width, c) in [(4.6, t.halo), (2.1, t.accent)] { stroke(img, &[circle(x, y, 7.0 * u), circle(x, y, 1.0 * u)], width * u, c, 1.0) }
            let tw = letters::width(name, 19.0 * u, true);
            if let Some((a, b)) = room.seat(x, y, 9.0 * u, tw, 19.0 * u, 4.0 * u) { letters::put(img, name, fx + a, fy + b, 19.0 * u, true, t.accent, halo(2.4)) }
        }
    }
    let track: Vec<(f32, f32)> = panel.marks.track.iter().filter_map(|p| scene.view.place(p.0, p.1)).map(|p| (p.0 as f32, p.1 as f32)).collect();
    if track.len() > 1 {
        let l = [track.clone()];
        stroke(img, &l, 5.0 * u, t.halo, 0.6);
        stroke(img, &l, 2.0 * u, t.ink, 0.9);
        for p in &track { letters::spot(img, fx + p.0, fy + p.1, 2.4 * u, 1.4 * u, t.ink, t.halo) }
    }
    for t_ in &panel.marks.traces {
        // A line that leaves the map is cut where it leaves.
        let mut parts: Vec<Vec<(f32, f32)>> = vec![Vec::new()];
        let first = t_.points.first().copied().filter(|_| t_.closed);
        for p in t_.points.iter().copied().chain(first) {
            match scene.view.place(p.0, p.1) { Some(q) => { let n = parts.len() - 1; parts[n].push((q.0 as f32, q.1 as f32)) } None => parts.push(Vec::new()) }
        }
        parts.retain(|p| p.len() > 1);
        stroke(img, &parts, (t_.width + 2.6) * u, t.halo, 0.75);
        stroke(img, &parts, t_.width * u, t_.color, 1.0);
    }
    for n in &panel.marks.names {
        let Some((x, y)) = scene.px(n.lon, n.lat) else { continue };
        let px = 21.0 * u * n.size;
        let (w, h) = (letters::width(&n.text, px, true), px);
        let (x, y) = ((x - w * 0.5).clamp(4.0 * u, (scene.view.w as f32 - w - 4.0 * u).max(4.0 * u)), (y - h * 0.5).clamp(4.0 * u, (scene.view.h as f32 - h - 4.0 * u).max(4.0 * u)));
        letters::put(img, &n.text, fx + x, fy + y, px, true, n.color, halo(3.2 * n.size));
        room.taken.push(Box2 { x: x - 3.0 * u, y: y - 3.0 * u, w: w + 6.0 * u, h: h + 8.0 * u });
    }
    if let Some((lon, lat, miles)) = panel.marks.circle {
        if let Some((x, y)) = scene.px(lon, lat) {
            let r = ((miles * MILE_KM / scene.km) as f32).max(18.0 * u);
            for (width, c, a) in [(5.4, t.halo, 0.75), (2.5, t.ink, 1.0)] { stroke(img, &[circle(x, y, r)], width * u, c, a) }
            room.taken.push(Box2 { x: x - r, y: y - r, w: 2.0 * r, h: 2.0 * r });
        }
    }

    // ---- highest value ----
    let least = look.clear.unwrap_or(f32::MIN);
    let mut cells: Vec<(f32, f32, f32, u32)> = Vec::new();
    if let Field::Cells { cells: c, values, .. } = &panel.field {
        cells = (0..c.len()).into_par_iter().with_min_len(2048).filter_map(|k| {
            let v = values[k];
            if !v.is_finite() { return None }
            let (lon, lat) = c.centre(k);
            let (x, y) = scene.px(lon, lat)?;
            let q = y as usize * w + x as usize;
            (!(look.land && scene.water[q] > 0.5 || look.sea && (scene.water[q] < 0.5 || scene.lake[q] > 0.5))).then_some((x, y, v, k as u32))
        }).collect();
        if let Some(top) = cells.iter().max_by(|a, b| a.2.total_cmp(&b.2)) {
            let lo = cells.par_iter().map(|c| c.2).reduce(|| f32::MAX, f32::min);
            let (lon, lat) = c.centre(top.3 as usize);
            seen.range = Some((lo, top.2));
            seen.top = Some((top.2, lon, lat));
            if let (Some(unit), true) = (&look.peak, top.2 > look.solid.unwrap_or(f32::MIN)) {
                let text = format!("Max {} {}", if top.2 < 10.0 && unit != "mph" { format!("{:.1}", top.2) } else { format!("{:.0}", top.2) }, match unit.as_str() { "feet" => "ft", "inches" => "in", o => o });
                let px = 18.0 * u;
                let tw = letters::width(&text, px, true);
                if let Some((a, b)) = room.seat(top.0, top.1, 6.0 * u, tw, px, 5.0 * u) {
                    letters::spot(img, fx + top.0, fy + top.1, 3.4 * u, 1.7 * u, t.halo, t.ink);
                    letters::put(img, &text, fx + a, fy + b - px * 0.08, px, true, t.ink, halo(2.4));
                }
            }
        }
    }
    for l in labels.iter().filter(|l| l.under.is_some()) {
        let b = Box2 { x: l.x - 24.0 * u, y: l.y - 26.0 * u, w: 48.0 * u, h: 62.0 * u };
        if b.x < 0.0 || b.y < 0.0 || room.taken.iter().any(|k| k.meets(&b, 6.0 * u)) { continue }
        let tw = letters::width(&l.text, l.size, true);
        letters::put(img, &l.text, fx + l.x - tw * 0.5, fy + l.y - l.size * 0.6, l.size, true, l.color, halo(3.0));
        if let Some(s) = &l.under { let tw = letters::width(s, 20.0 * u, true); letters::put(img, s, fx + l.x - tw * 0.5, fy + l.y + l.size * 0.36, 20.0 * u, true, l.color, halo(2.4)) }
        room.taken.push(b);
    }
    for (lon, lat, text) in &panel.marks.stations {
        let Some((x, y)) = scene.px(*lon, *lat) else { continue };
        let px = 21.0 * u;
        let tw = letters::width(text, px, true);
        if let Some((a, b)) = room.seat(x, y, 7.0 * u, tw, px, 5.0 * u) {
            letters::spot(img, fx + x, fy + y, 4.4 * u, 2.0 * u, t.accent, t.halo);
            letters::put(img, text, fx + a, fy + b - px * 0.08, px, true, t.accent, halo(2.8));
        }
    }

    // ---- observations: the colour of the map's own scale; crossed out where refused ----
    let mut spots: Vec<(f32, f32)> = Vec::new();
    // The refused ones first, so that a used one beside them lies on top.
    for (lon, lat, value, used) in panel.marks.dots.iter().filter(|d| !d.3).chain(panel.marks.dots.iter().filter(|d| d.3)) {
        let Some((x, y)) = scene.px(*lon, *lat) else { continue };
        let (c, a) = panel.scale.at(panel.scale.place(*value));
        let c = mix(if t.dark { hex("#3a424c") } else { hex("#ffffff") }, c, a);
        let r = 6.2 * u;
        for (r, col) in [(r + 2.6 * u, t.halo), (r + 1.2 * u, t.ink), (r, c)] { disc(img, fx + x, fy + y, r, col) }
        if !*used { for (w, col) in [(2.6 * u, t.halo), (1.1 * u, t.ink)] { cross(img, fx + x, fy + y, r + 3.4 * u, w, col) } }
        spots.push((x, y));
    }
    if spots.len() < 160 { for (x, y) in &spots { room.taken.push(Box2 { x: x - 7.0 * u, y: y - 7.0 * u, w: 14.0 * u, h: 14.0 * u }) } }

    // ---- towns ----
    if !scene.world || matches!(scene.view.proj, rustwx_fast::Projection::Globe { .. }) && look.towns == "at" {
        let most = ((w * h) as f32 / (58_000.0 * u * u)) as usize;
        let first = scene.towns.first().map_or(0, |p| p.people);
        let reach = (10.0 * MILE_KM / scene.km) as f32;
        let mut kept: Vec<(f32, f32)> = Vec::new();
        for p in &scene.towns {
            if kept.len() >= most { break }
            let Some((x, y)) = scene.px(p.lon, p.lat) else { continue };
            if x < 12.0 || y < 12.0 || x > w as f32 - 12.0 || y > h as f32 - 12.0 { continue }
            if kept.iter().any(|q| (q.0 - x).abs() < 118.0 * u && (q.1 - y).abs() < 58.0 * u) { continue }
            let value = match (&panel.field, look.towns.as_str()) {
                (Field::Cells { placed, values, .. }, "at") => Some(placed.value(values, panel.mode, x.into(), y.into())),
                (_, "most") => cells.iter().filter(|c| (c.0 - x).powi(2) + (c.1 - y).powi(2) < reach * reach).map(|c| c.2).reduce(f32::max),
                _ => None,
            }.filter(|v| v.is_finite() && *v >= least.max(if look.decimals == 1 { 0.1 } else { f32::MIN }));
            let text = value.map(|v| { let s = format!("{v:.*}", look.decimals); let s = if s == "-0" { "0".into() } else { s }; if look.unit == "°F" { s + "°" } else { s } });
            let big = kept.len() < 5 || p.people > first / 3;
            let (px, vx) = (if big { 23.0 } else { 19.5 } * u, 27.0 * u);
            let name_w = letters::width(&p.name, px, big);
            let val_w = text.as_ref().map_or(0.0, |v| letters::width(v, vx, true));
            let (tw, th) = (name_w.max(val_w), px * 0.98 + if text.is_some() { vx * 0.86 } else { 0.0 });
            let Some((a, b)) = room.seat(x, y, 5.0 * u, tw, th, 7.0 * u) else { continue };
            letters::spot(img, fx + x, fy + y, 2.9 * u, 1.7 * u, t.halo, t.ink);
            // The words stand against the spot: from the left when they are right of it, else to its left.
            let to = |n: f32| fx + if a + tw < x { a + tw - n } else if a > x { a } else { a + (tw - n) / 2.0 };
            if let Some(v) = &text {
                letters::put(img, v, to(val_w), fy + b - vx * 0.12, vx, true, t.ink, halo(2.6));
                letters::put(img, &p.name, to(name_w), fy + b + vx * 0.80, px, big, t.ink, halo(2.4));
            } else { letters::put(img, &p.name, to(name_w), fy + b - px * 0.1, px, big, t.ink, halo(2.4)) }
            kept.push((x, y));
            seen.towns.push((p.name.clone(), value));
        }
    }
    // ---- numbers on lines, road shields, arrows: they give way to everything else ----
    for l in labels.iter().filter(|l| l.under.is_none()) {
        let tw = letters::width(&l.text, l.size, true);
        let b = Box2 { x: l.x - tw * 0.5, y: l.y - l.size * 0.5, w: tw, h: l.size };
        if room.taken.iter().any(|k| k.meets(&b, 3.0 * u)) { continue }
        letters::put(img, &l.text, fx + b.x, fy + b.y - l.size * 0.05, l.size, true, l.color, halo(3.2));
        room.taken.push(b);
    }
    let mut put: Vec<(&str, f32, f32)> = Vec::new();
    let mut order: Vec<&crate::scene::Shield> = scene.shields.iter().collect();
    order.sort_by_key(|s| !s.interstate);
    for s in order {
        // Highways only where the picture is close enough for them; the same road is named again far off.
        if put.iter().any(|p| (p.0 == s.label && (p.1 - s.x).hypot(p.2 - s.y) < 620.0 * u) || (p.1 - s.x).hypot(p.2 - s.y) < 120.0 * u) { continue }
        let px = 15.5 * u;
        let (tw, th) = (letters::width(&s.label, px, true) + 12.0 * u, 20.0 * u);
        let b = Box2 { x: s.x - tw * 0.5, y: s.y - th * 0.5, w: tw, h: th };
        if b.x < 8.0 || b.y < 8.0 || b.x + tw > w as f32 - 8.0 || b.y + th > h as f32 - 8.0 || room.taken.iter().any(|k| k.meets(&b, 6.0 * u)) { continue }
        let (fill, rim, text) = if s.interstate { (hex("#204a96"), hex("#e2e8f0"), hex("#ffffff")) } else { (hex("#f1f1ec"), hex("#3a3d42"), hex("#181a1e")) };
        plate(img, fx + b.x - 1.0, fy + b.y - 1.0, tw + 2.0, th + 2.0, 5.0 * u, rim);
        plate(img, fx + b.x, fy + b.y, tw, th, 4.2 * u, fill);
        letters::put(img, &s.label, fx + b.x + 6.0 * u, fy + b.y + th * 0.5 - px * 0.52, px, true, text, None);
        put.push((&s.label, s.x, s.y));
        room.taken.push(b);
    }
    if let Some(a) = &panel.arrows { arrows(img, ox, oy, scene, a, &room.taken) }
}

/// Two strokes from corner to corner, `w` to each side of their middle.
fn cross(img: &mut RgbaImage, x: f32, y: f32, r: f32, w: f32, c: Rgb) {
    for j in (y - r - 1.0) as i32..=(y + r + 1.0) as i32 { for i in (x - r - 1.0) as i32..=(x + r + 1.0) as i32 {
        let (a, b) = (i as f32 + 0.5 - x, j as f32 + 0.5 - y);
        let (p, q) = ((a - b).abs() * std::f32::consts::FRAC_1_SQRT_2, (a + b).abs() * std::f32::consts::FRAC_1_SQRT_2);
        let on = |across: f32, along: f32| (w + 0.5 - across).clamp(0.0, 1.0) * (r + 0.5 - along).clamp(0.0, 1.0);
        letters::dot(img, i, j, c, on(p, q).max(on(q, p)));
    } }
}
fn disc(img: &mut RgbaImage, x: f32, y: f32, r: f32, c: Rgb) {
    for j in (y - r - 1.0) as i32..=(y + r + 1.0) as i32 { for i in (x - r - 1.0) as i32..=(x + r + 1.0) as i32 { letters::dot(img, i, j, c, (r + 0.5 - (i as f32 + 0.5 - x).hypot(j as f32 + 0.5 - y)).clamp(0.0, 1.0)) } }
}
/// A small round-cornered plate.
fn plate(img: &mut RgbaImage, x: f32, y: f32, w: f32, h: f32, r: f32, c: Rgb) {
    for j in y as i32 - 1..=(y + h) as i32 + 1 { for i in x as i32 - 1..=(x + w) as i32 + 1 {
        let (px, py) = (i as f32 + 0.5, j as f32 + 0.5);
        let (dx, dy) = ((x + r - px).max(px - x - w + r).max(0.0), (y + r - py).max(py - y - h + r).max(0.0));
        let inside = if dx > 0.0 && dy > 0.0 { r - dx.hypot(dy) } else { r - dx.max(dy) };
        letters::dot(img, i, j, c, (inside + 0.5).clamp(0.0, 1.0));
    } }
}

fn arrows(img: &mut RgbaImage, ox: usize, oy: usize, scene: &Scene, a: &Arrows, taken: &[Box2]) {
    let (w, h, u) = (scene.view.w, scene.view.h, scene.u);
    let gap = 78.0 * u;
    let (nx, ny) = ((w as f32 / gap) as usize + 1, (h as f32 / gap) as usize + 1);
    let mut list = Vec::new();
    for k in 0..nx * ny {
        let (i, j) = (k % nx, k / nx);
        let (x, y) = ((i as f32 + if j % 2 == 0 { 0.25 } else { 0.75 }) * gap, (j as f32 + 0.5) * gap);
        let Some(cell) = a.placed.cell(x.into(), y.into()) else { continue };
        let (e, n) = (a.u[cell], a.v[cell]);
        let f = e.hypot(n);
        if !(f >= a.least) { continue }
        let Some((dlon, lat)) = scene.view.inverse(x.into(), y.into()) else { continue };
        let turn = e.atan2(n) + scene.view.north(dlon, lat) as f32;
        let l = gap * 0.7 * (f / a.full).sqrt().clamp(0.35, 1.0);
        let (dx, dy) = (turn.sin(), -turn.cos());
        let (p, q) = ((x - dx * l * 0.5, y - dy * l * 0.5), (x + dx * l * 0.5, y + dy * l * 0.5));
        let b = Box2 { x: p.0.min(q.0), y: p.1.min(q.1), w: (p.0 - q.0).abs(), h: (p.1 - q.1).abs() };
        if taken.iter().any(|t| t.meets(&b, 3.0 * u)) { continue }
        let t = (l * 0.34).clamp(5.0 * u, 10.0 * u);
        let barb = |r: f32| { let (s, c) = r.sin_cos(); (q.0 - t * (dx * c - dy * s), q.1 - t * (dy * c + dx * s)) };
        list.push(vec![p, q]);
        list.push(vec![barb(0.45), q, barb(-0.45)]);
    }
    for (width, c, alpha) in [(4.4, scene.theme.halo, 0.4), (1.8, scene.theme.ink, 0.85)] { blend(img, ox, oy, w, &ink::stroke(&list, width * u, 1.0, w, h), c, alpha) }
}

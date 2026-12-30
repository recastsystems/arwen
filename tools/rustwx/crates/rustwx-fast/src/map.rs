//! One finished map: ground, field, lines, names, title and colour bar. A style is data (`Style`), a product is data
//! (`Row`); a design that wants another arrangement takes the parts of this file one by one.
use crate::basemap::{Ground, Pack};
use crate::canvas::{Canvas, Rect, Rgba};
use crate::field::{Grid, Mode, Placed};
use crate::palette::Palette;
use crate::raster::{Mask, Seg};
use crate::text::{outline_draw, Align, Face};
use crate::view::View;
use rayon::prelude::*;
use serde::Deserialize;
use std::time::Instant;

/// Colours, line widths and type sizes. Lengths are for a picture 1600 pixels wide and grow with `scale`.
#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct Style {
    pub paper: String, pub ink: String, pub soft: String,
    pub land: String, pub water: String,
    /// Laid over the ground where there is no forecast.
    pub void: String,
    pub coast: String, pub shore: String, pub country: String, pub state: String, pub county: String,
    /// Widths of coast, lake shore, country, state and county lines.
    pub widths: [f32; 5],
    /// County lines are left out when a pixel is wider than this many kilometres.
    pub county_km: f64,
    pub title: f32, pub subtitle: f32, pub label: f32, pub bar: f32,
    pub opacity: f32,
    pub names: bool,
}
impl Default for Style {
    /// The clean light look; a style file names only what it changes.
    fn default() -> Self {
        Self {
            paper: "#f8fafc".into(), ink: "#141a22".into(), soft: "#52606d".into(), land: "#fbfbf7".into(),
            water: "#e3edf6".into(), void: "#8d959e66".into(), coast: "#1b2430".into(), shore: "#5b7894".into(), country: "#1b2430".into(),
            state: "#2c3540d9".into(), county: "#4a525c59".into(), widths: [1.35, 0.9, 1.7, 1.25, 0.7], county_km: 2.6,
            title: 31.0, subtitle: 20.0, label: 20.0, bar: 20.0,
            opacity: 1.0, names: true,
        }
    }
}
impl Style {
    pub fn named(name: &str) -> Result<Self, String> {
        match name {
            "clean" => Ok(Self::default()),
            "night" => serde_json::from_str(include_str!("../data/style-night.json")).map_err(|e| e.to_string()),
            file => serde_json::from_str(&std::fs::read_to_string(file).map_err(|e| format!("style {file:?} is neither clean, night nor a file: {e}"))?).map_err(|e| format!("style {file}: {e}")),
        }
    }
}

/// What the numbers are.
#[derive(Clone, Debug)]
pub struct Row { pub title: String, pub units: String, pub palette: Palette, pub ticks: Vec<f32>, /// Shade the ground where the field has no value.
    pub mark_void: bool, /// A quantity of the sea: carried one cell on to our finer shore, and cut there.
    pub sea_only: bool }

/// Lines of equal value from a second field on the same grid.
/// Lines at `levels`, or with none given at every multiple of `step`; every `every`-th is heavier and carries its number.
pub struct Contours<'a> { pub values: &'a [f32], pub levels: Vec<f32>, pub step: f32, pub every: usize, pub color: Rgba, pub width: f32, pub labels: bool }
impl Contours<'_> {
    /// The line nearest in value to `v`, and whether it is a heavy one.
    #[inline]
    fn near(&self, v: f32) -> (f32, bool) {
        if self.levels.is_empty() {
            let n = (v / self.step).round();
            (n * self.step, (n as i64).rem_euclid(self.every as i64) == 0)
        } else {
            (self.levels.iter().copied().min_by(|a, b| (a - v).abs().total_cmp(&(b - v).abs())).unwrap_or(f32::NAN), false)
        }
    }
    /// The line that lies between two values, if one does.
    fn between(&self, a: f32, b: f32) -> Option<(f32, bool)> {
        let (lo, hi) = (a.min(b), a.max(b));
        if self.levels.is_empty() {
            let n = (hi / self.step).floor();
            (n * self.step > lo && hi - lo < self.step).then(|| (n * self.step, (n as i64).rem_euclid(self.every as i64) == 0))
        } else {
            self.levels.iter().copied().find(|l| *l > lo && *l <= hi).map(|l| (l, true))
        }
    }
}
/// Arrows from east and north parts.
pub struct Vectors<'a> { pub u: &'a [f32], pub v: &'a [f32], pub color: Rgba, pub spacing: f32, pub least: f32, pub full: f32 }

/// Everything about a place and a size that stays the same from one field to the next.
pub struct Map {
    pub style: Style, pub view: View, pub frame: Rect, pub w: usize, pub h: usize, pub scale: f32,
    pub ground: Ground, regular: Face, bold: Face, plate: Canvas,
}
/// Stage names and milliseconds.
pub type Times = Vec<(&'static str, f64)>;

#[derive(Default)]
struct Names { boxes: Vec<[f32; 4]>, dots: Vec<Seg>, type_: Vec<Seg> }

impl Map {
    /// `scale` is 1 for screens, 2 or 4 for sharp print: the same picture with more pixels.
    pub fn new(pack: &Pack, style: Style, proj: crate::view::Projection, bounds: [f64; 4], w: usize, h: usize, scale: f32) -> Result<Self, String> {
        let s = scale;
        let (m, top, bottom) = ((16.0 * s) as usize, ((style.title + style.subtitle) * 1.45 * s + 16.0 * s) as usize, ((style.bar * 1.0 + style.label * 1.25 + 30.0) * s) as usize);
        if w < 4 * m || h < top + bottom + 4 * m { return Err(format!("{w} x {h} is too small for a map at scale {s}")) }
        let frame = Rect { x: m, y: top, w: w - 2 * m, h: h - top - bottom };
        let view = View::new(proj, bounds, frame.w, frame.h)?;
        let mut widths = style.widths.map(|v| v * s);
        let km = view.km() * f64::from(s);
        if km > style.county_km { widths[4] = 0.0 }
        // On a map of a continent or more the lines give way to the field.
        if km > 9.0 { widths = [widths[0] * 0.75, 0.0, widths[2] * 0.6, 0.0, 0.0] }
        let ground = pack.ground(&view, widths);
        let c = |t: &str| Rgba::hex(t);
        let mut plate = Canvas::new(w, h, c(&style.paper)?);
        let (land, water) = (c(&style.land)?, c(&style.water)?);
        if let crate::view::Projection::Globe { .. } = proj {
            let (cx, cy) = view.forward_centre();
            let (x, y) = ((cx + frame.x as f64) as f32, (cy + frame.y as f64) as f32);
            let mut disc = Mask::new(w, h);
            disc.stroke(&[[x, y, x, y]], 2.0 * view.k as f32);
            plate.paint(&disc, 0, 0, water);
        } else { plate.rect(frame, water) }
        plate.paint(&ground.land, frame.x as i64, frame.y as i64, land);
        Ok(Self { style, view, frame, w, h, scale, ground, regular: Face::regular(), bold: Face::semibold(), plate })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draw(&self, placed: &Placed, values: &[f32], row: &Row, mode: Mode, contours: &[Contours], vectors: Option<&Vectors>, title: &str, subtitle: &str, times: &mut Times) -> Result<Canvas, String> {
        let mut clock = Instant::now();
        let mut lap = |name, times: &mut Times| { times.push((name, clock.elapsed().as_secs_f64() * 1e3)); clock = Instant::now() };
        let mut c = self.plate.clone();
        let globe = matches!(self.view.proj, crate::view::Projection::Globe { .. });
        let void = if row.mark_void && !globe { Some(Rgba::hex(&self.style.void)?) } else { None };
        let grown = if row.sea_only { placed.to_shore(values) } else { Vec::new() };
        let values = if row.sea_only { grown.as_slice() } else { values };
        let empty = placed.fill(&mut c, self.frame, values, &row.palette, mode, self.style.opacity, void);
        let subtitle = &if empty { format!("{subtitle}   Grey: outside the forecast area") } else { subtitle.to_owned() };
        if row.sea_only { c.paint(&self.ground.land, self.frame.x as i64, self.frame.y as i64, Rgba::hex(&self.style.land)?) }
        lap("field", times);
        let (x, y) = (self.frame.x as i64, self.frame.y as i64);
        let hex = |t: &str| Rgba::hex(t);
        for (mask, color) in [(&self.ground.county, &self.style.county), (&self.ground.state, &self.style.state), (&self.ground.shore, &self.style.shore), (&self.ground.country, &self.style.country), (&self.ground.coast, &self.style.coast)] {
            c.paint(mask, x, y, hex(color)?);
        }
        lap("lines", times);
        for k in contours { self.contours(&mut c, placed, k) }
        let names = if self.style.names { self.names()? } else { Names::default() };
        if let Some(v) = vectors { self.arrows(&mut c, placed, v, &names.boxes) }
        lap("contours and arrows", times);
        self.paint_names(&mut c, &names)?;
        lap("names", times);
        self.chrome(&mut c, row, title, subtitle)?;
        lap("title and bar", times);
        Ok(c)
    }

    fn contours(&self, c: &mut Canvas, placed: &Placed, k: &Contours) {
        let v = placed.raster(k.values);
        let (w, h) = (self.view.w, self.view.h);
        let s = self.scale;
        // Labels first, so that the line stops for them.
        let mut labels: Vec<(f32, f32, f32, String)> = Vec::new();
        let gap = 330.0 * s;
        let step = (14.0 * s) as usize;
        let edge = (60.0 * s) as usize;
        for y in (edge..h.saturating_sub(edge)).step_by(step) {
            if !k.labels { break }
            for x in edge..w.saturating_sub(edge) {
                let (a, b) = (v[y * w + x], v[y * w + x + 1]);
                let Some((level, true)) = k.between(a, b) else { continue };
                let r = (9.0 * s) as usize;
                let g = |dx: i64, dy: i64| v[(y as i64 + dy) as usize * w + (x as i64 + dx) as usize];
                let r1 = r as i64;
                let (gx, gy) = (g(r1, 0) - g(-r1, 0), g(0, r1) - g(0, -r1));
                let m = gx.hypot(gy);
                if !(m > 0.0) { continue }
                // The line must run straight for the length of its number.
                let (tx, ty) = (-gy / m, gx / m);
                let run = 24.0 * s;
                let ok = [-run, run].iter().all(|q| {
                    let (px, py) = (x as f32 + tx * q, y as f32 + ty * q);
                    px >= 0.0 && py >= 0.0 && px < w as f32 && py < h as f32 && (v[py as usize * w + px as usize] - level).abs() < m / (2.0 * r as f32) * 3.0 * s
                });
                if !ok || labels.iter().any(|l| (l.0 - x as f32).hypot(l.1 - y as f32) < if l.3 == format!("{level}") { gap } else { 70.0 * s }) { continue }
                let mut turn = ty.atan2(tx);
                if turn > std::f32::consts::FRAC_PI_2 { turn -= std::f32::consts::PI } else if turn < -std::f32::consts::FRAC_PI_2 { turn += std::f32::consts::PI }
                labels.push((x as f32, y as f32, turn, format!("{level}")));
            }
        }
        let size = 17.0 * s;
        // A light casing keeps these lines apart from shores and borders.
        let (mut m, mut case) = (Mask::new(w, h), Mask::new(w, h));
        m.data.par_chunks_mut(w).zip(case.data.par_chunks_mut(w)).enumerate().with_min_len(16).for_each(|(y, (row, case))| {
            if y == 0 || y + 1 >= h { return }
            for x in 1..w - 1 {
                let q = v[y * w + x];
                let (gx, gy) = ((v[y * w + x + 1] - v[y * w + x - 1]) * 0.5, (v[(y + 1) * w + x] - v[(y - 1) * w + x]) * 0.5);
                let g = gx.hypot(gy);
                if !(g > 0.0) { continue }
                let (level, heavy) = k.near(q);
                let d = (q - level).abs() / g;
                let hw = k.width * s * 0.5 * if heavy && k.every > 1 { 1.5 } else { 1.0 };
                let a = (d + hw).clamp(-0.5, 0.5) - (d - hw).clamp(-0.5, 0.5);
                if a > 0.0 { row[x] = (a * 255.0 + 0.5) as u8 }
                let a = (hw + 1.8 * s + 0.5 - d).clamp(0.0, 1.0);
                if a > 0.0 { case[x] = (a * 255.0 + 0.5) as u8 }
            }
        });
        // The casing belongs to a line that is drawn: a field that only comes near the level leaves none.
        let (ink, r) = (&m.data, (k.width * s * 0.75 + 1.8 * s).ceil() as usize);
        case.data.par_chunks_mut(w).enumerate().with_min_len(16).for_each(|(y, case)| for x in 0..w {
            if case[x] == 0 { continue }
            let near = (y.saturating_sub(r)..(y + r + 1).min(h)).any(|j| ink[j * w + x.saturating_sub(r)..j * w + (x + r + 1).min(w)].iter().any(|a| *a > 150));
            if !near { case[x] = 0 }
        });
        for l in &labels {
            let half = self.bold.width(&l.3, size) * 0.5 + 4.0 * s;
            let (tx, ty) = (l.2.cos(), l.2.sin());
            let r = (half + size) as i64;
            for dy in -r..=r { for dx in -r..=r {
                let (px, py) = (l.0 as i64 + dx, l.1 as i64 + dy);
                if px < 0 || py < 0 || px >= w as i64 || py >= h as i64 { continue }
                let (a, b) = (dx as f32 * tx + dy as f32 * ty, dy as f32 * tx - dx as f32 * ty);
                if a.abs() < half && b.abs() < size * 0.5 { m.data[py as usize * w + px as usize] = 0; case.data[py as usize * w + px as usize] = 0 }
            } }
        }
        c.paint(&case, self.frame.x as i64, self.frame.y as i64, Rgba(255.0, 255.0, 255.0, 0.6));
        c.paint(&m, self.frame.x as i64, self.frame.y as i64, k.color);
        let halo = Rgba(255.0, 255.0, 255.0, 0.55);
        for l in &labels {
            let off = size * 0.33;
            let (x, y) = (l.0 + self.frame.x as f32 - off * l.2.sin(), l.1 + self.frame.y as f32 + off * l.2.cos());
            outline_draw(c, self.bold.outline(&l.3, size, x, y, Align::Centre, l.2), k.color, Some((halo, 1.6 * s)));
        }
    }

    /// Arrows on an even net of the picture, each from the cell it stands on, as long as the wind is strong.
    fn arrows(&self, c: &mut Canvas, placed: &Placed, a: &Vectors, keep_off: &[[f32; 4]]) {
        let s = self.scale;
        let gap = a.spacing * s;
        let (nx, ny) = ((self.view.w as f32 / gap) as usize, (self.view.h as f32 / gap) as usize);
        let list: Vec<Vec<Seg>> = (0..nx * ny).into_par_iter().filter_map(|k| {
            let (i, j) = (k % nx, k / nx);
            let (x, y) = ((i as f32 + if j % 2 == 0 { 0.3 } else { 0.8 }) * gap, (j as f32 + 0.5) * gap);
            let cell = placed.cell(x.into(), y.into())?;
            let (u, v) = (a.u[cell], a.v[cell]);
            let f = u.hypot(v);
            if !(f >= a.least) { return None }
            let (dlon, lat) = self.view.inverse(x.into(), y.into())?;
            let t = u.atan2(v) + self.view.north(dlon, lat) as f32;
            let l = gap * 0.95 * (f / a.full).sqrt().clamp(0.38, 1.0);
            let (dx, dy) = (t.sin(), -t.cos());
            let (x0, y0, x1, y1) = (x - dx * l * 0.5, y - dy * l * 0.5, x + dx * l * 0.5, y + dy * l * 0.5);
            // An arrow through a town's name spoils both.
            let m = 2.0 * s;
            if keep_off.iter().any(|b| x0.min(x1) - m < b[2] && x0.max(x1) + m > b[0] && y0.min(y1) - m < b[3] && y0.max(y1) + m > b[1]) { return None }
            let b = (l * 0.34).clamp(5.0 * s, 9.0 * s);
            let q = |r: f32| { let (n, m) = (r.sin(), r.cos()); (x1 - b * (dx * m - dy * n), y1 - b * (dy * m + dx * n)) };
            let (p, r) = (q(0.45), q(-0.45));
            Some(vec![[x0, y0, x1, y1], [x1, y1, p.0, p.1], [x1, y1, r.0, r.1]])
        }).collect();
        let segs: Vec<Seg> = list.concat();
        let (x, y) = (self.frame.x as i64, self.frame.y as i64);
        let mut m = Mask::new(self.view.w, self.view.h);
        m.stroke(&segs, 3.8 * s);
        c.paint(&m, x, y, Rgba(255.0, 255.0, 255.0, 0.35));
        m.data.fill(0);
        m.stroke(&segs, 1.7 * s);
        c.paint(&m, x, y, a.color);
    }

    /// Where the town names go; the first in the table wins a crowded place.
    fn names(&self) -> Result<Names, String> {
        let s = self.scale;
        let size = self.style.label * 0.86 * s;
        let km = self.view.km() * f64::from(s);
        let most = if km > 1.6 { 0 } else if km > 0.45 { 1 } else { 2 };
        let mut taken: Vec<[f32; 4]> = Vec::new();
        // All names and dots are set together: one light border, then one layer of ink.
        let (mut dots, mut type_) = (Vec::<Seg>::new(), Vec::<Seg>::new());
        for line in include_str!("../data/places.tsv").lines() {
            let mut p = line.split('\t');
            let (Some(tier), Some(name), Some(lon), Some(lat)) = (p.next(), p.next(), p.next(), p.next()) else { continue };
            let num = |t: &str| t.parse::<f64>().map_err(|e| format!("place {name}: {e}"));
            if num(tier)? as i32 > most || km > 6.0 { continue }
            let Some((x, y)) = self.view.place(num(lon)?, num(lat)?) else { continue };
            let (x, y) = (x as f32, y as f32);
            let w = self.regular.width(name, size);
            let pad = 6.0 * s;
            if x < pad || y < size + pad || x > self.view.w as f32 - pad || y > self.view.h as f32 - pad { continue }
            let right = x + w + 3.0 * pad < self.view.w as f32;
            let b = if right { [x - pad, y - size, x + w + 2.0 * pad, y + size * 0.6] } else { [x - w - 2.0 * pad, y - size, x + pad, y + size * 0.6] };
            let grow = 10.0 * s;
            if taken.iter().any(|t| b[0] < t[2] + grow && b[2] > t[0] - grow && b[1] < t[3] + grow && b[3] > t[1] - grow) { continue }
            taken.push(b);
            dots.push([x, y, x, y]);
            let (tx, align) = if right { (x + 6.0 * s, Align::Left) } else { (x - 6.0 * s, Align::Right) };
            type_.extend(self.regular.outline(name, size, tx, y + size * 0.32, align, 0.0));
        }
        Ok(Names { boxes: taken, dots, type_ })
    }

    fn paint_names(&self, c: &mut Canvas, names: &Names) -> Result<(), String> {
        let Names { dots, type_, .. } = names;
        if dots.is_empty() { return Ok(()) }
        let s = self.scale;
        let (ink, halo) = (Rgba::hex(&self.style.ink)?, Rgba::hex(&self.style.land)?.alpha(0.85));
        let mut m = Mask::new(self.view.w, self.view.h);
        let (ox, oy) = (self.frame.x as i64, self.frame.y as i64);
        m.stroke(dots, 7.0 * s);
        m.fill(type_);
        m.stroke(type_, 3.6 * s);
        c.paint(&m, ox, oy, halo);
        m.data.par_chunks_mut(1 << 16).for_each(|d| d.fill(0));
        m.stroke(dots, 4.4 * s);
        m.fill(type_);
        c.paint(&m, ox, oy, ink);
        Ok(())
    }

    fn chrome(&self, c: &mut Canvas, row: &Row, title: &str, subtitle: &str) -> Result<(), String> {
        let (s, t) = (self.scale, &self.style);
        let (ink, soft) = (Rgba::hex(&t.ink)?, Rgba::hex(&t.soft)?);
        let f = self.frame;
        if let crate::view::Projection::Globe { .. } = self.view.proj {
            let (cx, cy) = self.view.forward_centre();
            let r = self.view.k as f32;
            let at = |k: i32| { let (s, c) = (k as f32 * std::f32::consts::TAU / 720.0).sin_cos(); [cx as f32 + r * s, cy as f32 + r * c] };
            let ring: Vec<Seg> = (0..720).map(|k| { let (a, b) = (at(k), at(k + 1)); [a[0], a[1], b[0], b[1]] }).collect();
            let mut m = Mask::new(f.w, f.h);
            m.stroke(&ring, 1.8 * s);
            c.paint(&m, f.x as i64, f.y as i64, ink);
        } else { c.frame(f, (1.0 * s).round().max(1.0) as usize, ink.alpha(0.8)) }
        let left = f.x as f32;
        let mut size = t.title * s;
        let room = f.w as f32;
        let w = self.bold.width(title, size);
        if w > room { size *= room / w }
        self.bold.draw(c, title, size, left, 12.0 * s + t.title * s * 0.92, Align::Left, ink);
        self.regular.draw(c, subtitle, t.subtitle * s, left, 12.0 * s + t.title * 1.35 * s + t.subtitle * s * 0.92, Align::Left, soft);

        // The bar under the map: as long as is good to read, the unit at its left.
        let p = &row.palette;
        let y = (f.y + f.h) as f32 + 13.0 * s;
        let (bh, ls) = (t.bar * s, t.label * s);
        let unit = self.bold.width(&row.units, ls);
        let (x0, x1) = ((left + unit + 14.0 * s).round(), (left + room).round());
        let bar = Rect { x: x0 as usize, y: y.round() as usize, w: (x1 - x0) as usize, h: bh.round() as usize };
        self.bold.draw(c, &row.units, ls, left, y + bh * 0.5 + ls * 0.33, Align::Left, ink);
        let ground = Rgba::hex(&t.land)?;
        let bw = bar.w as f32;
        c.rect(bar, ground);
        let strip: Vec<Rgba> = (0..bar.w).map(|x| p.bar((x as f32 + 0.5) / bw)).collect();
        c.rows(bar, |_, r| for (q, k) in r.iter_mut().zip(&strip) { crate::canvas::over(q, *k, k.3) });
        c.frame(bar, (1.0 * s).round().max(1.0) as usize, ink.alpha(0.55));
        let ticks: Vec<f32> = if row.ticks.is_empty() { ticks(p, (bw / (62.0 * s)) as usize) } else { row.ticks.clone() };
        let mut marks = Vec::new();
        let mut end = f32::NEG_INFINITY;
        for v in ticks {
            let at = x0 + p.place(v) * bw;
            let text = number(v);
            let w = self.regular.width(&text, ls);
            let cx = at.clamp(x0 + w * 0.5, x1 - w * 0.5);
            if cx - w * 0.5 < end + 8.0 * s { continue }
            end = cx + w * 0.5;
            if at > x0 + 1.0 && at < x1 - 1.0 { marks.push([at - x0, 0.0, at - x0, bh]) }
            self.regular.draw(c, &text, ls, cx, y + bh + ls * 1.02, Align::Centre, ink);
        }
        let mut m = Mask::new(bar.w, bar.h);
        m.stroke(&marks, 1.0 * s);
        c.paint(&m, bar.x as i64, bar.y as i64, ink.alpha(0.45));
        Ok(())
    }
}

pub fn number(v: f32) -> String {
    let t = format!("{:.3}", v);
    let t = t.trim_end_matches('0').trim_end_matches('.');
    if t == "-0" { "0".into() } else { t.into() }
}
/// Round numbers along a ramp, or every edge of a step scale.
fn ticks(p: &Palette, most: usize) -> Vec<f32> {
    if p.steps {
        let n = p.levels.len();
        let k = n.div_ceil(most.max(2)).max(1);
        return p.levels.iter().step_by(k).copied().collect();
    }
    let (a, b) = (p.levels[0], p.levels[p.levels.len() - 1]);
    let raw = (b - a) / most.clamp(2, 16) as f32;
    let e = 10f32.powf(raw.log10().floor());
    let step = [1.0, 2.0, 2.5, 5.0, 10.0].iter().filter(|m| **m != 2.5 || e >= 10.0 || e < 0.9).map(|m| m * e).find(|s| *s >= raw * 0.999).unwrap_or(raw);
    ((a / step).ceil() as i64..=(b / step).floor() as i64).map(|k| k as f32 * step).collect()
}

/// A placed grid for a map.
pub fn place<'a>(grid: &'a Grid, map: &'a Map) -> Placed<'a> { Placed::new(grid, &map.view) }

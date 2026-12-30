//! Pixels: masks for lines and land, text with a halo. Each kind of line is one mask, laid on once, so that joints and
//! crossings of half clear lines do not turn darker.
use image::RgbaImage;
use rayon::prelude::*;
use rusttype::{Font, Scale, point};
use std::sync::OnceLock;

pub type Rgb = [u8; 3];
#[derive(Clone, Copy, Debug)]
pub struct Rect { pub x: i32, pub y: i32, pub w: i32, pub h: i32 }
impl Rect {
    pub fn hits(&self, o: &Rect) -> bool { self.x < o.x + o.w && o.x < self.x + self.w && self.y < o.y + o.h && o.y < self.y + self.h }
    pub fn holds(&self, o: &Rect) -> bool { o.x >= self.x && o.y >= self.y && o.x + o.w <= self.x + self.w && o.y + o.h <= self.y + self.h }
}

pub struct Mask { pub w: usize, pub h: usize, pub a: Vec<u8> }
const BAND: usize = 48;
impl Mask {
    pub fn new(w: usize, h: usize) -> Self { Self { w, h, a: vec![0; w * h] } }
    /// Antialiased strokes of one width, in pixels.
    pub fn strokes(w: usize, h: usize, lines: &[Vec<(f32, f32)>], width: f32) -> Self {
        let mut m = Self::new(w, h);
        let r = width * 0.5 + 0.5;
        let mut bins: Vec<Vec<[f32; 4]>> = vec![Vec::new(); h.div_ceil(BAND)];
        for l in lines { for s in l.windows(2) {
            let ((x0, y0), (x1, y1)) = (s[0], s[1]);
            let (lo, hi) = (y0.min(y1) - r, y0.max(y1) + r);
            if hi < 0.0 || lo >= h as f32 || x0.max(x1) + r < 0.0 || x0.min(x1) - r >= w as f32 { continue; }
            for b in &mut bins[(lo.max(0.0) as usize) / BAND..=(hi as usize).min(h - 1) / BAND] { b.push([x0, y0, x1, y1]); }
        } }
        m.a.par_chunks_mut(w * BAND).zip(bins).enumerate().for_each(|(k, (px, segs))| {
            let top = k * BAND;
            for [x0, y0, x1, y1] in segs {
                let (dx, dy) = (x1 - x0, y1 - y0);
                let ll = dx * dx + dy * dy;
                let ya = ((y0.min(y1) - r).ceil().max(top as f32)) as usize;
                let yb = ((y0.max(y1) + r).floor()).min((top + px.len() / w - 1) as f32);
                if yb < 0.0 { continue; }
                for y in ya..=yb as usize {
                    // where the stroke can meet this row
                    let (mut xa, mut xb) = (x0.min(x1) - r, x0.max(x1) + r);
                    if dy.abs() > 1e-3 {
                        let t = |v: f32| ((v - y0) / dy).clamp(0.0, 1.0);
                        let (ta, tb) = (t(y as f32 - r), t(y as f32 + r));
                        let (ea, eb) = (x0 + dx * ta, x0 + dx * tb);
                        xa = xa.max(ea.min(eb) - r); xb = xb.min(ea.max(eb) + r);
                    }
                    if xb < 0.0 { continue; }
                    let row = &mut px[(y - top) * w..(y - top + 1) * w];
                    for x in xa.max(0.0).ceil() as usize..=(xb.floor() as usize).min(w - 1) {
                        let (px_, py_) = (x as f32 - x0, y as f32 - y0);
                        let t = if ll > 0.0 { ((px_ * dx + py_ * dy) / ll).clamp(0.0, 1.0) } else { 0.0 };
                        let d = (px_ - t * dx).hypot(py_ - t * dy);
                        let c = ((r - d).clamp(0.0, 1.0) * width.min(1.0) * 255.0) as u8;
                        if c > row[x] { row[x] = c; }
                    }
                }
            }
        });
        m
    }
    /// Even-odd fill of closed outlines given as loose pieces in any order; four lines a pixel, true widths across.
    pub fn fill(w: usize, h: usize, lines: &[Vec<(f32, f32)>]) -> Self {
        const SUB: usize = 4;
        let mut m = Self::new(w, h);
        let mut rows: Vec<Vec<[f32; 4]>> = vec![Vec::new(); h.div_ceil(BAND)];
        for l in lines { for s in l.windows(2) {
            let ((x0, y0), (x1, y1)) = (s[0], s[1]);
            if y0 == y1 || y0.max(y1) < -1.0 || y0.min(y1) > h as f32 || x0.min(x1) > w as f32 { continue; }
            // a pixel's rows reach half a pixel up, so its band is found from there
            for b in &mut rows[((y0.min(y1) + 0.4).max(0.0) as usize).min(h - 1) / BAND..=((y0.max(y1) + 0.6).max(0.0) as usize).min(h - 1) / BAND] { b.push([x0, y0, x1, y1]); }
        } }
        m.a.par_chunks_mut(w * BAND).zip(rows).enumerate().for_each(|(k, (px, edges))| {
            let n = px.len() / w;
            let mut hits: Vec<Vec<f32>> = vec![Vec::new(); n * SUB];
            let top = (k * BAND) as f32 - 0.5;
            let yy = |j: usize| top + (j as f32 + 0.5) / SUB as f32;
            for [x0, y0, x1, y1] in edges {
                let (lo, hi) = (y0.min(y1), y0.max(y1));
                let a = (((lo - top) * SUB as f32 - 0.5).floor().max(0.0)) as usize;
                for (j, hit) in hits.iter_mut().enumerate().skip(a) {
                    let y = yy(j);
                    if y >= hi { break; }
                    if y >= lo { hit.push(x0 + (y - y0) / (y1 - y0) * (x1 - x0)); }
                }
            }
            for y in 0..n {
                let mut cov = vec![0f32; w + 1];
                for s in &mut hits[y * SUB..(y + 1) * SUB] {
                    s.sort_by(f32::total_cmp);
                    for p in s.chunks(2) {
                        let a = (p[0] + 0.5).clamp(0.0, w as f32);
                        let b = p.get(1).map_or(w as f32, |v| (v + 0.5).clamp(0.0, w as f32));
                        if b <= a { continue; }
                        let (i, j) = (a as usize, b as usize);
                        if i == j { cov[i] += b - a; } else {
                            cov[i] += i as f32 + 1.0 - a;
                            for c in &mut cov[i + 1..j] { *c += 1.0; }
                            cov[j] += b - j as f32;
                        }
                    }
                }
                for x in 0..w { px[y * w + x] = (cov[x] * 255.0 / SUB as f32).round().min(255.0) as u8; }
            }
        });
        m
    }
}

pub struct Canvas { pub img: RgbaImage }
pub fn mix(p: &mut [u8], c: Rgb, a: f32) {
    for k in 0..3 { p[k] = (f32::from(p[k]) + (f32::from(c[k]) - f32::from(p[k])) * a).round() as u8; }
}
impl Canvas {
    pub fn new(w: u32, h: u32, c: Rgb) -> Self { Self { img: RgbaImage::from_pixel(w, h, image::Rgba([c[0], c[1], c[2], 255])) } }
    /// Lay a mask on at (x, y) in one colour.
    pub fn lay(&mut self, m: &Mask, x: i32, y: i32, c: Rgb, alpha: f32) {
        let (w, h) = (self.img.width() as i32, self.img.height() as i32);
        let buf: &mut [u8] = &mut self.img;
        buf.par_chunks_mut(w as usize * 4).enumerate().for_each(|(row, px)| {
            let j = row as i32 - y;
            if row as i32 >= h || j < 0 || j >= m.h as i32 { return; }
            let src = &m.a[j as usize * m.w..(j as usize + 1) * m.w];
            for (i, &a) in src.iter().enumerate() {
                let at = x + i as i32;
                if a > 0 && at >= 0 && at < w { let o = at as usize * 4; mix(&mut px[o..o + 3], c, alpha * f32::from(a) / 255.0); }
            }
        });
    }
    pub fn rect(&mut self, r: Rect, c: Rgb, a: f32) {
        for y in r.y.max(0)..(r.y + r.h).min(self.img.height() as i32) { for x in r.x.max(0)..(r.x + r.w).min(self.img.width() as i32) {
            mix(&mut self.img.get_pixel_mut(x as u32, y as u32).0[..3], c, a);
        } }
    }
    pub fn round_rect(&mut self, r: Rect, rad: f32, c: Rgb, a: f32) {
        for y in r.y.max(0)..(r.y + r.h).min(self.img.height() as i32) { for x in r.x.max(0)..(r.x + r.w).min(self.img.width() as i32) {
            let (fx, fy) = ((x - r.x) as f32 + 0.5, (y - r.y) as f32 + 0.5);
            let dx = (rad - fx).max(fx - (r.w as f32 - rad)).max(0.0);
            let dy = (rad - fy).max(fy - (r.h as f32 - rad)).max(0.0);
            let k = (rad + 0.5 - dx.hypot(dy)).clamp(0.0, 1.0);
            mix(&mut self.img.get_pixel_mut(x as u32, y as u32).0[..3], c, a * k);
        } }
    }
}

#[derive(Clone, Copy, PartialEq)]
pub enum Face { Regular, Bold }
fn font(f: Face) -> &'static Font<'static> {
    static R: OnceLock<Font<'static>> = OnceLock::new();
    static B: OnceLock<Font<'static>> = OnceLock::new();
    match f {
        Face::Regular => R.get_or_init(|| Font::try_from_bytes(include_bytes!("../../rustwx-render/assets/fonts/Inter-Regular.ttf")).expect("the built in face")),
        Face::Bold => B.get_or_init(|| Font::try_from_bytes(include_bytes!("../../rustwx-render/assets/fonts/Inter-SemiBold.ttf")).expect("the built in face")),
    }
}
pub fn width(t: &str, px: f32, f: Face) -> i32 {
    let g = font(f);
    let s = Scale::uniform(px * 1.21);
    let mut x = 0.0; let mut last = None;
    for c in t.chars() {
        let q = g.glyph(c).scaled(s);
        if let Some(l) = last { x += g.pair_kerning(s, l, q.id()); }
        x += q.h_metrics().advance_width; last = Some(q.id());
    }
    x.ceil() as i32
}
#[derive(Clone, Copy)]
pub struct Ink { pub px: f32, pub face: Face, pub color: Rgb, pub alpha: f32, pub halo: Option<(Rgb, f32, i32)> }
impl Canvas {
    /// Text with its capital letters' middle on `y`, starting at `x`.
    pub fn text(&mut self, t: &str, x: f32, y: f32, ink: Ink) {
        let g = font(ink.face);
        let s = Scale::uniform(ink.px * 1.21);
        let pad = ink.halo.map_or(1, |h| h.2 + 1);
        let (w, h) = (width(t, ink.px, ink.face) + 2 * pad + 4, (ink.px * 1.7) as i32 + 2 * pad);
        let (fx, fy) = (x.floor(), y.floor());
        let base = h as f32 * 0.5 + ink.px * 0.36;
        let mut m = Mask::new(w as usize, h as usize);
        let mut cx = pad as f32 + (x - fx); let mut last = None;
        for c in t.chars() {
            let q = g.glyph(c).scaled(s);
            if let Some(l) = last { cx += g.pair_kerning(s, l, q.id()); }
            last = Some(q.id());
            let adv = q.h_metrics().advance_width;
            let q = q.positioned(point(cx, base + (y - fy)));
            if let Some(b) = q.pixel_bounding_box() {
                q.draw(|i, j, v| {
                    let (a, b) = (b.min.x + i as i32, b.min.y + j as i32);
                    if a >= 0 && b >= 0 && a < w && b < h { let o = &mut m.a[(b * w + a) as usize]; *o = (*o).max((v.min(1.0) * 255.0) as u8); }
                });
            }
            cx += adv;
        }
        let (ox, oy) = (fx as i32 - pad, fy as i32 - h / 2);
        if let Some((c, a, r)) = ink.halo {
            let mut k = Mask::new(w as usize, h as usize);
            for y in 0..h { for x in 0..w {
                let v = m.a[(y * w + x) as usize];
                if v == 0 { continue; }
                for dy in -r..=r { for dx in -r..=r {
                    let d = ((dx * dx + dy * dy) as f32).sqrt();
                    let f = (r as f32 + 0.6 - d).clamp(0.0, 1.0);
                    let (xx, yy) = (x + dx, y + dy);
                    if f > 0.0 && xx >= 0 && yy >= 0 && xx < w && yy < h { let o = &mut k.a[(yy * w + xx) as usize]; *o = (*o).max((f32::from(v) * f) as u8); }
                } }
            } }
            self.lay(&k, ox, oy, c, a);
        }
        self.lay(&m, ox, oy, ink.color, ink.alpha);
    }
    pub fn text_mid(&mut self, t: &str, x: f32, y: f32, ink: Ink) { self.text(t, x - width(t, ink.px, ink.face) as f32 * 0.5, y, ink); }
    pub fn text_right(&mut self, t: &str, x: f32, y: f32, ink: Ink) { self.text(t, x - width(t, ink.px, ink.face) as f32, y, ink); }
}

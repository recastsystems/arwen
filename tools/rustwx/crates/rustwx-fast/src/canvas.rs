//! The picture: 8-bit colour, painted band by band; opaque, or a sheet that starts clear and is laid over another picture later.
use crate::raster::Mask;
use rayon::prelude::*;

pub type Rgb = [u8; 3];
/// Red, green, blue 0..255 and alpha 0..1, not premultiplied.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rgba(pub f32, pub f32, pub f32, pub f32);

impl Rgba {
    pub fn hex(text: &str) -> Result<Self, String> {
        let h = text.trim().trim_start_matches('#');
        let byte = |k: usize| h.get(k..k + 2).and_then(|s| u8::from_str_radix(s, 16).ok())
            .ok_or_else(|| format!("colour {text:?} is not #RRGGBB or #RRGGBBAA"));
        let a = if h.len() == 8 { byte(6)? } else { 255 };
        Ok(Self(byte(0)?.into(), byte(2)?.into(), byte(4)?.into(), f32::from(a) / 255.0))
    }
    pub fn alpha(self, a: f32) -> Self { Self(self.0, self.1, self.2, self.3 * a) }
}

/// A rectangle in whole pixels: left, top, width, height.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect { pub x: usize, pub y: usize, pub w: usize, pub h: usize }

#[derive(Clone)]
pub struct Canvas { pub w: usize, pub h: usize, pub px: Vec<[u8; 4]> }

#[inline(always)]
pub fn over(p: &mut [u8; 4], c: Rgba, a: f32) {
    if p[3] != 255 { return over_clear(p, c, a) }
    // +0.5 and truncation round to nearest; the sum of two weights that add to one never leaves 0..255.
    let b = 1.0 - a;
    p[0] = (f32::from(p[0]) * b + c.0 * a + 0.5) as u8;
    p[1] = (f32::from(p[1]) * b + c.1 * a + 0.5) as u8;
    p[2] = (f32::from(p[2]) * b + c.2 * a + 0.5) as u8;
}

/// The same on a pixel that is not opaque yet: colour not premultiplied, the fourth byte how much of what lies under it is hidden.
#[cold]
fn over_clear(p: &mut [u8; 4], c: Rgba, a: f32) {
    let d = f32::from(p[3]) / 255.0 * (1.0 - a); let s = a + d; if s <= 0.0 { return }
    for (k, v) in [c.0, c.1, c.2].into_iter().enumerate() { p[k] = ((v * a + f32::from(p[k]) * d) / s + 0.5) as u8 }
    p[3] = (s * 255.0 + 0.5) as u8;
}

impl Canvas {
    pub fn new(w: usize, h: usize, c: Rgba) -> Self {
        Self { w, h, px: vec![[c.0 as u8, c.1 as u8, c.2 as u8, 255]; w * h] }
    }
    /// The rows of `r`, each with its index in the rectangle, on all cores.
    pub fn rows(&mut self, r: Rect, f: impl Fn(usize, &mut [[u8; 4]]) + Sync + Send) {
        let w = self.w;
        self.px[r.y * w..(r.y + r.h) * w].par_chunks_mut(w).with_min_len(16).enumerate()
            .for_each(|(y, row)| f(y, &mut row[r.x..r.x + r.w]));
    }
    pub fn rect(&mut self, r: Rect, c: Rgba) {
        self.rows(r, |_, row| for p in row { over(p, c, c.3) });
    }
    /// A frame of `t` whole pixels just inside `r`.
    pub fn frame(&mut self, r: Rect, t: usize, c: Rgba) {
        self.rect(Rect { h: t, ..r }, c);
        self.rect(Rect { y: r.y + r.h - t, h: t, ..r }, c);
        self.rect(Rect { y: r.y + t, h: r.h - 2 * t, w: t, ..r }, c);
        self.rect(Rect { y: r.y + t, h: r.h - 2 * t, x: r.x + r.w - t, w: t }, c);
    }
    /// Paint one colour through a mask whose top left corner lies at (`x`, `y`); parts outside the canvas are cut.
    pub fn paint(&mut self, mask: &Mask, x: i64, y: i64, c: Rgba) {
        let (w, h) = (self.w as i64, self.h as i64);
        let (y0, y1) = (y.max(0), (y + mask.h as i64).min(h));
        let (x0, x1) = (x.max(0), (x + mask.w as i64).min(w));
        if y0 >= y1 || x0 >= x1 { return }
        let (cw, k) = (self.w, c.3 / 15.0);
        self.px[y0 as usize * cw..y1 as usize * cw].par_chunks_mut(cw).with_min_len(16).enumerate().for_each(|(j, row)| {
            let m = &mask.data[((y0 - y) as usize + j) * mask.w..][(x0 - x) as usize..(x1 - x) as usize];
            for (p, &m) in row[x0 as usize..x1 as usize].iter_mut().zip(m) {
                // Edges in fifteenths: no eye tells them from finer ones, and the file is a tenth smaller.
                let m = (u32::from(m) * 15 + 127) / 255;
                if m > 0 { over(p, c, m as f32 * k) }
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_clear_sheet_gives_the_same() {
        // three strokes on a ground, and the same on a clear sheet that is laid over that ground afterwards
        let strokes = [(Rgba(250.0, 160.0, 20.0, 1.0), 0.7), (Rgba(255.0, 255.0, 255.0, 1.0), 0.45), (Rgba(16.0, 24.0, 32.0, 1.0), 0.9)];
        for ground in [[40u8, 90, 160, 255], [230, 220, 200, 255], [0, 0, 0, 255]] { for n in 1..=3 {
            let (mut a, mut s, mut b) = (ground, [0u8; 4], ground); for (c, k) in &strokes[..n] { over(&mut a, *c, *k); over(&mut s, *c, *k) }
            over(&mut b, Rgba(s[0].into(), s[1].into(), s[2].into(), 1.0), f32::from(s[3]) / 255.0); for k in 0..3 { assert!((i32::from(a[k]) - i32::from(b[k])).abs() <= 2, "{a:?} {b:?}") }
        } }
    }
}

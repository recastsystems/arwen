//! Text with a soft light edge, and town names that never touch each other.
use super::look::Rgb;
use image::RgbaImage;
use rusttype::{Scale, point};

pub struct Word {
    pub w: i32,
    pub h: i32,
    pub mask: Vec<f32>,
}
/// Letters `px` pixels tall (the font's own height), as coverage with `pad` empty pixels all round.
pub fn word(text: &str, px: f32, bold: bool, pad: i32) -> Word {
    let Some(font) = crate::text::chrome_face(bold) else {
        return Word { w: 0, h: 0, mask: Vec::new() };
    };
    let scale = Scale::uniform(px);
    let v = font.v_metrics(scale);
    let (mut x, mut last) = (0.0f32, None);
    let mut glyphs = Vec::new();
    for c in text.chars() {
        let g = font.glyph(c).scaled(scale);
        if let Some(p) = last {
            x += font.pair_kerning(scale, p, g.id());
        }
        last = Some(g.id());
        let adv = g.h_metrics().advance_width;
        glyphs.push(g.positioned(point(x + pad as f32, v.ascent + pad as f32)));
        x += adv;
    }
    let (w, h) = (x.ceil() as i32 + 2 * pad, (v.ascent - v.descent).ceil() as i32 + 2 * pad);
    let mut mask = vec![0f32; (w * h).max(0) as usize];
    for g in glyphs {
        if let Some(b) = g.pixel_bounding_box() {
            g.draw(|gx, gy, c| {
                let (x, y) = (gx as i32 + b.min.x, gy as i32 + b.min.y);
                if x >= 0 && y >= 0 && x < w && y < h {
                    let m = &mut mask[(y * w + x) as usize];
                    *m = (*m + c).min(1.0);
                }
            });
        }
    }
    Word { w, h, mask }
}
pub fn width(text: &str, px: f32, bold: bool) -> f32 {
    word(text, px, bold, 0).w as f32
}
pub fn dot(img: &mut RgbaImage, x: i32, y: i32, c: Rgb, a: f32) {
    if x < 0 || y < 0 || x >= img.width() as i32 || y >= img.height() as i32 || a <= 0.0 {
        return;
    }
    let p = img.get_pixel_mut(x as u32, y as u32);
    for k in 0..3 {
        p.0[k] = (f32::from(p.0[k]) * (1.0 - a) + c[k] * 255.0 * a + 0.5) as u8;
    }
}
/// Put a word with its top left letter corner at (x, y).
pub fn put(img: &mut RgbaImage, text: &str, x: f32, y: f32, px: f32, bold: bool, ink: Rgb, halo: Option<(Rgb, f32)>) {
    let pad = halo.map_or(1, |h| (h.1 * 2.0).ceil() as i32 + 1);
    let m = word(text, px, bold, pad);
    let (x, y) = (x.round() as i32 - pad, y.round() as i32 - pad);
    if let Some((c, r)) = halo {
        // The light edge: how near the closest letter is, falling off softly.
        let n = (r * 2.0).ceil() as i32;
        let mut edge = vec![0f32; m.mask.len()];
        for j in 0..m.h {
            for i in 0..m.w {
                let v = m.mask[(j * m.w + i) as usize];
                if v < 0.3 {
                    continue;
                }
                for b in -n..=n {
                    for a in -n..=n {
                        let (p, q) = (i + a, j + b);
                        if p >= 0 && q >= 0 && p < m.w && q < m.h {
                            let d = ((a * a + b * b) as f32).sqrt();
                            let e = v * (1.0 - (d - r * 0.6).max(0.0) / (r * 1.4)).clamp(0.0, 1.0);
                            let o = &mut edge[(q * m.w + p) as usize];
                            *o = o.max(e);
                        }
                    }
                }
            }
        }
        for j in 0..m.h {
            for i in 0..m.w {
                dot(img, x + i, y + j, c, edge[(j * m.w + i) as usize] * 0.82);
            }
        }
    }
    for j in 0..m.h {
        for i in 0..m.w {
            dot(img, x + i, y + j, ink, m.mask[(j * m.w + i) as usize]);
        }
    }
}
/// A filled round spot with a ring.
pub fn spot(img: &mut RgbaImage, x: f32, y: f32, r: f32, ring: f32, fill: Rgb, edge: Rgb) {
    let n = (r + ring + 2.0) as i32;
    for j in -n..=n {
        for i in -n..=n {
            let (px, py) = (x.floor() as i32 + i, y.floor() as i32 + j);
            let d = ((px as f32 + 0.5 - x).powi(2) + (py as f32 + 0.5 - y).powi(2)).sqrt();
            dot(img, px, py, edge, (r + ring - d + 0.5).clamp(0.0, 1.0));
            dot(img, px, py, fill, (r - d + 0.5).clamp(0.0, 1.0));
        }
    }
}

#[derive(Clone, Copy)]
pub struct Box2 {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}
impl Box2 {
    pub fn meets(&self, o: &Self, gap: f32) -> bool {
        self.x < o.x + o.w + gap && o.x < self.x + self.w + gap && self.y < o.y + o.h + gap && o.y < self.y + self.h + gap
    }
}
/// The taken places of a picture.
pub struct Room {
    pub nx: f32,
    pub ny: f32,
    pub taken: Vec<Box2>,
}
impl Room {
    /// The first of the eight places round a spot where a box of `w` by `h` stands free, taken at once with the spot.
    pub fn seat(&mut self, x: f32, y: f32, r: f32, w: f32, h: f32, gap: f32) -> Option<(f32, f32)> {
        let spot = Box2 { x: x - r, y: y - r, w: 2.0 * r, h: 2.0 * r };
        if self.taken.iter().any(|t| t.meets(&spot, gap * 0.5)) {
            return None;
        }
        let g = r + 3.0;
        for (a, b) in [
            (x + g, y - h * 0.5),
            (x - g - w, y - h * 0.5),
            (x + g * 0.7, y - g * 0.7 - h),
            (x + g * 0.7, y + g * 0.7),
            (x - g * 0.7 - w, y - g * 0.7 - h),
            (x - g * 0.7 - w, y + g * 0.7),
            (x - w * 0.5, y - g - h),
            (x - w * 0.5, y + g),
        ] {
            let q = Box2 { x: a, y: b, w, h };
            if a < 6.0 || b < 6.0 || a + w > self.nx - 6.0 || b + h > self.ny - 6.0 {
                continue;
            }
            if self.taken.iter().any(|t| t.meets(&q, gap)) {
                continue;
            }
            self.taken.push(q);
            self.taken.push(spot);
            return Some((a, b));
        }
        None
    }
}

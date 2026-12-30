//! Type as filled outlines at any size, placed to a fraction of a pixel.
use crate::canvas::{Canvas, Rgba};
use crate::raster::{Mask, Seg};
use rusttype::{Font, OutlineBuilder, Scale};

pub struct Face { font: Font<'static> }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Align { Left, Centre, Right }

struct Path { segs: Vec<Seg>, x: f32, y: f32, start: [f32; 2], at: [f32; 2] }
impl Path {
    fn to(&mut self, p: [f32; 2]) { let a = self.at; self.segs.push([a[0] + self.x, a[1] + self.y, p[0] + self.x, p[1] + self.y]); self.at = p }
}
impl OutlineBuilder for Path {
    fn move_to(&mut self, x: f32, y: f32) { self.start = [x, y]; self.at = [x, y] }
    fn line_to(&mut self, x: f32, y: f32) { self.to([x, y]) }
    fn quad_to(&mut self, cx: f32, cy: f32, x: f32, y: f32) {
        let a = self.at;
        let n = (((a[0] - 2.0 * cx + x).hypot(a[1] - 2.0 * cy + y) * 2.0).sqrt().ceil() as usize).clamp(1, 24);
        for k in 1..=n {
            let t = k as f32 / n as f32;
            let u = 1.0 - t;
            self.to([u * u * a[0] + 2.0 * u * t * cx + t * t * x, u * u * a[1] + 2.0 * u * t * cy + t * t * y]);
        }
    }
    fn curve_to(&mut self, bx: f32, by: f32, cx: f32, cy: f32, x: f32, y: f32) {
        let a = self.at;
        for k in 1..=12 {
            let t = k as f32 / 12.0;
            let u = 1.0 - t;
            let f = |a: f32, b: f32, c: f32, d: f32| u * u * u * a + 3.0 * u * u * t * b + 3.0 * u * t * t * c + t * t * t * d;
            self.to([f(a[0], bx, cx, x), f(a[1], by, cy, y)]);
        }
    }
    fn close(&mut self) { let s = self.start; self.to(s) }
}

impl Face {
    pub fn regular() -> Self { Self::load(include_bytes!("../../rustwx-render/assets/fonts/SourceSans3-Regular.ttf")) }
    pub fn semibold() -> Self { Self::load(include_bytes!("../../rustwx-render/assets/fonts/SourceSans3-Semibold.ttf")) }
    /// A face from the bytes of a TrueType file.
    pub fn load(bytes: &'static [u8]) -> Self { Self { font: Font::try_from_bytes(bytes).expect("a bundled font") } }

    /// `size` is the height of the em square in pixels.
    fn scale(&self, size: f32) -> Scale {
        let v = self.font.v_metrics_unscaled();
        Scale::uniform(size * (v.ascent - v.descent) / f32::from(self.font.units_per_em()))
    }
    fn layout(&self, text: &str, size: f32, mut each: impl FnMut(f32, rusttype::ScaledGlyph<'static>)) -> f32 {
        let scale = self.scale(size);
        let (mut x, mut last) = (0.0, None);
        for c in text.chars() {
            let g = self.font.glyph(c);
            if let Some(l) = last { x += self.font.pair_kerning(scale, l, g.id()) }
            last = Some(g.id());
            let g = g.scaled(scale);
            let step = g.h_metrics().advance_width;
            each(x, g);
            x += step;
        }
        x
    }
    pub fn width(&self, text: &str, size: f32) -> f32 { self.layout(text, size, |_, _| ()) }

    /// The outline of `text`, its baseline from (x, y), turned by `turn` radians clockwise about that point.
    pub fn outline(&self, text: &str, size: f32, x: f32, y: f32, align: Align, turn: f32) -> Vec<Seg> {
        let mut p = Path { segs: Vec::new(), x: 0.0, y: 0.0, start: [0.0; 2], at: [0.0; 2] };
        let w = self.layout(text, size, |at, g| {
            p.x = at;
            g.build_outline(&mut p);
        });
        let shift = match align { Align::Left => 0.0, Align::Centre => -w * 0.5, Align::Right => -w };
        let (s, c) = turn.sin_cos();
        let f = |u: f32, v: f32| { let u = u + shift; [x + u * c - v * s, y + u * s + v * c] };
        for q in &mut p.segs { let (a, b) = (f(q[0], q[1]), f(q[2], q[3])); *q = [a[0], a[1], b[0], b[1]] }
        p.segs
    }
    #[allow(clippy::too_many_arguments)]
    pub fn draw(&self, c: &mut Canvas, text: &str, size: f32, x: f32, y: f32, align: Align, color: Rgba) {
        outline_draw(c, self.outline(text, size, x, y, align, 0.0), color, None)
    }
}

/// Fill outlines, with a border of a colour and width round them if given.
pub fn outline_draw(c: &mut Canvas, mut segs: Vec<Seg>, color: Rgba, halo: Option<(Rgba, f32)>) {
    if segs.is_empty() { return }
    let pad = halo.map_or(1.0, |h| h.1 + 2.0);
    let lim = |i: usize| segs.iter().flat_map(|s| [s[i], s[i + 2]]).fold((f32::INFINITY, f32::NEG_INFINITY), |a, v| (a.0.min(v), a.1.max(v)));
    let ((x0, x1), (y0, y1)) = (lim(0), lim(1));
    let (ox, oy) = ((x0 - pad).floor(), (y0 - pad).floor());
    let (w, h) = ((x1 + pad - ox).ceil(), (y1 + pad - oy).ceil());
    if !(w * h < 4e8) { return }
    for s in &mut segs { *s = [s[0] - ox, s[1] - oy, s[2] - ox, s[3] - oy] }
    let mut m = Mask::new(w as usize, h as usize);
    if let Some((hc, r)) = halo {
        m.fill(&segs);
        m.stroke(&segs, r * 2.0);
        c.paint(&m, ox as i64, oy as i64, hc);
        m.data.fill(0);
    }
    m.fill(&segs);
    c.paint(&m, ox as i64, oy as i64, color);
}

//! Coverage masks: exact pixel areas for filled shapes, exact widths for lines.
use rayon::prelude::*;

/// A line piece in pixels: x0, y0, x1, y1. Pixel (0, 0) covers 0..1 in both directions.
pub type Seg = [f32; 4];
const BAND: usize = 32;

#[derive(Clone, Debug)]
pub struct Mask { pub w: usize, pub h: usize, pub data: Vec<u8> }

fn bins(h: usize, segs: &[Seg], reach: f32) -> Vec<Vec<u32>> {
    let n = h.div_ceil(BAND);
    let mut out = vec![Vec::new(); n];
    for (k, s) in segs.iter().enumerate() {
        let (a, b) = (s[1].min(s[3]) - reach, s[1].max(s[3]) + reach);
        if !(b >= 0.0 && a < h as f32) { continue }
        let (a, b) = ((a.max(0.0) as usize) / BAND, (b.max(0.0) as usize / BAND).min(n - 1));
        for bin in &mut out[a..=b] { bin.push(k as u32) }
    }
    out
}

impl Mask {
    pub fn new(w: usize, h: usize) -> Self { Self { w, h, data: vec![0; w * h] } }

    /// Lines of `width` pixels with round ends. Pieces that meet or cross are one line: a pixel keeps the largest
    /// coverage, so joints are not darker than the line.
    pub fn stroke(&mut self, segs: &[Seg], width: f32) { self.strokes(segs, |_| width, width) }

    /// The same with a width for each piece, none wider than `widest`.
    pub fn strokes(&mut self, segs: &[Seg], width: impl Fn(usize) -> f32 + Sync, widest: f32) {
        if segs.is_empty() || self.w == 0 { return }
        let bins = bins(self.h, segs, widest * 0.5 + 1.0);
        let w = self.w;
        self.data.par_chunks_mut(w * BAND).zip(&bins).enumerate().for_each(|(b, (rows, bin))| {
            let top = b * BAND;
            for &k in bin {
                let [x0, y0, x1, y1] = segs[k as usize];
                let hw = width(k as usize) * 0.5;
                let r = hw + 0.5;
                let (dx, dy) = (x1 - x0, y1 - y0);
                let len2 = dx * dx + dy * dy;
                let inv = if len2 > 0.0 { 1.0 / len2 } else { 0.0 };
                let lo = (y0.min(y1) - r - 0.5).floor().max(top as f32) as usize;
                let hi = ((y0.max(y1) + r).ceil().max(0.0) as usize).min(top + rows.len() / w);
                for y in lo..hi {
                    let cy = y as f32 + 0.5;
                    let (mut t0, mut t1) = (0.0f32, 1.0f32);
                    if dy.abs() > 1e-6 {
                        let (a, b) = ((cy - r - y0) / dy, (cy + r - y0) / dy);
                        t0 = a.min(b).clamp(0.0, 1.0);
                        t1 = a.max(b).clamp(0.0, 1.0);
                    }
                    let (a, b) = (x0 + dx * t0, x0 + dx * t1);
                    let from = (a.min(b) - r - 0.5).floor().max(0.0) as usize;
                    let to = ((a.max(b) + r).ceil().max(0.0) as usize).min(w);
                    if from >= to { continue }
                    for (i, p) in rows[(y - top) * w + from..(y - top) * w + to].iter_mut().enumerate() {
                        let cx = (from + i) as f32 + 0.5;
                        let t = (((cx - x0) * dx + (cy - y0) * dy) * inv).clamp(0.0, 1.0);
                        let (ex, ey) = (cx - x0 - dx * t, cy - y0 - dy * t);
                        let d2 = ex * ex + ey * ey;
                        if d2 >= r * r { continue }
                        let d = d2.sqrt();
                        // The part of a pixel-wide window at distance d that the strip -hw..hw covers.
                        let c = (d + hw).clamp(-0.5, 0.5) - (d - hw).clamp(-0.5, 0.5);
                        let c = (c * 255.0 + 0.5) as u8;
                        if c > *p { *p = c }
                    }
                }
            }
        });
    }

    /// Fill the shapes whose directed edges are `segs`. Edges run both ways between neighbouring pieces cancel, so
    /// a shape may come cut in tiles, in any order; holes run the other way round. The result joins what is there.
    pub fn fill(&mut self, segs: &[Seg]) {
        if segs.is_empty() || self.w == 0 { return }
        let bins = bins(self.h, segs, 0.0);
        let w = self.w;
        self.data.par_chunks_mut(w * BAND).zip(&bins).enumerate().for_each(|(b, (rows, bin))| {
            if bin.is_empty() { return }
            let (top, h) = ((b * BAND) as f32, rows.len() / w);
            let mut acc = vec![0.0f32; (w + 2) * h];
            for &k in bin { edge(&mut acc, w, h, top, segs[k as usize]) }
            for (row, acc) in rows.chunks_mut(w).zip(acc.chunks(w + 2)) {
                let mut sum = 0.0f32;
                for (p, a) in row.iter_mut().zip(acc) {
                    sum += a;
                    let c = (sum.abs().min(1.0) * 255.0 + 0.5) as u8;
                    if c > *p { *p = c }
                }
            }
        });
    }
    pub fn each(&mut self, other: &Mask, f: impl Fn(u8, u8) -> u8 + Sync + Send) {
        self.data.par_chunks_mut(1 << 15).zip(other.data.par_chunks(1 << 15))
            .for_each(|(a, b)| for (a, b) in a.iter_mut().zip(b) { *a = f(*a, *b) });
    }
}
#[inline(always)]
pub fn mul(a: u8, b: u8) -> u8 { ((u32::from(a) * u32::from(b) + 127) / 255) as u8 }

/// Signed area each pixel of a band gains from one directed edge, as differences along the row.
fn edge(acc: &mut [f32], w: usize, h: usize, top: f32, [x0, y0, x1, y1]: Seg) {
    if y0 == y1 { return }
    let (dir, x0, y0, x1, y1) = if y0 < y1 { (1.0, x0, y0 - top, x1, y1 - top) } else { (-1.0, x1, y1 - top, x0, y0 - top) };
    let slope = (x1 - x0) / (y1 - y0);
    if y1 <= 0.0 || y0 >= h as f32 { return }
    let mut x = if y0 < 0.0 { x0 - y0 * slope } else { x0 };
    let start = y0.max(0.0);
    let right = w as f32;
    for y in start as usize..h.min(y1.ceil() as usize) {
        let row = &mut acc[y * (w + 2)..(y + 1) * (w + 2)];
        let dy = ((y + 1) as f32).min(y1) - (y as f32).max(start);
        let next = x + slope * dy;
        let d = dy * dir;
        let (a, b) = if x < next { (x, next) } else { (next, x) };
        let (a, b) = (a.clamp(0.0, right), b.clamp(0.0, right));
        x = next;
        let af = a.floor();
        let ai = af as usize;
        let bc = b.ceil();
        let bi = bc as usize;
        if bi <= ai + 1 {
            let m = 0.5 * (a + b) - af;
            row[ai] += d - d * m;
            row[ai + 1] += d * m;
        } else {
            let s = 1.0 / (b - a);
            let p = a - af;
            let a0 = 0.5 * s * (1.0 - p) * (1.0 - p);
            let q = b - bc + 1.0;
            let am = 0.5 * s * q * q;
            row[ai] += d * a0;
            if bi == ai + 2 {
                row[ai + 1] += d * (1.0 - a0 - am);
            } else {
                let a1 = s * (1.5 - p);
                row[ai + 1] += d * (a1 - a0);
                for v in &mut row[ai + 2..bi - 1] { *v += d * s }
                let a2 = a1 + (bi - ai - 3) as f32 * s;
                row[bi - 1] += d * (1.0 - a2 - am);
            }
            row[bi] += d * am;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_square_cut_in_two_fills_without_a_seam() {
        let ring = |p: &[[f32; 2]]| (0..p.len()).map(|k| { let (a, b) = (p[k], p[(k + 1) % p.len()]); [a[0], a[1], b[0], b[1]] }).collect::<Vec<_>>();
        let mut segs = ring(&[[2.25, 3.5], [7.3, 3.5], [7.3, 60.0], [2.25, 60.0]]);
        segs.extend(ring(&[[7.3, 3.5], [50.0, 3.5], [50.0, 60.0], [7.3, 60.0]]));
        let mut m = Mask::new(64, 70);
        m.fill(&segs);
        assert_eq!(m.data[10 * 64 + 7], 255);
        assert_eq!(m.data[10 * 64 + 2], 191);
        assert_eq!(m.data[3 * 64 + 20], 128);
        assert_eq!(m.data[10 * 64 + 50], 0);
        assert_eq!(m.data[40 * 64 + 49], 255);
    }
    #[test]
    fn a_thin_line_carries_its_width() {
        let mut m = Mask::new(20, 20);
        m.stroke(&[[2.0, 5.5, 18.0, 5.5]], 0.5);
        assert_eq!(m.data[5 * 20 + 10], 128);
        assert_eq!(m.data[7 * 20 + 10], 0);
    }
}

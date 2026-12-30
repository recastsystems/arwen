//! Exact area fills and round strokes with soft edges, as coverage planes.
use rayon::prelude::*;

/// Coverage of closed rings, outer rings one way round and holes the other: the exact area of each pixel inside.
pub fn fill(rings: &[Vec<(f32, f32)>], nx: usize, ny: usize) -> Vec<f32> {
    const BAND: usize = 64;
    let boxes: Vec<(f32, f32)> = rings
        .par_iter()
        .map(|r| r.iter().fold((f32::MAX, f32::MIN), |a, p| (a.0.min(p.1), a.1.max(p.1))))
        .collect();
    let mut out = vec![0f32; nx * ny];
    out.par_chunks_mut(nx * BAND).enumerate().for_each(|(band, plane)| {
        let top = (band * BAND) as f32;
        let rows = plane.len() / nx;
        let bottom = top + rows as f32;
        let mut acc = vec![0f32; (nx + 2) * rows];
        for (r, b) in rings.iter().zip(&boxes) {
            if b.1 <= top || b.0 >= bottom {
                continue;
            }
            for k in 0..r.len() {
                let (p, q) = (r[k], r[(k + 1) % r.len()]);
                if p.1 == q.1 || p.1.max(q.1) <= top || p.1.min(q.1) >= bottom {
                    continue;
                }
                let (sign, a, c) = if p.1 < q.1 { (1.0, p, q) } else { (-1.0, q, p) };
                let slope = (c.0 - a.0) / (c.1 - a.1);
                let (y0, y1) = (a.1.max(top), c.1.min(bottom));
                let mut y = y0;
                while y < y1 {
                    let row = ((y - top) as usize).min(rows - 1);
                    let end = (top + row as f32 + 1.0).min(y1);
                    if end <= y {
                        break;
                    }
                    let (xa, xb) = (a.0 + (y - a.1) * slope, a.0 + (end - a.1) * slope);
                    let line = &mut acc[row * (nx + 2)..(row + 1) * (nx + 2)];
                    let d = (end - y) * sign;
                    // A stretch left of the picture fills the whole row; one to its right fills nothing.
                    let w = nx as f32;
                    let (lo, hi) = if xa < xb { (xa, xb) } else { (xb, xa) };
                    if hi <= 0.0 {
                        line[0] += d;
                    } else if lo < w {
                        let len = (hi - lo).max(1e-9);
                        if lo < 0.0 {
                            line[0] += d * (-lo / len);
                        }
                        let (l, h) = (lo.max(0.0), hi.min(w));
                        let mut x = l;
                        let mut first = true;
                        while first || x < h {
                            first = false;
                            let i = (x as usize).min(nx - 1);
                            let e = ((i + 1) as f32).min(h).max(x);
                            let part = if hi - lo < 1e-9 { d } else { d * ((e - x) / len) };
                            let mid = 1.0 - ((x + e) * 0.5 - i as f32);
                            line[i] += part * mid;
                            line[i + 1] += part * (1.0 - mid);
                            if e <= x {
                                break;
                            }
                            x = e;
                        }
                    }
                    y = end;
                }
            }
        }
        for (row, line) in plane.chunks_mut(nx).zip(acc.chunks(nx + 2)) {
            let mut s = 0.0;
            for (o, a) in row.iter_mut().zip(line) {
                s += a;
                *o = s.abs().min(1.0);
            }
        }
    });
    out
}

/// Coverage of lines `width` pixels wide with a soft edge of `soft` pixels.
pub fn stroke(lines: &[Vec<(f32, f32)>], width: f32, soft: f32, nx: usize, ny: usize) -> Vec<u8> {
    const BAND: usize = 32;
    let reach = width * 0.5 + soft;
    let bands = ny.div_ceil(BAND);
    let mut buckets: Vec<Vec<[f32; 4]>> = vec![Vec::new(); bands];
    for l in lines {
        for s in l.windows(2) {
            let (a, b) = (s[0], s[1]);
            if !(a.0.is_finite() && b.0.is_finite() && a.1.is_finite() && b.1.is_finite()) {
                continue;
            }
            if a.0.max(b.0) < -reach || a.0.min(b.0) > nx as f32 + reach || a.1.max(b.1) < -reach || a.1.min(b.1) > ny as f32 + reach {
                continue;
            }
            // A line that leaves one side of a world map and comes back on the other is no line.
            if (a.0 - b.0).abs() > nx as f32 * 0.5 {
                continue;
            }
            let lo = ((a.1.min(b.1) - reach).max(0.0) as usize / BAND).min(bands - 1);
            let hi = ((a.1.max(b.1) + reach).max(0.0) as usize / BAND).min(bands - 1);
            for k in &mut buckets[lo..=hi] {
                k.push([a.0, a.1, b.0, b.1]);
            }
        }
    }
    let mut out = vec![0u8; nx * ny];
    out.par_chunks_mut(nx * BAND).zip(&buckets).enumerate().for_each(|(band, (plane, segs))| {
        let top = band * BAND;
        let rows = plane.len() / nx;
        for s in segs {
            let (dx, dy) = (s[2] - s[0], s[3] - s[1]);
            let l2 = (dx * dx + dy * dy).max(1e-9);
            let y0 = ((s[1].min(s[3]) - reach).floor().max(top as f32)) as usize;
            let y1 = ((s[1].max(s[3]) + reach).ceil().max(0.0) as usize).min(top + rows);
            for y in y0..y1 {
                let py = y as f32 + 0.5;
                // The part of the segment that can touch this row.
                let (mut ta, mut tb) = (0.0f32, 1.0f32);
                if dy.abs() > 1e-6 {
                    let (u, v) = ((py - reach - s[1]) / dy, (py + reach - s[1]) / dy);
                    ta = ta.max(u.min(v));
                    tb = tb.min(u.max(v));
                }
                if ta > tb {
                    continue;
                }
                let (xa, xb) = (s[0] + dx * ta, s[0] + dx * tb);
                let x0 = (xa.min(xb) - reach).floor().max(0.0) as usize;
                let x1 = ((xa.max(xb) + reach).ceil().max(0.0) as usize).min(nx);
                for x in x0..x1 {
                    let px = x as f32 + 0.5;
                    let t = (((px - s[0]) * dx + (py - s[1]) * dy) / l2).clamp(0.0, 1.0);
                    let d = ((px - s[0] - dx * t).powi(2) + (py - s[1] - dy * t).powi(2)).sqrt();
                    let c = ((width * 0.5 + soft * 0.5 - d) / soft).clamp(0.0, 1.0) * width.min(1.0);
                    let q = (c * 255.0) as u8;
                    let o = &mut plane[(y - top) * nx + x];
                    *o = (*o).max(q);
                }
            }
        }
    });
    out
}

/// A box blur run twice, close to a round one, of `r` pixels.
pub fn blur(z: &[f32], nx: usize, ny: usize, r: usize) -> Vec<f32> {
    let line = |src: &dyn Fn(usize) -> f32, n: usize, out: &mut dyn FnMut(usize, f32)| {
        let w = (2 * r + 1) as f64;
        let g = |k: isize| f64::from(src(k.clamp(0, n as isize - 1) as usize));
        let mut s: f64 = (-(r as isize)..=r as isize).map(g).sum();
        for k in 0..n as isize {
            out(k as usize, (s / w) as f32);
            s += g(k + r as isize + 1) - g(k - r as isize);
        }
    };
    let across = |a: &[f32]| {
        let mut b = vec![0f32; a.len()];
        b.par_chunks_mut(nx).zip(a.par_chunks(nx)).for_each(|(o, i)| line(&|k| i[k], nx, &mut |k, v| o[k] = v));
        b
    };
    let turned = |a: &[f32], nx: usize, ny: usize| {
        let mut b = vec![0f32; a.len()];
        b.par_chunks_mut(ny * 16).enumerate().for_each(|(c, o)| {
            for j in 0..ny {
                for (k, col) in o.chunks_mut(ny).enumerate() {
                    col[j] = a[j * nx + c * 16 + k];
                }
            }
        });
        b
    };
    let a = across(&across(z));
    let t = turned(&a, nx, ny);
    let down = |a: &[f32]| {
        let mut b = vec![0f32; a.len()];
        b.par_chunks_mut(ny).zip(a.par_chunks(ny)).for_each(|(o, i)| line(&|k| i[k], ny, &mut |k, v| o[k] = v));
        b
    };
    let t = down(&down(&t));
    turned(&t, ny, nx)
}

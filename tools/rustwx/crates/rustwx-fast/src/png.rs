//! PNG, written on all cores: the picture is cut in strips, each strip is filtered and deflated on its own, and the
//! pieces are one ordinary zlib stream. From level 5 on each strip is tried plain and filtered, and the smaller is kept. A picture of 256 colours or fewer is written with a colour table.
use crate::canvas::Canvas;
use flate2::{Compress, Compression, Crc, FlushCompress, Status};
use rayon::prelude::*;
use std::collections::HashMap;

fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend((data.len() as u32).to_be_bytes());
    let mut crc = Crc::new();
    crc.update(kind);
    crc.update(data);
    out.extend(kind);
    out.extend(data);
    out.extend(crc.sum().to_be_bytes());
}
fn adler(data: &[u8]) -> (u32, u32) {
    let (mut a, mut b) = (0u32, 0u32);
    for part in data.chunks(4096) {
        for &x in part { a += u32::from(x); b += a }
        a %= 65521;
        b %= 65521;
    }
    (a, b)
}
fn table(c: &Canvas) -> Option<(Vec<[u8; 4]>, HashMap<[u8; 4], u8>)> {
    let mut map: HashMap<[u8; 4], u8> = HashMap::new();
    let mut list = Vec::new();
    let mut last = None;
    // A coarse look first: nearly every true-colour picture is told apart after a few rows.
    for &p in &c.px {
        if last == Some(p) { continue }
        last = Some(p);
        if !map.contains_key(&p) {
            if list.len() == 256 { return None }
            map.insert(p, list.len() as u8);
            list.push(p);
        }
    }
    Some((list, map))
}

fn deflate(data: &[u8], level: u32, last: bool) -> Vec<u8> {
    let mut z = Compress::new(Compression::new(level), false);
    let mut out = Vec::with_capacity(data.len() / 3 + 1024);
    let flush = if last { FlushCompress::Finish } else { FlushCompress::Sync };
    loop {
        let done = z.total_in() as usize;
        if out.capacity() - out.len() < 256 { out.reserve(out.len() / 2 + 4096) }
        let status = z.compress_vec(&data[done..], &mut out, flush).expect("deflate of a picture strip");
        let fed = z.total_in() as usize == data.len();
        if status == Status::StreamEnd || (!last && fed && out.len() < out.capacity()) { return out }
    }
}

pub fn encode(c: &Canvas, level: u32, dpi: Option<f32>) -> Vec<u8> {
    let table = table(c);
    let bpp = if table.is_some() { 1 } else { 3 };
    let strips = (c.w * c.h * bpp).div_ceil(1 << 18).clamp(1, c.h);
    let rows = c.h.div_ceil(strips);
    let parts: Vec<(Vec<u8>, (u32, u32), usize)> = (0..c.h.div_ceil(rows)).into_par_iter().map(|s| {
        let (y0, y1) = (s * rows, ((s + 1) * rows).min(c.h));
        let stride = c.w * bpp;
        let raw = |y: usize, out: &mut Vec<u8>| {
            out.clear();
            let row = &c.px[y * c.w..(y + 1) * c.w];
            match &table {
                Some((_, map)) => {
                    let mut last = ([0u8; 4], 0u8);
                    out.extend(row.iter().map(|p| { if *p != last.0 { last = (*p, map[p]) } last.1 }));
                }
                None => for p in row { out.extend_from_slice(&p[..3]) },
            }
        };
        let (mut prev, mut cur) = (Vec::with_capacity(stride), Vec::with_capacity(stride));
        if y0 > 0 { raw(y0 - 1, &mut prev) } else { prev.resize(stride, 0) }
        let (mut data, mut plain) = (Vec::with_capacity((stride + 1) * (y1 - y0)), Vec::new());
        let both = bpp == 3 && level >= 5;
        for y in y0..y1 {
            raw(y, &mut cur);
            if both || bpp == 1 { plain.push(0); plain.extend_from_slice(&cur) }
            if bpp == 3 {
                // The filter that leaves the most zeros: flat maps are runs.
                let up = cur.iter().zip(&prev).filter(|(a, b)| a == b).count();
                let sub = cur[bpp..].iter().zip(&cur).filter(|(a, b)| a == b).count();
                if up >= sub {
                    data.push(2);
                    data.extend(cur.iter().zip(&prev).map(|(a, b)| a.wrapping_sub(*b)));
                } else {
                    data.push(1);
                    data.extend_from_slice(&cur[..bpp]);
                    data.extend(cur[bpp..].iter().zip(&cur).map(|(a, b)| a.wrapping_sub(*b)));
                }
            }
            std::mem::swap(&mut prev, &mut cur);
        }
        let last = y1 == c.h;
        let pack = |data: Vec<u8>| (deflate(&data, level, last), adler(&data), data.len());
        if bpp == 1 { return pack(plain) }
        if !both { return pack(data) }
        let (a, b) = rayon::join(|| pack(data), || pack(plain));
        if a.0.len() <= b.0.len() { a } else { b }
    }).collect();
    let (mut a, mut b) = (1u64, 0u64);
    for (_, (x, y), n) in &parts {
        // The checksum of a joined stream from those of its pieces.
        b = (b + a * (*n as u64 % 65521) + u64::from(*y)) % 65521;
        a = (a + u64::from(*x)) % 65521;
    }
    let mut out = Vec::with_capacity(parts.iter().map(|p| p.0.len() + 12).sum::<usize>() + 2048);
    out.extend(b"\x89PNG\r\n\x1a\n");
    let mut head = Vec::new();
    head.extend((c.w as u32).to_be_bytes());
    head.extend((c.h as u32).to_be_bytes());
    head.extend([8, if table.is_some() { 3 } else { 2 }, 0, 0, 0]);
    chunk(&mut out, b"IHDR", &head);
    if let Some(dpi) = dpi {
        let mut d = Vec::new();
        let n = (dpi / 0.0254).round() as u32;
        d.extend(n.to_be_bytes());
        d.extend(n.to_be_bytes());
        d.push(1);
        chunk(&mut out, b"pHYs", &d);
    }
    if let Some((list, _)) = &table {
        chunk(&mut out, b"PLTE", &list.iter().flat_map(|p| [p[0], p[1], p[2]]).collect::<Vec<_>>());
    }
    let n = parts.len();
    for (k, (mut part, _, _)) in parts.into_iter().enumerate() {
        if k == 0 { part.splice(0..0, [0x78, 0x5e]); }
        if k + 1 == n { part.extend((((b as u32) << 16) | a as u32).to_be_bytes()) }
        chunk(&mut out, b"IDAT", &part);
    }
    chunk(&mut out, b"IEND", &[]);
    out
}

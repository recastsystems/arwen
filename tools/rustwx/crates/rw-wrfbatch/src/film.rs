//! Pictures of a run as one film: `--film OUT.gif --pictures LIST.txt [--width N] [--tenths N]`. The list names the pictures in
//! their order, one a line.
//!
//! All frames share one set of 256 colours, taken from pictures over the whole length, and no dots are mixed: a colour of
//! the map stays the same colour from frame to frame, and what does not change is not written again.

use image::{RgbImage, imageops};
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::Path;

/// The colour that leaves the frame before as it was.
const SAME: u8 = 255;
const KINDS: usize = 32 * 32 * 32;

fn kind(p: &[u8]) -> usize { (p[0] as usize >> 3) << 10 | (p[1] as usize >> 3) << 5 | p[2] as usize >> 3 }

fn open(path: &str, width: u32) -> Result<RgbImage, String> {
    let img = image::open(path).map_err(|e| format!("{path}: {e}"))?.to_rgb8();
    if width == 0 || width >= img.width() { return Ok(img) }
    let high = (f64::from(img.height()) * f64::from(width) / f64::from(img.width())).round().max(1.0) as u32;
    Ok(imageops::resize(&img, width, high, imageops::FilterType::Triangle))
}

/// 255 colours that stand for all of these pictures: the box of colours with the widest side is cut in two until there are enough.
fn palette(pictures: &[RgbImage]) -> Vec<[u8; 3]> {
    let mut sum = vec![[0u64; 4]; KINDS];
    for p in pictures { for c in p.pixels() { let s = &mut sum[kind(&c.0)]; for n in 0..3 { s[n] += u64::from(c.0[n]) } s[3] += 1 } }
    // Every colour that is there: its mean and how often, a rare one never counting for nothing.
    let all: Vec<([f64; 3], f64)> = sum.iter().filter(|s| s[3] > 0).map(|s| (std::array::from_fn(|n| s[n] as f64 / s[3] as f64), (s[3] as f64).sqrt())).collect();
    let mut boxes = vec![all];
    let spread = |b: &[([f64; 3], f64)]| (0..3).map(|n| {
        let w: f64 = b.iter().map(|c| c.1).sum();
        let m = b.iter().map(|c| c.0[n] * c.1).sum::<f64>() / w;
        (b.iter().map(|c| (c.0[n] - m).powi(2) * c.1).sum::<f64>(), n)
    }).max_by(|a, b| a.0.total_cmp(&b.0)).unwrap_or((0.0, 0));
    let mut sizes = vec![spread(&boxes[0])];
    while boxes.len() < SAME as usize {
        let Some((k, _)) = sizes.iter().enumerate().filter(|s| boxes[s.0].len() > 1 && s.1.0 > 0.0).max_by(|a, b| a.1.0.total_cmp(&b.1.0)) else { break };
        let n = sizes[k].1;
        let mut b = std::mem::take(&mut boxes[k]);
        b.sort_by(|p, q| p.0[n].total_cmp(&q.0[n]));
        let half = b.iter().map(|c| c.1).sum::<f64>() * 0.5;
        let mut sofar = 0.0;
        let cut = b.iter().position(|c| { sofar += c.1; sofar >= half }).map_or(1, |p| p + 1).clamp(1, b.len() - 1);
        let rest = b.split_off(cut);
        (sizes[k], boxes[k]) = (spread(&b), b);
        sizes.push(spread(&rest));
        boxes.push(rest);
    }
    boxes.iter().map(|b| { let w: f64 = b.iter().map(|c| c.1).sum(); std::array::from_fn(|n| (b.iter().map(|c| c.0[n] * c.1).sum::<f64>() / w).round() as u8) }).collect()
}
/// The nearest of the colours for every kind of colour.
fn nearest(colours: &[[u8; 3]]) -> Vec<u8> {
    (0..KINDS).into_par_iter().map(|k| {
        let c = [k >> 10 & 31, k >> 5 & 31, k & 31].map(|v| (v * 255 / 31) as i32);
        colours.iter().enumerate().min_by_key(|(_, p)| (0..3).map(|n| (i32::from(p[n]) - c[n]).pow(2) * [3, 6, 1][n]).sum::<i32>()).map_or(0, |p| p.0 as u8)
    }).collect()
}

/// The packing of the format: codes that grow from 9 to 12 bits, in blocks of 255 bytes.
fn packed(pixels: &[u8]) -> Vec<u8> {
    let mut out = vec![8u8];
    let mut block: Vec<u8> = Vec::with_capacity(255);
    let (mut held, mut bits) = (0u32, 0u32);
    let mut put = |code: u16, size: u32, out: &mut Vec<u8>| {
        held |= u32::from(code) << bits;
        bits += size;
        while bits >= 8 { block.push(held as u8); held >>= 8; bits -= 8; if block.len() == 255 { out.push(255); out.append(&mut block) } }
        // The last code: what is left goes out with it.
        if code == 257 { if bits > 0 { block.push(held as u8) } if !block.is_empty() { out.push(block.len() as u8); out.append(&mut block) } out.push(0) }
    };
    let mut known: HashMap<(u16, u8), u16> = HashMap::with_capacity(4096);
    let (mut next, mut size) = (258u16, 9u32);
    put(256, size, &mut out);
    let mut at: Option<u16> = None;
    for p in pixels {
        let Some(have) = at else { at = Some(u16::from(*p)); continue };
        if let Some(code) = known.get(&(have, *p)) { at = Some(*code); continue }
        put(have, size, &mut out);
        if next == 4096 { put(256, size, &mut out); known.clear(); (next, size) = (258, 9) }
        else { known.insert((have, *p), next); if u32::from(next) == 1 << size { size += 1 } next += 1 }
        at = Some(u16::from(*p));
    }
    if let Some(have) = at { put(have, size, &mut out); if u32::from(next) == 1 << size && size < 12 { size += 1 } }
    put(257, size, &mut out);
    out
}

pub fn write(out: &Path, pictures: &[String], width: u32, tenths: u16) -> Result<(usize, u64), String> {
    if pictures.len() < 2 { return Err("a film needs two pictures or more".into()) }
    let some: Vec<RgbImage> = (0..8.min(pictures.len())).into_par_iter().map(|k| open(&pictures[k * (pictures.len() - 1) / (8.min(pictures.len()) - 1)], width)).collect::<Result<_, _>>()?;
    let (w, h) = some[0].dimensions();
    let mut colours = palette(&some);
    let table = nearest(&colours);
    colours.resize(256, [0; 3]);
    let frames: Vec<Vec<u8>> = pictures.par_iter().map(|p| {
        let img = open(p, width)?;
        if img.dimensions() != (w, h) { return Err(format!("{p} is not as large as the first picture")) }
        Ok(img.pixels().map(|c| table[kind(&c.0)]).collect())
    }).collect::<Result<_, _>>()?;
    let mut all = b"GIF89a".to_vec();
    let short = |v: u32| (v as u16).to_le_bytes();
    all.extend(short(w)); all.extend(short(h)); all.extend([0xF7, 0, 0]);
    for c in &colours { all.extend(c) }
    all.extend(b"\x21\xFF\x0BNETSCAPE2.0\x03\x01\x00\x00\x00");
    let parts: Vec<Vec<u8>> = (0..frames.len()).into_par_iter().map(|k| {
        let mut part = vec![0x21, 0xF9, 4, if k == 0 { 4 } else { 5 }];
        // The last picture stands for a while before the film begins again.
        part.extend((if k + 1 == frames.len() { 120 } else { tenths * 10 }).to_le_bytes());
        part.extend([SAME, 0, 0x2C, 0, 0, 0, 0]);
        part.extend(short(w)); part.extend(short(h)); part.push(0);
        part.extend(if k == 0 { packed(&frames[0]) } else { packed(&frames[k].iter().zip(&frames[k - 1]).map(|(a, b)| if a == b { SAME } else { *a }).collect::<Vec<_>>()) });
        part
    }).collect();
    for p in parts { all.extend(p) }
    all.push(0x3B);
    if let Some(d) = out.parent() { std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))? }
    std::fs::write(out, &all).map_err(|e| format!("{}: {e}", out.display()))?;
    Ok((frames.len(), all.len() as u64))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::AnimationDecoder;

    /// A film read back shows the pictures it was made from, also where a frame leaves out what did not change.
    #[test]
    fn a_film_shows_its_pictures() {
        let dir = std::env::temp_dir().join(format!("rw-film-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // More kinds of runs than the code table holds, so that it is begun anew several times.
        let picture = |k: u32| RgbImage::from_fn(220, 180, |x, y| {
            let n = (x * 7919 + y * 104_729 + x * y * 31) % 200;
            if x / 20 == k { image::Rgb([250, 20, 30]) } else { image::Rgb([(n / 25 * 32) as u8, (n % 25 * 8) as u8, 128]) }
        });
        let names: Vec<String> = (0..5).map(|k| { let p = dir.join(format!("{k}.png")); picture(k).save(&p).unwrap(); p.display().to_string() }).collect();
        let out = dir.join("film.gif");
        assert_eq!(write(&out, &names, 0, 2).unwrap().0, 5);
        let frames = image::codecs::gif::GifDecoder::new(std::io::Cursor::new(std::fs::read(&out).unwrap())).unwrap().into_frames().collect_frames().unwrap();
        assert_eq!(frames.len(), 5);
        for (k, f) in frames.iter().enumerate() {
            let wanted = picture(k as u32);
            let far = f.buffer().pixels().zip(wanted.pixels()).filter(|(a, b)| (0..3).any(|n| (i32::from(a.0[n]) - i32::from(b.0[n])).abs() > 12)).count();
            assert_eq!(far, 0, "frame {k}");
        }
        assert!(write(&out, &names[..1], 0, 2).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

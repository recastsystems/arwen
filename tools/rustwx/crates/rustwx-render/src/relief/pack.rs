//! The ground pack: heights and depths in tiles, map lines in pieces, and places, all from public-domain files (NOAA
//! ETOPO 2022, USGS 3DEP, US Census Bureau, Natural Earth), read in part by every map. Two forms of the lines are read:
//! the plain one (`RWLINE1`) and the packed one that ships (`RWLINE2`, written by `packed`).
use rayon::prelude::*;
use serde::Deserialize;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// One plane of heights in metres, north row first, of `res` degrees a cell.
#[derive(Deserialize, Clone, Debug)]
pub struct Level {
    pub name: String,
    pub res: f64,
    pub west: f64,
    pub north: f64,
    pub nx: usize,
    pub ny: usize,
    pub scale: f32,
    pub offsets: Vec<u64>,
}
#[derive(Deserialize)]
struct Index {
    tile: usize,
    levels: Vec<Level>,
}
pub struct Pack {
    dir: PathBuf,
    base: u64,
    tile: usize,
    pub levels: Vec<Level>,
}
/// A piece of one level, held in memory.
pub struct Window {
    pub level: Level,
    pub x0: isize,
    pub y0: isize,
    pub nx: usize,
    pub ny: usize,
    pub z: Vec<f32>,
}

fn problem(path: &Path, why: impl std::fmt::Display) -> String {
    format!("ground pack {}: {why}", path.display())
}

impl Pack {
    pub fn open(dir: &Path) -> Result<Self, String> {
        let path = dir.join("ground.bin");
        let mut f = File::open(&path).map_err(|e| problem(&path, e))?;
        let mut head = [0u8; 12];
        f.read_exact(&mut head).map_err(|e| problem(&path, e))?;
        if &head[..8] != b"RWGRND1\n" {
            return Err(problem(&path, "is not a ground pack"));
        }
        let n = u32::from_le_bytes([head[8], head[9], head[10], head[11]]) as usize;
        let mut text = vec![0u8; n];
        f.read_exact(&mut text).map_err(|e| problem(&path, e))?;
        let index: Index = serde_json::from_slice(&text).map_err(|e| problem(&path, e))?;
        Ok(Self { dir: dir.into(), base: 12 + n as u64, tile: index.tile, levels: index.levels })
    }

    /// The finest useful level of each named plane for cells of `res` degrees that touches the box.
    pub fn choose(&self, res: f64, w: f64, e: f64, s: f64, n: f64) -> Vec<Level> {
        let mut names: Vec<&str> = Vec::new();
        for l in &self.levels {
            if !names.contains(&l.name.as_str()) {
                names.push(&l.name);
            }
        }
        let mut out: Vec<Level> = Vec::new();
        for name in names {
            let mut own: Vec<&Level> = self.levels.iter().filter(|l| l.name == name).collect();
            own.sort_by(|a, b| a.res.total_cmp(&b.res));
            let pick = own.iter().rev().find(|l| l.res <= res * 1.05).unwrap_or(&own[0]);
            let (le, ls) = (pick.west + pick.res * pick.nx as f64, pick.north - pick.res * pick.ny as f64);
            let touches = pick.west < e && le > w && ls < n && pick.north > s;
            // A finer plane adds nothing once the plane under it is already as fine as the picture.
            let needed = out.last().is_none_or(|under| under.res > res * 1.05);
            if touches && needed {
                out.push((*pick).clone());
            }
        }
        out
    }

    /// Read the cells of `level` that cover the box, with a few cells to spare. Longitudes of a whole globe wrap.
    pub fn window(&self, level: &Level, w: f64, e: f64, s: f64, n: f64) -> Result<Window, String> {
        let globe = level.res * level.nx as f64 > 359.0;
        let mut x0 = ((w - level.west) / level.res).floor() as isize - 3;
        let mut x1 = ((e - level.west) / level.res).ceil() as isize + 3;
        if !globe {
            x0 = x0.max(0);
            x1 = x1.min(level.nx as isize);
        } else if x1 - x0 > level.nx as isize + 6 {
            x0 = -3;
            x1 = level.nx as isize + 3;
        }
        let y0 = (((level.north - n) / level.res).floor() as isize - 3).max(0);
        let y1 = (((level.north - s) / level.res).ceil() as isize + 3).min(level.ny as isize);
        if x1 <= x0 || y1 <= y0 {
            return Ok(Window { level: level.clone(), x0: 0, y0: 0, nx: 0, ny: 0, z: Vec::new() });
        }
        let (nx, ny) = ((x1 - x0) as usize, (y1 - y0) as usize);
        let t = self.tile as isize;
        let across = level.nx.div_ceil(self.tile);
        let mut tiles: Vec<usize> = Vec::new();
        for ty in y0 / t..=(y1 - 1) / t {
            let mut seen = std::collections::BTreeSet::new();
            let mut x = x0;
            while x < x1 {
                let wrapped = x.rem_euclid(level.nx as isize);
                seen.insert((wrapped / t) as usize);
                x += (t - wrapped % t).min(level.nx as isize - wrapped);
            }
            tiles.extend(seen.into_iter().map(|tx| ty as usize * across + tx));
        }
        let path = self.dir.join("ground.bin");
        let decoded: Vec<(usize, usize, Vec<u16>)> = tiles
            .par_iter()
            .map(|&k| {
                let (a, b) = (level.offsets[k], level.offsets[k + 1]);
                if a == b {
                    return Ok((k, 0, Vec::new()));
                }
                let mut f = File::open(&path).map_err(|e| problem(&path, e))?;
                f.seek(SeekFrom::Start(self.base + a)).map_err(|e| problem(&path, e))?;
                let mut bytes = vec![0u8; (b - a) as usize];
                f.read_exact(&mut bytes).map_err(|e| problem(&path, e))?;
                let img = image::load_from_memory_with_format(&bytes, image::ImageFormat::Png)
                    .map_err(|e| problem(&path, e))?
                    .into_luma16();
                Ok((k, img.width() as usize, img.into_raw()))
            })
            .collect::<Result<_, String>>()?;
        let at: std::collections::HashMap<usize, usize> = decoded.iter().enumerate().map(|(i, d)| (d.0, i)).collect();
        let mut z = vec![f32::NAN; nx * ny];
        z.par_chunks_mut(nx).enumerate().for_each(|(j, row)| {
            let y = (y0 + j as isize) as usize;
            let (ty, ry) = (y / self.tile, y % self.tile);
            let mut x = x0;
            while x < x1 {
                let c = x.rem_euclid(level.nx as isize) as usize;
                let (tx, rx) = (c / self.tile, c % self.tile);
                let run = (self.tile - rx).min(level.nx - c).min((x1 - x) as usize);
                let d = &decoded[at[&(ty * across + tx)]];
                if d.1 > 0 {
                    let from = &d.2[ry * d.1 + rx..ry * d.1 + rx + run];
                    let start = (x - x0) as usize;
                    for (o, &q) in row[start..start + run].iter_mut().zip(from) {
                        if q > 0 {
                            *o = (q as f32 - 32768.0) / level.scale;
                        }
                    }
                }
                x += run as isize;
            }
        });
        Ok(Window { level: level.clone(), x0, y0, nx, ny, z })
    }
}

impl Window {
    /// Height at a place by the smooth cubic kernel, and how far inside the plane it lies (degrees). `None` outside.
    pub fn at(&self, lon: f64, lat: f64) -> Option<(f32, f64)> {
        let l = &self.level;
        let globe = l.res * l.nx as f64 > 359.0;
        let mut fx = (lon - l.west) / l.res - 0.5 - self.x0 as f64;
        if globe {
            let turn = l.nx as f64;
            if fx < 0.0 {
                fx += turn;
            } else if fx >= self.nx as f64 - 1.0 && fx - turn >= 0.0 {
                fx -= turn;
            }
        }
        let fy = (l.north - lat) / l.res - 0.5 - self.y0 as f64;
        let (i, j) = (fx.floor(), fy.floor());
        if !(i >= -1.0 && j >= -1.0 && i < self.nx as f64 && j < self.ny as f64) {
            return None;
        }
        let kernel = |t: f32| {
            let u = 1.0 - t;
            [u * u * u / 6.0, (4.0 - 6.0 * t * t + 3.0 * t * t * t) / 6.0, (4.0 - 6.0 * u * u + 3.0 * u * u * u) / 6.0, t * t * t / 6.0]
        };
        let (kx, ky) = (kernel((fx - i) as f32), kernel((fy - j) as f32));
        let (mut sum, mut weight) = (0.0f32, 0.0f32);
        for (b, wy) in ky.iter().enumerate() {
            let y = (j as isize + b as isize - 1).clamp(0, self.ny as isize - 1) as usize;
            for (a, wx) in kx.iter().enumerate() {
                let x = (i as isize + a as isize - 1).clamp(0, self.nx as isize - 1) as usize;
                let v = self.z[y * self.nx + x];
                if v.is_finite() {
                    sum += v * wx * wy;
                    weight += wx * wy;
                }
            }
        }
        if weight < 0.6 {
            return None;
        }
        let inside = if globe {
            99.0
        } else {
            (lon - l.west).min(l.west + l.res * l.nx as f64 - lon).min(l.north - lat).min(lat - l.north + l.res * l.ny as f64)
        };
        Some((sum / weight, inside))
    }
}

/// What a map line is, in the order of the pack.
pub const LAND: u8 = 0;
pub const LAKE: u8 = 1;
pub const COAST: u8 = 2;
pub const SHORE: u8 = 3;
pub const COUNTRY: u8 = 4;
pub const STATE: u8 = 5;
pub const COUNTY: u8 = 6;
pub const RIVER: u8 = 7;
pub const ROAD: u8 = 8;
pub const ROAD2: u8 = 9;

pub struct Piece {
    pub class: u8,
    pub points: Vec<[f64; 2]>,
}

fn detail_for(res: f64) -> u8 { if res < 0.0010 { 0 } else if res < 0.0065 { 1 } else if res < 0.03 { 2 } else { 3 } }

/// The packed form: a table of blocks, then the blocks, each deflated by itself. A block holds the lines of one class and
/// detail that lie near each other, as steps from point to point in whole quanta of a degree.
const PACKED: &[u8; 8] = b"RWLINE2\n";
const BLOCK: usize = 36;
fn put(out: &mut Vec<u8>, v: i64) {
    let mut u = ((v << 1) ^ (v >> 63)) as u64;
    while u > 127 { out.push(u as u8 & 127 | 128); u >>= 7 }
    out.push(u as u8);
}
fn take(d: &[u8], at: &mut usize) -> Option<i64> {
    let (mut u, mut s) = (0u64, 0);
    loop {
        let b = *d.get(*at)?;
        *at += 1;
        u |= u64::from(b & 127) << s;
        if b < 128 { return Some((u >> 1) as i64 ^ -((u & 1) as i64)) }
        s += 7;
        if s > 63 { return None }
    }
}
/// Write lines in the packed form: pieces with their detail. A quantum is a twentieth of a pixel or less where the detail is used.
pub fn packed(pieces: &[(u8, Piece)]) -> Result<Vec<u8>, String> {
    use std::io::Write;
    let quantum = |d: u8| [1e-5f32, 5e-5, 3e-4, 1e-3][usize::from(d.min(3))];
    let mut order: Vec<usize> = (0..pieces.len()).filter(|k| pieces[*k].1.points.len() > 1).collect();
    let cell = |p: &Piece| ((p.points[0][1] / 6.0).floor() as i64, (p.points[0][0] / 6.0).floor() as i64);
    order.sort_by_key(|k| { let (d, p) = &pieces[*k]; (p.class, *d, cell(p)) });
    let mut blocks: Vec<Vec<usize>> = Vec::new();
    let mut held = 0;
    for k in order {
        let p = &pieces[k];
        let same = blocks.last().is_some_and(|b| { let l = &pieces[b[0]]; l.0 == p.0 && l.1.class == p.1.class && held + p.1.points.len() < 40_000 && (cell(&l.1).0 - cell(&p.1).0).abs() < 2 });
        if same { blocks.last_mut().into_iter().for_each(|b| b.push(k)); held += p.1.points.len() } else { blocks.push(vec![k]); held = p.1.points.len() }
    }
    let done: Vec<([f32; 4], Vec<u8>)> = blocks.par_iter().map(|b| {
        let q = f64::from(quantum(pieces[b[0]].0));
        let (mut raw, mut r) = (Vec::new(), [f64::MAX, f64::MIN, f64::MAX, f64::MIN]);
        for k in b {
            let line = &pieces[*k].1.points;
            let mut on: Vec<(i64, i64)> = line.iter().map(|p| ((p[0] / q).round() as i64, (p[1] / q).round() as i64)).collect();
            on.dedup();
            if on.len() < 2 { continue }
            put(&mut raw, on.len() as i64);
            let mut last = (0, 0);
            for p in on { put(&mut raw, p.0 - last.0); put(&mut raw, p.1 - last.1); last = p }
            for p in line { r = [r[0].min(p[0]), r[1].max(p[0]), r[2].min(p[1]), r[3].max(p[1])] }
        }
        let mut z = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::best());
        z.write_all(&raw).map_err(|e| e.to_string())?;
        Ok((r.map(|v| v as f32), z.finish().map_err(|e| e.to_string())?))
    }).collect::<Result<_, String>>()?;
    let mut out = PACKED.to_vec();
    out.extend((done.len() as u32).to_le_bytes());
    let mut at = 0u32;
    for (b, (r, z)) in blocks.iter().zip(&done) {
        let (d, p) = &pieces[b[0]];
        out.extend([p.class, *d, 0, 0]);
        out.extend(quantum(*d).to_le_bytes());
        out.extend(at.to_le_bytes());
        out.extend((z.len() as u32).to_le_bytes());
        out.extend([0; 4]);
        for v in r { out.extend(v.to_le_bytes()) }
        at += z.len() as u32;
    }
    for d in done { out.extend(d.1) }
    Ok(out)
}
fn unpack(path: &Path, wanted: &[u8], detail: u8, [w, e, s, n]: [f64; 4]) -> Result<Vec<Piece>, String> {
    let data = std::fs::read(path).map_err(|e| problem(path, e))?;
    let word = |o: usize| data.get(o..o + 4).map(|b| [b[0], b[1], b[2], b[3]]).ok_or_else(|| problem(path, "is cut short"));
    let count = u32::from_le_bytes(word(8)?) as usize;
    let base = 12 + count * BLOCK;
    if data.len() < base { return Err(problem(path, "is cut short")) }
    let row = |k: usize| &data[12 + k * BLOCK..12 + (k + 1) * BLOCK];
    // The detail asked for, or the nearest one there is of a class.
    let fit: Vec<Option<u8>> = (0..=255u8).map(|c| (0..count).map(row).filter(|r| r[0] == c).map(|r| r[1]).min_by_key(|d| (d.abs_diff(detail), *d))).collect();
    let mut picked = Vec::new();
    for k in 0..count {
        let (r, o) = (row(k), 12 + k * BLOCK);
        let g = |k: usize| word(o + k).map(|b| f64::from(f32::from_le_bytes(b)));
        if wanted.contains(&r[0]) && fit[usize::from(r[0])] == Some(r[1]) && g(20)? <= e && g(24)? >= w && g(28)? <= n && g(32)? >= s {
            picked.push((r[0], g(4)?, base + u32::from_le_bytes(word(o + 8)?) as usize, u32::from_le_bytes(word(o + 12)?) as usize));
        }
    }
    let read: Vec<Vec<Piece>> = picked.par_iter().map(|&(class, q, at, len)| {
        let mut raw = Vec::new();
        let body = data.get(at..at + len).ok_or_else(|| problem(path, "is cut short"))?;
        flate2::read::DeflateDecoder::new(body).read_to_end(&mut raw).map_err(|e| problem(path, e))?;
        let (mut o, mut out) = (0, Vec::new());
        // Quanta of a power of ten come back as the decimal they were.
        let q = (q * 1e6).round() * 1e-6;
        while o < raw.len() {
            let bad = || problem(path, "holds a broken line");
            let many = take(&raw, &mut o).ok_or_else(bad)?;
            let (mut x, mut y, mut points) = (0i64, 0i64, Vec::with_capacity(many.clamp(0, 1 << 20) as usize));
            let mut r = [f64::MAX, f64::MIN, f64::MAX, f64::MIN];
            for _ in 0..many {
                x += take(&raw, &mut o).ok_or_else(bad)?;
                y += take(&raw, &mut o).ok_or_else(bad)?;
                let p = [x as f64 * q, y as f64 * q];
                r = [r[0].min(p[0]), r[1].max(p[0]), r[2].min(p[1]), r[3].max(p[1])];
                points.push(p);
            }
            if r[0] <= e && r[1] >= w && r[2] <= n && r[3] >= s { out.push(Piece { class, points }) }
        }
        Ok(out)
    }).collect::<Result<_, String>>()?;
    Ok(read.into_iter().flatten().collect())
}
/// Every piece of a plain line file with its detail, for making a smaller pack of it.
pub fn everything(dir: &Path) -> Result<Vec<(u8, Piece)>, String> {
    let path = dir.join("lines.bin");
    let data = std::fs::read(&path).map_err(|e| problem(&path, e))?;
    if data.len() < 12 || &data[..8] != b"RWLINE1\n" { return Err(problem(&path, "is not a plain line pack")) }
    let u = |o: usize| u32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]);
    let count = u(8) as usize;
    let base = 12 + count * 28;
    Ok((0..count).map(|k| {
        let o = 12 + k * 28;
        let (many, first) = (u(o + 4) as usize, u(o + 8) as usize);
        let at = |k: usize| f64::from(u(base + k * 4) as i32) * 1e-6;
        (data[o + 1], Piece { class: data[o], points: (first..first + many).map(|p| [at(p * 2), at(p * 2 + 1)]).collect() })
    }).collect())
}

/// The line pieces of the wanted classes, in the detail fit for `res` degrees a pixel, that touch the box.
pub fn lines(dir: &Path, wanted: &[u8], res: f64, w: f64, e: f64, s: f64, n: f64) -> Result<Vec<Piece>, String> {
    let path = dir.join("lines.bin");
    let mut f = File::open(&path).map_err(|e| problem(&path, e))?;
    let mut head = [0u8; 12];
    f.read_exact(&mut head).map_err(|e| problem(&path, e))?;
    if &head[..8] == PACKED {
        drop(f);
        return unpack(&path, wanted, detail_for(res), [w, e, s, n]);
    }
    if &head[..8] != b"RWLINE1\n" {
        return Err(problem(&path, "is not a line pack"));
    }
    let count = u32::from_le_bytes([head[8], head[9], head[10], head[11]]) as usize;
    let mut table = vec![0u8; count * 28];
    f.read_exact(&mut table).map_err(|e| problem(&path, e))?;
    let base = 12 + table.len() as u64;
    let detail = detail_for(res);
    let u = |r: &[u8], k: usize| u32::from_le_bytes([r[k], r[k + 1], r[k + 2], r[k + 3]]);
    let g = |r: &[u8], k: usize| f64::from(f32::from_le_bytes([r[k], r[k + 1], r[k + 2], r[k + 3]]));
    let picked: Vec<(u8, u64, usize)> = table
        .chunks_exact(28)
        .filter(|r| {
            r[1] == detail && wanted.contains(&r[0]) && g(r, 12) <= e && g(r, 16) >= w && g(r, 20) <= n && g(r, 24) >= s
        })
        .map(|r| (r[0], u64::from(u(r, 8)), u(r, 4) as usize))
        .collect();
    // Neighbours in the file are read together.
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (k, p) in picked.iter().enumerate() {
        match runs.last_mut() {
            Some((a, b)) if p.1 - (picked[*b - 1].1 + picked[*b - 1].2 as u64) < 4096 && k - *a < 4096 => *b = k + 1,
            _ => runs.push((k, k + 1)),
        }
    }
    let read: Vec<Vec<Piece>> = runs
        .par_iter()
        .map(|&(a, b)| {
            let first = picked[a].1;
            let last = picked[b - 1].1 + picked[b - 1].2 as u64;
            let mut f = File::open(&path).map_err(|e| problem(&path, e))?;
            f.seek(SeekFrom::Start(base + first * 8)).map_err(|e| problem(&path, e))?;
            let mut bytes = vec![0u8; ((last - first) * 8) as usize];
            f.read_exact(&mut bytes).map_err(|e| problem(&path, e))?;
            let i = |k: usize| f64::from(i32::from_le_bytes([bytes[k], bytes[k + 1], bytes[k + 2], bytes[k + 3]])) * 1e-6;
            Ok(picked[a..b]
                .iter()
                .map(|p| {
                    let o = ((p.1 - first) * 8) as usize;
                    Piece { class: p.0, points: (0..p.2).map(|k| [i(o + k * 8), i(o + k * 8 + 4)]).collect() }
                })
                .collect())
        })
        .collect::<Result<_, String>>()?;
    Ok(read.into_iter().flatten().collect())
}

#[derive(Clone, Debug)]
pub struct Place {
    pub lon: f64,
    pub lat: f64,
    pub people: u32,
    pub zone: String,
    pub name: String,
}
/// The places inside the box, most people first.
pub fn places(dir: &Path, w: f64, e: f64, s: f64, n: f64) -> Result<Vec<Place>, String> {
    let path = dir.join("places.tsv");
    let text = std::fs::read_to_string(&path).map_err(|e| problem(&path, e))?;
    Ok(text
        .lines()
        .filter_map(|l| {
            let mut c = l.split('\t');
            let (lon, lat): (f64, f64) = (c.next()?.parse().ok()?, c.next()?.parse().ok()?);
            if lon < w || lon > e || lat < s || lat > n {
                return None;
            }
            Some(Place { lon, lat, people: c.next()?.parse().ok()?, zone: c.next()?.into(), name: c.next()?.into() })
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn packed_lines_come_back_within_half_a_quantum_and_only_from_the_box() {
        let line = |x: f64, y: f64| Piece { class: COAST, points: (0..60).map(|k| [x + f64::from(k) * 0.01, y + (f64::from(k) * 0.3).sin()]).collect() };
        let all = vec![(1, line(-90.0, 30.0)), (1, line(20.0, -40.0)), (3, line(-90.0, 30.0))];
        let dir = std::env::temp_dir().join(format!("rustwx-lines-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("lines.bin"), packed(&all).unwrap()).unwrap();
        let got = lines(&dir, &[COAST], 0.002, -95.0, -85.0, 25.0, 35.0).unwrap();
        assert_eq!(got.len(), 1);
        for (a, b) in got[0].points.iter().zip(&all[0].1.points) { assert!((a[0] - b[0]).abs() < 2.6e-5 && (a[1] - b[1]).abs() < 2.6e-5) }
        // The finest detail is not in the pack: the next one serves.
        assert_eq!(lines(&dir, &[COAST], 0.0001, -95.0, -85.0, 25.0, 35.0).unwrap().len(), 1);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

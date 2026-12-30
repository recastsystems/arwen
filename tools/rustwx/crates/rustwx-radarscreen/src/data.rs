//! What is drawn: a radar scan in its own gates, or a forecast in its own cells. Nothing is smoothed or filled in.
use crate::geo::{EARTH_KM, Proj};
use chrono::{DateTime, NaiveDateTime, Utc};
use rayon::prelude::*;
use std::{collections::HashMap, io::Read, path::Path};

pub struct Array { pub shape: Vec<usize>, pub v: Vec<f64> }
/// A numpy archive, only the arrays asked for unpacked.
pub struct Npz { data: Vec<u8>, dir: HashMap<String, (usize, usize, u16)> }
impl Npz {
    pub fn open(p: &Path) -> Result<Self, String> {
        let d = std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?;
        let bad = || format!("{} is not a whole numpy archive", p.display());
        let u16_ = |o: usize| d.get(o..o + 2).map(|b| u16::from_le_bytes([b[0], b[1]])).ok_or_else(bad);
        let u32_ = |o: usize| d.get(o..o + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize).ok_or_else(bad);
        let end = (0..=d.len().saturating_sub(22)).rev().take(70_000).find(|&o| d[o..].starts_with(b"PK\x05\x06")).ok_or_else(bad)?;
        let (n, mut o) = (u16_(end + 10)?, u32_(end + 16)?);
        let mut dir = HashMap::new();
        for _ in 0..n {
            if !d.get(o..).is_some_and(|b| b.starts_with(b"PK\x01\x02")) { return Err(bad()); }
            let (method, size, nl, xl, cl, at) = (u16_(o + 10)?, u32_(o + 20)?, u16_(o + 28)? as usize, u16_(o + 30)? as usize, u16_(o + 32)? as usize, u32_(o + 42)?);
            let name = String::from_utf8_lossy(d.get(o + 46..o + 46 + nl).ok_or_else(bad)?).trim_end_matches(".npy").to_string();
            let start = at + 30 + u16_(at + 26)? as usize + u16_(at + 28)? as usize;
            if size == u32::MAX as usize || start + size > d.len() { return Err(bad()); }
            dir.insert(name, (start, size, method));
            o += 46 + nl + xl + cl;
        }
        Ok(Self { data: d, dir })
    }
    pub fn has(&self, k: &str) -> bool { self.dir.contains_key(k) }
    pub fn names(&self) -> Vec<String> { let mut n: Vec<_> = self.dir.keys().cloned().collect(); n.sort(); n }
    /// The sides of an array, from its head alone.
    pub fn shape(&self, k: &str) -> Result<Vec<usize>, String> {
        let &(o, n, m) = self.dir.get(k).ok_or_else(|| format!("no {k:?} in the file"))?;
        let mut b = vec![0u8; 4096];
        let raw = &self.data[o..o + n];
        let got = match m { 0 => { let l = raw.len().min(b.len()); b[..l].copy_from_slice(&raw[..l]); l } _ => { let (mut r, mut l) = (flate2::read::DeflateDecoder::new(raw), 0); while l < b.len() { let c = r.read(&mut b[l..]).map_err(|e| format!("{k}: {e}"))?; if c == 0 { break } l += c } l } };
        let head = String::from_utf8_lossy(&b[..got]).into_owned();
        Ok(head.split("'shape': (").nth(1).and_then(|s| s.split(')').next()).ok_or_else(|| format!("{k} is not a plain array"))?.split(',').filter_map(|s| s.trim().parse().ok()).collect())
    }
    pub fn get(&self, k: &str) -> Result<Array, String> {
        let &(o, n, m) = self.dir.get(k).ok_or_else(|| format!("no {k:?} in the file; it holds {}", self.names().join(" ")))?;
        let raw = &self.data[o..o + n];
        let b = match m {
            0 => raw.to_vec(),
            8 => { let mut v = Vec::new(); flate2::read::DeflateDecoder::new(raw).read_to_end(&mut v).map_err(|e| format!("{k}: {e}"))?; v }
            _ => return Err(format!("{k}: packing {m} is not read")),
        };
        let bad = || format!("{k} is not a plain array");
        if b.len() < 12 || &b[..6] != b"\x93NUMPY" { return Err(bad()); }
        let (hl, hs) = if b[6] == 1 { (u16::from_le_bytes([b[8], b[9]]) as usize, 10) } else { (u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as usize, 12) };
        let head = String::from_utf8_lossy(b.get(hs..hs + hl).ok_or_else(bad)?).to_string();
        let columns = head.contains("'fortran_order': True");
        let descr = head.split("'descr': '").nth(1).and_then(|s| s.split('\'').next()).ok_or_else(bad)?.to_string();
        let shape: Vec<usize> = head.split("'shape': (").nth(1).and_then(|s| s.split(')').next()).ok_or_else(bad)?.split(',').filter_map(|s| s.trim().parse().ok()).collect();
        let body = &b[hs + hl..];
        macro_rules! read { ($t:ty, $n:literal) => { body.par_chunks_exact($n).map(|c| <$t>::from_le_bytes(c.try_into().unwrap()) as f64).collect::<Vec<f64>>() } }
        let v = match &descr[1..] {
            "f8" => read!(f64, 8), "f4" => read!(f32, 4), "u1" => body.iter().map(|&x| f64::from(x)).collect(), "u2" => read!(u16, 2), "i2" => read!(i16, 2), "i4" => read!(i32, 4), "i8" => read!(i64, 8),
            "f2" => body.par_chunks_exact(2).map(|c| half(u16::from_le_bytes([c[0], c[1]]))).collect(),
            _ => return Err(format!("{k}: number kind {descr} is not read")),
        };
        if v.len() < shape.iter().product::<usize>() || (columns && shape.len() > 2) { return Err(bad()); }
        let v: Vec<f64> = if columns && shape.len() == 2 { (0..shape[0]).flat_map(|i| { let v = &v; let n = shape[0]; (0..shape[1]).map(move |j| v[j * n + i]) }).collect() } else { v };
        Ok(Array { shape, v })
    }
}
fn half(h: u16) -> f64 {
    let (s, e, m) = (if h >> 15 == 1 { -1.0 } else { 1.0 }, i32::from((h >> 10) & 31), f64::from(h & 1023));
    match e { 0 => s * m * 2f64.powi(-24), 31 => if m == 0.0 { s * f64::INFINITY } else { f64::NAN }, _ => s * (1.0 + m / 1024.0) * 2f64.powi(e - 15) }
}

pub struct Polar { pub lat: f64, pub lon: f64, pub id: String, pub na: usize, pub ng: usize, pub first_km: f64, pub step_km: f64, pub tilt: f64, pub v: Vec<f32> }
impl Polar {
    /// Take a storm's own motion (mph east and north) out of the wind along the beam.
    pub fn without(&mut self, east: f64, north: f64) {
        let c = self.tilt.to_radians().cos();
        for a in 0..self.na { let t = (a as f64 + 0.5) * std::f64::consts::TAU / self.na as f64; let m = ((east * t.sin() + north * t.cos()) * c) as f32; for v in &mut self.v[a * self.ng..(a + 1) * self.ng] { *v -= m; } }
    }
    /// Slant range of a point on the ground at `s` kilometres, along the bent beam (4/3 earth).
    pub fn slant(&self, s: f64) -> f64 {
        let (a, t) = (EARTH_KM * 4.0 / 3.0, self.tilt.to_radians());
        let g = s / a;
        a * g.sin() / (t + g).cos()
    }
    pub fn ground(&self, r: f64) -> f64 {
        let (a, t) = (EARTH_KM * 4.0 / 3.0, self.tilt.to_radians());
        a * (r * t.cos()).atan2(a + r * t.sin())
    }
    #[inline]
    pub fn at(&self, x: f64, y: f64) -> Option<usize> {
        let g = ((self.slant(x.hypot(y)) - self.first_km) / self.step_km).round();
        if g < 0.0 || g >= self.ng as f64 { return None; }
        let a = x.atan2(y).to_degrees().rem_euclid(360.0) * self.na as f64 / 360.0;
        Some((a as usize).min(self.na - 1) * self.ng + g as usize)
    }
}
pub struct Cells { pub lat: Vec<f64>, pub lon: Vec<f64>, pub v: Vec<f32> }
impl Polar {
    /// Inside the scan's reach on the ground.
    pub fn covers(&self, x: f64, y: f64) -> bool { x.hypot(y) <= self.ground(self.first_km + (self.ng as f64 - 0.5) * self.step_km) }
}
pub use crate::look::Field;
pub enum Data { Polar(Polar), Cells(Cells) }
pub struct Layer { pub data: Data, pub time: Option<DateTime<Utc>>, pub field: Field, pub title: &'static str }

pub fn stamp(name: &str) -> Option<DateTime<Utc>> {
    let b = name.as_bytes();
    (0..name.len().saturating_sub(18)).find_map(|o| {
        if !b[o].is_ascii_digit() { return None; }
        let s = name.get(o..o + 19)?;
        ["%Y-%m-%d_%H.%M.%S", "%Y-%m-%d_%H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d_%H_%M_%S"].iter().find_map(|f| NaiveDateTime::parse_from_str(s, f).ok()).map(|t| t.and_utc())
    })
}

/// How a packed radar array turns back into numbers: (offset, steps a unit); 0 means nothing there.
fn unpack(f: Field) -> (f64, f64) {
    match f { Field::Echo => (-33.0, 2.5), Field::Velocity => (-100.0, 200.0), Field::DropShape => (-8.0, 16.0), Field::Alike => (0.2, 300.0), Field::RainRate => (-2.0, 20.0), Field::Hail => (0.0, 1.0) }
}
fn polar_key(z: &Npz, tilt: &str, f: Field) -> Option<String> {
    let names: &[&str] = match f { Field::Echo => &["z", "REF"], Field::Velocity => &["v", "VEL"], Field::DropShape => &["zdr", "ZDR"], Field::Alike => &["cc", "RHO"], Field::RainRate => &["kdp", "KDP"], Field::Hail => &[] };
    names.iter().map(|n| format!("{tilt}_{n}")).find(|k| z.has(k))
}
pub fn polar(path: &Path, tilt: &str, field: Field) -> Result<Polar, String> { polar_of(&Npz::open(path)?, path, tilt, field) }
fn polar_of(z: &Npz, path: &Path, tilt: &str, field: Field) -> Result<Polar, String> {
    let key = polar_key(z, tilt, field).ok_or_else(|| format!("{}: no {} at {tilt} degrees; it holds {}", path.display(), field.title(), z.names().join(" ")))?;
    let (loc, a) = (z.get("loc")?, z.get(&key)?);
    if a.shape.len() != 2 || loc.v.len() < 2 { return Err(format!("{}: {key} is not rays by gates", path.display())); }
    let (o, s) = unpack(field);
    let k = f64::from(field.shown());
    let mut v: Vec<f32> = a.v.par_iter().map(|&q| if q == 0.0 { f32::NAN } else { ((q / s + o) * k) as f32 }).collect();
    // quantities that mean something only inside an echo are drawn only there
    if matches!(field, Field::DropShape | Field::Alike | Field::RainRate) || (field == Field::Velocity && !key.ends_with("VEL")) {
        if let Some(q) = polar_key(z, tilt, Field::Echo) {
            let e = z.get(&q)?;
            let least = if field == Field::Velocity { 5.0 } else { 15.0 };
            if e.shape == a.shape { v.par_iter_mut().zip(&e.v).for_each(|(v, &q)| if q == 0.0 || q / 2.5 - 33.0 < least { *v = f32::NAN }); }
        }
    }
    let name = path.file_name().unwrap_or_default().to_string_lossy().to_string();
    let id = name.trim_end_matches(".npz").rsplit('.').next().unwrap_or("").to_string();
    Ok(Polar { lat: loc.v[0], lon: loc.v[1], id, na: a.shape[0], ng: a.shape[1], first_km: 2.125, step_km: 0.25, tilt: tilt.parse().unwrap_or(0.5), v })
}

/// A forecast's own cells of any variable, its numbers as they are.
pub fn cells(path: &Path, name: &str, mesh: &Path) -> Result<Cells, String> {
    let (g, z) = (Npz::open(mesh)?, Npz::open(path)?);
    Ok(Cells { lat: g.get("latCell")?.v, lon: g.get("lonCell")?.v, v: z.get(name)?.v.iter().map(|x| *x as f32).collect() })
}
pub fn load(path: &Path, name: &str, look: &str, tilt: &str, mesh: Option<&Path>, valid: Option<DateTime<Utc>>) -> Result<Layer, String> {
    let field = Field::parse(if look.is_empty() { name } else { look })?;
    let k = f64::from(field.shown());
    if path.extension().is_some_and(|e| e == "npz") {
        let z = Npz::open(path)?;
        let time = stamp(&path.file_name().unwrap_or_default().to_string_lossy()).or(valid);
        if z.has("loc") { return Ok(Layer { data: Data::Polar(polar_of(&z, path, tilt, field)?), time, field, title: field.title() }); }
        let g = mesh.map(Npz::open).transpose()?;
        let g = g.as_ref().unwrap_or(&z);
        let pick = |a: &str, b: &str| if g.has(a) { g.get(a) } else { g.get(b) };
        let (mut lat, mut lon, v) = (pick("lat", "latCell")?.v, pick("lon", "lonCell")?.v, z.get(name)?.v);
        if g.has("latCell") && lat.iter().all(|x| x.abs() < 1.6) { for x in lat.iter_mut().chain(lon.iter_mut()) { *x = x.to_degrees(); } }
        if v.len() != lat.len() || lon.len() != lat.len() { return Err(format!("{}: {name} has {} cells, the mesh {}", path.display(), v.len(), lat.len())); }
        return Ok(Layer { data: Data::Cells(Cells { lat, lon, v: v.iter().map(|x| if x.abs() < 1e4 { (x * k) as f32 } else { f32::NAN }).collect() }), time, field, title: field.title() });
    }
    let e = |m: netcrust::Error| format!("{}: {m}", path.display());
    let f = netcrust::File::open(path).map_err(e)?;
    let var = |n: &[&'static str]| -> Result<&'static str, String> { n.iter().find(|n| f.variable(n).is_some()).copied().ok_or_else(|| format!("{}: no {}", path.display(), n[0])) };
    let all = |n: &str| f.read_f64(n).map_err(e);
    let times: Vec<DateTime<Utc>> = match var(&["time", "valid_time"]) {
        Ok(t) => {
            let u = f.variable(t).and_then(|v| v.attribute("units").and_then(|a| a.as_string().map(|s| s.to_string()))).unwrap_or_default();
            let (unit, from) = u.split_once(" since ").ok_or_else(|| format!("{}: time has no \"since\"", path.display()))?;
            let s = match unit { "seconds" => 1.0, "minutes" => 60.0, "hours" => 3600.0, "days" => 86400.0, _ => return Err(format!("time unit {unit} is not read")) };
            let from = from.trim_end_matches('Z').replace('T', " ");
            let t0 = NaiveDateTime::parse_from_str(&from, "%Y-%m-%d %H:%M:%S").map_err(|e| format!("{from}: {e}"))?.and_utc();
            all(t)?.iter().map(|v| t0 + chrono::Duration::milliseconds((v * s * 1000.0).round() as i64)).collect()
        }
        Err(_) => vec![],
    };
    let at = match valid {
        Some(t) if !times.is_empty() => times.iter().position(|x| *x == t).ok_or_else(|| format!("{}: no {t}; it holds {}", path.display(), times.iter().map(|t| t.format("%FT%TZ").to_string()).collect::<Vec<_>>().join(" ")))?,
        _ => 0,
    };
    let (mut lat, mut lon) = (all(var(&["lat", "latitude", "XLAT"])?)?, all(var(&["lon", "longitude", "XLONG"])?)?);
    let v: Vec<f64> = f.read_array_f64_record_or_all(name, at as u64).map_err(e)?.into_values();
    if lat.len() * lon.len() == v.len() && lat.len() != v.len() {
        let (la, lo) = (lat, lon);
        lat = la.iter().flat_map(|&y| std::iter::repeat_n(y, lo.len())).collect();
        lon = la.iter().flat_map(|_| lo.iter().copied()).collect();
    }
    if lat.len() != v.len() || lon.len() != v.len() { return Err(format!("{}: {name} has {} values, the grid {}", path.display(), v.len(), lat.len())); }
    Ok(Layer { data: Data::Cells(Cells { lat, lon, v: v.iter().map(|x| if x.abs() < 1e4 { (x * k) as f32 } else { f32::NAN }).collect() }), time: times.get(at).copied().or(valid), field, title: field.title() })
}

/// The cell whose middle is nearest: on a hexagon mesh that is the hexagon itself, on a grid its square.
pub struct Near { x0: f64, y0: f64, s: f64, nx: usize, ny: usize, start: Vec<u32>, item: Vec<(f32, f32, u32)>, reach: f64 }
impl Near {
    pub fn new(c: &Cells, p: &Proj, b: [f64; 4]) -> Option<Self> {
        let q: Vec<(f32, f32, u32)> = (0..c.lat.len()).into_par_iter().filter_map(|i| {
            if !c.lat[i].is_finite() || !c.lon[i].is_finite() || (c.lat[i] - p.lat0).abs() > 40.0 { return None; }
            let (x, y) = p.fwd(c.lat[i], c.lon[i]);
            (x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3]).then_some((x as f32, y as f32, i as u32))
        }).collect();
        if q.len() < 3 { return None; }
        let s = (((b[2] - b[0]) * (b[3] - b[1])) / q.len() as f64).sqrt().max(0.02) * 1.2;
        let (nx, ny) = (((b[2] - b[0]) / s) as usize + 1, ((b[3] - b[1]) / s) as usize + 1);
        let key = |x: f32, y: f32| ((f64::from(y) - b[1]) / s) as usize * nx + ((f64::from(x) - b[0]) / s) as usize;
        let mut start = vec![0u32; nx * ny + 1];
        for c in &q { start[key(c.0, c.1) + 1] += 1; }
        for k in 0..nx * ny { start[k + 1] += start[k]; }
        let mut fill = start.clone(); let mut item = vec![(0.0, 0.0, 0); q.len()];
        for c in q { let k = key(c.0, c.1); item[fill[k] as usize] = c; fill[k] += 1; }
        let mut n = Self { x0: b[0], y0: b[1], s, nx, ny, start, item, reach: f64::MAX };
        // the reach of a cell: 0.8 of the widest usual distance to a neighbour, so that the region ends where its cells end
        let mut d: Vec<f64> = n.item.iter().step_by((n.item.len() / 400).max(1)).filter_map(|c| n.find(f64::from(c.0), f64::from(c.1), Some(c.2)).map(|r| r.1)).collect();
        d.sort_by(f64::total_cmp);
        n.reach = d.get(d.len() * 95 / 100).copied().unwrap_or(s) * 0.8;
        Some(n)
    }
    fn find(&self, x: f64, y: f64, not: Option<u32>) -> Option<(u32, f64)> {
        let (i, j) = (((x - self.x0) / self.s).floor() as i64, ((y - self.y0) / self.s).floor() as i64);
        let mut best = (u32::MAX, f64::MAX);
        for r in 0..6i64 {
            if best.1 <= ((r - 1).max(0) as f64 * self.s).powi(2) && r > 1 { break; }
            if r > 0 && self.reach < (r - 1) as f64 * self.s { break; }
            for b in j - r..=j + r { for a in i - r..=i + r {
                if (b - j).abs().max((a - i).abs()) != r || a < 0 || b < 0 || a >= self.nx as i64 || b >= self.ny as i64 { continue; }
                let k = b as usize * self.nx + a as usize;
                for c in &self.item[self.start[k] as usize..self.start[k + 1] as usize] {
                    let d = (f64::from(c.0) - x).powi(2) + (f64::from(c.1) - y).powi(2);
                    if d < best.1 && Some(c.2) != not { best = (c.2, d); }
                }
            } }
        }
        (best.0 != u32::MAX).then_some((best.0, best.1.sqrt()))
    }
    #[inline]
    pub fn at(&self, x: f64, y: f64) -> Option<usize> { self.find(x, y, None).filter(|r| r.1 <= self.reach).map(|r| r.0 as usize) }
}

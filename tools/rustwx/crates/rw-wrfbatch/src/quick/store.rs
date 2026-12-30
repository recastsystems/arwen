//! A Zarr v3 store of five-minute maps, read where it lies: FIELD/zarr.json and FIELD/c/HOUR/0/0, twelve times in each
//! object. The arrays are uint8 or uint16 codes in pieces packed with Blosc 1 (zstd, sorted by bytes), a list of the pieces
//! with its sum at the end of the object. Plain Rust throughout: no C library.
use super::frame::{Cannot, Net, Plane, Source, changed, never, not_yet};
use super::keep::mix;
use super::table::{NetRow, Table};
use rayon::prelude::*;
use rustwx_core::GridProjection;
use serde_json::Value;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

/// The seconds of one step, and the steps of one object.
pub const STEP: i64 = 300;
const STEPS: i64 = 12;

/// The sum at the end of the list, Castagnoli's.
pub fn crc32c(b: &[u8]) -> u32 {
    !b.iter().fold(!0u32, |mut c, x| { c ^= u32::from(*x); for _ in 0..8 { c = c >> 1 ^ (0x82F6_3B78 & (c & 1).wrapping_neg()) } c })
}

/// A piece as Blosc 1 packs it: a head of 16 bytes, the place of every block, blocks of one stream or one a byte of the
/// number, the bytes sorted by their rank.
pub fn blosc(b: &[u8], want: usize) -> Result<Vec<u8>, String> {
    let word = |i: usize| b.get(i..i + 4).map(|x| u32::from_le_bytes(x.try_into().unwrap()) as usize).ok_or("a piece ends too early");
    if b.len() < 16 { return Err("a piece without a head".into()) }
    let (flags, wide, n, block) = (b[2], usize::from(b[3]).max(1), word(4)?, word(8)?);
    if n != want { return Err(format!("a piece of {n} bytes where {want} belong")) }
    if flags & 2 != 0 { return b.get(16..16 + n).map(<[u8]>::to_vec).ok_or_else(|| "a piece ends too early".into()) }
    if n == 0 { return Ok(Vec::new()) }
    if flags >> 5 != 4 || flags & 4 != 0 || block == 0 { return Err("a piece must be packed with zstd, sorted by bytes".into()) }
    let mut out = vec![0u8; n];
    for (k, out) in out.chunks_mut(block).enumerate() {
        let size = out.len();
        let parts = if flags & 16 == 0 && wide <= 16 && block / wide >= 128 && size == block { wide } else { 1 };
        let each = size / parts;
        let mut at = word(16 + 4 * k)?;
        let mut raw = Vec::with_capacity(size);
        for _ in 0..parts {
            let c = word(at)?;
            let x = b.get(at + 4..at + 4 + c).ok_or("a piece ends too early")?;
            at += 4 + c;
            if c == each { raw.extend_from_slice(x) } else { raw.extend(rw_zstd::decompress(x, each, 27).map_err(|e| e.to_string())?) }
        }
        if raw.len() != size { return Err("a piece unpacks to another size".into()) }
        if flags & 1 != 0 && wide == 2 {
            let m = size / 2;
            let (lo, hi) = (&raw[..m], &raw[m..2 * m]);
            for ((o, l), h) in out.chunks_exact_mut(2).zip(lo).zip(hi) { o[0] = *l; o[1] = *h }
            out[2 * m..].copy_from_slice(&raw[2 * m..]);
        } else if flags & 1 != 0 && wide > 1 {
            let m = size / wide;
            for w in 0..wide { for i in 0..m { out[i * wide + w] = raw[w * m + i] } }
            out[m * wide..].copy_from_slice(&raw[m * wide..]);
        } else {
            out.copy_from_slice(&raw)
        }
    }
    Ok(out)
}

/// What an array's zarr.json says.
struct Array { dir: PathBuf, shape: [usize; 3], shard: [usize; 3], piece: [usize; 3], wide: usize, none: u16, scale: f64, add: f64, unit: String, first: Option<[f64; 3]> }
impl Array {
    fn open(dir: &Path) -> Result<Self, String> {
        let bad = |w: &str| format!("{}/zarr.json: {w}", dir.display());
        let v: Value = serde_json::from_slice(&std::fs::read(dir.join("zarr.json")).map_err(|e| bad(&e.to_string()))?).map_err(|e| bad(&e.to_string()))?;
        let three = |v: &Value| -> Option<[usize; 3]> { let l: Vec<usize> = v.as_array()?.iter().filter_map(|x| x.as_u64().map(|x| x as usize)).collect(); l.try_into().ok().filter(|l: &[usize; 3]| !l.contains(&0)) };
        let k = &v["codecs"][0]["configuration"];
        let wide = match v["data_type"].as_str() { Some("uint8") => 1, Some("uint16") => 2, _ => return Err(bad("numbers must be uint8 or uint16")) };
        let (Some(shape), Some(shard), Some(piece)) = (three(&v["shape"]), three(&v["chunk_grid"]["configuration"]["chunk_shape"]), three(&k["chunk_shape"])) else { return Err(bad("three sizes belong here: time, rows, columns")) };
        if shard[0] != STEPS as usize || shard[1] < shape[1] || shard[2] < shape[2] || shard.iter().zip(&piece).any(|(s, p)| s % p != 0) { return Err(bad("an object must hold twelve times of the whole net")) }
        let a = &v["attributes"];
        let g = |x: &str, y: &str| a[x][y].as_f64();
        let first = match (g("lat", "first"), g("lon", "first"), g("lat", "step")) { (Some(la), Some(lo), Some(d)) => Some([la, lo, d]), _ => None };
        Ok(Self { dir: dir.into(), shape, shard, piece, wide, none: v["fill_value"].as_u64().unwrap_or(0) as u16, scale: a["scale_factor"].as_f64().unwrap_or(1.0), add: a["add_offset"].as_f64().unwrap_or(0.0), unit: a["units"].as_str().unwrap_or("").into(), first })
    }
    fn object(&self, hour: i64) -> PathBuf { self.dir.join(format!("c/{hour}/0/0")) }
    /// The codes of the twelve times of an hour, time by time, without the margin the pieces are filled up with.
    fn hour(&self, hour: i64) -> Result<Vec<u16>, String> {
        let p = self.object(hour);
        let e = |x: String| format!("{}: {x}", p.display());
        let b = std::fs::read(&p).map_err(|x| e(x.to_string()))?;
        let across = [self.shard[0] / self.piece[0], self.shard[1] / self.piece[1], self.shard[2] / self.piece[2]];
        let count = across[0] * across[1] * across[2];
        let list = b.len().checked_sub(16 * count + 4).map(|n| &b[n..]).ok_or_else(|| e("shorter than its list of pieces".into()))?;
        if crc32c(&list[..16 * count]) != u32::from_le_bytes(list[16 * count..].try_into().unwrap()) { return Err(e("the list of its pieces is damaged".into())) }
        let [_, ny, nx] = self.shape;
        let [pt, py, px] = self.piece;
        let cells = pt * py * px;
        // a band of rows of one stack of times at a time: its pieces are unpacked side by side and written into rows no one else has
        let mut out = vec![0u16; STEPS as usize * ny * nx];
        let mut bands: Vec<(usize, usize, Vec<&mut [u16]>)> = Vec::new();
        for (t, m) in out.chunks_mut(ny * nx).enumerate() {
            for (j, rows) in m.chunks_mut(py * nx).enumerate() {
                let (a, k) = (t / pt, j);
                match bands.iter_mut().find(|q| q.0 == a && q.1 == k) { Some(q) => q.2.push(rows), None => bands.push((a, k, vec![rows])) }
            }
        }
        bands.into_par_iter().try_for_each(|(a, j, mut rows)| -> Result<(), String> {
            let pieces: Vec<Option<Vec<u8>>> = (0..nx.div_ceil(px)).into_par_iter().map(|i| {
                let at = 16 * ((a * across[1] + j) * across[2] + i);
                let num = |q: usize| u64::from_le_bytes(list[q..q + 8].try_into().unwrap());
                let (from, n) = (num(at), num(at + 8));
                if from == u64::MAX { return Ok(None) }
                let x = usize::try_from(from).ok().zip(usize::try_from(n).ok()).and_then(|(f, n)| b.get(f..f.checked_add(n)?)).ok_or("a piece lies outside its file")?;
                blosc(x, cells * self.wide).map(Some)
            }).collect::<Result<_, String>>().map_err(e)?;
            for (k, m) in rows.iter_mut().enumerate() {
                for (y, row) in m.chunks_mut(nx).enumerate() {
                    for (i, row) in row.chunks_mut(px).enumerate() {
                        let from = (k * py + y) * px;
                        match &pieces[i] {
                            None => row.fill(self.none),
                            Some(p) if self.wide == 1 => for (o, c) in row.iter_mut().zip(&p[from..]) { *o = u16::from(*c) },
                            Some(p) => for (o, c) in row.iter_mut().zip(p[2 * from..].chunks_exact(2)) { *o = u16::from_le_bytes([c[0], c[1]]) },
                        }
                    }
                }
            }
            Ok(())
        })?;
        Ok(out)
    }
}

struct Hour { codes: Vec<u16>, to: Vec<f32>, cells: usize }
type Held = Arc<OnceLock<Result<Arc<Hour>, String>>>;

/// The store with one of its nets.
pub struct Store { root: PathBuf, ending: String, start: i64, label: String, net: Net, names: Vec<String>, arrays: RwLock<HashMap<String, Arc<Array>>>, held: Mutex<HashMap<(String, i64), Held>> }

/// The folder with the arrays: the one that is named, or `subh.zarr` in it.
pub fn is_store(p: &Path) -> Option<PathBuf> { [p.to_path_buf(), p.join("subh.zarr")].into_iter().find(|p| p.join("zarr.json").is_file()) }

impl Store {
    /// `start` is the first second of the run; without it, the name of a folder above says it (2026122900).
    pub fn open(root: &Path, table: &Table, row: &NetRow, start: Option<i64>, label: Option<&str>) -> Result<Self, Cannot> {
        let full = std::fs::canonicalize(root).map_err(|e| not_yet(format!("{}: {e}", root.display())))?;
        let start = start.or_else(|| full.ancestors().filter_map(|a| a.file_name()?.to_str()).find_map(run_start)).ok_or_else(|| never("the store does not say when its run starts; give --start YYYYMMDDHH".into()))?;
        let names: Vec<String> = names(table).iter().flat_map(|n| ["", "_2"].map(|c| format!("{n}{}{c}", row.ending))).collect();
        let mut arrays = HashMap::new();
        // an array that cannot be read is left out, and looked at again with the ones that come later
        let mut why = "none of the quick fields is here".to_owned();
        for n in names.iter().filter(|n| full.join(n).join("zarr.json").is_file()) { match Array::open(&full.join(n)) { Ok(a) => { arrays.insert(n.clone(), Arc::new(a)); } Err(e) => why = e } }
        let own = arrays.iter().filter(|(n, _)| !n.ends_with("_2")).min_by_key(|a| a.0.clone()).map(|a| a.1.clone()).ok_or_else(|| not_yet(format!("{}: {why}", full.display())))?;
        let net = lay(row, &own).map_err(never)?;
        Ok(Self { root: full, ending: row.ending.clone(), start, label: label.unwrap_or("WOOF-West").into(), net, names, arrays: RwLock::new(arrays), held: Mutex::default() })
    }
    /// The array that has a field in an hour: the full one, else the one with cells of two by two.
    fn array(&self, name: &str, hour: i64) -> Option<(String, Arc<Array>)> {
        let all = self.arrays.read().unwrap();
        ["", "_2"].iter().map(|c| format!("{name}{}{c}", self.ending)).find_map(|n| { let a = all.get(&n)?; a.object(hour).is_file().then(|| (n, a.clone())) })
    }
    fn split(at: i64) -> (i64, usize) { let k = (at - STEP) / STEP; (k.div_euclid(STEPS), k.rem_euclid(STEPS) as usize) }
    fn hour(&self, name: &str, hour: i64) -> Result<Option<(Arc<Hour>, bool)>, String> {
        let Some((n, a)) = self.array(name, hour) else { return Ok(None) };
        let slot = self.held.lock().unwrap().entry((n.clone(), hour)).or_default().clone();
        let h = slot.get_or_init(|| {
            let codes = a.hour(hour)?;
            let top = if a.wide == 1 { 255u32 } else { 65_535 };
            let to = (0..=top).map(|c| if c == u32::from(a.none) { f32::NAN } else { (f64::from(c) * a.scale + a.add) as f32 }).collect();
            Ok(Arc::new(Hour { codes, to, cells: a.shape[1] * a.shape[2] }))
        }).clone()?;
        Ok(Some((h, n.ends_with("_2"))))
    }
}
/// Every variable name the table takes from a file.
fn names(t: &Table) -> std::collections::BTreeSet<String> {
    t.fields.iter().flat_map(|f| &f.from).chain(t.quantities.values().flatten()).flat_map(|r| r.take.iter().chain(&r.speed).chain(&r.with)).cloned().collect()
}
/// 2026122900 as seconds since 1970.
pub fn run_start(s: &str) -> Option<i64> {
    let s = s.get(..10).filter(|_| s.len() == 10 || !s.as_bytes()[10].is_ascii_digit())?;
    if !s.bytes().all(|b| b.is_ascii_digit()) { return None }
    let n = |a: usize, b: usize| s[a..b].parse::<u32>().ok();
    Some(chrono::NaiveDate::from_ymd_opt(n(0, 4)? as i32, n(4, 6)?, n(6, 8)?)?.and_hms_opt(n(8, 10)?, 0, 0)?.and_utc().timestamp())
}
fn lay(row: &NetRow, a: &Array) -> Result<Net, String> {
    let [la, lo, d] = a.first.unwrap_or([row.lat, row.lon, row.step]);
    if d <= 0.0 { return Err("the net has no step".into()) }
    let (ny, nx) = (a.shape[1], a.shape[2]);
    let wrap = |v: f64| if v > 180.0 { v - 360.0 } else { v };
    let mut lat = Vec::with_capacity(ny * nx);
    let mut lon = Vec::with_capacity(ny * nx);
    let row_lon: Vec<f32> = (0..nx).map(|i| wrap(lo + d * i as f64) as f32).collect();
    for j in 0..ny { lat.extend(std::iter::repeat_n((la + d * j as f64) as f32, nx)); lon.extend_from_slice(&row_lon) }
    let projection = match row.map.as_str() {
        "mercator" => Some(GridProjection::Mercator { latitude_of_true_scale_deg: 0.0, central_meridian_deg: wrap(lo + d * (nx as f64 - 1.0) / 2.0) }),
        "" => None,
        other => return Err(format!("a net is drawn as mercator or not said, not \"{other}\"")),
    };
    Ok(Net { ny, nx, lat, lon, projection, name: row.name.clone(), clock: row.clock.clone() })
}

impl Source for Store {
    fn net(&self) -> &Net { &self.net }
    fn start(&self) -> i64 { self.start }
    fn label(&self) -> String { self.label.clone() }
    fn run(&self) -> String { format!("{} {}", self.root.display(), self.start) }
    fn times(&self) -> Vec<i64> {
        // an array may come later than the first ones
        for n in &self.names {
            if !self.arrays.read().unwrap().contains_key(n) && self.root.join(n).join("zarr.json").is_file() {
                if let Ok(a) = Array::open(&self.root.join(n)) { self.arrays.write().unwrap().insert(n.clone(), Arc::new(a)); }
            }
        }
        let mut hours: Vec<i64> = self.arrays.read().unwrap().values().flat_map(|a| std::fs::read_dir(a.dir.join("c")).into_iter().flatten().flatten().filter_map(|e| e.file_name().to_str()?.parse::<i64>().ok()).filter(|h| a.object(*h).is_file()).collect::<Vec<_>>()).collect();
        hours.sort_unstable();
        hours.dedup();
        hours.into_iter().flat_map(|h| (1..=STEPS).map(move |k| (h * STEPS + k) * STEP)).collect()
    }
    fn before(&self, at: i64) -> Option<i64> { Some(at - STEP) }
    fn batch(&self, at: i64) -> i64 { Self::split(at).0 }
    fn has(&self, at: i64, name: &str) -> bool { self.array(name, Self::split(at).0).is_some() }
    fn stamp(&self, at: i64, name: &str) -> u64 {
        let hour = Self::split(at).0;
        let Some((n, a)) = self.array(name, hour) else { return 0 };
        std::fs::metadata(a.object(hour)).map_or(0, |m| mix(mix(mix(1, n.as_bytes()), &m.len().to_le_bytes()), &changed(&m).to_le_bytes()))
    }
    fn read(&self, at: i64, name: &str) -> Result<Option<Plane>, String> {
        let (hour, k) = Self::split(at);
        let Some((h, coarse)) = self.hour(name, hour)? else { return Ok(None) };
        let codes = &h.codes[k * h.cells..][..h.cells];
        let unit = self.array(name, hour).map(|a| a.1.unit.clone()).unwrap_or_default();
        let (ny, nx) = (self.net.ny, self.net.nx);
        if !coarse { return Ok(Some(Plane { v: codes.iter().map(|c| h.to[usize::from(*c)]).collect(), unit, coarse })) }
        // a cell of two by two stands for its four cells, value for value
        let (cy, cx) = (ny.div_ceil(2), nx.div_ceil(2));
        if h.cells != cy * cx { return Err(format!("{name}{}_2 is not the net with cells of two by two", self.ending)) }
        let mut v = Vec::with_capacity(ny * nx);
        for y in 0..ny { let r = &codes[y / 2 * cx..][..cx]; v.extend((0..nx).map(|x| h.to[usize::from(r[x / 2])])) }
        Ok(Some(Plane { v, unit, coarse }))
    }
    fn warm(&self, at: i64, names: &[String]) { names.par_iter().for_each(|n| { let _ = self.hour(n, Self::split(at).0); }) }
    fn done(&self, at: i64) { let hour = Self::split(at).0; self.held.lock().unwrap().retain(|k, _| k.1 > hour) }
    fn whole(&self, at: i64) -> bool {
        // what the run offers at all is there for this hour; a field that has never come does not hold the others up
        let hour = Self::split(at).0;
        let all = self.arrays.read().unwrap();
        let mut names: Vec<&str> = all.iter().filter(|(_, a)| std::fs::read_dir(a.dir.join("c")).is_ok_and(|mut d| d.next().is_some())).map(|(n, _)| n.strip_suffix("_2").unwrap_or(n)).map(|n| n.strip_suffix(self.ending.as_str()).unwrap_or(n)).collect();
        names.sort_unstable();
        names.dedup();
        names.iter().all(|n| ["", "_2"].iter().any(|c| all.get(&format!("{n}{}{c}", self.ending)).is_some_and(|a| a.object(hour).is_file())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_piece_that_was_only_sorted_comes_back() {
        // two streams of 256 bytes, stored as they are: the low bytes, then the high ones
        let values: Vec<u16> = (0..256u16).map(|v| v * 3).collect();
        let mut b = vec![2, 1, 1 | 4 << 5, 2];
        for w in [512u32, 512, 0] { b.extend(w.to_le_bytes()) }
        b.extend(20u32.to_le_bytes());
        for k in 0..2 { b.extend(256u32.to_le_bytes()); b.extend(values.iter().map(|v| v.to_le_bytes()[k])) }
        let out = blosc(&b, 512).unwrap();
        assert_eq!(out.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect::<Vec<_>>(), values);
        assert!(blosc(&b, 510).is_err() && blosc(&b[..300], 512).is_err());
    }
    #[test]
    fn the_sum_is_castagnolis() { assert_eq!(crc32c(b"123456789"), 0xE306_9283) }
    #[test]
    fn minutes_fall_into_hours() {
        let split = |m: i64| Store::split(60 * m);
        assert_eq!(split(5), (0, 0));
        assert_eq!(split(60), (0, 11));
        assert_eq!(split(65), (1, 0));
        assert_eq!(split(2040), (33, 11));
    }
    #[test]
    fn a_run_is_named_by_its_start() {
        assert_eq!(run_start("1970010201"), Some(25 * 3600));
        assert_eq!(run_start("2026122900-first"), run_start("2026122900"));
        assert_eq!(run_start("20261229001"), None);
        assert_eq!(run_start("subh.zarr"), None);
    }
}

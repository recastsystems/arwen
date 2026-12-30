//! What is kept from time to time: the running sums in one small file, and the list of the finished maps.
use super::store::crc32c;
use rayon::prelude::*;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

/// Puts a whole file in place at once: a reader finds the old one or the new one, never a part.
pub fn put(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let e = |x: std::io::Error| format!("{}: {x}", path.display());
    let part = path.with_file_name(format!(".{}.{}.part", path.file_name().and_then(|n| n.to_str()).unwrap_or("file"), std::process::id()));
    if let Some(d) = path.parent().filter(|d| !d.as_os_str().is_empty()) { std::fs::create_dir_all(d).map_err(e)? }
    std::fs::write(&part, bytes).and_then(|()| std::fs::rename(&part, path)).map_err(|x| { let _ = std::fs::remove_file(&part); e(x) })
}

/// Goes on with a running number of these bytes (Fowler, Noll and Vo's, 64 bits).
pub fn mix(mark: u64, bytes: &[u8]) -> u64 { bytes.iter().fold(mark ^ 0xcbf2_9ce4_8422_2325, |h, b| (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3)) }

/// A sum since the start of the run, up to and with a time. A cell that never had a value stays without one. `steps` are the
/// times in it, each with the mark of what it was read from.
#[derive(Clone)]
pub struct Sum { pub at: i64, pub values: Arc<Vec<f32>>, pub steps: Vec<(i64, u64)> }

/// The sums of one run on one net.
#[derive(Default)]
pub struct Sums(pub BTreeMap<String, Sum>);
const MARK: &[u8; 4] = b"RWQ2";
fn stamp(b: &[u8]) -> u32 { b.par_chunks(1 << 18).map(crc32c).collect::<Vec<_>>().into_iter().fold(0u32, |a, c| a.rotate_left(1) ^ c) }
impl Sums {
    /// The sums of the file, or none: where the file is not there, belongs to another run or is damaged, they are made
    /// again from the start.
    pub fn read(path: &Path, run: &str, cells: usize) -> (Self, Option<String>) {
        let Ok(b) = std::fs::read(path) else { return (Self::default(), None) };
        match Self::parse(&b, run, cells) { Ok(s) => (s, None), Err(e) => (Self::default(), Some(format!("{}: {e}; the sums are made again from the start", path.display()))) }
    }
    fn parse(b: &[u8], run: &str, cells: usize) -> Result<Self, String> {
        let end = b.len().checked_sub(4).filter(|n| *n >= 8 && &b[..4] == MARK).ok_or("no state file")?;
        if stamp(&b[..end]) != u32::from_le_bytes(b[end..].try_into().unwrap()) { return Err("damaged".into()) }
        let n = u32::from_le_bytes(b[4..8].try_into().unwrap()) as usize;
        let head: Value = serde_json::from_slice(b.get(8..8 + n).ok_or("damaged")?).map_err(|e| e.to_string())?;
        if head["run"] != run { return Err("the sums of another run".into()) }
        let mut out = BTreeMap::new();
        for (k, p) in head["sums"].as_array().ok_or("damaged")?.iter().enumerate() {
            let v = b[8 + n..end].get(4 * cells * k..4 * cells * (k + 1)).ok_or("the sums of another net")?;
            let steps = p["steps"].as_array().ok_or("damaged")?.iter().map(|s| Some((s[0].as_i64()?, s[1].as_u64()?))).collect::<Option<_>>().ok_or("damaged")?;
            let values = Arc::new(v.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect());
            out.insert(p["of"].as_str().ok_or("damaged")?.to_owned(), Sum { at: p["at"].as_i64().ok_or("damaged")?, values, steps });
        }
        Ok(Self(out))
    }
    pub fn write(&self, path: &Path, run: &str) -> Result<(), String> {
        let head = json!({ "run": run, "sums": self.0.iter().map(|(n, s)| json!({ "of": n, "at": s.at, "steps": s.steps })).collect::<Vec<_>>() }).to_string();
        let mut b = Vec::with_capacity(12 + head.len() + self.0.values().map(|s| 4 * s.values.len()).sum::<usize>());
        b.extend(MARK);
        b.extend((head.len() as u32).to_le_bytes());
        b.extend(head.as_bytes());
        for s in self.0.values() { for v in s.values.iter() { b.extend(v.to_le_bytes()) } }
        b.extend(stamp(&b).to_le_bytes());
        put(path, &b)
    }
}

/// index.json: the fields with their titles, units and colours once, then every time with its maps. Times are seconds here
/// and minutes in the file.
pub struct Index { path: std::path::PathBuf, head: Value, times: BTreeMap<i64, Value> }
impl Index {
    /// Goes on with the list that lies there, if it is of the same run. Its other fields stay in it, in the order `order`.
    pub fn open(path: &Path, mut head: Value, order: &[&str]) -> Self {
        let old: Value = std::fs::read(path).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(Value::Null);
        let mut times = BTreeMap::new();
        if old["run"] == head["run"] && old["net"] == head["net"] {
            times = old["times"].as_array().into_iter().flatten().filter_map(|t| Some(((t["minute"].as_f64()? * 60.0).round() as i64, t.clone()))).collect();
            if let Some(l) = head["fields"].as_array_mut() {
                for f in old["fields"].as_array().into_iter().flatten() { if !l.iter().any(|n| n["name"] == f["name"]) { l.push(f.clone()) } }
                l.sort_by_key(|f| order.iter().position(|n| f["name"] == **n).unwrap_or(order.len()));
            }
        }
        Self { path: path.into(), head, times }
    }
    pub fn has(&self, at: i64) -> bool { self.times.contains_key(&at) }
    pub fn entry(&self, at: i64) -> Option<Value> { self.times.get(&at).cloned() }
    /// The mark of what the map of a field was drawn from; `None` where there is no map.
    pub fn drawn(&self, at: i64, field: &str) -> Option<&str> { self.times.get(&at)?["maps"].get(field).map(|m| m["source"].as_str().unwrap_or("")) }
    /// Why a field was left out.
    pub fn missing(&self, at: i64, field: &str) -> Option<&str> { self.times.get(&at)?["missing"].get(field)?.as_str() }
    /// The time that has `n` times from it to the last one.
    pub fn newest(&self, n: usize) -> i64 { self.times.keys().rev().take(n).last().copied().unwrap_or(i64::MIN) }
    pub fn add(&mut self, at: i64, entry: Value) { self.times.insert(at, entry); }
    pub fn write(&self) -> Result<(), String> {
        let mut v = self.head.clone();
        v["times"] = Value::Array(self.times.values().cloned().collect());
        put(&self.path, v.to_string().as_bytes())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sums_come_back_to_the_bit_and_a_strange_file_is_refused() {
        let dir = std::env::temp_dir().join(format!("rw-quick-{}", std::process::id()));
        let p = dir.join("sums.bin");
        let v = vec![0.1f32, f32::NAN, 3.25e-7, 88.0];
        Sums(BTreeMap::from([("water".to_owned(), Sum { at: 3900, values: Arc::new(v.clone()), steps: vec![(300, 7), (3900, u64::MAX)] })])).write(&p, "run a").unwrap();
        let (s, why) = Sums::read(&p, "run a", 4);
        assert!(why.is_none());
        assert_eq!((s.0["water"].at, &s.0["water"].steps[..]), (3900, &[(300, 7), (3900, u64::MAX)][..]));
        assert_eq!(s.0["water"].values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), v.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        for (run, cells) in [("run b", 4), ("run a", 9)] { let (s, why) = Sums::read(&p, run, cells); assert!(s.0.is_empty() && why.is_some()) }
        let mut b = std::fs::read(&p).unwrap();
        let n = b.len();
        b[n - 9] ^= 1;
        std::fs::write(&p, &b).unwrap();
        assert!(Sums::read(&p, "run a", 4).1.unwrap().contains("damaged"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
    #[test]
    fn the_list_keeps_the_fields_of_an_earlier_call() {
        let dir = std::env::temp_dir().join(format!("rw-quick-index-{}", std::process::id()));
        let p = dir.join("index.json");
        let head = |run: &str, f: &str| json!({ "run": run, "net": "", "fields": [{ "name": f }] });
        let mut i = Index::open(&p, head("a", "gust"), &["radar", "gust"]);
        i.add(90, json!({ "minute": 1.5, "maps": { "gust": { "source": "07" } }, "missing": { "radar": "needs refc" } }));
        i.write().unwrap();
        let i = Index::open(&p, head("a", "radar"), &["radar", "gust"]);
        assert_eq!(i.head["fields"], json!([{ "name": "radar" }, { "name": "gust" }]));
        assert_eq!((i.drawn(90, "gust"), i.drawn(90, "radar"), i.missing(90, "radar"), i.newest(5)), (Some("07"), None, Some("needs refc"), 90));
        assert!(!Index::open(&p, head("b", "radar"), &[]).has(90));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

//! Where the fields of a time come from: one trait for every kind of file, and the ordinary history files of a WRF run.
use crate::wrf_process;
use rustwx_core::{GridProjection, GridShape, LatLonGrid};
use std::collections::{BTreeMap, HashMap};
use super::keep::mix;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use wrf_core::WrfFile;

/// The cells all fields of a run lie on, rows from the south.
pub struct Net { pub ny: usize, pub nx: usize, pub lat: Vec<f32>, pub lon: Vec<f32>, pub projection: Option<GridProjection>, pub name: String, pub clock: String }

/// One field at one time, in the unit of the file. `coarse`: its cells stand for two by two of the net.
pub struct Plane { pub v: Vec<f32>, pub unit: String, pub coarse: bool }

/// Why a run cannot be opened, and whether waiting may help: a run that has not begun yet, against a wrong word.
pub struct Cannot { pub why: String, pub wait: bool }
pub fn never(why: String) -> Cannot { Cannot { why, wait: false } }
pub fn not_yet(why: String) -> Cannot { Cannot { why, wait: true } }

/// A run as a row of times. A time is given in seconds since the start of the run.
pub trait Source: Send + Sync {
    fn net(&self) -> &Net;
    /// The start, seconds since 1970.
    fn start(&self) -> i64;
    fn label(&self) -> String;
    /// What tells this run from another one, for the state file.
    fn run(&self) -> String;
    /// The times that can be read now.
    fn times(&self) -> Vec<i64>;
    /// The times of these files, where the input is files and no folder.
    fn of_files(&self, _files: &[PathBuf]) -> Option<Vec<i64>> { None }
    /// The time before this one: a step amount covers what lies between.
    fn before(&self, at: i64) -> Option<i64>;
    /// Times with the same number are read together.
    fn batch(&self, at: i64) -> i64;
    fn has(&self, at: i64, name: &str) -> bool;
    /// A number that changes when what the file holds of this field at this time was written anew. It says nothing of the
    /// numbers in it.
    fn stamp(&self, at: i64, name: &str) -> u64;
    fn read(&self, at: i64, name: &str) -> Result<Option<Plane>, String>;
    /// Reads these fields now, side by side, for the calls of `read` that follow; one that cannot be read says so there.
    fn warm(&self, _at: i64, _names: &[String]) {}
    /// Nothing up to this time is asked for again.
    fn done(&self, _at: i64) {}
    /// The whole time has come, not only some of its fields.
    fn whole(&self, _at: i64) -> bool { true }
    /// The largest value of every column.
    fn column_most(&self, _at: i64, _name: &str) -> Result<Option<Plane>, String> { Ok(None) }
    /// The calculations that need the whole air above the ground, or the file's own bookkeeping.
    fn calc(&self, _at: i64, what: &str) -> Result<Vec<f32>, String> { Err(format!("{what} needs a history file")) }
    /// The two wind parts at 10 m, to the east and to the north.
    fn wind(&self, at: i64, names: &[String]) -> Result<Option<[Vec<f32>; 2]>, String> {
        let of = |k: char| -> Result<Option<Plane>, String> { match names.iter().find(|n| n.to_lowercase().starts_with(k) && self.has(at, n)) { Some(n) => self.read(at, n), None => Ok(None) } };
        Ok(of('u')?.zip(of('v')?).map(|(u, v)| [u.v, v.v]))
    }
}

/// The history files of one domain of a run, in one folder: wrfout_d02_2024-05-21_18_05_00 and those beside it.
pub struct History {
    net: Net, start: i64, label: String, folder: PathBuf, stem: String,
    /// Every time: its file, its place in it and how many times the file holds.
    files: Mutex<BTreeMap<i64, (PathBuf, usize, usize)>>,
    /// The length and the time of change of every file, as it was last looked at.
    seen: Mutex<BTreeMap<PathBuf, (u64, u128)>>,
    open: Mutex<BTreeMap<i64, Arc<WrfFile>>>,
    vars: Mutex<HashMap<PathBuf, HashMap<String, bool>>>,
    marks: Mutex<HashMap<(PathBuf, usize), u64>>,
}

/// "wrfout_d02_" of a history file's name: what the files of one domain begin with.
fn stem(p: &Path) -> Option<String> {
    let n = p.file_name()?.to_str()?;
    let at = n.char_indices().find(|(i, c)| c.is_ascii_digit() && n.get(i + 4..i + 5) == Some("-") && n.get(i + 7..i + 8) == Some("-"))?.0;
    Some(n[..at].to_owned())
}
fn told(p: &Path) -> impl Fn(String) -> String + '_ { move |e| format!("{}: {e}", p.display()) }
fn open(p: &Path) -> Result<WrfFile, String> { wrf_process::isolate_panics("the file", || WrfFile::open(p).map_err(|e| e.to_string())).map_err(told(p)) }
fn times(f: &WrfFile, p: &Path) -> Result<(i64, Vec<i64>), String> {
    let t = crate::local_import::wrf_source_times(f, p)?;
    let start = t.reference_unix.ok_or_else(|| format!("{} does not say when its run started", p.display()))?;
    Ok((start, t.records.iter().map(|r| r.valid_unix - start).collect()))
}

/// The time of the last change, in nanoseconds.
pub fn changed(m: &std::fs::Metadata) -> u128 { m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_nanos()) }

impl History {
    /// `at` is a history file, or a folder of them (`domain` 2 then asks for the files of d02).
    pub fn open(at: &Path, domain: Option<u32>, label: Option<&str>) -> Result<Self, Cannot> {
        let (folder, one) = if at.is_dir() { (at.to_path_buf(), None) } else { (at.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new(".")).to_path_buf(), Some(at.to_path_buf())) };
        let folder = std::fs::canonicalize(&folder).map_err(|e| not_yet(format!("{}: {e}", folder.display())))?;
        let first = match one {
            Some(p) => p,
            None => {
                let want = domain.map(|d| format!("_d{d:02}_"));
                let mut l: Vec<PathBuf> = std::fs::read_dir(&folder).map_err(|e| not_yet(format!("{}: {e}", folder.display())))?.flatten().map(|e| e.path())
                    .filter(|p| stem(p).is_some_and(|s| s.starts_with("wrfout") && want.as_ref().is_none_or(|w| s.contains(w)))).collect();
                l.sort();
                l.into_iter().next().ok_or_else(|| not_yet(format!("{}: no wrfout file and no store is here", folder.display())))?
            }
        };
        // a file that is still being written opens badly
        let f = open(&first).map_err(not_yet)?;
        let (start, _) = times(&f, &first).map_err(not_yet)?;
        let shape = GridShape::new(f.nx, f.ny).map_err(|e| never(e.to_string()))?;
        let (grid, projection) = wrf_process::wrf_horizontal_grid(&f, &first, 0, shape).map_err(not_yet)?;
        let LatLonGrid { lat_deg, lon_deg, .. } = grid;
        let label = label.map(str::to_owned).or_else(|| crate::local_import::model_label(&f).ok().flatten()).unwrap_or_else(|| "WRF".into());
        let stem = stem(&first).unwrap_or_else(|| first.file_name().and_then(|n| n.to_str()).unwrap_or_default().to_owned());
        Ok(Self { net: Net { ny: f.ny, nx: f.nx, lat: lat_deg.to_vec(), lon: lon_deg.to_vec(), projection, name: String::new(), clock: String::new() }, start, label, folder, stem, files: Mutex::default(), seen: Mutex::default(), open: Mutex::default(), vars: Mutex::default(), marks: Mutex::default() })
    }
    /// The files of the domain and the times in them; a file is opened once, and again when it was written anew.
    fn look(&self) {
        let mut l: Vec<(PathBuf, (u64, u128))> = std::fs::read_dir(&self.folder).into_iter().flatten().flatten().filter(|e| e.file_name().to_str().is_some_and(|n| n.starts_with(&self.stem))).filter_map(|e| { let m = std::fs::metadata(e.path()).ok()?; Some((e.path(), (m.len(), changed(&m)))) }).collect();
        l.sort();
        self.files.lock().unwrap().retain(|_, (p, _, _)| l.binary_search_by(|f| f.0.cmp(p)).is_ok());
        for (p, now) in l {
            if stem(&p).as_deref().is_some_and(|s| s != self.stem) || self.seen.lock().unwrap().get(&p) == Some(&now) { continue }
            // a file still being written opens badly or not at all: it is looked at again at the next call
            let Ok(f) = open(&p) else { continue };
            let Ok((start, t)) = times(&f, &p) else { continue };
            let gone: Vec<i64> = { let mut files = self.files.lock().unwrap(); let gone = files.iter().filter(|(_, (q, _, _))| *q == p).map(|(t, _)| *t).collect(); files.retain(|_, (q, _, _)| *q != p); gone };
            self.open.lock().unwrap().retain(|t, _| !gone.contains(t));
            self.vars.lock().unwrap().remove(&p);
            self.marks.lock().unwrap().retain(|(q, _), _| *q != p);
            if start == self.start && f.nx == self.net.nx && f.ny == self.net.ny {
                let n = t.len();
                for (k, m) in t.into_iter().enumerate() { self.files.lock().unwrap().insert(m, (p.clone(), k, n)); }
            }
            self.seen.lock().unwrap().insert(p, now);
        }
    }
    fn file(&self, at: i64) -> Result<(Arc<WrfFile>, usize, PathBuf), String> {
        let (p, k, _) = self.files.lock().unwrap().get(&at).cloned().ok_or_else(|| format!("no file for minute {}", super::minute(at)))?;
        if let Some(f) = self.open.lock().unwrap().get(&at) { return Ok((f.clone(), k, p)) }
        let f = Arc::new(open(&p)?);
        Ok((self.open.lock().unwrap().entry(at).or_insert(f).clone(), k, p))
    }
    fn cells(&self) -> usize { self.net.ny * self.net.nx }
}

impl Source for History {
    fn net(&self) -> &Net { &self.net }
    fn start(&self) -> i64 { self.start }
    fn label(&self) -> String { self.label.clone() }
    fn run(&self) -> String { format!("{}/{} {}", self.folder.display(), self.stem, self.start) }
    fn times(&self) -> Vec<i64> { self.look(); self.files.lock().unwrap().keys().copied().collect() }
    fn of_files(&self, files: &[PathBuf]) -> Option<Vec<i64>> {
        let named: Vec<_> = files.iter().filter(|p| p.is_file()).filter_map(|p| p.file_name()).collect();
        (!named.is_empty()).then(|| self.files.lock().unwrap().iter().filter(|(_, (p, _, _))| p.file_name().is_some_and(|n| named.contains(&n))).map(|f| *f.0).collect())
    }
    fn before(&self, at: i64) -> Option<i64> { self.files.lock().unwrap().range(..at).next_back().map(|f| *f.0) }
    fn batch(&self, at: i64) -> i64 { at }
    fn has(&self, at: i64, name: &str) -> bool {
        let Some((p, _, _)) = self.files.lock().unwrap().get(&at).cloned() else { return false };
        if let Some(h) = self.vars.lock().unwrap().get(&p).and_then(|v| v.get(name)) { return *h }
        let Ok((f, _, _)) = self.file(at) else { return false };
        let has = f.has_var(name);
        self.vars.lock().unwrap().entry(p).or_default().insert(name.to_owned(), has);
        has
    }
    fn stamp(&self, at: i64, _name: &str) -> u64 {
        let Some((p, k, n)) = self.files.lock().unwrap().get(&at).cloned() else { return 0 };
        let whole = self.seen.lock().unwrap().get(&p).map_or(0, |s| mix(mix(1, &s.0.to_le_bytes()), &s.1.to_le_bytes()));
        if n == 1 { return whole }
        // a file of several times changes with every time that is added to it: what counts is the record itself
        if let Some(m) = self.marks.lock().unwrap().get(&(p.clone(), k)) { return *m }
        let mut mark = 2;
        for name in ["T2", "Q2", "PSFC", "U10", "V10", "RAINNC", "SNOWNC", "SNOWFALLAC", "WSPD10MAX", "REFD_MAX"] {
            if let Ok(Some(v)) = self.read(at, name) { for v in &v.v { mark = mix(mark, &v.to_bits().to_le_bytes()) } }
        }
        self.marks.lock().unwrap().insert((p, k), mark);
        mark
    }
    fn read(&self, at: i64, name: &str) -> Result<Option<Plane>, String> {
        let (f, k, p) = self.file(at)?;
        if !f.has_var(name) { return Ok(None) }
        let v = f.read_var(name, k).map_err(|e| told(&p)(format!("{name}: {e}")))?;
        if v.len() != self.cells() { return Err(format!("{}: {name} is no map of this grid", p.display())) }
        Ok(Some(Plane { v: v.into_iter().map(|v| v as f32).collect(), unit: String::new(), coarse: false }))
    }
    fn done(&self, at: i64) { self.open.lock().unwrap().retain(|m, _| *m > at) }
    fn column_most(&self, at: i64, name: &str) -> Result<Option<Plane>, String> {
        let (f, k, p) = self.file(at)?;
        if !f.has_var(name) { return Ok(None) }
        let v = f.read_var(name, k).map_err(|e| told(&p)(format!("{name}: {e}")))?;
        let n = self.cells();
        if v.is_empty() || v.len() % n != 0 { return Err(format!("{}: {name} has no whole levels", p.display())) }
        Ok(Some(Plane { v: crate::wrf_column_planes::column_maximum(&v, v.len() / n, n), unit: String::new(), coarse: false }))
    }
    fn calc(&self, at: i64, what: &str) -> Result<Vec<f32>, String> {
        let (f, k, p) = self.file(at)?;
        let n = self.cells();
        wrf_process::isolate_panics(what, || match what {
            "rain_total" => wrf_process::total_precip(&f, k, n).ok_or_else(|| "no rain total in the file".into()),
            "gust" => wrf_process::gust_10m_plane(&f, k, n),
            "type" => wrf_process::precip_type_rate_plane(&f, &p, k),
            "snow_model_step" => {
                let Some(b) = self.before(at) else { return Ok(vec![0.0; n]) };
                let (was, j, _) = self.file(b)?;
                crate::ptype_series::model_snow_step((&f, &p, k), (&was, j))
            }
            // without the times since the start: the run's own total, in the part of its frozen water that fell as snow
            "snow_model_total" => {
                let r = |name: &str| if f.has_var(name) { f.read_var(name, k).map_err(|e| format!("{name}: {e}")) } else { Ok(vec![0.0; n]) };
                let (depth, snow, graupel, hail) = (r("SNOWFALLAC")?, r("SNOWNC")?, r("GRAUPELNC")?, r("HAILNC")?);
                if [&depth, &snow, &graupel, &hail].iter().any(|v| v.len() != n) { return Err("a snow total is no map of this grid".into()) }
                Ok((0..n).map(|i| if snow[i] <= 0.0 { snow[i] as f32 * 0.0 } else { (depth[i] * snow[i] / (snow[i] + graupel[i].max(0.0) + hail[i].max(0.0))) as f32 }).collect())
            }
            "visibility" => crate::visibility::plane(&f, k),
            _ => Err(format!("no calculation {what}")),
        }).map_err(told(&p))
    }
    fn wind(&self, at: i64, names: &[String]) -> Result<Option<[Vec<f32>; 2]>, String> {
        if !["U10", "V10"].iter().all(|n| names.iter().any(|m| m == n) && self.has(at, n)) { return Ok(None) }
        let r = |n: &str| self.read(at, n).map(|p| p.map(|p| p.v));
        let (Some(u), Some(v)) = (r("U10")?, r("V10")?) else { return Ok(None) };
        // the file's parts go along the rows and columns of its grid
        let (Some(c), Some(s)) = (r("COSALPHA")?, r("SINALPHA")?) else { return Ok(Some([u, v])) };
        let east = (0..u.len()).map(|i| u[i] * c[i] - v[i] * s[i]).collect();
        let north = (0..u.len()).map(|i| v[i] * c[i] + u[i] * s[i]).collect();
        Ok(Some([east, north]))
    }
}

/// The run at `at`: a store of five-minute maps, a history file, or a folder of them.
pub fn run(at: &Path, table: &super::table::Table, net: &str, domain: Option<u32>, start: Option<i64>, label: Option<&str>) -> Result<Box<dyn Source>, Cannot> {
    let row = table.net(net).map_err(never)?;
    if let Some(root) = super::store::is_store(at) { return Ok(Box::new(super::store::Store::open(&root, table, row, start, label)?)) }
    let run = History::open(at, domain, label)?;
    if !net.is_empty() { return Err(never(format!("the net \"{net}\" is one of a store's; {} is no store", at.display()))) }
    Ok(Box::new(run))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_domain_is_named_by_what_its_files_begin_with() {
        assert_eq!(stem(Path::new("/a/wrfout_d02_2024-05-21_18_05_00")).as_deref(), Some("wrfout_d02_"));
        assert_eq!(stem(Path::new("wrfout_d01_2024-05-21_18:00:00.nc")).as_deref(), Some("wrfout_d01_"));
        assert_eq!(stem(Path::new("notes.txt")), None);
    }
}

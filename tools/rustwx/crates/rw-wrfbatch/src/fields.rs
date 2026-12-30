//! Any variable of a file, one value a cell, with the row of the field table that draws it. A file is a mesh file (cells,
//! edges, corners, or a list of wet cells), a grid (CF or WRF), or a numpy archive with its mesh beside it.
use crate::cf_grid::{CfGrid, cf_times};
use chrono::{DateTime, Utc};
use netcrust::{File, NcSliceInfo, NcSliceInfoElem};
use rayon::prelude::*;
use rustwx_atlas::data::{Npz, stamp};
use rustwx_fields::{Found, Level, Net, Row, Table, auto};
use std::path::{Path, PathBuf};

pub enum Place { Rows { nx: usize, ny: usize, lat: Vec<f32>, lon: Vec<f32> }, Mesh { lat: Vec<f32>, lon: Vec<f32> } }
impl Place { pub fn len(&self) -> usize { match self { Self::Rows { lat, .. } | Self::Mesh { lat, .. } => lat.len() } } }

#[derive(Clone, Debug, Default)]
pub struct Var { pub name: String, pub unit: String, pub long: String, pub standard: String, pub dims: Vec<(String, usize)> }
enum Held { Nc(File), Npz(Npz) }
/// One open file and what it says about itself.
pub struct Book { pub path: PathBuf, held: Held, pub vars: Vec<Var>, pub time: Option<DateTime<Utc>>, pub init: Option<DateTime<Utc>>, times: Vec<DateTime<Utc>>, mesh: Option<Box<Book>>, grid: Option<CfGrid>, /// The dimension of a plain list of cells, each with its latitude and longitude.
    cells: Option<(String, &'static str)> }

const CLOCKS: [&str; 5] = ["Time", "time", "valid_time", "record", "t"];
const FIRST: [&str; 2] = ["lat", "latitude"];

/// A part of a file's variable: a value for every cell and level, cells first.
struct Stack { n: usize, levels: usize, dim: String, v: Vec<f32> }

impl Book {
    pub fn open(path: &Path, mesh: &str, valid: Option<DateTime<Utc>>) -> Result<Self, String> {
        let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
        let other = |own: &Self| -> Result<Option<Box<Self>>, String> {
            if !mesh.is_empty() { return Ok(Some(Box::new(Self::open(Path::new(mesh), "", None)?))) }
            // Files of one run lie together, and one of them holds the mesh.
            if own.lacks_places() { return Ok(own.beside()) }
            Ok(None)
        };
        if path.extension().is_some_and(|e| e == "npz") {
            let z = Npz::open(path)?;
            let vars = z.names().into_iter().map(|n| Ok(Var { dims: z.shape(&n)?.into_iter().map(|l| (String::new(), l)).collect(), name: n, ..Var::default() })).collect::<Result<_, String>>()?;
            let mut b = Self { path: path.into(), held: Held::Npz(z), vars, time: stamp(&name).or(valid), init: None, times: Vec::new(), mesh: None, grid: None, cells: None };
            b.mesh = other(&b)?;
            return Ok(b)
        }
        let e = |m: netcrust::Error| format!("{}: {m}", path.display());
        let f = File::open(path).map_err(e)?;
        let vars: Vec<Var> = f.variables().map_err(e)?.iter().map(|v| {
            let text = |k: &str| v.attribute(k).and_then(|a| a.as_string()).unwrap_or("").trim_matches(|c: char| c.is_whitespace() || c == '\0').to_owned();
            let long = [text("long_name"), text("description")].into_iter().find(|s| !s.is_empty()).unwrap_or_default();
            Var { name: v.name().to_owned(), unit: text("units"), long, standard: text("standard_name"), dims: v.dimensions().iter().map(|d| (d.name().to_owned(), d.len())).collect() }
        }).collect();
        let moments = |n: &str| -> Vec<DateTime<Utc>> { if !vars.iter().any(|v| v.name == n) { return Vec::new() } f.read_strings(n).unwrap_or_default().iter().filter_map(|s| stamp(s.trim_matches(char::from(0)).trim())).collect() };
        let side = |n: &str| vars.iter().find(|v| v.name == n && v.dims.len() == 1).map(|v| v.dims[0].0.clone());
        let cells = [("lat", "lon"), ("latitude", "longitude")].into_iter().find_map(|(a, b)| side(a).filter(|d| side(b).as_ref() == Some(d)).map(|d| (d, a)));
        let on_mesh = cells.is_some() || vars.iter().any(|v| v.dims.iter().any(|d| ["nCells", "nEdges", "nVertices", "wetCell"].contains(&d.0.as_str())));
        // Rows and columns with a CF time: the reader of the present style, with all it knows of seams and fill values.
        let grid = if on_mesh { None } else { match CfGrid::open(path, valid) { Ok(g) => Some(g), Err(e) if vars.iter().any(|v| v.name == "XLAT" || v.name == "XLAT_M") => { let _ = e; None } Err(e) => return Err(format!("{}: {e}", path.display())) } };
        let counted = || CLOCKS[1..].iter().find_map(|n| f.variable(n).filter(|v| v.ndim() == 1 && v.attribute("units").is_some())).and_then(|v| cf_times(&f, &v).ok()).unwrap_or_default();
        let times = [moments("xtime"), moments("Times")].into_iter().find(|t| !t.is_empty()).unwrap_or_else(|| if on_mesh { counted() } else { Vec::new() });
        if let Some(t) = valid.filter(|t| times.len() > 1 && !times.contains(t)) { return Err(format!("{} has no valid time {t}; it runs from {} to {}", path.display(), times[0], times[times.len() - 1])) }
        let time = grid.as_ref().map(|g| g.valid).or(match valid { Some(t) if times.contains(&t) => Some(t), _ => times.first().copied() }).or_else(|| stamp(&name)).or(valid);
        let init = moments("initial_time").first().copied();
        let mut b = Self { path: path.into(), held: Held::Nc(f), vars, time, init, times, mesh: None, grid, cells };
        b.mesh = other(&b)?;
        Ok(b)
    }
    /// Turn the globe of a grid to the middle of a map that crosses its seam.
    pub fn recenter(&mut self, lon: f64) { if let Some(g) = &mut self.grid { g.recenter(lon) } }
    /// What the file calls itself, where it does.
    pub fn source(&self) -> String { self.grid.as_ref().map(|g| g.source.clone()).filter(|s| !s.starts_with("CF diagnostic")).unwrap_or_default() }
    pub fn var(&self, name: &str) -> Option<&Var> { self.vars.iter().find(|v| v.name == name) }
    fn lacks_places(&self) -> bool { self.grid.is_none() && !["latCell", "lat", "latitude", "XLAT", "XLAT_M"].iter().any(|n| self.var(n).is_some()) }
    /// A file in the same folder with places for as many cells.
    fn beside(&self) -> Option<Box<Self>> {
        let cells = self.size("nCells");
        let mut near: Vec<PathBuf> = std::fs::read_dir(self.path.parent()?).ok()?.filter_map(|e| Some(e.ok()?.path())).filter(|p| *p != self.path && p.extension().is_some_and(|e| e == "nc")).collect();
        near.sort_by_key(|p| { let n = p.file_name().unwrap_or_default().to_string_lossy().into_owned(); (!(n.starts_with("history") || n.contains("mesh") || n.contains("static") || n.contains("init")), n) });
        near.into_iter().take(12).find_map(|p| {
            let f = File::open(&p).ok()?;
            if f.variable("latCell").is_none() || cells.is_some_and(|n| f.dimension("nCells").is_none_or(|d| d.len() != n)) { return None }
            drop(f);
            Self::open(&p, "", None).ok().map(Box::new)
        })
    }
    fn size(&self, dim: &str) -> Option<usize> { self.vars.iter().flat_map(|v| &v.dims).find(|d| d.0 == dim).map(|d| d.1) }
    /// All numbers of a small array: places, heights, lists of cells.
    fn all(&self, name: &str) -> Result<Vec<f64>, String> {
        match &self.held {
            Held::Npz(z) => Ok(z.get(name)?.v),
            Held::Nc(f) => {
                let v = self.var(name).ok_or_else(|| format!("{}: no {name}", self.path.display()))?;
                // Places that are written again for every time are read once.
                if v.dims.len() > 1 && CLOCKS.contains(&v.dims[0].0.as_str()) { return f.read_array_f64_record_or_all(name, 0).map(|a| a.into_values()).map_err(|e| format!("{name}: {e}")) }
                f.read_f64(name).map_err(|e| format!("{name}: {e}"))
            }
        }
    }
    /// The book that holds a variable: this one or its mesh.
    fn holds(&self, name: &str) -> Option<&Self> { if self.var(name).is_some() { Some(self) } else { self.mesh.as_deref().filter(|m| m.var(name).is_some()) } }
    /// Which dimension of a variable runs over places, and where they are.
    fn net<'t>(&self, t: &'t Table, v: &Var) -> Option<(usize, Net_<'t>)> {
        for (k, d) in v.dims.iter().enumerate() {
            if d.0.is_empty() { continue }
            if let Some(c) = self.cells.as_ref().filter(|c| c.0 == d.0) { return Some((k, Net_::Plain(c.1))) }
            if let Some(n) = t.nets.iter().find(|n| n.dims.contains(&d.0)) { return Some((k, Net_::Named(n))) }
        }
        if v.dims.iter().any(|d| !d.0.is_empty()) { return None }
        // A numpy array has no names for its sides: the length tells.
        for n in &t.nets {
            for l in n.lat.iter().chain(&n.index) {
                let Some(b) = self.holds(l) else { continue };
                let len = b.var(l).map_or(0, |v| v.dims.iter().map(|d| d.1).product());
                if let Some(k) = v.dims.iter().position(|d| d.1 == len) { return Some((k, Net_::Named(n))) }
            }
        }
        for l in FIRST {
            let Some(b) = self.holds(l) else { continue };
            let dims = &b.var(l)?.dims;
            if dims.len() == 1 { if let Some(k) = v.dims.iter().position(|d| d.1 == dims[0].1) { return Some((k, Net_::Plain(l))) } }
        }
        None
    }
    fn places(&self, net: &Net_, n: usize) -> Result<(Vec<f32>, Vec<f32>), String> {
        let need = |names: &[String]| -> Result<(&Self, String), String> {
            names.iter().find_map(|x| self.holds(x).map(|b| (b, x.clone()))).ok_or_else(|| format!("{}: no {} in the file or beside it; name the mesh with mesh=FILE", self.path.display(), names.join(" or ")))
        };
        let (la, lo) = match net {
            Net_::Plain(l) => (need(&[(*l).to_owned()])?, need(&[if *l == "lat" { "lon" } else { "longitude" }.to_owned()])?),
            Net_::Named(x) if !x.index.is_empty() => {
                let (b, i) = need(&x.index)?;
                let cells = ["latCell".to_owned()];
                let (m, _) = need(&cells)?;
                let (lat, lon) = m.degrees("latCell", "lonCell")?;
                let list = b.all(&i)?;
                let take = |v: &[f32]| list.iter().map(|k| v.get(*k as usize).copied().ok_or_else(|| format!("{i}: cell {k} is not on the mesh"))).collect::<Result<Vec<f32>, _>>();
                return Ok((take(&lat)?, take(&lon)?))
            }
            Net_::Named(x) => (need(&x.lat)?, need(&x.lon)?),
        };
        let (lat, lon) = la.0.degrees(&la.1, &lo.1)?;
        if lat.len() != n || lon.len() != n { return Err(format!("{}: {n} values, but the mesh has {} places", self.path.display(), lat.len())) }
        Ok((lat, lon))
    }
    fn degrees(&self, la: &str, lo: &str) -> Result<(Vec<f32>, Vec<f32>), String> {
        let (mut lat, mut lon) = (self.all(la)?, self.all(lo)?);
        let unit = self.var(la).map_or("", |v| v.unit.as_str());
        let most = |v: &[f64]| v.par_iter().map(|x| x.abs()).reduce(|| 0.0, f64::max);
        if unit.starts_with("rad") || unit.is_empty() && !FIRST.contains(&la) && most(&lat) <= 1.5708 && most(&lon) <= 6.2832 { for x in lat.iter_mut().chain(lon.iter_mut()) { *x = x.to_degrees() } }
        Ok((lat.into_iter().map(|x| x as f32).collect(), lon.into_iter().map(|x| ((x + 180.0).rem_euclid(360.0) - 180.0) as f32).collect()))
    }
    /// Where a variable's values lie.
    pub fn place(&self, t: &Table, name: &str) -> Result<Place, String> {
        let v = self.var(name).ok_or_else(|| self.nothing(name))?;
        if let Some(g) = &self.grid { return Ok(Place::Rows { nx: g.nx, ny: g.ny, lat: g.lat.clone(), lon: g.lon.clone() }) }
        if let Some((k, net)) = self.net(t, v) { let (lat, lon) = self.places(&net, v.dims[k].1)?; return Ok(Place::Mesh { lat, lon }) }
        // Rows and columns: WRF's own places, or numpy axes.
        let (ny, nx) = self.rows(v).ok_or_else(|| format!("{}: {name} ({}) lies on no mesh or grid that is known here", self.path.display(), v.dims.iter().map(|d| if d.0.is_empty() { d.1.to_string() } else { d.0.clone() }).collect::<Vec<_>>().join(", ")))?;
        for (a, b) in [("XLAT", "XLONG"), ("XLAT_M", "XLONG_M"), ("lat", "lon"), ("latitude", "longitude")] {
            if self.var(a).is_none() || self.var(b).is_none() { continue }
            let (lat, lon) = self.degrees(a, b)?;
            if lat.len() == nx * ny && lon.len() == nx * ny { return Ok(Place::Rows { nx, ny, lat, lon }) }
            if lat.len() == ny && lon.len() == nx { return Ok(Place::Rows { nx, ny, lat: (0..nx * ny).map(|k| lat[k / nx]).collect(), lon: (0..nx * ny).map(|k| lon[k % nx]).collect() }) }
        }
        Err(format!("{}: no places for {name}", self.path.display()))
    }
    /// Rows and columns of a variable that is on neither a mesh nor a CF grid; a staggered side is brought to the middle.
    fn rows(&self, v: &Var) -> Option<(usize, usize)> {
        let n = v.dims.len();
        if n < 2 { return None }
        let (a, b) = (&v.dims[n - 2], &v.dims[n - 1]);
        Some((a.1 - usize::from(a.0.ends_with("_stag")), b.1 - usize::from(b.0.ends_with("_stag"))))
    }
    fn nothing(&self, name: &str) -> String {
        let like = |v: &&Var| { let (a, b) = (v.name.to_lowercase(), name.to_lowercase()); a.contains(&b) || b.contains(&a) || a.split('_').next() == b.split('_').next() };
        let near: Vec<&str> = self.vars.iter().filter(like).map(|v| v.name.as_str()).take(12).collect();
        format!("{} has no {name}{}; --fields lists what it holds", self.path.display(), if near.is_empty() { String::new() } else { format!(" (it has {})", near.join(", ")) })
    }
    /// The values of a variable; only one level is read where only one is asked for.
    fn stack(&self, t: &Table, name: &str, level: Level) -> Result<Stack, String> {
        let v = self.var(name).ok_or_else(|| self.nothing(name))?;
        if let Some(g) = &self.grid { let (n, dim, v) = g.stack(name)?; return Ok(Stack { n: g.nx * g.ny, levels: n, dim, v }) }
        let net = self.net(t, v).map(|n| n.0);
        let sides: Vec<usize> = match net { Some(k) => vec![k], None => { let n = v.dims.len(); if n < 2 { return Err(format!("{name} is no field")) } vec![n - 2, n - 1] } };
        // What is neither place nor time is a height; a side of length one is none.
        let clock = |k: usize| CLOCKS.contains(&v.dims[k].0.as_str()) || v.dims[k].0.is_empty() && v.dims[k].1 == 1;
        let up: Vec<usize> = (0..v.dims.len()).filter(|k| !sides.contains(k) && !clock(*k) && v.dims[*k].1 != 1).collect();
        if up.len() > 1 { return Err(format!("{name} has {} dimensions besides its places; one is read", up.len())) }
        let levels = up.first().map_or(1, |k| v.dims[*k].1);
        let one = match level { Level::Lowest => Some(0), Level::Last => Some(levels - 1), Level::K(k) if k > levels => return Err(format!("{name} has {levels} levels, not {k}")), Level::K(k) => Some(k - 1), _ => None }.filter(|_| levels > 1);
        let record = self.time.and_then(|x| self.times.iter().position(|y| *y == x)).unwrap_or(0);
        let raw: Vec<f64> = match &self.held {
            Held::Npz(z) => {
                let a = z.get(name)?;
                match one { None => a.v, Some(l) => pick(&a.v, &v.dims.iter().map(|d| d.1).collect::<Vec<_>>(), up[0], l) }
            }
            Held::Nc(f) => {
                let selections = (0..v.dims.len()).map(|k| if up.first() == Some(&k) && one.is_some() { NcSliceInfoElem::Index(one.unwrap_or(0) as u64) } else if clock(k) { NcSliceInfoElem::Index(record.min(v.dims[k].1.saturating_sub(1)) as u64) } else { NcSliceInfoElem::Slice { start: 0, end: u64::MAX, step: 1 } }).collect();
                let mut a = f.read_array_f64_slice(name, &NcSliceInfo { selections }).map_err(|e| format!("{name}: {e}"))?.into_values();
                let q = f.variable(name).ok_or_else(|| self.nothing(name))?;
                let num = |k: &str| q.attribute(k).and_then(|a| a.as_f64());
                let (scale, offset) = (num("scale_factor").unwrap_or(1.0), num("add_offset").unwrap_or(0.0));
                let bad: Vec<f64> = ["_FillValue", "missing_value"].iter().filter_map(|k| num(k)).collect();
                if !bad.is_empty() || scale != 1.0 || offset != 0.0 { a.par_iter_mut().for_each(|x| *x = if bad.contains(x) { f64::NAN } else { *x * scale + offset }) }
                a
            }
        };
        let (levels, dim) = if one.is_some() { (1, String::new()) } else { (levels, up.first().map_or(String::new(), |k| self.height_name(&v.dims[*k]))) };
        // Bring the cells first.
        let n: usize = sides.iter().map(|k| v.dims[*k].1).product();
        if raw.len() != n * levels { return Err(format!("{name}: {} values for {n} places and {levels} levels", raw.len())) }
        let cells_first = levels == 1 || up[0] > sides[sides.len() - 1];
        let mut out: Vec<f32> = if cells_first { raw.par_iter().map(|x| *x as f32).collect() } else { (0..n * levels).into_par_iter().map(|q| raw[(q % levels) * n + q / levels] as f32).collect() };
        let mut n = n;
        if net.is_none() {
            // A wind on the sides of its cells is brought to their middle.
            let (a, b) = (&v.dims[sides[0]], &v.dims[sides[1]]);
            let (ny, nx) = (a.1, b.1);
            let half = |out: &[f32], my: usize, mx: usize, dy: usize, dx: usize| -> Vec<f32> { (0..my * mx * levels).into_par_iter().map(|q| { let (l, c) = (q % levels, q / levels); let (j, i) = (c / mx, c % mx); (out[(j * nx + i) * levels + l] + out[((j + dy) * nx + i + dx) * levels + l]) * 0.5 }).collect() };
            if b.0.ends_with("_stag") { out = half(&out, ny, nx - 1, 0, 1); n = ny * (nx - 1) } else if a.0.ends_with("_stag") { out = half(&out, ny - 1, nx, 1, 0); n = (ny - 1) * nx }
        }
        Ok(Stack { n, levels, dim, v: out })
    }
    /// A numpy side has no name: as many levels as the mesh has layers are its layers.
    fn height_name(&self, d: &(String, usize)) -> String {
        if !d.0.is_empty() { return d.0.clone() }
        let layers = self.holds("zgrid").and_then(|b| b.var("zgrid")).and_then(|v| v.dims.iter().map(|d| d.1).filter(|l| *l > 1).min()).map(|l| l - 1);
        match (layers, d.1) { (Some(l), n) if n == l => "nVertLevels", (Some(l), n) if n == l + 1 => "nVertLevelsP1", (_, 3..=10) => "nSoilLevels", _ => "nVertLevels" }.into()
    }
    /// The levels' own coordinate for a height that needs it, for every cell: logarithm of pressure, or metres above ground.
    fn at(&self, t: &Table, level: Level, s: &Stack) -> Result<Vec<f32>, String> {
        let (n, l) = (s.n, s.levels);
        if let Some(x) = t.stacks.iter().find(|x| x.dim == s.dim && !x.values.is_empty()) {
            // Pressure levels in a list of their own.
            let p = self.all(&x.values)?;
            if !matches!(level, Level::Pressure(_)) || p.len() != l { return Err(format!("{} holds pressures: ask for one of {}", x.values, listed(&p))) }
            return Ok((0..n * l).into_par_iter().map(|k| (p[k % l] as f32).ln()).collect())
        }
        let from = |name: &str| self.holds(name).map(|b| b.stack(t, name, Level::Max));
        if let Level::Pressure(_) = level {
            let p = match from("pressure") { Some(p) => p?, None => {
                // Without a base state beside it P is the whole pressure.
                match (from("pressure_p").or_else(|| from("P")), from("pressure_base").or_else(|| from("PB"))) {
                    (Some(a), Some(b)) => { let (mut a, b) = (a?, b?); a.v.par_iter_mut().zip(&b.v).for_each(|(x, y)| *x += y); a }
                    (Some(a), None) if self.holds("P").is_some() => a?,
                    _ => return Err("a pressure level needs the variable pressure in the file".into()),
                }
            } };
            let p = self.brought(p, n)?;
            if p.levels != l { return Err(format!("pressure has {} levels, the field {l}", p.levels)) }
            return Ok(p.v.into_par_iter().map(f32::ln).collect())
        }
        let z = from("zgrid").ok_or("a height above ground needs zgrid in the file or its mesh")??;
        let z = self.brought(z, n)?;
        if z.levels + 1 != l && z.levels != l && z.levels != l + 1 { return Err(format!("zgrid has {} levels, the field {l}", z.levels)) }
        let w = z.levels;
        Ok((0..n * l).into_par_iter().map(|k| { let c = &z.v[k / l * w..k / l * w + w]; if w == l { c[k % l] - c[0] } else { (c[k % l] + c[k % l + 1]) * 0.5 - c[0] } }).collect())
    }
    /// Pressure and heights are kept at the cells; those of an edge or a corner are the mean of the cells it lies between.
    fn brought(&self, s: Stack, n: usize) -> Result<Stack, String> {
        if s.n == n { return Ok(s) }
        let near = ["cellsOnEdge", "cellsOnVertex"].into_iter().find_map(|x| self.holds(x).filter(|b| b.var(x).is_some_and(|v| v.dims[0].1 == n)).map(|b| b.all(x))).ok_or("this height needs cellsOnEdge or cellsOnVertex in the file or its mesh")??;
        let (each, l) = (near.len() / n, s.levels);
        let v = (0..n * l).into_par_iter().map(|q| {
            let (mut sum, mut many) = (0.0, 0.0);
            for c in &near[q / l * each..(q / l + 1) * each] { if *c >= 1.0 && *c <= s.n as f64 { sum += s.v[(*c as usize - 1) * l + q % l]; many += 1.0 } }
            sum / many
        }).collect();
        Ok(Stack { n, levels: l, dim: s.dim, v })
    }
    /// The minutes since the run's last output: the file before this one in the folder.
    fn minutes(&self) -> Option<i64> {
        if self.times.len() > 1 { let t = self.time?; return self.times.iter().filter(|u| **u < t).max().map(|u| (t - *u).num_minutes()) }
        let name = self.path.file_name()?.to_str()?;
        let t = stamp(name)?;
        std::fs::read_dir(self.path.parent()?).ok()?.filter_map(|e| { let x = e.ok()?.file_name().into_string().ok()?; same_run(name, &x).filter(|u| *u < t) }).max().map(|u| (t - u).num_minutes())
    }
}
enum Net_<'t> { Named(&'t Net), Plain(&'static str) }
fn listed(p: &[f64]) -> String { p.iter().map(|p| format!("{:.0} hPa", p / 100.0)).collect::<Vec<_>>().join(", ") }
/// One place of side `k` of an array with these sides.
fn pick(v: &[f64], dims: &[usize], k: usize, at: usize) -> Vec<f64> {
    let after: usize = dims[k + 1..].iter().product();
    let block = after * dims[k];
    (0..v.len() / dims[k]).into_par_iter().map(|q| v[q / after * block + at * after + q % after]).collect()
}
/// The time of a file that is named like `name` but for its time.
pub fn same_run(name: &str, other: &str) -> Option<DateTime<Utc>> {
    let at = |n: &str| (0..n.len().saturating_sub(18)).find(|k| n.is_char_boundary(*k) && n.get(*k..*k + 19).is_some_and(|s| s.as_bytes()[0].is_ascii_digit() && stamp(s).is_some()));
    let (a, b) = (at(name)?, at(other)?);
    (name[..a] == other[..b] && name[a + 19..] == other[b + 19..]).then(|| stamp(&other[b..b + 19])).flatten()
}

/// What a field is compared with: another file, or another time of the same run.
#[derive(Clone)]
pub enum Before { File(PathBuf), Time(DateTime<Utc>) }
impl Before {
    fn open(&self, b: &Book, mesh: &str) -> Result<Book, String> {
        match self {
            Self::File(p) => Book::open(p, mesh, None),
            Self::Time(t) if b.grid.is_some() || b.times.len() > 1 => Book::open(&b.path, mesh, Some(*t)),
            Self::Time(t) => Book::open(&sibling(&b.path, *t).ok_or_else(|| format!("{}: no file of this run at {t}", b.path.display()))?, mesh, None),
        }
    }
}
/// What is asked of a file.
#[derive(Clone, Default)]
pub struct Ask { pub name: String, /// A product or variable of the table whose colours are used instead.
    pub look: String, pub level: String, pub before: Option<Before>, pub from: Option<DateTime<Utc>>, pub max_from: Option<DateTime<Utc>>, /// The start of the run, where the file does not say.
    pub start: Option<DateTime<Utc>> }
pub struct Got {
    pub place: Place, pub values: Vec<f32>, pub look: Row, pub title: String, /// What the output says about where the row came from.
    pub said: String, pub change: bool, /// The row before it became one of changes, for the stations.
    pub plain: Row, }

/// One quantity of a file before it is turned into the row's unit.
struct Plan { found: Found, parts: Parts }
enum Parts { One(String), Made(String, Vec<String>) }

/// The row of a variable by its name, unit and dimensions.
fn row_of(t: &Table, v: &Var) -> Option<Found> {
    let dims: Vec<&str> = v.dims.iter().map(|d| d.0.as_str()).filter(|d| !d.is_empty()).collect();
    t.find_on(&v.name, &v.unit, &v.standard, &dims).or_else(|| t.find_on(&v.name.to_lowercase(), &v.unit, "", &dims))
}
/// Find what draws a name: the variable itself, a product by one of its variables, or one made of others.
fn plan(t: &Table, b: &Book, a: &Ask) -> Result<Option<Plan>, String> {
    let own = |v: &Var, name: &str| -> Option<Found> {
        if !a.look.is_empty() {
            let mut f = t.product(&a.look).map(|r| t.find(&r.products[0], &v.unit, "")).unwrap_or_else(|| t.find(&a.look, &v.unit, ""))?;
            if v.unit.trim().is_empty() { if let Some(g) = t.find(name, "", "").filter(|g| t.units.turn(&g.from, &f.row.unit, false).is_some()) { f.from = g.from } }
            f.change |= t.prefix(name).is_some_and(|p| p.2);
            return Some(f)
        }
        row_of(t, v)
    };
    if let Some(v) = b.var(&a.name) {
        if !a.look.is_empty() && own(v, &a.name).is_none() { return Err(format!("the field table has no row {} for {} in {:?}", a.look, a.name, v.unit)) }
        return Ok(own(v, &a.name).map(|found| Plan { found, parts: Parts::One(a.name.clone()) }))
    }
    let Some(mut found) = t.find(&a.name, "", "") else { return Err(b.nothing(&a.name)) };
    if let Some(v) = found.row.variables.iter().find_map(|n| b.var(n)) { if let Some(f) = own(v, &v.name) { return Ok(Some(Plan { found: f, parts: Parts::One(v.name.clone()) })) } }
    let there = |p: &String| p.split('-').all(|x| b.var(x).is_some());
    let made = found.row.made.iter().find(|(_, p)| !p.is_empty() && p.iter().all(there)).map(|(k, p)| (k.clone(), p.clone()));
    let Some((how, parts)) = made else { return Err(b.nothing(&a.name)) };
    let first = parts[0].split('-').next().unwrap_or("").to_owned();
    let unit = b.var(&first).map_or("", |v| v.unit.as_str()).to_owned();
    // A speed is in the unit of its parts; a dew point is made in kelvins.
    found.from = if how == "dewpoint" { "K".into() } else if t.units.silent(&unit) { t.find(&first, "", "").map_or(found.row.unit.clone(), |f| f.from) } else { unit };
    Ok(Some(Plan { found, parts: Parts::Made(how, parts) }))
}
/// The level that is drawn, and the words for it; the words are empty for a field without levels.
fn level_of(t: &Table, b: &Book, name: &str, asked: &str, row: &str) -> Result<(Level, String), String> {
    let v = b.var(name).ok_or_else(|| b.nothing(name))?;
    let (dim, n) = if let Some(g) = &b.grid { g.up(name)? } else {
        let sides: Vec<usize> = match b.net(t, v) { Some((k, _)) => vec![k], None => vec![v.dims.len().saturating_sub(2), v.dims.len().saturating_sub(1)] };
        v.dims.iter().enumerate().find(|(k, d)| !sides.contains(k) && !CLOCKS.contains(&d.0.as_str()) && d.1 != 1).map_or((String::new(), 1), |(_, d)| (b.height_name(d), d.1))
    };
    if n == 1 { if !asked.is_empty() { return Err(format!("{name} has no levels, --level {asked} cannot be taken")) } return Ok((Level::Lowest, String::new())) }
    let stack = t.stacks.iter().find(|s| s.dim == dim);
    let l = Level::parse([asked, row, stack.map_or("", |s| &s.default), "max"].into_iter().find(|s| !s.is_empty()).unwrap_or("max"))?;
    // A row's "lowest" means the last picture where a dimension is a row of pictures.
    let l = if asked.is_empty() && stack.is_some_and(|s| !s.last.is_empty()) { Level::Last } else { l };
    let words = match (l, stack.filter(|s| !s.values.is_empty())) {
        (Level::K(k), Some(s)) => { let p = b.all(&s.values)?; s.k.replace("{}", &format!("{:.0}", p.get(k - 1).ok_or_else(|| format!("{name} has {} levels, not {k}", p.len()))? / 100.0)) }
        _ => l.words(&dim, t),
    };
    Ok((l, words))
}
/// One value a cell in the file's own unit.
fn flat(t: &Table, b: &Book, name: &str, level: Level, none: &[f32]) -> Result<Vec<f32>, String> {
    let mut s = b.stack(t, name, level)?;
    if !none.is_empty() { s.v.par_iter_mut().for_each(|v| if none.contains(v) { *v = f32::NAN }) }
    reduce(t, b, level, s)
}
fn reduce(t: &Table, b: &Book, level: Level, s: Stack) -> Result<Vec<f32>, String> {
    let l = s.levels;
    if l == 1 { return Ok(s.v) }
    // A pressure is known in the middle of the layers: values between them are brought there.
    let s = if matches!(level, Level::Pressure(_)) && s.dim == "nVertLevelsP1" { Stack { n: s.n, levels: l - 1, dim: "nVertLevels".into(), v: (0..s.n * (l - 1)).into_par_iter().map(|q| { let k = q / (l - 1) * l + q % (l - 1); (s.v[k] + s.v[k + 1]) * 0.5 }).collect() } } else { s };
    let l = s.levels;
    let at = if level.needs() { b.at(t, level, &s)? } else { Vec::new() };
    Ok((0..s.n).into_par_iter().with_min_len(1024).map(|k| level.of(&s.v[k * l..k * l + l], if at.is_empty() { &[] } else { &at[k * l..k * l + l] })).collect())
}
fn values(t: &Table, b: &Book, p: &Plan, asked: &str) -> Result<(Vec<f32>, String), String> {
    let row = &p.found.row;
    let one = |name: &str, none: &[f32]| -> Result<(Vec<f32>, String), String> { let none = if p.found.change { &[] } else { none }; let level = if p.found.change { row.change_level() } else { &row.level }; let (l, w) = level_of(t, b, name, asked, level)?; Ok((flat(t, b, name, l, none)?, w)) };
    match &p.parts {
        Parts::One(n) => one(n, &row.none),
        Parts::Made(how, parts) => {
            let mut words = String::new();
            let mut each = Vec::new();
            for part in parts {
                let mut it = part.split('-');
                let (mut v, w) = one(it.next().unwrap_or(""), &[])?;
                for less in it { let (u, _) = one(less, &[])?; v.par_iter_mut().zip(&u).for_each(|(a, b)| *a -= b) }
                (words, _) = (w, each.push(v));
            }
            let (a, z) = (each.remove(0), each.pop());
            let v = match (how.as_str(), z) {
                ("speed", Some(b)) => a.par_iter().zip(&b).map(|(u, v)| u.hypot(*v)).collect(),
                ("minus", Some(b)) => a.par_iter().zip(&b).map(|(u, v)| u - v).collect(),
                // Bolton 1980, from the share of vapor in the air and the pressure in pascals.
                ("dewpoint", Some(b)) => a.par_iter().zip(&b).map(|(q, p)| { let e = f64::from(q.max(1e-6)) * f64::from(*p) / 100.0 / (0.622 + 0.378 * f64::from(*q)); let l = (e / 6.112).ln(); (243.5 * l / (17.67 - l) + 273.15) as f32 }).collect(),
                _ => return Err(format!("{}: made of {how} of {} parts", row.products[0], parts.len())),
            };
            Ok((v, words))
        }
    }
}
fn turned(v: &mut [f32], (k, add): (f64, f64), magnitude: bool) {
    if (k, add) == (1.0, 0.0) && !magnitude { return }
    v.par_iter_mut().for_each(|x| { *x = (f64::from(*x) * k + add) as f32; if magnitude { *x = x.abs() } });
}
/// The file of the same run at another time.
fn sibling(path: &Path, t: DateTime<Utc>) -> Option<PathBuf> {
    let name = path.file_name()?.to_str()?;
    std::fs::read_dir(path.parent()?).ok()?.filter_map(|e| e.ok()?.file_name().into_string().ok()).find(|n| same_run(name, n) == Some(t)).map(|n| path.with_file_name(n))
}

/// A field, ready to be drawn.
pub fn read(t: &Table, b: &Book, a: &Ask, mesh: &str) -> Result<Got, String> {
    let Some(mut p) = plan(t, b, a)? else { return unknown(t, b, a, mesh) };
    if a.look.is_empty() && !a.level.is_empty() && !p.found.row.aloft.is_empty() && !matches!(Level::parse(&a.level)?, Level::Lowest) {
        let up = t.product(&p.found.row.aloft).ok_or_else(|| format!("the field table has no row {}", p.found.row.aloft))?;
        p.found.row = up.clone();
    }
    let row = p.found.row.clone();
    let name = match &p.parts { Parts::One(n) => n.clone(), Parts::Made(_, x) => x[0].split('-').next().unwrap_or("").to_owned() };
    let place = b.place(t, &name)?;
    let q = t.turn(&p.found)?;
    let take = |b: &Book| -> Result<(Vec<f32>, String), String> { let (mut v, w) = values(t, b, &p, &a.level)?; turned(&mut v, q, row.magnitude && !p.found.change); if v.len() == place.len() { Ok((v, w)) } else { Err(format!("{}: {} values, the map has {} cells", b.path.display(), v.len(), place.len())) } };
    let made = if let Parts::Made(how, x) = &p.parts { format!(" ({how} of {})", x.join(" and ")) } else { String::new() };
    let said = |to: &str, w: &str| format!("  field {}{made}: row {}, {} to {}{}", if made.is_empty() { &name } else { &a.name }, row.products[0], if p.found.from.is_empty() { "no unit" } else { &p.found.from }, if to.is_empty() { "a bare number" } else { to }, if w.is_empty() { String::new() } else { format!(", {w}") });
    if let Some(before) = &a.before {
        // After minus before, at each level first where the row says so.
        let other = before.open(b, mesh)?;
        let by_level = a.level.is_empty() && matches!(p.parts, Parts::One(_)) && row.change.as_ref().is_some_and(|c| c.level == "size") && !matches!(level_of(t, b, &name, "", &row.level)?.1.as_str(), "");
        let k = t.units.turn(&p.found.from, row.change_unit(), true).ok_or_else(|| format!("{}: a change in {} cannot stand in {}", a.name, p.found.from, row.change_unit()))?;
        let (v, w) = if by_level {
            let (mut x, y) = (b.stack(t, &name, Level::Size)?, other.stack(t, &name, Level::Size)?);
            if x.v.len() != y.v.len() { return Err(format!("{} and {} are not on the same mesh", b.path.display(), other.path.display())) }
            x.v.par_iter_mut().zip(&y.v).for_each(|(a, b)| *a -= b);
            let dim = x.dim.clone();
            let mut v = reduce(t, b, Level::Size, x)?;
            turned(&mut v, k, false);
            (v, Level::Size.words(&dim, t))
        } else {
            let ((mut x, w), (y, _)) = (values(t, b, &p, &a.level)?, values(t, &other, &p, &a.level)?);
            if x.len() != y.len() { return Err(format!("{} and {} are not on the same mesh", b.path.display(), other.path.display())) }
            // No echo before or after counts from the edge of what is drawn, or a new storm would be no change.
            if row.unit == "dBZ" && row.clear.is_some() { let floor = ((f64::from(row.clear.unwrap_or(0.0)) - q.1) / q.0) as f32; let fill = |x: &f32| if x.is_finite() { x.max(floor) } else { floor }; x.par_iter_mut().zip(&y).for_each(|(a, b)| *a = if a.is_nan() && b.is_nan() { f32::NAN } else { fill(a) - fill(b) }) }
            else { x.par_iter_mut().zip(&y).for_each(|(a, b)| *a -= b) }
            turned(&mut x, k, false);
            (x, w)
        };
        let look = row.changed(t, &v);
        let hours = match (other.time, b.time) { (Some(x), Some(y)) if x != y => format!("{} to {}", x.format("%H%MZ"), y.format("%H%MZ")), _ => String::new() };
        let title = look.named(&w, &[&p.found.words, &hours]);
        return Ok(Got { place, said: said(&look.unit, &w), values: v, title, look, change: true, plain: row })
    }
    let (mut v, w) = take(b)?;
    let mut more = Vec::new();
    if p.found.change {
        // The file itself holds changes; they are shown in the unit of changes.
        let k = t.units.turn(&row.unit, row.change_unit(), true).ok_or_else(|| format!("{name}: {} cannot stand in {}", row.unit, row.change_unit()))?;
        turned(&mut v, k, false);
        let look = row.changed(t, &v);
        let title = look.named(&w, &[&p.found.words]);
        return Ok(Got { place, said: said(&look.unit, &w), values: v, title, look, change: true, plain: row })
    }
    if let Some(t0) = a.from {
        // A total is kept from the start of the run: what fell before the window is taken off.
        let early = if b.grid.is_some() || b.times.len() > 1 { Book::open(&b.path, mesh, Some(t0))? } else { Book::open(&sibling(&b.path, t0).ok_or_else(|| format!("{}: no file of this run at {t0}", b.path.display()))?, mesh, None)? };
        let (u, _) = take(&early)?;
        v.par_iter_mut().zip(&u).for_each(|(a, b)| *a = (*a - b).max(0.0));
        if let Some(t1) = b.time { let m = (t1 - t0).num_minutes(); more.push(if m % 60 == 0 { format!("{}-hour Total", m / 60) } else { format!("{m}-min Total") }) }
    } else if let Some(t0) = a.max_from {
        let mut join = |u: Vec<f32>| v.par_iter_mut().zip(&u).for_each(|(a, b)| *a = a.max(*b));
        if b.grid.is_some() {
            let mut x = t0;
            while b.time.is_some_and(|e| x < e) { if let Ok(h) = Book::open(&b.path, mesh, Some(x)) { join(take(&h)?.0) } x += chrono::Duration::minutes(5) }
        } else if b.times.len() > 1 {
            for x in b.times.iter().filter(|x| **x >= t0 && b.time.is_some_and(|e| **x < e)) { join(take(&Book::open(&b.path, mesh, Some(*x))?)?.0) }
        } else {
            let file = b.path.file_name().unwrap_or_default().to_string_lossy().into_owned();
            let end = b.time.unwrap_or(t0);
            for e in std::fs::read_dir(b.path.parent().unwrap_or(Path::new("."))).map_err(|e| e.to_string())? {
                let n = e.map_err(|e| e.to_string())?.file_name().to_string_lossy().into_owned();
                if n != file && same_run(&file, &n).is_some_and(|x| x >= t0 && x <= end) { join(take(&Book::open(&b.path.with_file_name(&n), mesh, None)?)?.0) }
            }
        }
        more.push(format!("Max Since {}", t0.format("%H%MZ")));
    } else { more.push(row.running(if row.over.is_empty() || row.over.starts_with("run") { None } else { b.minutes() })) }
    let look = row.fitted(t, &v)?;
    more.insert(0, p.found.words.clone());
    // "Total Precipitation" over a window of six hours is "6-hour Precipitation".
    let mut named = if a.from.is_none() && a.max_from.is_none() { over_hours(&look, b.init.or(a.start), b.time) } else { look.clone() };
    if named.title.contains("Total ") { if let Some(k) = more.iter().position(|m| m.ends_with(" Total")) { named.title = named.title.replacen("Total", more.remove(k).trim_end_matches(" Total"), 1) } }
    let title = named.named(&w, &more.iter().map(String::as_str).collect::<Vec<_>>());
    Ok(Got { place, said: said(&look.unit, &w), values: v, title, look: look.clone(), change: false, plain: look })
}
/// Rain is kept from the start of the run: its title says over how many hours.
pub fn over_hours(look: &Row, start: Option<DateTime<Utc>>, end: Option<DateTime<Utc>>) -> Row {
    match start.zip(end).map(|(a, b)| (b - a).num_minutes()) {
        Some(m) if look.products[0] == "rain_total" && m >= 60 && m % 60 == 0 => Row { title: look.title.replacen("Total", &format!("{}-hour", m / 60), 1), ..look.clone() },
        _ => look.clone(),
    }
}
/// A file may hold a field that its run never filled; the picture and the output say so.
pub fn same_everywhere(values: &[f32], look: &Row) -> Option<String> {
    let first = *values.iter().find(|v| v.is_finite())?;
    values.par_iter().all(|v| !v.is_finite() || *v == first).then(|| format!("The file holds {first} {} everywhere", look.short_unit()).replace("  ", " "))
}
/// A variable the table does not know: its own long name, unit and values make a row, which is said in the output.
fn unknown(t: &Table, b: &Book, a: &Ask, mesh: &str) -> Result<Got, String> {
    let v = b.var(&a.name).ok_or_else(|| b.nothing(&a.name))?;
    let place = b.place(t, &a.name)?;
    let (words, base, change) = t.prefix(&a.name).unwrap_or((String::new(), a.name.clone(), false));
    let (l, w) = level_of(t, b, &a.name, &a.level, if change { "size" } else { "" })?;
    let mut x = flat(t, b, &a.name, l, &[])?;
    let change = change || a.before.is_some();
    if let Some(p) = &a.before { let other = p.open(b, mesh)?; let y = flat(t, &other, &a.name, l, &[])?; if x.len() != y.len() { return Err(format!("{} and {} are not on the same mesh", b.path.display(), other.path.display())) } x.par_iter_mut().zip(&y).for_each(|(a, b)| *a -= b) }
    let (row, q) = auto::row(t, &auto::Unknown { name: if change { &base } else { &a.name }, unit: &v.unit, long: if change { "" } else { &v.long }, change }, &x)?;
    turned(&mut x, q, false);
    let line = row.line();
    let look = row.finished(t)?;
    let title = look.named(&w, &[if change { "Change" } else { "" }, &words]);
    let said = format!("  NO ROW for {} [{}] {:?}: drawn from the file's own unit and long name. A row for the table:\n    {line}", a.name, v.unit, v.long);
    if x.len() != place.len() { return Err(format!("{}: {} values, the map has {} cells", a.name, x.len(), place.len())) }
    Ok(Got { place, values: x, title, plain: look.clone(), look, said, change })
}

/// A station on the map: the colour of its value on the map's own scale, crossed out where it was refused.
pub struct Station { pub lon: f64, pub lat: f64, pub value: f32, pub used: bool }
/// The stations that belong to a field: their values, or on a map of changes how far they were from the first guess.
pub fn stations(t: &Table, file: &Path, got: &Got, after: bool) -> Result<(Vec<Station>, String, String), String> {
    let b = Book { mesh: None, ..Book::loose(file)? };
    let name = got.plain.points.iter().find(|n| b.var(n).is_some()).ok_or_else(|| format!("{}: no stations for {} (its row names {})", file.display(), got.plain.title, if got.plain.points.is_empty() { "none".into() } else { got.plain.points.join(", ") }))?;
    let head = name.split('_').next().unwrap_or("");
    let one = |list: &[String], x: &str| list.iter().map(|p| p.replace("{}", x)).find(|n| b.var(n).is_some());
    let (la, lo) = (one(&t.points.lat, head).ok_or_else(|| format!("{}: no places of the stations", file.display()))?, one(&t.points.lon, head).ok_or_else(|| format!("{}: no places of the stations", file.display()))?);
    let (lat, lon, mut v) = (b.all(&la)?, b.all(&lo)?, b.all(name)?);
    let used = one(&t.points.used, name).map(|n| b.all(&n)).transpose()?;
    let said = b.var(name).map_or("", |v| v.unit.as_str());
    let from = if said.trim().is_empty() || t.units.silent(said) { got.plain.given.get(name).map_or(got.plain.unit.as_str(), |g| g.unit.as_str()) } else { said };
    let what = if got.change {
        let (n, what) = if after { (one(&t.points.after, name), "minus analysis") } else { (one(&t.points.first, name), "minus first guess") };
        let n = n.ok_or_else(|| format!("{}: {name} has no value of the {} beside it", file.display(), &what[6..]))?;
        for (a, b) in v.iter_mut().zip(b.all(&n)?) { *a -= b }
        what
    } else { "" };
    let (k, add) = t.units.turn(from, &got.look.unit, got.change).ok_or_else(|| format!("{name}: {from} cannot stand in {}", got.look.unit))?;
    let all: Vec<Station> = (0..v.len()).filter(|i| v[*i].is_finite() && lat[*i].is_finite()).map(|i| Station { lon: lon[i], lat: lat[i], value: (v[i] * k + add) as f32, used: used.as_ref().is_none_or(|u| u[i] > 0.5) }).collect();
    let n = all.iter().filter(|s| s.used).count();
    let refused = v.iter().filter(|x| x.is_finite()).count() - n;
    let note = format!("Dots: stations{}{what}{}", if what.is_empty() { "" } else { ", observation " }, if used.is_some() && refused > 0 { ". Crossed: refused" } else { "" });
    Ok((all, note, format!("  stations {name}: {n} used, {refused} refused, {} without a value", v.iter().filter(|x| !x.is_finite()).count())))
}
impl Book {
    /// A file whose values lie on no mesh, such as a list of stations.
    fn loose(path: &Path) -> Result<Self, String> {
        if path.extension().is_some_and(|e| e == "npz") { return Self::open(path, "", None) }
        let f = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let vars = f.variables().map_err(|e| e.to_string())?.iter().map(|v| Var { name: v.name().to_owned(), unit: v.attribute("units").and_then(|a| a.as_string()).unwrap_or("").trim_matches(|c: char| c.is_whitespace() || c == '\0').to_owned(), dims: v.dimensions().iter().map(|d| (d.name().to_owned(), d.len())).collect(), ..Var::default() }).collect();
        Ok(Self { path: path.into(), held: Held::Nc(f), vars, time: None, init: None, times: Vec::new(), mesh: None, grid: None, cells: None })
    }
}

/// `--fields FILE`: what a file holds, which row draws each variable, and a ready row for each that has none.
pub fn list(t: &Table, path: &Path, mesh: &str) -> Result<(), String> {
    let b = Book::open(path, mesh, None)?;
    println!("{}   table: {} ({} rows)", path.display(), t.source, t.rows.len());
    let (mut known, mut new, mut other) = (0, Vec::new(), 0);
    for v in &b.vars {
        let field = b.grid.as_ref().map_or_else(|| b.net(t, v).is_some() || b.mesh_rows(v), |g| g.up(&v.name).is_ok());
        if !field || t.skipped(&v.name) { other += 1; continue }
        let dims = v.dims.iter().filter(|d| !CLOCKS.contains(&d.0.as_str())).map(|d| if d.0.is_empty() { d.1.to_string() } else { d.0.clone() }).collect::<Vec<_>>().join(" ");
        match row_of(t, v) {
            Some(f) => { known += 1; println!("  {:<32} {:<18} {:<22} {}{}{}", v.name, v.unit, dims, f.row.products[0], if f.change { " (change)" } else { "" }, if f.row.over.is_empty() { String::new() } else { format!(" ({})", f.row.over) }) }
            None => { println!("  {:<32} {:<18} {:<22} NO ROW  {}", v.name, v.unit, dims, v.long); new.push(v.name.clone()) }
        }
    }
    println!("{known} variables have a row, {} have none, {other} belong to the mesh or are no fields", new.len());
    if !new.is_empty() { println!("Rows for the table (a file with only these, between [ and ], is enough for --field-table):") }
    let mut lines = Vec::new();
    for n in &new {
        match unknown(t, &b, &Ask { name: n.clone(), ..Ask::default() }, mesh) { Ok(g) => lines.push(format!("  {}", g.said.rsplit('\n').next().unwrap_or("").trim())), Err(e) => eprintln!("  {n}: {e}") }
    }
    println!("{}", lines.join(",\n"));
    Ok(())
}
impl Book { fn mesh_rows(&self, v: &Var) -> bool { matches!(self.held, Held::Nc(_)) && v.dims.len() >= 2 && v.dims[v.dims.len() - 1].0.starts_with("west_east") || matches!(self.held, Held::Npz(_)) && self.rows(v).is_some_and(|(a, b)| self.var("lat").is_some_and(|l| { let n: usize = l.dims.iter().map(|d| d.1).product(); n == a * b || n == a && self.var("lon").is_some_and(|o| o.dims.iter().map(|d| d.1).product::<usize>() == b) })) } }

#[cfg(test)]
mod tests {
    use super::*;
    use netcdf_writer::{AttrValue, NcFormat, NcType, NcWriter, Schema, VarData};
    type V<'a> = (&'a str, &'a [&'a str], &'a str, &'a [f32]);
    /// A small file: its dimensions, then name, dimensions, unit and values of every variable.
    fn write(name: &str, dims: &[(&str, usize)], vars: &[V]) -> PathBuf {
        let path = std::env::temp_dir().join(format!("fields-{}-{name}.nc", std::process::id()));
        let mut s = Schema::new(NcFormat::Offset64);
        let at: Vec<_> = dims.iter().map(|d| (d.0, s.def_dim(d.0, d.1 as _, false).unwrap())).collect();
        let ids: Vec<_> = vars.iter().map(|v| {
            let on: Vec<_> = v.1.iter().map(|n| at.iter().find(|a| a.0 == *n).unwrap().1).collect();
            let id = s.def_var(v.0, NcType::Float, &on).unwrap();
            if !v.2.is_empty() { s.put_var_attr(id, "units", AttrValue::Text(v.2.into())).unwrap() }
            id
        }).collect();
        let mut w = NcWriter::create(&path, s).unwrap();
        for (id, v) in ids.into_iter().zip(vars) { w.write_var(id, VarData::F32(v.3)).unwrap() }
        w.finish().unwrap();
        path
    }
    const LAT: V = ("latCell", &["nCells"], "rad", &[0.5, 0.51, 0.52]);
    const LON: V = ("lonCell", &["nCells"], "rad", &[-1.4, -1.41, -1.42]);
    fn ask(name: &str) -> Ask { Ask { name: name.into(), ..Ask::default() } }
    #[test]
    fn a_change_is_after_minus_before_and_its_stations_stand_in_its_unit() {
        let t = rustwx_fields::table().unwrap();
        let file = |n: &str, v: &[f32]| write(n, &[("nCells", 3)], &[LAT, LON, ("t2m", &["nCells"], "K", v)]);
        let (a, b) = (file("after", &[301., 300., 290.]), file("before", &[300., 300., 295.]));
        let book = Book::open(&a, "", None).unwrap();
        let plain = read(t, &book, &ask("t2m"), "").unwrap();
        assert!((plain.values[0] - 82.13).abs() < 0.01 && !plain.change);
        let got = read(t, &book, &Ask { before: Some(Before::File(b.clone())), ..ask("t2m") }, "").unwrap();
        assert!(got.change && (got.values[0] - 1.8).abs() < 1e-4 && (got.values[2] + 9.0).abs() < 1e-4);
        assert!(got.look.stops[0].0 < 0.0 && got.look.stops.last().unwrap().0 > 0.0);
        let p = write("points", &[("n", 3)], &[("st_lat", &["n"], "", &[30., 30.5, 31.]), ("st_lon", &["n"], "", &[-80., -80.5, -81.]),
            ("st_t2m_k", &["n"], "K", &[300., 299., f32::NAN]), ("st_t2m_k_first", &["n"], "K", &[299., 300., 300.]), ("st_t2m_k_used", &["n"], "", &[1., 0., 0.])]);
        let (dots, note, said) = stations(t, &p, &got, false).unwrap();
        assert_eq!((dots.len(), dots[0].used, dots[1].used), (2, true, false));
        assert!((dots[0].value - 1.8).abs() < 1e-4 && (dots[1].value + 1.8).abs() < 1e-4, "{said}");
        assert!(note.contains("refused"));
        for f in [a, b, p] { std::fs::remove_file(f).unwrap() }
    }
    #[test]
    fn a_name_nobody_wrote_down_is_drawn_by_its_own_unit() {
        let t = rustwx_fields::table().unwrap();
        let f = write("strange", &[("nCells", 3)], &[LAT, LON, ("zz_new_thing", &["nCells"], "m s-1", &[0., 10., 20.])]);
        let got = read(t, &Book::open(&f, "", None).unwrap(), &ask("zz_new_thing"), "").unwrap();
        assert_eq!(got.look.unit, "mph");
        assert!((got.values[2] - 44.739).abs() < 0.01 && got.look.stops.len() > 1);
        assert!(got.said.contains("zz_new_thing"));
        std::fs::remove_file(f).unwrap();
    }
    #[test]
    fn levels_are_taken_by_number_and_by_the_most() {
        let t = rustwx_fields::table().unwrap();
        let f = write("levels", &[("nCells", 3), ("nVertLevels", 2)], &[LAT, LON, ("theta", &["nCells", "nVertLevels"], "K", &[300., 310., 301., 311., 302., 312.])]);
        let b = Book::open(&f, "", None).unwrap();
        let at = |l: &str| read(t, &b, &Ask { level: l.into(), ..ask("theta") }, "").unwrap().values;
        let (t2, f2) = (rustwx_fields::table().unwrap(), write("aloft", &[("nCells", 3), ("nVertLevels", 2)], &[LAT, LON, ("temperature", &["nCells", "nVertLevels"], "K", &[300., 273.15, 301., 263.15, 302., 253.15])]));
        let b2 = Book::open(&f2, "", None).unwrap();
        let unit = |l: &str| read(t2, &b2, &Ask { level: l.into(), ..ask("temperature") }, "").unwrap().look.unit;
        assert_eq!((unit(""), unit("k2")), ("°F".to_owned(), "°C".to_owned()));
        std::fs::remove_file(f2).unwrap();
        assert_eq!(at("k1"), [300., 301., 302.]);
        assert_eq!(at("k2"), [310., 311., 312.]);
        assert_eq!(at("max"), [310., 311., 312.]);
        assert!(read(t, &b, &Ask { level: "850".into(), ..ask("theta") }, "").is_err());
        std::fs::remove_file(f).unwrap();
    }
    #[test]
    fn a_plain_list_of_cells_is_a_mesh() {
        let t = rustwx_fields::table().unwrap();
        let f = write("list", &[("cell", 3)], &[("lat", &["cell"], "degrees_north", &[28., 28.1, 28.2]), ("lon", &["cell"], "degrees_east", &[-80., -80.1, -80.2]), ("t2m", &["cell"], "K", &[300., 301., 302.])]);
        let got = read(t, &Book::open(&f, "", None).unwrap(), &ask("t2m"), "").unwrap();
        assert_eq!((got.place.len(), got.values.len()), (3, 3));
        std::fs::remove_file(f).unwrap();
    }
}

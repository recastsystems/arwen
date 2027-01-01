//! What a finished nest had: the strongest rotation at the ground, the lowest pressure, the strongest wind and updraft, the
//! vortices that lasted, and the swaths over the ground it passed ([`crate::swath`]).
//!
//! The strongest values are looked for [`EDGE`] cells inside the nest, because what its border makes is not the storm's, and
//! within [`NEAR_KM`] of the storm, because an outer nest holds its neighbours too. A file that cannot be read, or a field that is not in the files, leaves its number out; it stops nothing.

use std::collections::HashMap;

use netcrust::{NcSliceInfo, NcSliceInfoElem};
use rayon::prelude::*;
use serde_json::{Map, Value, json};

use crate::swath::Swath;

#[path = "words.rs"]
pub mod words;

/// Cells at the border of a nest in which nothing counts as the strongest.
pub const EDGE: usize = 25;
/// Rotation at the ground and updraft helicity are told as means over so many kilometres, so that nests of different spacing compare.
const MEAN_KM: f64 = 1.0;
/// The surroundings a dip of the pressure is measured against: wider than a vortex, narrower than the storm's own low.
const AROUND_KM: f64 = 10.0;
/// Farther from the storm's path than this a value is another storm's: the wind behind a storm and its strongest vortex lie
/// within some 12 km of its updraft.
const NEAR_KM: f64 = 15.0;
/// A vortex: so much rotation (1/s, that mean), for so long, so far from the next one.
const VORTEX: f32 = 0.02;
const VORTEX_S: i64 = 300;
const APART_KM: f64 = 3.0;
/// Files read at the same time.
const AT_ONCE: usize = 4;

/// One output time of a nest: what the sums need, one value per cell, rows from south to north.
pub struct Frame {
    pub time: i64,
    pub nx: usize,
    pub ny: usize,
    pub dx: f64,
    pub lat: Vec<f32>,
    pub lon: Vec<f32>,
    /// Rotation of the lowest level in the sense asked for, 1/s.
    pub spin: Option<Vec<f32>>,
    /// The same as a mean over a kilometre.
    pub mean: Option<Vec<f32>>,
    /// Wind of the lowest level and 10 m above ground, m/s; the latter the strongest since the output before where the file has it.
    pub low: Option<Vec<f32>>,
    pub ten: Option<Vec<f32>>,
    /// Sea-level pressure, hPa.
    pub sea: Option<Vec<f32>>,
    /// How far that lies below the mean of the [`AROUND_KM`] around it, hPa.
    pub dip: Option<Vec<f32>>,
    pub up: Option<Vec<f32>>,
    pub uh: Option<Vec<f32>>,
    pub hail: Option<Vec<f32>>,
    /// Height of the lowest level above the ground, m.
    pub first_m: Option<f64>,
    /// Where the storm is; nothing farther off than [`NEAR_KM`] counts.
    pub storm: Option<(f64, f64)>,
}

pub fn when(text: &str) -> Option<i64> {
    let n: Vec<i64> = text.split(|c: char| !c.is_ascii_digit()).filter(|p| !p.is_empty()).map(|p| p.parse().ok()).collect::<Option<_>>()?;
    let [y, m, d, h, min, s] = n.get(..6)?.try_into().ok()?;
    let (y, m) = if m > 2 { (y, m - 3) } else { (y - 1, m + 9) };
    let (era, of) = (y.div_euclid(400), y.rem_euclid(400));
    Some((era * 146_097 + of * 365 + of / 4 - of / 100 + (153 * m + 2) / 5 + d - 1 - 719_468) * 86_400 + h * 3600 + min * 60 + s)
}
pub fn said(time: i64) -> String {
    let (day, s) = (time.div_euclid(86_400) + 719_468, time.rem_euclid(86_400));
    let (era, of) = (day.div_euclid(146_097), day.rem_euclid(146_097));
    let y = (of - of / 1460 + of / 36_524 - of / 146_096) / 365;
    let of = of - (365 * y + y / 4 - y / 100);
    let m = (5 * of + 2) / 153;
    let (d, m, up) = (of - (153 * m + 2) / 5 + 1, if m < 10 { m + 3 } else { m - 9 }, i64::from(m >= 10));
    format!("{:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", y + era * 400 + up, s / 3600, s / 60 % 60, s % 60)
}

type File = netcrust::File;
fn slice(file: &File, name: &str, levels: Option<(usize, usize)>) -> Option<Vec<f32>> {
    let v = file.variable(name)?;
    let all = NcSliceInfoElem::Slice { start: 0, end: u64::MAX, step: 1 };
    let mut selections = vec![NcSliceInfoElem::Index(0)];
    if let Some((a, b)) = levels { selections.push(NcSliceInfoElem::Slice { start: a as u64, end: b as u64, step: 1 }) }
    selections.extend([all.clone(), all]);
    if v.ndim() != selections.len() { return None }
    let s = NcSliceInfo { selections };
    let got: Vec<f32> = match file.read_array_slice::<f32>(name, &s) {
        Ok(a) => a.iter().copied().collect(),
        Err(_) => file.read_array_f64_slice(name, &s).ok()?.into_values().into_iter().map(|v| v as f32).collect(),
    };
    Some(got)
}
fn number(file: &File, name: &str) -> Option<f64> { file.attribute(name)?.as_f64() }
fn time_of(file: &File, path: &str) -> Option<i64> {
    let tail = |s: &str| s.char_indices().rev().nth(18).and_then(|(k, _)| when(&s[k..]));
    file.read_strings("Times").ok().and_then(|t| t.first().and_then(|t| when(t))).or_else(|| tail(path.trim_end_matches(".nc")))
}

/// The mean over a square of so many cells; at the border over the part that is there.
pub fn mean(v: &[f32], nx: usize, ny: usize, cells: usize) -> Vec<f32> {
    let r = cells / 2;
    if r == 0 { return v.to_vec() }
    let run = |from: &dyn Fn(usize) -> f32, n: usize, put: &mut dyn FnMut(usize, f32)| {
        let mut sum = vec![0.0f64; n + 1];
        for k in 0..n { sum[k + 1] = sum[k] + f64::from(from(k)) }
        for k in 0..n { let (a, b) = (k.saturating_sub(r), (k + r + 1).min(n)); put(k, ((sum[b] - sum[a]) / (b - a) as f64) as f32) }
    };
    let mut rows = vec![0.0f32; nx * ny];
    for j in 0..ny { let (row, out) = (&v[j * nx..][..nx], &mut rows[j * nx..][..nx]); run(&|k| row[k], nx, &mut |k, m| out[k] = m) }
    let mut out = vec![0.0f32; nx * ny];
    for i in 0..nx { run(&|k| rows[k * nx + i], ny, &mut |k, m| out[k * nx + i] = m) }
    out
}
/// So many kilometres as an odd number of cells: a mean over an even number moves everything by half a cell.
fn odd(km: f64, dx: f64) -> usize { 2 * ((km * 1000.0 / dx - 1.0) / 2.0).round().max(0.0) as usize + 1 }

/// Vorticity from winds on the cells' sides, 1/s.
fn vorticity(u: &[f32], v: &[f32], nx: usize, ny: usize, dx: f64) -> Vec<f32> {
    let uc = |j: usize, i: usize| 0.5 * (u[j * (nx + 1) + i] + u[j * (nx + 1) + i + 1]);
    let vc = |j: usize, i: usize| 0.5 * (v[j * nx + i] + v[(j + 1) * nx + i]);
    let mut out = vec![0.0; nx * ny];
    for j in 0..ny {
        for i in 0..nx {
            let (w, e, s, n) = (i.saturating_sub(1), (i + 1).min(nx - 1), j.saturating_sub(1), (j + 1).min(ny - 1));
            out[j * nx + i] = (vc(j, e) - vc(j, w)) / ((e - w) as f64 * dx) as f32 - (uc(n, i) - uc(s, i)) / ((n - s) as f64 * dx) as f32;
        }
    }
    out
}

/// Sea-level pressure (hPa) from the lowest level's pressure, the way the maps of a grid finer than 2 km have it
/// ([`rw_mpas::mslp`]), before they smooth it.
fn sea_level(file: &File, cells: usize) -> Option<Vec<f32>> {
    use rw_mpas::mslp::{G, ground_pressure_pa, shuell_mslp_pa};
    let sum = |a: &str, b: &str, to: usize| -> Option<Vec<f64>> {
        let (a, b) = (slice(file, a, Some((0, to)))?, slice(file, b, Some((0, to)))?);
        Some(a.iter().zip(&b).map(|(a, b)| f64::from(*a) + f64::from(*b)).collect())
    };
    let (p, z) = (sum("P", "PB", 1)?, sum("PH", "PHB", 2)?);
    let (theta, wet) = (slice(file, "T", Some((0, 1)))?, slice(file, "QVAPOR", Some((0, 1)))?);
    let (weight, ground) = (slice(file, "PSFC", None)?, slice(file, "HGT", None)?);
    Some((0..cells).map(|c| {
        let (t, q) = ((f64::from(theta[c]) + 300.0) * (p[c] / 100_000.0).powf(2.0 / 7.0), f64::from(wet[c]));
        let foot = ground_pressure_pa(p[c], t, q, 0.5 * (z[cells + c] - z[c]) / G).unwrap_or(f64::from(weight[c]));
        (shuell_mslp_pa(foot, f64::from(ground[c]), t, q, 0.5 * (z[cells + c] + z[c]) / G) / 100.0) as f32
    }).collect())
}

/// The places of a file's cells only: what puts the files on one lattice.
pub struct Place { pub time: i64, pub nx: usize, pub ny: usize, pub dx: f64, pub lat: Vec<f32>, pub lon: Vec<f32>, pub ground: Option<Vec<f32>> }
fn place(path: &str) -> Option<Place> {
    let file = netcrust::open(path).ok()?;
    let (lat, lon) = (slice(&file, "XLAT", None)?, slice(&file, "XLONG", None)?);
    let shape = file.variable("XLAT")?.shape();
    Some(Place { time: time_of(&file, path)?, ny: shape[1], nx: shape[2], dx: number(&file, "DX")?, ground: slice(&file, "HGT", None).filter(|g| g.len() == lat.len()), lat, lon })
}

pub fn read(path: &str, sign: f32) -> Option<Frame> {
    let file = netcrust::open(path).ok()?;
    let p = place(path)?;
    let (nx, ny, cells, dx) = (p.nx, p.ny, p.nx * p.ny, p.dx);
    // Cyclones turn the other way south of the equator.
    let turn = if p.lat[cells / 2] < 0.0 { -sign } else { sign };
    let (u, v) = (slice(&file, "U", Some((0, 1))), slice(&file, "V", Some((0, 1))));
    let both = u.zip(v).filter(|(u, v)| u.len() == (nx + 1) * ny && v.len() == nx * (ny + 1));
    let spin = both.as_ref().map(|(u, v)| { let mut s = vorticity(u, v, nx, ny, p.dx); s.iter_mut().for_each(|s| *s *= turn); s });
    let low = both.map(|(u, v)| (0..cells).map(|c| { let (j, i) = (c / nx, c % nx); (0.5 * (u[j * (nx + 1) + i] + u[j * (nx + 1) + i + 1])).hypot(0.5 * (v[c] + v[c + nx])) }).collect::<Vec<f32>>());
    let flat = |name: &str| slice(&file, name, None).filter(|v| v.len() == cells);
    let now = flat("U10").zip(flat("V10")).map(|(u, v)| u.iter().zip(&v).map(|(u, v)| u.hypot(*v)).collect::<Vec<_>>());
    let larger = |a: Option<Vec<f32>>, b: Option<Vec<f32>>| match (a, b) { (Some(a), Some(b)) => Some(a.iter().zip(&b).map(|(a, b)| a.max(*b)).collect()), (a, b) => a.or(b) };
    let ten = larger(now, flat("WSPD10MAX"));
    // W_UP_MAX has every step but ends at 400 hPa, and the strongest updraft of a storm is often above that.
    let column = file.variable("W").and_then(|v| v.shape().get(1).copied()).and_then(|deep| slice(&file, "W", Some((0, deep)))).map(|w| {
        let mut most = vec![0.0f32; cells];
        for level in w.chunks_exact(cells) { for (m, w) in most.iter_mut().zip(level) { *m = m.max(*w) } }
        most
    });
    let up = larger(flat("W_UP_MAX"), column).filter(|v| v.iter().any(|v| *v > 0.0));
    let turned = |v: Vec<f32>| v.into_iter().map(|v| -v).collect::<Vec<f32>>();
    let uh = if sign > 0.0 { larger(flat("UP_HELI_MAX"), flat("UH25")) } else { larger(flat("UH25_MIN").map(turned), flat("UH25").map(turned)) };
    // One cell of a fine nest says little of a storm: helicity, like rotation, is told as the mean over a kilometre.
    let uh = uh.map(|v| mean(&v, nx, ny, odd(MEAN_KM, p.dx)));
    let hail = larger(flat("HAILCAST_DIAM_MAX"), flat("HAIL_DIAM_MAX")).filter(|v| v.iter().any(|v| *v > 0.0));
    let first_m = slice(&file, "PH", Some((0, 2))).zip(slice(&file, "PHB", Some((0, 2)))).map(|(a, b)| (0..cells).map(|c| f64::from(a[c + cells] + b[c + cells] - a[c] - b[c])).sum::<f64>() / cells as f64 / 9.81 * 0.5);
    let sea = sea_level(&file, cells);
    let dip = sea.as_ref().map(|p| mean(p, nx, ny, odd(AROUND_KM, dx)).iter().zip(p).map(|(m, p)| m - p).collect::<Vec<f32>>());
    Some(Frame { mean: spin.as_ref().map(|s| mean(s, nx, ny, odd(MEAN_KM, p.dx))), spin, low, ten, sea, dip, up, uh, hail, first_m, storm: None, time: p.time, nx, ny, dx: p.dx, lat: p.lat, lon: p.lon })
}

impl Frame {
    fn border(&self) -> usize { EDGE.min(self.nx.min(self.ny) / 4) }
    /// The cell with the largest value away from the border and near the storm.
    fn largest(&self, v: &[f32]) -> Option<(usize, f32)> {
        let e = self.border();
        (e..self.ny - e).flat_map(|j| (e..self.nx - e).map(move |i| j * self.nx + i)).map(|c| (c, v[c])).filter(|c| c.1.is_finite() && self.off(c.0).is_none_or(|km| km <= NEAR_KM)).max_by(|a, b| a.1.total_cmp(&b.1))
    }
    /// Kilometres from the storm.
    fn off(&self, c: usize) -> Option<f64> {
        let (lat, lon) = self.storm?;
        let east = (f64::from(self.lon[c]) - lon + 540.0).rem_euclid(360.0) - 180.0;
        Some((east * lat.to_radians().cos()).hypot(f64::from(self.lat[c]) - lat) * 111.2)
    }
    fn at(&self, c: usize) -> (f64, f64) { (f64::from(self.lat[c]), f64::from(self.lon[c])) }
}

fn round(v: f64, digits: i32) -> Value { let k = 10f64.powi(digits); json!((v * k).round() / k) }

/// A largest value of the run with its time, its place and how far (km) that is from the storm.
struct Best { value: f32, time: i64, at: (f64, f64), more: [f64; 2], off: Option<f64> }
fn better(best: &mut Option<Best>, value: f32, make: impl FnOnce() -> Best) { if best.as_ref().is_none_or(|b| value > b.value) { *best = Some(make()) } }
fn told(b: &Best, into: &mut Map<String, Value>) {
    into.insert("time".into(), json!(said(b.time)));
    into.insert("lat".into(), round(b.at.0, 4));
    into.insert("lon".into(), round(b.at.1, 4));
    into.insert("words".into(), json!(words::place(b.at.0, b.at.1)));
    if let Some(km) = b.off { into.insert("from_storm_km".into(), round(km, 1)); }
}

/// The strongest vortex: the largest mean over a kilometre, and the largest single value within a kilometre of it.
fn strongest(best: &mut Option<Best>, f: &Frame, mean: &[f32], spin: &[f32]) {
    let Some((c, v)) = f.largest(mean) else { return };
    better(best, v, || {
        let r = (1000.0 / f.dx).round() as usize;
        let (j, i) = (c / f.nx, c % f.nx);
        let raw = (j.saturating_sub(r)..(j + r + 1).min(f.ny)).flat_map(|j| spin[j * f.nx..][i.saturating_sub(r)..(i + r + 1).min(f.nx)].iter().copied()).fold(0.0, f32::max);
        let edge = j.min(i).min(f.ny - 1 - j).min(f.nx - 1 - i) as f64 * f.dx / 1000.0;
        Best { value: v, time: f.time, at: f.at(c), more: [f64::from(raw), edge], off: f.off(c) }
    });
}
fn vortex(b: &Best) -> Value {
    let mut m = Map::new();
    m.insert("mean_1km_per_s".into(), round(f64::from(b.value), 3));
    m.insert("raw_per_s".into(), round(b.more[0], 3));
    told(b, &mut m);
    m.insert("edge_km".into(), round(b.more[1], 1));
    Value::Object(m)
}

/// A vortex on its way: time, rotation, latitude, longitude.
type Step = (i64, f32, f64, f64);
/// The vortices of one time, strongest first.
fn found(f: &Frame) -> Vec<Step> {
    let Some(m) = &f.mean else { return Vec::new() };
    let mut left = m.clone();
    let near = (APART_KM * 1000.0 / f.dx).round() as usize;
    let mut out = Vec::new();
    while out.len() < 6 {
        let Some((c, v)) = f.largest(&left).filter(|b| b.1 >= 0.5 * VORTEX) else { break };
        out.push((f.time, v, f.at(c).0, f.at(c).1));
        let (j, i) = (c / f.nx, c % f.nx);
        for j in j.saturating_sub(near)..(j + near + 1).min(f.ny) { left[j * f.nx..][i.saturating_sub(near)..(i + near + 1).min(f.nx)].fill(0.0) }
    }
    out
}
/// Where a vortex would be by now, moving on as in the four minutes before.
fn moved_on(track: &[Step], time: i64) -> (f64, f64) {
    let last = track[track.len() - 1];
    let first = track.iter().find(|s| last.0 - s.0 <= 240).unwrap_or(&last);
    let k = if last.0 - first.0 >= 60 { (time - last.0) as f64 / (last.0 - first.0) as f64 } else { 0.0 };
    (last.2 + k * (last.2 - first.2), last.3 + k * (last.3 - first.3))
}
fn follow(tracks: &mut Vec<Vec<Step>>, steps: Vec<Step>) {
    for s in steps {
        // The vortex that would be nearest by now, not the one that was last seen nearest: a strong one passes places where a
        // weak one was a few minutes ago.
        let next = tracks.iter().enumerate().filter_map(|(k, t)| {
            let last = t[t.len() - 1];
            let gone = s.0 - last.0;
            let reach = 1.0 + 0.04 * gone as f64;
            (gone > 0 && gone <= 240 && words::way((last.2, last.3), (s.2, s.3)).0 <= reach).then(|| (k, words::way(moved_on(t, s.0), (s.2, s.3)).0))
        }).min_by(|a, b| a.1.total_cmp(&b.1));
        match next { Some((k, _)) => tracks[k].push(s), None => tracks.push(vec![s]) }
    }
}

/// Where a path is at a time; before its first and after its last point it stays there.
fn spot(path: &[(i64, f64, f64)], t: i64) -> Option<(f64, f64)> {
    let k = path.partition_point(|p| p.0 <= t);
    let (a, b) = (path.get(k.max(1) - 1)?, path.get(k.min(path.len() - 1))?);
    let g = if b.0 > a.0 { ((t - a.0) as f64 / (b.0 - a.0) as f64).clamp(0.0, 1.0) } else { 0.0 };
    Some((a.1 + g * (b.1 - a.1), a.2 + g * ((b.2 - a.2 + 540.0).rem_euclid(360.0) - 180.0)))
}

pub fn run(request: &Value) -> Result<Value, String> {
    let list = |key: &str| request[key].as_array().cloned().unwrap_or_default();
    let files: Vec<String> = list("files").iter().filter_map(|f| f.as_str().map(str::to_owned)).collect();
    if files.is_empty() { return Err("no files are named".into()) }
    let sign = if request["sign"].as_f64().unwrap_or(1.0) < 0.0 { -1.0 } else { 1.0 };
    let settle = request["settle_s"].as_i64().unwrap_or(60);
    let path: Vec<(i64, f64, f64)> = list("path").iter().filter_map(|p| Some((when(p[0].as_str()?)?, p[1].as_f64()?, p[2].as_f64()?))).collect();
    // Where the storm was in this nest, as the nest followed it; without that its path.
    let storm: Vec<(i64, f64, f64)> = list("storm").iter().filter_map(|p| Some((when(p[0].as_str()?)?, p[1].as_f64()?, p[2].as_f64()?))).collect();
    let storm = if storm.is_empty() { path.clone() } else { storm };
    let pool = rayon::ThreadPoolBuilder::new().num_threads(AT_ONCE).build().map_err(|e| e.to_string())?;
    let mut places: Vec<(String, Place)> = pool.install(|| files.par_iter().filter_map(|f| Some((f.clone(), place(f)?))).collect());
    places.sort_by_key(|p| p.1.time);
    places.dedup_by_key(|p| p.1.time);
    if places.is_empty() { return Err(format!("none of the {} files can be read", files.len())) }
    let (first, last) = (places[0].1.time, places[places.len() - 1].1.time);
    let dx = places[0].1.dx;
    let mut ground = request["swaths"].as_str().map(|_| Swath::over(places.iter().map(|p| &p.1), path)).transpose();
    let read_files: Vec<String> = places.into_iter().map(|p| p.0).collect();

    // The strongest vortex that turns as the storm does, and the strongest that turns the other way: a map shows both.
    let mut against: Option<Best> = None;
    let (mut rotation, mut pressure, mut wind, mut ten, mut up, mut uh, mut hail): (Option<Best>, Option<Best>, Option<Best>, Option<Best>, Option<Best>, Option<Best>, Option<Best>) = Default::default();
    let mut tracks: Vec<Vec<Step>> = Vec::new();
    let mut height = None;
    let mut done = 0;
    for some in read_files.chunks(AT_ONCE) {
        let frames: Vec<Option<Frame>> = pool.install(|| some.par_iter().map(|f| read(f, sign)).collect());
        for mut f in frames.into_iter().flatten() {
            done += 1;
            f.storm = spot(&storm, f.time);
            // What a nest begins with is the coarser run's, and its pressure needs a moment before it is its own: the strongest
            // values are looked for after that.
            let own = f.time - first > settle || first == last;
            if !own { (f.sea, f.dip) = (None, None) }
            height = height.or(f.first_m);
            if let (Some(m), Some(s)) = (&f.mean, &f.spin) {
                if own {
                    strongest(&mut rotation, &f, m, s);
                    let back = |v: &[f32]| v.iter().map(|v| -v).collect::<Vec<f32>>();
                    strongest(&mut against, &f, &back(m), &back(s));
                }
                follow(&mut tracks, found(&f));
            }
            // The storm's lowest pressure is its deepest dip: the plain minimum follows the weather map as it rises and falls.
            if let (Some(p), Some(dip)) = (&f.sea, &f.dip) {
                if let Some((c, v)) = f.largest(dip) { better(&mut pressure, v, || Best { value: v, time: f.time, at: f.at(c), more: [f64::from(p[c]), 0.0], off: f.off(c) }) }
            }
            for (field, best) in [(&f.low, &mut wind), (&f.ten, &mut ten), (&f.up, &mut up), (&f.uh, &mut uh), (&f.hail, &mut hail)] {
                if let Some((c, v)) = field.as_ref().filter(|_| own).and_then(|v| f.largest(v)) { better(best, v, || Best { value: v, time: f.time, at: f.at(c), more: [0.0; 2], off: f.off(c) }) }
            }
            if let Ok(Some(ground)) = &mut ground { ground.add(f) }
        }
        eprintln!("PROGRESS {done} of {}", read_files.len());
    }
    if done == 0 { return Err("the files hold no winds and no pressure".into()) }

    let mut out: HashMap<&str, Value> = HashMap::new();
    if let Some(b) = &rotation { out.insert("rotation", vortex(b)); }
    if let Some(b) = &against { out.insert("rotation_other_way", vortex(b)); }
    if let Some(b) = &pressure {
        let mut m = Map::new();
        m.insert("lowest_sea_level_hpa".into(), round(b.more[0], 1));
        m.insert("below_surroundings_hpa".into(), round(f64::from(b.value), 1));
        told(b, &mut m);
        out.insert("pressure", Value::Object(m));
    }
    if let Some(b) = wind.as_ref().or(ten.as_ref()) {
        let mut m = Map::new();
        m.insert("lowest_level_ms".into(), wind.as_ref().map_or(Value::Null, |b| round(f64::from(b.value), 1)));
        m.insert("ten_m_ms".into(), ten.as_ref().map_or(Value::Null, |b| round(f64::from(b.value), 1)));
        told(b, &mut m);
        out.insert("wind", Value::Object(m));
    }
    if let Some(b) = &up {
        let mut m = Map::new();
        m.insert("ms".into(), round(f64::from(b.value), 1));
        told(b, &mut m);
        out.insert("updraft", Value::Object(m));
    }
    let mut lasting: Vec<(f32, Vec<Step>)> = tracks.into_iter().filter(|t| t[t.len() - 1].0 - t[0].0 >= VORTEX_S).map(|t| (t.iter().map(|s| s.1).fold(0.0, f32::max), t)).filter(|t| t.0 >= VORTEX).collect();
    lasting.sort_by(|a, b| b.0.total_cmp(&a.0));
    let vortices: Vec<Value> = lasting.iter().map(|(peak, t)| json!({
        "first": said(t[0].0), "last": said(t[t.len() - 1].0), "mean_1km_per_s": round(f64::from(*peak), 3),
        "path": t.iter().map(|s| json!([said(s.0), round(s.2, 4), round(s.3, 4), round(f64::from(s.1), 3)])).collect::<Vec<_>>(),
    })).collect();
    let (swaths, why) = match (request["swaths"].as_str(), ground) {
        (Some(file), Ok(Some(ground))) => match ground.write(file) { Ok(()) => (json!(file), Value::Null), Err(e) => (Value::Null, json!(e)) },
        (Some(_), Err(e)) => (Value::Null, json!(e)),
        _ => (Value::Null, Value::Null),
    };
    let mut answer = json!({
        "stage": request["stage"], "dx_m": round(dx, 1), "files": done, "files_named": files.len(), "first": said(first), "last": said(last),
        "lowest_level_m": height.map_or(Value::Null, |h| round(h, 0)),
        "uh_2_5km_m2s2": uh.map_or(Value::Null, |b| round(f64::from(b.value), 0)),
        "hail_mm": hail.map_or(Value::Null, |b| round(f64::from(b.value), 0)),
        "vortices": vortices, "swaths": swaths,
    });
    for key in ["rotation", "rotation_other_way", "pressure", "wind", "updraft"] { answer[key] = out.remove(key).unwrap_or(Value::Null) }
    if !why.is_null() { answer["swaths_missing"] = why }
    Ok(answer)
}

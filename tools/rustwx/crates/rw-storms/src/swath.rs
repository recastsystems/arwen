//! What passed over the ground while a nest followed its storm: the largest value of every place, on the nest's own lattice
//! over its whole way.
//!
//! A vortex moves many of its own cells between two outputs, and the largest value of the outputs alone would be a row of
//! dots. Between two outputs the fields are carried along with the storm and passed from the one to the other: that fills
//! the way in between and never makes a value stronger than the files have.

use netcdf_writer::{AttrValue, NcFormat, NcType, NcWriter, Schema, VarData};

use crate::sum::{Frame, Place, said};

/// Cells at the border of a nest that are the coarser run's more than its own.
const RIM: usize = 5;
/// Outputs farther apart than this are not joined.
const JOIN_S: i64 = 130;
/// A place no nest has passed.
const BARE: f32 = 9.969_21e36;

pub struct Swath {
    /// Where every output lies on the lattice, by its time.
    at: Vec<(i64, i64, i64)>,
    nx: usize,
    ny: usize,
    dx: f64,
    lat: Vec<f32>,
    lon: Vec<f32>,
    path: Vec<(i64, f64, f64)>,
    rotation: Vec<f32>,
    when: Vec<f64>,
    wind: Vec<f32>,
    sea: Vec<f32>,
    dip: Vec<f32>,
    ground: Vec<f32>,
    uh: Vec<f32>,
    before: Option<Frame>,
    first: i64,
    last: i64,
}

/// Where a place lies on a grid of latitudes and longitudes, in cells from its south-west corner; also beyond its border.
fn cell(lat: &[f32], lon: &[f32], nx: usize, ny: usize, at: (f64, f64)) -> Option<(f64, f64)> {
    let turn = |d: f64| (d + 540.0).rem_euclid(360.0) - 180.0;
    let (mut x, mut y) = (nx as f64 / 2.0, ny as f64 / 2.0);
    for _ in 0..40 {
        let (i, j) = ((x.floor().max(0.0) as usize).min(nx - 2), (y.floor().max(0.0) as usize).min(ny - 2));
        let c = j * nx + i;
        let v = |k: usize| (f64::from(lat[k]), f64::from(lon[k]));
        let (o, e, n) = (v(c), v(c + 1), v(c + nx));
        let (ax, bx, ay, by) = (turn(e.1 - o.1), turn(n.1 - o.1), e.0 - o.0, n.0 - o.0);
        let (dx, dy) = (turn(at.1 - o.1), at.0 - o.0);
        let det = ax * by - bx * ay;
        if det.abs() < 1e-14 { return None }
        let (nxt, nyt) = (i as f64 + (dx * by - bx * dy) / det, j as f64 + (ax * dy - ay * dx) / det);
        let step = (nxt - x).abs().max((nyt - y).abs());
        (x, y) = (nxt, nyt);
        if step < 1e-3 { return Some((x, y)) }
    }
    Some((x, y))
}

/// A smooth surface through the places that are known, for those no nest covered: a polynomial of the fourth degree.
struct Surface { c: Vec<f64>, mid: (f64, f64), half: f64 }
impl Surface {
    fn terms(x: f64, y: f64) -> [f64; 15] {
        let mut t = [0.0; 15];
        let mut n = 0;
        for d in 0..5 { for k in 0..=d { t[n] = x.powi(d - k) * y.powi(k); n += 1 } }
        t
    }
    fn of(points: &[(f64, f64, f64)], mid: (f64, f64), half: f64) -> Self {
        let mut a = vec![[0.0f64; 16]; 15];
        for p in points {
            let t = Self::terms((p.0 - mid.0) / half, (p.1 - mid.1) / half);
            for r in 0..15 { for c in 0..15 { a[r][c] += t[r] * t[c] } a[r][15] += t[r] * p.2 }
        }
        for r in 0..15 { a[r][r] += 1e-12 * points.len() as f64 }
        for k in 0..15 {
            let best = (k..15).max_by(|p, q| a[*p][k].abs().total_cmp(&a[*q][k].abs())).unwrap_or(k);
            a.swap(k, best);
            for r in 0..15 { if r != k { let f = a[r][k] / a[k][k]; for c in k..16 { let v = a[k][c]; a[r][c] -= f * v } } }
        }
        Self { c: (0..15).map(|k| a[k][15] / a[k][k]).collect(), mid, half }
    }
    fn at(&self, x: f64, y: f64) -> f64 { Self::terms((x - self.mid.0) / self.half, (y - self.mid.1) / self.half).iter().zip(&self.c).map(|(t, c)| t * c).sum() }
}

/// How many cells the grid of `p` lies east and north of the grid of `l`, taken at a place inside both. Beyond the border of a
/// grid `cell` goes on in the straight line of one cell, and the rounding of the files' places grows with every cell of the way.
fn shift(l: &Place, p: &Place) -> Option<(f64, f64)> {
    let inside = |x: f64, y: f64| x.min(y).min((l.nx - 1) as f64 - x).min((l.ny - 1) as f64 - y);
    let (e, n) = (p.nx - 1, p.ny - 1);
    [(e / 2, n / 2), (0, 0), (e, 0), (0, n), (e, n)].into_iter().filter_map(|(i, j)| {
        let c = j * p.nx + i;
        let (x, y) = cell(&l.lat, &l.lon, l.nx, l.ny, (f64::from(p.lat[c]), f64::from(p.lon[c])))?;
        Some((inside(x, y), (x - i as f64, y - j as f64)))
    }).max_by(|a, b| a.0.total_cmp(&b.0)).map(|a| a.1)
}

impl Swath {
    pub fn over<'a>(places: impl Iterator<Item = &'a Place>, path: Vec<(i64, f64, f64)>) -> Result<Self, String> {
        let mut at: Vec<(i64, i64, i64)> = Vec::new();
        let mut last: Option<&Place> = None;
        let (mut west, mut south, mut east, mut north) = (0i64, 0i64, 0i64, 0i64);
        let mut kept: Vec<(&Place, i64, i64)> = Vec::new();
        for p in places {
            let (mut i, mut j) = (0, 0);
            if let Some(l) = last {
                if (p.dx - l.dx).abs() > 0.01 * l.dx { return Err("the files are not of one nest: their spacing differs".into()) }
                let (x, y) = shift(l, p).ok_or("the files give no places")?;
                if (x - x.round()).abs() > 0.2 || (y - y.round()).abs() > 0.2 { return Err(format!("the nest of {} does not lie on the cells of the one before it", said(p.time))) }
                let b = at[at.len() - 1];
                (i, j) = (b.1 + x.round() as i64, b.2 + y.round() as i64);
            }
            at.push((p.time, i, j));
            (west, south, east, north) = (west.min(i), south.min(j), east.max(i + p.nx as i64), north.max(j + p.ny as i64));
            kept.push((p, i, j));
            last = Some(p);
        }
        let (nx, ny) = ((east - west) as usize, (north - south) as usize);
        if nx * ny > 60_000_000 { return Err(format!("the way of the nest is {nx} x {ny} cells, more than one map holds")) }
        for a in &mut at { a.1 -= west; a.2 -= south }
        let (mut lat, mut lon, mut ground) = (vec![f32::NAN; nx * ny], vec![f32::NAN; nx * ny], vec![BARE; nx * ny]);
        for (p, i, j) in &kept {
            let (i, j) = ((i - west) as usize, (j - south) as usize);
            if let Some(g) = &p.ground { for r in 0..p.ny { ground[(j + r) * nx + i..][..p.nx].copy_from_slice(&g[r * p.nx..][..p.nx]) } }
            for r in 0..p.ny { lat[(j + r) * nx + i..][..p.nx].copy_from_slice(&p.lat[r * p.nx..][..p.nx]); lon[(j + r) * nx + i..][..p.nx].copy_from_slice(&p.lon[r * p.nx..][..p.nx]) }
        }
        if lat.iter().any(|v| v.is_nan()) {
            let from = lon.iter().copied().find(|v| v.is_finite()).map_or(0.0, f64::from);
            let turn = |d: f64| (d + 540.0).rem_euclid(360.0) - 180.0;
            let every = (nx * ny / 40_000).max(1);
            let known: Vec<usize> = (0..nx * ny).filter(|c| lat[*c].is_finite()).step_by(every).collect();
            let (mid, half) = ((nx as f64 / 2.0, ny as f64 / 2.0), nx.max(ny) as f64 / 2.0);
            let part = |v: &dyn Fn(usize) -> f64| Surface::of(&known.iter().map(|c| ((c % nx) as f64, (c / nx) as f64, v(*c))).collect::<Vec<_>>(), mid, half);
            let (a, b) = (part(&|c| f64::from(lat[c])), part(&|c| turn(f64::from(lon[c]) - from)));
            for c in 0..nx * ny {
                if lat[c].is_nan() { let (x, y) = ((c % nx) as f64, (c / nx) as f64); lat[c] = a.at(x, y) as f32; lon[c] = turn(from + b.at(x, y)) as f32 }
            }
        }
        let n = nx * ny;
        let (first, end) = (at.first().map_or(0, |a| a.0), at.last().map_or(0, |a| a.0));
        Ok(Self { at, nx, ny, dx: last.map_or(0.0, |p| p.dx), lat, lon, path, rotation: vec![BARE; n], when: vec![f64::from(BARE); n], wind: vec![BARE; n], sea: vec![BARE; n], dip: vec![BARE; n], ground, uh: vec![BARE; n], before: None, first, last: end })
    }
    /// How far the storm goes between two times, in cells of the lattice.
    fn way(&self, f: &Frame, from: i64, to: i64) -> Option<(f64, f64)> {
        let spot = |t: i64| {
            let k = self.path.partition_point(|p| p.0 <= t);
            let (a, b) = (self.path.get(k.checked_sub(1)?)?, self.path.get(k));
            let Some(b) = b else { return (a.0 == t).then_some((a.1, a.2)) };
            let g = (t - a.0) as f64 / (b.0 - a.0) as f64;
            Some((a.1 + g * (b.1 - a.1), a.2 + g * (b.2 - a.2)))
        };
        let (a, b) = (cell(&f.lat, &f.lon, f.nx, f.ny, spot(from)?)?, cell(&f.lat, &f.lon, f.nx, f.ny, spot(to)?)?);
        Some((b.0 - a.0, b.1 - a.1))
    }
    pub fn add(&mut self, f: Frame) {
        let find = |t: i64| self.at.iter().find(|a| a.0 == t).map(|a| (a.1, a.2));
        let Some(here) = find(f.time) else { return };
        let joined = self.before.take().and_then(|b| {
            let there = find(b.time)?;
            (f.time - b.time <= JOIN_S).then_some(())?;
            let way = self.way(&b, b.time, f.time)?;
            Some((b, there, way))
        });
        if let Some((b, there, way)) = &joined {
            let steps = (way.0.abs().max(way.1.abs()).ceil() as usize).clamp(1, 60);
            for k in 1..steps {
                let g = k as f64 / steps as f64;
                self.lay(Some((b, *there, (g * way.0, g * way.1), 1.0 - g as f32)), (&f, here, ((g - 1.0) * way.0, (g - 1.0) * way.1), g as f32), b.time + (g * (f.time - b.time) as f64) as i64);
            }
        }
        self.lay(None, (&f, here, (0.0, 0.0), 1.0), f.time);
        // The files' own largest value since the output before needs no joining.
        if let Some(uh) = &f.uh {
            for j in RIM..f.ny - RIM { for i in RIM..f.nx - RIM {
                let c = (j as i64 + here.1) as usize * self.nx + (i as i64 + here.0) as usize;
                let v = uh[j * f.nx + i];
                if v.is_finite() && (self.uh[c] == BARE || v > self.uh[c]) { self.uh[c] = v }
            } }
        }
        self.before = Some(f);
    }
    /// One moment onto the ground: an output, or two carried to the same moment and mixed.
    #[allow(clippy::type_complexity)]
    fn lay(&mut self, a: Option<(&Frame, (i64, i64), (f64, f64), f32)>, b: (&Frame, (i64, i64), (f64, f64), f32), time: i64) {
        let (nx, ny) = (self.nx, self.ny);
        // The part of the lattice this moment covers.
        let span = |f: &Frame, o: (i64, i64), s: (f64, f64)| {
            let (x, y) = (o.0 as f64 + s.0 + RIM as f64, o.1 as f64 + s.1 + RIM as f64);
            [x.ceil().max(0.0) as usize, y.ceil().max(0.0) as usize, ((x + (f.nx - 1 - 2 * RIM) as f64).floor().max(0.0) as usize + 1).min(nx), ((y + (f.ny - 1 - 2 * RIM) as f64).floor().max(0.0) as usize + 1).min(ny)]
        };
        let mut r = span(b.0, b.1, b.2);
        if let Some(a) = &a { let q = span(a.0, a.1, a.2); r = [r[0].max(q[0]), r[1].max(q[1]), r[2].min(q[2]), r[3].min(q[3])] }
        // The value of a frame at a place of the lattice, between its cells.
        let value = |f: &Frame, v: &[f32], o: (i64, i64), s: (f64, f64), i: usize, j: usize| -> f32 {
            let (x, y) = (i as f64 - o.0 as f64 - s.0, j as f64 - o.1 as f64 - s.1);
            let (p, q) = ((x as usize).min(f.nx - 2), (y as usize).min(f.ny - 2));
            let (g, h) = ((x - p as f64) as f32, (y - q as f64) as f32);
            let c = q * f.nx + p;
            (v[c] * (1.0 - g) + v[c + 1] * g) * (1.0 - h) + (v[c + f.nx] * (1.0 - g) + v[c + f.nx + 1] * g) * h
        };
        type Pick = fn(&Frame) -> Option<&Vec<f32>>;
        let picks: [Pick; 4] = [|f| f.mean.as_ref(), |f| f.ten.as_ref(), |f| f.sea.as_ref(), |f| f.dip.as_ref()];
        for (k, pick) in picks.into_iter().enumerate() {
            let Some(vb) = pick(b.0) else { continue };
            let va = match &a { Some(a) => match pick(a.0) { Some(v) => Some(v), None => continue }, None => None };
            let field = match k { 0 => &mut self.rotation, 1 => &mut self.wind, 2 => &mut self.sea, _ => &mut self.dip };
            for j in r[1]..r[3] {
                for i in r[0]..r[2] {
                    let mut v = b.3 * value(b.0, vb, b.1, b.2, i, j);
                    if let (Some(a), Some(va)) = (&a, va) { v += a.3 * value(a.0, va, a.1, a.2, i, j) }
                    let c = j * nx + i;
                    if v.is_finite() && (field[c] == BARE || if k == 2 { v < field[c] } else { v > field[c] }) {
                        field[c] = v;
                        if k == 0 { self.when[c] = time as f64 }
                    }
                }
            }
        }
    }
    pub fn write(&self, path: &str) -> Result<(), String> {
        let bad = |e: netcdf_writer::NcWriteError| format!("{path}: {e}");
        let text = |t: &str| AttrValue::Text(t.to_owned());
        let mut s = Schema::new(NcFormat::Offset64);
        // One time, the last: the values hold from the first output to it.
        let at = s.def_dim("time", 1, false).map_err(bad)?;
        let y = s.def_dim("y", self.ny, false).map_err(bad)?;
        let x = s.def_dim("x", self.nx, false).map_err(bad)?;
        for (k, v) in [("Conventions", "CF-1.8"), ("title", "What passed over the ground while the nest followed its storm"), ("time_coverage_start", &said(self.first)), ("time_coverage_end", &said(self.last))] { s.put_global_attr(k, text(v)).map_err(bad)? }
        s.put_global_attr("DX", AttrValue::Floats(vec![self.dx as f32])).map_err(bad)?;
        let clock = s.def_var("time", NcType::Double, &[at]).map_err(bad)?;
        for (k, t) in [("units", "seconds since 1970-01-01 00:00:00"), ("standard_name", "time"), ("axis", "T")] { s.put_var_attr(clock, k, text(t)).map_err(bad)? }
        let mut ids = Vec::new();
        for (name, units, standard, long) in [("lat", "degrees_north", "latitude", "latitude"), ("lon", "degrees_east", "longitude", "longitude")] {
            let v = s.def_var(name, NcType::Float, &[y, x]).map_err(bad)?;
            for (k, t) in [("units", units), ("standard_name", standard), ("long_name", long)] { s.put_var_attr(v, k, text(t)).map_err(bad)? }
            ids.push(v);
        }
        for (name, units, long) in [
            ("rotation_max", "s-1", "strongest rotation of the lowest level, mean over 1 km"),
            ("wind_max", "m s-1", "strongest wind 10 m above ground"),
            ("pressure_min", "hPa", "lowest sea-level pressure"),
            ("pressure_dip_max", "hPa", "deepest dip of the sea-level pressure below the mean of the 10 km around it"),
            ("uh_max", "m2 s-2", "largest updraft helicity 2-5 km"),
        ] {
            let v = s.def_var(name, NcType::Float, &[at, y, x]).map_err(bad)?;
            for (k, t) in [("units", units), ("long_name", long), ("coordinates", "lat lon")] { s.put_var_attr(v, k, text(t)).map_err(bad)? }
            s.put_var_attr(v, "_FillValue", AttrValue::Floats(vec![BARE])).map_err(bad)?;
            ids.push(v);
        }
        let v = s.def_var("ground_m", NcType::Float, &[at, y, x]).map_err(bad)?;
        for (k, t) in [("units", "m"), ("long_name", "height of the nest's ground above the sea"), ("coordinates", "lat lon")] { s.put_var_attr(v, k, text(t)).map_err(bad)? }
        s.put_var_attr(v, "_FillValue", AttrValue::Floats(vec![BARE])).map_err(bad)?;
        ids.push(v);
        let v = s.def_var("time_of_rotation_max", NcType::Double, &[at, y, x]).map_err(bad)?;
        for (k, t) in [("units", "seconds since 1970-01-01 00:00:00"), ("long_name", "time of the strongest rotation of the lowest level"), ("coordinates", "lat lon")] { s.put_var_attr(v, k, text(t)).map_err(bad)? }
        s.put_var_attr(v, "_FillValue", AttrValue::Doubles(vec![f64::from(BARE)])).map_err(bad)?;
        ids.push(v);
        // Whole or not at all: a reader never meets half a file.
        let part = format!("{path}.part");
        let mut w = NcWriter::create(&part, s).map_err(bad)?;
        for (id, v) in ids.iter().zip([&self.lat, &self.lon, &self.rotation, &self.wind, &self.sea, &self.dip, &self.uh, &self.ground]) { w.write_var(*id, VarData::F32(v)).map_err(bad)? }
        w.write_var(ids[8], VarData::F64(&self.when)).map_err(bad)?;
        w.write_var(clock, VarData::F64(&[self.last as f64])).map_err(bad)?;
        w.finish().map_err(bad)?;
        std::fs::rename(&part, path).map_err(|e| format!("{path}: {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A nest of 111 m whose south-west cell lies `i`, `j` cells from a fixed place, with the places as the files keep them.
    fn nest(time: i64, i: i64, j: i64) -> Place {
        let (nx, ny) = (408usize, 408usize);
        let (mut lat, mut lon) = (Vec::new(), Vec::new());
        for r in 0..ny { for c in 0..nx {
            let (x, y) = ((c as i64 + i) as f64 * 111.1, (r as i64 + j) as f64 * 111.1);
            let north = 34.68 + y / 111_200.0 - x * x * 1e-13;
            lat.push(north as f32);
            lon.push((-100.53 + x / (111_200.0 * north.to_radians().cos())) as f32);
        } }
        Place { time, nx, ny, dx: 111.1, lat, lon, ground: None }
    }

    #[test]
    fn a_nest_that_goes_any_way_stays_on_its_cells() {
        for (i, j) in [(0, 0), (15, -24), (30, 12), (-30, 12), (-57, -48), (90, -75), (-120, 6), (3, -141), (-150, -150)] {
            let ground = Swath::over([nest(0, 300, 200), nest(30, 300 + i, 200 + j)].iter(), Vec::new()).unwrap_or_else(|e| panic!("moved by {i}, {j}: {e}"));
            assert_eq!((ground.at[1].1 - ground.at[0].1, ground.at[1].2 - ground.at[0].2), (i, j));
        }
    }
}

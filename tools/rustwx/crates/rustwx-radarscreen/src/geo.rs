//! The map lines of the screen: one small packed file of public domain lines (tools/pack_geo.py makes it), read whole
//! and cut to the view by each line's own box. Also the projection.
use std::path::{Path, PathBuf};

pub const EARTH_KM: f64 = 6371.0;
pub const MILE_KM: f64 = 1.609344;

/// Azimuthal equidistant about a point: distance and bearing from the radar are true, so rings are circles.
#[derive(Clone, Copy, Debug)]
pub struct Proj {
    pub lat0: f64,
    pub lon0: f64,
    sin0: f64,
    cos0: f64,
}
impl Proj {
    pub fn new(lat0: f64, lon0: f64) -> Self {
        let (sin0, cos0) = lat0.to_radians().sin_cos();
        Self { lat0, lon0, sin0, cos0 }
    }
    /// Kilometres east and north of the centre.
    pub fn fwd(&self, lat: f64, lon: f64) -> (f64, f64) {
        let (s, c) = lat.to_radians().sin_cos();
        let (sl, cl) = (lon - self.lon0).to_radians().sin_cos();
        let e = c * sl;
        let n = self.cos0 * s - self.sin0 * c * cl;
        let u = self.sin0 * s + self.cos0 * c * cl;
        let h = e.hypot(n);
        if h < 1e-12 { return (0.0, 0.0); }
        let k = EARTH_KM * h.atan2(u) / h;
        (e * k, n * k)
    }
    pub fn inv(&self, x: f64, y: f64) -> (f64, f64) {
        let r = x.hypot(y);
        if r < 1e-9 { return (self.lat0, self.lon0); }
        let (s, c) = (r / EARTH_KM).sin_cos();
        let lat = (c * self.sin0 + y * s * self.cos0 / r).clamp(-1.0, 1.0).asin();
        let lon = (x * s).atan2(r * self.cos0 * c - y * self.sin0 * s);
        (lat.to_degrees(), self.lon0 + lon.to_degrees())
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Layer { County = 0, State = 1, Coast = 2, Foreign = 3, Interstate = 4, Highway = 5, StateRoad = 6, Lake = 7, Border = 8, GreatLake = 9, Bay = 10 }

struct Line { layer: u8, label: (u32, u8), first: u32, x0: i32, y0: i32, bbox: [i32; 4], n: u32 }
#[derive(Clone)]
pub struct Place { pub county: bool, pub pop: u32, pub lon: f64, pub lat: f64, name: (u32, u8) }
pub struct Geo { data: Vec<u8>, lines: Vec<Line>, pub places: Vec<Place>, text: usize, points: usize }

/// A line cut to the view: kilometres in the view's projection, and its road number.
pub struct Cut<'a> { pub label: &'a str, pub xy: Vec<(f32, f32)> }

const Q: f64 = 1e-5;
fn u32_at(d: &[u8], o: usize) -> u32 { u32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]]) }

pub fn find(explicit: Option<&Path>) -> Result<PathBuf, String> {
    const NAME: &str = "us_radar_screen/usmap.rsgeo";
    let mut tried = Vec::new();
    if let Some(p) = explicit { return Ok(p.into()); }
    if let Some(d) = std::env::var_os("RUSTWX_BASEMAP_DIR") { tried.push(PathBuf::from(d).join(NAME)); }
    if let Some(d) = std::env::var_os("RUSTWX_ASSETS_DIR") { tried.push(PathBuf::from(d).join("basemap").join(NAME)); }
    if let Ok(exe) = std::env::current_exe() {
        for up in exe.ancestors().skip(1).take(6) { tried.push(up.join("assets/basemap").join(NAME)); }
    }
    tried.iter().find(|p| p.is_file()).cloned().ok_or_else(|| {
        format!("the radar-screen style needs its map lines {NAME}; looked in {}", tried.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", "))
    })
}

impl Geo {
    pub fn read(path: &Path) -> Result<Self, String> {
        let data = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let bad = || format!("{} is not a whole map line file", path.display());
        if data.len() < 24 || &data[..6] != b"RSGEO1" { return Err(bad()); }
        let (nl, np, pts, nt) = (u32_at(&data, 8) as usize, u32_at(&data, 12) as usize, u32_at(&data, 16) as usize, u32_at(&data, 20) as usize);
        let (tab, pl) = (24, 24 + nl * 40);
        let text = pl + np * 20;
        let points = text + nt;
        if data.len() != points + pts * 4 { return Err(bad()); }
        let i = |o| u32_at(&data, o) as i32;
        let lines = (0..nl).map(|k| {
            let o = tab + k * 40;
            Line { layer: data[o], label: (u32_at(&data, o + 4), data[o + 2]), first: u32_at(&data, o + 8), x0: i(o + 12), y0: i(o + 16), bbox: [i(o + 20), i(o + 24), i(o + 28), i(o + 32)], n: u32_at(&data, o + 36) }
        }).collect();
        let places = (0..np).map(|k| {
            let o = pl + k * 20;
            Place { county: data[o] == 1, pop: u32_at(&data, o + 4), lon: f64::from(i(o + 8)) * Q, lat: f64::from(i(o + 12)) * Q, name: (u32_at(&data, o + 16), data[o + 1]) }
        }).collect();
        Ok(Self { lines, places, text, points, data })
    }
    fn text(&self, at: (u32, u8)) -> &str {
        let o = self.text + at.0 as usize;
        std::str::from_utf8(&self.data[o..o + at.1 as usize]).unwrap_or("")
    }
    pub fn name(&self, p: &Place) -> &str { self.text(p.name) }

    /// The lines of a layer that touch the box (west, south, east, north), as longitudes and latitudes, with their labels.
    pub fn lines(&self, layer: Layer, b: [f64; 4]) -> Vec<(&str, Vec<[f64; 2]>)> {
        let q = b.map(|v| (v / Q) as i32);
        self.lines.iter().filter(|l| l.layer == layer as u8 && l.bbox[0] <= q[2] && l.bbox[2] >= q[0] && l.bbox[1] <= q[3] && l.bbox[3] >= q[1]).map(|l| {
            let (mut x, mut y) = (l.x0, l.y0);
            let o = self.points + l.first as usize * 4;
            let mut xy = vec![[f64::from(x) * Q, f64::from(y) * Q]];
            for s in self.data[o..o + l.n as usize * 4].chunks_exact(4) {
                x += i32::from(i16::from_le_bytes([s[0], s[1]]));
                y += i32::from(i16::from_le_bytes([s[2], s[3]]));
                xy.push([f64::from(x) * Q, f64::from(y) * Q]);
            }
            (self.text(l.label), xy)
        }).collect()
    }

    /// The lines of a layer that touch the box (west, south, east, north), in the projection's kilometres.
    /// `close` keeps far lines as straight chords: the parity of a fill needs them, their shape does not matter.
    pub fn cut(&self, layer: Layer, b: [f64; 4], p: &Proj, close: bool) -> Vec<Cut<'_>> {
        use rayon::prelude::*;
        let q = [(b[0] / Q) as i32, (b[1] / Q) as i32, (b[2] / Q) as i32, (b[3] / Q) as i32];
        self.lines.par_iter().filter(|l| l.layer == layer as u8).filter_map(|l| {
            let near = l.bbox[0] <= q[2] && l.bbox[2] >= q[0] && l.bbox[1] <= q[3] && l.bbox[3] >= q[1];
            if !near && !close { return None; }
            let wide = l.bbox[2] - l.bbox[0] > 800_000 || l.bbox[3] - l.bbox[1] > 800_000;
            let (mut x, mut y) = (l.x0, l.y0);
            let put = |x: i32, y: i32| { let (e, n) = p.fwd(f64::from(y) * Q, f64::from(x) * Q); (e as f32, n as f32) };
            let mut xy = Vec::with_capacity(if near || wide { l.n as usize + 1 } else { 2 });
            xy.push(put(x, y));
            let o = self.points + l.first as usize * 4;
            for s in self.data[o..o + l.n as usize * 4].chunks_exact(4) {
                x += i32::from(i16::from_le_bytes([s[0], s[1]]));
                y += i32::from(i16::from_le_bytes([s[2], s[3]]));
                if near || wide { xy.push(put(x, y)); }
            }
            if !near && !wide { xy.push(put(x, y)); }
            Some(Cut { label: self.text(l.label), xy })
        }).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn there_and_back() {
        let p = Proj::new(28.113, -80.654);
        for (la, lo) in [(28.5, -81.4), (25.8, -80.2), (30.4, -84.3)] {
            let (x, y) = p.fwd(la, lo); let q = p.inv(x, y);
            assert!((q.0 - la).abs() < 1e-9 && (q.1 - lo).abs() < 1e-9);
        }
        assert!((p.fwd(29.113, -80.654).1 - EARTH_KM.to_radians()).abs() < 1e-9);
    }
}

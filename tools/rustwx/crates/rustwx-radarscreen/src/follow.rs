//! Finding the strongest wind shift of a storm in each scan and following it from scan to scan.
use crate::{data, geo::Proj};
use chrono::{DateTime, Utc};

/// Where wind toward the radar stands beside wind away from it: kilometres east and north of the radar.
#[derive(Clone, Copy, Debug)]
pub struct Shift { pub x: f64, pub y: f64, pub mph: f32, pub km: f64 }
#[derive(Clone, Debug)]
pub struct Path { pub at: Vec<(DateTime<Utc>, Option<Shift>)> }

/// Counterclockwise wind shifts of one scan, strongest first, no two within 8 km. Winds are means of three gates by up
/// to three rays, so one odd gate makes no storm; the two sides lie at most 7 km apart, in an echo of 25 dBZ or more.
pub fn shifts(v: &data::Polar, z: &data::Polar) -> Vec<Shift> {
    use rayon::prelude::*;
    let (na, ng) = (v.na, v.ng);
    if z.na != na || z.ng != ng { return vec![]; }
    let g = |km: f64| ((km - v.first_km) / v.step_km) as usize;
    let (g0, g1) = (g(8.0), g(150.0).min(ng - 3));
    let mean = |a: usize, r: usize| {
        let (mut s, mut n) = (0f32, 0);
        for q in r - 2..=r + 2 { let x = v.v[(a % na) * ng + q]; if x.is_finite() { s += x; n += 1; } }
        (n >= 3).then(|| s / n as f32)
    };
    let mut all: Vec<Shift> = (0..na).into_par_iter().flat_map_iter(|a| {
        let mut out = Vec::new();
        for r in (g0..g1).step_by(2) {
            if !(z.v[a * ng + r] >= 25.0) { continue; }
            let d = v.first_km + r as f64 * v.step_km;
            let ray = d * std::f64::consts::TAU / na as f64;
            let most = ((3.6 / ray) as usize).clamp(1, 20);
            for h in 1..=most {
                let (Some(l), Some(q)) = (mean(a + na - h, r), mean(a + h, r)) else { continue };
                let dv = q - l;
                if dv >= 38.0 { out.push((a, r, dv, 2.0 * h as f64 * ray)); }
            }
        }
        // tighter is stronger: half a mile counts for more than three
        out.into_iter().map(|(a, r, dv, km)| {
            let s = v.ground(v.first_km + r as f64 * v.step_km);
            let t = (a as f64 + 0.5) * std::f64::consts::TAU / na as f64;
            Shift { x: s * t.sin(), y: s * t.cos(), mph: dv, km }
        }).collect::<Vec<_>>()
    }).collect();
    let rank = |s: &Shift| f64::from(s.mph) / (s.km + 1.5).sqrt();
    all.sort_by(|a, b| rank(b).total_cmp(&rank(a)));
    let mut keep: Vec<Shift> = Vec::new();
    for s in all { if keep.len() >= 12 { break; } if keep.iter().all(|k| (k.x - s.x).hypot(k.y - s.y) > 8.0) { keep.push(s); } }
    keep
}

/// The same from a forecast's own rotation in its cells (thousandths a second): peaks of 3 or more, 12 km apart.
/// `mph` holds ten times the rotation there, so that one yardstick serves both; `km` is 0.
pub fn turns(c: &data::Cells, p: &Proj) -> Vec<Shift> {
    let mut i: Vec<usize> = (0..c.v.len()).filter(|&i| c.v[i] >= 3.0).collect();
    i.sort_by(|a, b| c.v[*b].total_cmp(&c.v[*a]));
    let mut keep: Vec<Shift> = Vec::new();
    for i in i { let (x, y) = p.fwd(c.lat[i], c.lon[i]); if keep.len() < 40 && x.hypot(y) < 400.0 && keep.iter().all(|k| (k.x - x).hypot(k.y - y) > 12.0) { keep.push(Shift { x, y, mph: c.v[i] * 10.0, km: 0.0 }); } }
    keep
}

/// The longest strong path through the scans. `near` holds it to a storm (place at the first scan it is seen).
pub fn follow(all: Vec<(DateTime<Utc>, Vec<Shift>)>, near: Option<(f64, f64)>) -> Result<Path, String> {
    let hours = |a: DateTime<Utc>, b: DateTime<Utc>| (b - a).num_seconds() as f64 / 3600.0;
    let mut best: (f64, Vec<Option<Shift>>) = (0.0, vec![None; all.len()]);
    for i in 0..all.len() { for s in all[i].1.iter().take(if near.is_some() { 40 } else { 6 }) {
        if near.is_some_and(|n| i > 2 || (n.0 - s.x).hypot(n.1 - s.y) > 25.0) { continue; }
        let mut path = vec![None; all.len()]; path[i] = Some(*s);
        for dir in [1i64, -1] {
            let (mut last, mut vel, mut j) = ((i, *s), None::<(f64, f64)>, i as i64 + dir);
            while j >= 0 && (j as usize) < all.len() {
                let k = j as usize; let h = hours(all[last.0].0, all[k].0);
                if h.abs() > 0.45 { break; }
                let (e, reach) = match vel { Some(v) => ((last.1.x + v.0 * h, last.1.y + v.1 * h), 4.0 + 30.0 * h.abs()), None => ((last.1.x, last.1.y), 3.0 + 90.0 * h.abs()) };
                if let Some(c) = all[k].1.iter().filter(|c| (c.x - e.0).hypot(c.y - e.1) < reach).max_by(|a, b| { let w = |c: &Shift| f64::from(c.mph) - 4.0 * (c.x - e.0).hypot(c.y - e.1); w(a).total_cmp(&w(b)) }) {
                    let new = ((c.x - last.1.x) / h, (c.y - last.1.y) / h);
                    vel = Some(vel.map_or(new, |v| (v.0 * 0.6 + new.0 * 0.4, v.1 * 0.6 + new.1 * 0.4)));
                    path[k] = Some(*c); last = (k, *c);
                }
                j += dir;
            }
        }
        let score: f64 = path.iter().flatten().map(|s| f64::from(s.mph) - 35.0).sum();
        if score > best.0 { best = (score, path); }
    } }
    Ok(Path { at: all.iter().map(|a| a.0).zip(best.1).collect() })
}
impl Path {
    /// The camera: a straight line fitted to the places found around `t` (weights fade over 20 minutes). Also the
    /// storm's motion in km an hour east and north. Only the camera is smoothed; what it looks at is each scan itself.
    pub fn camera(&self, t: DateTime<Utc>) -> Option<((f64, f64), (f64, f64))> {
        let h = |a: DateTime<Utc>| (a - t).num_seconds() as f64 / 3600.0;
        let p: Vec<(f64, f64, Shift)> = self.at.iter().filter_map(|(a, s)| s.map(|s| (h(*a), (-(h(*a) / 0.4).powi(2)).exp() + 1e-6, s))).collect();
        if p.is_empty() { return None; }
        let w: f64 = p.iter().map(|q| q.1).sum(); let m = p.iter().map(|q| q.0 * q.1).sum::<f64>() / w;
        let v: f64 = p.iter().map(|q| q.1 * (q.0 - m).powi(2)).sum();
        let fit = |f: &dyn Fn(&Shift) -> f64| { let a = p.iter().map(|q| q.1 * f(&q.2)).sum::<f64>() / w; let b = if v > 1e-9 { p.iter().map(|q| q.1 * (q.0 - m) * f(&q.2)).sum::<f64>() / v } else { 0.0 }; (a - b * m, b) };
        let (x, y) = (fit(&|s| s.x), fit(&|s| s.y));
        Some(((x.0, y.0), (x.1, y.1)))
    }
    /// Whether the storm was found before and after `t` (or at it): the path is drawn only between finds.
    pub fn seen(&self, t: DateTime<Utc>) -> bool { let hit = |q: &&(DateTime<Utc>, Option<Shift>)| q.1.is_some(); self.at.iter().filter(hit).any(|q| q.0 <= t) && self.at.iter().filter(hit).any(|q| q.0 >= t) }
    pub fn now(&self, t: DateTime<Utc>) -> Option<Shift> { self.at.iter().find(|a| a.0 == t).and_then(|a| a.1) }
}
pub fn to_latlon(p: &Proj, s: (f64, f64)) -> (f64, f64) { p.inv(s.0, s.1) }

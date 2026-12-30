//! The radar-screen style: storms as on a professional radar screen. True gates and true cells, a dark or a light
//! ground, US roads, counties and towns that come in with the zoom, range rings, a velocity pair, close-ups that follow
//! the storm. Chosen by name (`rw_wrfbatch --style radar-screen ...`); every other map is drawn as before.
pub mod canvas;
pub mod data;
mod follow;
pub mod geo;
pub mod look;

use canvas::{Canvas, Face, Ink, Mask, Rect, Rgb, mix, width};
use chrono::{DateTime, Datelike, Duration, Utc};
use data::{Data, Near};
use geo::{Geo, MILE_KM, Place, Proj};
use look::{DARK, Field, Ground, LIGHT};
use rayon::prelude::*;
use std::{path::PathBuf, process::ExitCode, time::Instant};

pub const STYLE: &str = "radar-screen";
pub const HELP: &str = "rw_wrfbatch --style radar-screen --panel \"file=F;field=echo[;tilt=0.5][;mesh=M][;least=20][;so-far=yes][;caption=TEXT]\" [--panel ... up to three] (--out F.png | --out-dir DIR)
  F         a radar scan (numpy archive, rays by gates), cells of a mesh (numpy archive) or a CF netCDF file; {time} in F stands for every time found
  field     echo, velocity, storm-wind (velocity less the followed storm's own motion), drop-shape, alike, rain-water, hail, or the variable's own name in a cell or CF file; look=echo says which colours it takes
  so-far    yes: the largest value of every {time} up to this one, cell by cell
  --cf F --variable V    one panel from a CF file, as in the other styles
  --valid YYYY-MM-DDTHH:MM:SSZ   one time; without it every time {time} finds is drawn
  --center LAT,LON | --bounds W,E,S,N | --follow auto | --follow LAT,LON   where to look; --miles N the width of each map
  --track \"file=F;field=rot02;mesh=M\"   follow the forecast's own rotation in its cells instead of the wind shift in the scan
  --ground dark|light   --radar LAT,LON,NAME (rings about it; a radar scan brings its own)   --rings yes|no
  --motion EAST,NORTH   a storm motion in mph for storm-wind when no storm is followed
  --title T  --note T  --radar-name T  --zone eastern|central|mountain|pacific  --width N --height N  --geo F.rsgeo";

struct Spec { so_far: bool, least: f32, file: String, field: String, look: String, tilt: String, mesh: Option<PathBuf>, caption: String }
struct Args {
    panels: Vec<Spec>, out: Option<PathBuf>, dir: Option<PathBuf>, valid: Option<DateTime<Utc>>, center: Option<(f64, f64)>, bounds: Option<[f64; 4]>, follow: Option<Option<(f64, f64)>>, miles: f64,
    light: bool, radar: Option<(f64, f64, String)>, rings: bool, title: String, note: String, radar_name: String, zone: Option<String>, w: u32, h: u32, geo: Option<PathBuf>, motion: Option<(f64, f64)>, track: Option<Spec>,
}
fn nums<const N: usize>(s: &str, what: &str) -> Result<[f64; N], String> {
    let v: Vec<f64> = s.split(',').take(N).map(|x| x.trim().parse::<f64>().map_err(|e| format!("{what} {s:?}: {e}"))).collect::<Result<_, _>>()?;
    v.try_into().map_err(|_| format!("{what} needs {N} numbers, got {s:?}"))
}
fn parse(raw: Vec<String>) -> Result<Args, String> {
    let mut a = Args { panels: vec![], out: None, dir: None, valid: None, center: None, bounds: None, follow: None, miles: 0.0, light: false, radar: None, rings: true, title: String::new(), note: String::new(), radar_name: String::new(), zone: None, w: 0, h: 0, geo: None, motion: None, track: None };
    let (mut cf, mut var) = (None, None);
    let mut it = raw.into_iter();
    while let Some(k) = it.next() {
        if k == "--help" || k == "-h" { return Err(HELP.into()); }
        let v = it.next().ok_or_else(|| format!("{k} needs a value"))?;
        match k.as_str() {
            "--style" => if v != STYLE { return Err(format!("this door draws only {STYLE}")); },
            "--panel" | "--track" => {
                let mut s = Spec { so_far: false, least: f32::MIN, file: String::new(), field: "echo".into(), look: String::new(), tilt: "0.5".into(), mesh: None, caption: String::new() };
                for part in v.split(';').filter(|p| !p.trim().is_empty()) {
                    let (n, x) = part.split_once('=').ok_or_else(|| format!("--panel: {part:?} is not NAME=VALUE"))?;
                    match n.trim() { "file" => s.file = x.into(), "field" => s.field = x.into(), "look" => s.look = x.into(), "tilt" => s.tilt = x.into(), "mesh" => s.mesh = Some(x.into()), "caption" => s.caption = x.into(), "so-far" => s.so_far = x == "yes", "least" => s.least = x.parse().map_err(|e| format!("least {x:?}: {e}"))?, _ => return Err(format!("--panel: no {n:?}")) }
                }
                if s.file.is_empty() { return Err("--panel needs file=".into()); }
                if k == "--track" { a.track = Some(s); } else { a.panels.push(s); }
            }
            "--cf" => cf = Some(v), "--variable" => var = Some(v),
            "--out" => a.out = Some(v.into()), "--out-dir" => a.dir = Some(v.into()),
            "--valid" => a.valid = Some(data::stamp(&v).ok_or_else(|| format!("--valid {v:?} is not YYYY-MM-DDTHH:MM:SSZ"))?),
            "--center" => { let [x, y] = nums(&v, "--center")?; a.center = Some((x, y)); }
            "--bounds" => { let b: [f64; 4] = nums(&v, "--bounds")?; if b[0] >= b[1] || b[2] >= b[3] { return Err("--bounds is W,E,S,N".into()); } a.bounds = Some(b); }
            "--follow" => a.follow = Some(if v == "auto" { None } else { let [x, y] = nums(&v, "--follow")?; Some((x, y)) }),
            "--miles" => a.miles = nums::<1>(&v, "--miles")?[0],
            "--ground" => a.light = match v.as_str() { "light" => true, "dark" => false, _ => return Err("--ground is dark or light".into()) },
            "--radar" => { let [x, y] = nums(&v, "--radar")?; a.radar = Some((x, y, v.splitn(3, ',').nth(2).unwrap_or("").into())); }
            "--rings" => a.rings = v != "no",
            "--title" => a.title = v, "--note" => a.note = v, "--radar-name" => a.radar_name = v, "--zone" => a.zone = Some(v),
            "--width" => a.w = nums::<1>(&v, "--width")?[0] as u32, "--height" => a.h = nums::<1>(&v, "--height")?[0] as u32,
            "--geo" => a.geo = Some(v.into()),
            "--motion" => { let [x, y] = nums(&v, "--motion")?; a.motion = Some((x, y)); }
            _ => return Err(format!("the {STYLE} style has no option {k}\n{HELP}")),
        }
    }
    if let Some(f) = cf { a.panels.insert(0, Spec { so_far: false, least: f32::MIN, file: f, field: var.ok_or("--cf needs --variable")?, look: String::new(), tilt: "0.5".into(), mesh: None, caption: String::new() }); }
    if a.panels.is_empty() || a.panels.len() > 3 { return Err(format!("one to three panels\n{HELP}")); }
    if a.out.is_none() == a.dir.is_none() { return Err("give --out or --out-dir".into()); }
    if a.w == 0 { a.w = if a.panels.len() == 1 { 1600 } else { 2000 }; }
    if a.h == 0 { a.h = if a.panels.len() == 1 { 1200 } else { 1160 }; }
    if a.w < 600 || a.h < 450 || a.w > 8000 || a.h > 8000 { return Err("a picture is 600 by 450 to 8000 by 8000 pixels".into()); }
    if a.miles < 0.0 || a.miles > 1500.0 { return Err("--miles is up to 1500".into()); }
    Ok(a)
}

/// The clock on the wall where the storm is.
fn local(t: DateTime<Utc>, lon: f64, zone: Option<&str>) -> Result<(chrono::NaiveDateTime, &'static str), String> {
    let z = match zone { Some(z) => z, None => if lon > -85.3 { "eastern" } else if lon > -102.0 { "central" } else if lon > -114.5 { "mountain" } else { "pacific" } };
    let (h, n) = match z { "eastern" => (-5, "Eastern"), "central" => (-6, "Central"), "mountain" => (-7, "Mountain"), "pacific" => (-8, "Pacific"), _ => return Err(format!("no zone {z:?}")) };
    // second Sunday of March 2 am to first Sunday of November 2 am, by the wall clock
    let first = |m: u32, k: u32| { let d = chrono::NaiveDate::from_ymd_opt(t.year(), m, 1).unwrap(); d + Duration::days(i64::from((7 - d.weekday().num_days_from_sunday()) % 7 + 7 * (k - 1))) };
    let at = |d: chrono::NaiveDate, hour: i64| (d.and_hms_opt(0, 0, 0).unwrap() + Duration::hours(hour)).and_utc();
    let summer = t >= at(first(3, 2), 2 - h) && t < at(first(11, 1), 1 - h);
    Ok((t.naive_utc() + Duration::hours(h + i64::from(summer)), n))
}
fn compass(e: f64, n: f64) -> &'static str {
    ["north", "north-northeast", "northeast", "east-northeast", "east", "east-southeast", "southeast", "south-southeast", "south", "south-southwest", "southwest", "west-southwest", "west", "west-northwest", "northwest", "north-northwest"][((e.atan2(n).to_degrees().rem_euclid(360.0) + 11.25) / 22.5) as usize % 16]
}
fn ramp(v: f64, gone: f64, full: f64) -> f32 { ((gone - v) / (gone - full)).clamp(0.0, 1.0) as f32 }

struct View { p: Proj, cx: f64, cy: f64, kpp: f64, w: usize, h: usize }
impl View {
    fn px(&self, x: f64, y: f64) -> (f32, f32) { (((x - self.cx) / self.kpp + self.w as f64 * 0.5) as f32, (self.h as f64 * 0.5 - (y - self.cy) / self.kpp) as f32) }
    fn km(&self, x: f64, y: f64) -> (f64, f64) { (self.cx + (x - self.w as f64 * 0.5) * self.kpp, self.cy + (self.h as f64 * 0.5 - y) * self.kpp) }
    fn latlon_box(&self, more: f64) -> [f64; 4] {
        let mut b = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
        for i in 0..=8 { for j in 0..=8 {
            let (x, y) = self.km(self.w as f64 * f64::from(i) / 8.0, self.h as f64 * f64::from(j) / 8.0);
            let (la, lo) = self.p.inv(x, y);
            b = [b[0].min(lo), b[1].min(la), b[2].max(lo), b[3].max(la)];
        } }
        [b[0] - more, b[1] - more, b[2] + more, b[3] + more]
    }
}

/// Everything of the map that does not depend on the panel: made once, laid on every panel.
struct Under { land: Mask, lines: Vec<(Mask, Rgb, f32)>, shields: Vec<(f32, f32, String, bool)> }
fn under(geo: &Geo, v: &View, g: &Ground, ui: f32) -> Under {
    use geo::Layer::*;
    let (near, wide) = (v.latlon_box(0.05), v.latlon_box(3.0));
    let cut = |l, close| -> Vec<Vec<(f32, f32)>> { geo.cut(l, if close { wide } else { near }, &v.p, close).into_iter().map(|c| c.xy.iter().map(|q| v.px(f64::from(q.0), f64::from(q.1))).collect()).collect() };
    let mut us = cut(Coast, true); us.extend(cut(Border, true));
    let (mut land, (mut abroad, (great, lake))) = rayon::join(|| Mask::fill(v.w, v.h, &us), || rayon::join(|| Mask::fill(v.w, v.h, &cut(Foreign, true)), || rayon::join(|| Mask::fill(v.w, v.h, &cut(GreatLake, true)), || { let (mut a, b) = rayon::join(|| Mask::fill(v.w, v.h, &cut(Lake, true)), || Mask::fill(v.w, v.h, &cut(Bay, true))); a.a.iter_mut().zip(&b.a).for_each(|(a, b)| *a = (*a).max(*b)); a })));
    let us_land = land.a.clone();
    // neighbour lines come from another source: a little of their land under the border closes the gap between the two
    let seam = Mask::strokes(v.w, v.h, &cut(Border, false), (2.4 / v.kpp as f32).clamp(1.5, 24.0));
    land.a.par_iter_mut().enumerate().for_each(|(i, a)| {
        let f = i32::from(abroad.a[i]) - i32::from(great.a[i]);
        *a = (*a).max(f.max(0) as u8).max(if f > 0 { seam.a[i] } else { 0 }).saturating_sub(lake.a[i]);
    });
    abroad.a.clear();
    let k = v.kpp;
    let mut lines = Vec::new();
    let add = |lines: &mut Vec<(Mask, Rgb, f32)>, l: Vec<Vec<(f32, f32)>>, w: f32, c: Rgb, a: f32, case: f32| {
        if a <= 0.02 || l.is_empty() { return; }
        if case > 0.0 { lines.push((Mask::strokes(v.w, v.h, &l, w + 2.0 * ui), g.casing, a * case)); }
        lines.push((Mask::strokes(v.w, v.h, &l, w), c, a));
    };
    let near_in = ramp(k, 0.5, 0.05);
    add(&mut lines, cut(County, false), (0.8 + 0.5 * near_in) * ui, g.county, 0.25 + 0.55 * ramp(k, 1.4, 0.3), 0.0);
    let ar = [ramp(k, 1.6, 0.5) * 0.9, ramp(k, 0.55, 0.16) * 0.85, ramp(k, 0.17, 0.06) * 0.8];
    let mut shields = Vec::new();
    for (i, l) in [StateRoad, Highway, Interstate].into_iter().enumerate() {
        let i = 2 - i;
        if ar[i] <= 0.02 { continue; }
        let c = geo.cut(l, near, &v.p, false);
        if i < 2 && ar[i] > 0.4 { for q in c.iter().filter(|q| !q.label.is_empty()) {
            let p: Vec<_> = q.xy.iter().map(|q| v.px(f64::from(q.0), f64::from(q.1))).collect();
            if let Some(m) = p.iter().filter(|m| m.0 > 30.0 && m.1 > 30.0 && m.0 < v.w as f32 - 30.0 && m.1 < v.h as f32 - 30.0).nth(p.len() / 3) { shields.push((m.0, m.1, q.label.to_string(), i == 0)); }
        } }
        let w = [1.5, 1.0, 0.8][i] + [1.9, 1.1, 0.5][i] * near_in;
        add(&mut lines, c.into_iter().map(|q| q.xy.iter().map(|q| v.px(f64::from(q.0), f64::from(q.1))).collect()).collect(), w * ui, g.road[i], ar[i], 0.45);
    }
    add(&mut lines, cut(Lake, false), 0.9 * ui, g.shore, 0.6, 0.0);
    // bays reach out into the sea in their source: their edge is drawn only on land, and small lakes keep it only near by
    let bay = 0.6 * ramp(k, 0.8, 0.2);
    if bay > 0.02 { let mut m = Mask::strokes(v.w, v.h, &cut(Bay, false), 0.9 * ui); m.a.par_iter_mut().zip(&us_land).for_each(|(a, l)| if *l < 255 { *a = 0; }); lines.push((m, g.shore, bay)); }
    let mut shore = cut(Coast, false);
    if !cut(Foreign, false).is_empty() { shore.extend(foreign_shore(cut(Foreign, false), v, &us)); }
    add(&mut lines, shore, 1.5 * ui, g.shore, 1.0, 0.0);
    let mut st = cut(State, false); st.extend(cut(Border, false));
    add(&mut lines, st, (1.3 + 0.7 * near_in) * ui, g.state, 0.9, 0.35);
    shields.sort_by_key(|s| !s.3);
    Under { land, lines, shields }
}
/// Neighbour countries' outlines, without the stretch that runs along the US border (drawn from the US side already).
fn foreign_shore(l: Vec<Vec<(f32, f32)>>, v: &View, us: &[Vec<(f32, f32)>]) -> Vec<Vec<(f32, f32)>> {
    let r = ((4.0 / v.kpp) as f32).max(3.0);
    let cell = |x: f32, y: f32| ((x / r).floor() as i32, (y / r).floor() as i32);
    let mut near = std::collections::HashSet::new();
    let (w, h) = (v.w as f32 + 200.0, v.h as f32 + 200.0);
    for s in us { for q in s.windows(2) {
        let n = (((q[1].0 - q[0].0).hypot(q[1].1 - q[0].1) / r).ceil() as usize).clamp(1, 4000);
        for i in 0..=n { let f = i as f32 / n as f32; let (x, y) = (q[0].0 + (q[1].0 - q[0].0) * f, q[0].1 + (q[1].1 - q[0].1) * f); if x > -200.0 && y > -200.0 && x < w && y < h { near.insert(cell(x, y)); } }
    } }
    let by = |q: (f32, f32)| { let c = cell(q.0, q.1); (-1..=1).any(|i| (-1..=1).any(|j| near.contains(&(c.0 + i, c.1 + j)))) };
    let mut out = Vec::new();
    for s in l { let mut run = Vec::new(); for q in s { if by(q) { if run.len() > 1 { out.push(std::mem::take(&mut run)); } run.clear(); } else { run.push(q); } } if run.len() > 1 { out.push(run); } }
    out
}

/// The echo: every pixel takes the gate or cell it lies in; where two colours meet the pixel is split in nine.
fn paint(img: &mut [u8], v: &View, l: &data::Layer, land: &Mask, g: &Ground) {
    let near = match &l.data { Data::Cells(c) => { let (a, b) = (v.km(0.0, v.h as f64), v.km(v.w as f64, 0.0)); let m = 12.0 + 4.0 * v.kpp; Near::new(c, &v.p, [a.0 - m, a.1 - m, b.0 + m, b.1 + m]) } _ => None };
    // None: outside the data, veiled so that nobody takes it for a place without rain
    let at = |x: f64, y: f64| -> Option<Option<Rgb>> {
        let (e, n) = v.km(x, y);
        match &l.data {
            Data::Polar(p) => p.covers(e, n).then(|| p.at(e, n).and_then(|i| l.field.color(p.v[i]))),
            Data::Cells(c) => near.as_ref()?.at(e, n).filter(|&i| c.v[i].is_finite()).map(|i| l.field.color(c.v[i])),
        }
    };
    let (w, h) = (v.w, v.h);
    let mid: Vec<Option<Option<Rgb>>> = (0..h).into_par_iter().flat_map_iter(|y| { let at = &at; (0..w).map(move |x| at(x as f64 + 0.5, y as f64 + 0.5)) }).collect();
    img.par_chunks_mut(w * 4).enumerate().for_each(|(y, row)| for x in 0..w {
        let i = y * w + x; let o = x * 4;
        let mut base = g.water; mix(&mut base, g.land, f32::from(land.a[i]) / 255.0);
        let c = mid[i];
        let mut veiled = base; mix(&mut veiled, g.veil, if (x + y) % 9 < 2 { 0.75 } else { 0.45 });
        let show = |c: Option<Option<Rgb>>| match c { Some(Some(q)) => q, Some(None) => base, None => veiled };
        let edge = (x > 0 && mid[i - 1] != c) || (x + 1 < w && mid[i + 1] != c) || (y > 0 && mid[i - w] != c) || (y + 1 < h && mid[i + w] != c);
        let px = if edge {
            let mut s = [0f32; 3];
            for j in 0..3 { for k in 0..3 { let q = at(x as f64 + (f64::from(k) + 0.5) / 3.0, y as f64 + (f64::from(j) + 0.5) / 3.0); let q = show(q); for n in 0..3 { s[n] += f32::from(q[n]); } } }
            s.map(|v| (v / 9.0).round() as u8)
        } else { show(c) };
        row[o..o + 3].copy_from_slice(&px); row[o + 3] = 255;
    });
}

struct Marks { radar: Option<(f64, f64, String)>, track: Vec<(f64, f64)>, shift: Option<follow::Shift> }

fn panel(l: &data::Layer, v: &View, u: &Under, geo: &Geo, g: &Ground, m: &Marks, ui: f32, rings: bool) -> Canvas {
    let mut c = Canvas::new(v.w as u32, v.h as u32, g.water);
    paint(&mut c.img, v, l, &u.land, g);
    for (k, col, a) in &u.lines { c.lay(k, 0, 0, *col, *a); }
    let (w, h) = (v.w as f32, v.h as f32);
    let frame = Rect { x: 6, y: 6, w: v.w as i32 - 12, h: v.h as i32 - 12 };
    let mut taken: Vec<Rect> = Vec::new();
    let halo = |a: f32| Some((g.halo, a, (2.0 * ui).round() as i32));
    let small = Ink { px: 14.0 * ui, face: Face::Regular, color: g.quiet, alpha: 1.0, halo: halo(0.8) };
    let boxed = |t: &str, x: f32, y: f32, k: Ink| Rect { x: x as i32 - 2, y: (y - k.px * 0.72) as i32, w: width(t, k.px, k.face) + 4, h: (k.px * 1.44) as i32 };
    // scale, bottom right
    let miles = v.kpp * f64::from(w) / MILE_KM;
    let bar = [1.0, 2.0, 5.0, 10.0, 20.0, 25.0, 50.0, 100.0, 200.0].into_iter().rfind(|b| *b < miles * 0.2).unwrap_or(1.0);
    let bl = (bar * MILE_KM / v.kpp) as f32;
    let (bx, by) = (w - bl - 20.0 * ui, h - 18.0 * ui);
    let t = if bar == 1.0 { "1 mile".into() } else { format!("{bar:.0} miles") };
    taken.push(Rect { x: (bx - 12.0) as i32, y: (by - 34.0 * ui) as i32, w: bl as i32 + 40, h: (52.0 * ui) as i32 });
    // rings and radar
    if let (Some((rx, ry, name)), true) = (&m.radar, rings) {
        let step = if miles > 330.0 { 50.0 } else if miles > 110.0 { 25.0 } else if miles > 28.0 { 10.0 } else { 5.0 };
        let far = (0..4).map(|k| v.km(f64::from(k % 2) * v.w as f64, f64::from(k / 2) * v.h as f64)).map(|q| (q.0 - rx).hypot(q.1 - ry)).fold(0.0, f64::max) / MILE_KM;
        let mut lines = Vec::new(); let mut n = 1.0;
        let mut names = Vec::new();
        while n * step < far.min(290.0) {
            let r = n * step * MILE_KM;
            let q: Vec<(f32, f32)> = (0..=720).map(|a| { let a = f64::from(a) * std::f64::consts::PI / 360.0; v.px(rx + r * a.sin(), ry + r * a.cos()) }).collect();
            let seen = |p: &(f32, f32)| p.0 > 40.0 * ui && p.0 < w - 60.0 * ui && p.1 > 24.0 * ui && p.1 < h - 50.0 * ui;
            // the middle of the longest stretch that is in the picture
            let (mut best, mut run) = ((0, 0), 0);
            for (i, p) in q.iter().enumerate() { if seen(p) { run += 1; if run > best.1 { best = (i, run); } } else { run = 0; } }
            if best.1 > 6 { let i = if best.1 > 700 { 90 } else { best.0 - best.1 / 2 }; names.push((q[i], format!("{:.0} mi", n * step))); }
            lines.push(q); n += 1.0;
        }
        c.lay(&Mask::strokes(v.w, v.h, &lines, 1.1 * ui), 0, 0, g.ring, 0.5);
        for (p, t) in names { let wd = width(&t, small.px, small.face) as f32; let b = boxed(&t, p.0 - wd * 0.5, p.1, small); if taken.iter().all(|k| !k.hits(&b)) { c.text_mid(&t, p.0, p.1, Ink { color: g.ring, ..small }); taken.push(b); } }
        let q = v.px(*rx, *ry);
        if q.0 > 10.0 && q.1 > 10.0 && q.0 < w - 10.0 && q.1 < h - 10.0 {
            let r = 6.0 * ui;
            let circle = |r: f32| (0..=40).map(|a| { let a = a as f32 * std::f32::consts::TAU / 40.0; (q.0 + r * a.sin(), q.1 + r * a.cos()) }).collect::<Vec<_>>();
            c.lay(&Mask::strokes(v.w, v.h, &[circle(r), circle(1.0)], 4.5 * ui), 0, 0, g.halo, 0.9);
            c.lay(&Mask::strokes(v.w, v.h, &[circle(r), circle(1.0)], 2.0 * ui), 0, 0, g.accent, 1.0);
            taken.push(Rect { x: (q.0 - r * 2.0) as i32, y: (q.1 - r * 2.0) as i32, w: (r * 4.0) as i32, h: (r * 4.0) as i32 });
            if !name.is_empty() { let k = Ink { color: g.accent, face: Face::Bold, ..small }; let wd = width(name, k.px, k.face) as f32; let x = if q.0 + r * 1.8 + wd > w - 8.0 { q.0 - r * 1.8 - wd } else { q.0 + r * 1.8 }; taken.push(boxed(name, x, q.1, k)); c.text(name, x, q.1, k); }
        } else {
            // the radar lies outside: an arrow at the edge that points to it
            let (dx, dy) = (q.0 - w * 0.5, q.1 - h * 0.5);
            let f = ((w * 0.5 - 26.0 * ui) / dx.abs().max(1e-3)).min((h * 0.5 - 26.0 * ui) / dy.abs().max(1e-3));
            let (ax, ay) = (w * 0.5 + dx * f, h * 0.5 + dy * f);
            let n = dx.hypot(dy); let (ux, uy) = (dx / n, dy / n); let s = 11.0 * ui;
            let arrow = vec![vec![(ax - ux * s * 1.6, ay - uy * s * 1.6), (ax + ux * s, ay + uy * s)], vec![(ax - uy * s * 0.7, ay + ux * s * 0.7), (ax + ux * s, ay + uy * s), (ax + uy * s * 0.7, ay - ux * s * 0.7)]];
            c.lay(&Mask::strokes(v.w, v.h, &arrow, 6.0 * ui), 0, 0, g.halo, 0.9); c.lay(&Mask::strokes(v.w, v.h, &arrow, 2.6 * ui), 0, 0, g.accent, 1.0);
            let (kx, ky) = v.km(f64::from(w) * 0.5, f64::from(h) * 0.5);
            let t = format!("radar, {:.0} miles", (kx - rx).hypot(ky - ry) / MILE_KM);
            let k = Ink { color: g.accent, face: Face::Bold, ..small }; let wd = width(&t, k.px, k.face) as f32;
            let tx = (ax - ux * s * 2.4 - wd * (0.5 + 0.5 * ux)).clamp(10.0, w - wd - 10.0); let ty = ay - uy * s * 3.0;
            c.text(&t, tx, ty, k); taken.push(boxed(&t, tx, ty, k)); taken.push(Rect { x: (ax - s * 2.0) as i32, y: (ay - s * 2.0) as i32, w: (s * 4.0) as i32, h: (s * 4.0) as i32 });
        }
    }
    // where the storm came from, and its strongest wind shift now
    if m.track.len() > 1 {
        let q: Vec<_> = m.track.iter().map(|p| v.px(p.0, p.1)).collect();
        let dots: Vec<Vec<(f32, f32)>> = q.iter().map(|p| vec![*p, (p.0 + 0.01, p.1)]).collect();
        for (wd, col, a) in [(5.0, g.halo, 0.6), (2.0, g.track, 0.9)] { c.lay(&Mask::strokes(v.w, v.h, std::slice::from_ref(&q), wd * ui), 0, 0, col, a); }
        for (wd, col) in [(9.0, g.halo), (5.5, g.track)] { c.lay(&Mask::strokes(v.w, v.h, &dots[..dots.len() - usize::from(m.shift.is_some())], wd * ui), 0, 0, col, 1.0); }
    }
    if let Some(s) = m.shift {
        let q = v.px(s.x, s.y); let r = ((s.km / v.kpp) as f32 * 0.5 + 12.0 * ui).max(20.0 * ui);
        let k = vec![(0..=90).map(|a| { let a = a as f32 * std::f32::consts::TAU / 90.0; (q.0 + r * a.sin(), q.1 + r * a.cos()) }).collect::<Vec<_>>()];
        c.lay(&Mask::strokes(v.w, v.h, &k, 5.0 * ui), 0, 0, g.halo, 0.75); c.lay(&Mask::strokes(v.w, v.h, &k, 2.4 * ui), 0, 0, g.track, 1.0);
        taken.push(Rect { x: (q.0 - r) as i32, y: (q.1 - r) as i32, w: (2.0 * r) as i32, h: (2.0 * r) as i32 });
    }
    // towns, largest first; fewer and larger from afar
    let b = v.latlon_box(0.0);
    let least = 16_000.0 * (v.kpp / 0.35).powf(1.7);
    let most = (w * h / (24_000.0 * ui * ui)) as usize;
    let mut n = 0;
    let inside = |p: &&Place| p.lon > b[0] && p.lon < b[2] && p.lat > b[1] && p.lat < b[3];
    for p in geo.places.iter().filter(|p| !p.county && f64::from(p.pop) > least).filter(inside) {
        if n >= most { break; }
        let (e, k) = v.p.fwd(p.lat, p.lon); let q = v.px(e, k);
        let big = f64::from(p.pop) / least;
        let ink = if big > 12.0 { Ink { px: 21.0 * ui, face: Face::Bold, color: g.town, alpha: 1.0, halo: halo(0.85) } } else if big > 3.5 { Ink { px: 17.0 * ui, face: Face::Bold, color: g.town, alpha: 0.95, halo: halo(0.8) } } else { Ink { px: 14.5 * ui, face: Face::Regular, color: g.small, alpha: ramp(1.0 / big, 1.0, 0.7) * 0.12 + 0.88, halo: halo(0.9) } };
        let t = geo.name(p); let wd = width(t, ink.px, ink.face) as f32; let d = 7.0 * ui;
        let spots = [(q.0 + d, q.1), (q.0 - d - wd, q.1), (q.0 - wd * 0.5, q.1 - ink.px * 1.05), (q.0 - wd * 0.5, q.1 + ink.px * 1.05)];
        let dot = Rect { x: q.0 as i32 - 5, y: q.1 as i32 - 5, w: 10, h: 10 };
        if !frame.holds(&dot) || taken.iter().any(|k| k.hits(&dot)) { continue; }
        let Some((s, r)) = spots.iter().map(|s| (*s, boxed(t, s.0, s.1, ink))).find(|(_, r)| { let wide = Rect { x: r.x - 5, y: r.y - 3, w: r.w + 10, h: r.h + 6 }; frame.holds(r) && taken.iter().all(|k| !k.hits(&wide)) }) else { continue };
        let k = vec![vec![q, (q.0 + 0.01, q.1)]];
        let z = 30.0 * ui; let local: Vec<Vec<(f32, f32)>> = k.iter().map(|l| l.iter().map(|p| (p.0 - (q.0 - z).floor(), p.1 - (q.1 - z).floor())).collect()).collect();
        let zz = (2.0 * z) as usize;
        for (wd, col) in [(8.0, g.halo), (5.0, ink.color)] { c.lay(&Mask::strokes(zz, zz, &local, wd * ui), (q.0 - z).floor() as i32, (q.1 - z).floor() as i32, col, ink.alpha); }
        c.text(t, s.0, s.1, ink);
        taken.push(r); taken.push(dot); n += 1;
    }
    let mut put: Vec<(String, f32, f32)> = Vec::new();
    for (x, y, t, inter) in &u.shields {
        if put.iter().any(|p| (p.0 == *t && (p.1 - x).hypot(p.2 - y) < 420.0 * ui) || (p.1 - x).hypot(p.2 - y) < 70.0 * ui) { continue; }
        let k = Ink { px: 12.5 * ui, face: Face::Bold, color: if *inter { [255, 255, 255] } else { [24, 26, 30] }, alpha: 1.0, halo: None };
        let wd = width(t, k.px, k.face) as f32 + 11.0 * ui; let ht = 18.0 * ui;
        let r = Rect { x: (x - wd * 0.5) as i32, y: (y - ht * 0.5) as i32, w: wd as i32, h: ht as i32 };
        let roomy = Rect { x: r.x - 4, y: r.y - 4, w: r.w + 8, h: r.h + 8 };
        if !frame.holds(&r) || taken.iter().any(|k| k.hits(&roomy)) { continue; }
        c.round_rect(Rect { x: r.x - 1, y: r.y - 1, w: r.w + 2, h: r.h + 2 }, 5.0 * ui, if *inter { [226, 232, 240] } else { [40, 42, 46] }, 1.0);
        c.round_rect(r, 4.0 * ui, if *inter { [32, 74, 150] } else { [238, 238, 232] }, 1.0);
        c.text_mid(t, *x, *y, k); taken.push(r); put.push((t.clone(), *x, *y));
    }
    let ca = ramp(v.kpp, 0.24, 0.12);
    if ca > 0.05 { for p in geo.places.iter().filter(|p| p.county).filter(inside) {
        let (e, k) = v.p.fwd(p.lat, p.lon); let q = v.px(e, k);
        let t = geo.name(p).to_uppercase().chars().flat_map(|c| [c, '\u{200a}']).collect::<String>(); let ink = Ink { px: 12.5 * ui, face: Face::Regular, color: g.county_name, alpha: ca, halo: halo(0.85) };
        let r = boxed(&t, q.0 - width(&t, ink.px, ink.face) as f32 * 0.5, q.1, ink);
        if frame.holds(&r) && taken.iter().all(|k| !k.hits(&r)) { c.text_mid(&t, q.0, q.1, ink); taken.push(r); }
    } }
    let sb = vec![vec![(bx, by - 5.0 * ui), (bx, by), (bx + bl, by), (bx + bl, by - 5.0 * ui)]];
    c.lay(&Mask::strokes(v.w, v.h, &sb, 4.5 * ui), 0, 0, g.halo, 0.8); c.lay(&Mask::strokes(v.w, v.h, &sb, 1.8 * ui), 0, 0, g.town, 1.0);
    c.text_mid(&t, bx + bl * 0.5, by - 15.0 * ui, Ink { color: g.town, ..small });
    c
}

fn colorbar(c: &mut Canvas, f: Field, least: f32, x: i32, y: i32, w: i32, g: &Ground, ui: f32) {
    let (lo, hi, ticks, words) = f.bar();
    let k = Ink { px: 14.5 * ui, face: Face::Regular, color: g.quiet, alpha: 1.0, halo: None };
    let unit = width(f.unit(), k.px, Face::Bold) + (14.0 * ui) as i32;
    let (bw, bh) = (w - unit - (8.0 * ui) as i32, (15.0 * ui) as i32);
    for i in 0..bw { let v = lo + (hi - lo) * (i as f32 + 0.5) / bw as f32; let col = f.color(v).filter(|_| v >= least).unwrap_or(g.edge); c.rect(Rect { x: x + i, y, w: 1, h: bh }, col, 1.0); }
    let at = |v: f32| x as f32 + (v - lo) / (hi - lo) * bw as f32;
    for t in ticks {
        c.rect(Rect { x: at(*t) as i32, y: y + bh, w: 1, h: (4.0 * ui) as i32 }, g.quiet, 1.0);
        let s = if f == Field::Velocity { t.abs() } else { *t };
        let s = if s.fract() == 0.0 { format!("{s:.0}") } else { format!("{s}") };
        let p = at(*t).clamp(x as f32 + width(&s, k.px, k.face) as f32 * 0.5, 1e6);
        c.text_mid(&s, p, y as f32 + bh as f32 + 13.0 * ui, Ink { color: g.title, ..k });
    }
    c.text(f.unit(), x as f32 + bw as f32 + 14.0 * ui, y as f32 + bh as f32 * 0.5, Ink { face: Face::Bold, color: g.title, ..k });
    for (v, t) in words { c.text_mid(t, at(*v), y as f32 + bh as f32 + 32.0 * ui, k); }
}

struct Job { key: Option<String>, time: Option<DateTime<Utc>> }

fn draw(a: &Args, job: &Job, geo: &Geo, path: Option<(&follow::Path, &Proj)>) -> Result<(PathBuf, String), String> {
    let t0 = Instant::now();
    let g = if a.light { &LIGHT } else { &DARK };
    let name = |s: &str| -> Result<PathBuf, String> {
        let Some(k) = &job.key else { return Ok(s.into()) };
        let f = PathBuf::from(s.replace("{time}", k));
        if f.is_file() || !s.contains("{time}") { return Ok(f); }
        // another radar or a real scan keeps its own clock: the nearest within four minutes, and its time is written
        let t = job.time.ok_or("no time")?;
        times(s)?.into_iter().filter_map(|j| Some(((j.time? - t).num_seconds().abs(), j.key?))).min().filter(|j| j.0 <= 240).map(|j| s.replace("{time}", &j.1).into()).ok_or_else(|| format!("{s}: nothing within four minutes of {t}"))
    };
    let mut layers: Vec<data::Layer> = a.panels.par_iter().map(|p| data::load(&name(&p.file)?, &p.field, &p.look, &p.tilt, p.mesh.as_deref(), job.time)).collect::<Result<_, _>>()?;
    let t1 = Instant::now();
    let time = layers[0].time.or(job.time).ok_or("no time in the file or its name: give --valid")?;
    let np = a.panels.len() as i32;
    let (w, h) = (a.w as i32, a.h as i32);
    let ui = ((w as f32 / np as f32).min(h as f32) / 1000.0).clamp(0.75, 2.2);
    let s = |v: f32| (v * ui).round() as i32;
    let (gap, top, cap, low) = (s(14.0), s(88.0), if np > 1 { s(34.0) } else { 0 }, s(76.0));
    let (pw, ph) = ((w - gap * (np + 1)) / np, h - top - cap - low);
    let scan = layers.iter().find_map(|l| match &l.data { Data::Polar(p) => Some((p.lat, p.lon, p.id.clone())), _ => None });
    // rings and distances are true from the radar when there is one, from the middle of the map when not
    let radar = a.radar.clone().or_else(|| scan.map(|p| (p.0, p.1, if a.radar_name.is_empty() { p.2 } else { a.radar_name.clone() })));
    let mut miles = a.miles; let mut look = a.center;
    if let Some(b) = a.bounds { look = Some(((b[2] + b[3]) * 0.5, (b[0] + b[1]) * 0.5)); }
    let cam = path.and_then(|(f, p)| f.camera(time).map(|c| (c, *p)));
    let ll = match (look, &cam, &radar) {
        (Some(c), _, _) => c, (_, Some((c, p)), _) => p.inv(c.0.0, c.0.1), (_, _, Some(r)) => (r.0, r.1),
        _ => { let Data::Cells(c) = &layers[0].data else { unreachable!() }; let e = |v: &[f64]| { let f = v.iter().copied().filter(|x| x.is_finite()); (f.clone().fold(f64::MAX, f64::min) + f.fold(f64::MIN, f64::max)) * 0.5 }; (e(&c.lat), e(&c.lon)) }
    };
    for (l, s) in layers.iter_mut().zip(&a.panels) { if s.so_far {
        let Data::Cells(c) = &mut l.data else { return Err("so-far needs cells, not a radar scan".into()) };
        let before = times(&s.file)?.into_iter().filter(|j| j.time < job.time).collect::<Vec<_>>().par_iter().map(|j| data::load(std::path::Path::new(&s.file.replace("{time}", j.key.as_deref().unwrap_or(""))), &s.field, &s.look, &s.tilt, s.mesh.as_deref(), j.time)).collect::<Result<Vec<_>, _>>()?;
        for b in &before { if let Data::Cells(b) = &b.data { for (v, w) in c.v.iter_mut().zip(&b.v) { if *w > *v || v.is_nan() { *v = *w; } } } }
    } }
    for (l, s) in layers.iter_mut().zip(&a.panels) { if s.least > f32::MIN { let v = match &mut l.data { Data::Polar(p) => &mut p.v, Data::Cells(c) => &mut c.v }; for v in v { if *v < s.least { *v = -999.0; } } } }
    let motion = a.motion.or(cam.map(|(c, _)| (c.1.0 / MILE_KM, c.1.1 / MILE_KM)));
    for (l, s) in layers.iter_mut().zip(&a.panels) { if s.field == "storm-wind" || s.look == "storm-wind" {
        let (e, n) = motion.ok_or("storm-wind needs --follow or --motion")?;
        let Data::Polar(p) = &mut l.data else { return Err("storm-wind needs a radar scan".into()) };
        p.without(e, n); l.title = "Wind as the storm feels it, toward and away from the radar";
    } }
    let p = match &radar { Some(r) => Proj::new(r.0, r.1), None => Proj::new(ll.0, ll.1) };
    if let Some(b) = a.bounds {
        let q = Proj::new(ll.0, ll.1); let (x, y) = ((q.fwd(ll.0, b[1]).0 - q.fwd(ll.0, b[0]).0).abs(), q.fwd(b[3], ll.1).1 - q.fwd(b[2], ll.1).1);
        miles = x.max(y * f64::from(pw) / f64::from(ph)) / MILE_KM;
    }
    if miles <= 0.0 { miles = if cam.is_some() { 45.0 } else { 260.0 }; }
    let (cx, cy) = p.fwd(ll.0, ll.1);
    let v = View { p, cx, cy, kpp: miles * MILE_KM / f64::from(pw), w: pw as usize, h: ph as usize };
    let u = under(geo, &v, g, ui);
    let t2 = Instant::now();
    let move_to = |(x, y): (f64, f64), from: &Proj| { let q = from.inv(x, y); p.fwd(q.0, q.1) };
    let mut marks = Marks { radar: radar.as_ref().map(|r| { let q = p.fwd(r.0, r.1); (q.0, q.1, r.2.clone()) }), track: vec![], shift: None };
    let mut words = a.note.clone();
    if let Some((f, from)) = path {
        marks.shift = f.now(time).map(|q| { let n = move_to((q.x, q.y), from); follow::Shift { x: n.0, y: n.1, ..q } });
        marks.track = f.at.iter().map(|q| q.0).filter(|q| *q < time && (time - *q) <= Duration::minutes(45) && f.seen(*q)).filter_map(|q| f.camera(q)).map(|q| move_to(q.0, from)).collect();
        if let (Some(q), false) = (marks.shift, marks.track.is_empty()) { marks.track.push((q.x, q.y)); }
        if let Some(((_, vel), _)) = &cam {
            let sp = vel.0.hypot(vel.1) / MILE_KM; let mut say = Vec::new();
            if let Some(q) = marks.shift.filter(|q| q.km == 0.0) { let _ = q; say.push("Circle: the forecast's strongest rotation near the ground".to_string()); }
            if let Some(q) = marks.shift.filter(|q| q.km > 0.0) { say.push(format!("Wind shift of {:.0} mph across {:.1} miles", (q.mph / 5.0).round() * 5.0, q.km / MILE_KM)); }
            if sp > 7.0 && f.at.iter().filter(|q| q.1.is_some()).count() > 2 { say.push(format!("storm moving {} at {:.0} mph", compass(vel.0, vel.1), (sp / 5.0).round() * 5.0)); }
            if !say.is_empty() { let mut line = say.join(", "); if let Some(c) = line.get_mut(0..1) { c.make_ascii_uppercase(); } if !words.is_empty() { words += "   "; } words += &line; }
        }
    }
    let maps: Vec<Canvas> = layers.par_iter().map(|l| panel(l, &v, &u, geo, g, &marks, ui, a.rings)).collect();
    let t3 = Instant::now();
    let mut c = Canvas::new(a.w, a.h, g.page);
    let title = if a.title.is_empty() { layers.iter().map(|l| l.title).fold(Vec::new(), |mut v, t| { if !v.contains(&t) { v.push(t); } v }).join(", ") } else { a.title.clone() };
    let big = Ink { px: 31.0 * ui, face: Face::Bold, color: g.title, alpha: 1.0, halo: None };
    let line = Ink { px: 17.5 * ui, face: Face::Regular, color: g.quiet, ..big };
    let (clock, zone) = local(time, ll.1, a.zone.as_deref())?;
    let hour = clock.format("%-I:%M %p").to_string(); let day = clock.format("%A, %B %-d, %Y").to_string();
    let zl = format!("  {zone} time"); let zw = width(&zl, line.px, line.face) as f32;
    let right = (w - gap) as f32;
    c.text_right(&zl, right, 35.0 * ui, line); c.text_right(&hour, right - zw, 33.0 * ui, Ink { color: g.accent, ..big });
    let d = format!("{day}   {} UTC", time.format("%H:%M")); c.text_right(&d, right, 66.0 * ui, line);
    let room = right - (width(&d, line.px, line.face) as f32).max(zw + width(&hour, big.px, big.face) as f32) - gap as f32 * 3.0;
    let fit = |t: &str, k: Ink| { let q = width(t, k.px, k.face) as f32; if q > room { Ink { px: k.px * room / q, ..k } } else { k } };
    c.text(&title, gap as f32, 33.0 * ui, fit(&title, big)); c.text(&words, gap as f32, 66.0 * ui, fit(&words, line));
    for (i, (m, l)) in maps.iter().zip(&layers).enumerate() {
        let (x, y) = (gap + i as i32 * (pw + gap), top + cap);
        c.rect(Rect { x: x - 1, y: y - 1, w: pw + 2, h: ph + 2 }, g.edge, 1.0);
        image::imageops::replace(&mut c.img, &m.img, i64::from(x), i64::from(y));
        if np > 1 { let t = if a.panels[i].caption.is_empty() { l.title.to_string() } else { a.panels[i].caption.clone() }; let t = if l.time.is_some_and(|q| q != time) { format!("{t}, {}", local(l.time.unwrap(), ll.1, a.zone.as_deref())?.0.format("%-I:%M %p")) } else { t }; c.text(&t, x as f32 + 2.0, top as f32 + cap as f32 * 0.42, Ink { px: 20.0 * ui, ..big }); }
        colorbar(&mut c, l.field, a.panels[i].least, x, y + ph + s(11.0), pw, g, ui);
    }
    let out = match (&a.out, &a.dir) { (Some(o), _) => o.clone(), (_, Some(d)) => d.join(format!("{}.png", time.format("%Y%m%d_%H%MZ"))), _ => unreachable!() };
    if let Some(d) = out.parent() { std::fs::create_dir_all(d).map_err(|e| e.to_string())?; }
    let rgb = image::DynamicImage::ImageRgba8(c.img).into_rgb8();
    let t4 = Instant::now();
    let f = std::io::BufWriter::new(std::fs::File::create(&out).map_err(|e| format!("{}: {e}", out.display()))?);
    rgb.write_with_encoder(image::codecs::png::PngEncoder::new_with_quality(f, image::codecs::png::CompressionType::Fast, image::codecs::png::FilterType::Adaptive)).map_err(|e| e.to_string())?;
    let ms = |a: Instant, b: Instant| (b - a).as_secs_f64() * 1000.0;
    let end = Instant::now();
    Ok((out, format!("read {:.0} ms, land roads lines {:.0}, gates and names {:.0}, page {:.0}, png {:.0}, whole {:.0}", ms(t0, t1), ms(t1, t2), ms(t2, t3), ms(t3, t4), ms(t4, end), ms(t0, end))))
}

/// The times a `{time}` pattern finds, in order.
fn times(file: &str) -> Result<Vec<Job>, String> {
    let p = PathBuf::from(file); let dir = p.parent().ok_or("a {time} pattern needs a folder")?;
    let n = p.file_name().unwrap_or_default().to_string_lossy().to_string();
    let (a, b) = n.split_once("{time}").ok_or("{time} must stand in the file's name, not in its folder")?;
    let mut o: Vec<Job> = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?.flatten().filter_map(|e| {
        let q = e.file_name().to_string_lossy().to_string();
        let k = q.strip_prefix(a)?.strip_suffix(b)?.to_string();
        data::stamp(&k).filter(|_| k.len() == 19).map(|t| Job { time: Some(t), key: Some(k) })
    }).collect();
    o.sort_by_key(|j| j.time);
    if o.is_empty() { Err(format!("nothing found for {file}")) } else { Ok(o) }
}

pub fn run(raw: Vec<String>) -> Result<(), String> {
    let t0 = Instant::now();
    let a = parse(raw)?;
    let geo = Geo::read(&geo::find(a.geo.as_deref())?)?;
    let all = if a.panels[0].file.contains("{time}") { times(&a.panels[0].file)? } else { vec![Job { key: None, time: a.valid }] };
    let mut found = None;
    if let Some(near) = a.follow {
        let want = |t: DateTime<Utc>| a.valid.is_none_or(|v| (v - t).num_minutes().abs() <= 65);
        let s = a.panels.iter().find(|p| p.file.contains("{time}")).ok_or("--follow needs a panel of radar scans with {time} in its file")?;
        let files = |p: &str| -> Vec<(DateTime<Utc>, PathBuf)> { times(p).into_iter().flatten().filter_map(|j| Some((j.time.filter(|t| want(*t))?, PathBuf::from(p.replace("{time}", &j.key?))))).collect() };
        let scans = files(&s.file);
        let one = data::polar(&scans.first().ok_or("no scan within an hour of --valid")?.1, &s.tilt, Field::Echo)?;
        let p = Proj::new(one.lat, one.lon);
        let seen: Vec<(DateTime<Utc>, Vec<follow::Shift>)> = match &a.track {
            Some(k) => { let m = k.mesh.as_deref().ok_or("--track needs mesh=")?; files(&k.file).par_iter().map(|(t, f)| Ok((*t, follow::turns(&data::cells(f, &k.field, m)?, &p)))).collect::<Result<_, String>>()? }
            None => scans.par_iter().map(|(t, f)| Ok((*t, follow::shifts(&data::polar(f, &s.tilt, Field::Velocity)?, &data::polar(f, &s.tilt, Field::Echo)?)))).collect::<Result<_, String>>()?,
        };
        let f = follow::follow(seen, near.map(|n| p.fwd(n.0, n.1)))?;
        for (t, q) in &f.at { if let Some(q) = q { let l = follow::to_latlon(&p, (q.x, q.y)); println!("STORM {} {:.3},{:.3} {:.0} (mph, or ten times the rotation) across {:.1} miles, {:.0} miles from the radar", t.format("%FT%TZ"), l.0, l.1, q.mph, q.km / MILE_KM, q.x.hypot(q.y) / MILE_KM); } }
        if f.at.iter().all(|q| q.1.is_none()) { return Err("no storm with a strong wind shift found to follow; use --center".into()); }
        found = Some((f, p));
    }
    let jobs: Vec<&Job> = all.iter().filter(|j| j.key.is_none() || a.valid.is_none_or(|v| j.time == Some(v)))
        .filter(|j| found.as_ref().is_none_or(|(f, _)| { let seen: Vec<_> = f.at.iter().filter(|q| q.1.is_some()).map(|q| q.0).collect(); a.valid.is_some() || j.time.is_some_and(|t| t >= seen[0] && t <= seen[seen.len() - 1]) })).collect();
    if jobs.is_empty() { return Err("no scan at --valid".into()); }
    if a.out.is_some() && jobs.len() > 1 { return Err(format!("{} times found: give --out-dir, or --valid for one", jobs.len())); }
    println!("ready {:.0} ms, {} map{}", t0.elapsed().as_secs_f64() * 1000.0, jobs.len(), if jobs.len() == 1 { "" } else { "s" });
    let bad: Vec<String> = jobs.par_iter().filter_map(|j| match draw(&a, j, &geo, found.as_ref().map(|(f, p)| (f, p))) { Ok((o, s)) => { println!("MAP {} {s}", o.display()); None } Err(e) => { eprintln!("{e}"); Some(e) } }).collect();
    println!("all {:.2} s", t0.elapsed().as_secs_f64());
    if bad.is_empty() { Ok(()) } else { Err(format!("{} of {} maps failed", bad.len(), jobs.len())) }
}

pub fn main() -> ExitCode {
    match run(std::env::args().skip(1).collect()) { Ok(()) => ExitCode::SUCCESS, Err(e) => { eprintln!("{e}"); ExitCode::FAILURE } }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn wall_clock_changes_on_the_right_sundays() {
        let t = |s: &str| data::stamp(s).unwrap();
        let h = |s: &str, lon: f64| local(t(s), lon, None).unwrap().0.format("%d %H:%M").to_string();
        assert_eq!(h("2024-07-16T01:00:00", -88.0), "15 20:00");
        assert_eq!(h("2026-12-24T05:00:00", -80.0), "24 00:00");
        assert_eq!((h("2026-03-08T06:59:00", -80.0), h("2026-03-08T07:00:00", -80.0)), ("08 01:59".into(), "08 03:00".into()));
        assert_eq!((h("2026-11-01T05:59:00", -80.0), h("2026-11-01T06:00:00", -80.0)), ("01 01:59".into(), "01 01:00".into()));
    }
    #[test]
    fn a_fill_has_no_stripes_at_band_edges() {
        let q = vec![vec![(10.3f32, -20.0f32), (90.2, -20.0), (90.2, 300.0), (10.3, 300.0), (10.3, -20.0)]];
        // edges cut at whole and half rows, where a band begins
        let cut: Vec<Vec<(f32, f32)>> = q[0].windows(2).flat_map(|s| (0..640).map(|i| { let f = |i: i32| { let t = i as f32 / 640.0; (s[0].0 + (s[1].0 - s[0].0) * t, s[0].1 + (s[1].1 - s[0].1) * t) }; vec![f(i), f(i + 1)] }).collect::<Vec<_>>()).collect();
        let m = Mask::fill(120, 240, &cut);
        for y in 0..240 { assert!(m.a[y * 120 + 50] == 255 && m.a[y * 120 + 5] == 0 && m.a[y * 120 + 100] == 0, "row {y}"); }
    }
    #[test]
    fn a_gate_is_found_by_bearing_and_distance() {
        let p = data::Polar { lat: 0.0, lon: 0.0, id: String::new(), na: 720, ng: 1192, first_km: 2.125, step_km: 0.25, tilt: 0.5, v: vec![] };
        for (a, g) in [(0usize, 0usize), (181, 400), (719, 1191)] {
            let s = p.ground(2.125 + g as f64 * 0.25); let t = ((a as f64 + 0.5) * 0.5).to_radians();
            assert_eq!(p.at(s * t.sin(), s * t.cos()), Some(a * 1192 + g));
        }
        assert_eq!(p.at(0.0, 1.0), None);
        assert!(!p.covers(0.0, 320.0) && p.covers(0.0, 290.0));
    }
    #[test]
    fn colours_end_where_the_scale_ends() {
        assert!(Field::Echo.color(9.9).is_none() && Field::Echo.color(f32::NAN).is_none());
        assert_eq!(Field::Echo.color(80.0), Field::Echo.color(200.0));
        let (a, b) = (Field::Velocity.color(-40.0).unwrap(), Field::Velocity.color(40.0).unwrap());
        assert!(a[1] > a[0] && b[0] > b[1]);
    }
}

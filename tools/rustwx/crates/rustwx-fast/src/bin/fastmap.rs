//! rw_fastmap: maps of a CF NetCDF file with the fast engine.
use chrono::{DateTime, Duration, NaiveDateTime, Utc};
use netcrust::{File, NcSliceInfo, NcSliceInfoElem};
use rustwx_fast::{basemap::Pack, canvas::Rgba, field::{Grid, Mesh, Mode}, map, pack, png, Contours, Map, Palette, Projection, Row, Style, Vectors};
use serde::Deserialize;
use std::{collections::BTreeMap, path::{Path, PathBuf}, time::Instant};

const HELP: &str = "rw_fastmap pack BASEMAP_DIR OUT.bin [COUNTIES.shp]
rw_fastmap draw --cf FILE.nc --variable NAME --basemap FILE.bin --out FILE.png|DIR
   [--valid YYYY-MM-DDTHH:MM:SSZ|all] [--bounds W,E,S,N] [--size W,H] [--scale 1|2|4] [--style clean|night|FILE.json]
   [--cells] [--projection auto|flat|globe:LAT,LON|lambert|mercator] [--products FILE.json] [--title TEXT]
   [--contours NAME,STEP,EVERY] [--arrows U,V,LEAST,FULL] [--spacing PIXELS] [--level 1..9] [--note TEXT] [--times] [--prove]
--size is the picture at scale 1; --scale 2 gives the same picture with twice the pixels each way.";

#[derive(Deserialize)]
struct Product {
    names: Vec<String>, title: String, units: String, factors: BTreeMap<String, f64>,
    #[serde(default)] stops: Vec<(f32, String)>,
    #[serde(default)] levels: Vec<f32>,
    #[serde(default)] colors: Vec<String>,
    mask_below: Option<f32>,
    #[serde(default)] ticks: Vec<f32>,
    /// Cut a ramp to the values that are there, in steps of this size.
    fit: Option<f32>,
    #[serde(default)] from_zero: bool,
    /// A quantity of the sea alone.
    #[serde(default)] sea_only: bool,
}
impl Product {
    fn palette(&self, range: (f32, f32)) -> Result<Palette, String> {
        if self.stops.is_empty() {
            let c = self.colors.iter().map(|c| Rgba::hex(c)).collect::<Result<Vec<_>, _>>()?;
            let last = c.last().copied();
            return Palette::new(self.levels.clone(), c, self.mask_below, None, last, true);
        }
        let mut s = self.stops.iter().map(|(v, c)| Ok((*v, Rgba::hex(c)?))).collect::<Result<Vec<_>, String>>()?;
        if let Some(f) = self.fit {
            let (a, b) = (s[0].0, s[s.len() - 1].0);
            let lo = if self.from_zero { a } else { ((range.0 / f).floor() * f).clamp(a, b - f) };
            let hi = ((range.1 / f).ceil() * f).clamp(lo + f, b);
            let full = Palette::ramp(&s, 64, None)?;
            let at = |v: f32| { let c = full.at(v); Rgba(c[0], c[1], c[2], 1.0) };
            let mut cut = vec![(lo, at(lo))];
            cut.extend(s.iter().filter(|s| s.0 > lo && s.0 < hi).copied());
            cut.push((hi, at(hi - f * 1e-3)));
            s = cut;
        }
        Palette::ramp(&s, 24, self.mask_below)
    }
}

fn text(f: &File, v: &str, a: &str) -> String { f.variable(v).and_then(|v| v.attribute(a).and_then(|a| a.as_string().map(str::to_owned))).unwrap_or_default() }
fn moment(t: &str) -> Result<DateTime<Utc>, String> {
    let t = t.trim().trim_end_matches('Z').replace(' ', "T");
    ["%Y-%m-%dT%H:%M:%S%.f", "%Y-%m-%dT%H:%M", "%Y-%m-%d"].iter().find_map(|f| NaiveDateTime::parse_from_str(&t, f).ok()
        .or_else(|| chrono::NaiveDate::parse_from_str(&t, f).ok().and_then(|d| d.and_hms_opt(0, 0, 0)))).map(|t| t.and_utc()).ok_or_else(|| format!("not a time: {t}"))
}
fn times(f: &File) -> Result<Vec<DateTime<Utc>>, String> {
    let units = text(f, "time", "units");
    let (unit, origin) = units.split_once(" since ").ok_or("time has no units")?;
    let s = match unit { "seconds" => 1.0, "minutes" => 60.0, "hours" => 3600.0, "days" => 86400.0, u => return Err(format!("time in {u}")) };
    let o = moment(origin)?;
    Ok(f.read_f64("time").map_err(|e| e.to_string())?.iter().map(|v| o + Duration::milliseconds((v * s * 1e3).round() as i64)).collect())
}
fn plane(f: &File, name: &str, t: usize, factor: f64) -> Result<Vec<f32>, String> {
    let v = f.variable(name).ok_or_else(|| format!("no variable {name}"))?;
    let sel = v.dimensions().iter().map(|d| if d.name() == "time" { NcSliceInfoElem::Index(t as u64) } else { NcSliceInfoElem::Slice { start: 0, end: u64::MAX, step: 1 } }).collect();
    let a = f.read_array_f64_slice(name, &NcSliceInfo { selections: sel }).map_err(|e| e.to_string())?;
    let fill = v.attribute("_FillValue").and_then(|a| a.as_f64());
    Ok(a.values().iter().map(|&x| if Some(x) == fill || !x.is_finite() { f32::NAN } else { (x * factor) as f32 }).collect())
}

/// The clock of the United States zone the middle of the map lies in, by longitude, summer time included.
fn local(t: DateTime<Utc>, lon: f64, lat: f64) -> Option<String> {
    if !(lat > 24.0 && lat < 50.0 && lon > -125.0 && lon < -66.0) { return None }
    let (h, n) = if lon > -85.4 { (5, 'E') } else if lon > -101.5 { (6, 'C') } else if lon > -114.5 { (7, 'M') } else { (8, 'P') };
    use chrono::{Datelike, Timelike, Weekday};
    let sunday = |m: u32, k: u8| chrono::NaiveDate::from_weekday_of_month_opt(t.year(), m, Weekday::Sun, k).unwrap().and_hms_opt(2, 0, 0).unwrap();
    let std = (t - Duration::hours(h)).naive_utc();
    let summer = std >= sunday(3, 2) && std < sunday(11, 1) - Duration::hours(1);
    let l = if summer { std + Duration::hours(1) } else { std };
    let (pm, hour) = l.hour12();
    Some(format!("{} {} {}, {}:{:02} {} {n}{}T", l.format("%A"), l.format("%B"), l.day(), hour, l.minute(), if pm { "PM" } else { "AM" }, if summer { 'D' } else { 'S' }))
}

fn run(args: Vec<String>) -> Result<(), String> {
    match args.first().map(String::as_str) {
        Some("pack") if args.len() == 3 || args.len() == 4 => {
            let dir = Path::new(&args[1]);
            let counties = args.get(3).map_or_else(|| dir.join("us_counties_5m/cb_2023_us_county_5m.shp"), PathBuf::from);
            return pack::build(dir, &counties, Path::new(&args[2]));
        }
        Some("draw") => {}
        _ => return Err(HELP.into()),
    }
    let mut o: BTreeMap<String, String> = BTreeMap::new();
    let mut it = args[1..].iter();
    while let Some(k) = it.next() {
        let k = k.strip_prefix("--").ok_or_else(|| format!("{k:?} is not an option\n{HELP}"))?;
        let v = if ["cells", "times", "prove"].contains(&k) { String::new() } else { it.next().ok_or_else(|| format!("--{k} needs a value"))?.clone() };
        o.insert(k.into(), v);
    }
    let get = |k: &str| o.get(k).map(String::as_str);
    let need = |k: &str| get(k).ok_or_else(|| format!("--{k} is needed\n{HELP}"));
    let nums = |t: &str| t.split(',').map(|v| v.trim().parse::<f64>().map_err(|e| format!("{t}: {e}"))).collect::<Result<Vec<_>, _>>();
    let start = Instant::now();
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;
    let file = File::open(need("cf")?).map_err(|e| e.to_string())?;
    let name = need("variable")?;
    let products: Vec<Product> = serde_json::from_str(&match get("products") { Some(p) => std::fs::read_to_string(p).map_err(|e| e.to_string())?, None => include_str!("../../data/products.json").into() }).map_err(|e| e.to_string())?;
    let product = products.iter().find(|p| p.names.iter().any(|n| n == name)).ok_or_else(|| format!("no product row for {name}"))?;
    let units = text(&file, name, "units");
    let factor = *product.factors.get(&units).ok_or_else(|| format!("{name} is in {units:?}; the product row has no way from that to {}", product.units))?;
    let all = times(&file)?;
    let which: Vec<usize> = match get("valid") {
        Some("all") => (0..all.len()).collect(),
        Some(t) => { let t = moment(t)?; vec![all.iter().position(|v| *v == t).ok_or_else(|| format!("no such time in the file; it has {all:?}"))?] }
        None => vec![0],
    };
    let coord = |n: &str| file.read_array_f64(n).map_err(|e| e.to_string());
    let (lat, lon) = (coord("lat")?, coord("lon")?);
    let f32s = |v: &[f64]| v.iter().map(|v| *v as f32).collect::<Vec<f32>>();
    let same = file.variable("lat").zip(file.variable("lon")).is_some_and(|(a, b)| a.dimensions()[0].name() == b.dimensions()[0].name());
    let grid = match (lat.shape(), lon.shape()) {
        ([_], [_]) if same => Grid::Centres(Mesh { lat: f32s(lat.values()), lon: f32s(lon.values()) }),
        ([ny], [nx]) => {
            let (ny, nx) = (*ny as usize, *nx as usize);
            Grid::rows(nx, ny, (0..nx * ny).map(|k| lat.values()[k / nx] as f32).collect(), (0..nx * ny).map(|k| lon.values()[k % nx] as f32).collect())?
        }
        ([ny, nx], _) => Grid::rows(*nx as usize, *ny as usize, f32s(lat.values()), f32s(lon.values()))?,
        s => return Err(format!("latitude and longitude of shape {s:?}")),
    };
    let fields = which.iter().map(|&t| plane(&file, name, t, factor)).collect::<Result<Vec<_>, _>>()?;
    let contour = get("contours").map(|c| {
        let p: Vec<&str> = c.split(',').collect();
        let [n, step, every] = p[..] else { return Err("--contours NAME,STEP,EVERY".to_string()) };
        Ok((which.iter().map(|&t| plane(&file, n, t, if text(&file, n, "units") == "m" { 3.28084 } else { 1.0 })).collect::<Result<Vec<_>, _>>()?, step.parse::<f32>().map_err(|e| e.to_string())?, every.parse::<usize>().map_err(|e| e.to_string())?))
    }).transpose()?;
    let wind = get("arrows").map(|c| {
        let p: Vec<&str> = c.split(',').collect();
        let [u, v, least, full] = p[..] else { return Err("--arrows U,V,LEAST,FULL (miles per hour)".to_string()) };
        let read = |n: &str| which.iter().map(|&t| plane(&file, n, t, 2.236936)).collect::<Result<Vec<_>, _>>();
        Ok((read(u)?, read(v)?, least.parse::<f32>().map_err(|e| e.to_string())?, full.parse::<f32>().map_err(|e| e.to_string())?))
    }).transpose()?;
    let read = ms(start);

    let clock = Instant::now();
    let bounds = match get("bounds") {
        Some(b) => <[f64; 4]>::try_from(nums(b)?).map_err(|_| "--bounds W,E,S,N")?,
        None => (0..grid.len()).step_by(7).map(|k| grid.centre(k)).fold([f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY], |b, (x, y)| [b[0].min(x), b[1].max(x), b[2].min(y), b[3].max(y)]),
    };
    let mid = ((bounds[0] + bounds[1]) * 0.5, (bounds[2] + bounds[3]) * 0.5);
    let proj = match get("projection").unwrap_or("auto") {
        "auto" => Projection::for_bounds(bounds),
        "flat" => Projection::Geographic { lon0: mid.0 },
        "mercator" => Projection::Mercator { lon0: mid.0 },
        "lambert" => Projection::lambert(bounds[2] + (bounds[3] - bounds[2]) / 6.0, bounds[3] - (bounds[3] - bounds[2]) / 6.0, mid.0),
        g => match g.strip_prefix("globe:").map(nums) { Some(Ok(v)) if v.len() == 2 => Projection::Globe { lat0: v[0], lon0: v[1] }, _ => return Err(format!("unknown projection {g}")) },
    };
    let size = nums(get("size").unwrap_or("1600,1200"))?;
    let scale = get("scale").unwrap_or("1").parse::<f32>().map_err(|e| e.to_string())?;
    let px = |v: f64| (v * f64::from(scale)).round() as usize;
    let style = Style::named(get("style").unwrap_or("clean"))?;
    let lines = Pack::open(Path::new(need("basemap")?))?;
    let m = Map::new(&lines, style, proj, bounds, px(size[0]), px(size[1]), scale)?;
    let ground = ms(clock);
    let clock = Instant::now();
    let placed = map::place(&grid, &m);
    let placing = ms(clock);
    let range = fields.iter().flatten().filter(|v| v.is_finite()).fold((f32::INFINITY, f32::NEG_INFINITY), |a, v| (a.0.min(*v), a.1.max(*v)));
    let row = Row { title: product.title.clone(), units: product.units.clone(), palette: product.palette(range)?, ticks: product.ticks.clone(), mark_void: !product.sea_only, sea_only: product.sea_only };
    let out = PathBuf::from(need("out")?);
    if which.len() > 1 { std::fs::create_dir_all(&out).map_err(|e| e.to_string())? }
    let mode = if get("cells").is_some() { Mode::Cells } else { Mode::Smooth };
    let level = get("level").unwrap_or("6").parse::<u32>().map_err(|e| e.to_string())?;
    let mut sum: Vec<(&'static str, f64)> = Vec::new();
    for (k, values) in fields.iter().enumerate() {
        let t = all[which[k]];
        if get("prove").is_some() { println!("{:?}", placed.prove(values)) }
        let c: Vec<Contours> = contour.iter().map(|c| Contours { values: &c.0[k], levels: vec![], step: c.1, every: c.2, color: Rgba(20.0, 24.0, 30.0, 0.9), width: 1.25, labels: true }).collect();
        let spacing = get("spacing").unwrap_or("46").parse::<f32>().map_err(|e| e.to_string())?;
        let v = wind.as_ref().map(|w| Vectors { u: &w.0[k], v: &w.1[k], color: Rgba(18.0, 22.0, 28.0, 0.95), spacing, least: w.2, full: w.3 });
        let utc = t.format("%Y-%m-%d %H:%M UTC").to_string();
        let sub = local(t, mid.0, mid.1).map_or(utc.clone(), |l| format!("{l}   ({utc})"));
        let sub = get("note").map_or(sub.clone(), |n| format!("{sub}   {n}"));
        let mut laps = Vec::new();
        let canvas = m.draw(&placed, values, &row, mode, &c, v.as_ref(), get("title").unwrap_or(&row.title), &sub, &mut laps)?;
        let clock = Instant::now();
        let bytes = png::encode(&canvas, level, Some(96.0 * scale));
        laps.push(("PNG", ms(clock)));
        let path = if which.len() > 1 { out.join(format!("{name}_{}.png", t.format("%Y%m%d_%H%M"))) } else { out.clone() };
        std::fs::write(&path, &bytes).map_err(|e| format!("{}: {e}", path.display()))?;
        println!("{} {}x{} {} KB", path.display(), canvas.w, canvas.h, bytes.len() / 1000);
        for (n, v) in laps { match sum.iter_mut().find(|s| s.0 == n) { Some(s) => s.1 += v, None => sum.push((n, v)) } }
    }
    if get("times").is_some() {
        let n = fields.len() as f64;
        println!("read {read:.1} ms | ground {ground:.1} | placing {placing:.1} | a map: {} | whole {:.1}", sum.iter().map(|(k, v)| format!("{k} {:.1}", v / n)).collect::<Vec<_>>().join(", "), ms(start));
    }
    Ok(())
}
fn main() -> std::process::ExitCode {
    match run(std::env::args().skip(1).collect()) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => { eprintln!("{e}"); std::process::ExitCode::FAILURE }
    }
}

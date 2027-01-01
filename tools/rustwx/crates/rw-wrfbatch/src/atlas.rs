//! The door of the atlas style (`--style atlas`): one to three maps of files on disk, a radar scan or a forecast's own
//! cells, still or as the frames of a loop. Every other door of the program reaches the same style through its hook.
use crate::cf_grid::moment;
use crate::fields::{self, Ask, Before, Book};
use chrono::{DateTime, Duration, Utc};
use rustwx_atlas::data::{self, Data};
use rustwx_atlas::door::{Door, wish};
use rustwx_atlas::hold::{Hold, Shelf};
use rustwx_atlas::draw::{Arrows, Cells, Field, Lines, Marks, Name, Panel, Pool, Trace};
use rustwx_atlas::look::{self, Look, Scale};
use rustwx_atlas::manner::{self, Manner};
use rustwx_atlas::page::{self, Plan, Words};
use rustwx_atlas::scene::Scene;
use rustwx_fast::{Mode, Projection};
use rustwx_fields::{Row, table};
use rustwx_products::plot_design;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

pub const HELP: &str = "rw_wrfbatch --style NAME: every map in the style you choose
  styles       atlas (light ground, dark for storms) | relief (the lit ground shows through) | radar-screen (dark, true cells and gates)
               tv (solid bars, colours in bands) | phone (upright, large letters, plain words) | cells (the model's own cells, every field)
  one map      --cf FILE --variable NAME [--valid TIME]: a mesh file (history, diag), a grid file, a WRF file or an npz; any variable of it
  up to three  --panel \"file=F;var=NAME;caption=TEXT\" ... (more keys: valid, look, level, before, points, tilt, mesh, from (total since a time), max-from (largest since a time), least)
  height       --level lowest|max|min|size|mean|k5|\"850 hPa\"|\"1 km\" for a variable with levels
  a change     --before FILE|TIME draws the file minus that one, or minus the same run at that time, in two-sided colours
  stations     --points FILE puts the observations on the map, crossed out where refused; on a change, their distance from the first guess (--misfit analysis: from the analysis)
  the table    --fields FILE lists every variable of a file, the row that draws it, and a ready row for each that has none
               --field-table FILE takes the rows from that file (or only new ones); no rebuild. Without it: RUSTWX_FIELD_TABLE, fields.json beside the program, the copy built in
  whole run    --when \"BIG|SMALL\" writes these two lines in place of the clock; --since TIME: the clock says from when to when
  a film       --film OUT.gif --pictures LIST.txt [--width N] [--tenths N]: the pictures of the list, one a line, as one film
  where        --bounds W,E,S,N | --center LAT,LON --miles N | --globe LAT,LON | --world [LON]
  words        --title TEXT --model TEXT --init TIME --kind TEXT --note TEXT
  look         --terrain NAME (heights in metres in the same file: the hills of the map) --ground light|dark --view smooth|cells --colors plain|safe (safe: no red against green) --bar LOW,HIGH --words (plain words under the bar, for a phone)
  over it      --lines \"VAR,STEP,EVERY\" --wind U,V --radar NAME --circle LON,LAT,MILES --track LON,LAT/LON,LAT --station LON,LAT,TEXT --overlays FILE.json (its lines and labels)
  loop         --times FROM/TO/MINUTES (with {time} and {nearest} in file names); frames 0000.png on in --out-dir
  output       --out FILE.png | --out-dir DIR --width N --height N|auto (auto: as high as the map needs) --ground-pack DIR
Other doors (model files, the product list) take --style NAME [--ground light|dark] [--view cells] [--colors safe] with their own options.";

#[derive(Clone, Default)]
struct Source { file: String, var: String, level: String, before: String, points: String, look: String, caption: String, tilt: String, mesh: String, valid: Option<DateTime<Utc>>, from: Option<DateTime<Utc>>, max_from: Option<DateTime<Utc>>, least: Option<f32> }
#[derive(Default)]
struct Args {
    panels: Vec<Source>, valid: Option<DateTime<Utc>>, bounds: Option<[f64; 4]>, center: Option<(f64, f64)>, miles: f64, globe: Option<(f64, f64)>, world: Option<f64>,
    title: Option<String>, model: String, init: Option<DateTime<Utc>>, kind: String, note: String, dark: Option<bool>, cells: Option<bool>, bar: Option<(f32, f32)>, words: bool, when: Option<(String, String)>,
    lines: Option<(String, f32, i64)>, wind: Option<(String, String)>, radar: Option<String>, circle: Option<(f64, f64, f64)>, track: Vec<(f64, f64)>, stations: Vec<(f64, f64, String)>,
    times: Vec<DateTime<Utc>>, out: Option<PathBuf>, out_dir: PathBuf, width: usize, height: usize, pack: Option<PathBuf>, rest: Vec<String>, manner: Manner, list: Option<PathBuf>, misfit_after: bool, safe: bool, over: (Vec<Trace>, Vec<Name>), since: Option<DateTime<Utc>>, shaped: bool, terrain: String,
}
fn numbers(v: &str, n: usize) -> Result<Vec<f64>, String> {
    let q: Vec<f64> = v.split(',').map(|p| p.trim().parse::<f64>().map_err(|_| format!("{v:?}: {p:?} is not a number"))).collect::<Result<_, _>>()?;
    if q.len() == n { Ok(q) } else { Err(format!("{v:?} needs {n} numbers")) }
}
fn two<'a>(v: &'a str, what: &str) -> Result<(&'a str, &'a str), String> { v.split_once(',').ok_or_else(|| format!("{what} takes two parts with a comma, not {v:?}")) }
fn parse(argv: Vec<String>) -> Result<Args, String> {
    let mut a = Args { miles: 60.0, out_dir: ".".into(), ..Args::default() };
    let mut plain = Source::default();
    let mut it = argv.into_iter();
    while let Some(k) = it.next() {
        if k == "--words" { a.words = true; continue }
        if k == "--world" { a.world = Some(0.0); continue }
        if k == "--help" { return Err(HELP.into()) }
        let v = it.next().ok_or_else(|| format!("{k} needs a value"))?;
        match k.as_str() {
            "--style" | "--look" => a.manner = named(v.split(':').next().unwrap_or(""))?,
            "--cf" => plain.file = v,
            "--variable" => plain.var = v,
            "--level" => plain.level = v, "--before" => plain.before = v, "--points" => plain.points = v, "--mesh" => plain.mesh = v, "--look" => plain.look = v, "--tilt" => plain.tilt = v,
            "--misfit" => a.misfit_after = match v.as_str() { "first" => false, "analysis" => true, _ => return Err(format!("--misfit is first or analysis, not {v}")) },
            "--fields" => a.list = Some(v.into()),
            "--field-table" => rustwx_fields::choose(Path::new(&v))?,
            "--panel" => {
                let mut s = Source::default();
                for p in v.split(';').filter(|p| !p.is_empty()) {
                    let (k, v) = p.split_once('=').ok_or_else(|| format!("--panel: {p:?} is not KEY=VALUE"))?;
                    match k { "file" => s.file = v.into(), "var" | "field" => s.var = v.into(), "level" => s.level = v.into(), "before" => s.before = v.into(), "points" => s.points = v.into(), "look" => s.look = v.into(), "caption" => s.caption = v.into(), "tilt" => s.tilt = v.into(), "mesh" => s.mesh = v.into(),
                        "valid" => s.valid = Some(moment(v)?), "from" => s.from = Some(moment(v)?), "max-from" => s.max_from = Some(moment(v)?), "least" => s.least = Some(numbers(v, 1)?[0] as f32), _ => return Err(format!("--panel has no key {k}")) }
                }
                a.panels.push(s);
            }
            "--from" => plain.from = Some(moment(&v)?),
            "--max-from" => plain.max_from = Some(moment(&v)?),
            "--valid" => a.valid = Some(moment(&v)?),
            "--since" => a.since = Some(moment(&v)?),
            "--bounds" => { let q = numbers(&v, 4)?; a.bounds = Some([q[0], q[1], q[2], q[3]]) }
            "--center" => { let q = numbers(&v, 2)?; a.center = Some((q[0], q[1])) }
            "--miles" => a.miles = numbers(&v, 1)?[0],
            "--globe" => { let q = numbers(&v, 2)?; a.globe = Some((q[0], q[1])) }
            "--world-center" => a.world = Some(numbers(&v, 1)?[0]),
            "--title" => a.title = Some(v), "--model" => a.model = v, "--kind" => a.kind = v, "--note" => a.note = v,
            "--init" => a.init = Some(moment(&v)?),
            "--ground" => a.dark = Some(ground(&v)?),
            "--view" => a.cells = Some(view(&v)?),
            "--colors" => a.safe = safe(&v)?,
            "--bar" => { let q = numbers(&v, 2)?; a.bar = Some((q[0] as f32, q[1] as f32)) }
            "--lines" => { let p: Vec<&str> = v.split(',').collect(); if p.len() != 3 { return Err("--lines takes VAR,STEP,EVERY".into()) } a.lines = Some((p[0].into(), numbers(p[1], 1)?[0] as f32, numbers(p[2], 1)?[0] as i64)) }
            "--when" => { let p = v.split_once('|').ok_or("--when takes BIG|SMALL")?; a.when = Some((p.0.trim().into(), p.1.trim().into())) }
            "--wind" => { let p = two(&v, &k)?; a.wind = Some((p.0.into(), p.1.into())) }
            "--radar" => a.radar = Some(v),
            "--overlays" => a.over = over(&rustwx_products::geographic_overlays::MapOverlays::load(Path::new(&v)).map_err(|e| e.to_string())?),
            "--circle" => { let q = numbers(&v, 3)?; a.circle = Some((q[0], q[1], q[2])) }
            "--track" => for p in v.split('/') { let q = numbers(p, 2)?; a.track.push((q[0], q[1])) },
            "--station" => { let p: Vec<&str> = v.splitn(3, ',').collect(); if p.len() != 3 { return Err("--station takes LON,LAT,TEXT".into()) } a.stations.push((numbers(p[0], 1)?[0], numbers(p[1], 1)?[0], p[2].into())) }
            "--times" => {
                let p: Vec<&str> = v.split('/').collect();
                if p.len() != 3 { return Err("--times takes FROM/TO/MINUTES".into()) }
                let (mut t, end, step) = (moment(p[0])?, moment(p[1])?, numbers(p[2], 1)?[0]);
                if step < 1.0 { return Err("--times: the step is a minute or more".into()) }
                while t <= end { a.times.push(t); t += Duration::minutes(step as i64) }
            }
            "--out" => a.out = Some(v.into()), "--out-dir" => a.out_dir = v.into(), "--ground-pack" => a.pack = Some(v.into()),
            "--terrain" => a.terrain = v,
            "--width" => a.width = numbers(&v, 1)?[0] as usize, "--height" => { a.shaped = v == "auto"; if !a.shaped { a.height = numbers(&v, 1)?[0] as usize } }
            _ => { a.rest.push(k); a.rest.push(v) }
        }
    }
    if !a.rest.is_empty() { return Err(format!("--style does not know {}\n{HELP}", a.rest[0])) }
    if !plain.file.is_empty() { a.panels.insert(0, plain) }
    if a.panels.is_empty() && a.list.is_none() { return Err(HELP.into()) }
    if a.width == 0 { a.width = a.manner.page.0 }
    if a.height == 0 { a.height = a.manner.page.1 }
    a.words |= a.manner.words;
    Ok(a)
}
fn named(v: &str) -> Result<Manner, String> { manner::manner(v).ok_or_else(|| format!("--style is one of {}, not {v}", manner::NAMES.join(", "))) }
/// The style asked for on the command line, if it is one of these.
pub fn asked() -> Option<String> { word(&std::env::args().skip(1).collect::<Vec<_>>()).map(|w| w.0).filter(|v| manner::manner(v).is_some()) }
fn ground(v: &str) -> Result<bool, String> { match v { "dark" => Ok(true), "light" => Ok(false), _ => Err(format!("--ground is light or dark, not {v}")) } }
fn safe(v: &str) -> Result<bool, String> { match v { "safe" => Ok(true), "plain" => Ok(false), _ => Err(format!("--colors is plain or safe, not {v}")) } }
fn view(v: &str) -> Result<bool, String> { match v { "cells" => Ok(true), "smooth" => Ok(false), _ => Err(format!("--view is smooth or cells, not {v}")) } }

enum Place { Field(fields::Place), Scan(data::Polar) }
struct Read { place: Place, values: Vec<f32>, look: Look, title: String, time: Option<DateTime<Utc>>, init: Option<DateTime<Utc>>, wind: Option<(Vec<f32>, Vec<f32>)>, lines: Option<Vec<f32>>, ground: Option<Vec<f32>>, dots: Vec<(f64, f64, f32, bool)>, note: String, source: String, said: Vec<String> }

/// The file of a loop's moment: `{time}` is its own stamp, `{nearest}` the stamp nearest to it in that folder, not more than ten minutes away.
fn at_time(file: &str, t: Option<DateTime<Utc>>) -> Result<String, String> {
    let Some(t) = t else { return Ok(file.to_owned()) };
    let stamp = |t: DateTime<Utc>| t.format("%Y-%m-%d_%H.%M.%S").to_string();
    if let Some((head, tail)) = file.split_once("{nearest}") {
        let dir = Path::new(head).parent().filter(|_| !head.ends_with('/')).unwrap_or(Path::new(head));
        let best = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?.filter_map(|e| e.ok()?.file_name().into_string().ok()).filter(|n| n.ends_with(tail))
            .filter_map(|n| Some(((data::stamp(&n)? - t).num_seconds().abs(), n))).min().filter(|b| b.0 <= 600).ok_or_else(|| format!("{}: nothing within ten minutes of {t}", dir.display()))?;
        return Ok(dir.join(best.1).to_string_lossy().into_owned());
    }
    Ok(file.replace("{time}", &stamp(t)))
}
fn read(s: &Source, a: &Args, valid: Option<DateTime<Utc>>) -> Result<Read, String> {
    let valid = s.valid.or(valid);
    let file = at_time(&s.file, valid)?;
    let path = Path::new(&file);
    let least = |v: &mut [f32]| if let Some(l) = s.least { for v in v { if *v < l { *v = l - 60.0 } } };
    if path.extension().is_some_and(|e| e == "npz") && data::Npz::open(path)?.has("loc") {
        let time = data::stamp(&path.file_name().unwrap_or_default().to_string_lossy()).or(valid);
        let tilt = if s.tilt.is_empty() { "0.5" } else { &s.tilt };
        let l = data::load(path, &s.var, &s.look, tilt, None, valid)?;
        let Data::Polar(mut p) = l.data else { return Err(format!("{file} is not a scan")) };
        least(&mut p.v);
        let (row, name) = match l.field { data::Field::Echo => ("base_reflectivity", "Reflectivity"), data::Field::Velocity => ("velocity", "Radial Velocity"), data::Field::DropShape => ("zdr", "Differential Reflectivity"), data::Field::Alike => ("correlation", "Correlation Coefficient"), data::Field::RainRate => ("kdp", "Specific Differential Phase"), data::Field::Hail => return Err("a scan has no hail size".into()) };
        let look = look::look(row)?;
        let title = Look { title: name.into(), ..look.clone() }.named(&format!("{tilt}°"), &[]);
        return Ok(Read { place: Place::Scan(p), values: Vec::new(), look, title, time, init: None, wind: None, lines: None, ground: None, dots: Vec::new(), note: String::new(), source: String::new(), said: Vec::new() });
    }
    let t = table()?;
    let book = Book::open(path, &s.mesh, valid)?;
    let ask = Ask { name: s.var.clone(), look: s.look.clone(), level: s.level.clone(), before: if s.before.is_empty() { None } else if let Ok(t) = moment(&s.before) { Some(Before::Time(t)) } else { Some(Before::File(at_time(&s.before, valid)?.into())) }, from: s.from, max_from: s.max_from, start: a.init.filter(|_| a.panels.len() == 1) };
    let mut got = fields::read(t, &book, &ask, &s.mesh)?;
    least(&mut got.values);
    // Wind and lines on the same places; a wind with levels is taken at the field's own.
    let part = |name: &str| -> Result<Vec<f32>, String> {
        let go = |level: &str| fields::read(t, &book, &Ask { name: name.to_owned(), level: level.to_owned(), ..Ask::default() }, &s.mesh);
        let g = if s.level.is_empty() { go("") } else { go(&s.level).or_else(|_| go("")) }?;
        if g.values.len() == got.values.len() { Ok(g.values) } else { Err(format!("{name} does not lie on the cells of {}", s.var)) }
    };
    let wind = match &a.wind { Some((u, v)) => Some((part(u)?, part(v)?)), None => None };
    let lines = match &a.lines { Some((n, ..)) => Some(part(n)?), None => None };
    let ground = if a.terrain.is_empty() { None } else { Some(part(&a.terrain)?) };
    let mut said = vec![got.said.clone()];
    let (mut dots, mut note) = (Vec::new(), String::new());
    if let Some(s) = fields::same_everywhere(&got.values, &got.look) { said.push(format!("  {s}: was {} filled in this run?", got.look.products[0])); note = s }
    if !s.points.is_empty() {
        let (list, words, counts) = fields::stations(t, Path::new(&at_time(&s.points, valid)?), &got, a.misfit_after)?;
        dots = list.into_iter().map(|p| (p.lon, p.lat, p.value, p.used)).collect();
        (note, _) = (words, said.push(counts));
    }
    Ok(Read { source: book.source(), time: book.time, init: book.init, place: Place::Field(got.place), values: got.values, look: got.look, title: got.title, wind, lines, ground, dots, note, said })
}
fn extent(p: &Place) -> [f64; 4] {
    match p {
        Place::Scan(p) => { let r = 230.0; [p.lon - r / (111.2 * p.lat.to_radians().cos()), p.lon + r / (111.2 * p.lat.to_radians().cos()), p.lat - r / 111.2, p.lat + r / 111.2] }
        Place::Field(fields::Place::Rows { lat, lon, .. } | fields::Place::Mesh { lat, lon }) => {
            let e = |v: &[f32]| v.iter().filter(|x| x.is_finite()).fold((f64::MAX, f64::MIN), |e, x| (e.0.min(f64::from(*x)), e.1.max(f64::from(*x))));
            let (a, b) = (e(lon), e(lat));
            [a.0, a.1, b.0, b.1]
        }
    }
}

/// Colours that come from a file's own values stay as the first picture of a loop had them.
type Held = std::sync::Mutex<Vec<Row>>;
fn picture(a: &Args, door: &Door, held: &Held, valid: Option<DateTime<Utc>>, out: &Path, frame: bool) -> Result<(), String> {
    let t0 = Instant::now();
    let mut reads: Vec<Read> = a.panels.iter().map(|s| read(s, a, valid)).collect::<Result<_, _>>()?;
    if frame {
        let mut h = held.lock().map_err(|e| e.to_string())?;
        if h.is_empty() { *h = reads.iter().map(|r| r.look.clone()).collect() } else { for (r, l) in reads.iter_mut().zip(h.iter()) { r.look = l.clone() } }
    }
    let dark = a.dark.or(a.manner.dark).unwrap_or(reads.iter().any(|r| r.look.dark || matches!(r.place, Place::Scan(_))));
    for r in &mut reads { r.look = r.look.on(dark); if a.safe { r.look = look::safe(&r.look) } if a.manner.bands { r.look = look::banded(&r.look)? } }
    let t1 = Instant::now();
    let when = valid.or(reads[0].time).ok_or("--valid is needed: the file gives no time")?;
    let mut captions: Vec<String> = a.panels.iter().map(|s| s.caption.clone()).collect();
    let shared = reads.iter().all(|r| r.look.shares(&reads[0].look));
    // Several fields on one page: each map says which one it is.
    let mut names: Vec<&str> = reads.iter().map(|r| r.title.as_str()).collect();
    names.dedup();
    if names.len() > 1 { for (c, r) in captions.iter_mut().zip(&reads) { if c.is_empty() { *c = r.title.clone() } } }
    let title = a.title.clone().unwrap_or_else(|| names.join(", "));
    let aspect = {
        let b = match (a.bounds, a.center) { (Some(b), _) => b, (None, Some(_)) => [0.0, 1.0, 0.0, 1.0], _ => extent(&reads[0].place) };
        (b[3] - b[2]) / ((b[1] - b[0]) * ((b[2] + b[3]) * 0.5).to_radians().cos().max(0.05))
    };
    let plan = if a.shaped && a.globe.is_none() && a.world.is_none() && aspect.is_finite() && aspect > 0.0 { Plan::row(a.width, aspect, reads.len(), a.words, a.manner.size)? }
        else { Plan::sized(a.width, a.height, reads.len(), captions.iter().any(|c| !c.is_empty()), shared, a.words, a.manner.size)? };
    let [_, _, w, h] = plan.maps[0];
    let (proj, bounds) = if let Some((lat0, lon0)) = a.globe { (Projection::Globe { lat0, lon0 }, [-180.0, 180.0, -90.0, 90.0]) }
        else if let Some(lon0) = a.world { (Projection::EqualEarth { lon0 }, [lon0 - 180.0, lon0 + 180.0, -90.0, 90.0]) }
        else {
            let b = match (a.bounds, a.center) {
                (Some(b), _) => b,
                (None, Some((la, lo))) => { let d = a.miles * 1.609_344 / 111.195; let c = la.to_radians().cos(); [lo - d / c, lo + d / c, la - d, la + d] }
                _ => extent(&reads[0].place),
            };
            (Projection::for_bounds(b), b)
        };
    // The run's own hills, as under its maps.
    for r in &mut reads {
        if let (Some(metres), Place::Field(fields::Place::Rows { nx, ny, lat, lon })) = (r.ground.take(), &r.place) { rustwx_render::atlas_hook::Painter::terrain(door, *nx, *ny, lat, lon, metres) }
    }
    let scenes: Vec<Arc<Scene>> = plan.maps.iter().zip(&reads).map(|(m, r)| door.scene(proj, bounds, m[2].min(w), m[3].min(h), plan.u, dark, wish(&r.look))).collect::<Result<_, _>>()?;
    let t2 = Instant::now();
    let scales: Vec<Scale> = reads.iter().map(|r| Scale::new(&r.look)).collect::<Result<_, _>>()?;
    let grids: Vec<Option<Cells>> = reads.iter().zip(&scenes).map(|(r, s)| Ok(match &r.place {
        Place::Field(fields::Place::Rows { nx, ny, lat, lon }) => Some(Cells::rows(s, *nx, *ny, lat, lon, Pool::of(&r.look))?),
        Place::Field(fields::Place::Mesh { lat, lon }) => Some(Cells::mesh(lat.clone(), lon.clone())),
        Place::Scan(_) => None,
    })).collect::<Result<_, String>>()?;
    let placed: Vec<Option<_>> = grids.iter().zip(&scenes).map(|(g, s)| g.as_ref().map(|g| g.place(s))).collect();
    let mut panels = Vec::new();
    for (k, r) in reads.iter().enumerate() {
        let marks = Marks {
            radar: match (&r.place, &a.radar) { (Place::Scan(p), n) => Some((p.lon, p.lat, n.clone().unwrap_or_else(|| p.id.clone()))), _ => None },
            circle: a.circle, track: a.track.clone(), stations: a.stations.clone(), dots: r.dots.clone(), traces: a.over.0.clone(), names: a.over.1.clone(),
        };
        let field = match (&r.place, &grids[k], &placed[k]) {
            (Place::Scan(p), ..) => Field::Scan(p),
            (_, Some(g), Some(p)) => Field::Cells { cells: g, placed: p, values: g.values(&r.values) },
            _ => return Err("a map without a place".into()),
        };
        let on = grids[k].as_ref().zip(placed[k].as_ref());
        let lines = match (&r.lines, on, &a.lines) {
            (Some(v), Some((g, p)), Some((_, step, every))) => vec![Lines { placed: p, values: g.mean(v), levels: Vec::new(), step: *step, every: *every, color: if dark { scenes[k].theme.ink } else { [0.09, 0.12, 0.16] }, width: 1.7, centres: true }],
            _ => Vec::new(),
        };
        let arrows = match (&r.wind, on) { (Some((u, v)), Some((g, p))) => Some(Arrows { placed: p, u: g.mean(u), v: g.mean(v), least: 3.0, full: 45.0 }), _ => None };
        panels.push(Panel { field, look: &r.look, scale: &scales[k], mode: if a.cells.unwrap_or(a.manner.cells || r.look.cells) { Mode::Cells } else { Mode::Smooth }, lines, arrows, marks });
    }
    // Model, start and forecast hour; a file's own source where no model is named.
    let run = run_line(if a.model.is_empty() && reads.len() == 1 { &reads[0].source } else { &a.model }, a.init.or(reads[0].init), when, &a.kind);
    let note = std::iter::once(a.note.clone()).chain(reads.iter().map(|r| r.note.clone()).take(1)).filter(|n| !n.is_empty()).collect::<Vec<_>>().join(". ");
    let words = Words { title, run, valid: when.timestamp(), note, captions, bar: a.bar, when: a.when.clone(), since: a.since.map(|t| t.timestamp()) };
    let sc: Vec<&Scene> = scenes.iter().map(|s| &**s).collect();
    let (img, seen) = page::compose(&plan, &words, &sc, &panels);
    let t3 = Instant::now();
    if let Some(d) = out.parent() { std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))? }
    save(&img, out)?;
    let s = |a: Instant, b: Instant| (b - a).as_secs_f64();
    // Where each map lies on the earth, in the line every other door prints.
    for (m, s) in plan.maps.iter().zip(&scenes) {
        if let Some(json) = rustwx_atlas::place::reference(&s.view, bounds, (plan.w, plan.h), *m).and_then(|g| serde_json::to_string(&g).ok()) { println!("GEOREF\t{}\t{json}", out.display()) }
    }
    if frame { println!("FRAME {} {}", when.format("%FT%TZ"), out.display()); return Ok(()) }
    println!("MAP {} valid {} read {:.2} ground {:.2} draw {:.2} png {:.2} s", out.display(), when.format("%FT%TZ"), s(t0, t1), s(t1, t2), s(t2, t3), t3.elapsed().as_secs_f64());
    for l in reads.iter().flat_map(|r| &r.said) { println!("{l}") }
    for (k, m) in seen.iter().enumerate() {
        println!("  map {} range {:?} highest {:?} no-data {}", k + 1, m.range, m.top, m.veiled);
        println!("  towns {}", m.towns.iter().map(|t| format!("{} {}", t.0, t.1.map_or("-".into(), |v| format!("{v:.2}")))).collect::<Vec<_>>().join(", "));
    }
    Ok(())
}
pub fn save(img: &image::RgbaImage, out: &Path) -> Result<(), String> {
    let canvas = rustwx_fast::Canvas { w: img.width() as usize, h: img.height() as usize, px: img.pixels().map(|p| p.0).collect() };
    std::fs::write(out, rustwx_fast::png::encode(&canvas, 6, None)).map_err(|e| format!("{}: {e}", out.display()))
}

/// Model, start and forecast hour.
fn run_line(model: &str, init: Option<DateTime<Utc>>, when: DateTime<Utc>, kind: &str) -> Vec<String> {
    let mut run = vec![model.to_owned()];
    if let Some(i) = init {
        run.push(format!("Init {}", i.format("%H%MZ %b %-d, %Y")));
        let m = (when - i).num_minutes();
        run.push(if m % 60 == 0 { format!("F{:02}", m / 60) } else { format!("F{:02}:{:02}", m / 60, m % 60) });
    }
    run.push(kind.to_owned());
    run
}

fn run() -> Result<(), String> {
    let a = parse(std::env::args().skip(1).collect())?;
    let t = table()?;
    if let Some(f) = &a.list { return fields::list(t, f, a.panels.first().map_or("", |p| &p.mesh)) }
    let held = Held::default();
    let mut door = Door::new(rustwx_atlas::Assets::find(a.pack.clone())?, a.manner, a.dark, a.cells);
    of_a_storm(&mut door);
    if a.times.is_empty() {
        let out = a.out.clone().unwrap_or_else(|| a.out_dir.join("atlas.png"));
        return picture(&a, &door, &held, a.valid, &out, false);
    }
    let t = Instant::now();
    picture(&a, &door, &held, Some(a.times[0]), &a.out_dir.join("0000.png"), true)?;
    use rayon::prelude::*;
    a.times.par_iter().enumerate().skip(1).try_for_each(|(k, t)| picture(&a, &door, &held, Some(*t), &a.out_dir.join(format!("{k:04}.png")), true))?;
    println!("LOOP {} frames {:.1} s", a.times.len(), t.elapsed().as_secs_f64());
    Ok(())
}
/// The first door of the program. A look chosen by name takes the maps (`--look next`, `--look next:NAME,NAME`,
/// `--style NAME`), a file on disk goes straight to it, and `--fields FILE` lists what the table knows of a file.
/// `None`: go on as always, with the look behind the save path when one was asked for.
pub fn door() -> Option<ExitCode> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let has = |k: &str| args.iter().any(|a| a == k);
    if asked().is_some() && has("--film") { return Some(film(&args)) }
    // The ensemble door has a --fields of its own.
    if args.first().is_some_and(|a| a == "--fields") || has("--fields") && has("--field-table") { return Some(main()) }
    if let Some(name) = word(&args).filter(|n| n.0 != "present" && manner::manner(&n.0).is_none()) {
        eprintln!("--look is one of {}, not {}", manner::NAMES.join(", "), name.0);
        return Some(ExitCode::from(2));
    }
    if asked().is_some() && ["--cf", "--panel"].iter().any(|k| has(k)) { return Some(main()) }
    if let Some(code) = again() { return Some(code) }
    if let Err(e) = install() { eprintln!("{e}"); return Some(ExitCode::from(2)) }
    None
}
/// The look asked for and the names it is asked for: `--look next:2m_temperature,sbcape`.
fn word(args: &[String]) -> Option<(String, String)> {
    let v = args.iter().skip_while(|a| *a != "--look" && *a != "--style").nth(1)?;
    let (name, only) = v.split_once(':').unwrap_or((v, ""));
    Some((name.to_owned(), only.to_owned()))
}
fn film(args: &[String]) -> ExitCode {
    let after = |k: &str| args.windows(2).find(|w| w[0] == k).map(|w| w[1].as_str());
    let made = || -> Result<(usize, u64), String> {
        let (out, list) = after("--film").zip(after("--pictures")).ok_or("--film OUT.gif needs --pictures LIST.txt")?;
        let pictures: Vec<String> = std::fs::read_to_string(list).map_err(|e| format!("{list}: {e}"))?.lines().filter(|l| !l.is_empty()).map(str::to_owned).collect();
        let whole = |k: &str, or: u32| after(k).map_or(Ok(or), |v| v.parse().map_err(|_| format!("{k} takes a whole number, not {v}")));
        crate::film::write(Path::new(out), &pictures, whole("--width", 0)?, whole("--tenths", 2)?.clamp(1, 100) as u16)
    };
    match made() { Ok((n, b)) => { println!("FILM {n} pictures {b} bytes"); ExitCode::SUCCESS } Err(e) => { eprintln!("{e}"); ExitCode::from(2) } }
}
pub fn main() -> ExitCode {
    match run() { Ok(()) => ExitCode::SUCCESS, Err(e) => { eprintln!("{e}"); ExitCode::from(2) } }
}

/// For every other door: the program starts itself again without the style's own words, which go into its environment, so
/// that workers it starts draw in the same style. `None` when no style is asked for.
pub fn again() -> Option<ExitCode> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    asked()?;
    let start = || -> Result<ExitCode, String> {
        let mut c = std::process::Command::new(std::env::current_exe().map_err(|e| e.to_string())?);
        let mut it = args.iter();
        while let Some(k) = it.next() {
            let mut word = |name: &str| it.next().cloned().ok_or_else(|| format!("{name} needs a value"));
            match k.as_str() {
                "--style" | "--look" => { let v = word(k)?; let (name, only) = v.split_once(':').unwrap_or((&v, "")); c.env("RUSTWX_STYLE", name); c.env("RUSTWX_LOOK_ONLY", only); }
                "--ground" => { let v = word(k)?; ground(&v)?; c.env("RUSTWX_ATLAS_GROUND", v); }
                "--view" => { let v = word(k)?; view(&v)?; c.env("RUSTWX_ATLAS_VIEW", v); }
                "--colors" => { let v = word(k)?; safe(&v)?; c.env("RUSTWX_ATLAS_COLORS", v); }
                "--ground-pack" => { c.env("RUSTWX_GROUND_DIR", word(k)?); }
                "--field-table" => { c.env(rustwx_fields::VARIABLE, word(k)?); }
                _ => { c.arg(k); }
            }
        }
        // in its own place, so that whoever stops this program stops the one that draws
        #[cfg(unix)]
        return Err(std::os::unix::process::CommandExt::exec(&mut c).to_string());
        #[cfg(not(unix))]
        {
            let done = c.status().map_err(|e| e.to_string())?;
            Ok(ExitCode::from(done.code().map_or(1, |v| v.clamp(0, 255) as u8)))
        }
    };
    Some(start().unwrap_or_else(|e| { eprintln!("{e}"); ExitCode::from(2) }))
}
/// Maps of a hunt have the storm's name in place of the model's, the towns this program knows and words for where they are.
fn of_a_storm(door: &mut Door) {
    door.run = std::env::var("RUSTWX_LOOK_RUN").ok().filter(|n| !n.trim().is_empty());
    if door.run.is_some() {
        door.towns = rw_storms::sum::words::all().map(|(name, lat, lon, people)| rustwx_render::relief::pack::Place { lon, lat, people, zone: String::new(), name: name.to_owned() }).collect();
        door.whereabouts = Some(rw_storms::sum::words::place);
    }
}
/// Put the style behind the save path when the environment names it.
pub fn install() -> Result<(), String> {
    let manner = match std::env::var("RUSTWX_STYLE").as_deref() {
        Err(_) | Ok("" | "present") => return Ok(()),
        Ok(o) => named(o)?,
    };
    let dark = std::env::var("RUSTWX_ATLAS_GROUND").ok().map(|v| ground(&v)).transpose()?;
    let cells = std::env::var("RUSTWX_ATLAS_VIEW").ok().map(|v| view(&v)).transpose()?;
    // A page of another width than the style's own, its height still from the region; small pages with larger letters.
    let mut manner = manner;
    if let Some(w) = std::env::var("RUSTWX_LOOK_WIDTH").ok().and_then(|w| w.parse::<usize>().ok()).filter(|w| (400..=8192).contains(w)) {
        manner.page = (w, w * manner.page.1 / manner.page.0);
        if w < 1400 { manner.size *= 1.2 }
    }
    let mut door = Door::new(rustwx_atlas::Assets::find(None)?, manner, dark, cells);
    of_a_storm(&mut door);
    door.only = std::env::var("RUSTWX_LOOK_ONLY").unwrap_or_default().split(',').map(str::trim).filter(|n| !n.is_empty()).map(str::to_owned).collect();
    // The quick set has names of its own for the products of the look.
    let quick = std::env::args().nth(1).is_some_and(|a| a == "--quick") || std::env::current_exe().is_ok_and(|p| p.file_stem().is_some_and(|n| n == "rw_quick"));
    if quick { let more = crate::quick::looks(&door.only)?; door.only.extend(more) }
    // The page follows the region unless a size was asked for.
    door.fixed = std::env::args().any(|a| a == "--width" || a == "--height");
    door.safe = std::env::var("RUSTWX_ATLAS_COLORS").ok().map(|v| safe(&v)).transpose()?.unwrap_or(false);
    door.hold = Hold::on(Box::new(RunShelf(std::env::var_os(plot_design::SCALE_HOLD_ENV).filter(|v| !v.is_empty()).map(PathBuf::from))));
    (door.plain, door.none) = own_scales(&std::env::args().skip(1).collect::<Vec<_>>(), |n| std::env::var(n).unwrap_or_default());
    if let Some(o) = drawn_in_the_look(&std::env::args().skip(1).collect::<Vec<_>>()) {
        (door.traces, door.names) = over(&o);
    }
    if door.none { eprintln!("look: overlays are drawn on the ordinary maps; all maps of this command keep the ordinary style") }
    else if !door.plain.is_empty() { eprintln!("look: with a scale of your own the ordinary style is kept for {}", door.plain.join(", ")) }
    rustwx_render::atlas_hook::install(Box::new(door))
}
/// The scales of the look lie in the run's folder of held scales, beside those of the ordinary maps and by the same rule
/// for grids; without a folder they hold for this process.
struct RunShelf(Option<PathBuf>);
impl Shelf for RunShelf {
    fn key(&self, name: &str, lat: &[f32], lon: &[f32], nx: usize, ny: usize) -> String {
        plot_design::hold_key(name, lat, lon, nx, ny, plot_design::grid_longer_side_km(lat, lon, nx, ny))
    }
    fn read(&self, key: &str) -> Option<String> { std::fs::read_to_string(plot_design::held_scale_path(self.0.as_deref()?, key)).ok() }
    fn put(&self, key: &str, text: String) -> String {
        let Some(dir) = self.0.as_deref() else { return text };
        plot_design::read_or_publish_held(dir, key, |p| std::fs::read_to_string(p).ok().filter(|t| t.ends_with('}')), |t| Some(t.clone()), || text)
    }
}
/// Products whose range or colours the user has set, and whether that holds for all or overlays are asked for: the
/// ordinary maps draw these as they were asked for.
fn own_scales(args: &[String], env: impl Fn(&str) -> String) -> (Vec<String>, bool) {
    let after = |f: &str| -> Vec<String> { args.windows(2).filter(|w| w[0] == f).map(|w| w[1].clone()).chain(args.iter().filter_map(|a| a.strip_prefix(f)?.strip_prefix('=').map(str::to_owned))).collect() };
    let mut set: Vec<String> = ["--range", "--ladder", "--scale"].into_iter().flat_map(&after).collect();
    for n in ["RUSTWX_RANGES", "RUSTWX_LADDERS", plot_design::SCALES_ENV] { set.extend(env(n).split(';').map(str::to_owned)) }
    let mut names: Vec<String> = set.iter().filter_map(|s| s.split_once('=')).map(|s| s.0.trim().replace("var:", "var_")).filter(|s| !s.is_empty()).collect();
    names.sort(); names.dedup();
    let all = names.iter().any(|n| n == "all") || (!after("--overlays").is_empty() && drawn_in_the_look(args).is_none());
    (names, all)
}
/// Lines and labels of an overlay file as marks of a map.
fn over(o: &rustwx_products::geographic_overlays::MapOverlays) -> (Vec<Trace>, Vec<Name>) {
    let paint = |c: &str| { let c = rustwx_products::geographic_overlays::parse_color(c); [f32::from(c.r) / 255.0, f32::from(c.g) / 255.0, f32::from(c.b) / 255.0] };
    (o.lines.iter().map(|l| Trace { points: l.points.iter().map(|p| (p.1, p.0)).collect(), closed: l.closed, width: l.width as f32, color: paint(&l.color) }).collect(),
        o.labels.iter().map(|l| Name { lon: l.lon, lat: l.lat, text: l.text.clone(), size: l.size.unwrap_or(1.0) as f32, color: paint(l.color.as_deref().unwrap_or("#101418")) }).collect())
}
/// The overlays of this command where they ask to be drawn in the look and hold only what it can draw.
fn drawn_in_the_look(args: &[String]) -> Option<rustwx_products::geographic_overlays::MapOverlays> {
    let file = args.windows(2).find(|w| w[0] == "--overlays").map(|w| w[1].clone()).or_else(|| args.iter().find_map(|a| a.strip_prefix("--overlays=").map(str::to_owned)))?;
    rustwx_products::geographic_overlays::MapOverlays::load(Path::new(&file)).ok().filter(|o| o.for_a_look())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_loop_has_every_time_once_and_unknown_words_are_refused() {
        let go = |s: &str| parse(s.split(' ').map(str::to_owned).collect());
        let a = go("--cf a.nc --variable refc --times 2026-08-20T18:00:00Z/2026-08-20T19:00:00Z/30").unwrap();
        assert_eq!(a.times.len(), 3);
        assert!(go("--cf a.nc --variable refc --colour red").is_err());
        assert!(go("--cf a.nc --variable refc --view hexagon").is_err());
    }
    #[test]
    fn a_scale_of_the_users_keeps_its_map() {
        let args: Vec<String> = ["--range", "sbcape=0:4000", "--ladder=var:wrf_pblh=mine.json"].iter().map(|s| (*s).to_owned()).collect();
        assert_eq!(own_scales(&args, |n| if n == "RUSTWX_SCALES" { "2m_temperature=25:55;".into() } else { String::new() }), (vec!["2m_temperature".into(), "sbcape".into(), "var_wrf_pblh".into()], false));
        assert!(own_scales(&["--overlays".into(), "a.json".into()], |_| String::new()).1);
        assert_eq!(own_scales(&[], |_| String::new()), (Vec::new(), false));
    }
    #[test]
    fn the_scales_of_a_run_lie_beside_those_of_the_ordinary_maps() {
        let dir = std::env::temp_dir().join(format!("look-shelf-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let (one, two) = (RunShelf(Some(dir.clone())), RunShelf(Some(dir.clone())));
        // Half a degree is a small grid: one scale for all of them, as on the ordinary maps.
        let key = one.key("look.x", &[40.0, 40.0, 40.5, 40.5], &[-90.0, -89.5, -90.0, -89.5], 2, 2);
        assert_eq!(key, "look.x.small-grids");
        assert_eq!((one.read(&key), one.put(&key, "{1}".into())), (None, "{1}".into()));
        assert_eq!((two.put(&key, "{2}".into()), two.read(&key)), ("{1}".into(), Some("{1}".into())));
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(RunShelf(None).put(&key, "{3}".into()), "{3}");
    }
    #[test]
    fn a_rain_total_says_its_hours() {
        let (a, b) = (moment("2026-08-20T16:00:00Z").unwrap(), moment("2026-08-21T00:00:00Z").unwrap());
        assert_eq!(fields::over_hours(&look::look("rain_total").unwrap(), Some(a), Some(b)).title, "8-hour Precipitation (in)");
        assert_eq!(fields::over_hours(&look::look("rain_1h").unwrap(), Some(a), Some(b)).title, "1-hour Precipitation (in)");
        assert_eq!(fields::over_hours(&look::look("rain_total").unwrap(), None, Some(b)).title, "Total Precipitation (in)");
    }
}

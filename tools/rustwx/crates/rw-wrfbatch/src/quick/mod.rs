//! The quick set: the maps of every five-minute time of a run, drawn as the times come.
//!
//! One table (`quick.json`) says which maps, their colours and where each comes from. A run is a Zarr store of five-minute
//! maps, a WRF history file, or a folder of them. The sums since the start (rain so far, snow so far) lie in a small state
//! file, so a new time needs its own data alone; without the file they are made again from the start.
mod calc;
mod draw;
mod frame;
mod keep;
mod store;
mod table;

use calc::{Gap, Maker};
use draw::{Easel, Look, Words, range};
use frame::Source;
use keep::{Index, Sums, mix};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::PathBuf;
use std::time::{Duration, Instant};
use table::{Field, Table};

const USAGE: &str = "rw_quick IN... --out DIR [--fields quick|radar,gust,...] [--net NAME] [--domain N] [--minutes A-B] [--last] [--watch] [--until MINUTE] [--poll SECONDS] [--patience SECONDS] [--width 1600] [--threads N] [--state FILE] [--table FILE] [--start YYYYMMDDHH] [--label WORDS] [--again] [--numbers DIR] [--times] [--look next]
  IN        a store of five-minute maps (subh.zarr), the history files of one domain, or a folder of them
  --minutes minutes since the start of the run, 1985-2040; without it every time that is there
  --watch   goes on and draws each new time as it comes, until --until or until it is stopped
  --again   draws once more what is already in the index; a map whose input was written anew is drawn anew in any case
  --look    next, atlas, relief, tv, phone, ...: another look for every map
            (a map that could not be read, drawn or written is named, and the command then ends with an error)
  --numbers also writes the numbers of each map: 4-byte floats, rows from the south";

struct Options { inputs: Vec<PathBuf>, out: PathBuf, fields: String, net: String, domain: Option<u32>, minutes: Option<(i64, i64)>, last: bool, watch: bool, until: Option<i64>, poll: f64, patience: f64, width: u32, threads: usize, state: Option<PathBuf>, table: Option<PathBuf>, start: Option<i64>, label: Option<String>, again: bool, times: bool, numbers: Option<PathBuf> }

impl Options {
    fn parse(args: &[String]) -> Result<Self, String> {
        let mut o = Self { inputs: Vec::new(), out: PathBuf::new(), fields: "quick".into(), net: String::new(), domain: None, minutes: None, last: false, watch: false, until: None, poll: 0.5, patience: 20.0, width: 1600, threads: std::thread::available_parallelism().map_or(4, |n| n.get()), state: None, table: None, start: None, label: None, again: false, times: false, numbers: None };
        let mut it = args.iter();
        while let Some(a) = it.next() {
            let mut next = || it.next().cloned().ok_or_else(|| format!("{a} needs a value\n{USAGE}"));
            fn num<T: std::str::FromStr>(a: &str, v: String) -> Result<T, String> { v.parse().map_err(|_| format!("{a}: {v} is no number")) }
            match a.as_str() {
                "--out" => o.out = next()?.into(),
                "--fields" | "--products" => o.fields = next()?,
                "--net" => o.net = next()?,
                "--domain" => o.domain = Some(num(a, next()?.trim_start_matches('d').to_owned())?),
                "--minutes" => { let v = next()?; let (x, y) = v.split_once('-').unwrap_or((&v, &v)); o.minutes = Some((num(a, x.into())?, num(a, y.into())?)) }
                "--last" => o.last = true,
                "--watch" => o.watch = true,
                "--until" => o.until = Some(num(a, next()?)?),
                "--poll" => o.poll = num::<f64>(a, next()?)?.clamp(0.05, 60.0),
                "--patience" => o.patience = num::<f64>(a, next()?)?.max(0.0),
                "--width" => o.width = num::<u32>(a, next()?)?.clamp(400, 8000),
                "--threads" => o.threads = num::<usize>(a, next()?)?.clamp(1, 256),
                "--state" => o.state = Some(next()?.into()),
                "--table" => o.table = Some(next()?.into()),
                "--start" => { let v = next()?; o.start = Some(store::run_start(&v).ok_or_else(|| format!("--start: {v} is not YYYYMMDDHH"))?) }
                "--label" => o.label = Some(next()?),
                "--again" => o.again = true,
                "--times" => o.times = true,
                "--numbers" => o.numbers = Some(next()?.into()),
                x if x.starts_with("--") => return Err(format!("{x} is not known\n{USAGE}")),
                x => o.inputs.push(x.into()),
            }
        }
        if o.inputs.is_empty() || o.out.as_os_str().is_empty() { return Err(USAGE.into()) }
        if o.inputs.len() > 1 && o.inputs.iter().any(|p| !p.is_file()) { return Err("one store or folder at a time, or the history files of one domain".into()) }
        Ok(o)
    }
}

/// The products of another look behind the names of quick maps.
pub fn looks(names: &[String]) -> Result<Vec<String>, String> { Ok(Table::builtin()?.looks(names)) }
/// `rw_wrfbatch --quick ...`
pub fn try_cli(args: &[String]) -> Option<Result<(), String>> { (args.first()? == "--quick").then(|| cli(&args[1..])) }

/// The second Sunday of March to the first of November, at 2 in the morning: the clock of the west coast.
fn pacific(unix: i64) -> (chrono::DateTime<chrono::Utc>, &'static str) {
    use chrono::{Datelike, TimeZone, Utc};
    let t = Utc.timestamp_opt(unix, 0).single().unwrap_or_default();
    let sunday = |month: u32, nth: u32, hour: u32| { let first = Utc.with_ymd_and_hms(t.year(), month, 1, hour, 0, 0).unwrap(); first + chrono::Duration::days(i64::from((7 - first.weekday().num_days_from_sunday()) % 7 + 7 * (nth - 1))) };
    let summer = t >= sunday(3, 2, 10) && t < sunday(11, 1, 9);
    (t - chrono::Duration::hours(if summer { 7 } else { 8 }), if summer { "PDT" } else { "PST" })
}
/// Adds up the numbers of the milliseconds in a record.
fn count(sum: &mut BTreeMap<String, f64>, v: &Value, name: &str) {
    match v {
        Value::Object(o) => for (k, v) in o { count(sum, v, &if name.is_empty() { k.clone() } else { format!("{name}.{k}") }) },
        Value::Number(n) if name.ends_with("_ms") => *sum.entry(name.trim_end_matches("_ms").to_owned()).or_default() += n.as_f64().unwrap_or(0.0),
        _ => {}
    }
}
fn lead(at: i64) -> String {
    let (h, m, s) = (at / 3600, at / 60 % 60, at % 60);
    let parts: Vec<String> = [(h, "h"), (m, "min"), (s, "s")].iter().filter(|p| p.0 > 0).map(|p| format!("{} {}", p.0, p.1)).collect();
    if parts.is_empty() { "0 min".into() } else { parts.join(" ") }
}
/// A time as minutes since the start: 65, or 10.5 where it is not on a whole minute.
fn minute(at: i64) -> String { if at % 60 == 0 { (at / 60).to_string() } else { format!("{:.4}", at as f64 / 60.0).trim_end_matches('0').to_owned() } }
/// A time in a file's name: 00065, or 00010-20 at 20 seconds after minute 10.
fn stem(at: i64) -> String { if at % 60 == 0 { format!("{:05}", at / 60) } else { format!("{:05}-{:02}", at / 60, at % 60) } }
fn span(l: &[i64]) -> String { if l.len() == 1 { minute(l[0]) } else { format!("{}-{}", minute(l[0]), minute(l[l.len() - 1])) } }

/// A map that was tried and could not be made: when, from what, and how long to leave it.
struct Tried { when: Instant, mark: u64, wait: f64 }

/// A run being drawn.
struct Job<'a> {
    o: &'a Options, src: &'a dyn Source, table: &'a Table, fields: Vec<Field>, looks: HashMap<String, Look>, easel: Easel, sums: Sums, state: PathBuf, index: Index,
    /// What the maps depend on beside their input: size, look, label.
    dress: u64,
    tried: HashMap<(i64, String), Tried>,
    /// Inputs that were written anew, and since when they are as they are now.
    fresh: HashMap<(i64, String), (u64, Instant)>,
    first_seen: HashMap<i64, Instant>,
    /// The last look at every time, not only at the newest ones.
    looked: Option<Instant>,
    /// A time up to the last one that was asked for is still coming in.
    waiting: bool,
    /// The list or the sums could not be written.
    unsaved: Option<String>,
    faults: BTreeMap<(i64, String), String>,
}

impl Job<'_> {
    fn words(&self, f: &Field, r: &table::Rule, at: i64) -> Words {
        let unix = self.src.start() + at;
        let s = if unix % 60 == 0 { "" } else { ":%S" };
        let utc = chrono::DateTime::from_timestamp(unix, 0).unwrap_or_default();
        let when = if self.src.net().clock == "pacific" { let (t, zone) = pacific(unix); format!("{} {zone} ({} UTC)", t.format(&format!("%a %b %-d, %-I:%M{s} %p")), utc.format(&format!("%-d %b %H:%M{s}"))) } else { utc.format(&format!("%a %b %-d %Y, %H:%M{s} UTC")).to_string() };
        let note = if r.note.is_empty() { &f.note } else { &r.note };
        let start = chrono::DateTime::from_timestamp(self.src.start(), 0).unwrap_or_default();
        Words {
            title: format!("{}{}", if r.title.is_empty() { &f.title } else { &r.title }, if f.unit.is_empty() { String::new() } else { format!(" ({})", f.unit) }),
            left: if note.is_empty() { when } else { format!("{when}, {note}") },
            right: format!("{}, {} after {}", self.src.label(), lead(at), start.format("%a %b %-d %H UTC")),
            none: f.none.clone(),
        }
    }
    fn mark(&self, maker: &Maker, at: i64, f: &Field) -> u64 { mix(self.dress, &maker.mark(at, &f.from, &f.arrows).to_le_bytes()) }
    /// Draws these fields at these times, which are read together. Whatever goes wrong stays with its own map.
    fn batch(&mut self, times: &[i64], fields: &[Field]) -> usize {
        let t0 = Instant::now();
        let mut maker = Maker::new(self.src, self.table, &self.sums);
        let jobs: Vec<(i64, &Field)> = times.iter().flat_map(|m| fields.iter().map(move |f| (*m, f))).collect();
        // before the reading, so that what is written anew meanwhile is seen at the next look
        let marks: Vec<u64> = jobs.iter().map(|(m, f)| self.mark(&maker, *m, f)).collect();
        for (k, m) in times.iter().enumerate() { if k == 0 || self.src.batch(*m) != self.src.batch(times[k - 1]) { maker.warm(*m, fields) } }
        let read = t0.elapsed();
        let before: BTreeMap<String, Vec<(i64, u64)>> = self.sums.0.iter().map(|s| (s.0.clone(), s.1.steps.clone())).collect();
        maker.sum(times, fields, &mut self.sums);
        let summed = t0.elapsed();
        let (maker, me) = (&maker, &*self);
        let pieces: std::sync::Mutex<BTreeMap<String, f64>> = std::sync::Mutex::default();
        let done = self.easel.each(&jobs, |(m, f), map| -> Result<Value, Gap> {
            let r = maker.way(*m, &f.from).map_err(|w| Gap::absent(format!("needs {w}")))?;
            if let Some(g) = maker.gap(*m, r) { return Err(g) }
            let mut make = || -> Result<Value, String> {
                let v = maker.follow(*m, r, &f.unit)?;
                let extent = range(&v);
                if let Some(d) = &me.o.numbers { keep::put(&d.join(format!("{}/{}.f32", f.name, stem(*m))), &v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())? }
                let wind = if f.arrows.is_empty() { None } else { me.src.wind(*m, &f.arrows)? };
                let file = format!("{}/{}.png", f.name, stem(*m));
                let drawn = me.easel.draw(map, f, &me.looks[&f.name], &me.words(f, r, *m), v, wind, &me.o.out.join(&file))?;
                if me.o.times { count(&mut pieces.lock().unwrap(), &drawn.pieces, ""); }
                let mut e = json!({ "file": file, "width": drawn.size[0], "height": drawn.size[1] });
                if let Some((a, b)) = extent { e["low"] = a.into(); e["high"] = b.into() }
                if !r.title.is_empty() { e["title"] = r.title.clone().into() }
                Ok(e)
            };
            make().map_err(Gap::fault)
        });
        let good = done.iter().filter(|r| r.is_ok()).count();
        let mut lacks: BTreeMap<String, Vec<i64>> = BTreeMap::new();
        let mut news = false;
        for (((m, f), r), mark) in jobs.iter().zip(done).zip(marks) {
            let key = (*m, f.name.clone());
            let mut entry = self.index.entry(*m).unwrap_or_else(|| json!({ "minute": if m % 60 == 0 { json!(m / 60) } else { json!(*m as f64 / 60.0) }, "valid": chrono::DateTime::from_timestamp(self.src.start() + m, 0).unwrap_or_default().format("%Y-%m-%dT%H:%M:%SZ").to_string(), "maps": {}, "missing": {} }));
            self.fresh.remove(&key);
            match r {
                Ok(mut e) => {
                    e["source"] = format!("{mark:016x}").into();
                    entry["maps"][&f.name] = e;
                    if let Some(o) = entry["missing"].as_object_mut() { o.remove(&f.name); }
                    self.tried.remove(&key);
                    self.faults.remove(&key);
                }
                Err(g) => {
                    // what was drawn before was drawn from something else
                    if let Some(o) = entry["maps"].as_object_mut() { o.remove(&f.name); }
                    if entry["missing"][&f.name] != g.why.as_str() { lacks.entry(format!("{}: {}", f.name, g.why)).or_default().push(*m) }
                    entry["missing"][&f.name] = g.why.clone().into();
                    let least = self.o.patience.max(5.0);
                    let wait = if g.fault { self.tried.get(&key).map_or(least, |t| (2.0 * t.wait).clamp(least, 600.0)) } else { least };
                    self.tried.insert(key.clone(), Tried { when: Instant::now(), mark, wait });
                    if g.fault { self.faults.insert(key, g.why); } else { self.faults.remove(&key); }
                }
            }
            news |= self.index.entry(*m).as_ref() != Some(&entry);
            self.index.add(*m, entry);
        }
        // a sum that was dropped, made again or carried on belongs into the file
        let sums = self.sums.0.iter().any(|s| before.get(s.0) != Some(&s.1.steps));
        if news || sums { self.save(sums) }
        for (w, at) in lacks { println!("MISSING\t{}\t{w}", span(&at)) }
        if self.o.times { println!("TIMES\tms of all maps together\t{}", pieces.into_inner().unwrap().iter().filter(|t| *t.1 > 0.0).map(|t| format!("{} {}", t.0, t.1)).collect::<Vec<_>>().join(", ")) }
        if good > 0 || !self.o.watch { println!("DRAWN\t{}\t{good} maps\t{:.2} s (reading {:.2}, sums {:.2}, drawing {:.2})", span(times), t0.elapsed().as_secs_f64(), read.as_secs_f64(), (summed - read).as_secs_f64(), (t0.elapsed() - summed).as_secs_f64()) }
        self.src.done(times[times.len() - 1]);
        good
    }
    /// Writes the list and, after it, the sums: a time whose sums the state holds has its maps.
    fn save(&mut self, sums: bool) {
        let sums = sums || self.unsaved.is_some();
        let done = self.index.write().and_then(|()| if sums { self.sums.write(&self.state, &self.src.run()) } else { Ok(()) });
        if let Err(e) = &done { if self.unsaved.as_ref() != Some(e) { println!("AGAIN\t{e}") } }
        self.unsaved = done.err();
    }
    /// What to draw now, in bundles of times that are read together and want the same fields: times that are new, maps that
    /// were left out and can be made now, and maps whose input was written anew.
    fn next(&mut self) -> Vec<(Vec<i64>, Vec<Field>)> {
        let mut out: Vec<(Vec<i64>, Vec<Field>)> = Vec::new();
        let mut all = self.src.times();
        if let Some((a, b)) = self.o.minutes { all.retain(|m| (60 * a..=60 * b).contains(m)) }
        // files that are named are drawn alone; the others of the run only help with sums and steps
        if !self.o.watch { if let Some(l) = self.src.of_files(&self.o.inputs) { all.retain(|m| l.contains(m)) } }
        if self.o.last { all = all.split_off(all.len().saturating_sub(1)) }
        let again = self.o.again && self.looked.is_none();
        let every = !self.o.watch || self.looked.is_none_or(|t| t.elapsed().as_secs_f64() > 30.0);
        if every { self.looked = Some(Instant::now()) }
        let newest = self.index.newest(24);
        let maker = Maker::new(self.src, self.table, &self.sums);
        // sums that change because a time before them did
        let mut changed: BTreeSet<String> = BTreeSet::new();
        self.waiting = false;
        for m in all {
            let known = self.index.has(m);
            if !known && self.o.watch && !self.src.whole(m) && self.first_seen.entry(self.src.batch(m)).or_insert_with(Instant::now).elapsed().as_secs_f64() < self.o.patience {
                self.waiting |= self.o.until.is_none_or(|u| m <= 60 * u);
                continue
            }
            if known && !every && m < newest && changed.is_empty() { continue }
            let mut want = Vec::new();
            for f in &self.fields {
                let way = maker.way(m, &f.from);
                let sum = way.as_ref().is_ok_and(|r| !r.sum_of.is_empty());
                let mark = self.mark(&maker, m, f);
                let key = (m, f.name.clone());
                let due = again || match (self.index.drawn(m, &f.name), &way) {
                    // the map stays though its input is gone
                    (Some(_), Err(_)) => false,
                    (Some(from), Ok(_)) => {
                        let anew = from != format!("{mark:016x}");
                        if !anew { self.fresh.remove(&key); }
                        // a file that is still being written changes on: it is drawn when it has been still for a moment
                        let still = anew && (!self.o.watch || { let e = self.fresh.entry(key).or_insert_with(|| (mark, Instant::now())); if e.0 != mark { *e = (mark, Instant::now()) } e.1.elapsed().as_secs_f64() >= 2.0 });
                        if still && sum { changed.insert(f.name.clone()); }
                        still || sum && changed.contains(&f.name)
                    }
                    (None, Err(w)) => self.index.missing(m, &f.name) != Some(format!("needs {w}").as_str()),
                    (None, Ok(_)) => self.tried.get(&key).is_none_or(|t| t.mark != mark || t.when.elapsed().as_secs_f64() >= t.wait),
                };
                if due { want.push(f.clone()) }
            }
            if want.is_empty() { continue }
            match out.last_mut() {
                Some((l, f)) if self.src.batch(l[0]) == self.src.batch(m) && f.iter().map(|f| &f.name).eq(want.iter().map(|f| &f.name)) => l.push(m),
                _ => out.push((vec![m], want)),
            }
        }
        out
    }
}

/// Draws the quick set of a run.
pub fn cli(args: &[String]) -> Result<(), String> {
    if args.iter().any(|a| a == "--help" || a == "-h") { println!("{USAGE}"); return Ok(()) }
    let o = Options::parse(args)?;
    let t0 = Instant::now();
    // The maps are drawn on the processors: beside a running model the card is the model's. A card that is named is used.
    if std::env::var_os("RUSTWX_RASTER_DEVICE").is_none() {
        // SAFETY: nothing is being read or drawn yet, so no other thread looks at the environment.
        unsafe { std::env::set_var("RUSTWX_RASTER_DEVICE", "cpu") }
    }
    let _ = rustwx_render::threads::pool_builder().num_threads(o.threads).build_global();
    let table = Table::read(o.table.as_deref())?;
    let fields = table.chosen(&o.fields)?;
    let looks = fields.iter().map(|f| Ok((f.name.clone(), Look::of(f, &table)?))).collect::<Result<HashMap<_, _>, String>>()?;
    let mut said = String::new();
    let src = loop {
        match frame::run(&o.inputs[0], &table, &o.net, o.domain, o.start, o.label.as_deref()) {
            Ok(s) => break s,
            // a watcher may be started before its run; a wrong word is wrong at once
            Err(e) if o.watch && e.wait && t0.elapsed() < Duration::from_secs(6 * 3600) => { if said != e.why { println!("WAITING\t{}", e.why); said = e.why } std::thread::sleep(Duration::from_secs_f64(o.poll)) }
            Err(e) => return Err(e.why),
        }
    };
    let (net, cells) = (src.net(), src.net().ny * src.net().nx);
    let easel = Easel::new(net, o.width, o.threads)?;
    let state = o.state.clone().unwrap_or_else(|| o.out.join("sums.bin"));
    let (sums, why) = Sums::read(&state, &src.run(), cells);
    if let Some(w) = why { println!("NOTE\t{w}") }
    let head = json!({
        "run": src.run(), "label": src.label(), "net": net.name, "start": chrono::DateTime::from_timestamp(src.start(), 0).unwrap_or_default().format("%Y-%m-%dT%H:%M:%SZ").to_string(),
        "rows": net.ny, "columns": net.nx,
        // the bar of another look lies on its picture and follows the values
        "fields": fields.iter().map(|f| json!({ "name": f.name, "title": f.title, "unit": f.unit, "legend": if rustwx_render::atlas_hook::painter().is_some() { Value::Null } else { looks[&f.name].legend() } })).collect::<Vec<_>>(),
    });
    let index = Index::open(&o.out.join("index.json"), head, &table.fields.iter().map(|f| f.name.as_str()).collect::<Vec<_>>());
    let look: Vec<String> = ["RUSTWX_STYLE", "RUSTWX_LOOK_ONLY", "RUSTWX_ATLAS_GROUND", "RUSTWX_ATLAS_VIEW", "RUSTWX_ATLAS_COLORS"].iter().map(|v| std::env::var(v).unwrap_or_default()).collect();
    let dress = mix(0, format!("{}|{}|{}", o.width, src.label(), look.join("|")).as_bytes());
    let mut job = Job { o: &o, src: &*src, table: &table, fields, looks, easel, sums, state, index, dress, tried: HashMap::new(), fresh: HashMap::new(), first_seen: HashMap::new(), looked: None, waiting: false, unsaved: None, faults: BTreeMap::new() };
    println!("READY\t{} x {} cells, maps of {} x {} pixels, {} at a time\t{:.2} s", net.ny, net.nx, job.easel.width, job.easel.height, o.threads, t0.elapsed().as_secs_f64());
    let (mut drawn, mut maps) = (BTreeSet::new(), 0);
    loop {
        let work = job.next();
        for (times, fields) in &work {
            let n = job.batch(times, fields);
            if n > 0 { drawn.extend(times.iter().copied()); maps += n }
        }
        if !o.watch { break }
        if job.unsaved.is_some() { job.save(true) }
        if o.until.is_some_and(|u| job.index.has(60 * u)) && !job.waiting { break }
        std::thread::sleep(Duration::from_secs_f64(o.poll));
    }
    if maps == 0 && !o.watch && job.faults.is_empty() { println!("NOTE\tnothing new to draw (--again draws a time once more)") }
    println!("DONE\t{} times\t{:.2} s\t{}", drawn.len(), t0.elapsed().as_secs_f64(), o.out.join("index.json").display());
    if let Some(e) = job.unsaved { return Err(e) }
    if let Some(((m, f), w)) = job.faults.iter().next() { return Err(format!("{} maps could not be made, the first of them {f} at minute {}: {w}", job.faults.len(), minute(*m))) }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn the_coast_clock_knows_summer() {
        let at = |s: &str| { let (t, z) = pacific(chrono::DateTime::parse_from_rfc3339(s).unwrap().timestamp()); format!("{} {z}", t.format("%d %H:%M")) };
        assert_eq!(at("2026-12-30T10:05:00Z"), "30 02:05 PST");
        assert_eq!(at("2026-07-01T07:00:00Z"), "01 00:00 PDT");
        assert_eq!(at("2026-03-08T09:59:00Z"), "08 01:59 PST");
        assert_eq!(at("2026-03-08T10:00:00Z"), "08 03:00 PDT");
        assert_eq!(at("2026-11-01T09:00:00Z"), "01 01:00 PST");
    }
    #[test]
    fn a_wrong_word_is_named() {
        let p = |s: &str| Options::parse(&s.split(' ').map(str::to_owned).collect::<Vec<_>>());
        assert_eq!(p("a --out b --minutes 5-60").unwrap_or_else(|e| panic!("{e}")).minutes, Some((5, 60)));
        assert!(p("a --out b --colour red").err().unwrap().contains("--colour"));
        assert!(p("a").is_err() && p("a c --out b").is_err());
        assert_eq!((lead(1985 * 60), lead(20), lead(0)), ("33 h 5 min".into(), "20 s".into(), "0 min".into()));
        assert_eq!((minute(3900), minute(620), stem(3900), stem(620)), ("65".into(), "10.3333".into(), "00065".into(), "00010-20".into()));
    }
}

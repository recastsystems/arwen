//! One table for every variable that can be drawn: its names, unit, colours, height and title. It is read when the
//! program starts, so a new variable is one row in a file and no new program. Every style takes its rows from here.
pub mod auto;
pub mod fit;
pub mod level;
pub mod unit;
pub use fit::Fit;
pub use level::Level;
use serde::Deserialize;
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
pub use unit::Units;

/// The unit a name of the table carries behind it: `vis_mi [mi]` where files name none, `flux [=g/m/s]` whatever they say.
#[derive(Clone, Debug, PartialEq)]
pub struct Given { pub unit: String, pub always: bool }

/// One quantity: what it is called in files and requests, and how it looks.
#[derive(Deserialize, Clone, Debug, Default)]
#[serde(default, deny_unknown_fields)]
pub struct Row {
    pub products: Vec<String>,
    /// The names files give this quantity. `{}` stands for any level or number (`temperature_{}hPa`) and goes into the title.
    pub variables: Vec<String>,
    pub standard_names: Vec<String>,
    /// Dimensions one of which the variable must have, for names that mean two things: `u` on the edges of a mesh and
    /// `u` on its cells.
    pub on: Vec<String>,
    /// Field with level; the unit is put behind it unless the title has one.
    pub title: String,
    /// The unit it is shown in.
    pub unit: String,
    /// Another row whose colours and habits this one takes; what stands here wins.
    pub like: String,
    pub factor: Option<f32>,
    /// The numbers are differences: K becomes °F without the 32.
    pub difference: bool,
    /// The sign is dropped (a downdraft's strength).
    pub magnitude: bool,
    /// Numbers that mean "nothing here".
    pub none: Vec<f32>,
    /// "max", "min", "mean", "total": since the last output of the run. "run max", "run min", "run total": since its start.
    pub over: String,
    /// The height a field with levels is drawn at when none is asked for: see `Level`.
    pub level: String,
    /// The product whose row is used instead when a height above the lowest is asked for.
    pub aloft: String,
    /// A quantity made of others in the file: `{"speed": ["u10", "v10"]}`, `{"dewpoint": ["q2", "surface_pressure"]}`,
    /// `{"minus": ["a", "b"]}`. Each part may itself be `a-b`.
    pub made: BTreeMap<String, Vec<String>>,
    pub stops: Vec<(f32, String)>,
    /// The same on dark ground, where other colours carry better.
    pub night: Vec<(f32, String)>,
    /// The colours for `--colors safe`, where the plain ones set red against green.
    pub safe: Vec<(f32, String)>,
    /// In place of `stops`: values, and the name of a ramp of the table whose colours are laid over them. A ramp alone
    /// takes its values from the file.
    pub levels: Vec<f32>,
    /// In place of `levels`: distances from the middle value of the map that is drawn first (its median, a whole number),
    /// for a quantity that varies little about a value nobody knows beforehand: the pressure in a nest of 50 km. The run
    /// keeps the levels, and its bar shows all of them.
    pub around: Vec<f32>,
    pub ramp: String,
    /// Sizes from small to large on both sides of zero, with a two-sided ramp.
    pub two_sided: Vec<f32>,
    /// Codes: value, colour ("" leaves the ground bare), name. The bar shows the names.
    pub classes: Vec<(f32, String, String)>,
    /// How the difference of two states looks: the sizes from small to large, and a two-sided ramp.
    pub change: Option<Change>,
    /// The station values that belong to it, by their names in a file of points.
    pub points: Vec<String>,
    /// Each colour holds from its value to the next one (rain, flood depth); else the colours run into each other.
    pub steps: bool,
    /// The bar goes by value instead of giving every stop the same room.
    pub even: bool,
    pub ticks: Vec<f32>,
    pub tick: Option<f32>,
    pub words: Vec<(f32, String)>,
    /// The bar always shows this range.
    pub range: Option<(f32, f32)>,
    /// The bar keeps the range of the first map of a run, with room on both sides, so that it does not jump from one
    /// time to the next.
    pub steady: bool,
    /// Under `clear` the ground is bare; from `solid` up the colour stands at full strength.
    pub clear: Option<f32>,
    pub solid: Option<f32>,
    /// Anything smaller is the dust of the arithmetic, not weather: a row whose levels come from the values leaves it out.
    pub least: Option<f32>,
    /// From this value up the ground is bare (visibility, ceiling: the low values matter).
    pub bare_from: Option<f32>,
    pub opaque: bool,
    /// Where several cells share a pixel: "max", "min", "size" (the largest of either sign), or else their mean.
    pub pool: String,
    pub land: bool,
    /// A cell of the run without a value is a river, a creek or a flat that always holds water, not dry ground.
    pub standing: bool,
    pub sea: bool,
    /// "at": the value of the cell a town lies in. "most": the largest within ten miles.
    pub towns: String,
    pub decimals: usize,
    pub peak: Option<String>,
    /// A pale sea, for colours that begin in blue.
    pub quiet: bool,
    pub dark: bool,
    /// Every cell as it is, with its own edges.
    pub cells: bool,
    /// Grey where there is no value at all.
    pub veil: Option<bool>,
    /// How much of the ground's light falls on the colours; little, or the bar would not be the map's colour.
    pub light: Option<f32>,
    /// Ticks without their sign: the words say which side is which.
    pub unsigned: bool,
    /// Drawn for a town: roads from the ground pack, finer shores.
    pub town_scale: bool,
    pub note: String,
    /// Two-sided colours: nothing is drawn nearer to zero than this. Set from `two_sided` or `change`.
    #[serde(skip)]
    pub middle: Option<f32>,
    #[serde(skip)]
    pub given: BTreeMap<String, Given>,
}
#[derive(Deserialize, Clone, Debug, Default)]
#[serde(default, deny_unknown_fields)]
pub struct Change { pub levels: Vec<f32>, pub ramp: String, pub level: String, pub unit: String }
#[derive(Deserialize, Clone, Debug, Default)]
#[serde(default, deny_unknown_fields)]
pub struct Ramp { pub day: Vec<String>, pub night: Vec<String> }
/// Letters before a variable's name: `inc_theta` and `chg_radar_qv` are changes of a variable, `an_t2m` the variable itself.
#[derive(Deserialize, Clone, Debug, Default)]
#[serde(default, deny_unknown_fields)]
pub struct Prefix { pub prefix: String, pub words: String, pub change: bool }
/// Where the values of a dimension lie: the names of its places, or a list of cell numbers of another net.
#[derive(Deserialize, Clone, Debug, Default)]
#[serde(default, deny_unknown_fields)]
pub struct Net { pub dims: Vec<String>, pub lat: Vec<String>, pub lon: Vec<String>, pub index: Vec<String>, pub into: String }
/// How the levels of a dimension are called, and the variable with their pressures where they are pressure levels.
#[derive(Deserialize, Clone, Debug, Default)]
#[serde(default, deny_unknown_fields)]
pub struct Stack { pub dim: String, pub lowest: String, pub last: String, pub k: String, pub values: String, pub default: String }
/// The names in a file of points; `{}` is the letters before a value's name, or the value's name itself.
#[derive(Deserialize, Clone, Debug, Default)]
#[serde(default, deny_unknown_fields)]
pub struct Points { pub lat: Vec<String>, pub lon: Vec<String>, pub used: Vec<String>, pub first: Vec<String>, pub after: Vec<String> }

#[derive(Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
struct Raw {
    #[allow(dead_code)] // words for the reader of the file
    about: Value,
    units: Map<String, Value>, same: Vec<(String, String)>, show: Vec<(String, String)>, ramps: BTreeMap<String, Ramp>, parts: BTreeMap<String, String>, prefixes: Vec<Prefix>, nets: Vec<Net>, stacks: Vec<Stack>,
    points: Option<Points>, skip: Vec<String>, rows: Vec<Map<String, Value>>,
}
pub struct Table {
    pub rows: Vec<Row>, pub units: Units,
    /// What a quantity without a row is shown in: a unit of its kind, and the one shown.
    pub show: Vec<(String, String)>,
    pub ramps: BTreeMap<String, Ramp>,
    /// What short names inside a variable's name mean (`t2m` is the 2 m temperature).
    pub parts: BTreeMap<String, String>,
    pub prefixes: Vec<Prefix>, pub nets: Vec<Net>, pub stacks: Vec<Stack>, pub points: Points,
    /// Names that belong to the mesh or to bookkeeping, not to weather: they are not listed as missing a row.
    pub skip: Vec<String>,
    /// Where it was read from.
    pub source: String,
}
/// A row found for a variable, with what the variable's own name adds.
#[derive(Clone, Debug)]
pub struct Found {
    pub row: Row,
    /// The unit the file's numbers are in.
    pub from: String,
    /// The variable is itself the difference of two states.
    pub change: bool,
    /// What the name says besides ("Radar Echo", "First Guess").
    pub words: String,
}

const BUILT_IN: &str = include_str!("../data/fields.json");
/// The names of a wrfout file and of the product list. Written by `tools/wrf_rows.py`.
const WRF: &str = include_str!("../data/wrf.json");
static CHOSEN: OnceLock<PathBuf> = OnceLock::new();
pub const VARIABLE: &str = "RUSTWX_FIELD_TABLE";

/// The table of this run. `--field-table` or `RUSTWX_FIELD_TABLE` names a file; else `fields.json` beside the program; else the
/// one built in. A file may be the whole table or only the rows that are new or different: its rows come first.
pub fn table() -> Result<&'static Table, String> {
    static TABLE: OnceLock<Result<Table, String>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let own = CHOSEN.get().cloned().or_else(|| std::env::var_os(VARIABLE).filter(|p| !p.is_empty()).map(PathBuf::from));
        let beside = || std::env::current_exe().ok().map(|p| p.with_file_name("fields.json")).filter(|p| p.is_file());
        Table::with(own.or_else(beside).as_deref())
    }).as_ref().map_err(Clone::clone)
}
/// Take the table from this file from now on. It must come before the first look at the table.
pub fn choose(path: &Path) -> Result<(), String> {
    if !path.is_file() { return Err(format!("--field-table {}: no such file", path.display())) }
    let _ = CHOSEN.set(path.to_owned());
    let t = table()?;
    if t.source == path.display().to_string() { Ok(()) } else { Err(format!("--field-table {}: the table was already read from {}", path.display(), t.source)) }
}

fn hexed(s: &str) -> bool { s.len() == 7 && s.starts_with('#') && s[1..].bytes().all(|b| b.is_ascii_hexdigit()) }
fn rgb(s: &str) -> [f32; 3] { let v = u32::from_str_radix(s.trim_start_matches('#'), 16).unwrap_or(0x80_80_80); [(v >> 16 & 255) as f32, (v >> 8 & 255) as f32, (v & 255) as f32] }
/// `n` colours evenly from the first to the last of a ramp.
pub fn spread(ramp: &[String], n: usize) -> Vec<String> {
    let c: Vec<[f32; 3]> = ramp.iter().map(|s| rgb(s)).collect();
    (0..n).map(|k| {
        let p = if n < 2 { 0.0 } else { k as f32 / (n - 1) as f32 * (c.len() - 1) as f32 };
        let i = (p as usize).min(c.len().saturating_sub(2));
        let j = (i + 1).min(c.len() - 1);
        let t = p - i as f32;
        let m: Vec<u8> = (0..3).map(|n| (c[i][n] + (c[j][n] - c[i][n]) * t).round().clamp(0.0, 255.0) as u8).collect();
        format!("#{:02x}{:02x}{:02x}", m[0], m[1], m[2])
    }).collect()
}

impl Table {
    pub fn with(path: Option<&Path>) -> Result<Self, String> {
        let Some(p) = path else { return Self::read(&[BUILT_IN, WRF], "built in") };
        let text = std::fs::read_to_string(p).map_err(|e| format!("field table {}: {e}", p.display()))?;
        Self::read(&[&text, BUILT_IN, WRF], &p.display().to_string())
    }
    /// The first text is laid over the second.
    pub fn read(texts: &[&str], source: &str) -> Result<Self, String> {
        let mut raws = Vec::new();
        for (k, t) in texts.iter().enumerate() {
            let bad = |e: serde_json::Error| format!("field table {}: {e}", if k == 0 { source } else { "built in" });
            // A plain list is a list of rows.
            let v: Value = serde_json::from_str(t).map_err(bad)?;
            let v = if v.is_array() { serde_json::json!({ "rows": v }) } else { v };
            raws.push(serde_json::from_value::<Raw>(v).map_err(bad)?);
        }
        let (mut units, mut ramps, mut parts) = (Map::new(), BTreeMap::new(), BTreeMap::new());
        for r in raws.iter().rev() { units.extend(r.units.clone()); ramps.extend(r.ramps.clone()); parts.extend(r.parts.clone()) }
        let units = Units::read(&units, raws.iter().flat_map(|r| r.same.clone()).collect())?;
        for (n, r) in &mut ramps {
            if r.day.len() < 2 { return Err(format!("field table, ramp {n}: two colours or more are needed")) }
            if r.night.is_empty() { r.night = r.day.clone() }
            if let Some(c) = r.day.iter().chain(&r.night).find(|c| !hexed(c)) { return Err(format!("field table, ramp {n}: {c:?} is not #rrggbb")) }
        }
        // A row of the file takes the place of the built-in row of its name.
        let mut maps: Vec<Map<String, Value>> = raws[0].rows.clone();
        let own: std::collections::HashSet<String> = maps.iter().filter_map(|m| Some(m.get("products")?.as_array()?.first()?.as_str()?.to_owned())).collect();
        for r in &raws[1..] { maps.extend(r.rows.iter().filter(|m| m.get("products").and_then(Value::as_array).and_then(|a| a.first()).and_then(Value::as_str).is_none_or(|p| !own.contains(p))).cloned()) }
        let mut by_name: std::collections::HashMap<&str, Vec<usize>> = std::collections::HashMap::new();
        for (k, m) in maps.iter().enumerate() { for p in m.get("products").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str) { by_name.entry(p).or_default().push(k) } }
        let mut rows = Vec::new();
        for (n, m) in maps.iter().enumerate() {
            let mut whole = m.clone();
            let what = m.get("title").and_then(Value::as_str).unwrap_or("a row without a title").to_owned();
            let mut next = m.get("like").and_then(Value::as_str).map(str::to_owned);
            let mut depth = 0;
            // A row may lean on one that leans on another.
            while let Some(name) = next {
                let base = by_name.get(name.as_str()).and_then(|k| k.iter().find(|k| **k != n)).map(|k| &maps[*k]).ok_or_else(|| format!("field table, {what}: it is like {name:?}, which is no row"))?;
                // Colours come as one: a row with its own does not mix them with its base's.
                let own = ["stops", "levels", "two_sided", "classes", "ramp"].iter().any(|k| whole.contains_key(*k));
                for (k, v) in base {
                    let colours = ["stops", "levels", "two_sided", "ramp", "night", "safe", "ticks", "tick", "words", "classes", "clear", "solid", "range", "steady", "bare_from", "even", "steps"].contains(&k.as_str());
                    let its = ["products", "variables", "standard_names", "like", "points", "made", "on", "over", "level", "factor", "difference", "magnitude", "none"].contains(&k.as_str());
                    if !its && !(own && colours) { whole.entry(k.clone()).or_insert_with(|| v.clone()); }
                }
                depth += 1;
                if depth > 5 { return Err(format!("field table, {what}: rows lean on each other in a ring at {name:?}")) }
                next = base.get("like").and_then(Value::as_str).map(str::to_owned);
            }
            let mut r: Row = serde_json::from_value(Value::Object(whole)).map_err(|e| format!("field table, {what}: {e}"))?;
            r.names();
            r.colour(&ramps, &units).map_err(|e| format!("field table, {what}: {e}"))?;
            if r.products.is_empty() { r.products = r.variables.iter().take(1).cloned().collect() }
            if r.products.is_empty() { return Err(format!("field table, {what}: it has neither products nor variables")) }
            if !r.level.is_empty() { Level::parse(&r.level).map_err(|e| format!("field table, {what}: {e}"))?; }
            rows.push(r);
        }
        let points = raws.iter_mut().find_map(|r| r.points.take()).unwrap_or_default();
        Ok(Self {
            rows, units, ramps, parts, points, source: source.to_owned(),
            show: raws.iter().flat_map(|r| r.show.clone()).collect(), prefixes: raws.iter().flat_map(|r| r.prefixes.clone()).collect(), nets: raws.iter().flat_map(|r| r.nets.clone()).collect(),
            stacks: raws.iter().flat_map(|r| r.stacks.clone()).collect(), skip: raws.iter().flat_map(|r| r.skip.clone()).collect(),
        })
    }
    /// A row by its product name.
    /// The row of a product whose name holds a height: `500mb_height_winds` finds `{}mb_height_winds`, and the title
    /// gets the number.
    pub fn product_at(&self, name: &str) -> Option<Row> {
        if let Some(r) = self.product(name) { return Some(r.clone()) }
        self.rows.iter().find_map(|r| r.products.iter().find_map(|p| {
            let (a, b) = p.split_once("{}")?;
            let n = name.strip_prefix(a)?.strip_suffix(b).filter(|n| !n.is_empty() && n.bytes().all(|c| c.is_ascii_digit()))?;
            Some(Row { title: r.title.replace("{}", n), ..r.clone() })
        }))
    }
    pub fn product(&self, name: &str) -> Option<&Row> { self.rows.iter().find(|r| r.products.iter().any(|p| p == name)) }
    /// The unit a file's numbers are in: what the file says, or what the name in the table says where the file is silent.
    fn from(&self, row: &Row, name: &str, unit: &str) -> String {
        let given = row.given.get(name);
        if let Some(g) = given.filter(|g| g.always) { return g.unit.clone() }
        if unit.trim().is_empty() { return given.map_or(&row.unit, |g| &g.unit).clone() }
        if !self.units.silent(unit) { return unit.to_owned() }
        // "1" or "unitless" in a file: right for a share or a mixing ratio, wrong for a temperature.
        if self.units.parse(given.map_or(&row.unit, |g| &g.unit)).parts.is_empty() { unit.to_owned() } else { given.map_or(&row.unit, |g| &g.unit).clone() }
    }
    fn plain(&self, name: &str, unit: &str, dims: &[&str], change: bool) -> Option<(Row, String)> {
        let fits = |r: &Row, name: &str| { let from = self.from(r, name, unit); self.units.turn(&from, &r.unit, change).map(|_| from) };
        // Two rows may share a name (`snow` is a depth in one file and a weight in another): the unit decides.
        let mut other = None;
        for r in self.rows.iter().filter(|r| r.variables.iter().any(|v| v == name) && (r.on.is_empty() || dims.is_empty() || dims.iter().any(|d| r.on.iter().any(|o| o == d)))) {
            let Some(from) = fits(r, name) else { continue };
            if r.given.get(name).is_none_or(|g| g.always || self.units.silent(unit) || self.units.alike(unit, &g.unit)) { return Some((r.clone(), from)) }
            other = other.or_else(|| Some((r.clone(), from)));
        }
        if other.is_some() { return other }
        for r in &self.rows { for v in &r.variables {
            let Some(x) = within(v, name) else { continue };
            let Some(from) = fits(r, v) else { continue };
            let mut r = r.clone();
            let put = |s: &str| s.replace("{}", &x).replace("{part}", &self.part(&x));
            (r.title, r.level) = (put(&r.title), put(&r.level));
            for p in r.made.values_mut().flatten() { *p = put(p) }
            return Some((r, from))
        } }
        self.rows.iter().filter(|r| r.products.iter().any(|v| v == name)).find_map(|r| fits(r, name).map(|f| (r.clone(), f)))
    }
    fn part(&self, x: &str) -> String { self.parts.get(x).cloned().unwrap_or_else(|| auto::title(x, "")) }
    /// The row that draws a variable of a file: by its name (with a unit that can be turned into the row's), as the
    /// change of a variable that has one, by its standard name, and last without the minutes some files put behind it.
    pub fn find(&self, name: &str, unit: &str, standard: &str) -> Option<Found> { self.find_on(name, unit, standard, &[]) }
    /// The same for a variable whose dimensions are known.
    pub fn find_on(&self, name: &str, unit: &str, standard: &str, dims: &[&str]) -> Option<Found> {
        if let Some((row, from)) = self.plain(name, unit, dims, false) { return Some(Found { row, from, change: false, words: String::new() }) }
        for p in &self.prefixes {
            let Some((x, rest)) = after(&p.prefix, name) else { continue };
            if let Some((row, from)) = self.plain(rest, unit, dims, p.change) { return Some(Found { row, from, change: p.change, words: p.words.replace("{part}", &self.part(&x)) }) }
        }
        if !standard.is_empty() {
            for r in self.rows.iter().filter(|r| r.standard_names.iter().any(|s| s == standard)) {
                let from = self.from(r, name, unit);
                if self.units.turn(&from, &r.unit, false).is_some() { return Some(Found { row: r.clone(), from, change: false, words: String::new() }) }
            }
        }
        let bare = name.trim_end_matches(|c: char| c.is_ascii_digit());
        if bare != name && bare.len() > 1 { if let Some((row, from)) = self.plain(bare, unit, dims, false) { return Some(Found { row, from, change: false, words: String::new() }) } }
        None
    }
    /// What the letters before a name say, for a variable that has no row: words, the name behind them, whether it is a change.
    pub fn prefix(&self, name: &str) -> Option<(String, String, bool)> {
        self.prefixes.iter().find_map(|p| after(&p.prefix, name).map(|(x, rest)| (p.words.replace("{part}", &self.part(&x)), rest.to_owned(), p.change)))
    }
    pub fn skipped(&self, name: &str) -> bool { self.skip.iter().any(|s| s == name) }
    /// From the file's unit to the row's: factor, and what is added.
    pub fn turn(&self, f: &Found) -> Result<(f64, f64), String> {
        let k = f64::from(f.row.factor.unwrap_or(1.0));
        self.units.turn(&f.from, &f.row.unit, f.change || f.row.difference).map(|(a, b)| (a * k, b)).ok_or_else(|| format!("the file gives {}, the row {} is drawn in {}", f.from, f.row.products[0], f.row.unit))
    }
}
/// `chg_{}_` before `chg_radar_theta`: what stood for `{}`, and the rest of the name.
fn after<'a>(prefix: &str, name: &'a str) -> Option<(String, &'a str)> {
    let Some((head, tail)) = prefix.split_once("{}") else { return name.strip_prefix(prefix).filter(|r| !r.is_empty()).map(|r| (String::new(), r)) };
    let rest = name.strip_prefix(head)?;
    let at = rest.find(tail)?;
    let (x, rest) = (&rest[..at], &rest[at + tail.len()..]);
    (!x.is_empty() && !rest.is_empty()).then(|| (x.to_owned(), rest))
}
/// What stands for `{}` when a name follows a pattern.
fn within(pattern: &str, name: &str) -> Option<String> {
    let (head, tail) = pattern.split_once("{}")?;
    let x = name.strip_prefix(head)?.strip_suffix(tail)?;
    (!x.is_empty() && x.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'_')).then(|| x.to_owned())
}

impl Row {
    /// Take the units off the names.
    fn names(&mut self) {
        for v in self.variables.iter_mut().chain(&mut self.points) {
            let Some((n, u)) = v.split_once(" [").and_then(|(n, u)| Some((n.trim().to_owned(), u.strip_suffix(']')?.to_owned()))) else { continue };
            let always = u.starts_with('=');
            self.given.insert(n.clone(), Given { unit: u.trim_start_matches('=').to_owned(), always });
            *v = n;
        }
    }
    /// The row has a ramp but no values: they come from the file.
    pub fn loose(&self) -> bool { self.stops.is_empty() }
    /// Stops from a ramp or from codes; colours checked.
    pub(crate) fn colour(&mut self, ramps: &BTreeMap<String, Ramp>, units: &Units) -> Result<(), String> {
        // Levels around a middle are few and all of them stand on the bar, on every map of the run.
        if let (false, [a, .., b]) = (self.around.is_empty(), &self.levels[..]) { self.range.get_or_insert((*a, *b)); }
        let find = |n: &str| ramps.get(n).ok_or_else(|| format!("there is no ramp {n:?}; there are {}", ramps.keys().cloned().collect::<Vec<_>>().join(", ")));
        let rises = |v: &[f32]| v.windows(2).all(|w| w[0] < w[1]) && v.iter().all(|v| v.is_finite());
        if let Some(c) = &self.change {
            if !c.ramp.is_empty() { find(&c.ramp)?; }
            if !rises(&c.levels) || c.levels.first().is_some_and(|v| *v <= 0.0) { return Err("change: the sizes must rise from above zero".into()) }
            if !c.level.is_empty() { Level::parse(&c.level)?; }
        }
        if !self.classes.is_empty() {
            let c = &self.classes;
            if c.windows(2).any(|w| w[1].0 - w[0].0 != 1.0) { return Err("codes must follow each other by one".into()) }
            let mut stops: Vec<(f32, String)> = c.iter().map(|c| (c.0 - 0.5, c.1.clone())).collect();
            stops.push((c[c.len() - 1].0 + 0.5, c[c.len() - 1].1.clone()));
            (self.stops, self.steps, self.cells, self.night) = (stops, true, true, Vec::new());
            if self.pool.is_empty() { self.pool = "max".into() }
            self.light.get_or_insert(0.0);
        } else if !self.two_sided.is_empty() {
            if !rises(&self.two_sided) || self.two_sided[0] <= 0.0 { return Err("two_sided: the sizes must rise from above zero".into()) }
            let ramp = if self.ramp.is_empty() { auto::two_sided(units, &self.unit).to_owned() } else { self.ramp.clone() };
            let sizes = self.two_sided.clone();
            self.sided(&sizes, find(&ramp)?);
        } else if !self.levels.is_empty() {
            if !rises(&self.levels) { return Err("the levels must rise".into()) }
            let r = find(if self.ramp.is_empty() { "plain" } else { &self.ramp })?;
            let on = |c: &[String]| self.levels.iter().copied().zip(spread(c, self.levels.len())).collect::<Vec<_>>();
            (self.stops, self.night) = (on(&r.day), on(&r.night));
            if self.ticks.is_empty() && self.tick.is_none() && !self.steps { self.ticks = self.levels.clone() }
        } else if self.stops.is_empty() {
            if self.ramp.is_empty() { return Err("it needs colours: stops, levels with a ramp, two_sided, classes, or a ramp alone".into()) }
            find(&self.ramp)?;
            return Ok(())
        }
        if self.stops.len() < 2 || self.stops.windows(2).any(|w| w[0].0 >= w[1].0) { return Err("two colours or more with rising values are needed".into()) }
        if let Some(c) = self.stops.iter().chain(&self.night).find(|c| !hexed(&c.1) && !(c.1.is_empty() && !self.classes.is_empty())) { return Err(format!("{:?} is not #rrggbb", c.1)) }
        if self.night.windows(2).any(|w| w[0].0 >= w[1].0) || self.night.len() == 1 { return Err("the night colours do not rise".into()) }
        Ok(())
    }
    /// A loose row with levels from the values of this file, already in the row's unit.
    pub fn fitted(&self, t: &Table, values: &[f32]) -> Result<Self, String> {
        if !self.loose() { return Ok(self.clone()) }
        let mut r = self.clone();
        if !r.around.is_empty() {
            let mut v: Vec<f32> = values.iter().copied().filter(|v| v.is_finite()).collect();
            let k = v.len() / 2;
            let middle = if v.is_empty() { 0.0 } else { v.select_nth_unstable_by(k, f32::total_cmp).1.round() };
            r.levels = r.around.iter().map(|d| middle + d).collect();
            r.colour(&t.ramps, &t.units)?;
            return Ok(r)
        }
        let l = match r.least {
            // Nothing there: the ground stays bare and the bar says from where on it would not.
            Some(x) if !fit::says_something(values, r.least) => auto::Steps { levels: [1.0, 2.0, 5.0, 10.0, 20.0, 50.0].map(|k| auto::tidy(k * f64::from(x))).to_vec(), empty: true },
            Some(x) => { let mut l = auto::steps(&fit::dusted(values, r.least), r.opaque); if l.empty && l.levels[0] < x && x < l.levels[1] { l.levels[0] = x } l }
            None => auto::steps(values, r.opaque),
        };
        if l.empty && !r.opaque { r.clear.get_or_insert(l.levels[0]); r.solid.get_or_insert(l.levels[1]); }
        if r.decimals == 0 { r.decimals = auto::digits(&l.levels) }
        r.levels = l.levels;
        r.colour(&t.ramps, &t.units)?;
        Ok(r)
    }
    /// The colours for dark or light ground.
    pub fn on(&self, dark: bool) -> Self { if dark && !self.night.is_empty() { Self { stops: self.night.clone(), ..self.clone() } } else { self.clone() } }
    /// The two look the same on a bar: maps of them can share one.
    pub fn shares(&self, o: &Self) -> bool { self.stops == o.stops && self.unit == o.unit }
    /// The unit as it stands in a title.
    pub fn short_unit(&self) -> &str { short_unit(&self.unit) }
    /// Name and unit of the title, apart.
    pub fn apart(&self) -> (String, String) {
        match self.title.rfind(" (") { Some(k) if self.title.ends_with(')') => (self.title[..k].to_owned(), self.title[k + 2..self.title.len() - 1].to_owned()), _ => (self.title.clone(), self.short_unit().to_owned()) }
    }
    /// Field, height, what it runs over, unit: "Cloud Water, Column Max (g/kg)", "1 km Eastward Wind (mph)".
    pub fn named(&self, level: &str, more: &[&str]) -> String {
        let (name, unit) = self.apart();
        // A height that is a number stands before the name, as on every upper-air chart.
        let first = level.starts_with(|c: char| c.is_ascii_digit());
        let mut t = if level.is_empty() { name } else if first { format!("{level} {name}") } else { format!("{name}, {level}") };
        for m in more { if !m.is_empty() && !t.contains(m) { t = format!("{t}, {m}") } }
        if unit.is_empty() || unit == "1" { t } else { format!("{t} ({unit})") }
    }
    /// The words for what a value runs over; `minutes` between two outputs of the run where that is known.
    pub fn running(&self, minutes: Option<i64>) -> String {
        let (run, kind) = match self.over.strip_prefix("run ") { Some(k) => (true, k), None => (false, self.over.as_str()) };
        let word = match kind { "max" => "Max", "min" => "Min", "mean" => "Mean", "total" => "Total", _ => return String::new() };
        if run { return format!("Run {word}") }
        match minutes { Some(m) if m > 0 && m % 60 == 0 => format!("{}-hour {word}", m / 60), Some(m) if m > 0 => format!("{m}-min {word}"), _ => format!("{word} Since Last Output") }
    }
    /// The unit a change is shown in.
    pub fn change_unit(&self) -> &str { self.change.as_ref().map(|c| c.unit.as_str()).filter(|u| !u.is_empty()).unwrap_or(&self.unit) }
    /// The height a change is drawn at.
    pub fn change_level(&self) -> &str { match self.change.as_ref().map_or("", |c| c.level.as_str()) { "" if self.level == "max" => "size", "" => &self.level, l => l } }
    /// How the change of this quantity looks: colours to both sides of zero, nothing drawn near it. `values` are changes.
    pub fn changed(&self, t: &Table, values: &[f32]) -> Self {
        let c = self.change.clone().unwrap_or_default();
        let levels = if c.levels.is_empty() { auto::sizes(values) } else { auto::smaller(values, c.levels) };
        let ramp = if c.ramp.is_empty() { auto::two_sided(&t.units, &self.unit) } else { &c.ramp };
        let mut r = Row {
            products: vec![format!("{}_change", self.products[0])], unit: self.change_unit().to_owned(), title: format!("{} Change", self.apart().0), over: self.over.clone(),
            points: self.points.clone(), given: self.given.clone(), land: self.land, sea: self.sea, cells: self.cells, veil: self.veil, pool: "size".into(), ..Row::default()
        };
        if let Some(x) = t.ramps.get(ramp) { r.sided(&levels, x) }
        r
    }
    fn sided(&mut self, sizes: &[f32], ramp: &Ramp) {
        let n = sizes.len();
        let levels: Vec<f32> = sizes.iter().rev().map(|v| -v).chain(sizes.iter().copied()).collect();
        // The smallest sizes stand a step away from the middle, so that a small change is not white on white.
        let on = |c: &[String]| -> Vec<(f32, String)> { let all = spread(c, 2 * n + 3); levels.iter().enumerate().map(|(k, v)| (*v, all[if k < n { k } else { k + 3 }].clone())).collect() };
        (self.stops, self.night) = (on(&ramp.day), on(&ramp.night));
        if self.ticks.is_empty() { self.ticks = levels }
        self.middle = Some(sizes[0]);
        self.solid = sizes.get(1).copied();
        self.light.get_or_insert(0.1);
        if self.pool.is_empty() { self.pool = "size".into() }
        if self.decimals == 0 && sizes.iter().any(|v| v.fract() != 0.0) { self.decimals = auto::digits(sizes) }
    }
}
pub fn short_unit(u: &str) -> &str { match u { "inches" => "in", "feet" => "ft", "miles" => "mi", u => u } }

#[cfg(test)]
mod tests;

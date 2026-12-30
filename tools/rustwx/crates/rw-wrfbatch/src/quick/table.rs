//! The quick set as data: which maps, their colours, and where each comes from (`quick.json`).
use serde::Deserialize;
use std::collections::BTreeMap;

/// One way to a field or a quantity. Exactly one of the ways is set; `unit` is the unit where the file names none.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Rule {
    /// The first of these variables the file has.
    pub take: Vec<String>,
    /// The length of a wind given as its two parts.
    pub speed: Vec<String>,
    /// The largest value of every column of a variable with levels.
    pub column_most: String,
    /// Another quantity as it is.
    pub is: String,
    /// An amount of one step as an amount an hour.
    pub per_hour_of: String,
    /// What a run total rose by since the time before.
    pub rise_of: String,
    /// The sum of a step amount since the start of the run (kept in the state file).
    pub sum_of: String,
    /// A calculation by name, the variables it needs, and the quantities it needs.
    pub calc: String,
    pub with: Vec<String>,
    pub of: Vec<String>,
    pub unit: String,
    pub times: Option<f64>,
    /// Another title or note than the field's own, where this way means something else.
    pub title: String,
    pub note: String,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Field {
    pub name: String,
    pub title: String,
    pub note: String,
    pub unit: String,
    /// The row of the next look's table (`--style`) with the same field.
    pub look: String,
    /// A scale of the ordinary maps by name, or one of `styles`; else `levels` and `colors` stand here.
    pub style: String,
    pub levels: Vec<f64>,
    pub colors: Vec<String>,
    /// Bare ground under this value.
    pub clear: Option<f64>,
    /// Kinds, not amounts: every cell keeps its own edges.
    pub cells: bool,
    /// The names of the two wind parts, for arrows.
    pub arrows: Vec<String>,
    /// What stands on a map with nothing to draw.
    pub none: String,
    pub from: Vec<Rule>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Bands { pub levels: Vec<f64>, pub colors: Vec<String> }

/// A latitude-longitude net of a store: the ending of its arrays' names, its first cell (south-west) and its step.
/// Arrays that carry `lat` and `lon` themselves are believed first.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct NetRow { pub name: String, pub ending: String, pub lat: f64, pub lon: f64, pub step: f64, pub map: String, pub clock: String }

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Table {
    pub about: String,
    pub nets: Vec<NetRow>,
    /// Millimetres of new snow to a millimetre of water by the temperature at 2 m, °C.
    pub snow_by_warmth: Vec<(f32, f32)>,
    pub quantities: BTreeMap<String, Vec<Rule>>,
    pub fields: Vec<Field>,
    pub styles: BTreeMap<String, Bands>,
    /// A number for the whole table and this version of the program: maps and sums made by other rules are made anew.
    #[serde(skip)]
    pub mark: u64,
}

impl Table {
    pub fn builtin() -> Result<Self, String> { Self::parse(include_str!("quick.json")) }
    pub fn read(path: Option<&std::path::Path>) -> Result<Self, String> {
        match path {
            None => Self::builtin(),
            Some(p) => Self::parse(&std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?),
        }
    }
    fn parse(text: &str) -> Result<Self, String> {
        let mut t: Self = serde_json::from_str(text).map_err(|e| format!("the quick table: {e}"))?;
        for (what, rules) in t.fields.iter().map(|f| (&f.name, &f.from)).chain(t.quantities.iter()) {
            for r in rules {
                let ways = [!r.take.is_empty(), !r.speed.is_empty(), !r.column_most.is_empty(), !r.is.is_empty(), !r.per_hour_of.is_empty(),
                    !r.rise_of.is_empty(), !r.sum_of.is_empty(), !r.calc.is_empty()].iter().filter(|w| **w).count();
                if ways != 1 { return Err(format!("the quick table: {what} has a line with {ways} ways in place of one")) }
                for q in [&r.is, &r.per_hour_of, &r.rise_of, &r.sum_of].into_iter().chain(&r.of).filter(|q| !q.is_empty()) {
                    if !t.quantities.contains_key(q) { return Err(format!("the quick table: {what} asks for {q}, which is no quantity")) }
                }
            }
        }
        t.mark = super::keep::mix(super::keep::mix(0, env!("CARGO_PKG_VERSION").as_bytes()), text.as_bytes());
        Ok(t)
    }
    /// The net of this name; the first one has none.
    pub fn net(&self, name: &str) -> Result<&NetRow, String> {
        self.nets.iter().find(|n| n.name == name).ok_or_else(|| format!("no net \"{name}\" in the table ({})", self.nets.iter().map(|n| format!("\"{}\"", n.name)).collect::<Vec<_>>().join(", ")))
    }
    /// The fields of a list such as `quick` or `radar,gust`, in the order of the table.
    pub fn chosen(&self, list: &str) -> Result<Vec<Field>, String> {
        let names: Vec<&str> = list.split(',').map(str::trim).filter(|n| !n.is_empty() && *n != "quick").collect();
        for n in &names {
            if !self.fields.iter().any(|f| f.name == *n) {
                return Err(format!("{n} is not in the quick set ({})", self.fields.iter().map(|f| f.name.as_str()).collect::<Vec<_>>().join(", ")));
            }
        }
        Ok(self.fields.iter().filter(|f| names.is_empty() || names.contains(&f.name.as_str())).cloned().collect())
    }
    /// The rows of another look behind these names: `--look next:wind` means the quick map of that name.
    pub fn looks(&self, names: &[String]) -> Vec<String> {
        self.fields.iter().filter(|f| !f.look.is_empty() && names.contains(&f.name)).map(|f| f.look.clone()).collect()
    }
    pub fn snow_depth(&self, celsius: f32) -> f32 {
        let d = &self.snow_by_warmth;
        if !celsius.is_finite() { return 9.0 }
        if celsius <= d[0].0 { return d[0].1 }
        for w in d.windows(2) {
            let ((a, x), (b, y)) = (w[0], w[1]);
            if celsius <= b { return x + (y - x) * (celsius - a) / (b - a) }
        }
        d[d.len() - 1].1
    }
}

/// A unit as files write it, turned into the unit a map is drawn in: `value * .0 + .1`.
pub fn turn(from: &str, to: &str) -> Result<(f64, f64), String> {
    let plain = |u: &str| u.trim().trim_matches('.').replace("**", "").replace("^", "").to_lowercase();
    let (f, t) = (plain(from), plain(to));
    let speed = matches!(f.as_str(), "m/s" | "m s-1" | "m s{-1}" | "ms-1");
    Ok(match (f.as_str(), t.as_str()) {
        (a, b) if a == b => (1.0, 0.0),
        ("k", "°f") => (1.8, -459.67),
        ("degc" | "c" | "°c", "°f") => (1.8, 32.0),
        ("mm" | "kg m-2" | "kg/m2", "in") => (1.0 / 25.4, 0.0),
        ("mm/h", "in/h") => (1.0 / 25.4, 0.0),
        ("m", "mi") => (1.0 / 1609.344, 0.0),
        (_, "mph") if speed => (3600.0 / 1609.344, 0.0),
        _ => return Err(format!("no way from the unit \"{from}\" to \"{to}\"")),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn the_table_reads_and_holds_the_twelve() {
        let t = Table::builtin().unwrap();
        assert_eq!(t.fields.len(), 12);
        assert_eq!(t.chosen("quick").unwrap().len(), 12);
        assert_eq!(t.chosen("gust,radar").unwrap().iter().map(|f| f.name.as_str()).collect::<Vec<_>>(), ["radar", "gust"]);
        assert!(t.chosen("ozone").is_err());
        assert_eq!(t.looks(&["precipitation_type".into(), "wind".into(), "sbcape".into()]), ["wind10", "var_wrf_precip_type_rate"]);
        for b in t.fields.iter().map(|f| (&f.levels, &f.colors)).chain(t.styles.values().map(|s| (&s.levels, &s.colors))) {
            assert!(b.0.is_empty() && b.1.is_empty() || b.0.len() == b.1.len() + 1);
        }
    }
    #[test]
    fn units_turn_and_a_strange_one_is_named() {
        let f = |v: f64, a: &str, b: &str| { let (m, p) = turn(a, b).unwrap(); v * m + p };
        assert!((f(273.15, "K", "°F") - 32.0).abs() < 1e-9);
        assert!((f(25.4, "mm", "in") - 1.0).abs() < 1e-12);
        assert!((f(1609.344, "m", "mi") - 1.0).abs() < 1e-12);
        assert!((f(10.0, "m s-1", "mph") - 22.369).abs() < 1e-3);
        assert!(turn("kt", "in").is_err());
    }
    #[test]
    fn snow_is_deeper_in_the_cold() {
        let t = Table::builtin().unwrap();
        assert_eq!(t.snow_depth(-30.0), 14.0);
        assert_eq!(t.snow_depth(-4.5), 10.0);
        assert_eq!(t.snow_depth(9.0), 0.0);
        assert!((t.snow_depth(1.5) - 3.6).abs() < 1e-5);
    }
}

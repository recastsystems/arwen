//! A variable without a row is drawn all the same: its title from its long name, its unit turned into the one this
//! country reads, its levels from its own values. The row it was drawn with can be printed and put into the table.
use crate::{Row, Table, Units, short_unit};
use serde_json::json;

/// 1, 2, 2.5 or 5 times a power of ten, not under `x`.
fn nice(x: f64) -> f64 {
    let p = 10f64.powf(x.abs().max(1e-30).log10().floor());
    [1.0, 2.0, 2.5, 5.0, 10.0].into_iter().map(|m| m * p).find(|v| *v >= x * 0.999_999).unwrap_or(10.0 * p)
}
pub(crate) fn tidy(v: f64) -> f32 { format!("{v:.3e}").parse::<f64>().unwrap_or(v) as f32 }
fn sorted(values: &[f32]) -> Vec<f32> {
    let step = (values.len() / 400_000).max(1);
    let mut v: Vec<f32> = values.iter().step_by(step).copied().filter(|v| v.is_finite()).collect();
    v.sort_unstable_by(f32::total_cmp);
    v
}
fn part(v: &[f32], p: f64) -> f64 { v.get(((v.len().saturating_sub(1)) as f64 * p).round() as usize).copied().unwrap_or(0.0).into() }

/// Five or six sizes for a two-sided scale. Half of an analysis change may be next to nothing, so they come from what
/// is not.
pub fn sizes(values: &[f32]) -> Vec<f32> {
    let mut v: Vec<f32> = sorted(values).into_iter().map(f32::abs).filter(|v| *v > 0.0).collect();
    v.sort_unstable_by(f32::total_cmp);
    if v.is_empty() { return vec![1.0, 2.0, 3.0, 4.0, 5.0] }
    let top = part(&v, 0.998).max(part(&v, 1.0) * 0.05);
    let s = nice(top / 5.0);
    let mut out = vec![tidy(s * 0.2), tidy(s * 0.5)];
    let n = (top / s).ceil().clamp(3.0, 6.0) as usize;
    out.extend((1..=n).map(|k| tidy(s * k as f64)));
    out
}
/// The sizes of a row, or a fifth, a tenth and on of them where a change is so small that nothing would be drawn.
pub fn smaller(values: &[f32], levels: Vec<f32>) -> Vec<f32> {
    let mut v: Vec<f32> = sorted(values).into_iter().map(f32::abs).filter(|v| *v > 0.0).collect();
    v.sort_unstable_by(f32::total_cmp);
    let (top, need) = (part(&v, 0.998), f64::from(levels[levels.len().min(3) - 1]));
    if top <= 0.0 || top >= need { return levels }
    let f = [0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.001, 0.0001].into_iter().find(|f| top >= need * f).unwrap_or(0.0001);
    levels.into_iter().map(|v| tidy(f64::from(v) * f)).collect()
}
/// How many decimals the levels need to be told apart.
pub fn digits(levels: &[f32]) -> usize {
    (0..4).find(|d| { let p = 10f64.powi(*d as i32); levels.iter().all(|v| { let x: f64 = v.to_string().parse().unwrap_or(0.0); (x * p - (x * p).round()).abs() < 1e-6 * p.max(x.abs()) }) }).unwrap_or(4)
}
/// Cold and warm, dry and wet, or less and more.
pub fn two_sided(units: &Units, unit: &str) -> &'static str {
    if units.alike(unit, "K") { "cold-warm" } else if units.alike(unit, "g/kg") && !unit.is_empty() && !units.silent(unit) || matches!(unit, "%" | "inches" | "in" | "mm") { "dry-wet" } else { "less-more" }
}

/// "Convective available potential energy" as a title.
pub fn title(name: &str, long: &str) -> String {
    let words = long.trim().trim_end_matches('.');
    let words = if words.is_empty() || words == name || words == "-" { name.replace('_', " ") } else if words.split_whitespace().any(|w| w.contains('_')) { words.replace('_', " ") } else { words.to_owned() };
    let words = words.split(" (").next().unwrap_or(&words).to_owned();
    let small = ["of", "in", "at", "the", "and", "by", "to", "from", "for", "since", "on", "a", "an", "with", "between", "per", "or", "over", "under"];
    let mut out = String::new();
    for w in words.split_whitespace() {
        if out.chars().count() + w.chars().count() > 64 { break }
        if !out.is_empty() { out.push(' ') }
        let as_it_is = small.contains(&w) || w.chars().any(|c| c.is_ascii_digit() || c.is_uppercase());
        if as_it_is && !out.is_empty() { out += w } else { let mut c = w.chars(); if let Some(f) = c.next() { out.extend(f.to_uppercase()); out.push_str(c.as_str()) } }
    }
    out
}

/// Levels for a one-sided field from its own values.
pub struct Steps { pub levels: Vec<f32>, /// Zero in many places: it is drawn only where there is something.
    pub empty: bool }
pub fn steps(values: &[f32], whole: bool) -> Steps {
    let v = sorted(values);
    if v.is_empty() { return Steps { levels: vec![0.0, 1.0, 2.0, 3.0, 4.0], empty: false } }
    let zero = v.iter().filter(|x| **x == 0.0).count() as f64 / v.len() as f64;
    let empty = !whole && v[0] == 0.0 && zero > 0.2 && v[v.len() - 1] > 0.0;
    let live: Vec<f32> = if empty { v.iter().copied().filter(|x| *x > 0.0).collect() } else { v };
    let (a, b, mid) = (part(&live, 0.005), part(&live, 0.998), part(&live, 0.5));
    if empty && b / mid.max(b * 1e-9) > 60.0 {
        // Many small values and a few large ones: 1, 2, 5, 10 and on.
        let mut l = Vec::new();
        let mut p = 10f64.powf(b.log10().floor() - 2.0);
        'out: loop { for m in [1.0, 2.0, 5.0] { l.push(tidy(m * p)); if m * p >= b { break 'out } } p *= 10.0 }
        if l.len() > 9 { l.drain(..l.len() - 9); }
        return Steps { levels: l, empty }
    }
    // Nothing but zeros: the ground stays bare.
    if a == 0.0 && b == 0.0 { return Steps { levels: vec![1.0, 2.0, 3.0, 4.0, 5.0], empty: true } }
    let (a, b) = if empty { (0.0, b) } else if b - a > 1e-6 * a.abs().max(b.abs()) { (a, b) } else { (a - 0.5 * a.abs().max(1.0), a + 0.5 * a.abs().max(1.0)) };
    let s = nice((b - a) / 9.0);
    let first = (a / s + 1e-6).floor() * s;
    let n = ((b - first) / s - 1e-6).ceil().clamp(3.0, 14.0) as usize;
    let mut levels: Vec<f32> = (0..=n).map(|k| tidy(first + s * k as f64)).collect();
    if empty { levels[0] = tidy(s * 0.1) }
    Steps { levels, empty }
}

/// Everything known about a variable without a row.
pub struct Unknown<'a> { pub name: &'a str, pub unit: &'a str, pub long: &'a str, pub change: bool }

/// The row for it, in the unit it is shown in, and what the file's numbers are multiplied by and added to.
pub fn row(t: &Table, u: &Unknown, values: &[f32]) -> Result<(Row, (f64, f64)), String> {
    let v = sorted(values);
    let (lo, hi) = (v.first().copied().unwrap_or(0.0), v.last().copied().unwrap_or(0.0));
    // A difference of temperatures has no zero of its own to move.
    let kelvin = !t.units.silent(u.unit) && t.units.alike(u.unit, "K");
    let difference = u.change || kelvin && lo < 120.0 && t.units.turn(u.unit, "K", false).is_some_and(|q| q.1 == 0.0);
    let plain = pretty(u.unit);
    let shown = t.show.iter().find(|s| pretty(&s.0) == plain).or_else(|| t.show.iter().find(|s| !t.units.silent(u.unit) && t.units.alike(&s.0, u.unit) && !t.units.parse(u.unit).parts.is_empty())).map(|s| s.1.clone());
    let bare = t.units.silent(u.unit) && shown.is_none();
    let (mut unit, (mut k, add)) = shown.and_then(|s| t.units.turn(u.unit, &s, difference).map(|q| (s, q))).unwrap_or_else(|| (if bare { String::new() } else { plain }, (1.0, 0.0)));
    // Thousandths and millions are counted as such: "10⁻³ m²/s".
    let top = part(&v, 0.998).abs().max(part(&v, 0.002).abs()) * k.abs();
    // A handful of cells in a field of zeros counts by its largest value.
    let top = if top > 0.0 { top } else { f64::from(hi.abs().max(lo.abs())) * k.abs() };
    let powers = if top > 0.0 && add == 0.0 && !unit.starts_with("10") && !(0.01..1e6).contains(&top) { (top.log10() / 3.0).floor() as i32 * 3 } else { 0 };
    if powers != 0 {
        let up: String = powers.to_string().chars().map(|c| if c == '-' { '⁻' } else { ['⁰', '¹', '²', '³', '⁴', '⁵', '⁶', '⁷', '⁸', '⁹'][c as usize - '0' as usize] }).collect();
        (unit, k) = (format!("10{up} {unit}").trim().to_owned(), k * 10f64.powi(-powers));
    }
    let given = if bare && powers != 0 { format!("{} [1]", u.name) } else if u.unit.trim().is_empty() || bare { u.name.to_owned() } else { format!("{} [{}]", u.name, u.unit.trim()) };
    let mut r = Row { products: vec![u.name.to_owned()], variables: vec![given], title: title(u.name, u.long), unit, difference: difference && !u.change, ..Row::default() };
    let scaled: Vec<f32> = v.iter().map(|v| (f64::from(*v) * k + add) as f32).collect();
    let span = f64::from(hi) - f64::from(lo);
    let few = { let mut d = scaled.clone(); d.dedup(); d.len() };
    if r.unit.is_empty() && (2..=12).contains(&few) && span <= 24.0 && lo >= -1.0 && v.iter().all(|v| v.fract() == 0.0) && !u.change {
        // Codes, or yes and no.
        let n = span as usize + 1;
        let c = crate::spread(&t.ramps.get("codes").map_or_else(|| vec!["#9aa4ae".into(), "#c0392b".into()], |r| r.day.clone()), n);
        r.classes = (0..n).map(|i| { let code = lo + i as f32; (code, if code == 0.0 { String::new() } else { c[i].clone() }, format!("{code:.0}")) }).collect();
    } else if u.change || lo < 0.0 && hi > 0.0 && lo.abs().min(hi) > 0.04 * lo.abs().max(hi) && !(kelvin && !difference) {
        r.two_sided = sizes(&scaled);
        r.ramp = two_sided(&t.units, &r.unit).into();
    } else {
        let s = steps(&scaled, false);
        if s.empty { (r.clear, r.solid, r.pool) = (Some(s.levels[0]), Some(s.levels[1]), "max".into()) } else { r.opaque = true }
        r.decimals = digits(&s.levels);
        (r.levels, r.ramp) = (s.levels, "plain".into());
    }
    Ok((r, (k, add)))
}
impl Row {
    /// Finish a row made here: names and colours.
    pub fn finished(mut self, t: &Table) -> Result<Self, String> { self.names(); self.colour(&t.ramps, &t.units)?; Ok(self) }
    /// The row as a line for the table.
    pub fn line(&self) -> String {
        let q = |v: &dyn Fn() -> serde_json::Value| v().to_string();
        let mut o = vec![format!("\"products\": {}", q(&|| json!(self.products))), format!("\"variables\": {}", q(&|| json!(self.variables))), format!("\"title\": {}", q(&|| json!(self.title))), format!("\"unit\": {}", q(&|| json!(self.unit)))];
        let mut put = |k: &str, v: serde_json::Value| o.push(format!("\"{k}\": {v}"));
        // The short form of a number, not all the digits of its double.
        let n = |v: &[f32]| serde_json::Value::Array(v.iter().map(|v| num(*v)).collect());
        if self.difference { put("difference", json!(true)) }
        if !self.over.is_empty() { put("over", json!(self.over)) }
        if !self.level.is_empty() { put("level", json!(self.level)) }
        if !self.classes.is_empty() { put("classes", serde_json::Value::Array(self.classes.iter().map(|c| json!([num(c.0), c.1, c.2])).collect())) }
        else {
            if !self.two_sided.is_empty() { put("two_sided", n(&self.two_sided)) } else { put("levels", n(&self.levels)) }
            put("ramp", json!(self.ramp));
            if let Some(c) = self.clear { put("clear", num(c)) }
            if let Some(c) = self.solid { put("solid", num(c)) }
            if self.opaque { put("opaque", json!(true)) }
            if self.decimals > 0 { put("decimals", json!(self.decimals)) }
        }
        if !self.pool.is_empty() { put("pool", json!(self.pool)) }
        format!("{{{}}}", o.join(", "))
    }
}
fn num(v: f32) -> serde_json::Value { serde_json::from_str(&format!("{v}")).unwrap_or(serde_json::Value::Null) }

/// A unit as it is printed: "W m^{-2}" as "W/m²".
pub fn pretty(u: &str) -> String {
    let plain: String = u.replace("**", "").chars().filter(|c| !matches!(c, '{' | '}' | '^')).collect();
    let (mut over, mut under) = (Vec::new(), Vec::new());
    for (k, part) in plain.split('/').enumerate() { for w in part.split_whitespace() {
        let cut = w.find(|c: char| c == '-' || c.is_ascii_digit()).unwrap_or(w.len());
        let (n, p) = w.split_at(cut);
        let Ok(p) = (if p.is_empty() { Ok(1) } else { p.parse::<i32>() }) else { over.push(w.to_owned()); continue };
        if n.is_empty() { if w != "1" { over.push(w.to_owned()) } continue }
        let up = |p: i32| match p.abs() { 1 => String::new(), 2 => "²".into(), 3 => "³".into(), p => p.to_string() };
        if (k > 0) != (p < 0) { under.push(format!("{n}{}", up(p))) } else { over.push(format!("{n}{}", up(p))) }
    } }
    let a = if over.is_empty() { "1".to_owned() } else { over.join(" ") };
    let t = if under.is_empty() { a } else { format!("{a}/{}", under.join("/")) };
    short_unit(&t).to_owned()
}

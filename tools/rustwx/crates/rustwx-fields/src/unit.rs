//! Units as they are written in files, and how one becomes another. The names and sizes are data of the table
//! (`units`), so that a new unit is a line there.
use serde_json::{Map, Value};
use std::collections::BTreeMap;

/// A unit taken apart: its size against the base units, what is added (temperatures only), and the powers of its bases.
#[derive(Clone, Debug, PartialEq)]
pub struct Unit { pub size: f64, pub add: f64, pub parts: BTreeMap<String, i32> }

#[derive(Clone, Debug, Default)]
pub struct Units {
    /// name -> (what it is made of, size, what is added)
    names: BTreeMap<String, (String, f64, f64)>,
    /// quantities that stand for each other, such as a kilogram of water on a square metre and a millimetre
    same: Vec<(String, String)>,
}
impl Units {
    pub fn read(units: &Map<String, Value>, same: Vec<(String, String)>) -> Result<Self, String> {
        let mut names = BTreeMap::new();
        for (k, v) in units {
            let bad = || format!("field table, unit {k}: [\"made of\", size] or [\"made of\", size, added] is needed");
            let v = v.as_array().filter(|v| v.len() == 2 || v.len() == 3).ok_or_else(bad)?;
            let n = |i: usize| v.get(i).and_then(Value::as_f64);
            names.insert(k.clone(), (v[0].as_str().ok_or_else(bad)?.to_owned(), n(1).filter(|s| *s > 0.0).ok_or_else(bad)?, n(2).unwrap_or(0.0)));
        }
        Ok(Self { names, same })
    }
    /// `m s^{-1}`, `m/s`, `m s-1`, `m s**-1`, `10⁻³ s⁻¹` and their like.
    pub fn parse(&self, text: &str) -> Unit {
        let mut out = Unit { size: 1.0, add: 0.0, parts: BTreeMap::new() };
        // `m**2` is a power, `kg*m` a product; a raised figure is a power too.
        let mut plain = String::new();
        let mut raised = false;
        for c in text.replace("**", "^").chars() {
            let up = match c { '⁻' => '-', '⁰' => '0', '¹' => '1', '²' => '2', '³' => '3', '⁴' => '4', '⁵' => '5', '⁶' => '6', '⁷' => '7', '⁸' => '8', '⁹' => '9', _ => ' ' };
            if up != ' ' { if !raised { plain.push('^') } plain.push(up); raised = true; continue }
            raised = false;
            match c { '{' | '}' | '$' => {} '−' => plain.push('-'), 'μ' | 'µ' => plain.push('u'), '·' | '*' | '(' | ')' | ',' => plain.push(' '), c => plain.push(c) }
        }
        let whole = plain.trim();
        if self.names.contains_key(whole) { self.put(&mut out, whole, 1); return out }
        let mut sign = 1;
        for (k, part) in plain.split('/').enumerate() {
            if k > 0 { sign = -1 }
            for word in part.split_whitespace() {
                if matches!(word, "per" | "PER") { sign = -1; continue }
                if let Ok(n) = word.parse::<f64>() { if n != 0.0 { out.size *= n.powi(sign) } continue }
                // The power stands at the end; "10-3" is a power of ten, a bare number a size.
                let cut = word.char_indices().rev().take_while(|(_, c)| c.is_ascii_digit()).last().map_or(word.len(), |c| c.0);
                let cut = if cut > 0 && cut < word.len() && word.as_bytes()[cut - 1] == b'-' { cut - 1 } else { cut };
                let (name, power) = word.split_at(cut);
                let name = name.trim_end_matches('^');
                let power = power.parse::<i32>().unwrap_or(1) * sign;
                if let Ok(n) = name.parse::<f64>() { if n > 0.0 { out.size *= n.powi(power) } continue }
                self.put(&mut out, name, power);
            }
        }
        out.parts.retain(|_, p| *p != 0);
        if out.parts.len() != 1 || out.parts.values().any(|p| *p != 1) { out.add = 0.0 }
        out
    }
    fn put(&self, out: &mut Unit, name: &str, power: i32) { self.depth(out, name, power, 0) }
    fn depth(&self, out: &mut Unit, name: &str, power: i32, deep: usize) {
        match self.names.get(name) {
            Some((made, size, add)) if deep < 6 => {
                out.size *= size.powi(power);
                out.add += add;
                if made == "1" || made.is_empty() { return }
                if made == name { *out.parts.entry(name.to_owned()).or_insert(0) += power; return }
                // What it is made of may itself be a small expression.
                let inner = self.parse(made);
                out.size *= inner.size.powi(power);
                for (n, p) in inner.parts { *out.parts.entry(n).or_insert(0) += p * power }
            }
            _ => *out.parts.entry(name.to_owned()).or_insert(0) += power,
        }
    }
    /// What a value in `from` is multiplied by, and what is added then, to stand in `to`. A difference of two values
    /// has nothing added. `None` where the two are not the same kind of quantity.
    pub fn turn(&self, from: &str, to: &str, difference: bool) -> Option<(f64, f64)> {
        if from.trim() == to.trim() { return Some((1.0, 0.0)) }
        let (mut a, b) = (self.parse(from), self.parse(to));
        if a.parts != b.parts {
            // Water on a square metre stands for its depth, also as a rate.
            a = self.same.iter().find_map(|(x, y)| {
                let (x, y) = (self.parse(x), self.parse(y));
                [(&x, &y), (&y, &x)].into_iter().find_map(|(x, y)| {
                    let mut parts = a.parts.clone();
                    for (n, p) in &x.parts { *parts.entry(n.clone()).or_insert(0) -= p }
                    for (n, p) in &y.parts { *parts.entry(n.clone()).or_insert(0) += p }
                    parts.retain(|_, p| *p != 0);
                    (parts == b.parts).then(|| Unit { size: a.size / x.size * y.size, add: 0.0, parts })
                })
            })?;
        }
        let k = a.size / b.size;
        // value in base = v * size + add
        Some((k, if difference { 0.0 } else { (a.add - b.add) / b.size }))
    }
    /// The unit says nothing: none given, or a bare number.
    pub fn silent(&self, text: &str) -> bool { let u = self.parse(text); u.parts.is_empty() && (u.size - 1.0).abs() < 1e-12 }
    pub fn alike(&self, a: &str, b: &str) -> bool { self.parse(a).parts == self.parse(b).parts }
}

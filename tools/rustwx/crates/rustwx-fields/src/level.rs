//! Which height of a field with levels is drawn.
use crate::{Stack, Table};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Level {
    /// The first level from the ground.
    Lowest,
    /// The last one of the list (the newest of several pictures).
    Last,
    /// One level, counted from 1.
    K(usize),
    Max, Min,
    /// The largest of either sign, with its sign.
    Size,
    Mean,
    /// Hectopascals.
    Pressure(f32),
    /// Metres above the ground.
    Height(f32),
}
impl Level {
    pub fn parse(t: &str) -> Result<Self, String> {
        let t = t.trim();
        let number = |tail: &str| t.strip_suffix(tail).and_then(|n| n.trim().parse::<f32>().ok());
        Ok(match t {
            "lowest" => Self::Lowest, "last" => Self::Last, "max" => Self::Max, "min" => Self::Min, "size" => Self::Size, "mean" => Self::Mean,
            _ => {
                if let Some(p) = number("hPa").or_else(|| number("mb")) { Self::Pressure(p) }
                else if let Some(h) = number("km") { Self::Height(h * 1000.0) }
                else if let Some(h) = number("kft") { Self::Height(h * 304.8) }
                else if let Some(h) = number("ft") { Self::Height(h * 0.3048) }
                else if let Some(h) = number("m") { Self::Height(h) }
                else if let Some(k) = t.strip_prefix("k").unwrap_or(t).parse::<usize>().ok().filter(|k| *k > 0) { Self::K(k) }
                else { return Err(format!("a height is lowest, max, min, size, mean, last, a level number, 850 hPa or 1 km, not {t:?}")) }
            }
        })
    }
    /// Whether the pressures or the heights of the levels are needed.
    pub fn needs(&self) -> bool { matches!(self, Self::Pressure(_) | Self::Height(_)) }
    pub fn words(&self, dim: &str, table: &Table) -> String {
        let none = Stack::default();
        let s = table.stacks.iter().find(|s| s.dim == dim).unwrap_or(&none);
        let or = |a: &str, b: &str| if a.is_empty() { b.to_owned() } else { a.to_owned() };
        let num = |v: f32| if v.fract() == 0.0 { format!("{v:.0}") } else { format!("{v}") };
        match self {
            Self::Lowest => or(&s.lowest, "Lowest Level"), Self::Last => or(&s.last, "Last"), Self::K(k) => or(&s.k, "Level {}").replace("{}", &k.to_string()),
            Self::Max => "Column Max".into(), Self::Min => "Column Min".into(), Self::Size => "Largest in Column".into(), Self::Mean => "Column Mean".into(),
            Self::Pressure(p) => format!("{} mb", num(*p)), Self::Height(h) if *h >= 1000.0 => format!("{} km", num(h / 1000.0)), Self::Height(h) => format!("{} m", num(*h)),
        }
    }
    /// One value from a column. `at` holds each level's own coordinate where `needs` says so: the logarithm of
    /// pressure, or the height above the ground.
    pub fn of(&self, c: &[f32], at: &[f32]) -> f32 {
        let live = || c.iter().copied().filter(|v| v.is_finite());
        match self {
            Self::Lowest => c.first().copied().unwrap_or(f32::NAN), Self::Last => c.last().copied().unwrap_or(f32::NAN), Self::K(k) => c.get(k - 1).copied().unwrap_or(f32::NAN),
            Self::Max => live().reduce(f32::max).unwrap_or(f32::NAN), Self::Min => live().reduce(f32::min).unwrap_or(f32::NAN),
            Self::Size => live().reduce(|a, b| if b.abs() > a.abs() { b } else { a }).unwrap_or(f32::NAN),
            Self::Mean => { let (s, n) = live().fold((0.0, 0), |a, v| (a.0 + v, a.1 + 1)); if n == 0 { f32::NAN } else { s / n as f32 } }
            Self::Pressure(p) => between(c, at, (p * 100.0).ln()),
            Self::Height(h) => between(c, at, *h),
        }
    }
}
/// The value where the coordinate passes `x`; nothing under the lowest level or over the highest one.
fn between(c: &[f32], at: &[f32], x: f32) -> f32 {
    for k in 1..c.len().min(at.len()) {
        let (a, b) = (at[k - 1], at[k]);
        if (a <= x && x <= b || b <= x && x <= a) && a != b { return c[k - 1] + (c[k] - c[k - 1]) * (x - a) / (b - a) }
    }
    // A few metres under the middle of the lowest layer is still that layer.
    if c.len() > 1 && at.len() > 1 { let d = (at[1] - at[0]).abs(); if (x - at[0]).abs() < d * 0.6 && (x < at[0]) == (at[0] < at[1]) { return c[0] } }
    f32::NAN
}

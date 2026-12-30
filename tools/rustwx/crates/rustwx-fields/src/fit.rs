//! What a row without levels of its own takes from the values of a map: levels, unit and power of ten. A run keeps it
//! (`rustwx-atlas`, `hold.rs`), so that a value has one colour on all its maps.
use crate::{Row, Table, auto};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Fit {
    /// The unit of the values, the unit they are shown in, and what they are multiplied by and what is added.
    pub from: String,
    pub unit: String,
    pub by: (f64, f64),
    pub levels: Vec<f32>,
    pub two_sided: Vec<f32>,
    pub classes: Vec<(f32, String, String)>,
    pub ramp: String,
    pub clear: Option<f32>,
    pub solid: Option<f32>,
    pub opaque: bool,
    pub decimals: usize,
    pub pool: String,
}
fn sample(values: &[f32]) -> Vec<f32> { values.iter().step_by((values.len() / 400_000).max(1)).copied().filter(|v| v.is_finite()).collect() }
/// All but a few of the values lie between these two.
fn ends(values: &[f32]) -> Option<(f32, f32)> {
    let mut v = sample(values);
    if v.is_empty() { return None }
    let at = |p: f64| ((v.len() - 1) as f64 * p).round() as usize;
    let (a, b) = (at(0.002), at(0.998));
    let hi = *v.select_nth_unstable_by(b, f32::total_cmp).1;
    Some((*v.select_nth_unstable_by(a, f32::total_cmp).1, hi))
}
/// Values under `least` are numerical dust and count as nothing.
pub fn dusted(values: &[f32], least: Option<f32>) -> Cow<'_, [f32]> {
    match least { Some(l) if values.iter().any(|v| *v != 0.0 && v.abs() < l) => values.iter().map(|v| if v.abs() < l { 0.0 } else { *v }).collect::<Vec<_>>().into(), _ => values.into() }
}
/// Whether there is anything to take levels from: a total at the start of a run is zero everywhere.
pub fn says_something(values: &[f32], least: Option<f32>) -> bool { values.iter().any(|v| v.is_finite() && *v != 0.0 && v.abs() >= least.unwrap_or(0.0)) }

impl Fit {
    pub fn of(r: &Row, from: &str, by: (f64, f64)) -> Self {
        Self { from: from.to_owned(), unit: r.unit.clone(), by, levels: r.levels.clone(), two_sided: r.two_sided.clone(), classes: r.classes.clone(), ramp: r.ramp.clone(), clear: r.clear, solid: r.solid, opaque: r.opaque, decimals: r.decimals, pool: r.pool.clone() }
    }
    /// The row with these levels, its colours laid over them.
    pub fn onto(&self, row: &Row, t: &Table) -> Result<Row, String> {
        let mut r = Row { unit: self.unit.clone(), levels: self.levels.clone(), two_sided: self.two_sided.clone(), classes: self.classes.clone(), ramp: self.ramp.clone(), clear: self.clear, solid: self.solid, opaque: self.opaque, decimals: self.decimals, pool: self.pool.clone(), ..row.clone() };
        r.colour(&t.ramps, &t.units)?;
        Ok(r)
    }
    /// The lowest and the highest value the bar shows, in its unit.
    fn span(&self) -> (f64, f64) {
        let two = |v: &[f32]| (f64::from(v[0]), f64::from(v[v.len() - 1]));
        if let [.., s] = self.two_sided[..] { return (-f64::from(s), f64::from(s)) }
        if let ([a, ..], [.., b]) = (&self.classes[..], &self.classes[..]) { return (f64::from(a.0), f64::from(b.0)) }
        if self.levels.is_empty() { (0.0, 0.0) } else { two(&self.levels) }
    }
    /// The scale serves these values: all but a few lie on it, or no farther outside than half its width, where the
    /// colour of its end stands for them.
    pub fn serves(&self, values: &[f32]) -> bool {
        let (a, b) = self.span();
        let room = if self.classes.is_empty() { (b - a) * 0.5 } else { 0.0 };
        let on = |v: f32| f64::from(v) * self.by.0 + self.by.1;
        let inside = |v: (f32, f32)| { let (p, q) = (on(v.0), on(v.1)); (self.clear.is_some() || p.min(q) >= a - room) && p.max(q) <= b + room };
        let all = values.iter().filter(|v| v.is_finite()).fold((f32::MAX, f32::MIN), |e, v| (e.0.min(*v), e.1.max(*v)));
        all.0 > all.1 || inside(all) || self.classes.is_empty() && ends(values).is_none_or(inside)
    }
    /// The values a wider scale is made from, when these have outgrown this one: they, the ends of this scale, and room
    /// for more of the same. What has grown out of its scale once goes on growing: a total, a storm.
    pub fn wider(&self, values: &[f32]) -> Vec<f32> {
        let mut v = sample(values);
        let Some((lo, hi)) = ends(&v) else { return v };
        let (a, b) = self.span();
        let back = |x: f64| ((x - self.by.1) / self.by.0) as f32;
        let (a, b) = (back(a), back(b));
        let (lo, hi) = (lo.min(a.min(b)), hi.max(a.max(b)));
        let more = (hi - lo) * 0.25;
        let far = if !self.two_sided.is_empty() { let s = hi.abs().max(lo.abs()) * 1.25; [-s, s] } else if self.clear.is_some() { [0.0, hi * 2.0] } else if self.classes.is_empty() { [lo - more, hi + more] } else { [lo, hi] };
        let n = v.len() / 200 + 1;
        v.extend(far.into_iter().flat_map(|x| std::iter::repeat_n(x, n)));
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn table() -> Table { Table::with(None).unwrap() }
    fn fitted(t: &Table, v: &[f32]) -> Fit {
        let (r, by) = auto::row(t, &auto::Unknown { name: "new", unit: "", long: "", change: false }, v).unwrap();
        Fit::of(&r, "", by)
    }
    #[test]
    fn a_scale_serves_what_lies_on_it_and_a_wider_one_holds_the_old() {
        let t = table();
        let warm: Vec<f32> = (0..1000).map(|k| 14.0 + k as f32 * 0.003).collect();
        let f = fitted(&t, &warm);
        assert!(f.serves(&warm) && f.serves(&warm.iter().map(|v| v + 0.5).collect::<Vec<_>>()));
        let far: Vec<f32> = warm.iter().map(|v| v + 20.0).collect();
        assert!(!f.serves(&far));
        let w = fitted(&t, &f.wider(&far));
        assert!(w.serves(&warm) && w.serves(&far) && w.span().0 <= 14.0 && w.span().1 >= 37.0, "{w:?}");
    }
    #[test]
    fn a_total_that_grows_changes_its_scale_a_few_times_only() {
        let t = table();
        let at = |top: f32| -> Vec<f32> { (0..1000).map(|k| if k < 500 { 0.0 } else { (k - 500) as f32 / 500.0 * top }).collect() };
        let mut f = fitted(&t, &at(0.1));
        let mut changes = 0;
        for k in 1..=100 { let v = at(0.1 * k as f32); if !f.serves(&v) { f = fitted(&t, &f.wider(&v)); changes += 1; assert!(f.serves(&v)) } }
        assert!((2..=4).contains(&changes), "{changes}");
    }
    #[test]
    fn dust_is_nothing() {
        let v = [0.0, 1e-18, 3e-9, f32::NAN];
        assert!(!says_something(&v, Some(1e-7)) && says_something(&v, None) && !says_something(&[0.0, f32::NAN], None));
        assert_eq!(dusted(&v, Some(1e-10))[..3], [0.0, 0.0, 3e-9]);
        assert!(matches!(dusted(&[0.0, 1.0], Some(0.5)), Cow::Borrowed(_)));
    }
    #[test]
    fn a_scale_reads_back_as_it_was_written() {
        let t = table();
        let f = fitted(&t, &(0..1000).map(|k| 2e-6 + k as f32 * 1.7e-9).collect::<Vec<_>>());
        let back: Fit = serde_json::from_str(&serde_json::to_string(&f).unwrap()).unwrap();
        assert_eq!((&back.levels, &back.unit), (&f.levels, &f.unit));
        assert!((back.by.0 / f.by.0 - 1.0).abs() < 1e-12);
    }
}

//! From the lines of the table to the numbers of a map.
use super::frame::Source;
use super::keep::{Sum, Sums, mix};
use super::table::{Field, Rule, Table, turn};
use rayon::prelude::*;
use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, Mutex, OnceLock};

type Values = Arc<Vec<f32>>;
type Slot = Arc<OnceLock<Result<Values, String>>>;

/// Why a map cannot be made: its input is not there (yet), or something is wrong with what is there.
#[derive(Clone, Debug)]
pub struct Gap { pub why: String, pub fault: bool }
impl Gap {
    pub fn absent(why: String) -> Self { Self { why, fault: false } }
    pub fn fault(why: String) -> Self { Self { why, fault: true } }
}

/// The numbers of a batch of times. What several maps need is worked out once.
pub struct Maker<'a> { pub src: &'a dyn Source, pub table: &'a Table, held: Mutex<HashMap<(i64, String), Slot>>, sums: HashMap<(i64, String), Result<Values, Gap>>, kept: HashMap<String, i64>, there: Mutex<HashMap<(i64, String), bool>>, back: Mutex<HashMap<(String, i64), bool>>, stamps: Mutex<HashMap<(i64, String), u64>> }

/// The part of the water that is snow by its kind, where the file does not say.
fn part(code: f32) -> f32 { match code as i32 { 5 => 0.9, 7 => 0.5, 3 | 8 | 9 => 0.2, _ => 0.0 } }

/// Adds the steps to a sum, in the order of time; a cell that never had a value stays without one.
fn add(sum: &mut [f32], steps: &[Values]) {
    sum.par_chunks_mut(16_384).enumerate().for_each(|(k, out)| for s in steps { for (o, v) in out.iter_mut().zip(&s[k * 16_384..]) { if v.is_finite() { *o = if o.is_finite() { *o + v } else { *v } } } });
}

/// Does the work for every item on threads of its own. Not on the shared pool: a pool thread that waits for the parts of
/// one step takes up another step, and stood still for good when that one waited for the same reading.
fn side_by_side<T: Sync, R: Send>(items: &[T], work: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let out: Mutex<Vec<(usize, R)>> = Mutex::default();
    std::thread::scope(|s| for _ in 0..rayon::current_num_threads().min(items.len()) {
        s.spawn(|| while let Some((k, i)) = { let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed); items.get(k).map(|i| (k, i)) } { let r = work(i); out.lock().unwrap().push((k, r)) });
    });
    let mut out = out.into_inner().unwrap();
    out.sort_by_key(|r| r.0);
    out.into_iter().map(|r| r.1).collect()
}

impl<'a> Maker<'a> {
    pub fn new(src: &'a dyn Source, table: &'a Table, kept: &Sums) -> Self { Self { src, table, held: Mutex::default(), sums: HashMap::new(), kept: kept.0.iter().map(|k| (k.0.clone(), k.1.at)).collect(), there: Mutex::default(), back: Mutex::default(), stamps: Mutex::default() } }

    fn has(&self, at: i64, name: &str) -> bool {
        let key = (self.src.batch(at), name.to_owned());
        if let Some(h) = self.there.lock().unwrap().get(&key) { return *h }
        let h = self.src.has(at, name);
        self.there.lock().unwrap().insert(key, h);
        h
    }
    /// Whether the times go back without end to the start of the run, or to the sum that is kept.
    fn reaches_back(&self, q: &str, at: i64) -> bool {
        let kept = self.kept.get(q).copied();
        let mut known = self.back.lock().unwrap();
        let mut t = at;
        let whole = loop {
            if t == 0 || kept == Some(t) { break true }
            if let Some(k) = known.get(&(q.to_owned(), t)) { break *k }
            match self.src.before(t) { Some(b) if b >= 0 => t = b, _ => break false }
        };
        known.insert((q.to_owned(), at), whole);
        whole
    }
    /// The mark of everything a map of these lines is read from at this time: another one when a file was written anew.
    /// Of a sum it is the last step alone.
    pub fn mark(&self, at: i64, rules: &[Rule], also: &[String]) -> u64 {
        let mut m = self.table.mark;
        self.marks(at, rules, &mut m);
        for n in also { m = mix(m, &self.stamp(at, n).to_le_bytes()) }
        m
    }
    fn stamp(&self, at: i64, name: &str) -> u64 {
        let key = (self.src.batch(at), name.to_owned());
        if let Some(s) = self.stamps.lock().unwrap().get(&key) { return *s }
        let s = if self.has(at, name) { self.src.stamp(at, name) } else { 0 };
        self.stamps.lock().unwrap().insert(key, s);
        s
    }
    fn marks(&self, at: i64, rules: &[Rule], m: &mut u64) {
        let Ok(r) = self.way(at, rules) else { return };
        for n in r.take.iter().find(|n| self.has(at, n)).into_iter().chain(&r.with).chain(&r.speed).chain(Some(&r.column_most).filter(|n| !n.is_empty())) { *m = mix(mix(*m, n.as_bytes()), &self.stamp(at, n).to_le_bytes()) }
        for q in [&r.is, &r.per_hour_of, &r.sum_of, &r.rise_of].into_iter().chain(&r.of).filter(|q| !q.is_empty()) { self.marks(at, &self.table.quantities[q], m) }
        if !r.rise_of.is_empty() { if let Some(b) = self.src.before(at) { self.marks(b, &self.table.quantities[&r.rise_of], m) } }
    }

    /// Why this line cannot be followed at this time; nothing when it can.
    fn lacks(&self, at: i64, r: &Rule) -> Option<String> {
        let none = |l: &[String]| -> Vec<String> { l.iter().filter(|n| !self.has(at, n)).cloned().collect() };
        if !r.take.is_empty() { return (none(&r.take).len() == r.take.len()).then(|| r.take.join(" or ")) }
        if !r.column_most.is_empty() { return (!self.has(at, &r.column_most)).then(|| r.column_most.clone()) }
        let gone = none(if r.speed.is_empty() { &r.with } else { &r.speed });
        if !gone.is_empty() { return Some(gone.join(", ")) }
        for q in [&r.is, &r.per_hour_of, &r.sum_of].into_iter().chain(&r.of).filter(|q| !q.is_empty()) { if let Err(e) = self.way(at, &self.table.quantities[q]) { return Some(e) } }
        if !r.sum_of.is_empty() && !self.reaches_back(&r.sum_of, at) { return Some("the times since the start".into()) }
        if !r.rise_of.is_empty() {
            let q = &self.table.quantities[&r.rise_of];
            if let Err(e) = self.way(at, q) { return Some(e) }
            return match self.src.before(at) { Some(b) => self.way(b, q).err(), None if at == 0 => None, None => Some("the time before".into()) };
        }
        None
    }
    /// The first line that can be followed, or what the lines lack.
    pub fn way<'t>(&self, at: i64, rules: &'t [Rule]) -> Result<&'t Rule, String> {
        let mut why: Vec<String> = Vec::new();
        for r in rules { match self.lacks(at, r) { None => return Ok(r), Some(w) => for w in w.split("; or ") { if !why.iter().any(|o| o == w) { why.push(w.to_owned()) } } } }
        Err(why.join("; or "))
    }
    /// The variables that will be read for these lines at this time.
    fn inputs(&self, at: i64, rules: &[Rule], out: &mut BTreeSet<String>) {
        let Ok(r) = self.way(at, rules) else { return };
        if let Some(n) = r.take.iter().find(|n| self.has(at, n)) { out.insert(n.clone()); }
        out.extend(r.with.iter().filter(|n| self.has(at, n)).cloned());
        out.extend(r.speed.iter().cloned());
        for q in [&r.is, &r.per_hour_of, &r.sum_of, &r.rise_of].into_iter().chain(&r.of).filter(|q| !q.is_empty()) { self.inputs(at, &self.table.quantities[q], out) }
    }
    /// Reads side by side what the maps of a time will ask for.
    pub fn warm(&self, at: i64, fields: &[Field]) {
        let mut names = BTreeSet::new();
        for f in fields { self.inputs(at, &f.from, &mut names); names.extend(f.arrows.iter().filter(|n| self.has(at, n)).cloned()) }
        self.src.warm(at, &names.into_iter().collect::<Vec<_>>())
    }

    /// A variable of the file turned into a unit.
    fn var(&self, at: i64, name: &str, silent: &str, want: &str, times: f64) -> Result<Vec<f32>, String> {
        let p = self.src.read(at, name)?.ok_or_else(|| format!("no {name}"))?;
        self.turned(p.v, if p.unit.is_empty() || !silent.is_empty() && turn(&p.unit, want).is_err() { silent } else { &p.unit }, want, times)
    }
    fn turned(&self, mut v: Vec<f32>, from: &str, want: &str, times: f64) -> Result<Vec<f32>, String> {
        let (by, plus) = if want.is_empty() { (1.0, 0.0) } else { turn(from, want)? };
        if (by * times, plus) != (1.0, 0.0) { for v in &mut v { *v = (f64::from(*v) * by * times + plus) as f32 } }
        Ok(v)
    }
    /// A shared quantity at a time, in the unit its lines name.
    pub fn quantity(&self, at: i64, name: &str) -> Result<Values, String> {
        let slot = self.held.lock().unwrap().entry((at, name.to_owned())).or_default().clone();
        slot.get_or_init(|| {
            let rules = &self.table.quantities[name];
            let r = self.way(at, rules)?;
            let unit = self.unit(at, name);
            self.follow(at, r, &unit).map(Arc::new)
        }).clone()
    }
    /// The unit a quantity comes in: the one its line names, or that of the quantity behind it.
    fn unit(&self, at: i64, name: &str) -> String {
        match self.way(at, &self.table.quantities[name]) { Ok(r) if !r.unit.is_empty() => r.unit.clone(), Ok(r) => [&r.is, &r.rise_of, &r.sum_of].into_iter().find(|q| !q.is_empty()).map(|q| self.unit(at, q)).unwrap_or_default(), Err(_) => String::new() }
    }
    /// The numbers of a line, in the unit `want`.
    pub fn follow(&self, at: i64, r: &Rule, want: &str) -> Result<Vec<f32>, String> {
        let times = r.times.unwrap_or(1.0);
        if let Some(n) = r.take.iter().find(|n| self.has(at, n)) { return self.var(at, n, &r.unit, want, times) }
        if !r.column_most.is_empty() { return self.turned(self.src.column_most(at, &r.column_most)?.ok_or("nothing to take")?.v, &r.unit, want, times) }
        if let [u, v] = &r.speed[..] {
            let (u, v) = (self.var(at, u, &r.unit, "", 1.0)?, self.var(at, v, &r.unit, "", 1.0)?);
            return self.turned(u.iter().zip(&v).map(|(u, v)| u.hypot(*v)).collect(), &r.unit, want, times);
        }
        if !r.is.is_empty() { return self.turned(self.quantity(at, &r.is)?.to_vec(), &self.unit(at, &r.is), want, times) }
        if !r.per_hour_of.is_empty() {
            let v = self.quantity(at, &r.per_hour_of)?;
            let between = self.src.before(at).map_or(0, |b| at - b);
            let by = if between > 0 { 3600.0 / between as f64 } else { 0.0 };
            return self.turned(v.to_vec(), &format!("{}/h", self.unit(at, &r.per_hour_of)), want, times * by);
        }
        if !r.rise_of.is_empty() {
            let now = self.quantity(at, &r.rise_of)?;
            let Some(b) = self.src.before(at) else { return Ok(now.iter().map(|v| v * 0.0).collect()) };
            let was = self.quantity(b, &r.rise_of)?;
            // a total that was emptied or carried over a restart cannot fall
            return self.turned(now.iter().zip(was.iter()).map(|(a, b)| (a - b).max(0.0) + (a - b) * 0.0).collect(), &self.unit(at, &r.rise_of), want, times);
        }
        if !r.sum_of.is_empty() {
            let v = self.sums.get(&(at, r.sum_of.clone())).ok_or("its sum was not made")?.clone().map_err(|g| g.why)?;
            return self.turned(v.to_vec(), &self.unit(at, &r.sum_of), want, times);
        }
        self.turned(self.calc(at, r)?, &r.unit, want, times)
    }
    fn calc(&self, at: i64, r: &Rule) -> Result<Vec<f32>, String> {
        use rustwx_products::viewer::{PRECIPITATION_NONE, PrecipitationKind as Kind, precipitation_type_code};
        let raw = |n: &str| self.src.read(at, n)?.ok_or_else(|| format!("no {n}"));
        let nx = self.src.net().nx;
        match r.calc.as_str() {
            "snow_by_share" | "snow_by_kind" => {
                let (water, kind, warm) = (raw("rain5m")?.v, raw("ptype")?.v, raw("t2")?.v);
                let share: Option<(Vec<f32>, Vec<f32>)> = if r.calc == "snow_by_share" {
                    let s = raw("snow5m")?;
                    // the water of the cells the snow stands for
                    let mean = if !s.coarse { water.clone() } else { blocks(&water, nx) };
                    Some((s.v, mean))
                } else { None };
                Ok((0..water.len()).map(|i| {
                    let w = water[i];
                    if !w.is_finite() { return f32::NAN }
                    if w <= 0.0 { return 0.0 }
                    let of = match &share { Some((s, m)) if s[i].is_finite() && m[i] >= 0.005 => (s[i] / m[i]).clamp(0.0, 1.0), _ => part(kind[i]) };
                    w * of * self.table.snow_depth(warm[i] - 273.15)
                }).collect())
            }
            "snow_by_water" => {
                let (w, t) = (self.quantity(at, "snow_water_step")?, self.quantity(at, "warmth")?);
                Ok(w.iter().zip(t.iter()).map(|(w, t)| w * self.table.snow_depth(t - 273.15)).collect())
            }
            "dew_point" => {
                // the dew point of the ordinary maps
                let wide = |v: Vec<f32>| v.into_iter().map(f64::from).collect::<Vec<_>>();
                let (q, p, t) = (wide(raw("Q2")?.v), wide(raw("PSFC")?.v), wide(raw("T2")?.v));
                let (grid, still) = (rustwx_core::GridShape::new(nx, q.len() / nx).map_err(|e| e.to_string())?, vec![0.0; q.len()]);
                let c = rustwx_calc::compute_2m_dewpoint(grid, rustwx_calc::SurfaceInputs { psfc_pa: &p, t2_k: &t, q2_kgkg: &q, u10_ms: &still, v10_ms: &still }).map_err(|e| e.to_string())?;
                Ok(c.into_iter().map(|c| (c + 273.15) as f32).collect())
            }
            "type_by_code" => {
                let (code, water) = (raw("ptype")?.v, raw("rain5m")?.v);
                Ok(code.iter().zip(&water).map(|(c, w)| {
                    let kind = match *c as i32 { _ if !c.is_finite() => return f32::NAN, 1 => Kind::Rain, 3 => Kind::FreezingRain, 5 => Kind::Snow, 7 => Kind::RainAndSnow, 8 => Kind::IcePellets, _ => return PRECIPITATION_NONE };
                    precipitation_type_code(kind, if w.is_finite() { w * 12.0 } else { 0.0 })
                }).collect())
            }
            "type_by_share" => {
                let (ice, t, water) = (raw("SR")?.v, raw("T2")?.v, self.quantity(at, "water_step")?);
                let by = self.src.before(at).map_or(0.0, |b| 3600.0 / (at - b) as f32);
                Ok((0..ice.len()).map(|i| {
                    let (w, cold) = (water[i] * by, t[i] <= 273.15);
                    if !w.is_finite() { return f32::NAN }
                    if w < 0.1 { return PRECIPITATION_NONE }
                    let kind = if t[i] >= 276.15 { Kind::Rain } else if ice[i] >= 0.7 { Kind::Snow } else if cold { Kind::FreezingRain } else if ice[i] <= 0.3 { Kind::Rain } else { Kind::RainAndSnow };
                    precipitation_type_code(kind, w)
                }).collect())
            }
            other => self.src.calc(at, other),
        }
    }

    /// Works out the sums the maps of these times ask for, going on from `kept` where it reaches up to them, else from the
    /// start of the run. `times` are those of the batch in order. A kept sum with a step whose file was written anew is not
    /// used: it is made again.
    pub fn sum(&mut self, times: &[i64], fields: &[Field], kept: &mut Sums) {
        let mut wanted: BTreeSet<String> = BTreeSet::new();
        for f in fields { for m in times { if let Ok(r) = self.way(*m, &f.from) { if !r.sum_of.is_empty() { wanted.insert(r.sum_of.clone()); } } } }
        for q in wanted {
            let rules = &self.table.quantities[&q];
            if kept.0.get(&q).is_some_and(|s| s.steps.iter().any(|(t, m)| self.way(*t, rules).is_ok() && self.mark(*t, rules, &[]) != *m)) { kept.0.remove(&q); }
            let mut at = kept.0.get(&q).filter(|s| s.at <= times[0]).cloned();
            let mut gap: Option<Gap> = None;
            for &m in times {
                // every later sum has the step in it that could not be had
                let now = match &gap { Some(g) => Err(g.clone()), None => self.upto(&q, at.clone(), m) };
                match &now { Ok(s) => at = Some(s.clone()), Err(g) => gap = Some(g.clone()) }
                self.sums.insert((m, q.clone()), now.map(|s| s.values));
            }
            if let Some(s) = at.filter(|s| kept.0.get(&q).is_none_or(|k| k.at < s.at)) { kept.0.insert(q, s); }
        }
    }
    /// Why the sum behind a line is not there.
    pub fn gap(&self, at: i64, r: &Rule) -> Option<Gap> { self.sums.get(&(at, r.sum_of.clone()))?.as_ref().err().cloned() }
    fn upto(&self, q: &str, from: Option<Sum>, at: i64) -> Result<Sum, Gap> {
        if let Some(s) = from.clone().filter(|s| s.at == at) { return Ok(s) }
        let rules = &self.table.quantities[q];
        // the steps back to the sum that is there, or to the start
        let (low, mut sum, mut marks) = from.map_or_else(|| (0, vec![f32::NAN; self.src.net().ny * self.src.net().nx], Vec::new()), |s| (s.at, s.values.to_vec(), s.steps));
        let mut steps = vec![at];
        while let Some(b) = self.src.before(steps[steps.len() - 1]).filter(|b| *b > low) { steps.push(b) }
        steps.reverse();
        let first = steps[0];
        let name = super::minute;
        if self.src.before(first).is_none_or(|b| b != low) && first != 0 { return Err(Gap::absent(format!("the times from the start to minute {}", name(first)))) }
        let gone: Vec<i64> = steps.iter().copied().filter(|m| self.way(*m, rules).is_err()).collect();
        if let (Some(a), Some(b)) = (gone.first(), gone.last()) { return Err(Gap::absent(format!("{} between minutes {} and {}, for the sum since the start", self.way(*a, rules).err().unwrap_or_default(), name(*a), name(*b)))) }
        // before the reading: what is written anew meanwhile is seen at the next look
        marks.extend(steps.iter().map(|m| (*m, self.mark(*m, rules, &[]))));
        for part in steps.chunks(24) {
            for (k, m) in part.iter().enumerate() {
                if k > 0 && self.src.batch(*m) == self.src.batch(part[k - 1]) { continue }
                let mut names = BTreeSet::new();
                self.inputs(*m, rules, &mut names);
                self.src.warm(*m, &names.into_iter().collect::<Vec<_>>());
            }
            let got: Vec<Values> = side_by_side(part, |m| if *m == at { self.quantity(*m, q) } else { let r = self.way(*m, rules)?; self.follow(*m, r, &self.unit(*m, q)).map(Arc::new) }).into_iter().collect::<Result<_, String>>().map_err(Gap::fault)?;
            add(&mut sum, &got);
            if let Some(l) = part.last().filter(|l| **l != at && self.src.batch(**l) != self.src.batch(at)) { self.src.done(self.src.before(*l).unwrap_or(*l)) }
        }
        Ok(Sum { at, values: Arc::new(sum), steps: marks })
    }
}

/// The mean of every block of two by two cells, given back to its cells.
fn blocks(v: &[f32], nx: usize) -> Vec<f32> {
    let ny = v.len() / nx;
    let mut out = vec![f32::NAN; v.len()];
    for (y, two) in out.chunks_mut(2 * nx).enumerate() {
        for x in (0..nx).step_by(2) {
            let (mut s, mut n) = (0.0, 0.0);
            for j in 2 * y..(2 * y + 2).min(ny) { for i in x..(x + 2).min(nx) { let a = v[j * nx + i]; if a.is_finite() { s += a; n += 1.0 } } }
            let m = if n > 0.0 { s / n } else { f32::NAN };
            for row in two.chunks_mut(nx) { for o in &mut row[x..(x + 2).min(nx)] { *o = m } }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::frame::{Net, Plane};
    use super::*;

    /// A run of four cells with a time every five minutes; amounts of one step, or totals.
    struct Made { net: Net, last: i64, new: Mutex<BTreeSet<i64>>, vars: Vec<(&'static str, &'static str, fn(i64) -> Vec<f32>)> }
    impl Source for Made {
        fn net(&self) -> &Net { &self.net }
        fn start(&self) -> i64 { 0 }
        fn label(&self) -> String { "made".into() }
        fn run(&self) -> String { "made".into() }
        fn times(&self) -> Vec<i64> { (0..=self.last / 300).map(|k| 300 * k).collect() }
        fn before(&self, m: i64) -> Option<i64> { (m > 0).then_some(m - 300) }
        fn batch(&self, m: i64) -> i64 { m }
        fn has(&self, m: i64, n: &str) -> bool { m <= self.last && self.vars.iter().any(|v| v.0 == n) }
        fn stamp(&self, m: i64, _: &str) -> u64 { u64::from(self.new.lock().unwrap().contains(&m)) }
        fn read(&self, m: i64, n: &str) -> Result<Option<Plane>, String> { if self.vars.iter().any(|v| v.0 == n && v.1 == "broken") { return Err("damaged".into()) } Ok(self.vars.iter().find(|v| v.0 == n).map(|v| Plane { v: v.2(m / 60), unit: v.1.into(), coarse: false })) }
    }
    fn made(vars: Vec<(&'static str, &'static str, fn(i64) -> Vec<f32>)>) -> Made { Made { net: Net { ny: 2, nx: 2, lat: vec![0.0; 4], lon: vec![0.0; 4], projection: None, name: String::new(), clock: String::new() }, last: 3600, new: Mutex::default(), vars } }
    fn drawn(src: &Made, times: &[i64], field: &str, kept: &mut Sums) -> Result<Vec<f32>, String> {
        let t = Table::builtin().unwrap();
        let f = t.chosen(field).unwrap();
        let times: Vec<i64> = times.iter().map(|m| 60 * m).collect();
        let mut k = Maker::new(src, &t, kept);
        k.sum(&times, &f, kept);
        let m = times[times.len() - 1];
        k.follow(m, k.way(m, &f[0].from)?, &f[0].unit)
    }

    #[test]
    fn a_sum_goes_on_from_the_state_as_if_it_had_never_stopped() {
        let s = made(vec![("rain5m", "mm", |m| vec![if m == 0 { 0.0 } else { 0.07 }, 0.31, f32::NAN, m as f32 * 0.01])]);
        let whole = drawn(&s, &(1..=12).map(|k| 5 * k).collect::<Vec<_>>(), "rain_total", &mut Sums::default()).unwrap();
        let mut kept = Sums::default();
        drawn(&s, &[5, 10, 15, 20], "rain_total", &mut kept).unwrap();
        assert_eq!((kept.0["water_step"].at, kept.0["water_step"].steps.len()), (1200, 4));
        let on = drawn(&s, &(5..=12).map(|k| 5 * k).collect::<Vec<_>>(), "rain_total", &mut kept).unwrap();
        // and without any state, at the last time alone
        let alone = drawn(&s, &[60], "rain_total", &mut Sums::default()).unwrap();
        let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&whole), bits(&on));
        assert_eq!(bits(&whole), bits(&alone));
        assert!((whole[0] - 12.0 * 0.07 / 25.4).abs() < 1e-6 && whole[2].is_nan());
    }
    #[test]
    fn a_sum_over_a_file_written_anew_is_made_again() {
        let s = made(vec![("rain5m", "mm", |_| vec![25.4; 4])]);
        let mut kept = Sums::default();
        drawn(&s, &[5, 10], "rain_total", &mut kept).unwrap();
        // the sum in the state is wrong for the new files: it must not be gone on from
        kept.0.get_mut("water_step").unwrap().values = Arc::new(vec![1000.0; 4]);
        let mut same = Sums(kept.0.clone());
        assert!(drawn(&s, &[15], "rain_total", &mut same).unwrap()[0] > 40.0);
        s.new.lock().unwrap().insert(300);
        assert!((drawn(&s, &[15], "rain_total", &mut kept).unwrap()[0] - 3.0).abs() < 1e-6);
        assert_eq!(kept.0["water_step"].steps.len(), 3);
    }
    #[test]
    fn what_cannot_be_read_is_no_missing_input() {
        // the source has the field and gives no numbers
        let s = made(vec![("rain5m", "broken", |_| vec![1.0; 4])]);
        let t = Table::builtin().unwrap();
        let f = t.chosen("rain_total").unwrap();
        let mut k = Maker::new(&s, &t, &Sums::default());
        k.sum(&[300, 600], &f, &mut Sums::default());
        let r = k.way(600, &f[0].from).unwrap();
        assert!(k.gap(600, r).unwrap().fault);
        let s = made(vec![("SNOWFALLAC", "", |_| vec![1.0; 4])]);
        assert!(Maker::new(&s, &t, &Sums::default()).way(600, &t.chosen("snow_total").unwrap()[0].from).unwrap_err().contains("SNOWNC"));
    }
    #[test]
    fn rates_come_from_steps_and_from_totals_alike() {
        let a = made(vec![("rain5m", "mm", |_| vec![2.54; 4])]);
        let b = made(vec![("SNOWNC", "", |m| vec![m as f32 * 0.508; 4]), ("T2", "", |_| vec![268.65; 4])]);
        assert!((drawn(&a, &[10], "rain_rate", &mut Sums::default()).unwrap()[0] - 1.2).abs() < 1e-6);
        assert!((drawn(&b, &[10], "snow_rate", &mut Sums::default()).unwrap()[0] - 12.0).abs() < 1e-4);
    }
    #[test]
    fn ice_that_lands_in_warm_air_is_no_snow() {
        let s = made(vec![("SNOWNC", "", |m| vec![m as f32; 4]), ("T2", "", |_| vec![292.6, 280.0, 268.65, f32::NAN])]);
        let v = drawn(&s, &[10], "snow_rate", &mut Sums::default()).unwrap();
        assert!(v[0] == 0.0 && v[1] == 0.0 && v[2] > 1.0, "{v:?}");
    }
    #[test]
    fn a_field_that_cannot_be_made_says_what_it_needs() {
        let s = made(vec![("rain5m", "mm", |_| vec![0.0; 4])]);
        let e = drawn(&s, &[10], "visibility", &mut Sums::default()).unwrap_err();
        assert!(e.starts_with("vis or VIS"), "{e}");
    }
    #[test]
    fn snow_takes_its_share_of_the_water() {
        let s = made(vec![("rain5m", "mm", |_| vec![1.0, 1.0, 0.0, 2.0]), ("snow5m", "mm", |_| vec![1.0, 0.5, 0.0, 5.0]), ("ptype", "", |_| vec![5.0; 4]), ("t2", "K", |_| vec![268.65, 268.65, 268.65, 290.0])]);
        let v = drawn(&s, &[5], "snow_rate", &mut Sums::default()).unwrap();
        for (a, b) in v.iter().zip([10.0, 5.0, 0.0, 0.0]) { assert!((a - b * 12.0 / 25.4).abs() < 1e-4, "{v:?}") }
    }
    #[test]
    fn a_block_has_one_mean_and_the_odd_edge_its_own() {
        assert_eq!(blocks(&[1.0, 3.0, 9.0, 5.0, 7.0, f32::NAN], 3), [4.0, 4.0, 9.0, 4.0, 4.0, 9.0]);
    }
}

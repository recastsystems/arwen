//! The effective inflow layer of a column: the run of levels, from the lowest that qualifies, whose parcels have
//! CAPE and CIN of at least a threshold, and the parcel of the run with the largest CAPE.
//!
//! Per level the question is a yes or no, and bounds ([`super::ascent::Ascent::ask`]) answer nearly all of them; the
//! levels they leave open, and the parcels that may hold the largest CAPE, are lifted as the reference lifts them.
//! The answer is the reference's ([`super::ascent`] says why), which lifted every level of the column to the top.

use super::ascent::{Answer, Ascent, Threshold};

/// The run of qualifying levels, and its largest CAPE with that parcel's EL.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Run {
    pub base: usize,
    pub top: usize,
    pub mu_cape: f64,
    pub mu_el: f64,
}

#[derive(Clone, Copy)]
struct Level {
    k: usize,
    least: f64,
    most: f64,
    /// EL height, once the parcel has been lifted.
    el: Option<f64>,
}

/// The working space of a scan, one to a thread.
#[derive(Default)]
pub(crate) struct Scan {
    pub ascent: Ascent,
    levels: Vec<Level>,
}

impl Scan {
    /// The effective layer of the prepared column. Levels from `end` up are not asked.
    pub fn run(&mut self, want: Threshold, end: usize) -> Option<Run> {
        let (base, top) = self.members(want, end)?;
        // The parcels that may hold the largest CAPE, the likeliest first.
        let mut best = self.levels.iter().fold(f64::NEG_INFINITY, |best, level| best.max(level.least));
        while let Some(i) = (0..self.levels.len())
            .filter(|&i| self.levels[i].el.is_none() && self.levels[i].most >= best)
            .max_by(|&i, &j| self.levels[i].most.total_cmp(&self.levels[j].most))
        {
            let level = &mut self.levels[i];
            let (cape, el) = self.ascent.lift_known(level.k).unwrap_or((0.0, f64::NAN));
            *level = Level { least: cape, most: cape, el: Some(el), ..*level };
            best = best.max(cape);
        }
        let (mut mu_cape, mut mu_el) = (0.0_f64, f64::NAN);
        for level in &self.levels {
            if let Some(el) = level.el {
                if level.least > mu_cape {
                    (mu_cape, mu_el) = (level.least, el);
                }
            }
        }
        Some(Run { base, top, mu_cape, mu_el })
    }

    /// The first and the last level of the run alone.
    pub fn members(&mut self, want: Threshold, end: usize) -> Option<(usize, usize)> {
        self.levels.clear();
        for k in 0..end.min(self.ascent.pres.len() - 1) {
            let level = match self.ascent.ask(k, want) {
                Answer::No => None,
                Answer::Yes(least, most) => Some(Level { k, least, most, el: None }),
                Answer::Open => self.ascent.lift_level(k, want).map(|(cape, el)| Level { k, least: cape, most: cape, el: Some(el) }),
            };
            match level {
                Some(level) => self.levels.push(level),
                None if !self.levels.is_empty() => break,
                None => {}
            }
        }
        Some((self.levels.first()?.k, self.levels.last()?.k))
    }
}

/// The bounds alone, for a caller with a parcel route of its own: whether the parcel of a level, lifted through the
/// levels from its own up as [`super::thermo::cape_cin_core`] lifts a surface parcel, passes a CAPE and CIN threshold.
#[derive(Default)]
pub struct LevelBounds(Ascent);

impl LevelBounds {
    /// Takes a column, lowest level first (hPa, C, C, m). False when its levels are not in plain order, more than
    /// 0.1 hPa and 1 m apart, or a value is missing: then nothing can be asked.
    pub fn load(&mut self, pres_hpa: &[f64], temp_c: &[f64], dewpoint_c: &[f64], height_m: &[f64]) -> bool {
        self.0.clear();
        for (((&p, &t), &td), &h) in pres_hpa.iter().zip(temp_c).zip(dewpoint_c).zip(height_m) {
            self.0.push(p, h, t, if td > t { t } else { td });
        }
        self.0.prepare(0.1, 1.0)
    }

    /// Whether the parcel of `level` has CAPE of at least `cape` and CIN over `cin` (J/kg); `None` when the bounds
    /// leave it open, as they do within a few J/kg of either.
    pub fn passes(&mut self, level: usize, cape: f64, cin: f64) -> Option<bool> {
        match self.0.ask(level, Threshold { cape, cin, above: true }) {
            Answer::No => Some(false),
            Answer::Yes(..) => Some(true),
            Answer::Open => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diag::cape::{find_effective_inflow_layer, reference_effective_inflow_layer, EFFECTIVE_LAYER};
    use crate::met::thermo::{
        cape_cin_lfc_el_core, cape_under, most_unstable_cape_and_mixing_ratio, most_unstable_mixing_ratio,
        reference_cape_cin_lfc_el,
    };
    use rayon::prelude::*;

    /// A small repeatable generator of numbers in 0..1.
    struct Dice(u64);
    impl Dice {
        fn roll(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
        fn between(&mut self, low: f64, high: f64) -> f64 {
            low + (high - low) * self.roll()
        }
        fn one_in(&mut self, n: f64) -> bool {
            self.roll() * n < 1.0
        }
    }

    type Column = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

    /// A made-up column, surface first (hPa, C, C, m): layers of any lapse rate from inversions to more than dry
    /// adiabatic, dry and saturated air, thin and thick levels, whole pressures (which the searches meet exactly).
    fn sounding(seed: u64) -> Column {
        let mut dice = Dice(seed.wrapping_mul(0x9E3779B97F4A7C15) ^ 0x5DEECE66D);
        for _ in 0..8 {
            dice.roll();
        }
        let whole = dice.one_in(3.0);
        let kind = dice.roll();
        let levels = dice.between(6.0, 70.0) as usize;
        let mut p = if dice.one_in(4.0) { dice.between(550.0, 900.0) } else { dice.between(900.0, 1045.0) };
        let mut t = dice.between(-45.0, 42.0);
        let mut spread = if dice.one_in(3.0) { 0.0 } else { dice.between(0.0, 25.0) };
        let mut h = 0.0;
        let top = if dice.one_in(6.0) { dice.between(0.5, 20.0) } else { dice.between(20.0, 250.0) };
        if whole {
            p = p.round();
        }
        let mut column: Column = Default::default();
        let mut lapse = dice.between(-20.0, 13.0);
        let ratio = (p / top).powf(1.0 / levels as f64);
        while p > top {
            column.0.push(p);
            column.1.push(t);
            column.2.push(t - spread);
            column.3.push(h);
            let mut next = p / ratio.powf(dice.between(0.2, 1.8)) - 0.15;
            if h < 800.0 && !dice.one_in(3.0) {
                next = p - dice.between(0.2, 12.0);
            }
            if whole {
                next = next.round().min(p - 1.0);
            }
            let dz = (287.05 * (t + 273.15) / 9.80665 * (p / next).ln()).max(1.01);
            if dice.one_in(5.0) {
                lapse = match dice.roll() {
                    x if x < 0.2 => dice.between(-30.0, 0.0),
                    x if x < 0.5 => dice.between(5.0, 7.5),
                    x if x < 0.8 => dice.between(7.5, 9.9),
                    _ => dice.between(0.0, 14.0),
                };
            }
            if next < 200.0 && kind < 0.8 {
                lapse = -1.0;
            }
            t = (t - lapse * dz / 1000.0).clamp(-95.0, 48.0);
            if dice.one_in(3.0) {
                spread = (spread + dice.between(-12.0, 12.0)).clamp(0.0, 45.0);
            }
            (p, h) = (next, h + dz);
        }
        column
    }

    /// Storms' columns: warm moist air under a cap of any strength and steep lapse rates, some with a second cap.
    fn storm(seed: u64) -> Column {
        let mut dice = Dice(seed.wrapping_mul(0xD1342543DE82EF95) ^ 0xBB67AE85);
        for _ in 0..8 {
            dice.roll();
        }
        let ground = dice.between(12.0, 38.0);
        let moist = dice.between(400.0, 2200.0);
        let cap = dice.between(0.0, 7.0);
        let steep = dice.between(5.8, 9.0);
        let second = if dice.one_in(3.0) { dice.between(2500.0, 7000.0) } else { 1.0e9 };
        let tropopause = dice.between(8000.0, 16000.0);
        let depression = dice.between(0.0, 12.0);
        let (mut p, mut t, mut h) = (dice.between(850.0, 1020.0), ground, 0.0);
        let mut column: Column = Default::default();
        let mut dz = dice.between(12.0, 60.0);
        while p > 45.0 {
            let dry = depression + if h > moist { 8.0 + (h - moist) / 400.0 } else { (h / moist) * 1.5 };
            column.0.push(p);
            column.1.push(t);
            column.2.push(t - dry.clamp(0.0, 40.0) * dice.between(0.9, 1.1));
            column.3.push(h);
            let lapse = match h {
                h if h < moist => 9.6,
                h if h < moist + 300.0 => -cap / 0.3,
                h if h > second && h < second + 400.0 => -5.0,
                h if h > tropopause => -1.5,
                _ => steep,
            };
            let next = p * (-9.80665 * dz / (287.05 * (t + 273.15))).exp();
            t -= lapse * dz / 1000.0 + dice.between(-0.1, 0.1);
            (p, h) = (next, h + dz);
            dz = (dz * 1.13).min(520.0);
        }
        column
    }

    fn same(a: f64, b: f64) -> bool {
        a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
    }

    /// Every parcel and the effective layer of a column against the reference. Returns (levels asked, no, yes).
    fn compare(name: &str, scan: &mut Scan, (p, t, td, h): &Column) -> [usize; 3] {
        let (p0, t0, td0) = (p[0], t[0], td[0]);
        let (lp, lt, ltd, lh) = (&p[1..], &t[1..], &td[1..], &h[1..]);
        for parcel in ["sb", "ml", "mu"] {
            let new = cape_cin_lfc_el_core(lp, lt, ltd, lh, p0, t0, td0, parcel, 100.0, 300.0, None);
            let old = reference_cape_cin_lfc_el(lp, lt, ltd, lh, p0, t0, td0, parcel, 100.0, 300.0, None);
            let equal = same(new.0, old.0) && same(new.1, old.1) && same(new.2, old.2) && same(new.3, old.3) && same(new.4, old.4);
            assert!(equal, "{name} {parcel}: {new:?}, reference {old:?}");
            for cap in [1500.0, 3000.0] {
                let new = cape_under(lp, lt, ltd, lh, p0, t0, td0, parcel, 100.0, 300.0, cap);
                let old = reference_cape_cin_lfc_el(lp, lt, ltd, lh, p0, t0, td0, parcel, 100.0, 300.0, Some(cap)).0;
                assert!(same(new, old), "{name} {parcel} under {cap}: {new}, reference {old}");
            }
        }
        let mixing = most_unstable_cape_and_mixing_ratio(lp, lt, ltd, lh, p0, t0, td0).1;
        let old = most_unstable_mixing_ratio(lp, lt, ltd, lh, p0, t0, td0, 300.0);
        assert!(same(mixing, old), "{name} most unstable mixing ratio {mixing}, reference {old}");

        let new = find_effective_inflow_layer(scan, p, t, td, h);
        let old = reference_effective_inflow_layer(p, t, td, h);
        let bits = |layer: Option<crate::diag::cape::EffectiveLayerColumn>| {
            layer.map(|l| (l.base_idx, l.base_h.to_bits(), l.top_h.to_bits(), l.mu_cape.to_bits(), l.mu_el_h.map(f64::to_bits)))
        };
        assert_eq!(bits(new), bits(old), "{name}: {new:?}, reference {old:?}");

        // The bounds of every level, those above the layer too.
        let mut count = [0; 3];
        scan.ascent.clear();
        for i in 0..p.len() {
            scan.ascent.push(p[i], h[i], t[i], if td[i] > t[i] { t[i] } else { td[i] });
        }
        if !scan.ascent.prepare(0.1, 1.0) {
            return count;
        }
        for k in 0..p.len() - 1 {
            let (cape, cin, ..) =
                reference_cape_cin_lfc_el(&p[k..], &t[k..], &td[k..], &h[k..], p[k], t[k], td[k], "sb", 100.0, 300.0, None);
            let holds = cape >= 100.0 && cin >= -250.0;
            count[0] += 1;
            match scan.ascent.ask(k, EFFECTIVE_LAYER) {
                Answer::No => {
                    count[1] += 1;
                    assert!(!holds, "{name} level {k}: bounds say no, CAPE {cape} CIN {cin}");
                }
                Answer::Yes(least, most) => {
                    count[2] += 1;
                    assert!(holds && least <= cape && cape <= most, "{name} level {k}: {least} to {most}, CAPE {cape} CIN {cin}");
                }
                Answer::Open => {}
            }
        }
        count
    }

    fn compare_many(name: &str, count: u64, make: impl Fn(u64) -> Column + Sync) {
        let sum = (0..count)
            .into_par_iter()
            .map_init(Scan::default, |scan, seed| compare(&format!("{name} {seed}"), scan, &make(seed)))
            .reduce(|| [0; 3], |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]]);
        println!("{name}: {count} columns, {} levels, {} no and {} yes by bounds, {} open", sum[0], sum[1], sum[2], sum[0] - sum[1] - sum[2]);
        assert!(sum[1] > 0 && sum[2] > 0, "the bounds decide nothing");
    }

    fn many() -> u64 {
        std::env::var("WRF_CORE_TEST_COLUMNS").ok().and_then(|n| n.parse().ok()).unwrap_or(2500)
    }

    #[test]
    fn made_up_soundings_of_all_kinds_give_the_reference() {
        compare_many("sounding", many(), sounding);
    }

    #[test]
    fn made_up_storm_soundings_give_the_reference() {
        compare_many("storm", many(), storm);
    }

    /// Two buoyant layers, a layer aloft over cold air, a cap that holds, saturated air, and a column with no top.
    #[test]
    fn known_soundings_give_the_reference() {
        let column = |rows: &[(f64, f64, f64, f64)]| -> Column {
            let mut column: Column = Default::default();
            for &(p, t, td, h) in rows {
                column.0.push(p);
                column.1.push(t);
                column.2.push(td);
                column.3.push(h);
            }
            column
        };
        let two_layers = column(&[
            (1000.0, 28.0, 22.0, 0.0), (950.0, 24.0, 20.5, 450.0), (900.0, 20.5, 18.0, 930.0), (850.0, 17.0, 14.0, 1430.0),
            (800.0, 17.5, 4.0, 1960.0), (750.0, 16.0, 0.0, 2520.0), (700.0, 11.0, -3.0, 3110.0), (600.0, 0.0, -10.0, 4400.0),
            (500.0, -13.0, -25.0, 5860.0), (400.0, -29.0, -42.0, 7540.0), (300.0, -47.0, -60.0, 9550.0),
            (200.0, -58.0, -75.0, 12200.0), (100.0, -62.0, -85.0, 16600.0),
        ]);
        let aloft = column(&[
            (1000.0, 2.0, 0.0, 0.0), (950.0, 4.0, 2.0, 410.0), (900.0, 12.0, 10.0, 850.0), (850.0, 14.0, 12.0, 1310.0),
            (800.0, 10.0, 8.0, 1800.0), (700.0, 1.0, -6.0, 2860.0), (600.0, -9.0, -18.0, 4060.0), (500.0, -21.0, -34.0, 5430.0),
            (400.0, -36.0, -50.0, 7030.0), (300.0, -52.0, -65.0, 8980.0), (200.0, -56.0, -75.0, 11600.0),
        ]);
        let capped = column(&[
            (1000.0, 24.0, 18.0, 0.0), (900.0, 16.0, 14.0, 900.0), (850.0, 24.0, 2.0, 1390.0), (800.0, 23.0, -2.0, 1920.0),
            (700.0, 13.0, -8.0, 3060.0), (500.0, -10.0, -25.0, 5790.0), (300.0, -42.0, -55.0, 9500.0), (200.0, -55.0, -75.0, 12200.0),
        ]);
        let saturated = column(&(0..40).map(|i| (1000.0 - 20.0 * i as f64, 25.0 - 1.15 * i as f64, 25.0 - 1.15 * i as f64, 180.0 * i as f64)).collect::<Vec<_>>());
        let short = column(&[(1000.0, 30.0, 24.0, 0.0), (990.0, 28.0, 23.0, 90.0)]);
        let mut scan = Scan::default();
        for (name, column) in [("two layers", two_layers), ("aloft", aloft), ("capped", capped), ("saturated", saturated), ("short", short)] {
            compare(name, &mut scan, &column);
        }
    }

    /// Missing values, pressures that do not fall and heights that do not rise are the reference's to sort out.
    #[test]
    fn broken_columns_give_the_reference() {
        let mut scan = Scan::default();
        for seed in 0..1400 {
            let mut column = if seed % 2 == 0 { sounding(seed) } else { storm(seed) };
            let at = 1 + (seed as usize * 5) % (column.0.len() - 1);
            match seed % 7 {
                0 => column.1[at] = f64::NAN,
                1 => column.2[at] = f64::NAN,
                2 => column.0[at] = column.0[at - 1],
                3 => column.3[at] = column.3[at - 1] - 5.0,
                4 => column.0[at] = f64::NAN,
                5 => column.0[at] = column.0[at - 1] - 0.05,
                // A number no air has, such as a fill value: finite, so it needs its own limit.
                _ => column.1[at] = if seed % 3 == 0 { -9999.0 } else { -280.0 - seed as f64 },
            }
            compare(&format!("broken {seed}"), &mut scan, &column);
        }
    }

    /// Every column of a real file, parcels, effective layer and bounds, against the reference. The path is given by
    /// `WRF_CORE_TEST_WRFOUT`; `WRF_CORE_TEST_STRIDE` takes every so-manieth column only.
    #[test]
    #[ignore = "reads the wrfout named by WRF_CORE_TEST_WRFOUT"]
    fn columns_of_a_file_give_the_reference() {
        let path = std::env::var("WRF_CORE_TEST_WRFOUT").expect("WRF_CORE_TEST_WRFOUT names a wrfout");
        let stride: usize = std::env::var("WRF_CORE_TEST_STRIDE").ok().and_then(|n| n.parse().ok()).unwrap_or(1);
        let file = crate::file::WrfFile::open(&path).unwrap();
        let get = |name: &str| crate::compute::getvar(&file, name, Some(0), &Default::default()).unwrap().data;
        let (pres, tc, td, height) = (get("pressure"), get("tc"), get("td"), get("height_agl"));
        let (cells, levels) = (file.nx * file.ny, file.nz);
        let sum = (0..cells / stride)
            .into_par_iter()
            .map_init(Scan::default, |scan, i| {
                let ij = i * stride;
                let column = |field: &[f64]| (0..levels).map(|k| field[k * cells + ij]).collect::<Vec<_>>();
                let column = (column(&pres), column(&tc), column(&td), column(&height));
                compare(&format!("column {ij}"), scan, &column)
            })
            .reduce(|| [0; 3], |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]]);
        println!("{} columns, {} levels, {} no and {} yes by bounds, {} open", cells / stride, sum[0], sum[1], sum[2], sum[0] - sum[1] - sum[2]);
    }
}

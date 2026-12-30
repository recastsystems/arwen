//! The sounding parcel of [`super::thermo`] (its `sharppy` arithmetic: SHARPpy's and sharprs' `parcelx`), lifted with
//! less work and the same bits.
//!
//! [`super::thermo::sharppy::Column`] is the reference: it takes the column apart for every parcel, counts the dry
//! ascent hPa by hPa whether or not anybody can use the sum, and lifts to the top of the model. [`Ascent`] works the
//! column out once, asks a table of moist adiabats how far up the parcel can be buoyant at all, and does the
//! reference's own operations, in its order, on the part that decides the answer. Bounds only decide what is left out;
//! no number that is returned comes from the table.
//!
//! WHY THE BOUNDS HOLD. The Wobus parcel conserves `thetam`. A lift from level to level (`wetlift`) solves
//! `F(t; p) = theta(t, p) - wobf(theta(t, p)) + wobf(t) = thetam` with a step tolerance of 0.1 C, and the next lift
//! starts from the solution, so the parcel's `thetam` moves by the solution's residual `r(p, thetam) = F(t; p) - thetam`
//! at every level. After any number of levels the parcel is therefore EXACTLY on the adiabat `thetam0 + sum(r)`: an
//! identity, whatever the column. `r` is a function of two numbers only, so the table holds its least and largest value
//! in every cell of (p, thetam), one row to either side included, and a parcel's drift is bounded by two running sums.
//! What is left to sampling is a function of two numbers over a rectangle (the residual, and the error of a bilinear
//! interpolation), not the behaviour of all possible columns; the tests sample both far more densely than the table
//! was built, and compare whole ascents with the reference.
//!
//! The idea of answering the effective layer's yes or no from bounds is wrf-rust 0.2.52's (MIT, the same project); the
//! parcel, the bounds and the code here are our own.

use super::thermo::sharppy::{
    ctok, drylift, lcltemp, mixratio, temp_at_mixrat, theta, virtemp, wobf, EPSILON,
};
use super::thermo::{G, ROCP, ZEROCNK};
use std::sync::OnceLock;

// ------------------------------------------------------------------------------------------------ moist adiabats

/// The table's axes: `(p / 1000)^ROCP` from 0.1 (0.3 hPa) to 1.035 (1128 hPa), and thetam from -60 to 40 C.
const PW0: f64 = 0.1;
const PW_STEPS: f64 = 256.0;
const NPW: usize = 240;
const TH0: f64 = -60.0;
const TH_STEPS: f64 = 4.0;
const NTH: usize = 401;

/// How far the bounds may lie from the reference besides the drift: the interpolation of the table (C), and per C of
/// drift its extrapolation. The dense sampling of the tests stays under two thirds of both.
const EPS: f64 = 0.006;
const EPS_DRIFT: f64 = 0.1;
/// The drift the rows to either side cover.
const DRIFT_MAX: f64 = 0.24;
/// Added to the sampled residuals of a cell on both sides: C, and per C of their range.
const RESIDUAL_PAD: f64 = 0.0002;
const RESIDUAL_PAD_RANGE: f64 = 0.4;

/// One row of the table: the parcel's virtual temperature on the adiabat at the cells' edges, and the least and the
/// largest residual within a cell, over this row's thetam and one row below and above.
struct Adiabat {
    tv: [f32; NPW],
    least: [f32; NPW],
    most: [f32; NPW],
}

/// Pressure lines, `SUB` to a cell: (p, (p / 1000)^ROCP, (1000 / p)^ROCP).
const SUB: usize = 3;
fn lines() -> &'static [(f64, f64, f64)] {
    static LINES: OnceLock<Vec<(f64, f64, f64)>> = OnceLock::new();
    LINES.get_or_init(|| {
        (0..NPW * SUB)
            .map(|i| {
                let p = 1000.0 * (PW0 + i as f64 / (PW_STEPS * SUB as f64)).powf(1.0 / ROCP);
                (p, (p / 1000.0).powf(ROCP), (1000.0 / p).powf(ROCP))
            })
            .collect()
    })
}

/// (least, largest) residual of the solver in every cell of one row of thetam.
fn residuals(row: usize) -> &'static [(f32, f32); NPW] {
    static ROWS: [OnceLock<Box<[(f32, f32); NPW]>>; NTH] = [const { OnceLock::new() }; NTH];
    ROWS[row].get_or_init(|| {
        let mut cells = Box::new([(f32::INFINITY, f32::NEG_INFINITY); NPW]);
        for a in 0..=SUB {
            let thetam = TH0 + (row as f64 + a as f64 / SUB as f64) / TH_STEPS;
            let wtm = wobf(thetam);
            for (i, &(p, pwrp, fac)) in lines().iter().enumerate() {
                let r = (thm(fac, sat(p, pwrp, thetam, wtm)).0 - thetam) as f32;
                let mut put = |c: usize| {
                    // A residual that is no number leaves the cell without bounds.
                    let r = if r.is_finite() { (r, r) } else { (f32::NEG_INFINITY, f32::INFINITY) };
                    cells[c] = (cells[c].0.min(r.0), cells[c].1.max(r.1));
                };
                put(i / SUB);
                if i % SUB == 0 && i > 0 {
                    put(i / SUB - 1);
                }
            }
        }
        cells
    })
}

fn adiabat(row: usize) -> &'static Adiabat {
    static ROWS: [OnceLock<Box<Adiabat>>; NTH] = [const { OnceLock::new() }; NTH];
    ROWS[row].get_or_init(|| {
        let mut out = Box::new(Adiabat { tv: [0.0; NPW], least: [0.0; NPW], most: [0.0; NPW] });
        let thetam = TH0 + row as f64 / TH_STEPS;
        for c in 0..NPW {
            out.tv[c] = tv_on_adiabat(lines()[c * SUB].0, thetam) as f32;
            let (mut least, mut most) = (f32::INFINITY, f32::NEG_INFINITY);
            for near in row.saturating_sub(1)..=(row + 1).min(NTH - 1) {
                for &(a, b) in &residuals(near)[c.saturating_sub(1)..(c + 2).min(NPW - 1)] {
                    least = least.min(a);
                    most = most.max(b);
                }
            }
            let pad = RESIDUAL_PAD as f32 + RESIDUAL_PAD_RANGE as f32 * (most - least);
            out.least[c] = least - pad;
            out.most[c] = most + pad;
        }
        out
    })
}

/// Virtual temperature (C) of the saturated parcel of `thetam` at `p`, solved to the last digits.
fn tv_on_adiabat(p: f64, thetam: f64) -> f64 {
    let t = super::thermo::sharppy::satlift(p, thetam, 1.0e-9);
    virtemp(p, t, t)
}

/// `satlift(p, thetam, 0.1)` with `(p / 1000)^ROCP` and `wobf(thetam)` at hand.
#[inline]
fn sat(p: f64, pwrp: f64, thetam: f64, wtm: f64) -> f64 {
    if (p - 1000.0).abs() <= 0.001 {
        return thetam;
    }
    let mut t1 = (thetam + ZEROCNK) * pwrp - ZEROCNK;
    let mut e1 = wobf(t1) - wtm;
    let mut rate = 1.0_f64;
    let mut eor = 999.0_f64;
    let mut iters = 0;
    while eor.abs() > 0.1 && iters < 100 {
        let t2 = t1 - e1 * rate;
        let e2_base = (t2 + ZEROCNK) / pwrp - ZEROCNK;
        let e2 = e2_base + wobf(t2) - wobf(e2_base) - thetam;
        eor = e2 * rate;
        rate = (t2 - t1) / (e2 - e1);
        if !rate.is_finite() {
            break;
        }
        t1 = t2;
        e1 = e2;
        iters += 1;
    }
    t1 - eor
}

/// (thetam, wobf(thetam)) of a saturated parcel at temperature `t`, `fac` = (1000 / p)^ROCP: `wetlift`'s first half.
#[inline]
fn thm(fac: f64, t: f64) -> (f64, f64) {
    let thta = (t + ZEROCNK) * fac - ZEROCNK;
    let m = thta - wobf(thta) + wobf(t);
    (m, wobf(m))
}

// ------------------------------------------------------------------------------------------------ the column

/// What bounds say of a parcel's moist ascent.
#[derive(Clone, Copy, Debug)]
struct Moist {
    /// The dominant layer's CAPE lies between these.
    cape_least: f64,
    cape_most: f64,
    /// The negative area below any LFC, above the LCL, is no lower than this.
    negative_least: f64,
    /// The highest level whose layer (from the level under it) may be buoyant; `None` when no layer can be.
    last: Option<usize>,
}

/// The dominant buoyant layer of an ascent, or what there is of it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Lift {
    pub cape: f64,
    pub cin: f64,
    pub lcl: f64,
    pub lfc: f64,
    pub el: f64,
}

impl Lift {
    fn none(lcl: f64) -> Self {
        Lift { cape: 0.0, cin: 0.0, lcl, lfc: f64::NAN, el: f64::NAN }
    }
}

/// What the bounds answer to "does the parcel of this level belong to the effective layer".
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Answer {
    No,
    /// It does, and its CAPE lies between these.
    Yes(f64, f64),
    Open,
}

/// The least CAPE and CIN of the effective layer; `above` asks for CIN over `cin`, not at it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Threshold {
    pub cape: f64,
    pub cin: f64,
    pub above: bool,
}

impl Threshold {
    fn holds(&self, cape: f64, cin: f64) -> bool {
        cape >= self.cape && if self.above { cin > self.cin } else { cin >= self.cin }
    }
}

/// How much of a lift is wanted.
#[derive(Clone, Copy)]
enum Want {
    /// Everything.
    All,
    /// CAPE, LFC and EL; the CIN is not a number to use.
    Cape,
    /// The CIN only as far as the threshold needs it: a parcel that fails comes back as `None`.
    Passing(Threshold),
    /// The positive area from the LCL up to this height, as the CAPE, and nothing else.
    Under(f64),
}

/// One column, surface first (hPa, m, C, C), with what every parcel needs of it, and the working space of the lifts;
/// reused from column to column, one to a thread.
#[derive(Default)]
pub(crate) struct Ascent {
    pub pres: Vec<f64>,
    pub hght: Vec<f64>,
    pub tmpc: Vec<f64>,
    pub dwpc: Vec<f64>,
    lnp: Vec<f64>,
    vtmp: Vec<f64>,
    /// Mixing ratio of the level's dewpoint (g/kg).
    mixr: Vec<f64>,
    /// (1000 / p)^ROCP, and (p / 1000)^ROCP worked out when a parcel is lifted.
    fac: Vec<f64>,
    pw: Vec<f64>,
    /// The level's cell of the table and its place in it; `u32::MAX` outside the table.
    cell: Vec<(u32, f32)>,
    /// Virtual potential temperature of the level's air as the dry ascent forms it (C), and how far the air of the
    /// layer above the level can lie over the straight line in ln p between its two levels.
    vpot: Vec<f64>,
    bulge: Vec<f64>,
    /// What the dry ascent has seen of the air at each whole hPa under the ground's pressure: (virtual potential
    /// temperature, height); NaN where it has not looked.
    looks: Vec<(f64, f64)>,
    /// The most metres a pressure step has per unit of ln p.
    metres: f64,
    hint: usize,
    negatives: Vec<f64>,
    rough: Vec<f32>,
    /// The dewpoint [`Ascent::most_unstable`] leaves for that parcel's mixing ratio.
    pub unstable_dewpoint: f64,
}

/// One buoyant layer while it is open.
#[derive(Clone, Copy)]
struct Open {
    lfcpres: f64,
    lfchght: f64,
    totp0: f64,
    negatives: usize,
}

#[derive(Clone, Copy)]
struct Done {
    cape: f64,
    lfchght: f64,
    elhght: f64,
    negatives: usize,
}

/// `Layers::el` and `Layers::dominant` of the reference in one step: the largest layer, the lowest of equals.
fn close(open: &mut Option<Open>, best: &mut Option<Done>, elpres: f64, elhght: f64, totp: f64) {
    if let Some(layer) = open.take() {
        let cape = totp - layer.totp0;
        if elpres < layer.lfcpres && cape > 0.0 && best.is_none_or(|b| cape > b.cape) {
            *best = Some(Done { cape, lfchght: layer.lfchght, elhght, negatives: layer.negatives });
        }
    }
}

impl Ascent {
    pub fn clear(&mut self) {
        self.pres.clear();
        self.hght.clear();
        self.tmpc.clear();
        self.dwpc.clear();
    }

    pub fn push(&mut self, pres: f64, hght: f64, tmpc: f64, dwpc: f64) {
        self.pres.push(pres);
        self.hght.push(hght);
        self.tmpc.push(tmpc);
        self.dwpc.push(dwpc);
    }

    /// Forgets where the last search of the column ended, as a new column has none.
    pub fn restart(&mut self) {
        self.hint = 0;
    }

    /// Works out the tables of the column that was pushed. False when it is not a plain one: finite, at
    /// least two levels, temperatures from -200 to 150 C (a fill value such as -9999 is finite too, and the bounds
    /// mean nothing below absolute zero), pressure falling by more than `dp` and height rising by more than `dh` from
    /// level to level. Such a column is the reference's.
    pub fn prepare(&mut self, dp: f64, dh: f64) -> bool {
        let n = self.pres.len();
        if n < 2 || !(self.pres[0] <= 2000.0 && self.pres[n - 1] > 0.0) {
            return false;
        }
        for i in 0..n {
            let plain = self.pres[i].is_finite()
                && self.hght[i].is_finite()
                && self.tmpc[i].is_finite()
                && self.tmpc[i] >= -200.0
                && self.tmpc[i] <= 150.0
                && self.dwpc[i].is_finite()
                && self.dwpc[i] <= self.tmpc[i];
            if !plain || (i > 0 && !(self.pres[i] < self.pres[i - 1] - dp && self.hght[i] > self.hght[i - 1] + dh)) {
                return false;
            }
        }
        for table in [&mut self.lnp, &mut self.vtmp, &mut self.mixr, &mut self.fac, &mut self.pw] {
            table.clear();
        }
        self.cell.clear();
        self.vpot.clear();
        self.bulge.clear();
        self.looks.clear();
        self.metres = 0.0;
        self.hint = 0;
        for i in 0..n {
            let (p, t) = (self.pres[i], self.tmpc[i]);
            self.lnp.push(p.ln());
            let r = mixratio(p, self.dwpc[i]);
            self.mixr.push(r);
            // `virtemp`, with its mixing ratio kept.
            let w = 0.001 * r;
            let fac = (1000.0 / p).powf(ROCP);
            let potential = ctok(t) * fac;
            if w < 0.0 || !w.is_finite() {
                self.vtmp.push(t);
                self.vpot.push(potential - ZEROCNK);
            } else {
                self.vtmp.push(((t + ZEROCNK) * (1.0 + w / EPSILON) / (1.0 + w)) - ZEROCNK);
                self.vpot.push(potential * (1.0 + w / EPSILON) / (1.0 + w) - ZEROCNK);
            }
            self.fac.push(fac);
            self.cell.push(cell_of(1.0 / fac));
            if i > 0 {
                let metres = (self.hght[i] - self.hght[i - 1]) / (self.lnp[i - 1] - self.lnp[i]);
                self.metres = self.metres.max(metres);
                self.bulge.push(self.bulge_of(i - 1));
            }
        }
        true
    }

    // -------------------------------------------------------------------------------------------- bounds

    /// Bounds on the moist ascent of a parcel of `thetam` that is saturated from between level `under` and the next;
    /// `None` when the table does not cover it.
    fn moist(&self, under: usize, pw_start: f64, thetam: f64) -> Option<Moist> {
        let n = self.pres.len();
        let y = (thetam - TH0) * TH_STEPS;
        let (start, _) = cell_of(pw_start);
        let covered = start != u32::MAX && self.cell[under].0 != u32::MAX && self.cell[under + 1].0 != u32::MAX;
        if !(y >= 0.0 && y < (NTH - 1) as f64 && covered) {
            return None;
        }
        let j = y as usize;
        let y = (y - j as f64) as f32;
        let (row, next) = (adiabat(j), adiabat(j + 1));
        // Virtual temperature on the adiabat, and its slope over a row.
        let tv = |i: usize| -> (f32, f32) {
            let (c, x) = self.cell[i];
            let c = c as usize;
            let a = row.tv[c] + x * (row.tv[c + 1] - row.tv[c]);
            let b = next.tv[c] + x * (next.tv[c + 1] - next.tv[c]);
            (a + y * (b - a), b - a)
        };
        let (mut drift_least, mut drift_most) = (row.least[start as usize], row.most[start as usize]);
        let reach = |(v, slope): (f32, f32), least: f32, most: f32| -> (f64, f64) {
            let slope = slope * TH_STEPS as f32;
            let slack = EPS as f32 + EPS_DRIFT as f32 * least.abs().max(most.abs());
            ((v + slope * least - slack) as f64, (v + slope * most + slack) as f64)
        };
        // The start lies on the adiabat between the two levels, and so does the air around it.
        let above = reach(tv(under + 1), drift_least, drift_most).0;
        let below = reach(tv(under), drift_least, drift_most).1;
        let (v0, v1) = (self.vtmp[under], self.vtmp[under + 1]);
        let coldest = ctok(v0.min(v1));
        let mut lower = ((above - v0.max(v1)) / coldest).min(0.0);
        let mut upper = ((below - v0.min(v1)) / coldest).max(0.0);

        let (mut run, mut solid, mut solid_is_deep) = (0.0_f64, 0.0_f64, false);
        let (mut widest_least, mut widest_most) = (drift_least, drift_most);
        if !(drift_least > -DRIFT_MAX as f32 && drift_most < DRIFT_MAX as f32) {
            return None;
        }
        // Set above the table, or where the drift outgrows it (over 10 hPa): from there on the parcel is only known
        // to be no warmer than it was, but for the error of each lift.
        let mut beyond = false;
        let mut most = below;
        let (mut cape_least, mut cape_most) = (0.0_f64, 0.0_f64);
        let (mut negative, mut negative_least) = (0.0_f64, 0.0_f64);
        let mut last = None;
        let mut below_is_solid = false;
        for i in under + 1..n {
            let c = self.cell[i].0 as usize;
            let (mut least, mut slope) = (f64::NEG_INFINITY, 0.0);
            if !beyond && c < NPW {
                drift_least += row.least[c];
                drift_most += row.most[c];
                beyond = !(drift_least > -DRIFT_MAX as f32 && drift_most < DRIFT_MAX as f32);
            } else {
                beyond = true;
            }
            if beyond {
                most += ONE_LIFT;
            } else {
                widest_least = widest_least.min(drift_least);
                widest_most = widest_most.max(drift_most);
                let value = tv(i);
                slope = value.1 as f64 * TH_STEPS;
                (least, most) = reach(value, drift_least, drift_most);
            }
            let env = self.vtmp[i];
            let kelvin = ctok(env);
            let (lower1, upper1) = ((least - env) / kelvin, (most - env) / kelvin);
            let weight = G / 2.0 * (self.hght[i] - self.hght[i - 1]);
            let (area_least, area_most) = (weight * (lower + lower1), weight * (upper + upper1));
            if area_most >= 0.0 {
                cape_most += area_most;
                negative_least = negative;
                last = Some(i);
            }
            negative += area_least.min(0.0);
            // A run of layers with both ends surely buoyant belongs to one buoyant layer of the reference, once its
            // search for the LFC, a look every 5 hPa from the foot of some layer at or under the run, must find a
            // place in the run: somewhere in it the parcel has to stay the warmer between the levels as well (the
            // adiabat's bend against the straight line of the air, the search's own lift, the drift between the two).
            let dlnp = self.lnp[i - 1] - self.lnp[i];
            let clear = BEND * dlnp * dlnp + ONE_LIFT + DRIFT_SPAN * (1.0 + slope);
            let is_solid = least - env > clear;
            if lower > 0.0 && lower1 > 0.0 {
                run += area_least;
                solid = if below_is_solid && is_solid { solid + (self.pres[i - 1] - self.pres[i]) } else { 0.0 };
                solid_is_deep |= solid > 5.01;
                if solid_is_deep {
                    cape_least = cape_least.max(run);
                }
            } else {
                run = 0.0;
                solid = 0.0;
                solid_is_deep = false;
            }
            below_is_solid = is_solid;
            (lower, upper) = (lower1, upper1);
        }
        if widest_most - widest_least > DRIFT_SPAN as f32 {
            cape_least = 0.0;
        }
        Some(Moist {
            cape_least: cape_least - ROUNDING,
            cape_most: cape_most + ROUNDING,
            negative_least: negative_least - ROUNDING,
            last,
        })
    }

    /// How far (C) the virtual potential temperature of layer `i` can lie over the straight line in ln p between its
    /// levels. With temperature and dewpoint straight in x = ln p, the potential temperature T fac(x) bends upward
    /// between the levels by at most -(T fac)'' dx^2 / 8 <= ROCP fac dT dx / 4 where the air cools upward (and not at
    /// all where it does not); the vapour adds its own curvature, `5e-4 dTd^2 w / 8` of itself at most, and the
    /// product of the two slopes. The constants are generous, and the test samples layers of all kinds from `HIGHEST`
    /// down and up to `MOISTEST`. Infinite (nothing is known) outside: over 40 hPa the saturation formula's factor of
    /// 7500 / p takes over, and near the boiling point the mixing ratio has no bound.
    fn bulge_of(&self, i: usize) -> f64 {
        let vapour = |w: f64| (0.0..=MOISTEST).contains(&w);
        if self.pres[i + 1] < HIGHEST || !vapour(self.mixr[i]) || !vapour(self.mixr[i + 1]) {
            return f64::INFINITY;
        }
        let dx = self.lnp[i] - self.lnp[i + 1];
        let fac = self.fac[i + 1];
        let cooling = (self.tmpc[i] - self.tmpc[i + 1]).max(0.0);
        let dtd = self.dwpc[i] - self.dwpc[i + 1];
        let w = 0.001 * self.mixr[i].max(self.mixr[i + 1]).max(0.0);
        let dw = 0.001 * (self.mixr[i] - self.mixr[i + 1]).abs();
        let dpot = (ctok(self.tmpc[i]) * self.fac[i] - ctok(self.tmpc[i + 1]) * fac).abs();
        1.0e-6 + (1.0 + w) * (ROCP / 4.0) * fac * cooling * dx + 0.05 * w * (dtd * dtd + dx * dx) + 0.2 * dpot * dw
    }

    /// The least the dry ascent's negative area can be, for a parcel of virtual potential temperature `tv` (C) or
    /// warmer, from level `base` to `end` hPa.
    ///
    /// The reference adds `min(0, area)` of steps of 1 hPa. With `a` the parcel's shortfall over its own temperature,
    /// no smaller than over the air's, and `A` the same with the line over the air's levels plus the largest bulge, a
    /// step is no lower than the trapezoid of `max(A, 0)`, a chain of straight pieces, and the trapezoids of a chain
    /// miss its integral by no more than an eighth of the step squared for each unit its slope changes by.
    fn dry_least(&self, base: usize, end: f64, tv: f64) -> f64 {
        let n = self.pres.len();
        let (mut area, mut slopes, mut bulge) = (0.0_f64, 0.0_f64, 0.0_f64);
        let mut last = base;
        while last + 1 < n && self.pres[last] >= end {
            bulge = bulge.max(self.bulge[last]);
            last += 1;
        }
        if bulge == f64::INFINITY || self.pres[last] < HIGHEST {
            return f64::NEG_INFINITY;
        }
        let over = bulge - tv;
        for j in base..last {
            let (a0, mut a1) = (self.vpot[j] + over, self.vpot[j + 1] + over);
            if a0 <= 0.0 && a1 <= 0.0 {
                continue;
            }
            let mut dz = self.hght[j + 1] - self.hght[j];
            slopes += (a1 - a0).abs() / dz;
            if self.pres[j + 1] < end {
                // Only as far as the ascent goes: the part of the layer under `end`, a little more than less.
                let part = ((self.lnp[j] - end.ln()) / (self.lnp[j] - self.lnp[j + 1]) + 1.0e-9).min(1.0);
                a1 = a0 + (a1 - a0) * part;
                dz *= part;
            }
            area += if a0 >= 0.0 && a1 >= 0.0 {
                0.5 * (a0 + a1) * dz
            } else {
                let most = a0.max(a1).max(0.0);
                0.5 * most * most / (a0 - a1).abs().max(1.0e-12) * dz
            };
        }
        let step = self.metres / (self.pres[last] - 1.0).max(1.0);
        -G / ctok(tv) * (area + 3.0 * slopes * step * step / 8.0) - ROUNDING
    }

    /// Whether the parcel of level `k` belongs to the effective layer, as far as bounds can tell.
    pub fn ask(&mut self, k: usize, want: Threshold) -> Answer {
        let n = self.pres.len();
        let (t, td) = (self.tmpc[k], self.dwpc[k]);
        let start = ctok(t) * self.fac[k] - ZEROCNK;
        let t2 = lcltemp(t, td);
        if !(ctok(t2) > 50.0) {
            return Answer::Open;
        }
        // (p / 1000)^ROCP of the LCL, and the level under it.
        let pw = ctok(t2) / ctok(start);
        let mut under = k;
        while under + 1 < n {
            let ahead = 1.0 / self.fac[under + 1] - pw;
            if ahead.abs() < 1.0e-9 {
                return Answer::Open;
            }
            if ahead < 0.0 {
                break;
            }
            under += 1;
        }
        if under + 1 == n {
            return Answer::No;
        }
        let pw = pw.min(1.0 / self.fac[k]);
        let Some(moist) = self.moist(under, pw, start - wobf(start) + wobf(t2)) else {
            return Answer::Open;
        };
        if moist.cape_most < want.cape {
            return Answer::No;
        }
        if moist.cape_least >= want.cape && moist.negative_least > want.cin {
            // p = 1000 pw^3.5 to better than 0.01 hPa.
            // The ascent's last look is no more than 1 hPa over the LCL.
            let lcl = 1000.0 * pw * pw * pw * pw.sqrt();
            let dry = self.dry_least(k, lcl - 1.01, parcel_tv(start, self.mixr[k]));
            if moist.negative_least + dry > want.cin {
                return Answer::Yes(moist.cape_least, moist.cape_most);
            }
        }
        Answer::Open
    }
}

/// The bend of a moist adiabat in ln p (K), an eighth of the largest second derivative of its virtual temperature.
const BEND: f64 = 10.0;
/// What the solver's tolerance can leave a single lift off its adiabat (C of virtual temperature).
const ONE_LIFT: f64 = 0.2;
/// The most the drift may differ between two levels of an ascent for the lower bound to be used.
const DRIFT_SPAN: f64 = 0.1;
/// J/kg, more than the rounding of any sum here.
const ROUNDING: f64 = 1.0e-6;

fn cell_of(pw: f64) -> (u32, f32) {
    let x = (pw - PW0) * PW_STEPS;
    if x >= 0.0 && x < (NPW - 1) as f64 {
        (x as u32, (x - x.floor()) as f32)
    } else {
        (u32::MAX, 0.0)
    }
}

/// The least virtual potential temperature (C) of a parcel of potential temperature `start` (C) on its dry ascent.
/// The reference takes its mixing ratio (g/kg) back and forth through a dewpoint, which returns no less than
/// `MIXR_LOSS` under it.
fn parcel_tv(start: f64, mixr: f64) -> f64 {
    let w = 0.001 * (mixr - MIXR_LOSS).max(0.0);
    ctok(start) * (1.0 + w / EPSILON) / (1.0 + w) - ZEROCNK - 1.0e-6
}
const MIXR_LOSS: f64 = 0.004;
/// Where the bounds of the dry ascent hold: from this pressure (hPa) down, and up to this mixing ratio (g/kg).
const HIGHEST: f64 = 40.0;
const MOISTEST: f64 = 60.0;

// ------------------------------------------------------------------------------------------------ the lift

/// The dry ascent as the reference walks it, 1 hPa at a time from `foot`: where each of its looks finds the air.
struct Dry {
    base: usize,
    foot: f64,
    /// The last step with air to look at; `None` when there is not even a first.
    steps: Option<usize>,
    /// The layers the first look takes height, temperature and dewpoint from (one layer, unless `foot` is a level's
    /// own pressure, which either of its two layers holds).
    first: [usize; 3],
}

impl Ascent {
    /// The reference's `bracket` on the column from level `base` up: the first layer that holds `p`, searched from
    /// where the last search ended. A pressure that is a level's own may be found in either layer, so the order of
    /// the searches is the reference's.
    #[inline]
    fn bracket(&mut self, base: usize, p: f64) -> Option<usize> {
        let n = self.pres.len();
        if n - base < 2 || p.is_nan() || p > self.pres[base] || p < self.pres[n - 1] {
            return None;
        }
        let mut i = self.hint.saturating_sub(1).max(base).min(n - 2);
        if self.pres[i] < p {
            i = base;
        }
        while i + 2 < n && self.pres[i + 1] > p {
            i += 1;
        }
        self.hint = i;
        Some(i)
    }

    /// Where between its levels layer `i` holds the pressure whose logarithm is `lnp`.
    #[inline]
    fn part(&self, i: usize, lnp: f64) -> f64 {
        (lnp - self.lnp[i]) / (self.lnp[i + 1] - self.lnp[i])
    }

    #[inline]
    fn height_at(&mut self, base: usize, p: f64) -> f64 {
        match self.bracket(base, p) {
            Some(i) => between(&self.hght, i, self.part(i, p.ln())),
            None => f64::NAN,
        }
    }

    /// The dry ascent of a parcel from `foot` to its LCL, looked over but not worked out; leaves the search where the
    /// reference's dry ascent leaves it.
    fn dry_steps(&mut self, base: usize, foot: f64, lcl_pres: f64) -> Dry {
        let end = (lcl_pres - 1.0).max(self.pres[self.pres.len() - 1]);
        let mut dry = Dry { base, foot, steps: None, first: [0; 3] };
        if !(foot >= end && foot <= self.pres[base]) {
            return dry;
        }
        for first in dry.first.iter_mut() {
            // In range: `foot` lies between the column's ends.
            *first = self.bracket(base, foot).unwrap_or(base);
        }
        // `foot - steps` is what taking 1 away `steps` times gives: every one of those differences is exact.
        let mut steps = (foot - end) as usize;
        while steps > 0 && foot - (steps as f64) < end {
            steps -= 1;
        }
        while foot - (steps + 1) as f64 >= end {
            steps += 1;
        }
        if steps > 0 {
            let _ = self.bracket(base, foot - steps as f64);
        }
        dry.steps = Some(steps);
        dry
    }

    /// What the reference's dry ascent finds of the air at `p`: its virtual potential temperature and its height, the
    /// height, temperature and dewpoint taken from these layers.
    fn dry_look(&self, p: f64, layers: [usize; 3]) -> (f64, f64) {
        let lnp = p.ln();
        let part = self.part(layers[0], lnp);
        let (part_t, part_td) = if layers[1] == layers[0] && layers[2] == layers[0] {
            (part, part)
        } else {
            (self.part(layers[1], lnp), self.part(layers[2], lnp))
        };
        let env_theta = theta(p, between(&self.tmpc, layers[1], part_t), 1000.0);
        (virtemp(p, env_theta, between(&self.dwpc, layers[2], part_td)), between(&self.hght, layers[0], part))
    }

    /// The pressures of layer `i` where the air is surely colder than virtual potential temperature `tv`: from the
    /// first down to the second.
    fn colder(&self, i: usize, tv: f64) -> (f64, f64) {
        let (below, above) = (self.vpot[i] + self.bulge[i] - tv, self.vpot[i + 1] + self.bulge[i] - tv);
        if below < 0.0 && above < 0.0 {
            return (f64::INFINITY, 0.0);
        }
        if below >= 0.0 && above >= 0.0 {
            return (0.0, f64::INFINITY);
        }
        let crossing = (self.lnp[i] + (self.lnp[i + 1] - self.lnp[i]) * (below / (below - above))).exp();
        if below < 0.0 { (f64::INFINITY, crossing + 1.0e-6) } else { (crossing - 1.0e-6, 0.0) }
    }

    /// The negative area of the dry ascent (J/kg), hPa by hPa, as the reference sums it. A step between two looks
    /// where the parcel, no colder than virtual potential temperature `tv` (C), is surely the warmer adds nothing and
    /// is passed over. Ends early once the sum is under `enough`.
    ///
    /// The parcels of the ground and of whole hPa over it look at the same places, so what a look finds is kept.
    fn dry_area(&mut self, dry: &Dry, theta_parcel: f64, blmr: f64, tv: f64, enough: f64) -> f64 {
        let mut area = 0.0_f64;
        let Some(steps) = dry.steps else { return area };
        let above_ground = self.pres[0] - dry.foot;
        let shared = above_ground < 400.0 && above_ground == above_ground.trunc();
        let first_place = above_ground as usize;
        if shared && self.looks.len() < first_place + steps + 1 {
            self.looks.resize(first_place + steps + 1, (f64::NAN, f64::NAN));
        }
        let mut layer = dry.base;
        let mut colder = self.colder(layer, tv);
        let mut before = (dry.foot, dry.first, false);
        let mut seen: Option<(f64, f64)> = None;
        let look = |ascent: &mut Self, step: usize, p: f64, layers: [usize; 3]| -> (f64, f64) {
            // The first look may take its values from the other layer of a level: it is not shared.
            let place = first_place + step;
            let (tv_env, h) = if shared && step > 0 {
                if ascent.looks[place].0.is_nan() {
                    ascent.looks[place] = ascent.dry_look(p, layers);
                }
                ascent.looks[place]
            } else {
                ascent.dry_look(p, layers)
            };
            let pcl_t = virtemp(p, theta_parcel, temp_at_mixrat(blmr, p));
            ((pcl_t - tv_env) / ctok(tv_env), h)
        };
        for step in 0..=steps {
            let p = dry.foot - step as f64;
            if layer + 2 < self.pres.len() && self.pres[layer + 1] > p {
                while layer + 2 < self.pres.len() && self.pres[layer + 1] > p {
                    layer += 1;
                }
                colder = self.colder(layer, tv);
            }
            let layers = if step == 0 { dry.first } else { [layer; 3] };
            let warm = p <= colder.0 && p >= colder.1;
            if step > 0 && !(warm && before.2) {
                let (tdef0, h0) = match seen {
                    Some(look) => look,
                    None => look(self, step - 1, before.0, before.1),
                };
                let (tdef, h) = look(self, step, p, layers);
                let lyre = G * (tdef0 + tdef) / 2.0 * (h - h0);
                if lyre < 0.0 {
                    area += lyre;
                    if area < enough {
                        break;
                    }
                }
                seen = Some((tdef, h));
            } else {
                seen = None;
            }
            before = (p, layers, warm);
        }
        area
    }

    /// The reference's ascent (`parcelx` without a cap) of the parcel (`pres`, `tmpc`, `dwpc`) through the column
    /// from level `base` up. `None` for a parcel that does not pass the threshold it was lifted for.
    fn lift(&mut self, base: usize, pres: f64, tmpc: f64, dwpc: f64, want: Want) -> Option<Lift> {
        let n = self.pres.len();
        let top = n - 1;
        let nothing = |lcl: f64| if let Want::Passing(_) = want { None } else { Some(Lift::none(lcl)) };
        let (lcl_pres, lcl_temp) = drylift(pres, tmpc, dwpc);
        if !lcl_pres.is_finite() {
            return nothing(f64::NAN);
        }
        let lclpres = lcl_pres.min(self.pres[base]);
        let lclhght = self.height_at(base, lclpres);
        let foot = self.pres[base].min(pres);
        let dry = self.dry_steps(base, foot, lcl_pres);
        let pbot = if foot > lcl_pres { lcl_pres } else { foot };
        if pbot < self.pres[top] || matches!(want, Want::Under(cap) if !(lclhght < cap)) {
            return nothing(lclhght);
        }
        let Some(first) = (base..n).find(|&i| self.pres[i] < pbot) else {
            return nothing(lclhght);
        };
        let lcl_fac = (1000.0 / lcl_pres).powf(ROCP);
        let (thetam, wtm) = thm(lcl_fac, lcl_temp);

        // As far up as the parcel can be buoyant, and one level more, where the reference closes the last layer.
        let pw_start = if foot > lcl_pres { 1.0 / lcl_fac } else { (pbot / 1000.0).powf(ROCP) };
        let bounded = first > base && !matches!(want, Want::Under(_));
        let end = match if bounded { self.moist(first - 1, pw_start, thetam) } else { None } {
            Some(Moist { last: None, .. }) => return nothing(lclhght),
            Some(Moist { cape_most, .. }) if matches!(want, Want::Passing(w) if cape_most < w.cape) => return None,
            Some(Moist { last: Some(last), .. }) => (last + 1).min(top),
            None => top,
        };
        if self.pw.is_empty() {
            self.pw.extend(self.pres.iter().map(|p| (p / 1000.0).powf(ROCP)));
        }

        self.negatives.clear();
        let mut totp = 0.0_f64;
        let mut open: Option<Open> = None;
        let mut best: Option<Done> = None;
        let mut pe1 = pbot;
        let mut h1 = self.height_at(base, pe1);
        let te1 = self.air_at(base, pe1);
        let mut pw1 = (pe1 / 1000.0).powf(ROCP);
        let mut fac1 = (1000.0 / pe1).powf(ROCP);
        let mut tp1 = sat(pe1, pw1, thetam, wtm);
        let mut tdef1 = (virtemp(pe1, tp1, tp1) - te1) / ctok(te1);
        let mut lyre = 0.0_f64;
        let mut lfcpres = f64::NAN;
        let mut lfchght = f64::NAN;
        for i in first..=end {
            let (pe2, h2, te2) = (self.pres[i], self.hght[i], self.vtmp[i]);
            let (m, wm) = thm(fac1, tp1);
            let tp2 = sat(pe2, self.pw[i], m, wm);
            let tdef2 = (virtemp(pe2, tp2, tp2) - te2) / ctok(te2);
            let lyrlast = lyre;
            lyre = G * (tdef1 + tdef2) / 2.0 * (h2 - h1);
            if lyre > 0.0 {
                totp += lyre;
            }
            if lyre < 0.0 {
                self.negatives.push(lyre);
            }
            let (pelast, pwlast, hlast) = (pe1, pw1, h1);
            (pe1, h1, tp1, tdef1) = (pe2, h2, tp2, tdef2);
            (fac1, pw1) = (self.fac[i], self.pw[i]);

            if let Want::Under(cap) = want {
                if hlast <= cap && h2 >= cap {
                    let under = if lyre > 0.0 { totp - lyre } else { totp };
                    let part = self.under_cap(base, (pelast, pwlast), tp1, fac1, cap);
                    return Some(Lift { cape: if part > 0.0 { under + part } else { under }, ..Lift::none(lclhght) });
                }
            }

            let lfc = lyre >= 0.0 && lyrlast <= 0.0;
            let el = lyre <= 0.0 && lyrlast >= 0.0;
            if !(lfc || el) {
                continue;
            }
            let (m, wm) = thm(fac1, tp1);
            let lifted = |p: f64, pw: f64| {
                let wl = sat(p, pw, m, wm);
                virtemp(p, wl, wl)
            };
            if lfc {
                // The first look is made twice where it fails, as the reference makes it.
                let mut found = false;
                let pcl = lifted(pelast, pwlast);
                if self.air_at(base, pelast) < pcl {
                    lfcpres = pelast;
                    found = true;
                } else {
                    let (mut pe3, mut pcl) = (pelast, pcl);
                    while pe3 > 0.0 {
                        if self.air_at(base, pe3) < pcl {
                            lfcpres = pe3;
                            found = true;
                            break;
                        }
                        pe3 -= 5.0;
                        if pe3 < self.pres[top] {
                            // No air to look at from here on.
                            break;
                        }
                        pcl = lifted(pe3, (pe3 / 1000.0).powf(ROCP));
                    }
                }
                if found {
                    lfchght = self.height_at(base, lfcpres);
                }
                if !lfcpres.is_nan() && lfcpres >= lclpres {
                    lfcpres = lclpres;
                    lfchght = lclhght;
                }
                if found && open.is_none() {
                    open = Some(Open { lfcpres, lfchght, totp0: totp - lyre.max(0.0), negatives: self.negatives.len() });
                }
            }
            if el {
                let mut pe3 = pelast;
                let mut pw3 = pwlast;
                let elhght = loop {
                    if pe3 < self.pres[top] {
                        // No air to look at from here on: the reference's search ends under 0 hPa.
                        pe3 = 0.0;
                        break f64::NAN;
                    }
                    if self.air_at(base, pe3) >= lifted(pe3, pw3) {
                        break self.height_at(base, pe3);
                    }
                    pe3 -= 5.0;
                    pw3 = (pe3 / 1000.0).powf(ROCP);
                };
                close(&mut open, &mut best, pe3, elhght, totp);
            }
        }
        if let Want::Under(_) = want {
            // The column ends under the cap: everything it holds.
            return Some(Lift { cape: totp, ..Lift::none(lclhght) });
        }
        close(&mut open, &mut best, self.pres[top], self.hght[top], totp);
        let Some(layer) = best else { return nothing(lclhght) };

        // The CIN: the dry ascent's negative area, then the layers' under the LFC, one after another.
        let negatives = &self.negatives[..layer.negatives];
        let enough = match want {
            Want::Cape => {
                return Some(Lift { cape: layer.cape, cin: f64::NAN, lcl: lclhght, lfc: layer.lfchght, el: layer.elhght })
            }
            Want::Passing(least) => {
                if layer.cape < least.cape || negatives.iter().sum::<f64>() < least.cin - ROUNDING {
                    return None;
                }
                least.cin
            }
            Want::All | Want::Under(_) => f64::NEG_INFINITY,
        };
        let blmr = mixratio(pres, dwpc);
        let theta_parcel = ctok(lcl_temp) * lcl_fac - ZEROCNK;
        let tv = parcel_tv(theta_parcel, blmr);
        let mut cin = self.dry_area(&dry, theta_parcel, blmr, tv, enough);
        for area in &self.negatives[..layer.negatives] {
            cin += area;
        }
        if let Want::Passing(least) = want {
            if !least.holds(layer.cape, cin) {
                return None;
            }
        }
        Some(Lift { cape: layer.cape, cin, lcl: lclhght, lfc: layer.lfchght, el: layer.elhght })
    }

    /// The area (J/kg) of the layer that crosses the cap, from its foot up to the cap: the reference takes the parcel
    /// down from the layer's top to its foot and from there up to the cap. Zero when the cap is on no level.
    fn under_cap(&mut self, base: usize, foot: (f64, f64), tp: f64, fac: f64, cap: f64) -> f64 {
        let (pe3, pw3) = foot;
        let h3 = self.height_at(base, pe3);
        let te3 = self.air_at(base, pe3);
        let (m, wm) = thm(fac, tp);
        let tp3 = sat(pe3, pw3, m, wm);
        let Some(i) = (base..self.pres.len() - 1).find(|&i| cap >= self.hght[i] && cap <= self.hght[i + 1]) else {
            return 0.0;
        };
        let part = (cap - self.hght[i]) / (self.hght[i + 1] - self.hght[i]);
        let pe4 = between(&self.lnp, i, part).exp();
        let te4 = self.air_at(base, pe4);
        let (m, wm) = thm((1000.0 / pe3).powf(ROCP), tp3);
        let tp4 = sat(pe4, (pe4 / 1000.0).powf(ROCP), m, wm);
        let tdef3 = (virtemp(pe3, tp3, tp3) - te3) / ctok(te3);
        let tdef4 = (virtemp(pe4, tp4, tp4) - te4) / ctok(te4);
        G * (tdef3 + tdef4) / 2.0 * (cap - h3)
    }

    /// The air's virtual temperature at `p`, NaN outside the column.
    #[inline]
    fn air_at(&mut self, base: usize, p: f64) -> f64 {
        match self.bracket(base, p) {
            Some(i) => between(&self.vtmp, i, self.part(i, p.ln())),
            None => f64::NAN,
        }
    }

    /// The parcel of level `k` through the levels from `k` up, when it passes the threshold: (CAPE, EL height).
    pub fn lift_level(&mut self, k: usize, want: Threshold) -> Option<(f64, f64)> {
        self.hint = 0;
        let lift = self.lift(k, self.pres[k], self.tmpc[k], self.dwpc[k], Want::Passing(want))?;
        Some((lift.cape, lift.el))
    }

    /// The same for a parcel that is known to pass.
    pub fn lift_known(&mut self, k: usize) -> Option<(f64, f64)> {
        self.hint = 0;
        let lift = self.lift(k, self.pres[k], self.tmpc[k], self.dwpc[k], Want::Cape)?;
        Some((lift.cape, lift.el))
    }

    /// The parcel (`pres`, `tmpc`, `dwpc`) through the whole column.
    pub fn lift_parcel(&mut self, pres: f64, tmpc: f64, dwpc: f64) -> Lift {
        self.lift(0, pres, tmpc, dwpc, Want::All).unwrap_or(Lift::none(f64::NAN))
    }

    /// The parcel's positive area (J/kg) from its LCL up to `cap` m.
    pub fn cape_under(&mut self, pres: f64, tmpc: f64, dwpc: f64, cap: f64) -> f64 {
        self.lift(0, pres, tmpc, dwpc, Want::Under(cap)).map_or(0.0, |lift| lift.cape)
    }

    /// The reference's `most_unstable_level` and the parcel there: (pressure, temperature, dewpoint) of the hPa of
    /// the lowest `depth` whose parcel, lifted and brought moist to 1000 hPa, is warmest. Every look is taken first
    /// in short numbers, with the powers and logarithms of a table, and the reference's own arithmetic decides between
    /// the ones that come within `ROUGH` of the warmest.
    pub fn most_unstable(&mut self, depth: f64) -> (f64, f64, f64) {
        let foot = self.pres[0];
        let end = (foot - depth).max(self.pres[self.pres.len() - 1]);
        let steps = if foot >= end { (foot - end) as usize } else { 0 };
        let steps = steps + usize::from(foot - (steps + 1) as f64 >= end) - usize::from(foot - (steps as f64) < end);
        let table = whole_pressures();
        let whole = (foot + 0.5) as usize;
        let mut rough = std::mem::take(&mut self.rough);
        rough.clear();
        rough.resize(steps + 1, f32::INFINITY);
        // Where the table and the series hold: elsewhere every look stays a candidate.
        let covered = whole < table.len() && whole > steps + 170;
        let mut from = 0;
        for layer in 0..self.pres.len() - 1 {
            // The looks of this layer: down to its upper level's pressure, that one included.
            let mut to = from;
            if layer + 2 == self.pres.len() {
                to = steps + 1;
            } else {
                while to <= steps && foot - to as f64 >= self.pres[layer + 1] {
                    to += 1;
                }
            }
            if covered && to > from {
                let line = |field: &[f64]| {
                    let slope = (field[layer + 1] - field[layer]) / (self.lnp[layer + 1] - self.lnp[layer]);
                    (field[layer], slope)
                };
                let (t0, dt) = line(&self.tmpc);
                let (td0, dtd) = line(&self.dwpc);
                let (lnp0, over) = (self.lnp[layer], foot - whole as f64);
                let places = &table[whole + 1 - to..whole + 1 - from];
                for (value, &(inverse, lnw, facw)) in rough[from..to].iter_mut().zip(places.iter().rev()) {
                    let d = over * inverse;
                    let x = lnw + d * (1.0 - d * (0.5 - d * (1.0 / 3.0 - d * 0.25))) - lnp0;
                    let fac = facw * power_near_one(d);
                    let (t, td) = (t0 + dt * x, td0 + dtd * x);
                    *value = wet_bulb_potential((ctok(t) * fac - ZEROCNK) as f32, t as f32, td as f32);
                }
            }
            from = to;
            if from > steps {
                break;
            }
        }
        let most = rough.iter().copied().filter(|v| v.is_finite()).fold(f32::NEG_INFINITY, f32::max);
        let mut best = (foot, f64::NEG_INFINITY);
        let mut layer = 0;
        for (step, &value) in rough.iter().enumerate() {
            if value < most - ROUGH {
                continue;
            }
            let p = foot - step as f64;
            while layer + 2 < self.pres.len() && self.pres[layer + 1] > p {
                layer += 1;
            }
            let part = self.part(layer, p.ln());
            let (p2, t2) = drylift(p, between(&self.tmpc, layer, part), between(&self.dwpc, layer, part));
            let value = thm((1000.0 / p2).powf(ROCP), t2).0;
            if value > best.1 {
                best = (p, value);
            }
        }
        self.rough = rough;
        // The search is left where the reference leaves it, for the parcel's own temperature and dewpoint.
        self.hint = 0;
        let _ = self.bracket(0, foot - steps as f64);
        let p = best.0;
        let lnp = p.ln();
        // At a level's own pressure the two searches may end in different layers, whose values differ in the last bit:
        // the reference lifts (T of the first, Td of the second) and takes the mixing ratio from Td of the first.
        let mut at = || match self.bracket(0, p) {
            Some(i) => {
                let part = self.part(i, lnp);
                (between(&self.tmpc, i, part), between(&self.dwpc, i, part))
            }
            None => (f64::NAN, f64::NAN),
        };
        let (first, second) = (at(), at());
        self.unstable_dewpoint = first.1.min(second.0);
        (p, first.0, second.1)
    }
}

#[inline]
fn between(field: &[f64], i: usize, part: f64) -> f64 {
    let (f0, f1) = (field[i], field[i + 1]);
    f0 + (f1 - f0) * part
}

/// (1 / p, ln p, (1000 / p)^ROCP) of every whole hPa to 2001.
fn whole_pressures() -> &'static [(f64, f64, f64)] {
    static TABLE: OnceLock<Vec<(f64, f64, f64)>> = OnceLock::new();
    TABLE.get_or_init(|| (0..2002).map(|p| p as f64).map(|p| (1.0 / p, p.ln(), (1000.0 / p).powf(ROCP))).collect())
}

/// (1 + d)^-ROCP for |d| under 0.003, to 1e-11.
#[inline]
fn power_near_one(d: f64) -> f64 {
    const A: f64 = -ROCP;
    const B: f64 = A * (A - 1.0) / 2.0;
    const C: f64 = B * (A - 2.0) / 3.0;
    const D: f64 = C * (A - 3.0) / 4.0;
    1.0 + d * (A + d * (B + d * (C + d * D)))
}

/// How far the short arithmetic of [`wet_bulb_potential`] may be off, twice over (C).
const ROUGH: f32 = 2.0e-3;

/// The temperature (C) of a parcel of potential temperature `start` (C), temperature `t` and dewpoint `td`, lifted to
/// its LCL and brought moist to 1000 hPa: `start - wobf(start) + wobf(lcltemp(t, td))`, in short numbers and without a
/// branch, so that several are worked out at once.
#[inline]
fn wet_bulb_potential(start: f32, t: f32, td: f32) -> f32 {
    #[inline]
    fn wobf(t: f32) -> f32 {
        let t = t - 20.0;
        let cold = 1.0
            + t * (-8.841_660_5e-3 + t * (1.471_414_3e-4 + t * (-9.671_989e-7 + t * (-3.260_721_7e-8 + t * -3.859_807_3e-10))));
        let warm = t * (4.961_892_2e-7 + t * (-6.105_936_5e-9 + t * (3.940_155e-11 + t * (-1.258_812_9e-13 + t * 1.668_828e-16))));
        let warm = 1.0 + t * (3.618_298_9e-3 + t * (-1.360_327_3e-5 + warm));
        let (pol, top, rest) = if t <= 0.0 { (cold, 15.13, 0.0) } else { (warm, 29.93, 0.96 * t - 14.8) };
        let pol = pol * pol;
        top / (pol * pol) + rest
    }
    let s = t - td;
    let t2 = t - s * (1.2185 + 0.001278 * t + s * (-0.00219 + 1.173e-5 * s - 0.0000052 * t));
    start - wobf(start) + wobf(t2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::met::thermo::sharppy::satlift;
    use rayon::prelude::*;

    fn pressure(cell: usize, part: f64) -> f64 {
        1000.0 * (PW0 + (cell as f64 + part) / PW_STEPS).powf(1.0 / ROCP)
    }

    /// The largest of a value over every cell of the table and `PARTS` squared places in each.
    const PARTS: usize = 7;
    fn largest(value: impl Fn(usize, f64, usize, f64) -> f64 + Sync) -> f64 {
        let part = |i: usize| (i as f64 + 0.43) / PARTS as f64;
        let row_most = |row: usize| {
            let mut most = f64::NEG_INFINITY;
            for cell in 0..NPW - 1 {
                for a in 0..PARTS {
                    for b in 0..PARTS {
                        most = most.max(value(cell, part(a), row, part(b)));
                    }
                }
            }
            most
        };
        (0..NTH - 1).into_par_iter().map(row_most).reduce(|| f64::NEG_INFINITY, f64::max)
    }

    #[test]
    fn residual_of_the_solver_lies_within_its_cell() {
        let over = largest(|cell, x, row, y| {
            let (p, thetam) = (pressure(cell, x), TH0 + (row as f64 + y) / TH_STEPS);
            let r = thm((1000.0 / p).powf(ROCP), satlift(p, thetam, 0.1)).0 - thetam;
            let bounds = adiabat(row);
            (r - bounds.most[cell] as f64).max(bounds.least[cell] as f64 - r)
        });
        println!("largest residual over its cell's bounds {over:.6} C (allowed 0, padding {RESIDUAL_PAD})");
        assert!(over < -RESIDUAL_PAD / 4.0, "{over}");
    }

    #[test]
    fn table_and_slope_give_the_adiabat() {
        // Per drift: the largest distance between the adiabat and its place in the table, and from one row's slope.
        for (drift, name) in [(0.0, "none"), (0.05, "0.05"), (-0.05, "-0.05"), (0.24, "0.24"), (-0.24, "-0.24")] {
            for (low, high, area) in [(0, NPW, "all"), (56, NPW, "17 hPa and more")] {
                let off = largest(|cell, x, row, y| {
                    if cell < low || cell >= high {
                        return 0.0;
                    }
                    let (a, b) = (adiabat(row), adiabat(row + 1));
                    let along = |tv: &[f32; NPW]| tv[cell] + x as f32 * (tv[cell + 1] - tv[cell]);
                    let (a, b) = (along(&a.tv), along(&b.tv));
                    let table = (a + (y as f32 + (drift * TH_STEPS) as f32) * (b - a)) as f64;
                    (table - tv_on_adiabat(pressure(cell, x), TH0 + (row as f64 + y) / TH_STEPS + drift)).abs()
                });
                println!("drift {name} C, {area}: largest distance {off:.5} C, allowed {:.5}", EPS + EPS_DRIFT * drift.abs());
                assert!(off < (EPS + EPS_DRIFT * drift.abs()) / 1.5, "{off}");
            }
        }
    }

    #[test]
    fn adiabats_rise_with_thetam_and_fall_with_pressure_and_bend_little() {
        let mut slope = (f32::INFINITY, f32::NEG_INFINITY);
        for row in 0..NTH - 1 {
            let (a, b) = (adiabat(row), adiabat(row + 1));
            for c in 0..NPW {
                slope = (slope.0.min(b.tv[c] - a.tv[c]), slope.1.max(b.tv[c] - a.tv[c]));
                assert!(c == 0 || a.tv[c] > a.tv[c - 1], "row {row} cell {c}");
            }
        }
        println!("Tv per C of thetam {} to {}", slope.0 as f64 * TH_STEPS, slope.1 as f64 * TH_STEPS);
        assert!(slope.0 > 0.0);
        let bend = largest(|cell, x, row, y| {
            if x > 0.2 || y > 0.2 {
                return 0.0;
            }
            let (lnp, thetam, h) = (pressure(cell, x).ln(), TH0 + (row as f64 + y) / TH_STEPS, 0.01);
            let tv = |lnp: f64| tv_on_adiabat(lnp.exp(), thetam);
            (tv(lnp + h) - 2.0 * tv(lnp) + tv(lnp - h)).abs() / (h * h) / 8.0
        });
        println!("largest bend {bend:.3} K, allowed {BEND}");
        assert!(bend < BEND / 1.2, "{bend}");
        let search = largest(|cell, x, row, y| {
            let (p, thetam) = (pressure(cell, x), TH0 + (row as f64 + y) / TH_STEPS);
            let t = satlift(p, thetam, 0.1);
            (virtemp(p, t, t) - tv_on_adiabat(p, thetam)).abs()
        });
        println!("largest error of one lift {search:.4} C, allowed {ONE_LIFT}");
        assert!(search < ONE_LIFT / 1.5, "{search}");
    }

    #[test]
    fn mixing_ratio_through_a_dewpoint_loses_little() {
        let mut lost = f64::NEG_INFINITY;
        for i in 0..4000 {
            let w = 1.0e-7 * (i as f64 / 4000.0 * 20.0).exp();
            for j in 0..2000 {
                let p = 20.0 + 0.55 * j as f64;
                lost = lost.max(w - mixratio(p, temp_at_mixrat(w, p)));
            }
        }
        println!("largest loss {lost:.5} g/kg, allowed {MIXR_LOSS}");
        assert!(lost < MIXR_LOSS / 1.3, "{lost}");
    }

    #[test]
    fn short_arithmetic_finds_the_same_potential() {
        let mut off = 0.0_f64;
        for i in 0..160 {
            let t = -60.0 + 0.7 * i as f64;
            for j in 0..90 {
                let td = t - 0.61 * j as f64;
                for k in 0..120 {
                    let start = ctok(t) * (1000.0 / (560.0 + 4.7 * k as f64)).powf(ROCP) - ZEROCNK;
                    let long = start - wobf(start) + wobf(lcltemp(t, td));
                    off = off.max((wet_bulb_potential(start as f32, t as f32, td as f32) as f64 - long).abs());
                }
            }
        }
        println!("largest error of the short arithmetic {off:.6} C, allowed {:.6}", ROUGH / 2.0);
        assert!(off < ROUGH as f64 / 4.0, "{off}");
    }

    #[test]
    fn air_between_levels_stays_under_line_and_bulge() {
        // Layers of 0.2 to 120 hPa from 1050 to 80 hPa, any lapse rate, dry to saturated.
        let mut seed = 7_u64;
        let mut roll = |low: f64, high: f64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            low + (high - low) * ((seed >> 11) as f64 / (1u64 << 53) as f64)
        };
        let (mut worst, mut tried) = (f64::NEG_INFINITY, 0);
        let mut ascent = Ascent::default();
        for _ in 0..400_000 {
            let p0 = roll(40.0, 1050.0);
            let p1 = p0 - (roll(0.0, 1.0).powi(3) * 120.0 + 0.2).min(p0 * 0.3);
            let t0 = roll(-70.0, 45.0);
            let dz = 29.3 * ctok(t0) * (p0 / p1).ln();
            let t1 = t0 - roll(-30.0, 15.0) * dz / 1000.0;
            let (td0, td1) = (t0 - roll(0.0, 40.0).max(roll(-30.0, 10.0)), t1 - roll(0.0, 40.0).min(roll(0.0, 40.0)));
            ascent.clear();
            ascent.push(p0, 0.0, t0, td0.min(t0));
            ascent.push(p1, dz.max(1.5), t1, td1);
            if !ascent.prepare(0.0, 0.0) || ascent.bulge[0].is_infinite() {
                continue;
            }
            tried += 1;
            for i in 1..12 {
                let part = i as f64 / 12.0;
                let p = (ascent.lnp[0] + (ascent.lnp[1] - ascent.lnp[0]) * part).exp();
                let seen = ascent.dry_look(p, [0; 3]).0;
                let line = between(&ascent.vpot, 0, part);
                worst = worst.max(seen - line - ascent.bulge[0]);
            }
        }
        println!("air over the line and its bulge {worst:.6} C, allowed 0, {tried} layers");
        assert!(worst < 0.0 && tried > 200_000, "{worst}");
    }
}

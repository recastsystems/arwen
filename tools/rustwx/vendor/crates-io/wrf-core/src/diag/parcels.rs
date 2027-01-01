//! Every parcel product of a frame from one pass over its columns: CAPE, CIN, LCL, LFC and EL of the surface, the
//! mixed-layer and the most unstable parcel, the mixed-layer CAPE under 3 km, the most unstable parcel's mixing ratio
//! and the effective layer. The column, its virtual temperature, logarithms and powers are worked out once and every
//! parcel is lifted through them.
//!
//! The results go into the frame's cache under the keys the diagnostics read (`diag::cape`). A caller that knows which
//! diagnostics it wants asks for them together with [`prepare_parcels`]; a diagnostic that finds its stack missing asks
//! for that one alone, and gets the same numbers.

use rayon::prelude::*;

use crate::compute::ComputeOpts;
use crate::diag::cape::{
    cape_cache_key, cape_under_cache_key, effective_layer_cache_key, find_effective_inflow_layer, mixing_ratio_cache_key,
    CAPE_STACK_FIELDS, EFFECTIVE_LAYER, EFFECTIVE_LAYER_STACK_FIELDS,
};
use crate::error::WrfResult;
use crate::file::WrfFile;
use crate::shared_fields::on_makers;
use crate::met::composite::dewpoint_from_q;
use crate::met::effective_scan::Scan;
use crate::met::thermo::{self, ZEROCNK};

/// The parcels a diagnostic reads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Parcels {
    pub surface: bool,
    pub mixed: bool,
    pub mixed_under_3km: bool,
    pub unstable: bool,
    pub effective: bool,
}

impl Parcels {
    const NONE: Parcels =
        Parcels { surface: false, mixed: false, mixed_under_3km: false, unstable: false, effective: false };

    fn or(self, other: Parcels) -> Parcels {
        Parcels {
            surface: self.surface | other.surface,
            mixed: self.mixed | other.mixed,
            mixed_under_3km: self.mixed_under_3km | other.mixed_under_3km,
            unstable: self.unstable | other.unstable,
            effective: self.effective | other.effective,
        }
    }

    fn names(self) -> String {
        let Parcels { surface, mixed, mixed_under_3km, unstable, effective } = self;
        [(surface, "sb"), (mixed, "ml"), (mixed_under_3km, "ml-3km"), (unstable, "mu"), (effective, "effective")]
            .iter()
            .filter_map(|(wanted, name)| wanted.then_some(*name))
            .collect::<Vec<_>>()
            .join("+")
    }

    /// What a diagnostic reads with default options; nothing for one that reads no parcel.
    fn of(name: &str) -> Parcels {
        const SURFACE: Parcels = Parcels { surface: true, ..Parcels::NONE };
        const MIXED: Parcels = Parcels { mixed: true, ..Parcels::NONE };
        const UNSTABLE: Parcels = Parcels { unstable: true, ..Parcels::NONE };
        const EFFECTIVE: Parcels = Parcels { effective: true, ..Parcels::NONE };
        match name {
            "sbcape" | "sbcin" | "lcl" | "lfc" | "el" | "cape" | "cin" | "stp" | "stp_fixed" | "ehi" | "bri" => SURFACE,
            "mlcape" | "mlcin" | "cape2d" => MIXED,
            "mucape" | "mucin" | "ship" => UNSTABLE,
            "effective_inflow" | "effective_cape" | "effective_srh" | "ebwd" | "ecape_scp" => EFFECTIVE,
            "stp_effective" => Parcels { mixed: true, effective: true, ..Parcels::NONE },
            "scp" => Parcels { unstable: true, effective: true, ..Parcels::NONE },
            "tehi" | "tts" => Parcels { surface: true, mixed: true, mixed_under_3km: true, ..Parcels::NONE },
            "vtp_mod" => Parcels { mixed: true, mixed_under_3km: true, effective: true, ..Parcels::NONE },
            _ => Parcels::NONE,
        }
    }
}

/// Works out, in one pass, every parcel the named diagnostics read. Nothing depends on it but the time they take.
pub fn prepare_parcels(f: &WrfFile, t: usize, opts: &ComputeOpts, names: &[&str]) -> WrfResult<()> {
    let want = names
        .iter()
        .filter_map(|name| crate::variables::get_var_def(name))
        .fold(Parcels::NONE, |want, def| want.or(Parcels::of(def.name)));
    f.prepare_cache_for_time(t);
    work_out(f, t, opts.lake_interp, want)
}

/// Columns a thread takes at a time.
const CHUNK: usize = 128;

/// Works out the wanted parcels that are not in the cache.
pub(crate) fn work_out(f: &WrfFile, t: usize, lake_interp: Option<f64>, want: Parcels) -> WrfResult<()> {
    let missing = |key: &str| f.cached_field(key).is_none();
    let cape_key = |parcel: &str| cape_cache_key(parcel, None, lake_interp);
    let under_key = cape_under_cache_key("ml", UNDER_M, lake_interp);
    let mixing_key = mixing_ratio_cache_key(lake_interp);
    let effective_key = effective_layer_cache_key(t, lake_interp);
    let still = |want: Parcels| Parcels {
        surface: want.surface && missing(&cape_key("sb")),
        mixed: want.mixed && missing(&cape_key("ml")),
        mixed_under_3km: want.mixed_under_3km && missing(&under_key),
        unstable: want.unstable && (missing(&cape_key("mu")) || missing(&mixing_key)),
        effective: want.effective && missing(&effective_key),
    };
    let want = still(want);
    if want == Parcels::NONE {
        return Ok(());
    }

    let pres = f.full_pressure(t)?;
    let tc = f.temperature_c(t)?;
    let qv = f.qvapor(t)?;
    let h_agl = f.height_agl(t)?;
    let psfc = f.ground_pressure(t)?;
    let opts = ComputeOpts { lake_interp, ..ComputeOpts::default() };
    let t2 = f.t2_for_opts(t, &opts)?;
    let q2 = f.q2_for_opts(t, &opts)?;
    let (nz, nxy) = (f.nz, f.nx * f.ny);

    // One pass at a time: who comes while another is made finds in the cache what that one was asked for too. The turn
    // is held over nothing that takes up other work of the pool, so nobody waits for it on the stack of its holder.
    let _turn = f.parcel_turn();
    let want = still(want);
    if want == Parcels::NONE {
        return Ok(());
    }
    let _timed = crate::timings::on().then(|| crate::timings::span("calc", &format!("parcels {}", want.names())));
    let made = on_makers(|| lift_all(want, [&*pres, &*tc, &*qv, &*h_agl], [&*psfc, &*t2, &*q2], nz, nxy))?;
    let keys = [cape_key("sb"), cape_key("ml"), cape_key("mu"), mixing_key, under_key, effective_key];
    for (key, stack) in keys.into_iter().zip(made) {
        if !stack.is_empty() {
            f.store_cached_field(key, stack);
        }
    }
    Ok(())
}

/// The wanted stacks, the others empty: the surface, mixed and most unstable parcels' planes, the most unstable mixing
/// ratio, the mixed parcel's CAPE under 3 km and the effective layer.
fn lift_all(
    want: Parcels,
    [pres, tc, qv, h_agl]: [&[f64]; 4],
    [psfc, t2, q2]: [&[f64]; 3],
    nz: usize,
    nxy: usize,
) -> [Vec<f64>; 6] {
    // The planes of a stack lie one after another; the effective layer's six values lie cell by cell.
    let stack = |wanted: bool, fields: usize| vec![0.0_f64; if wanted { fields * nxy } else { 0 }];
    let mut surface = stack(want.surface, CAPE_STACK_FIELDS);
    let mut mixed = stack(want.mixed, CAPE_STACK_FIELDS);
    let mut unstable = stack(want.unstable, CAPE_STACK_FIELDS);
    let mut mixing = stack(want.unstable, 1);
    let mut under = stack(want.mixed_under_3km, 1);
    let mut effective = stack(want.effective, EFFECTIVE_LAYER_STACK_FIELDS);

    /// The cells of one chunk in every plane that is made.
    #[derive(Default)]
    struct Cells<'a> {
        surface: Vec<&'a mut [f64]>,
        mixed: Vec<&'a mut [f64]>,
        unstable: Vec<&'a mut [f64]>,
        mixing: Vec<&'a mut [f64]>,
        under: Vec<&'a mut [f64]>,
        effective: Vec<&'a mut [f64]>,
    }
    let mut chunks: Vec<Cells> = (0..nxy.div_ceil(CHUNK)).map(|_| Cells::default()).collect();
    macro_rules! deal {
        ($plane:ident, $cells:expr) => {
            for plane in $plane.chunks_mut($cells * nxy.max(1)) {
                for (chunk, cells) in chunks.iter_mut().zip(plane.chunks_mut($cells * CHUNK)) {
                    chunk.$plane.push(cells);
                }
            }
        };
    }
    deal!(surface, 1);
    deal!(mixed, 1);
    deal!(unstable, 1);
    deal!(mixing, 1);
    deal!(under, 1);
    deal!(effective, EFFECTIVE_LAYER_STACK_FIELDS);

    chunks.into_par_iter().enumerate().for_each_init(
        || (Scan::default(), Levels::default()),
        |(scan, levels), (chunk, mut cells)| {
            for cell in 0..CHUNK.min(nxy - chunk * CHUNK) {
                let ij = chunk * CHUNK + cell;
                levels.read(pres, tc, qv, h_agl, (psfc[ij], t2[ij], q2[ij]), nz, nxy, ij);
                let plain = levels.into_scan(scan);
                let put = |planes: &mut Vec<&mut [f64]>, values: (f64, f64, f64, f64, f64)| {
                    let (cape, cin, lcl, lfc, el) = values;
                    for (plane, value) in planes.iter_mut().zip([cape, cin, lcl, lfc, el]) {
                        plane[cell] = value;
                    }
                };
                if want.surface {
                    let lift = if plain { thermo::lift_prepared(&mut scan.ascent, "sb", 100.0, 300.0).0 } else { levels.lift("sb") };
                    put(&mut cells.surface, lift);
                }
                let mut mixed_parcel = None;
                if want.mixed {
                    let lift = if plain {
                        let (lift, parcel) = thermo::lift_prepared(&mut scan.ascent, "ml", 100.0, 300.0);
                        mixed_parcel = parcel;
                        lift
                    } else {
                        levels.lift("ml")
                    };
                    put(&mut cells.mixed, lift);
                }
                if want.mixed_under_3km {
                    cells.under[0][cell] = if plain {
                        let parcel = mixed_parcel.or_else(|| thermo::parcel_of(&mut scan.ascent, "ml", 100.0, 300.0));
                        thermo::lift_under(&mut scan.ascent, parcel, UNDER_M)
                    } else {
                        levels.lift_under("ml", UNDER_M)
                    };
                }
                if want.unstable {
                    let (lift, mixing_ratio) = if plain {
                        thermo::lift_most_unstable(&mut scan.ascent)
                    } else {
                        levels.lift_most_unstable()
                    };
                    put(&mut cells.unstable, lift);
                    cells.mixing[0][cell] = mixing_ratio;
                }
                if want.effective {
                    let values = &mut cells.effective[0][cell * EFFECTIVE_LAYER_STACK_FIELDS..][..EFFECTIVE_LAYER_STACK_FIELDS];
                    values.fill(f64::NAN);
                    let layer = if plain {
                        scan.run(EFFECTIVE_LAYER, nz).map(|run| {
                            (run.base, scan.ascent.hght[run.base], scan.ascent.hght[run.top], run.mu_cape, run.mu_el)
                        })
                    } else {
                        levels.effective(scan)
                    };
                    if let Some((base, base_h, top_h, mu_cape, mu_el)) = layer {
                        values[..4].copy_from_slice(&[base as f64, base_h, top_h, mu_cape]);
                        values[4] = 0.0;
                        if mu_el.is_finite() {
                            values[4..].copy_from_slice(&[1.0, mu_el]);
                        }
                    }
                }
            }
        },
    );

    [surface, mixed, unstable, mixing, under, effective]
}

/// The cap of the low-level mixed-layer CAPE (m above ground).
pub(crate) const UNDER_M: f64 = 3000.0;

/// One column as the file has it (hPa, C, C, m above ground), the surface apart from the levels.
#[derive(Default)]
struct Levels {
    p: Vec<f64>,
    t: Vec<f64>,
    td: Vec<f64>,
    h: Vec<f64>,
    ground: (f64, f64, f64),
}

impl Levels {
    #[allow(clippy::too_many_arguments)]
    fn read(
        &mut self,
        pres: &[f64],
        tc: &[f64],
        qv: &[f64],
        h_agl: &[f64],
        (psfc, t2, q2): (f64, f64, f64),
        nz: usize,
        nxy: usize,
        ij: usize,
    ) {
        for column in [&mut self.p, &mut self.t, &mut self.td, &mut self.h] {
            column.clear();
        }
        for k in 0..nz {
            let idx = k * nxy + ij;
            let p = pres[idx] / 100.0;
            self.p.push(p);
            self.t.push(tc[idx]);
            self.td.push(dewpoint_from_q(qv[idx], p));
            self.h.push(h_agl[idx]);
        }
        let p = psfc / 100.0;
        self.ground = (p, t2 - ZEROCNK, dewpoint_from_q(q2, p));
    }

    /// Puts the column into the scan; true when it is one every parcel can be lifted through as it stands.
    fn into_scan(&self, scan: &mut Scan) -> bool {
        let (p, t, td) = self.ground;
        scan.ascent.clear();
        // A missing dewpoint stays missing (`min` would make it the temperature): the column is then not a plain one.
        let at_most = |td: f64, t: f64| if td > t { t } else { td };
        scan.ascent.push(p, 0.0, t, at_most(td, t));
        for k in 0..self.p.len() {
            scan.ascent.push(self.p[k], self.h[k], self.t[k], at_most(self.td[k], self.t[k]));
        }
        scan.ascent.prepare(0.1, 1.0)
    }

    /// The parcels of any other column, one at a time, by the routines that sort its levels out.
    fn upward<R>(&self, lift: impl Fn(&[f64], &[f64], &[f64], &[f64]) -> R) -> R {
        if self.p.len() > 1 && self.p[0] < self.p[self.p.len() - 1] {
            let turned = |column: &[f64]| column.iter().rev().copied().collect::<Vec<f64>>();
            lift(&turned(&self.p), &turned(&self.t), &turned(&self.td), &turned(&self.h))
        } else {
            lift(&self.p, &self.t, &self.td, &self.h)
        }
    }

    fn lift(&self, parcel: &str) -> (f64, f64, f64, f64, f64) {
        let (p0, t0, td0) = self.ground;
        self.upward(|p, t, td, h| thermo::cape_cin_lfc_el_core(p, t, td, h, p0, t0, td0, parcel, 100.0, 300.0, None))
    }

    fn lift_most_unstable(&self) -> ((f64, f64, f64, f64, f64), f64) {
        let (p0, t0, td0) = self.ground;
        self.upward(|p, t, td, h| thermo::most_unstable_cape_and_mixing_ratio(p, t, td, h, p0, t0, td0))
    }

    fn lift_under(&self, parcel: &str, top_m: f64) -> f64 {
        let (p0, t0, td0) = self.ground;
        thermo::cape_under(&self.p, &self.t, &self.td, &self.h, p0, t0, td0, parcel, 100.0, 300.0, top_m)
    }

    fn effective(&self, scan: &mut Scan) -> Option<(usize, f64, f64, f64, f64)> {
        let (p0, t0, td0) = self.ground;
        let with = |ground: f64, column: &[f64]| std::iter::once(ground).chain(column.iter().copied()).collect::<Vec<f64>>();
        let (p, t, h) = (with(p0, &self.p), with(t0, &self.t), with(0.0, &self.h));
        let td: Vec<f64> = with(td0, &self.td).iter().zip(&t).map(|(td, t)| td.min(*t)).collect();
        find_effective_inflow_layer(scan, &p, &t, &td, &h)
            .map(|layer| (layer.base_idx, layer.base_h, layer.top_h, layer.mu_cape, layer.mu_el_h.unwrap_or(f64::NAN)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::variables::VARS;

    /// Every name [`Parcels::of`] knows is a diagnostic's own: a renamed diagnostic would be worked out late, alone.
    #[test]
    fn the_names_are_diagnostics() {
        let known = [
            "sbcape", "sbcin", "lcl", "lfc", "el", "cape", "cin", "stp", "stp_fixed", "ehi", "bri", "mlcape", "mlcin",
            "cape2d", "mucape", "mucin", "ship", "effective_inflow", "effective_cape", "effective_srh", "ebwd",
            "ecape_scp", "stp_effective", "scp", "tehi", "tts", "vtp_mod",
        ];
        for name in known {
            assert!(VARS.iter().any(|def| def.name == name), "{name}");
            assert_ne!(Parcels::of(name), Parcels::NONE, "{name}");
        }
    }
}

//! Storm-relative helicity and bulk shear diagnostics.
//!
//! Uses proper Bunkers storm motion (crate::met), NOT wrf-python's
//! broken 0.75*(3-10km mean wind) rotated 30 degrees.

use crate::compute::{ComputeOpts, StormMotionMethod};
use crate::diag::cape::{effective_inflow_layer_grid, effective_layer_cache_key, EffectiveLayerGrid};
use crate::error::WrfResult;
use crate::file::{SharedField, WrfFile};
use rayon::prelude::*;

const SURFACE_LAYER_HEIGHT_M: f64 = 0.0;
/// The planes of the storm stack: the right mover's, the left mover's and the mean wind's (u, v), then the helicity
/// about the right mover to [`STACK_SRH_DEPTHS_M`].
const STORM_STACK_FIELDS: usize = 8;
const STACK_SRH_DEPTHS_M: [f64; 2] = [1000.0, 3000.0];

fn resolved_storm_motion_method(opts: &ComputeOpts) -> StormMotionMethod {
    opts.storm_motion_method
        .unwrap_or(StormMotionMethod::NonPressureWeighted)
}

fn storm_stack_key(method: StormMotionMethod, t: usize) -> String {
    match method {
        StormMotionMethod::PressureWeighted => format!("storm_stack_pw_{t}"),
        StormMotionMethod::NonPressureWeighted => format!("storm_stack_npw_{t}"),
    }
}

/// The columns' winds over the earth with the 10 m wind as their surface layer, which every helicity and storm motion
/// starts from.
struct WindColumns {
    /// `[east..., north...]` ([`WrfFile::earth_wind`]).
    wind: SharedField,
    wind_10m: Vec<f64>,
    height_agl: SharedField,
    nz: usize,
    nxy: usize,
}

impl WindColumns {
    fn read(f: &WrfFile, t: usize) -> WrfResult<Self> {
        let nxy = f.nx * f.ny;
        let wind = f.earth_wind(t)?;
        let wind_10m = crate::diag::wind::rotate_to_earth(&*f.u10(t)?, &*f.v10(t)?, &*f.sinalpha(t)?, &*f.cosalpha(t)?, nxy);
        Ok(WindColumns { wind, wind_10m, height_agl: f.height_agl(t)?, nz: f.nz, nxy })
    }

    /// The heights (m above ground, 0 the surface) of column `ij`.
    fn heights(&self, ij: usize, h: &mut Vec<f64>) {
        h.clear();
        h.push(SURFACE_LAYER_HEIGHT_M);
        h.extend((0..self.nz).map(|k| self.height_agl[k * self.nxy + ij]));
    }

    /// The first `levels` winds of column `ij`, the surface's first.
    fn winds(&self, ij: usize, levels: usize, u: &mut Vec<f64>, v: &mut Vec<f64>) {
        let (east, north) = self.wind.split_at(self.nz * self.nxy);
        u.clear();
        v.clear();
        u.push(self.wind_10m[ij]);
        v.push(self.wind_10m[self.nxy + ij]);
        u.extend((0..levels - 1).map(|k| east[k * self.nxy + ij]));
        v.extend((0..levels - 1).map(|k| north[k * self.nxy + ij]));
    }
}

/// The storm stack, made once a frame: Bunkers' storm motions and the helicity to 1 and 3 km about the right mover, of
/// every column, in one pass.  Default storm motion alone; a caller's own motion goes its own way.
fn storm_stack(f: &WrfFile, t: usize, method: StormMotionMethod) -> WrfResult<SharedField> {
    let weighted = method == StormMotionMethod::PressureWeighted;
    let inputs = || {
        let pressure = if weighted { Some((f.pressure_hpa(t)?, f.ground_pressure(t)?)) } else { None };
        Ok((WindColumns::read(f, t)?, pressure))
    };
    f.stack(&storm_stack_key(method, t), inputs, |(columns, pressure)| {
        let (nz, nxy) = (columns.nz, columns.nxy);
        let mut stack = vec![0.0f64; STORM_STACK_FIELDS * nxy];
        const CELLS: usize = 256;
        let mut blocks: Vec<Vec<&mut [f64]>> = (0..nxy.div_ceil(CELLS)).map(|_| Vec::with_capacity(STORM_STACK_FIELDS)).collect();
        for plane in stack.chunks_mut(nxy.max(1)) {
            for (block, part) in blocks.iter_mut().zip(plane.chunks_mut(CELLS)) {
                block.push(part);
            }
        }
        blocks.into_par_iter().enumerate().for_each_init(
            || (Vec::with_capacity(nz + 1), Vec::with_capacity(nz + 1), Vec::with_capacity(nz + 1), Vec::with_capacity(nz + 1)),
            |(h, u, v, p), (block, mut out)| {
                for cell in 0..out[0].len() {
                    let ij = block * CELLS + cell;
                    columns.heights(ij, h);
                    // Neither the motion nor the helicity looks above the first level over 6 km; one more keeps that
                    // level from being the profile's end, which is taken as it is. Only a column that rises throughout.
                    let rises = h.windows(2).all(|pair| pair[0] <= pair[1]);
                    let levels = match h.iter().position(|&z| z >= 6000.0) {
                        Some(k) if rises && !weighted => (k + 2).min(nz + 1),
                        _ => nz + 1,
                    };
                    columns.winds(ij, levels, u, v);
                    let motion = if let Some((pressure, psfc)) = &pressure {
                        p.clear();
                        p.push(psfc[ij] / 100.0);
                        p.extend((0..nz).map(|k| pressure[k * nxy + ij]));
                        crate::met::composite::pressure_weighted_bunkers_storm_motion(h, u, v, p)
                    } else {
                        crate::met::wind::bunkers_storm_motion(&u[..levels], &v[..levels], &h[..levels])
                    };
                    let ((ru, rv), (lu, lv), (mu, mv)) = motion;
                    for (plane, value) in out.iter_mut().zip([ru, rv, lu, lv, mu, mv]) {
                        plane[cell] = value;
                    }
                    // A column whose top lies under its ground is taken upside down, its motion found again.
                    let upside_down = h[0] > h[nz];
                    let (mut su, mut sv) = (ru, rv);
                    if upside_down {
                        (h.reverse(), u.reverse(), v.reverse(), p.reverse());
                        ((su, sv), _, _) = if weighted {
                            crate::met::composite::pressure_weighted_bunkers_storm_motion(h, u, v, p)
                        } else {
                            crate::met::wind::bunkers_storm_motion(u, v, h)
                        };
                    }
                    for (n, depth) in STACK_SRH_DEPTHS_M.iter().enumerate() {
                        out[6 + n][cell] = crate::met::composite::srh_about(&h[..levels], &u[..levels], &v[..levels], *depth, su, sv);
                    }
                }
            },
        );
        Ok(stack)
    })
}

/// Canonical SRH entry point for all grid-based SRH computations.
///
/// Applies earth-rotation (SINALPHA/COSALPHA) to both 3-D and 10-m winds,
/// prepends U10/V10 as the surface layer, and then computes SRH via Bunkers RM
/// (or a caller-supplied storm motion).  All SRH consumers -- including
/// STP, SCP, EHI, and effective SRH -- should funnel through this function
/// so that every path sees the same wind preparation.
pub fn compute_srh_field(
    f: &WrfFile,
    t: usize,
    depth_m: f64,
    storm_motion: Option<&crate::compute::StormMotion>,
    storm_motion_method: Option<StormMotionMethod>,
) -> WrfResult<Vec<f64>> {
    let method = storm_motion_method.unwrap_or(StormMotionMethod::NonPressureWeighted);
    if let (None, Some(n)) = (storm_motion, STACK_SRH_DEPTHS_M.iter().position(|&depth| depth == depth_m)) {
        let stack = storm_stack(f, t, method)?;
        let nxy = f.nx * f.ny;
        return Ok(stack[(6 + n) * nxy..(7 + n) * nxy].to_vec());
    }
    // Use earth-rotated winds for SRH (matches SHARPpy/MetPy convention)
    let u_grid = f.u_destag(t)?;
    let v_grid = f.v_destag(t)?;
    let sina = f.sinalpha(t)?;
    let cosa = f.cosalpha(t)?;
    let h_agl = f.height_agl(t)?;
    let pres_hpa = f.pressure_hpa(t)?;
    let psfc_hpa: Vec<f64> = f.ground_pressure(t)?.iter().map(|p| p / 100.0).collect();
    let u10_grid = f.u10(t)?;
    let v10_grid = f.v10(t)?;

    let nx = f.nx;
    let ny = f.ny;
    let nxy = nx * ny;

    let nz = f.nz;

    if let Some(storm_motion) = storm_motion {
        // Custom storm motion: compute column-by-column
        let mut srh = vec![0.0f64; nxy];
        srh.par_iter_mut().enumerate().for_each(|(ij, srh_val)| {
            // Prepend 10m wind as the surface layer.
            let mut u_prof = Vec::with_capacity(nz + 1);
            let mut v_prof = Vec::with_capacity(nz + 1);
            let mut h_prof = Vec::with_capacity(nz + 1);
            u_prof.push(u10_grid[ij] * cosa[ij] - v10_grid[ij] * sina[ij]);
            v_prof.push(u10_grid[ij] * sina[ij] + v10_grid[ij] * cosa[ij]);
            h_prof.push(SURFACE_LAYER_HEIGHT_M);

            for k in 0..nz {
                let idx = k * nxy + ij;
                u_prof.push(u_grid[idx] * cosa[ij] - v_grid[idx] * sina[ij]);
                v_prof.push(u_grid[idx] * sina[ij] + v_grid[idx] * cosa[ij]);
                h_prof.push(h_agl[idx]);
            }

            let (sm_u, sm_v) = storm_motion.at(ij);
            let (_, _, total) = crate::met::wind::storm_relative_helicity(
                &u_prof, &v_prof, &h_prof, depth_m, sm_u, sm_v,
            );
            *srh_val = total;
        });
        Ok(srh)
    } else {
        // Default: use grid-parallel SRH with Bunkers
        // Prepend 10m winds as the surface layer for each column.
        let nz_aug = nz + 1;
        let mut u_aug = Vec::with_capacity(nz_aug * nxy);
        let mut v_aug = Vec::with_capacity(nz_aug * nxy);
        let mut h_aug = Vec::with_capacity(nz_aug * nxy);
        let mut p_aug = Vec::with_capacity(nz_aug * nxy);

        // Level 0: 10m winds anchored to the surface, with surface pressure.
        for ij in 0..nxy {
            u_aug.push(u10_grid[ij] * cosa[ij] - v10_grid[ij] * sina[ij]);
            v_aug.push(u10_grid[ij] * sina[ij] + v10_grid[ij] * cosa[ij]);
            h_aug.push(SURFACE_LAYER_HEIGHT_M);
            p_aug.push(psfc_hpa[ij]);
        }
        // Levels 1..nz: model levels
        for k in 0..nz {
            let off = k * nxy;
            for ij in 0..nxy {
                u_aug.push(u_grid[off + ij] * cosa[ij] - v_grid[off + ij] * sina[ij]);
                v_aug.push(u_grid[off + ij] * sina[ij] + v_grid[off + ij] * cosa[ij]);
                h_aug.push(h_agl[off + ij]);
                p_aug.push(pres_hpa[off + ij]);
            }
        }

        if !matches!(
            storm_motion_method,
            Some(StormMotionMethod::PressureWeighted)
        ) {
            Ok(crate::met::composite::compute_srh_with_pressure(
                &u_aug,
                &v_aug,
                &h_aug,
                &[],
                nx,
                ny,
                nz_aug,
                depth_m,
            ))
        } else {
            Ok(crate::met::composite::compute_srh_with_pressure(
                &u_aug, &v_aug, &h_aug, &p_aug, nx, ny, nz_aug, depth_m,
            ))
        }
    }
}

/// Helper: compute bulk shear magnitude for a given layer.
///
/// The 10 m wind is the surface layer, as in compute_srh_field: "surface to 6 km" shear starts from the wind an
/// anemometer sees, not from the lowest model level (SPC mesoanalysis help, "surface through 6 km").  The magnitude is
/// the same in grid and earth-rotated components.
fn compute_shear_field(f: &WrfFile, t: usize, bottom_m: f64, top_m: f64) -> WrfResult<Vec<f64>> {
    let u = f.u_destag(t)?;
    let v = f.v_destag(t)?;
    let u10 = f.u10(t)?;
    let v10 = f.v10(t)?;
    let h_agl = f.height_agl(t)?;
    let (nz, nxy) = (f.nz, f.nx * f.ny);

    Ok((0..nxy)
        .into_par_iter()
        .map(|ij| {
            let mut h_prof = Vec::with_capacity(nz + 1);
            h_prof.push(SURFACE_LAYER_HEIGHT_M);
            h_prof.extend((0..nz).map(|k| h_agl[k * nxy + ij]));
            let wind = |field: &[f64], surface: f64, target_m: f64| -> f64 {
                let at = |k: usize| if k == 0 { surface } else { field[(k - 1) * nxy + ij] };
                match h_prof.iter().position(|h| *h >= target_m) {
                    Some(0) => at(0),
                    Some(k) => {
                        let frac = (target_m - h_prof[k - 1]) / (h_prof[k] - h_prof[k - 1]);
                        at(k - 1) + frac * (at(k) - at(k - 1))
                    }
                    None => at(nz),
                }
            };
            let du = wind(&u, u10[ij], top_m) - wind(&u, u10[ij], bottom_m);
            let dv = wind(&v, v10[ij], top_m) - wind(&v, v10[ij], bottom_m);
            (du * du + dv * dv).sqrt()
        })
        .collect())
}

/// Two planes of the storm stack from `first` on, `[u..., v...]`.
fn storm_motion_planes(f: &WrfFile, t: usize, opts: &ComputeOpts, first: usize) -> WrfResult<Vec<f64>> {
    let nxy = f.nx * f.ny;
    let stack = storm_stack(f, t, resolved_storm_motion_method(opts))?;
    Ok(stack[first * nxy..(first + 2) * nxy].to_vec())
}

// ── Public compute functions ──

/// 0-1 km SRH (m^2/s^2). `[ny, nx]`
pub fn compute_srh1(f: &WrfFile, t: usize, opts: &ComputeOpts) -> WrfResult<Vec<f64>> {
    compute_srh_field(
        f,
        t,
        1000.0,
        opts.storm_motion.as_ref(),
        opts.storm_motion_method,
    )
}

/// 0-3 km SRH (m^2/s^2). `[ny, nx]`
pub fn compute_srh3(f: &WrfFile, t: usize, opts: &ComputeOpts) -> WrfResult<Vec<f64>> {
    compute_srh_field(
        f,
        t,
        3000.0,
        opts.storm_motion.as_ref(),
        opts.storm_motion_method,
    )
}

/// SRH with configurable depth (default 3000m). `[ny, nx]`
pub fn compute_srh(f: &WrfFile, t: usize, opts: &ComputeOpts) -> WrfResult<Vec<f64>> {
    let depth = opts.depth_m.unwrap_or(3000.0);
    compute_srh_field(
        f,
        t,
        depth,
        opts.storm_motion.as_ref(),
        opts.storm_motion_method,
    )
}

/// 0-1 km bulk wind shear magnitude (m/s). `[ny, nx]`
pub fn compute_shear_0_1km(f: &WrfFile, t: usize, _opts: &ComputeOpts) -> WrfResult<Vec<f64>> {
    compute_shear_field(f, t, 0.0, 1000.0)
}

/// 0-6 km bulk wind shear magnitude (m/s). `[ny, nx]`
pub fn compute_shear_0_6km(f: &WrfFile, t: usize, _opts: &ComputeOpts) -> WrfResult<Vec<f64>> {
    compute_shear_field(f, t, 0.0, 6000.0)
}

/// Bunkers right-mover storm motion (m/s). Returns `[u, v]` interleaved (2 * nxy).
pub fn compute_bunkers_rm(f: &WrfFile, t: usize, opts: &ComputeOpts) -> WrfResult<Vec<f64>> {
    storm_motion_planes(f, t, opts, 0)
}

/// Bunkers left-mover storm motion (m/s). Returns `[u, v]` interleaved (2 * nxy).
pub fn compute_bunkers_lm(f: &WrfFile, t: usize, opts: &ComputeOpts) -> WrfResult<Vec<f64>> {
    storm_motion_planes(f, t, opts, 2)
}

/// 0-6 km mean wind (m/s). Returns `[u, v]` interleaved (2 * nxy).
pub fn compute_mean_wind_0_6km(f: &WrfFile, t: usize, opts: &ComputeOpts) -> WrfResult<Vec<f64>> {
    storm_motion_planes(f, t, opts, 4)
}

/// Effective inflow layer SRH (m^2/s^2). `[ny, nx]`
///
/// Finds the effective inflow layer where CAPE >= 100 J/kg and CIN >= -250 J/kg,
/// then computes storm-relative helicity over that layer using Bunkers storm motion
/// (or custom motion if `opts.storm_motion` is set).
///
/// Uses earth-rotated winds with 10m prepend, matching compute_srh_field.
///
/// Kept for the frame, unless the storm motion is the caller's own: the composites read it too.
pub fn compute_effective_srh(f: &WrfFile, t: usize, opts: &ComputeOpts) -> WrfResult<Vec<f64>> {
    let method = resolved_storm_motion_method(opts);
    let inputs = || {
        let motion = match &opts.storm_motion {
            Some(_) => None,
            None => Some(storm_stack(f, t, method)?),
        };
        Ok((WindColumns::read(f, t)?, effective_inflow_layer_grid(f, t, opts)?, motion))
    };
    let make = |(columns, effective_layers, motion): (WindColumns, _, Option<SharedField>)| {
        effective_srh(&columns, &effective_layers, |ij| match (&opts.storm_motion, &motion) {
            (Some(sm), _) => sm.at(ij),
            (None, Some(stack)) => (stack[ij], stack[columns.nxy + ij]),
            (None, None) => unreachable!("no motion of the caller's, so the stack was made"),
        })
    };
    if opts.storm_motion.is_some() {
        return Ok(make(inputs()?));
    }
    let key = effective_layer_cache_key(t, opts.lake_interp)
        .replace("layer_stack", &format!("srh_{}", storm_stack_key(method, t)));
    Ok(f.stack(&key, inputs, |inputs| Ok(make(inputs)))?.to_vec())
}

fn effective_srh(
    columns: &WindColumns,
    effective_layers: &EffectiveLayerGrid,
    motion: impl Fn(usize) -> (f64, f64) + Sync,
) -> Vec<f64> {
    (0..columns.nxy)
        .into_par_iter()
        .map_init(
            || (Vec::new(), Vec::new(), Vec::new()),
            |(h, u, v), ij| {
                let layer = match effective_layers.layer(ij) {
                    Some(layer) if layer.top_h > layer.base_h => layer,
                    Some(_) | None => return 0.0,
                };
                columns.heights(ij, h);
                columns.winds(ij, columns.nz + 1, u, v);
                let (sm_u, sm_v) = motion(ij);
                let (_, _, total) = crate::met::wind::storm_relative_helicity(
                    &u[layer.base_idx..],
                    &v[layer.base_idx..],
                    &h[layer.base_idx..],
                    layer.top_h,
                    sm_u,
                    sm_v,
                );
                total
            },
        )
        .collect()
}

/// Configurable bulk wind shear magnitude (m/s). `[ny, nx]`
///
/// Uses `opts.bottom_m` (default 0) and `opts.top_m` (default 6000) for the layer.
pub fn compute_bulk_shear(f: &WrfFile, t: usize, opts: &ComputeOpts) -> WrfResult<Vec<f64>> {
    let bottom = opts.bottom_m.unwrap_or(0.0);
    let top = opts.top_m.unwrap_or(6000.0);
    compute_shear_field(f, t, bottom, top)
}

/// Configurable mean wind (m/s). Returns `[u_mean, v_mean]` interleaved (2 * nxy). `[ny, nx]` per component.
///
/// Uses `opts.bottom_m` (default 0) and `opts.top_m` (default 6000) for the layer.
/// Uses earth-rotated winds with 10m prepend, matching compute_srh_field.
pub fn compute_mean_wind(f: &WrfFile, t: usize, opts: &ComputeOpts) -> WrfResult<Vec<f64>> {
    let u_grid = f.u_destag(t)?;
    let v_grid = f.v_destag(t)?;
    let sina = f.sinalpha(t)?;
    let cosa = f.cosalpha(t)?;
    let h_agl = f.height_agl(t)?;
    let u10_grid = f.u10(t)?;
    let v10_grid = f.v10(t)?;

    let nx = f.nx;
    let ny = f.ny;
    let nz = f.nz;
    let nxy = nx * ny;

    let bottom = opts.bottom_m.unwrap_or(0.0);
    let top = opts.top_m.unwrap_or(6000.0);

    let mut mean_u = vec![0.0f64; nxy];
    let mut mean_v = vec![0.0f64; nxy];

    let results: Vec<_> = (0..nxy)
        .into_par_iter()
        .map(|ij| {
            // Prepend 10m wind as the surface layer.
            let mut u_prof = Vec::with_capacity(nz + 1);
            let mut v_prof = Vec::with_capacity(nz + 1);
            let mut h_prof = Vec::with_capacity(nz + 1);
            u_prof.push(u10_grid[ij] * cosa[ij] - v10_grid[ij] * sina[ij]);
            v_prof.push(u10_grid[ij] * sina[ij] + v10_grid[ij] * cosa[ij]);
            h_prof.push(SURFACE_LAYER_HEIGHT_M);

            for k in 0..nz {
                let idx = k * nxy + ij;
                u_prof.push(u_grid[idx] * cosa[ij] - v_grid[idx] * sina[ij]);
                v_prof.push(u_grid[idx] * sina[ij] + v_grid[idx] * cosa[ij]);
                h_prof.push(h_agl[idx]);
            }

            // gpuwm local correction (tools/rustwx/VENDOR.md, 2026-12-17): a
            // column with a missing height has no layer to average, and its
            // mean wind is missing.  `mean_wind` interpolates to the layer's
            // edges and unwraps the result, which a NaN height leaves `None`,
            // so every column outside a hex region's circle panicked and the
            // whole plane was dropped from every hex regional frame.
            if h_prof.len() < 2 || h_prof.iter().any(|h| !h.is_finite()) {
                return (ij, f64::NAN, f64::NAN);
            }
            let (mu, mv) = crate::met::wind::mean_wind(&u_prof, &v_prof, &h_prof, bottom, top);
            (ij, mu, mv)
        })
        .collect();

    for (ij, mu, mv) in results {
        mean_u[ij] = mu;
        mean_v[ij] = mv;
    }

    let mut out = mean_u;
    out.extend(mean_v);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::{storm_stack_key, StormMotionMethod, SURFACE_LAYER_HEIGHT_M};

    #[test]
    fn surface_augmentation_anchors_10m_winds_at_zero_agl() {
        assert_eq!(SURFACE_LAYER_HEIGHT_M, 0.0);
    }

    #[test]
    fn each_method_keeps_its_own_storm_stack() {
        assert_eq!(storm_stack_key(StormMotionMethod::PressureWeighted, 0), "storm_stack_pw_0");
        assert_eq!(storm_stack_key(StormMotionMethod::NonPressureWeighted, 2), "storm_stack_npw_2");
    }
}

//! Cloud diagnostic variables: ctt, cloudfrac

use crate::compute::ComputeOpts;
use crate::error::WrfResult;
use crate::file::{SharedField, WrfFile};
use rayon::prelude::*;

/// A cloud species, zeros where the file does not hold it.
fn condensate(f: &WrfFile, name: &str, t: usize) -> SharedField {
    f.raw(name, t).unwrap_or_else(|_| std::sync::Arc::new(vec![0.0; f.nxyz()]))
}

/// Cloud-top temperature (°C). `[ny, nx]`
///
/// Finds the highest level with cloud water + ice > threshold
/// and returns the temperature there.
pub fn compute_ctt(f: &WrfFile, t: usize, _opts: &ComputeOpts) -> WrfResult<Vec<f64>> {
    let tc = f.temperature_c(t)?;
    let qc = condensate(f, "QCLOUD", t);
    let qi = condensate(f, "QICE", t);

    let nxy = f.nxy();
    let nz = f.nz;
    let cloud_thresh = 1e-6; // kg/kg

    let mut ctt = vec![-80.0f64; nxy]; // default cold value if no cloud

    ctt.par_iter_mut().enumerate().for_each(|(ij, ctt_val)| {
        // Scan from top down, find highest cloud level
        for k in (0..nz).rev() {
            let idx = k * nxy + ij;
            let total_cloud = qc[idx].max(0.0) + qi[idx].max(0.0);
            if total_cloud > cloud_thresh {
                *ctt_val = tc[idx];
                break;
            }
        }
    });

    Ok(ctt)
}

/// Cloud fraction (%). Returns `[low, mid, high]` interleaved (3 * nxy).
///
/// - Low: surface to 800 hPa
/// - Mid: 800 to 450 hPa
/// - High: 450 hPa to model top
pub fn compute_cloudfrac(f: &WrfFile, t: usize, _opts: &ComputeOpts) -> WrfResult<Vec<f64>> {
    let pres_hpa = f.pressure_hpa(t)?;
    let qc = condensate(f, "QCLOUD", t);
    let qi = condensate(f, "QICE", t);

    let nxy = f.nxy();
    let nz = f.nz;
    let cloud_thresh = 1e-6;

    // Low, middle and high in one pass: the most cloud of each layer's levels, then 100 where it is over the threshold.
    const LAYERS_HPA: [(f64, f64); 3] = [(800.0, 1100.0), (450.0, 800.0), (0.0, 450.0)];
    const CELLS: usize = 4096;
    let mut out = vec![0.0f64; 3 * nxy];
    let (low, rest) = out.split_at_mut(nxy);
    let (mid, high) = rest.split_at_mut(nxy);
    low.par_chunks_mut(CELLS).zip(mid.par_chunks_mut(CELLS)).zip(high.par_chunks_mut(CELLS)).enumerate().for_each(
        |(block, ((low, mid), high))| {
            let mut layers = [low, mid, high];
            for k in 0..nz {
                let from = k * nxy + block * CELLS;
                let cells = from..from + layers[0].len();
                let (p, qc, qi) = (&pres_hpa[cells.clone()], &qc[cells.clone()], &qi[cells]);
                for (most, (p_top, p_bot)) in layers.iter_mut().zip(LAYERS_HPA) {
                    for c in 0..most.len() {
                        let cloud = qc[c].max(0.0) + qi[c].max(0.0);
                        if p[c] <= p_bot && p[c] >= p_top && cloud > most[c] {
                            most[c] = cloud;
                        }
                    }
                }
            }
            for value in layers.into_iter().flatten() {
                *value = if *value > cloud_thresh { 100.0 } else { 0.0 };
            }
        },
    );
    Ok(out)
}

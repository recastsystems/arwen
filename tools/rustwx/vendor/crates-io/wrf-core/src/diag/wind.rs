//! Wind diagnostic variables:
//! ua, va, wa, wspd, wdir, uvmet, uvmet10, wspd10, wdir10

use crate::compute::ComputeOpts;
use crate::error::WrfResult;
use crate::file::WrfFile;
use rayon::prelude::*;

/// U-wind destaggered (m/s). `[nz, ny, nx]`
pub fn compute_ua(f: &WrfFile, t: usize, _opts: &ComputeOpts) -> WrfResult<Vec<f64>> {
    f.u_destag(t).map(|v| v.to_vec())
}

/// V-wind destaggered (m/s). `[nz, ny, nx]`
pub fn compute_va(f: &WrfFile, t: usize, _opts: &ComputeOpts) -> WrfResult<Vec<f64>> {
    f.v_destag(t).map(|v| v.to_vec())
}

/// W-wind destaggered (m/s). `[nz, ny, nx]`
pub fn compute_wa(f: &WrfFile, t: usize, _opts: &ComputeOpts) -> WrfResult<Vec<f64>> {
    f.w_destag(t).map(|v| v.to_vec())
}

/// Latitude (degrees). `[ny, nx]`
pub fn compute_lat(f: &WrfFile, t: usize, _opts: &ComputeOpts) -> WrfResult<Vec<f64>> {
    f.xlat(t).map(|v| v.to_vec())
}

/// Longitude (degrees). `[ny, nx]`
pub fn compute_lon(f: &WrfFile, t: usize, _opts: &ComputeOpts) -> WrfResult<Vec<f64>> {
    f.xlong(t).map(|v| v.to_vec())
}

/// Grid-relative (u, v), any number of levels, turned to earth-relative by SINALPHA/COSALPHA: `[east..., north...]`.
pub(crate) fn rotate_to_earth(u: &[f64], v: &[f64], sina: &[f64], cosa: &[f64], nxy: usize) -> Vec<f64> {
    let n = u.len().min(v.len());
    let mut out = vec![0.0; 2 * n];
    if n == 0 || nxy == 0 {
        return out;
    }
    let (east, north) = out.split_at_mut(n);
    east.par_chunks_mut(nxy).zip(north.par_chunks_mut(nxy)).enumerate().for_each(|(k, (east, north))| {
        let (u, v) = (&u[k * nxy..], &v[k * nxy..]);
        for ij in 0..east.len() {
            let (ca, sa) = (cosa[ij], sina[ij]);
            east[ij] = u[ij] * ca - v[ij] * sa;
            north[ij] = u[ij] * sa + v[ij] * ca;
        }
    });
    out
}

/// Direction the wind (u east, v north) blows from, degrees.
fn direction(u: f64, v: f64) -> f64 {
    let dir = 270.0 - v.atan2(u).to_degrees();
    if dir < 0.0 {
        dir + 360.0
    } else if dir >= 360.0 {
        dir - 360.0
    } else {
        dir
    }
}

/// Wind speed from (u, v). `[nz, ny, nx]`
pub fn compute_wspd(f: &WrfFile, t: usize, _opts: &ComputeOpts) -> WrfResult<Vec<f64>> {
    let u = f.u_destag(t)?;
    let v = f.v_destag(t)?;

    Ok(u.par_iter()
        .with_min_len(4096)
        .zip(v.par_iter().with_min_len(4096))
        .map(|(u, v)| (u * u + v * v).sqrt())
        .collect())
}

/// Wind direction (degrees, meteorological convention). `[nz, ny, nx]`
pub fn compute_wdir(f: &WrfFile, t: usize, _opts: &ComputeOpts) -> WrfResult<Vec<f64>> {
    let wind = f.earth_wind(t)?;
    let (ue, ve) = wind.split_at(wind.len() / 2);
    Ok(ue.par_iter().with_min_len(4096).zip(ve.par_iter().with_min_len(4096)).map(|(u, v)| direction(*u, *v)).collect())
}

/// Earth-rotated U/V wind. Returns interleaved `[u_earth..., v_earth...]` (2 * nxyz).
pub fn compute_uvmet(f: &WrfFile, t: usize, _opts: &ComputeOpts) -> WrfResult<Vec<f64>> {
    f.earth_wind(t).map(|wind| wind.to_vec())
}

/// 10-m earth-rotated U/V wind. Returns `[u_earth..., v_earth...]` (2 * nxy).
pub fn compute_uvmet10(f: &WrfFile, t: usize, _opts: &ComputeOpts) -> WrfResult<Vec<f64>> {
    Ok(rotate_to_earth(&*f.u10(t)?, &*f.v10(t)?, &*f.sinalpha(t)?, &*f.cosalpha(t)?, f.nxy()))
}

/// 10-m wind speed (m/s). `[ny, nx]`
pub fn compute_wspd10(f: &WrfFile, t: usize, _opts: &ComputeOpts) -> WrfResult<Vec<f64>> {
    let u = f.u10(t)?;
    let v = f.v10(t)?;
    Ok(u.par_iter()
        .with_min_len(4096)
        .zip(v.par_iter().with_min_len(4096))
        .map(|(u, v)| (u * u + v * v).sqrt())
        .collect())
}

/// 10-m wind direction (degrees). `[ny, nx]`
pub fn compute_wdir10(f: &WrfFile, t: usize, opts: &ComputeOpts) -> WrfResult<Vec<f64>> {
    let wind = compute_uvmet10(f, t, opts)?;
    let (ue, ve) = wind.split_at(wind.len() / 2);
    Ok(ue.iter().zip(ve).map(|(u, v)| direction(*u, *v)).collect())
}

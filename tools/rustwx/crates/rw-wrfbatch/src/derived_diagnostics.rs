//! WRF native-field binding for named derived heat, fire and lightning products.
use super::{
    OwnedDerivedField, WrfHourFields, WrfProcessOptions, WrfProductGroup, push_canonical_values, shared_var,
};
use rayon::prelude::*;
use rustwx_calc::derived_heat::{self, ThermoColumns};
use rustwx_calc::lightning_threat;
use rustwx_calc::{SurfaceInputs, compute_surface_thermo};
use rustwx_core::{CanonicalField, FieldSelector, GridProjection, LatLonGrid};
use wrf_core::WrfFile;
use wrf_core::file::SharedField;

pub(super) const PRODUCTS: &[(&str, CanonicalField)] = &[
    ("wbgt_2m", CanonicalField::Wbgt),
    ("hot_dry_windy", CanonicalField::HotDryWindy),
    ("haines_low", CanonicalField::HainesLow),
    ("haines_mid", CanonicalField::HainesMid),
    ("haines_high", CanonicalField::HainesHigh),
    ("lightning_threat_1", CanonicalField::LightningThreat1),
    ("lightning_threat_2", CanonicalField::LightningThreat2),
    ("lightning_threat_3", CanonicalField::LightningThreat3),
    ("pr92_flash_rate", CanonicalField::Pr92FlashRate),
    (ROTATION, CanonicalField::LowestLevelVorticity),
    (LOWEST_WIND, CanonicalField::LowestLevelWind),
    (SEA_PRESSURE, CanonicalField::LowestLevelSeaPressure),
];
/// The planes of the lowest model level: the maps of a storm in a fine nest.
const ROTATION: &str = "lowest_level_vorticity";
const LOWEST_WIND: &str = "lowest_level_wind";
const SEA_PRESSURE: &str = "nest_sea_level_pressure";
pub(super) const SURFACE: &[&str] = &[
    "heat_index_2m",
    "wind_chill_2m",
    "apparent_temperature_2m",
    "wetbulb_2m",
    "fire_weather_composite",
    "vpd_2m",
];
fn selected(o: &WrfProcessOptions, name: &str) -> bool {
    let key = PRODUCTS
        .iter()
        .find(|r| r.0 == name)
        .map(|r| FieldSelector::surface(r.1).key())
        .unwrap_or_else(|| name.to_string());
    // The viewer's filter tokens are exact store names. These planes'
    // names contain other planes' names (apparent_temperature_2m contains
    // temperature_2m), so the CLI's substring token grammar would compute
    // and store them for a viewer that asked only for the plane inside.
    if o.viewer_2d && !o.only.is_empty() {
        let exact = [super::slug(&key), super::slug(name)];
        if !o.only.iter().any(|token| exact.contains(token)) {
            return false;
        }
    }
    o.should_process(&key, Some(name), WrfProductGroup::Diagnostic)
}
pub(super) fn planned_fields(o: &WrfProcessOptions) -> Vec<String> {
    PRODUCTS
        .iter()
        .map(|r| r.0)
        .chain(SURFACE.iter().copied())
        .filter(|s| selected(o, s))
        .map(str::to_owned)
        .collect()
}
pub(super) fn planned_selectors(o: &WrfProcessOptions) -> Vec<FieldSelector> {
    PRODUCTS
        .iter()
        .filter(|r| selected(o, r.0))
        .map(|r| FieldSelector::surface(r.1))
        .collect()
}
fn read(
    f: &WrfFile,
    ti: usize,
    name: &str,
    shape: &[usize],
) -> Result<SharedField, String> {
    let v = shared_var(f, name, ti)?;
    if v.len() != shape.iter().product::<usize>() {
        return Err(format!("{name}: expected {shape:?}, got {} values", v.len()));
    }
    // WRF fill values can be finite. Never turn a fill value into an extreme
    // heat or flash prediction. A field without any is read as it is, not copied.
    let holds = |x: &f64| x.is_finite() && x.abs() < 1e30;
    if v.par_iter().with_min_len(4096).all(holds) {
        return Ok(v);
    }
    Ok(std::sync::Arc::new(v.par_iter().map(|x| if holds(x) { *x } else { f64::NAN }).collect()))
}
fn push(
    out: &mut WrfHourFields,
    g: &LatLonGrid,
    proj: Option<GridProjection>,
    o: &WrfProcessOptions,
    name: &str,
    units: &str,
    v: Vec<f64>,
) {
    if !selected(o, name) {
        return;
    }
    let _timed = rustwx_core::timings::span("place", name);
    let v = v.into_par_iter().map(|x| x as f32).collect();
    if let Some((_, field)) = PRODUCTS.iter().find(|r| r.0 == name) {
        push_canonical_values(out, g, proj, name, FieldSelector::surface(*field), units, v);
    } else {
        out.derived.push(OwnedDerivedField {
            name: name.into(),
            units: units.into(),
            values: v,
        });
    }
}
/// The plane of the Price and Rind (1992) flash rate, a rate of the whole domain.
pub(super) const PR92: &str = "pr92_flash_rate";

/// The derived heat, fire and lightning planes of `f`'s columns. A band of rows holds the PR92 plane's place only and
/// hands back what its columns give that rate, for the caller to join over the frame's bands.
pub(super) fn compute(
    out: &mut WrfHourFields,
    f: &WrfFile,
    ti: usize,
    g: &LatLonGrid,
    proj: Option<GridProjection>,
    o: &WrfProcessOptions,
) -> Option<lightning_threat::Pr92Columns> {
    if planned_fields(o).is_empty() {
        return None;
    }
    // The groups below read the file and nothing another group wrote, so they
    // run at once, each into its own part, and the parts join in the order the
    // groups ran one after another: the hour holds the same fields in the same
    // order. They run before the isobaric volumes release wrf-core's cache, so
    // they read the 3-D fields the import's groups left memoized; run after the
    // release, each rebuilt its fields (7.5 s of a 1400x981x59 hex window
    // frame's import, 2026-11-15; one after another it had been 1.4 s of a
    // 2.25 km / 750 m HRRR nest frame's 5.3 s render at one core, 2026-10-24).
    let part = || WrfHourFields {
        grid: out.grid.clone(),
        projection: out.projection.clone(),
        canonical: Vec::new(),
        derived: Vec::new(),
        volumes: Vec::new(),
        notes: Vec::new(),
    };
    let mut parts: [WrfHourFields; 5] = std::array::from_fn(|_| part());
    let mut band_columns = None;
    let columns = PRODUCTS[1..].iter().filter(|r| ![ROTATION, LOWEST_WIND, SEA_PRESSURE].contains(&r.0)).any(|r| selected(o, r.0));
    {
        let [surface, wbgt, column, pr92, lowest] = &mut parts;
        let proj = &proj;
        let band_columns = &mut band_columns;
        rayon::scope(|scope| {
            scope.spawn(move |_| surface_group(surface, f, ti, g, proj.clone(), o));
            scope.spawn(move |_| wbgt_group(wbgt, f, ti, g, proj.clone(), o));
            scope.spawn(move |_| lowest_group(lowest, f, ti, g, proj.clone(), o));
            if columns {
                scope.spawn(move |_| column_group(column, f, ti, g, proj.clone(), o));
                scope.spawn(move |_| *band_columns = pr92_group(pr92, f, ti, g, proj.clone(), o));
            }
        });
    }
    for part in parts {
        out.canonical.extend(part.canonical);
        out.derived.extend(part.derived);
        out.notes.extend(part.notes);
    }
    band_columns
}

/// Heat index, apparent temperature, wet bulb, fire-weather composite and VPD.
fn surface_group(
    out: &mut WrfHourFields,
    f: &WrfFile,
    ti: usize,
    g: &LatLonGrid,
    proj: Option<GridProjection>,
    o: &WrfProcessOptions,
) {
    let _timed = rustwx_core::timings::span("calc", "surface_heat_fire");
    let plane = [f.ny, f.nx];
    // This separate surface group does not require microphysics or radiation.
    if SURFACE.iter().any(|name| *name != "vpd_2m" && selected(o, name)) {
        let surface = (|| -> Result<Vec<(&str, &str, Vec<f64>)>, String> {
            let ps = read(f, ti, "PSFC", &plane)?;
            let t = read(f, ti, "T2", &plane)?;
            let q = read(f, ti, "Q2", &plane)?;
            let u = read(f, ti, "U10", &plane)?;
            let v = read(f, ti, "V10", &plane)?;
            let s = compute_surface_thermo(
                g.shape,
                SurfaceInputs {
                    psfc_pa: &ps,
                    t2_k: &t,
                    q2_kgkg: &q,
                    u10_ms: &u,
                    v10_ms: &v,
                },
            )
            .map_err(|e| e.to_string())?;
            Ok(vec![
                ("heat_index_2m", "degC", s.heat_index_2m_c),
                ("wind_chill_2m", "degC", s.wind_chill_2m_c),
                (
                    "apparent_temperature_2m",
                    "degC",
                    s.apparent_temperature_2m_c,
                ),
                ("wetbulb_2m", "degC", s.wetbulb_2m_c),
                ("fire_weather_composite", "1", s.fire_weather_composite),
            ])
        })();
        if let Err(e) = &surface {
            out.notes
                .push(format!("derived diagnostics surface unavailable: {e}"));
        }
        if let Ok(rows) = surface {
            for (name, units, v) in rows {
                push(out, g, proj.clone(), o, name, units, v);
            }
        }
    }
    // Day-window VPD reads this exact store name in hPa. Both the full
    // default import and the scoped end-of-run window import must publish
    // it. Only T2/Q2/PSFC are needed; absent winds cannot block VPD.
    if selected(o, "vpd_2m") {
        let result = (|| -> Result<Vec<f64>, String> {
            let ps = read(f, ti, "PSFC", &plane)?;
            let t = read(f, ti, "T2", &plane)?;
            let q = read(f, ti, "Q2", &plane)?;
            let pressure_hpa: Vec<_> = ps.iter().map(|p| p / 100.0).collect();
            let temperature_c: Vec<_> = t.iter().map(|t| t - 273.15).collect();
            rustwx_calc::compute_vpd_from_pressure_temperature_and_mixing_ratio(
                &pressure_hpa, &temperature_c, &q,
            ).map_err(|e| e.to_string())
        })();
        match result {
            Ok(values) => push(out, g, proj.clone(), o, "vpd_2m", "hPa", values),
            Err(e) => out.notes.push(format!("vpd_2m unavailable: {e}")),
        }
    }
}

/// Downward shortwave at the ground from the net shortwave the ground absorbs and the surface albedo the radiation
/// used: SWDOWN = GSW / (1 - ALBEDO). RRTMG reflects `albedo` of each band's downward flux at the surface, so
/// GSW = SWDOWN - SWUP = SWDOWN (1 - albedo), and MPAS-A's (and hex's) `gsw` is `swdnb - swupb` with the albedo the
/// radiation call was handed, `sfc_albedo`. A history that keeps `gsw` and `sfc_albedo` (record planes MPAS_GSW and
/// MPAS_SFC_ALBEDO; WRF's own GSW and ALBEDO) and not the downward flux itself (`swdnb`, absent from MPAS-A's default
/// history stream) still has it. A cell whose albedo is not below 1 has none.
/// THE BREAKAGE THIS PREVENTS (globe card gate, 26 Nov 2026): wbgt_2m on a hex run kept from its history was
/// "unavailable: unknown variable: SWDOWN", though its history carried the flux in these two fields.
fn downward_shortwave_from_net(f: &WrfFile, ti: usize, plane: &[usize]) -> Result<(Vec<f64>, String), String> {
    let mut tried = Vec::new();
    for (gsw, albedo) in [("GSW", "ALBEDO"), ("MPAS_GSW", "MPAS_SFC_ALBEDO")] {
        match (read(f, ti, gsw, plane), read(f, ti, albedo, plane)) {
            (Ok(net), Ok(albedo_values)) => {
                return Ok((swdown_from_net(&net, &albedo_values), format!("from {gsw} / (1 - {albedo})")));
            }
            _ => tried.push(format!("{gsw} and {albedo}")),
        }
    }
    Err(format!("no downward shortwave from the net either ({} not both in the file)", tried.join(", nor ")))
}

/// SWDOWN = GSW / (1 - ALBEDO), cell by cell; missing where either is, or where the albedo is not in [0, 1).
fn swdown_from_net(net: &[f64], albedo: &[f64]) -> Vec<f64> {
    net.iter()
        .zip(albedo)
        .map(|(&g, &a)| if g.is_finite() && a.is_finite() && (0.0..1.0).contains(&a) { g / (1.0 - a) } else { f64::NAN })
        .collect()
}

/// Wet-bulb globe temperature.
fn wbgt_group(
    out: &mut WrfHourFields,
    f: &WrfFile,
    ti: usize,
    g: &LatLonGrid,
    proj: Option<GridProjection>,
    o: &WrfProcessOptions,
) {
    let _timed = rustwx_core::timings::span("calc", "wbgt");
    let cells = f.nx * f.ny;
    let plane = [f.ny, f.nx];
    let volume = [f.nz, f.ny, f.nx];
    if selected(o, "wbgt_2m") {
        let result = (|| -> Result<Vec<f64>, String> {
            let ps = read(f, ti, "PSFC", &plane)?;
            let t = read(f, ti, "T2", &plane)?;
            let q = read(f, ti, "Q2", &plane)?;
            let u = read(f, ti, "U10", &plane)?;
            let v = read(f, ti, "V10", &plane)?;
            let flux = read(f, ti, "HFX", &plane).ok();
            let depth = read(f, ti, "PBLH", &plane).ok();
            let sw = match read(f, ti, "SWDOWN", &plane) {
                Ok(sw) => sw,
                Err(missing) => {
                    let (sw, from) = downward_shortwave_from_net(f, ti, &plane)
                        .map_err(|why| format!("{missing}; {why}"))?;
                    out.notes.push(format!("wbgt_2m: downward shortwave {from}"));
                    std::sync::Arc::new(sw)
                }
            };
            let times = f.times().map_err(|e| e.to_string())?;
            let stamp = times.get(ti).ok_or("missing WRF valid time")?;
            let time = chrono::NaiveDateTime::parse_from_str(stamp, "%Y-%m-%d_%H:%M:%S")
                .map_err(|e| format!("WRF valid time {stamp}: {e}"))?
                .and_utc()
                .timestamp();
            // SRDT stability uses the native 2-10 m temperature difference.
            // Linear interpolation in AGL height, with T2 as the 2 m endpoint.
            let (temp, height) = rayon::join(
                || read(f, ti, "temp", &volume),
                || read(f, ti, "height_agl", &volume),
            );
            let (temp, height) = (temp?, height?);
            Ok((0..cells)
                .into_par_iter()
                .map(|i| {
                    let mut previous = (2.0, t[i]);
                    let mut t10 = f64::NAN;
                    for k in 0..f.nz {
                        let j = k * cells + i;
                        let z = height[j];
                        if !z.is_finite() || !temp[j].is_finite() || z < previous.0 {
                            break;
                        }
                        if z >= 10.0 {
                            t10 = previous.1
                                + (temp[j] - previous.1) * (10.0 - previous.0) / (z - previous.0);
                            break;
                        }
                        previous = (z, temp[j]);
                    }
                    if !t10.is_finite() {
                        return f64::NAN;
                    }
                    let (cza, dist) = derived_heat::solar_geometry(
                        time as f64,
                        g.lat_deg[i] as f64,
                        g.lon_deg[i] as f64,
                    );
                    let mean = u[i].hypot(v[i]);
                    let gusty = derived_heat::gusty_wind_10m(
                        mean, flux.as_ref().map(|h| h[i]), depth.as_ref().map(|z| z[i]), t[i], ps[i]);
                    let wind = derived_heat::sensor_wind_2m(gusty, sw[i], cza, t10 - t[i]);
                    let rh =
                        derived_heat::vapor_hpa(ps[i], q[i]) / derived_heat::saturation_hpa(t[i]);
                    if !rh.is_finite() || rh < 0.0 {
                        return f64::NAN;
                    }
                    derived_heat::wbgt_liljegren(t[i], rh.min(1.0), ps[i], wind, sw[i], cza, dist)
                })
                .collect())
        })();
        match result {
            Ok(v) => push(out, g, proj.clone(), o, "wbgt_2m", "degC", v),
            Err(e) => out.notes.push(format!("wbgt_2m unavailable: {e}")),
        }
    }
}

/// The vorticity of a wind along a grid whose sides have these angles, without the planet's own, in hundredths of 1/s and
/// positive where it turns as a cyclone of its hemisphere does.
fn cyclonic(
    (u, v): (&[f64], &[f64]),
    (sin, cos): (&[f64], &[f64]),
    (lat, lon): (&[f64], &[f64]),
    ny: usize,
    nx: usize,
) -> Result<Vec<f64>, String> {
    let (east, north): (Vec<f32>, Vec<f32>) = (0..nx * ny)
        .into_par_iter()
        .map(|i| ((u[i] * cos[i] - v[i] * sin[i]) as f32, (v[i] * cos[i] + u[i] * sin[i]) as f32))
        .unzip();
    let turning = crate::isobaric_vorticity::absolute_vorticity(lat, lon, &east, &north, ny, nx)?;
    Ok(turning
        .into_par_iter()
        .zip(lat)
        .map(|(z, lat)| {
            let own = f64::from(z) - 2.0 * 7.2921159e-5 * lat.to_radians().sin();
            if *lat < 0.0 { -100.0 * own } else { 100.0 * own }
        })
        .collect())
}

/// Wind and vorticity on the lowest model level. The vorticity is that of the wind turned to true east and north
/// ([`crate::isobaric_vorticity`]), without the planet's own, in hundredths of 1/s and positive where it turns as a
/// cyclone of its hemisphere does.
fn lowest_group(
    out: &mut WrfHourFields,
    f: &WrfFile,
    ti: usize,
    g: &LatLonGrid,
    proj: Option<GridProjection>,
    o: &WrfProcessOptions,
) {
    if selected(o, SEA_PRESSURE) {
        match sea_pressure(f, ti) {
            Ok(values) => push(out, g, proj.clone(), o, SEA_PRESSURE, "hPa", values),
            Err(e) => out.notes.push(format!("{SEA_PRESSURE} unavailable: {e}")),
        }
    }
    if !selected(o, ROTATION) && !selected(o, LOWEST_WIND) {
        return;
    }
    let _timed = rustwx_core::timings::span("calc", "lowest_level");
    let cells = f.nx * f.ny;
    let volume = [f.nz, f.ny, f.nx];
    let result = (|| -> Result<(Vec<f64>, Vec<f64>), String> {
        let (u, v) = rayon::join(|| read(f, ti, "ua", &volume), || read(f, ti, "va", &volume));
        let (u, v) = (u?, v?);
        let speed: Vec<f64> = u[..cells].par_iter().zip(&v[..cells]).map(|(u, v)| u.hypot(*v)).collect();
        if !selected(o, ROTATION) {
            return Ok((speed, Vec::new()));
        }
        let (sin, cos) = (f.sinalpha(ti).map_err(|e| e.to_string())?, f.cosalpha(ti).map_err(|e| e.to_string())?);
        if sin.len() != cells || cos.len() != cells {
            return Err("the angles of the grid do not fit it".into());
        }
        let lat: Vec<f64> = g.lat_deg.iter().map(|v| f64::from(*v)).collect();
        let lon: Vec<f64> = g.lon_deg.iter().map(|v| f64::from(*v)).collect();
        Ok((speed, cyclonic((&u[..cells], &v[..cells]), (&sin[..], &cos[..]), (&lat, &lon), f.ny, f.nx)?))
    })();
    match result {
        Ok((speed, turning)) => {
            push(out, g, proj.clone(), o, LOWEST_WIND, "m/s", speed);
            if !turning.is_empty() {
                push(out, g, proj, o, ROTATION, "10^-2 s^-1", turning);
            }
        }
        Err(e) => out.notes.push(format!("{ROTATION} and {LOWEST_WIND} unavailable: {e}")),
    }
}

/// The sea-level pressure of the ordinary map before it is smoothed, hPa: on a nest from the lowest level's pressure.
fn sea_pressure(f: &WrfFile, ti: usize) -> Result<Vec<f64>, String> {
    Ok(crate::wrf_process::shuell_mslp(f, ti, f.nx * f.ny)?.into_iter().map(|p| f64::from(p) / 100.0).collect())
}

/// Haines, hot-dry-windy and the McCaul lightning threats, from one set of columns.
fn column_group(
    out: &mut WrfHourFields,
    f: &WrfFile,
    ti: usize,
    g: &LatLonGrid,
    proj: Option<GridProjection>,
    o: &WrfProcessOptions,
) {
    let _timed = rustwx_core::timings::span("calc", "fire_lightning_columns");
    let cells = f.nx * f.ny;
    let plane = [f.ny, f.nx];
    let volume = [f.nz, f.ny, f.nx];
    let result = (|| -> Result<(), String> {
        let staggered = [f.nz + 1, f.ny, f.nx];
        let (((t, p), (q, h)), (geopotential, terrain)) = rayon::join(
            || {
                rayon::join(
                    || rayon::join(|| read(f, ti, "temp", &volume), || read(f, ti, "pres", &volume)),
                    || rayon::join(|| read(f, ti, "QVAPOR", &volume), || read(f, ti, "height_agl", &volume)),
                )
            },
            || {
                rayon::join(
                    || read(f, ti, "geopotential_stag", &staggered),
                    || read(f, ti, "HGT", &plane),
                )
            },
        );
        let (t, p, q, h, geopotential, terrain) = (t?, p?, q?, h?, geopotential?, terrain?);
        let interfaces: Vec<f64> = geopotential
            .par_iter()
            .enumerate()
            .map(|(j, phi)| phi / 9.80665 - terrain[j % cells])
            .collect();
        let c = ThermoColumns {
            cells,
            nz: f.nz,
            pressure_pa: &p,
            temperature_k: &t,
            vapor_kgkg: &q,
            height_agl_m: &h,
            interface_agl_m: &interfaces,
        };
        c.validate()?;
        for (variant, name) in ["haines_low", "haines_mid", "haines_high"]
            .iter()
            .enumerate()
        {
            if selected(o, name) {
                push(
                    out,
                    g,
                    proj.clone(),
                    o,
                    name,
                    "1",
                    derived_heat::haines(c, variant)?,
                );
            }
        }
        if selected(o, "hot_dry_windy") {
            let hdw = (|| {
                let ps = read(f, ti, "PSFC", &plane)?;
                let ts = read(f, ti, "T2", &plane)?;
                let qs = read(f, ti, "Q2", &plane)?;
                let us = read(f, ti, "U10", &plane)?;
                let vs = read(f, ti, "V10", &plane)?;
                let (u, v) = rayon::join(
                    || read(f, ti, "ua", &volume),
                    || read(f, ti, "va", &volume),
                );
                let (u, v) = (u?, v?);
                derived_heat::hot_dry_windy(c, &ps, &ts, &qs, &us, &vs, &u, &v)
            })();
            match hdw {
                Ok(v) => push(out, g, proj.clone(), o, "hot_dry_windy", "hPa m s^-1", v),
                Err(e) => out.notes.push(format!("hot_dry_windy unavailable: {e}")),
            }
        }
        if [
            "lightning_threat_1",
            "lightning_threat_2",
            "lightning_threat_3",
        ]
        .iter()
        .any(|n| selected(o, n))
        {
            let ltg = (|| {
                let ((w, qg), (qs, qi)) = rayon::join(
                    || rayon::join(|| read(f, ti, "wa", &volume), || read(f, ti, "QGRAUP", &volume)),
                    || rayon::join(|| read(f, ti, "QSNOW", &volume), || read(f, ti, "QICE", &volume)),
                );
                let (w, qg, qs, qi) = (w?, qg?, qs?, qi?);
                lightning_threat::mc_caul(c, &w, &qg, &qs, &qi)
            })();
            match ltg {
                Ok(v) => {
                    for (name, data) in [
                        ("lightning_threat_1", v.ltg1),
                        ("lightning_threat_2", v.ltg2),
                        ("lightning_threat_3", v.ltg3),
                    ] {
                        push(
                            out,
                            g,
                            proj.clone(),
                            o,
                            name,
                            "flashes km^-2 (5 min)^-1",
                            data,
                        );
                    }
                }
                Err(e) => out.notes.push(format!("LTG1/2/3 unavailable: {e}")),
            }
        }
        Ok(())
    })();
    if let Err(e) = result {
        out.notes.push(format!(
            "native derived heat/fire/lightning unavailable: {e}"
        ));
    }
}

/// The Price and Rind (1992) flash rate.
fn pr92_group(
    out: &mut WrfHourFields,
    f: &WrfFile,
    ti: usize,
    g: &LatLonGrid,
    proj: Option<GridProjection>,
    o: &WrfProcessOptions,
) -> Option<lightning_threat::Pr92Columns> {
    let _timed = rustwx_core::timings::span("calc", "pr92_flash_rate");
    let cells = f.nx * f.ny;
    let volume = [f.nz, f.ny, f.nx];
    if !selected(o, PR92) {
        return None;
    }
    let columns = (|| {
        let (w, r) = rayon::join(
            || read(f, ti, "wa", &volume),
            || read(f, ti, "dbz", &volume),
        );
        let (w, r) = (w?, r?);
        lightning_threat::Pr92Columns::of(&w, &r, f.nz, cells, 20.0)
    })();
    match columns {
        Ok(columns) => {
            let rates = if f.is_band() { vec![0.0; cells] } else { columns.rates() };
            push(out, g, proj, o, PR92, "flashes s^-1 cell^-1", rates);
            f.is_band().then_some(columns)
        }
        Err(e) => {
            out.notes.push(format!("{PR92} unavailable: {e}"));
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn named_import_uses_the_same_store_names_as_each_writer() {
        for (name, _) in PRODUCTS {
            let options = WrfProcessOptions {
                required_fields: super::super::required_fields_for_products(name),
                ..WrfProcessOptions::default()
            };
            assert_eq!(planned_fields(&options), vec![name.to_string()], "{name}");
        }
    }
    #[test]
    fn default_import_plans_all_named_diagnostics() {
        let options = WrfProcessOptions::default();
        let names = planned_fields(&options);
        for (name, _) in PRODUCTS {
            assert!(names.iter().any(|n| n == name), "{name}");
        }
        for name in SURFACE {
            assert!(names.iter().any(|n| n == name), "{name}");
        }
        assert_eq!(planned_selectors(&options).len(), PRODUCTS.len());
        // Surface indices retain their recipe-slot names, not primitive aliases.
        assert!(names.iter().any(|n| n == "heat_index_2m"));
        assert!(names.iter().any(|n| n == "apparent_temperature_2m"));
    }
}

#[cfg(test)]
mod cyclonic_tests {
    /// Air that turns like a wheel, 0.05 1/s of vorticity, on a grid of 100 m turned by an angle: the same number at every
    /// angle, positive for a cyclone on either side of the equator.
    #[test]
    fn a_cyclone_is_positive_in_both_hemispheres_and_on_a_turned_grid() {
        let (nx, ny) = (31usize, 25usize);
        for (lat0, spin, angle) in [(35.0f64, 1.0f64, 0.0f64), (35.0, 1.0, 0.4), (-35.0, -1.0, 0.0), (-35.0, -1.0, -0.7), (35.0, -1.0, 0.4)] {
            let (s, c) = angle.sin_cos();
            let (mut u, mut v, mut lat, mut lon) = (vec![], vec![], vec![], vec![]);
            for j in 0..ny {
                for i in 0..nx {
                    // Metres along the grid's own sides, and the wind along them.
                    let (x, y) = ((i as f64 - 15.0) * 100.0, (j as f64 - 12.0) * 100.0);
                    u.push(-0.025 * spin * y);
                    v.push(0.025 * spin * x);
                    let (east, north) = (x * c - y * s, y * c + x * s);
                    lat.push(lat0 + (north / 6_370_000.0).to_degrees());
                    lon.push(-97.0 + (east / (6_370_000.0 * lat0.to_radians().cos())).to_degrees());
                }
            }
            let got = super::cyclonic((&u, &v), (&vec![s; nx * ny], &vec![c; nx * ny]), (&lat, &lon), ny, nx).unwrap();
            let want = if (lat0 > 0.0) == (spin > 0.0) { 5.0 } else { -5.0 };
            assert!((got[12 * nx + 15] - want).abs() < 0.05, "{lat0} {spin} {angle}: {}", got[12 * nx + 15]);
        }
    }
}

#[cfg(test)]
mod downward_shortwave_tests {
    use super::*;

    /// SWDOWN = GSW / (1 - ALBEDO): 600 W/m^2 absorbed under an albedo of 0.25 is 800 W/m^2 down. Missing where either
    /// is, or where the albedo is not below 1. Fails before: wbgt_2m had no shortwave without SWDOWN itself.
    #[test]
    fn downward_shortwave_from_the_net_and_the_albedo() {
        let got = swdown_from_net(&[600.0, 0.0, 300.0, f64::NAN, 100.0, 100.0], &[0.25, 0.08, 0.8, 0.1, 1.0, f64::NAN]);
        assert!((got[0] - 800.0).abs() < 1e-9);
        assert_eq!(got[1], 0.0);
        assert!((got[2] - 1500.0).abs() < 1e-9);
        assert!(got[3].is_nan() && got[4].is_nan() && got[5].is_nan());
    }
}

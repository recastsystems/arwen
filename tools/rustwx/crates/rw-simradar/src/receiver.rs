//! `receiver = "wsr88d"`: what a WSR-88D's receiver makes of the scan.
//!
//! This module reads the model atmosphere, lays out each radar's VCP 212
//! rotations and turns the polar moments that come back into the same
//! `RadarVolume` every other simulated radar uses, so the writers, the PPIs,
//! the loops and the manifest are shared. The simulation itself runs on the
//! card (`gpuwm/core/kernels/radar_receiver.cu`), in one helper process per
//! request (`receiver_command`, started by the gpuwm door): each site is one
//! JSON line in, one JSON line out, with the arrays in a work directory inside
//! the output folder that is removed when the request ends.
//!
//! There is no CPU form of the receiver: without a card the request stops and
//! says so.

use bowecho_simradar::radar_core::{
    ElevationCut, GateRange, MomentGrid, MomentStorage, MomentType, Radial, RadialStatus,
    RadarSite, RadarVolume, RayInstrumentMetadata, VcpInfo,
};
use bowecho_simradar::vcp_catalog::{DopplerPrfValue, PhysicalScanRow, Waveform};
use bowecho_simradar::wrf_radar_physics::{
    MicrophysicsCapability, air_density, bulk_sband_model_id, detect_scheme,
};
use bowecho_simradar::{SyntheticRadarConfig, WrfFile, WrfRadarFields};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Changes when the same history would give different gates.
pub const REVISION: &str = "wsr88d-receiver/v1";
const REPLY: &str = "RADAR-RECEIVER ";

const EARTH_M: f64 = 6_371_000.0;
const LIGHT_M_S: f64 = 299_792_458.0;
/// The door's S band: 2.8 GHz.
const FREQUENCY_MHZ: u32 = 2800;
const FIRST_GATE_M: i32 = 2125;
const GATE_M: i32 = 250;
/// The radar's own reach: 460 km of reflectivity, 300 km of velocity.
const REACH_M: f64 = 460_000.0;
const VELOCITY_REACH_M: f64 = 300_000.0;
/// Gates stop 70,000 ft above the antenna, as the radar's own do.
const TOP_M: f64 = 21_336.0;
/// Requirement of the WSR-88D specification: -7.5 dBZ at 50 km gives an echo
/// as strong as the receiver's noise, which is -41.5 dBZ at 1 km.
const NOISE_DBZ_1KM: f64 = -41.5;
const SNR_DB: f64 = 2.0;
const VELOCITY_SNR_DB: f64 = 3.5;
/// An overlaid echo must be 5 dB below a gate's own for its velocity to stand.
const OVERLAY_DB: f64 = 5.0;
/// Turbulence inside the beam that the model's grid does not resolve, m/s.
const TURBULENCE_M_S: f64 = 1.0;
/// Differential phase the radar itself starts from, degrees.
const SYSTEM_PHASE_DEG: f64 = 60.0;
const BEAMWIDTH_DEG: f64 = 0.95;

/// The WSR-88D's short-pulse repetition frequencies by their number, Hz.
const PRF_HZ: [f64; 8] = [321.89, 446.43, 643.78, 857.14, 1013.51, 1094.89, 1180.64, 1282.05];

struct Species {
    names: [&'static [&'static str]; 3],
}

/// Cloud water, rain, cloud ice, snow, graupel, hail: the kernel's order.
const SPECIES: [Species; 6] = [
    Species { names: [&["QCLOUD"], &["QNCLOUD", "QNDROP"], &[]] },
    Species { names: [&["QRAIN"], &["QNRAIN"], &[]] },
    Species { names: [&["QICE"], &["QNICE"], &[]] },
    Species { names: [&["QSNOW"], &["QNSNOW"], &[]] },
    Species { names: [&["QGRAUP", "QGRAUPEL"], &["QNGRAUPEL", "QNGRAUP"], &["QVGRAUPEL"]] },
    Species { names: [&["QHAIL"], &["QNHAIL"], &["QVHAIL"]] },
];

/// One history time as the card reads it: raw little-endian FP32 planes.
pub struct Scene {
    directory: PathBuf,
    species: Vec<[bool; 3]>,
    pub scheme: String,
    assumption_heavy: bool,
    /// The history's own `REFL_10CM` sets how strong each cell's echo is.
    pub own_reflectivity: bool,
}

fn write_f32(path: &Path, values: &[f32]) -> Result<(), String> {
    let mut bytes = vec![0u8; values.len() * 4];
    bytes
        .par_chunks_mut(1 << 20)
        .zip(values.par_chunks(1 << 18))
        .for_each(|(out, part)| {
            for (b, v) in out.chunks_exact_mut(4).zip(part) {
                b.copy_from_slice(&v.to_le_bytes());
            }
        });
    std::fs::write(path, bytes).map_err(|e| format!("{}: {e}", path.display()))
}

fn read_first(
    file: &WrfFile,
    time: usize,
    names: &[&str],
    expected: usize,
) -> Result<Option<Vec<f32>>, String> {
    let Some(name) = names.iter().find(|name| file.has_var(name)) else {
        return Ok(None);
    };
    let values = file.read_var(name, time).map_err(|e| format!("{name}: {e}"))?;
    if values.len() != expected {
        return Err(format!("{name} has {} values, expected {expected}", values.len()));
    }
    Ok(Some(values.par_iter().map(|v| *v as f32).collect()))
}

impl Scene {
    /// Read what the scattering needs and leave it, with the winds and heights
    /// the door has already read, in `directory`.
    pub fn read(
        path: &Path,
        time: usize,
        fields: &WrfRadarFields,
        directory: PathBuf,
    ) -> Result<Self, String> {
        let file = WrfFile::open(path).map_err(|e| e.to_string())?;
        let expected = fields.nx * fields.ny * fields.nz;
        let present: Vec<String> = SPECIES
            .iter()
            .flat_map(|s| s.names.iter().flat_map(|names| names.iter()))
            .filter(|name| file.has_var(name))
            .map(|name| (*name).to_owned())
            .collect();
        let profile = detect_scheme(file.global_attr_i32("MP_PHYSICS").ok(), &present);
        if profile.capability == MicrophysicsCapability::Unsupported {
            return Err(format!(
                "receiver_microphysics_unsupported: {} is not a set of cloud, rain, ice, snow, graupel and hail categories, so the S-band operator has no particles to scatter from; receiver = \"ideal\" draws this run's own reflectivity",
                if present.is_empty() { "a history without hydrometeors" } else { profile.name.as_str() }
            ));
        }
        std::fs::create_dir_all(&directory).map_err(|e| format!("{}: {e}", directory.display()))?;
        let put = |name: &str, values: &[f32]| write_f32(&directory.join(name), values);
        let temperature: Vec<f32> = file
            .temperature(time)
            .map_err(|e| format!("temperature: {e}"))?
            .iter()
            .map(|v| *v as f32)
            .collect();
        let pressure = file.full_pressure(time).map_err(|e| format!("pressure: {e}"))?;
        let vapour = read_first(&file, time, &["QVAPOR"], expected)?
            .unwrap_or_else(|| vec![0.0; expected]);
        if temperature.len() != expected || pressure.len() != expected {
            return Err("temperature or pressure does not match the mass grid".into());
        }
        let density: Vec<f32> = pressure
            .par_iter()
            .zip(&temperature)
            .zip(&vapour)
            .map(|((p, t), q)| air_density(*p as f32, *t, *q))
            .collect();
        drop(pressure);
        file.clear_cache();
        // The scheme's own reflectivity, where the history carries it.
        let own_reflectivity = fields.ref_source == "REFL_10CM";
        if own_reflectivity {
            put("reflectivity", &fields.dbz)?;
        }
        for (name, values) in [
            ("temperature", &temperature),
            ("density", &density),
            ("height", &fields.height_msl),
            ("u", &fields.u),
            ("v", &fields.v),
            ("w", &fields.w),
            ("terrain", &fields.terrain_m),
        ] {
            put(name, values)?;
        }
        let mut species = Vec::new();
        for (kind, row) in SPECIES.iter().enumerate() {
            let mut held = [false; 3];
            for (part, names) in row.names.iter().enumerate() {
                if part > 0 && !held[0] {
                    break;
                }
                let Some(values) = read_first(&file, time, names, expected)? else {
                    continue;
                };
                // A category the run never made costs no upload.
                if part == 0 && !values.par_iter().any(|v| *v > 0.0) {
                    break;
                }
                put(&format!("s{kind}_{part}"), &values)?;
                held[part] = true;
            }
            file.clear_cache();
            species.push(held);
        }
        Ok(Self {
            directory,
            species,
            scheme: profile.name,
            assumption_heavy: profile.assumption_heavy,
            own_reflectivity,
        })
    }

    /// Give the disk back once every radar has scanned this time.
    pub fn discard(self) {
        let _ = std::fs::remove_dir_all(&self.directory);
    }
}

/// Where each cell lies about a radar, and how far the wind's north has turned.
struct Placement {
    east: Vec<f32>,
    north: Vec<f32>,
    cos_turn: Vec<f32>,
    sin_turn: Vec<f32>,
    fit: [f64; 12],
}

fn place(fields: &WrfRadarFields, lat: f64, lon: f64) -> Option<Placement> {
    let (s1, c1) = lat.to_radians().sin_cos();
    let cells: Vec<[f64; 4]> = fields
        .lat
        .par_iter()
        .zip(&fields.lon)
        .map(|(la, lo)| {
            let (s2, c2) = f64::from(*la).to_radians().sin_cos();
            let (sd, cd) = (f64::from(*lo) - lon).to_radians().sin_cos();
            let (y, x) = (sd * c2, c1 * s2 - s1 * c2 * cd);
            let arc = y.hypot(x).atan2(s1 * s2 + c1 * c2 * cd);
            let leaves = y.atan2(x);
            let arrives = (sd * c1).atan2(s2 * c1 * cd - c2 * s1);
            [
                EARTH_M * arc * leaves.sin(),
                EARTH_M * arc * leaves.cos(),
                (arrives - leaves).cos(),
                (arrives - leaves).sin(),
            ]
        })
        .collect();
    let near: Vec<usize> = (0..cells.len())
        .filter(|&i| cells[i][0].hypot(cells[i][1]) < REACH_M * 1.1)
        .collect();
    if near.len() < 12 {
        return None;
    }
    // First guess for the kernel's Newton steps: i and j as quadratics of the
    // position in units of 100 km, least squares over cells in reach.
    let mut a = [[0.0f64; 8]; 6];
    for &c in near.iter().step_by((near.len() / 20_000).max(1)) {
        let (x, y) = (cells[c][0] * 1e-5, cells[c][1] * 1e-5);
        let basis = [1.0, x, y, x * x, x * y, y * y];
        let goal = [(c % fields.nx) as f64, (c / fields.nx) as f64];
        for (row, b) in a.iter_mut().zip(basis) {
            for k in 0..6 {
                row[k] += b * basis[k];
            }
            row[6] += b * goal[0];
            row[7] += b * goal[1];
        }
    }
    for k in 0..6 {
        let pivot = (k..6).max_by(|p, q| a[*p][k].abs().total_cmp(&a[*q][k].abs()))?;
        a.swap(k, pivot);
        if a[k][k].abs() < 1e-12 {
            return None;
        }
        for r in 0..6 {
            if r != k {
                let f = a[r][k] / a[k][k];
                for c in k..8 {
                    a[r][c] -= f * a[k][c];
                }
            }
        }
    }
    let mut fit = [0.0; 12];
    for k in 0..6 {
        fit[k] = a[k][6] / a[k][k];
        fit[6 + k] = a[k][7] / a[k][k];
    }
    let part = |k: usize| cells.par_iter().map(|c| c[k] as f32).collect::<Vec<_>>();
    Some(Placement { east: part(0), north: part(1), cos_turn: part(2), sin_turn: part(3), fit })
}

/// One rotation, in the numbers the card and the Level II radials need.
struct Cut {
    elevation: f32,
    super_resolution: bool,
    reflectivity: bool,
    velocity: bool,
    surveillance_hz: f64,
    surveillance_pulses: f64,
    doppler_hz: f64,
    doppler_pulses: f64,
    sz2: bool,
    period_s: f64,
}

fn unambiguous_m(prf: f64) -> f64 {
    LIGHT_M_S / (2.0 * prf)
}

impl Cut {
    fn from_row(row: &PhysicalScanRow) -> Result<Self, String> {
        let prf = |code: u8| {
            PRF_HZ
                .get(usize::from(code).wrapping_sub(1))
                .copied()
                .ok_or_else(|| format!("VCP 212 names PRF {code}, which has no frequency here"))
        };
        let doppler = row.doppler_prfs.iter().find(|cell| cell.is_default);
        let (doppler_hz, doppler_pulses) = match doppler.map(|c| (c.code, c.value)) {
            Some((code, DopplerPrfValue::PulseCount(count))) => (prf(code)?, f64::from(count)),
            Some(_) => return Err("VCP 212 default Doppler cell carries no pulse count".into()),
            None => (0.0, 0.0),
        };
        let (surveillance_hz, surveillance_pulses) = match row.surveillance_prf {
            Some(s) => (prf(s.code)?, f64::from(s.pulse_count)),
            None => (0.0, 0.0),
        };
        Ok(Self {
            elevation: row.elevation_deg,
            super_resolution: matches!(
                row.waveform,
                Waveform::Sz2ContiguousSurveillance | Waveform::Sz2ContiguousDoppler
            ),
            reflectivity: row.moments.has_reflectivity(),
            velocity: row.moments.has_velocity(),
            surveillance_hz,
            surveillance_pulses,
            doppler_hz,
            doppler_pulses,
            sz2: row.waveform == Waveform::Sz2ContiguousDoppler,
            period_s: f64::from(row.source_period_seconds),
        })
    }

    fn rays(&self) -> usize {
        if self.super_resolution { 720 } else { 360 }
    }

    fn gates(&self, reach: f64) -> usize {
        let ae = EARTH_M * 4.0 / 3.0;
        let sin = f64::from(self.elevation).to_radians().sin();
        (0..)
            .map(|g| f64::from(FIRST_GATE_M) + f64::from(GATE_M) * f64::from(g))
            .take_while(|r| {
                *r <= reach && (r * r + ae * ae + 2.0 * r * ae * sin).sqrt() - ae <= TOP_M
            })
            .count()
            .max(1)
    }

    fn sampled_gates(&self) -> usize {
        self.gates(REACH_M)
    }

    /// Reflectivity ends where the pulses that measure it become ambiguous.
    fn reflectivity_gates(&self) -> usize {
        let prf = if self.surveillance_hz > 0.0 { self.surveillance_hz } else { self.doppler_hz };
        self.gates(REACH_M.min(unambiguous_m(prf)))
    }

    fn velocity_gates(&self) -> usize {
        let own = self.gates(VELOCITY_REACH_M);
        if self.reflectivity { own.min(self.reflectivity_gates()) } else { own }
    }

    fn nyquist(&self) -> f64 {
        let prf = if self.velocity { self.doppler_hz } else { self.surveillance_hz };
        wavelength_m() * prf / 4.0
    }
}

/// The rotations of VCP 212 in the order the antenna makes them.
fn vcp212() -> Result<Vec<Cut>, String> {
    crate::request::Config::default()
        .native()
        .physical_scan_legs()
        .iter()
        .map(|leg| Cut::from_row(leg.source_row.ok_or("receiver wsr88d scans VCP 212 rows only")?))
        .collect()
}

/// What one volume amounts to, for the memory and disk estimates.
pub struct Totals {
    pub cuts: u64,
    pub widest_rays: u64,
    pub widest_gates: u64,
    pub beam_points: u64,
    pub rays: u64,
    pub bins: u64,
    /// Gate values written: four moments of a reflectivity rotation, two of a
    /// Doppler one.
    pub values: u64,
}

pub fn totals() -> Result<Totals, String> {
    let cuts = vcp212()?;
    let sum = |f: &dyn Fn(&Cut) -> usize| cuts.iter().map(f).sum::<usize>() as u64;
    let widest = |f: &dyn Fn(&Cut) -> usize| cuts.iter().map(f).max().unwrap_or(0) as u64;
    Ok(Totals {
        cuts: cuts.len() as u64,
        widest_rays: widest(&Cut::rays),
        widest_gates: widest(&Cut::sampled_gates),
        beam_points: 15,
        rays: sum(&Cut::rays),
        bins: sum(&|c| c.rays() * c.sampled_gates()),
        values: sum(&|c| {
            let reflectivity = if c.reflectivity { 4 * c.reflectivity_gates() } else { 0 };
            let velocity = if c.velocity { 2 * c.velocity_gates() } else { 0 };
            c.rays() * (reflectivity + velocity)
        }),
    })
}

fn wavelength_m() -> f64 {
    LIGHT_M_S / (f64::from(FREQUENCY_MHZ) * 1e6)
}

/// Beam points: Gauss-Hermite nodes of the two-way Gaussian pattern, three in
/// azimuth and five in elevation, as offset and weight pairs in degrees. The
/// azimuth pattern is widened by the antenna's turn during a radial: 0.95
/// degrees becomes 1.02 for half-degree radials and 1.38 for one-degree ones.
fn quadrature(beamwidth: f64, super_resolution: bool) -> Vec<f64> {
    let sigma = |width: f64| width / (4.0 * std::f64::consts::LN_2.sqrt());
    let turned = beamwidth.hypot(if super_resolution { 0.37 } else { 1.0 });
    let az = sigma(turned) * 3.0f64.sqrt();
    let el = sigma(beamwidth);
    let (near, far) = (1.355_626_18 * el, 2.856_970_01 * el);
    vec![
        -az, 1.0 / 6.0, 0.0, 2.0 / 3.0, az, 1.0 / 6.0,
        -far, 0.011_257_411, -near, 0.222_075_922, 0.0, 8.0 / 15.0,
        near, 0.222_075_922, far, 0.011_257_411,
    ]
}

/// The helper process that holds the card, and its work directory.
pub struct Card {
    link: Mutex<Option<(Child, ChildStdin, BufReader<ChildStdout>)>>,
    command: Vec<String>,
    pub directory: PathBuf,
    next: AtomicUsize,
}

impl Card {
    pub fn new(command: &[String], outdir: &Path) -> Result<Self, String> {
        if command.is_empty() {
            return Err("receiver_command is missing: receiver = \"wsr88d\" is computed on the card by gpuwm; start it with gpuwm simulated-radar or a forecast's [simulated_radar] table".into());
        }
        // A run that was killed leaves its work directory; the caller holds
        // this output folder's lock, so none of them is in use.
        for entry in std::fs::read_dir(outdir.join("radar")).into_iter().flatten().flatten() {
            if entry.file_name().to_string_lossy().starts_with(".receiver-") {
                let _ = std::fs::remove_dir_all(entry.path());
            }
        }
        Ok(Self {
            link: Mutex::new(None),
            command: command.to_vec(),
            directory: outdir.join("radar").join(format!(".receiver-{}", std::process::id())),
            next: AtomicUsize::new(0),
        })
    }

    pub fn scene_directory(&self) -> PathBuf {
        self.directory.join(format!("scene-{}", self.next.fetch_add(1, Ordering::Relaxed)))
    }

    fn ask(&self, plan: &Path) -> Result<Value, String> {
        let mut link = self.link.lock().map_err(|_| "the radar card process is lost")?;
        if link.is_none() {
            let mut child = Command::new(&self.command[0])
                .args(&self.command[1..])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .map_err(|e| format!("start {}: {e}", self.command[0]))?;
            let input = child.stdin.take().ok_or("radar card process has no input")?;
            let output = BufReader::new(child.stdout.take().ok_or("radar card process has no output")?);
            *link = Some((child, input, output));
        }
        let (_, input, output) = link.as_mut().ok_or("the radar card process is lost")?;
        let sent = writeln!(input, "{}", plan.display()).and_then(|()| input.flush());
        let mut line = String::new();
        loop {
            line.clear();
            let read = output.read_line(&mut line).map_err(|e| e.to_string())?;
            if read == 0 {
                return Err(format!(
                    "the radar card process ended before it answered{}; its own message is above",
                    sent.as_ref().err().map(|e| format!(" ({e})")).unwrap_or_default()
                ));
            }
            // Anything a library prints is not an answer.
            if let Some(reply) = line.strip_prefix(REPLY) {
                let reply: Value = serde_json::from_str(reply).map_err(|e| e.to_string())?;
                return match reply["error"].as_str() {
                    Some(error) => Err(error.to_owned()),
                    None => Ok(reply),
                };
            }
        }
    }
}

impl Drop for Card {
    fn drop(&mut self) {
        if let Ok(mut link) = self.link.lock() {
            if let Some((mut child, input, output)) = link.take() {
                drop(input); // end of input ends the helper
                drop(output);
                let _ = child.wait();
            }
        }
        let _ = std::fs::remove_dir_all(&self.directory);
    }
}

fn seed(site: &str, time: chrono::DateTime<chrono::Utc>) -> u32 {
    // FNV-1a over the site and valid time: another radar or another frame draws
    // other noise, the same request the same noise.
    format!("{site}{}", time.timestamp())
        .bytes()
        .fold(0x811c_9dc5u32, |h, b| (h ^ u32::from(b)).wrapping_mul(0x0100_0193))
}

fn grid(moment: MomentType, gates: usize, rays: usize, scale: f32, offset: f32, storage: MomentStorage) -> MomentGrid {
    MomentGrid {
        moment,
        gate_range: GateRange { first_gate_m: FIRST_GATE_M, gate_spacing_m: GATE_M, gate_count: gates },
        scale,
        offset,
        nodata: Some(0),
        range_folded: Some(1),
        radial_indices: (0..rays).collect(),
        storage,
    }
}

/// Scan one radar. `config` carries the site; its scan comes from VCP 212.
pub fn scan(
    card: &Card,
    scene: &Scene,
    fields: &WrfRadarFields,
    valid: chrono::DateTime<chrono::Utc>,
    config: &SyntheticRadarConfig,
    beamwidth: Option<f64>,
) -> Result<RadarVolume, String> {
    let lat = config.site_lat_deg.ok_or("simulated radar lacks a latitude")?;
    let lon = config.site_lon_deg.ok_or("simulated radar lacks a longitude")?;
    let cuts = vcp212()?;
    let place = place(fields, lat, lon)
        .ok_or_else(|| format!("{} is more than 460 km from every cell of this domain", config.site_id))?;
    // A model hill smoother or higher than the real one must not bury the
    // antenna: it stands at least 10 m above the ground the model has there.
    let ground = place
        .east
        .iter()
        .zip(&place.north)
        .map(|(e, n)| e.hypot(*n))
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .filter(|(_, d)| f64::from(*d) < 2.0 * fields.dx_m.unwrap_or(3000.0))
        .map(|(c, _)| f64::from(fields.terrain_m[c]))
        .filter(|h| h.is_finite());
    let mut antenna = config
        .antenna_msl_m
        .or(ground.map(|g| g + 20.0))
        .ok_or("simulated radar lacks an antenna height")?;
    if let Some(ground) = ground {
        antenna = antenna.max(ground + 10.0);
    }

    let site_dir = card.directory.join(format!("site-{}", card.next.fetch_add(1, Ordering::Relaxed)));
    std::fs::create_dir_all(&site_dir).map_err(|e| format!("{}: {e}", site_dir.display()))?;
    for (name, values) in [
        ("east", &place.east),
        ("north", &place.north),
        ("cos_turn", &place.cos_turn),
        ("sin_turn", &place.sin_turn),
    ] {
        write_f32(&site_dir.join(name), values)?;
    }
    let beamwidth = beamwidth.unwrap_or(BEAMWIDTH_DEG);
    let lambda = wavelength_m();
    let plan_cuts: Vec<Value> = cuts
        .iter()
        .map(|cut| {
            let doppler_only = cut.surveillance_hz <= 0.0;
            json!({
                "elevation_deg": cut.elevation, "rays": cut.rays(),
                "gates": cut.sampled_gates(),
                "reflectivity_gates": if cut.reflectivity {cut.reflectivity_gates()} else {0},
                "velocity_gates": if cut.velocity {cut.velocity_gates()} else {0},
                "trip_gates": if cut.velocity {(unambiguous_m(cut.doppler_hz) / f64::from(GATE_M)).round() as usize} else {1_000_000},
                "sz2": cut.sz2,
                "surveillance_prt_s": if doppler_only {1.0 / cut.doppler_hz} else {1.0 / cut.surveillance_hz},
                "surveillance_pulses": if doppler_only {cut.doppler_pulses} else {cut.surveillance_pulses},
                "doppler_prt_s": if cut.velocity {1.0 / cut.doppler_hz} else {1.0 / cut.surveillance_hz},
                "doppler_pulses": if cut.velocity {cut.doppler_pulses} else {cut.surveillance_pulses},
                "reflectivity_from_doppler": cut.velocity && cut.reflectivity,
                "quadrature": quadrature(beamwidth, cut.super_resolution),
            })
        })
        .collect();
    let plan = json!({
        "schema": "radar-receiver.plan/v1", "revision": REVISION,
        "scene": scene.directory, "site": site_dir, "output": site_dir.join("moments"),
        "shape": [fields.nz, fields.ny, fields.nx],
        "species": scene.species, "assumption_heavy": scene.assumption_heavy,
        "model_reflectivity": scene.own_reflectivity,
        "fit": place.fit, "antenna_m": antenna, "reach_m": REACH_M,
        "terrain_skip_m": (2.0 * fields.dx_m.unwrap_or(1000.0)).max(1000.0),
        "first_gate_m": FIRST_GATE_M, "gate_m": GATE_M, "wavelength_m": lambda,
        "noise_dbz_1km": NOISE_DBZ_1KM, "snr_db": SNR_DB, "velocity_snr_db": VELOCITY_SNR_DB,
        "overlay_db": OVERLAY_DB, "turbulence_m_s": TURBULENCE_M_S,
        "system_phase_deg": SYSTEM_PHASE_DEG,
        "seed": seed(&config.site_id, valid), "cuts": plan_cuts,
    });
    let plan_path = site_dir.join("plan.json");
    std::fs::write(&plan_path, serde_json::to_vec(&plan).map_err(|e| e.to_string())?)
        .map_err(|e| format!("{}: {e}", plan_path.display()))?;
    card.ask(&plan_path).map_err(|e| format!("{}: {e}", config.site_id))?;
    let bytes = std::fs::read(site_dir.join("moments")).map_err(|e| e.to_string())?;
    let _ = std::fs::remove_dir_all(&site_dir);

    let mut volume = RadarVolume::new(
        RadarSite {
            id: config.site_id.clone(),
            name: config.site_name.clone(),
            latitude_deg: Some(lat as f32),
            longitude_deg: Some(lon as f32),
            elevation_m: Some(antenna as f32),
        },
        valid,
    );
    volume.vcp = Some(VcpInfo { pattern: 212 });
    volume.metadata.scan_name = Some("VCP 212".into());
    volume.metadata.radar_frequency_mhz = Some(FREQUENCY_MHZ);
    volume.metadata.beam_width_h_deg = Some(beamwidth as f32);
    volume.metadata.beam_width_v_deg = Some(beamwidth as f32);
    volume.metadata.pulse_width_us = Some(1.57);
    volume.metadata.forward_operator = Some("WOOF WSR-88D receiver".into());
    volume.metadata.forward_operator_config = Some(REVISION.into());
    volume.metadata.microphysics_scheme = Some(scene.scheme.clone());
    volume.metadata.scattering_model = Some(bulk_sband_model_id().into());

    let mut at = 0usize;
    let mut take = |count: usize| -> Result<Vec<u8>, String> {
        let part = bytes.get(at..at + count).ok_or("the card returned a short volume")?.to_vec();
        at += count;
        Ok(part)
    };
    let mut start_s = 0.0;
    for (index, cut) in cuts.iter().enumerate() {
        let rays = cut.rays();
        let step = 360.0 / rays as f64;
        let mut out = ElevationCut::new(cut.elevation, u8::try_from(index + 1).ok());
        let nyquist = cut.nyquist();
        let prf = if cut.velocity { cut.doppler_hz } else { cut.surveillance_hz };
        let pulses = if cut.velocity { cut.doppler_pulses } else { cut.surveillance_pulses };
        for ray in 0..rays {
            out.radials.push(Radial {
                azimuth_deg: ((ray as f64 + 0.5) * step) as f32,
                elevation_deg: cut.elevation,
                time_offset_ms: ((start_s + cut.period_s * ray as f64 / rays as f64) * 1000.0).round() as i32,
                gate_range: GateRange {
                    first_gate_m: FIRST_GATE_M,
                    gate_spacing_m: GATE_M,
                    gate_count: if cut.reflectivity { cut.reflectivity_gates() } else { cut.velocity_gates() },
                },
                nyquist_velocity_mps: Some(nyquist as f32),
                radial_status: Some(match (ray, index) {
                    (0, 0) => RadialStatus::StartVolume,
                    (0, _) => RadialStatus::StartElevation,
                    (r, i) if r + 1 == rays && i + 1 == cuts.len() => RadialStatus::EndVolume,
                    (r, _) if r + 1 == rays => RadialStatus::EndElevation,
                    _ => RadialStatus::Intermediate,
                }),
            });
            out.ray_instrument_metadata.push(RayInstrumentMetadata {
                prt_s: Some((1.0 / prf) as f32),
                unambiguous_range_km: Some((unambiguous_m(prf) / 1000.0) as f32),
                pulse_count: Some(pulses as u32),
                independent_samples: None,
            });
        }
        start_s += cut.period_s;
        let mut add = |g: MomentGrid| out.moments.insert(g.moment.clone(), g);
        if cut.reflectivity {
            let gates = cut.reflectivity_gates();
            let n = gates * rays;
            add(grid(MomentType::Reflectivity, gates, rays, 2.0, 66.0, MomentStorage::U8(take(n)?)));
            add(grid(MomentType::DifferentialReflectivity, gates, rays, 16.0, 128.0, MomentStorage::U8(take(n)?)));
            add(grid(MomentType::CorrelationCoefficient, gates, rays, 300.0, -60.5, MomentStorage::U8(take(n)?)));
            let phase = take(2 * n)?.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
            add(grid(MomentType::DifferentialPhase, gates, rays, 2.8361, 2.0, MomentStorage::U16(phase)));
        }
        if cut.velocity {
            let gates = cut.velocity_gates();
            let n = gates * rays;
            add(grid(MomentType::Velocity, gates, rays, 2.0, 129.0, MomentStorage::U8(take(n)?)));
            add(grid(MomentType::SpectrumWidth, gates, rays, 2.0, 129.0, MomentStorage::U8(take(n)?)));
        }
        volume.cuts.push(out);
    }
    if at != bytes.len() {
        return Err("the card returned a longer volume than the scan plan".into());
    }
    Ok(volume)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vcp_212_has_split_cuts_batch_cuts_and_the_radars_own_ambiguities() {
        let cuts = vcp212().unwrap();
        assert_eq!(cuts.len(), 17);
        // 0.5, 0.9 and 1.3 degrees twice: long pulses' reach, then velocity.
        for pair in cuts[..6].chunks(2) {
            assert!(pair[0].reflectivity && !pair[0].velocity && pair[0].super_resolution);
            assert!(!pair[1].reflectivity && pair[1].velocity && pair[1].sz2);
            assert_eq!((pair[0].rays(), pair[1].rays()), (720, 720));
        }
        assert!(cuts[6..].iter().all(|c| c.reflectivity && c.velocity && c.rays() == 360));
        assert_eq!(cuts[0].reflectivity_gates(), 1832); // 2.125 to 459.875 km
        assert_eq!(cuts[1].velocity_gates(), 1192); // 2.125 to 299.875 km
        assert!((cuts[1].nyquist() - 29.31).abs() < 0.02);
        assert!((unambiguous_m(cuts[1].doppler_hz) - 136_905.0).abs() < 50.0);
        let t = totals().unwrap();
        assert_eq!((t.cuts, t.widest_rays, t.widest_gates), (17, 720, 1832));
        // Four moments to 460 km and two to 300 km, three times over, are the most of it.
        assert!(t.values > 3 * 720 * (4 * 1335 + 2 * 1192) as u64 && t.values < 40_000_000);
        // Every cut stops 70,000 ft above the antenna.
        assert!(cuts.windows(2).all(|c| c[1].sampled_gates() <= c[0].sampled_gates()));
        assert!(cuts[16].sampled_gates() < 260);
    }

    #[test]
    fn beam_weights_are_a_unit_gaussian() {
        for wide in [false, true] {
            let q = quadrature(0.95, wide);
            for (part, width) in [(&q[..6], 0.95f64.hypot(if wide { 0.37 } else { 1.0 })), (&q[6..], 0.95)] {
                let sum: f64 = part.chunks(2).map(|p| p[1]).sum();
                let spread: f64 = part.chunks(2).map(|p| p[1] * p[0] * p[0]).sum();
                assert!((sum - 1.0).abs() < 1e-6);
                let sigma = width / (4.0 * std::f64::consts::LN_2.sqrt());
                assert!((spread.sqrt() / sigma - 1.0).abs() < 1e-5);
            }
        }
        assert!((0.95f64.hypot(0.37) - 1.02).abs() < 0.005 && (0.95f64.hypot(1.0) - 1.38).abs() < 0.005);
    }

    #[test]
    fn noise_differs_between_radars_and_frames_and_repeats() {
        let t = chrono::DateTime::from_timestamp(1_716_325_200, 0).unwrap();
        assert_eq!(seed("KDMX", t), seed("KDMX", t));
        assert_ne!(seed("KDMX", t), seed("KOAX", t));
        assert_ne!(seed("KDMX", t), seed("KDMX", t + chrono::Duration::minutes(15)));
    }

    #[test]
    fn a_request_without_the_card_command_is_refused_by_name() {
        let error = Card::new(&[], Path::new("out")).err().unwrap();
        assert!(error.starts_with("receiver_command is missing"));
    }
}

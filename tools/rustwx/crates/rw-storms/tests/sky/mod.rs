//! Made-up forecasts for the tests: rotating updrafts that move on straight lines through a sheared wind.
#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use netcdf_writer::{AttrValue, NcFormat, NcType, NcWriter, Schema, VarData};
use rw_storms::fields::{iso, parse_time};
use serde_json::{Value, json};

pub const KM: f64 = 111.2;
pub const START: &str = "2023-05-01T18:00:00Z";
const TOP_M: f64 = 13_000.0;

/// How the files have the maxima of every step.
#[derive(Clone, Copy, PartialEq)]
pub enum Maxima {
    None,
    /// Of cyclones, on both halves of the globe.
    Cyclones,
    /// Of what turns against the clock, everywhere.
    AgainstTheClock,
}

#[derive(Clone, Copy)]
pub struct Storm {
    /// Minutes from the forecast's start.
    pub from: f64,
    pub to: f64,
    /// km east and north of the grid's middle, at `from`.
    pub at: (f64, f64),
    pub motion: (f64, f64),
    /// Strongest wind around it, m/s, 3 km from the middle; positive: against the clock.
    pub spin: f64,
    /// Strongest updraft, m/s.
    pub updraft: f64,
}

impl Storm {
    pub fn place(&self, minute: f64) -> (f64, f64) {
        let s = 60.0 * (minute - self.from) / 1000.0;
        (self.at.0 + self.motion.0 * s, self.at.1 + self.motion.1 * s)
    }
    /// It grows and fades within ten minutes.
    fn part(&self, minute: f64) -> f64 {
        ((minute - self.from).min(self.to - minute) / 10.0 + 0.1).clamp(0.0, 1.0)
    }
}

pub const RING_KM: f64 = 3.0;

/// The grid and the storms of a forecast.
#[derive(Clone)]
pub struct Sky {
    pub dx_m: f64,
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub middle: (f64, f64),
    pub storms: Vec<Storm>,
    pub maxima: Maxima,
    /// The wind at the ground, and what is added to it 6 km up.
    pub wind: ((f64, f64), (f64, f64)),
    /// Where the middle of a grid that moves is, km from `middle`, at a minute.
    pub moves: Option<fn(f64) -> (f64, f64)>,
    pub domain: usize,
    pub holes: bool,
}

pub fn storm(from: f64, to: f64, at: (f64, f64)) -> Storm {
    Storm { from, to, at, motion: (8.0, 2.0), spin: 20.0, updraft: 30.0 }
}

impl Sky {
    pub fn new(dx_m: f64, width_km: f64, storms: Vec<Storm>) -> Sky {
        let cells = (width_km * 1000.0 / dx_m).round() as usize;
        Sky {
            dx_m,
            nx: cells + 4,
            ny: cells,
            nz: 14,
            middle: (35.0, -97.0),
            storms,
            maxima: Maxima::Cyclones,
            wind: ((-4.0, 6.0), (24.0, 2.0)),
            moves: None,
            domain: 1,
            holes: false,
        }
    }

    /// Degrees of a place so many km east and north of the middle.
    pub fn latlon(&self, km: (f64, f64)) -> (f64, f64) {
        let lat = self.middle.0 + km.1 / KM;
        let lon = self.middle.1 + km.0 / (KM * self.middle.0.to_radians().cos());
        (lat, (lon + 180.0).rem_euclid(360.0) - 180.0)
    }

    /// km between a place and where a storm is.
    pub fn off(&self, storm: &Storm, minute: f64, lat: f64, lon: f64) -> f64 {
        let (a, b) = self.latlon(storm.place(minute));
        let east = (lon - b + 180.0).rem_euclid(360.0) - 180.0;
        ((lat - a) * KM).hypot(east * KM * a.to_radians().cos())
    }

    fn corner(&self, minute: f64) -> (f64, f64) {
        let middle = self.moves.map_or((0.0, 0.0), |at| at(minute));
        let dx = self.dx_m / 1000.0;
        (middle.0 - (self.nx - 1) as f64 / 2.0 * dx, middle.1 - (self.ny - 1) as f64 / 2.0 * dx)
    }

    /// The file of one minute.
    pub fn write(&self, folder: &Path, minute: f64) -> PathBuf {
        let time = iso(parse_time(START).unwrap() + 60.0 * minute);
        let name = format!("wrfout_d{:02}_{}", self.domain, time.trim_end_matches('Z').replace(':', "_").replace('T', "_"));
        let path = folder.join(name);
        let (nx, ny, nz, dx) = (self.nx, self.ny, self.nz, self.dx_m / 1000.0);
        let corner = self.corner(minute);
        let at = |i: f64, j: f64| (corner.0 + i * dx, corner.1 + j * dx);
        let height = |k: f64| TOP_M * (k / nz as f64).powf(1.3);
        let lift = |z: f64| (std::f64::consts::PI * z / TOP_M).sin();
        let south = self.middle.0 < 0.0;
        // Around each storm: (the wind around it at a distance, the updraft)
        let around = |x: f64, y: f64, s: &Storm| {
            let (p, part) = (s.place(minute), s.part(minute));
            let (e, n) = (x - p.0, y - p.1);
            let r2 = (e * e + n * n) / (RING_KM * RING_KM);
            let turn = part * s.spin / RING_KM * (0.5 * (1.0 - r2)).exp();
            (-turn * n, turn * e, part * s.updraft * (-0.5 * r2).exp(), 2.0 * turn / 1000.0 * (1.0 - 0.5 * r2))
        };
        let alive: Vec<&Storm> = self.storms.iter().filter(|s| s.part(minute) > 0.0).collect();
        let wind = |x: f64, y: f64, z: f64| {
            let up = (z / 6000.0).min(1.5);
            let mut uv = (self.wind.0.0 + up * self.wind.1.0, self.wind.0.1 + up * self.wind.1.1);
            for s in &alive {
                let a = around(x, y, s);
                uv.0 += a.0;
                uv.1 += a.1;
            }
            uv
        };

        let mut schema = Schema::new(NcFormat::Offset64);
        let t = schema.def_dim("Time", 0, true).unwrap();
        let mut dim = |name: &str, n: usize| schema.def_dim(name, n, false).unwrap();
        let (x, y, z) = (dim("west_east", nx), dim("south_north", ny), dim("bottom_top", nz));
        let (xs, ys, zs) = (dim("west_east_stag", nx + 1), dim("south_north_stag", ny + 1), dim("bottom_top_stag", nz + 1));
        schema.put_global_attr("DX", AttrValue::Floats(vec![self.dx_m as f32])).unwrap();
        let mut all: Vec<(usize, Vec<f32>)> = Vec::new();
        let mut put = |name: &str, dims: &[usize], v: Vec<f32>| {
            let id = schema.def_var(name, NcType::Float, dims).unwrap();
            all.push((id, v));
        };
        let plane = |of: &dyn Fn(f64, f64) -> f64| -> Vec<f32> {
            (0..nx * ny).map(|n| at((n % nx) as f64, (n / nx) as f64)).map(|(x, y)| of(x, y) as f32).collect()
        };
        put("XLAT", &[t, y, x], plane(&|x, y| self.latlon((x, y)).0));
        put("XLONG", &[t, y, x], plane(&|x, y| self.latlon((x, y)).1));
        let ground = 300.0;
        put("PHB", &[t, zs, y, x], (0..=nz).flat_map(|k| vec![(9.81 * (ground + height(k as f64))) as f32; nx * ny]).collect());
        put("PH", &[t, zs, y, x], vec![0.0; (nz + 1) * nx * ny]);
        let middle = |k: usize| 0.5 * (height(k as f64) + height(k as f64 + 1.0));
        let u: Vec<f32> = (0..nz)
            .flat_map(|k| (0..ny * (nx + 1)).map(move |n| (k, n)))
            .map(|(k, n)| {
                let (x, y) = at((n % (nx + 1)) as f64 - 0.5, (n / (nx + 1)) as f64);
                wind(x, y, middle(k)).0 as f32
            })
            .collect();
        let v: Vec<f32> = (0..nz)
            .flat_map(|k| (0..(ny + 1) * nx).map(move |n| (k, n)))
            .map(|(k, n)| {
                let (x, y) = at((n % nx) as f64, (n / nx) as f64 - 0.5);
                wind(x, y, middle(k)).1 as f32
            })
            .collect();
        let up = plane(&|x, y| alive.iter().map(|s| around(x, y, s).2).sum());
        let mut w: Vec<f32> = (0..=nz).flat_map(|k| up.iter().map(move |v| v * lift(height(k as f64)) as f32)).collect();
        let mut u = u;
        if self.holes {
            // Not a number in a corner of the grid, and in one cell beside the first storm
            let p = self.storms[0].place(minute);
            let (i, j) = (((p.0 - corner.0) / dx) as usize + 6, ((p.1 - corner.1) / dx) as usize);
            for k in 0..nz {
                w[k * nx * ny + j * nx + i] = f32::NAN;
                for n in 0..30 {
                    u[k * ny * (nx + 1) + n * (nx + 1) + n] = f32::NAN;
                }
            }
        }
        put("U", &[t, z, y, xs], u);
        put("V", &[t, z, ys, x], v);
        put("W", &[t, zs, y, x], w);
        let echo = plane(&|x, y| alive.iter().map(|s| 55.0 * (around(x + 2.0, y - 2.0, s).2 / s.updraft)).sum::<f64>().min(60.0));
        put("REFL_10CM", &[t, z, y, x], (0..nz).flat_map(|_| echo.clone()).collect());
        put("T", &[t, z, y, x], vec![5.0; nz * nx * ny]);
        put("QVAPOR", &[t, z, y, x], vec![0.012; nz * nx * ny]);
        if self.maxima != Maxima::None {
            let sense = if south && self.maxima == Maxima::Cyclones { -1.0 } else { 1.0 };
            let deep = |from: f64, to: f64| {
                let mean = (0..10).map(|n| lift(from + (to - from) * (n as f64 + 0.5) / 10.0)).sum::<f64>() / 10.0;
                plane(&|x, y| {
                    let (up, spin) = alive.iter().map(|s| around(x, y, s)).fold((0.0, 0.0), |a, s| (a.0 + s.2, a.1 + s.3));
                    (1.1 * sense * up * spin * mean * (to - from)).max(0.0)
                })
            };
            put("UP_HELI_MAX", &[t, y, x], deep(2000.0, 5000.0));
            put("UP_HELI_MAX03", &[t, y, x], deep(0.0, 3000.0));
            put("W_UP_MAX", &[t, y, x], up.iter().map(|v| 1.05 * v).collect());
        }
        let mut file = NcWriter::create(&path, schema).unwrap();
        for (id, v) in &all {
            file.write_record(0, *id, VarData::F32(v)).unwrap();
        }
        file.finish().unwrap();
        path
    }

    pub fn files(&self, folder: &Path, minutes: &[f64]) -> Vec<PathBuf> {
        std::thread::scope(|scope| {
            let parts: Vec<_> = minutes.chunks(minutes.len().div_ceil(6)).map(|part| {
                scope.spawn(move || part.iter().map(|m| self.write(folder, *m)).collect::<Vec<_>>())
            }).collect();
            parts.into_iter().flat_map(|p| p.join().unwrap()).collect()
        })
    }
}

pub fn every(step: f64, to: f64) -> Vec<f64> {
    (0..=(to / step) as usize).map(|n| step * n as f64).collect()
}

pub fn minute_of(time: &Value) -> f64 {
    (parse_time(time.as_str().unwrap()).unwrap() - parse_time(START).unwrap()) / 60.0
}

pub fn stamp(minute: f64) -> String {
    iso(parse_time(START).unwrap() + 60.0 * minute)
}

/// A folder that goes with the test.
pub struct Folder(pub PathBuf);

impl Folder {
    pub fn new() -> Folder {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!("rw-storms-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        std::fs::create_dir_all(&path).unwrap();
        Folder(path)
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub fn find(files: &[PathBuf], more: Value) -> Result<Value, String> {
    let mut request = json!({ "do": "find", "files": files, "domain": 1, "edge_km": 15.0 });
    for (key, value) in more.as_object().into_iter().flatten() {
        request[key] = value.clone();
    }
    rw_storms::find::run(&request)
}

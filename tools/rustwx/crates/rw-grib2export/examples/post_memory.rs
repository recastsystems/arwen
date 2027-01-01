//! Exercise the complete set of GPU passes used by the field-set exporter.
//! Build this example against each revision and compare the "digest" lines.
//! Default workload: 1800 x 1060 x 60 columns, 37 output pressure levels.
//! Input generation, output hashing and GRIB encoding are outside the timers.
//! Run under a process GPU memory sampler on an otherwise idle device.

#[cfg(not(any(windows, target_os = "linux")))]
fn main() {
    panic!("requires a platform with GPU post-processing");
}

#[cfg(any(windows, target_os = "linux"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::time::Instant;

    use rayon::prelude::*;
    use rw_grib2export::rrfs_gpu::{RrfsGpu, S_COUNT, V_COUNT};
    use rw_post::group_e::{GustMethod, Options};
    use rw_post::history::Frame;
    use rw_post::hybrid::CoefficientSource;
    use rw_post::solar::{SolarFrame, UtcTime};
    use rw_post::state::{MassInput as I, MassState as M, Shape, StateInputs};
    use rw_post::surface::{SurfaceField as F, SurfaceInput as S, SurfaceInputs, SurfaceOptions};
    use rw_post::{group_d, group_e, plev, severe};
    use sha2::{Digest, Sha256};

    fn report(name: &str, start: Instant, planes: &[&[f32]]) {
        println!("seconds {name} {:.6}", start.elapsed().as_secs_f64());
        let mut hash = Sha256::new();
        let mut words = 0usize;
        // Hash ordered fixed-size blocks in parallel so comparison includes
        // every bit of the large state volumes without saving them to disk.
        for plane in planes {
            let blocks: Vec<_> = plane
                .par_chunks(1 << 18)
                .map(|v| {
                    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                    Sha256::digest(bytes)
                })
                .collect();
            words += plane.len();
            for block in blocks {
                hash.update(block);
            }
        }
        println!("digest {name} {words} {:x}", hash.finalize());
    }

    let dims = std::env::args().skip(1).map(|v| v.parse::<usize>()).collect::<Result<Vec<_>, _>>()?;
    let (nx, ny, nz) = match dims.as_slice() {
        [] => (1800, 1060, 60),
        &[nx, ny, nz] if nx > 1 && ny > 1 && (3..=160).contains(&nz) => (nx, ny, nz),
        _ => return Err("usage: post_memory [NX NY NZ]".into()),
    };
    let shape = Shape { nx, ny, nz };
    let n = shape.ncell();
    let vol = shape.mass_volume();
    println!("synthetic {nx} {ny} {nz} pid {}", std::process::id());

    // Vary terrain in both axes, including elevations below sea level,
    // missing cells and pressure surfaces intersecting terrain throughout.
    let hgt: Vec<f32> = (0..n)
        .into_par_iter()
        .map(|i| {
            let x = (i % nx) as f32 * 0.017;
            let y = (i / nx) as f32 * 0.023;
            1600.0 + 1070.0 * x.sin() + 610.0 * y.cos()
        })
        .collect();
    let psfc: Vec<f32> = hgt.iter().map(|&z| 101300. * (-z / 8300.).exp()).collect();
    let p_top = 5000.;
    let eta = |k: f32| (1. - k / nz as f32).powi(2);
    let mut mass = vec![0.; I::COUNT * vol];
    mass.par_chunks_mut(n).enumerate().for_each(|(q, dst)| {
        let k = q % nz;
        let f = (k as f32 + 0.5) / nz as f32;
        let weight = eta(k as f32 + 0.5);
        let slot = I::ALL[q / nz];
        for (i, x) in dst.iter_mut().enumerate() {
            *x = match slot {
                I::T => -5. + 0.003 * hgt[i] + 20. * f + 170. * f.powi(4),
                I::PB => p_top + (psfc[i] - p_top) * weight,
                I::QVapor => 0.012 * weight.powi(3),
                I::QCloud if (0.1..0.3).contains(&f) && i % 9 < 4 => 0.00013,
                I::QIce if (0.35..0.49).contains(&f) && i % 7 < 4 => 0.00011,
                I::QRain if f < 0.2 && i % 11 < 3 => 0.00004,
                I::QSnow if f < 0.3 && i % 17 < 2 => 0.00002,
                _ => 0.,
            };
        }
    });
    let mut phb = vec![0.; shape.interface_volume()];
    phb.par_chunks_mut(n).enumerate().for_each(|(k, dst)| {
        let w = eta(k as f32);
        for (i, z) in dst.iter_mut().enumerate() {
            let p = p_top + (psfc[i] - p_top) * w;
            *z = rw_post::consts::G * (hgt[i] + 7800. * (psfc[i] / p).ln());
        }
    });
    let state = StateInputs {
        shape,
        mass,
        present: (1 << I::PHyd as usize) - 1,
        ph: vec![0.; shape.interface_volume()],
        phb,
        u_stag: (0..(nx + 1) * ny * nz)
            .into_par_iter()
            .map(|i| 3. + (i % 67) as f32 * 0.02 + (i / ((nx + 1) * ny)) as f32 * 0.4)
            .collect(),
        v_stag: (0..nx * (ny + 1) * nz)
            .into_par_iter()
            .map(|i| 2. - (i % 97) as f32 * 0.03 + (i / (nx * (ny + 1))) as f32 * 0.2)
            .collect(),
        mu: vec![0.; n],
        mub: psfc.iter().map(|p| p - p_top).collect(),
        c3f: (0..=nz).map(|k| eta(k as f32)).collect(),
        c4f: vec![0.; nz + 1],
        p_top,
    };
    let mut surface = SurfaceInputs::new(n);
    let mut terrain = hgt;
    for i in (0..n).step_by(11939) {
        terrain[i] = f32::NAN;
    }
    surface.set(S::Hgt, &terrain);
    surface.set(S::Psfc, &psfc);
    for (key, value) in [
        (S::T2, 291.),
        (S::Q2, 0.01),
        (S::Th2, 295.),
        (S::Tsk, 293.),
        (S::Ust, 0.5),
        (S::Hfx, 135.),
        (S::Qfx, 0.00008),
        (S::Lh, 200.),
        (S::XLat, 40.),
        (S::XLong, -95.),
    ] {
        surface.set(key, &vec![value; n]);
    }
    let valid_text = "2020-05-01_18:00:00".to_owned();
    let valid = UtcTime::parse_wrf(&valid_text).unwrap();
    let solar = SolarFrame::at(&valid);
    let mut frame = Frame {
        shape,
        valid,
        valid_text,
        state,
        surface,
        options: SurfaceOptions::new(&solar),
        solar,
        coefficients: CoefficientSource::Stored,
        sinalpha: None,
        cosalpha: None,
        land_use_table: None,
        sf_surface_physics: None,
        carriers: Vec::new(),
    };
    let rrfs = RrfsGpu::open(0)?;
    let gpu = rw_post::gpu::GpuPost::open_with(0, rw_post::gpu::test_image())?;
    println!("device {}", gpu.device.describe());
    let start = Instant::now();
    let a = rw_post::group_a_gpu(&gpu, &mut frame)?;
    let st = &a.state;
    report("state", start, &[&st.mass, &st.interface, &a.surface]);

    let levels: Vec<f64> = (0..37).map(|i| 10000. + 2500. * i as f64).collect();
    let bf = plev::frame::Frame::new(st, &psfc, &terrain, 3000., "synthetic", "synthetic");
    let start = Instant::now();
    let b = plev::gpu::compute(&bf, &levels, &gpu)?;
    report("pressure", start, &[&b.plev, &b.pwat, &b.mslp, &b.maps_mslp, &b.membrane_slp, &b.t700]);
    println!("active_levels {}", b.membrane_active_levels);
    let winds = |j| (0..levels.len()).flat_map(|l| b.plev_plane(l, j).iter().copied()).collect::<Vec<_>>();
    let (u, v) = (winds(4), winds(5));
    drop(b);

    let u10 = vec![4.; n];
    let v10 = vec![2.; n];
    let p2 = a.plane(F::ShelterPressure);
    let t2 = a.plane(F::T2);
    let sf = |id| frame.surface.plane(id);
    let q2 = sf(S::Q2);
    let cs = severe::ColumnState::from_shared(st, &terrain, &psfc, t2, q2, p2, &u10, &v10);
    let start = Instant::now();
    let (c, _) = severe::gpu::SevereGpu::new(&gpu).compute(&cs)?;
    report("severe", start, &[&c.planes]);

    let tke = vec![1.5; vol];
    let ec = group_e::Carriers {
        nx,
        ny,
        nz,
        state: st,
        tke: Some(&tke),
        hgt: &terrain,
        psfc: &psfc,
        u10: &u10,
        v10: &v10,
        ust: Some(sf(S::Ust)),
        t2: Some(t2),
        th2: Some(sf(S::Th2)),
        q2: Some(q2),
        hfx: Some(sf(S::Hfx)),
        qfx: Some(sf(S::Qfx)),
        lh: Some(sf(S::Lh)),
        sinalpha: None,
        cosalpha: None,
    };
    let start = Instant::now();
    let e = group_e::compute_gpu(&ec, Options { earth_winds: false, gust: GustMethod::Lower }, &gpu)?;
    report("gust", start, &[&e.planes]);
    drop(tke);

    let refl = vec![21.; vol];
    let cldfra = vec![0.58; vol];
    let olr = vec![240.; n];
    let dc =
        group_d::Carriers { hgt: Some(&terrain), refl: Some(&refl), cldfra: Some(&cldfra), olr: Some(&olr), aerosol_km: None };
    let start = Instant::now();
    let d = group_d::cuda::compute_host(&gpu, st, &frame.state, &dc, &group_d::Options::default())?;
    report("cloud", start, &[&d.planes]);

    let m = |s| st.mass_slot(s);
    let q = |s| frame.state.slot(s);
    let slots: [&[f32]; V_COUNT] = [
        m(M::PFull),
        m(M::Tk),
        m(M::R),
        m(M::ZMass),
        m(M::U),
        m(M::V),
        q(I::QCloud),
        q(I::QIce),
        q(I::QRain),
        q(I::QSnow),
        q(I::QGraupel),
        &refl,
        &cldfra,
    ];
    let zero = vec![0.; n];
    let pbl = vec![1250.; n];
    let cape = vec![750.; n];
    let fields: [&[f32]; S_COUNT] = [
        &terrain,
        &psfc,
        t2,
        q2,
        p2,
        &u10,
        &v10,
        &pbl,
        &u10,
        &v10,
        &cape,
        &pbl,
        &pbl,
        d.plane("cloud_base").unwrap(),
        d.plane("cloud_top").unwrap(),
        d.plane("low_cloud").unwrap(),
        d.plane("mid_cloud").unwrap(),
        d.plane("high_cloud").unwrap(),
        &zero,
        &zero,
        &zero,
        q2,
        p2,
    ];
    let v3 = slots.concat();
    let s2 = fields.concat();
    let start = Instant::now();
    let column = rrfs.column(nz, n, &v3, &st.interface, &s2)?;
    report("column", start, &[&column]);
    drop(v3);
    let f3 = [m(M::Q), m(M::U), q(I::QCloud), q(I::QIce), q(I::QRain), q(I::QSnow), q(I::QGraupel), m(M::V), m(M::R), m(M::Tk)]
        .concat();
    let start = Instant::now();
    let iso = rrfs.isobaric(nz, n, m(M::PFull), &f3, 10, &levels)?;
    report("isobaric", start, &[&iso]);
    drop((iso, f3));

    let map = vec![1.01; n];
    let fcor = vec![0.0001; n];
    let start = Instant::now();
    let vort = rrfs.absv(nx, ny, levels.len(), 3000., &u, &v, &map, &fcor)?;
    report("vorticity", start, &[&vort]);
    Ok(())
}

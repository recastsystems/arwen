//! The CUDA path of Group B (kernels/group_b.cu, part of the one kernel set
//! kernels/woof_post.cu loaded by [`crate::gpu::GpuPost`]).  It reads Group
//! A's shared column state; no toolkit, no NVRTC at run time.

use std::sync::Arc;
use std::time::Instant;

use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};

use crate::plev::consts::*;
use crate::gpu::GpuPost;
use crate::plev::frame::Frame;
use crate::plev::*;
use crate::plev::membrane;
use crate::tiles::{BYTES, Tile};

const THREADS: u32 = 128;

fn e<E: std::fmt::Display>(what: &'static str) -> impl FnOnce(E) -> String {
    move |err| format!("CUDA {what}: {err}")
}

struct Kernels {
    column: CudaFunction,
    mem_inputs: CudaFunction,
    restrict: CudaFunction,
    jacobi: CudaFunction,
    prolong: CudaFunction,
    mem_column: CudaFunction,
    smooth: CudaFunction,
    store_f32: CudaFunction,
}

fn cfg1(n: usize) -> LaunchConfig {
    LaunchConfig { grid_dim: ((n as u32).div_ceil(THREADS), 1, 1), block_dim: (THREADS, 1, 1), shared_mem_bytes: 0 }
}

fn cfg2(n: usize, planes: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: ((n as u32).div_ceil(THREADS), planes as u32, 1),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: 0,
    }
}

fn kernels(g: &GpuPost) -> Result<Kernels, String> {
    let f = |name: &str| g.function(name).cloned().map_err(|err| format!("CUDA resolve {name}: {err}"));
    Ok(Kernels {
        column: f("woof_post_b_column")?,
        mem_inputs: f("woof_post_b_mem_inputs")?,
        restrict: f("woof_post_b_restrict")?,
        jacobi: f("woof_post_b_jacobi")?,
        prolong: f("woof_post_b_prolong")?,
        mem_column: f("woof_post_b_mem_column")?,
        smooth: f("woof_post_b_smooth")?,
        store_f32: f("woof_post_b_store_f32")?,
    })
}

fn nmi_of(nm: usize) -> i32 {
    nm as i32
}

fn up(stream: &Arc<CudaStream>, v: &[f32]) -> Result<CudaSlice<f32>, String> {
    stream.clone_htod(v).map_err(e("upload"))
}

/// A double-buffered level of the membrane cascade.
struct Level {
    nx: usize,
    ny: usize,
    a: CudaSlice<f64>,
    b: CudaSlice<f64>,
    mask: CudaSlice<u8>,
    /// true when `b` holds the current values.
    in_b: bool,
}

impl Level {
    fn cur(&self) -> &CudaSlice<f64> {
        if self.in_b { &self.b } else { &self.a }
    }
}

fn jacobi(stream: &Arc<CudaStream>, k: &Kernels, lv: &mut Level, nact: usize, count: usize) -> Result<(), String> {
    let n = lv.nx * lv.ny;
    let (nx, ny, na) = (lv.nx as i32, lv.ny as i32, nact as i32);
    for _ in 0..count {
        let mut b = stream.launch_builder(&k.jacobi);
        b.arg(&nx).arg(&ny).arg(&na);
        if lv.in_b {
            b.arg(&lv.b).arg(&lv.mask).arg(&mut lv.a);
        } else {
            b.arg(&lv.a).arg(&lv.mask).arg(&mut lv.b);
        }
        unsafe { b.launch(cfg2(n, nact)) }.map_err(e("launch jacobi"))?;
        lv.in_b = !lv.in_b;
    }
    Ok(())
}

pub fn compute(f: &Frame, levels: &[f64], g: &GpuPost) -> Result<Output, String> {
    compute_with_budget(f, levels, g, BYTES)
}

pub(super) fn compute_with_budget(f: &Frame, levels: &[f64], g: &GpuPost, bytes: usize) -> Result<Output, String> {
    f.validate()?;
    if f.nz > GPU_NZ_MAX {
        return Err(format!("{} levels exceed the CUDA column limit {GPU_NZ_MAX}", f.nz));
    }
    let mut timings: Vec<(&'static str, f64)> = Vec::new();
    let mut clock = Instant::now();
    let mut lap = |what: &'static str, stream: &Arc<CudaStream>| -> Result<(), String> {
        stream.synchronize().map_err(e("synchronize"))?;
        let elapsed = clock.elapsed().as_secs_f64();
        if let Some((_, seconds)) = timings.iter_mut().find(|(label, _)| *label == what) {
            *seconds += elapsed;
        } else {
            timings.push((what, elapsed));
        }
        clock = Instant::now();
        Ok(())
    };
    let kset = kernels(g)?;
    let k = &kset;
    let stream = Arc::clone(g.stream());
    lap("setup", &stream)?;
    let n2 = f.ncell();
    let nl = levels.len();
    let mem_levels = membrane_levels();
    let nm = mem_levels.len();
    let base2 = 6 * nl;

    // Column kernels have no horizontal dependencies. Retain their
    // full-resolution outputs on the host for the two stencil passes.
    let (nx, ny, nz) = (f.nx as i32, f.ny as i32, f.nz as i32);
    let (nli, nmi) = (nl as i32, nmi_of(nm));
    let n2i = n2 as i64;
    let lev = stream.clone_htod(levels).map_err(e("upload"))?;
    let mlev = stream.clone_htod(&mem_levels).map_err(e("upload"))?;
    let mut host = vec![0f32; (base2 + N2D) * n2];
    let mut aux = vec![0f64; (nm + N64_EXTRA) * n2];
    let words = 13 * f.nz + 4 + base2 + N2D + 2 * (nm + N64_EXTRA);
    for t in Tile::rows(1, n2, words, bytes) {
        let st = up(&stream, &t.pack(&f.state.mass))?;
        let si = up(&stream, &t.pack(&f.state.interface))?;
        let psfc = up(&stream, &f.psfc[t.range()])?;
        let hgt = up(&stream, &f.hgt[t.range()])?;
        let mut out32 = stream.alloc_zeros::<f32>((base2 + N2D) * t.cells).map_err(e("alloc out32"))?;
        let mut out64 = stream.alloc_zeros::<f64>((nm + N64_EXTRA) * t.cells).map_err(e("alloc out64"))?;
        lap("upload", &stream)?;
        let (width, height) = (t.cells as i32, 1i32);
        let mut b = stream.launch_builder(&k.column);
        b.arg(&width).arg(&height).arg(&nz).arg(&st).arg(&si).arg(&psfc).arg(&hgt);
        b.arg(&lev).arg(&nli).arg(&mlev).arg(&nmi);
        b.arg(&mut out32).arg(&mut out64);
        unsafe { b.launch(cfg1(t.cells)) }.map_err(e("launch column"))?;
        lap("column kernel", &stream)?;
        t.store(&stream.clone_dtoh(&out32).map_err(e("download columns"))?, &mut host);
        t.store(&stream.clone_dtoh(&out64).map_err(e("download auxiliary planes"))?, &mut aux);
        lap("download", &stream)?;
    }

    // Solve independent pressure levels in batches. Every restriction,
    // prolongation and Jacobi sweep still sees the whole horizontal grid.
    // Each pyramid cell holds two doubles and a mask. Reserve one extra
    // double per fine cell for each input Tv, plus a shared pressure plane.
    let (tv, extra) = aux.split_at_mut(nm * n2);
    let pg = &extra[Q_PGROUND * n2..(Q_PGROUND + 1) * n2];
    let active = membrane::active_levels(&mem_levels, pg);
    let dims = membrane::pyramid(f.nx, f.ny);
    let per_level = 17 * dims.iter().map(|(x, y)| x * y).sum::<usize>() + 8 * n2;
    let batch_size = (bytes.saturating_sub(8 * n2) / per_level).max(1);
    let indices: Vec<i32> = (0..nmi).collect();
    let act_d = stream.clone_htod(&indices).map_err(e("upload"))?;
    for batch in active.chunks(batch_size) {
        let nact = batch.len();
        let nacti = nact as i32;
        let pressures: Vec<f64> = batch.iter().map(|&m| mem_levels[m]).collect();
        let pressures_d = stream.clone_htod(&pressures).map_err(e("upload"))?;
        let mut inputs = Vec::with_capacity((nact + 1) * n2);
        for &m in batch {
            inputs.extend_from_slice(&tv[m * n2..(m + 1) * n2]);
        }
        inputs.extend_from_slice(pg);
        let inputs_d = stream.clone_htod(&inputs).map_err(e("upload membrane inputs"))?;
        let mut lv: Vec<Level> = Vec::with_capacity(dims.len());
        for &(x, y) in &dims {
            let n = x * y * nact;
            lv.push(Level {
                nx: x,
                ny: y,
                a: stream.alloc_zeros::<f64>(n).map_err(e("alloc membrane"))?,
                b: stream.alloc_zeros::<f64>(n).map_err(e("alloc membrane"))?,
                mask: stream.alloc_zeros::<u8>(n).map_err(e("alloc membrane"))?,
                in_b: false,
            });
        }
        {
            let l0 = &mut lv[0];
            let mut b = stream.launch_builder(&k.mem_inputs);
            b.arg(&n2i).arg(&nacti).arg(&act_d).arg(&pressures_d).arg(&nacti).arg(&inputs_d);
            b.arg(&mut l0.a).arg(&mut l0.mask);
            unsafe { b.launch(cfg2(n2, nact)) }.map_err(e("launch membrane inputs"))?;
        }
        for l in 1..dims.len() {
            let (fine, coarse) = lv.split_at_mut(l);
            let fl = &fine[l - 1];
            let cl = &mut coarse[0];
            let (nxf, nyf, nxc, nyc) = (fl.nx as i32, fl.ny as i32, cl.nx as i32, cl.ny as i32);
            let mut b = stream.launch_builder(&k.restrict);
            b.arg(&nxf).arg(&nyf).arg(&nxc).arg(&nyc).arg(&nacti);
            b.arg(fl.cur()).arg(&fl.mask).arg(&mut cl.a).arg(&mut cl.mask);
            unsafe { b.launch(cfg2(cl.nx * cl.ny, nact)) }.map_err(e("launch restrict"))?;
            cl.in_b = false;
        }
        let last = dims.len() - 1;
        jacobi(&stream, k, &mut lv[last], nact, MEMBRANE_COARSE_SWEEPS)?;
        for l in (0..last).rev() {
            {
                let (fine, coarse) = lv.split_at_mut(l + 1);
                let fl = &mut fine[l];
                let cl = &coarse[0];
                let (nxf, nyf, nxc, nyc) = (fl.nx as i32, fl.ny as i32, cl.nx as i32, cl.ny as i32);
                let mut b = stream.launch_builder(&k.prolong);
                b.arg(&nxf).arg(&nyf).arg(&nxc).arg(&nyc).arg(&nacti).arg(cl.cur()).arg(&fl.mask);
                if fl.in_b {
                    b.arg(&mut fl.b);
                } else {
                    b.arg(&mut fl.a);
                }
                unsafe { b.launch(cfg2(fl.nx * fl.ny, nact)) }.map_err(e("launch prolong"))?;
            }
            jacobi(&stream, k, &mut lv[l], nact, MEMBRANE_LEVEL_SWEEPS)?;
        }
        // An active level's solved temperatures replace the original
        // temperatures in place. Inactive levels are above ground everywhere.
        let solved = stream.clone_dtoh(lv[0].cur()).map_err(e("download membrane"))?;
        for (&m, plane) in batch.iter().zip(solved.chunks_exact(n2)) {
            tv[m * n2..(m + 1) * n2].copy_from_slice(plane);
        }
    }

    // The final column integration reads solved temperatures and ground
    // fields at disjoint offsets of the same array. Keep the previous
    // 1000 hPa height wherever that level is above ground.
    let slp = (base2 + P2_MEMBRANE_SLP) * n2;
    let z = levels.iter().position(|&p| p == 100000.0).map(|l| l * 6 * n2);
    let slp_plane = 0i64;
    let z_plane = if z.is_some() { 1i64 } else { -1i64 };
    for t in Tile::rows(1, n2, 2 * (nm + N64_EXTRA) + 3, bytes) {
        let count = t.cells as i64;
        let values = stream.clone_htod(t.pack(&aux).as_ref()).map_err(e("upload solved temperatures"))?;
        let hgt = up(&stream, &f.hgt[t.range()])?;
        let mut planes = vec![0f32; t.cells * if z.is_some() { 2 } else { 1 }];
        if let Some(offset) = z {
            planes[t.cells..].copy_from_slice(&host[offset..][t.range()]);
        }
        let mut out32 = up(&stream, &planes)?;
        let mut b = stream.launch_builder(&k.mem_column);
        b.arg(&count).arg(&nmi).arg(&mlev).arg(&act_d).arg(&values).arg(&values);
        b.arg(&hgt).arg(&slp_plane).arg(&z_plane).arg(&mut out32);
        unsafe { b.launch(cfg1(t.cells)) }.map_err(e("launch membrane column"))?;
        let out = stream.clone_dtoh(&out32).map_err(e("download membrane outputs"))?;
        host[slp..][t.range()].copy_from_slice(&out[..t.cells]);
        if let Some(offset) = z {
            host[offset..][t.range()].copy_from_slice(&out[t.cells..]);
        }
    }
    lap("membrane", &stream)?;
    // MAPS smoothing also needs the complete horizontal plane.
    let passes = maps_smoothing_passes(f.dx);
    let raw = (nm + Q_MAPS_RAW) * n2;
    let mut sa = stream.clone_htod(&aux[raw..raw + n2]).map_err(e("upload MAPS"))?;
    let mut sb = stream.alloc_zeros::<f64>(n2).map_err(e("alloc"))?;
    for _ in 0..passes {
        for along_y in [0i32, 1i32] {
            {
                let mut b = stream.launch_builder(&k.smooth);
                b.arg(&nx).arg(&ny).arg(&along_y).arg(&sa).arg(&mut sb);
                unsafe { b.launch(cfg1(n2)) }.map_err(e("launch smooth"))?;
            }
            std::mem::swap(&mut sa, &mut sb);
        }
    }
    let mut out32 = stream.alloc_zeros::<f32>(n2).map_err(e("alloc MAPS"))?;
    {
        let off = 0i64;
        let mut b = stream.launch_builder(&k.store_f32);
        b.arg(&n2i).arg(&sa).arg(&mut out32).arg(&off);
        unsafe { b.launch(cfg1(n2)) }.map_err(e("launch store"))?;
    }
    lap("maps smoothing", &stream)?;
    let maps = (base2 + P2_MAPS) * n2;
    host[maps..maps + n2].copy_from_slice(&stream.clone_dtoh(&out32).map_err(e("download MAPS"))?);
    lap("download", &stream)?;
    let mut o = split_output(f, levels, host, passes, active.len(), g.device.describe());
    o.timings = timings;
    Ok(o)
}

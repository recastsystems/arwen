"""First and middle RK stages for batches of laterally forced scalars.

Each CTA shares its velocities across species. Store only the mapped
tendencies the existing boundary launch needs. The second kernel does
the mass-weighted update in place after the boundary has been installed.
"""
from functools import lru_cache

import cupy as cp
import numpy as np

_STAGES = r"""
struct Rows {
    real* q[PACK_N];
    const real* q0[PACK_N];
    const real* phys[PACK_N];
    const real* fix[PACK_N];
    real* out[PACK_N];
};

// Same operation order as flux_div_scalar_shfl (mode 0), adding to zero,
// then the separate map multiplication used before scalar relaxation.
// The rightmost lane and the top warp supply their neighbour's other face.
extern "C" __global__
void coupled_stage(Rows p,
                   const real* __restrict__ ru, const real* __restrict__ rv,
                   const real* __restrict__ rw,
                   const real* __restrict__ rdnw, const real* __restrict__ fnm,
                   const real* __restrict__ fnp, const real* __restrict__ msf,
                   real dx_inv, real dy_inv,
                   int nz, int ny, int nx)
{
    __shared__ real sy[PACK_N][8][32];
    int tx = threadIdx.x, ty = threadIdx.y;
    int i = blockIdx.x * 31 + tx, j = blockIdx.y * 7 + ty, k = blockIdx.z;
    bool active = i < nx && j < ny;
    bool west = active && i > 0, south = active && j > 0;
    real v = south ? rv[I3(k,j,i,ny+1,nx)] : 0.0f;
#pragma unroll
    for (int n = 0; n < PACK_N; ++n)
        sy[n][ty][tx] = south ? pack_high_y(p.q[n],v,k,j,i,ny,nx) : 0.0f;
    __syncthreads();
    int col = active ? j * nx + i : 0, idx = k * ny * nx + col;
    real u = west ? ru[I3(k,j,i,ny,nx+1)] : 0.0f;
    real w0 = 0, w1 = 0, m = 1;
    if (active) {
        w0 = rw[idx];
        w1 = rw[idx + ny * nx];
        m = msf[col];
    }
#pragma unroll
    for (int n = 0; n < PACK_N; ++n) {
        const real* q = p.q[n];
        real fx_l = west ? pack_high_x(q,u,k,j,i,ny,nx) : 0.0f;
        real fx_r = __shfl_down_sync(0xffffffffu,fx_l,1);
        if (!active || tx == 31 || ty == 7) continue;
        real th = 0.0f;
        if (i >= 1 && i <= nx - 2) th += -(fx_r - fx_l) * dx_inv;
        if (j >= 1 && j <= ny - 2) th += -(sy[n][ty+1][tx] - sy[n][ty][tx]) * dy_inv;
        real fz0 = pd_zface_half(q,w0,k,j,i,nz,ny,nx,fnm,fnp,3);
        real fz1 = pd_zface_half(q,w1,k+1,j,i,nz,ny,nx,fnm,fnp,3);
        // In flux_div_scalar_shfl the runtime map selection rounds
        // m*th before the vertical subtraction can contract with it.
        real tend = __fmaf_rn(fz0 - fz1, rdnw[k], __fmul_rn(m, th));
        p.out[n][idx] = __fmul_rn(__fadd_rn(0.0f, tend), m);
    }
}

// The ordinary relaxation launch operates on the boundary frame in between.
extern "C" __global__
void commit_stage(Rows p, const real* __restrict__ mu0, const real* __restrict__ mu,
                  const real* __restrict__ c1h, const real* __restrict__ c2h,
                  real dt_eff, int plane)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int k = blockIdx.y;
    if (col >= plane) return;
    int idx = k * plane + col;
    real chm0 = __fadd_rn(__fmul_rn(c1h[k], mu0[col]), c2h[k]);
    real chm  = __fadd_rn(__fmul_rn(c1h[k], mu[col]),  c2h[k]);
#pragma unroll
    for (int n = 0; n < PACK_N; ++n) {
        real tend = p.out[n][idx];
        if (p.phys[n]) tend = __fadd_rn(tend,p.phys[n][idx]);
        if (p.fix[n]) tend = __fadd_rn(tend,p.fix[n][idx]);
        p.q[n][idx] = __fdiv_rn(__fadd_rn(__fmul_rn(chm0,p.q0[n][idx]), __fmul_rn(dt_eff,tend)),chm);
    }
}
"""


@lru_cache(maxsize=16)
def _kernels(device, n):
    from gpuwm.core.dycore_fast import FAST_UNIT_OPTIONS
    from gpuwm.core.kernels import _load_module_preserving_subnormals
    from gpuwm.core.pd_budget import _stencils
    code = _stencils() + _STAGES
    options = FAST_UNIT_OPTIONS + (f"-DPACK_N={n}", "-maxrregcount=64")
    module = _load_module_preserving_subnormals(f"coupled_stage[{n}]", code, options)
    return module.get_function("coupled_stage"), module.get_function("commit_stage")


def advance(state, cfg, names, ru, rv, rw, mu0, mu, dt, physics, fixed, apply):
    from gpuwm.core.scalar_pack import _batches, _by_value, _ptr, _shape
    shape = nz, ny, nx = state.p.shape
    plane = nx * ny
    batches = _batches(names, 4)
    # Keep each allocation visible in the preflight census. These PD
    # slots are all overwritten before their first read on the last stage.
    nwork = len(batches[0])
    work = [state.scratch(shape, "moist_rq_t")]
    if nwork > 1:
        work.append(state.scratch(shape, "pd_scale"))
    if nwork > 2:
        work.append(state.scratch(shape, "moist_pd_q0"))
    if nwork > 3:
        face = state.scratch(_shape("pd_fxc", shape), "pd_fxc")
        work.append(face.reshape(-1)[:nz * plane].reshape(shape))
    for part in batches:
        n = len(part)
        args = _by_value([_ptr(getattr(state, name)) for name in part],
                         [_ptr(getattr(state, name + "0")) for name in part],
                         [_ptr(physics.scalar_for(name)) if physics is not None else 0 for name in part],
                         [_ptr(fixed.get(name)) if fixed is not None else 0 for name in part],
                         [_ptr(q) for q in work[:n]])
        flux, update = _kernels(int(cp.cuda.Device().id), n)
        flux(((nx + 30) // 31, (ny + 6) // 7, nz), (32, 8, 1),
             (args, ru, rv, rw, state.rdnw, state.fnm, state.fnp, state.msft,
              np.float32(1 / cfg.dx), np.float32(1 / cfg.dy), np.int32(nz), np.int32(ny), np.int32(nx)))
        for name, out in zip(part, work):
            apply(state, cfg, name, out, apply_relax=True, source_field=getattr(state, name + "0"))
        update(((plane + 255) // 256, nz), (256,),
               (args, mu0, mu, state.c1h, state.c2h, np.float32(dt), np.int32(plane)))

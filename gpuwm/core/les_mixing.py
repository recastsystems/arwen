"""Evaluate specified-boundary LES stresses, in WRF arithmetic."""
from functools import lru_cache

import numpy as np

from gpuwm.core import les_fast


# Adjacent bricks overlap one face in x/y and one level above and below.
_BLOCK = (16, 4, 8)
_MAX_FIELDS = 32


@lru_cache(maxsize=1)
def _grid_source():
    from gpuwm.core import kernels
    base = kernels.module_source_int_defines("smag2d", (("GPUWM_SMAG_INDEX32", 1),))
    # Reuse the geometry implementation and the argument ABI without
    # compiling the unrelated production entry points into a second image.
    prefix = base[:base.index('extern "C" __global__\nvoid smag2d_km')]
    grid = base[base.index("struct WrfSmagGrid {"):
                base.index("__device__ __forceinline__\nreal wrf_full_weights")]
    args = base[base.index("#define WRF_SMAG_GRID_ARGS"):
                base.index('extern "C" __global__\nvoid wrf_smag_hd_u')]
    return prefix + grid + args


@lru_cache(maxsize=1)
def _source():
    return _grid_source() + _CUDA


def _module():
    from gpuwm.core import kernels
    return kernels.compile_diffusion_source(
        _source(), "gpuwm.core.les_mixing", kernels.DIFFUSION_OPTIONS
    )


def supported(cfg):
    return les_fast.selected("SCALAR_STRESS", cfg) and _eligible(cfg)


def _eligible(cfg):
    """Only the specified h5/v3 NSSL child on the qualified compiler.

    Different compilers can contract the reference stresses differently.
    Leave the AD seam, the proof modes and the 2-D closure alone.
    """
    from gpuwm.core import regional_speed
    from gpuwm.core.preflight import live_device_local_memory_profile
    if (cfg.km_opt not in (2, 3) or cfg.diff_opt != 2 or cfg.bl_pbl_physics
            or not cfg.specified or cfg.nested or cfg.open_x or cfg.open_y
            or cfg.mp_physics != 18 or not cfg.use_theta_m or not cfg.moist
            or cfg.chem_sets or cfg.tracer_opt or cfg.tke_budget or cfg.m_opt
            or cfg.dfi_opt or cfg.hmix_k_diag or not cfg.mix_isotropic
            or cfg.v_sca_adv_order != 3 or cfg.v_mom_adv_order != 3
            or cfg.h_sca_adv_order != 5 or cfg.h_mom_adv_order != 5
            or cfg.moist_adv_opt != 1
            or cfg.sf_sfclay_physics != 5 or cfg.sf_surface_physics != 3
            or cfg.ra_physics != 4 or cfg.ra_rrtmg_variant != "rte-rrtmgp"
            or min(cfg.nx, cfg.ny, cfg.nz) < 3 or max(cfg.nx, cfg.ny, cfg.nz) >= 65535
            or (cfg.nz + 1) * (cfg.ny + 1) * (cfg.nx + 1) >= 2**30
            or not regional_speed.fast_defaults_active()
            or regional_speed._mode_now() != "fast" or regional_speed.wrf_exact_requested()
            or regional_speed._adjoint_attached()):
        return False
    profile = live_device_local_memory_profile()
    return (profile is not None and profile.backend == "cuda"
            and profile.compile_platform == ("120", "13.4.92"))


def mix_moisture(state, cfg, kh, rows):
    """Return the held slots whose horizontal and vertical work is complete."""
    from gpuwm.core import dycore

    if not rows or len(rows) > _MAX_FIELDS:
        return ()
    pairs = []
    slots = set()
    for field, _, coeff, _, _, slot, stagger in rows:
        if stagger or slot == "smag_rth" or coeff is not kh or field.shape != kh.shape:
            return ()
        pairs.append((field, state.scratch(field.shape, slot)))
        slots.add(slot)
    khv = state.scratch(kh.shape, "smag_khv")
    if not all(a.dtype == np.float32 and a.flags.c_contiguous
               for pair in [*pairs, (kh, khv)] for a in pair):
        return ()
    common = dycore._wrf_smag_grid_args(state, cfg, time_t=True)
    if les_fast.selected("SCALAR_TILE", cfg):
        _launch(common, kh.shape, state.phb.ndim == 3, kh, khv, pairs, compact=True)
    else:
        _launch(common, kh.shape, state.phb.ndim == 3, kh, khv, pairs)
    return slots


def _moisture_block(nz, compact):
    # One overlapping horizontal face and two shared vertical levels.
    # Ten useful levels per tile on 49-level children, eight on 64/80.
    if compact:
        return (8, 5, 12) if nz == 49 else (8, 6, 10)
    return _BLOCK


def _launch(common, shape, phb3d, kh, khv, pairs, *, compact=False):
    nz, ny, nx = shape
    desc = np.zeros((2, _MAX_FIELDS), np.uint64)
    for n, (field, tendency) in enumerate(pairs):
        desc[:, n] = field.data.ptr, tendency.data.ptr
    block = _moisture_block(nz, compact)
    bx, by, bz = block
    grid = ((nx - 1) // (bx - 1) + 1, (ny - 1) // (by - 1) + 1,
            (nz - 1) // (bz - 2) + 1)
    arg = desc.reshape(-1).view(np.dtype(("V", desc.nbytes)))
    _module().get_function("les_scalar_stress")(
        grid, block, (*common, kh, khv, arg, np.int32(len(pairs)),
                       np.int32(nz), np.int32(ny), np.int32(nx), np.int32(phb3d)))


def mix_thermal(state, cfg, km, kh, theta):
    """Complete interior theta diffusion for the diagnostic closure.

    The shear and K launches finish reading deformation before these
    stores. Keep the existing surface launch and both open-ring resets.
    """
    from gpuwm.core import dycore

    # The prognostic closure differed in state/tke after 40 steps.
    # Keep both of its original diffusion passes even on explicit opt-in.
    if cfg.km_opt != 3 or not les_fast.selected("THERMAL", cfg) or not _eligible(cfg):
        return False
    thb = state.thb
    if thb.shape not in (kh.shape, (kh.shape[0],)):
        return False
    # Four exchange fields and both tendencies already have dedicated rows.
    th = state.scratch(kh.shape, "smag_rth")
    khv = state.scratch(kh.shape, "smag_khv")
    kmv = state.scratch(kh.shape, "smag_kmv")
    data = (kh, khv, km, kmv, theta, thb, theta, th, th)
    if not all(a.dtype == np.float32 and a.flags.c_contiguous for a in data):
        return False
    args = dycore._wrf_smag_grid_args(state, cfg, time_t=True)
    _thermal_launch(args, state.phb.ndim == 3, False, *data)
    return True


@lru_cache(maxsize=1)
def _thermal_source():
    return _grid_source() + "\n#define GPUWM_LES_THERMAL 1\n" + _CUDA


def _thermal_launch(common, phb3d, energy, kh, khv, km, kmv, theta, thb, tke, th, rhs):
    from gpuwm.core import kernels

    nz, ny, nx = kh.shape
    bx, by, bz = _BLOCK
    levels = (nz - 1) // (bz - 2) + 1
    grid = ((nx - 1) // (bx - 1) + 1, (ny - 1) // (by - 1) + 1,
            levels * (1 + int(energy)))
    module = kernels.compile_diffusion_source(
        _thermal_source(), "gpuwm.core.les_thermal", kernels.DIFFUSION_OPTIONS)
    module.get_function("les_thermal_stress")(
        grid, _BLOCK, (*common, kh, khv, km, kmv, theta, thb, tke, th, rhs,
                       np.int32(thb.ndim == 3), np.int32(levels),
                       np.int32(nz), np.int32(ny), np.int32(nx), np.int32(phb3d)))


_CUDA = r"""
// Same options as the reference diffusion module. Fast numerics allows
// contraction. Spell out the sm_120 NVRTC order wherever a change of
// expression context (a loop or a shared-memory exchange) could alter it.
#ifndef GPUWM_WRF_EXACT_C_DIFFUSION
#error LES scalar mixing requires WRF diffusion arithmetic
#endif

#ifdef GPUWM_LES_THERMAL
// WRF uses different rounded translations for the two theta gradients.
// Horizontal reads form thp+(thb-300), vertical differences form
// (thp_hi-thp_lo)+(thb_hi-thb_lo). TKE reads the unmodified field.
struct LesThermalField {
    const real *var, *base;
    int plane;
    bool energy, spatial;
    __device__ __forceinline__ real b(int at) const {
        return base[spatial ? at : at / plane];
    }
    __device__ __forceinline__ real operator[](int at) const {
        return energy ? var[at] : __fadd_rn(var[at], __fsub_rn(b(at), 300.f));
    }
    __device__ __forceinline__ real delta(int hi, int lo) const {
        real d = __fsub_rn(var[hi], var[lo]);
        return energy ? d : __fadd_rn(d, __fsub_rn(b(hi), b(lo)));
    }
};
#endif

struct LesFields {
    const real *src[32];
    real *out[32];
};

// The weights, multiplication order and end rows are wrf_scalar_w_[xy]face.
// Only the interior stencil is common to the two directions.
template<class Field>
__device__ __forceinline__
real les_weight(const WrfSmagGrid& q, Field v, int kw, int here, int offset) {
    const int plane = q.nx * q.ny;
    const int at = here + (kw == q.nz ? kw - 1 : kw) * plane;
    if (kw == 0) {
        real b = __fmaf_rn(q.cf1, v[at], __fmul_rn(q.cf2, v[at+plane]));
        b = __fmaf_rn(q.cf3, v[at+2*plane], b);
        b = __fmaf_rn(q.cf1, v[at-offset], b);
        b = __fmaf_rn(q.cf2, v[at-offset+plane], b);
        return __fmaf_rn(q.cf3, v[at-offset+2*plane], b);
    }
    if (kw == q.nz) {
        return (v[at] + __fdiv_rn((v[at]-v[at-plane])*0.5f*q.dnw[kw-1], q.dn[kw-1])
            + v[at-offset] + __fdiv_rn((v[at-offset]-v[at-offset-plane])*0.5f*q.dnw[kw-1], q.dn[kw-1]));
    }
    return __fmaf_rn(q.fnm[kw], v[at-offset] + v[at],
                     __fmul_rn(q.fnp[kw], v[at-plane-offset] + v[at-plane]));
}

__device__ __forceinline__
real les_avg(const WrfSmagGrid& q, const real *flux, int kw, int at, int offset, int plane) {
    if (kw == 0 || kw == q.nz) return 0.0f;
    return 0.5f * __fmaf_rn(q.fnp[kw], flux[at+offset-plane] + flux[at-plane],
                            __fmul_rn(q.fnm[kw], flux[at+offset] + flux[at]));
}

// wrf_vd_s_h3 before multiplication by the scalar difference and then rdz.
__device__ __forceinline__
real les_exchange(const WrfSmagGrid& q, const real *khv, int kw, int j, int i) {
    if (kw == 0 || kw == q.nz) return 0.0f;
    int at = (kw * q.ny + j) * q.nx + i;
    real val = __fmaf_rn(q.fnm[kw], khv[at], __fmul_rn(q.fnp[kw], khv[at-q.nx*q.ny]));
    val *= __fmaf_rn(q.fnp[kw], wrf_rho(q,kw-1,j,i),
                     __fmul_rn(q.fnm[kw], wrf_rho(q,kw,j,i)));
    return -val;
}

extern "C" __global__ __launch_bounds__(512)
#ifdef GPUWM_LES_THERMAL
void les_thermal_stress(WRF_SMAG_GRID_ARGS, const real *heat, const real *heat_v,
                        const real *momentum, const real *momentum_v,
                        const real *theta, const real *thb, const real *tke,
                        real *out_th, real *out_tke, int thb3d, int levels,
                        int nz, int ny, int nx, int phb3d)
#else
void les_scalar_stress(WRF_SMAG_GRID_ARGS, const real *kh, const real *khv,
                       LesFields fields, int count, int nz, int ny, int nx, int phb3d)
#endif
{
    constexpr int boundary_x = 1, boundary_y = 1;
    WRF_SMAG_MAKE_GRID;
    const int x = threadIdx.x, y = threadIdx.y, z = threadIdx.z;
    const int sx = blockDim.x, sy = blockDim.y, sz = blockDim.z;
    const int i0 = blockIdx.x*(sx-1) + x, j0 = blockIdx.y*(sy-1) + y;
#ifdef GPUWM_LES_THERMAL
    const bool energy = blockIdx.z >= levels;
    const int slab = blockIdx.z - (energy ? levels : 0);
    const real *kh = energy ? momentum : heat;
    const real *khv = energy ? momentum_v : heat_v;
    real *out = energy ? out_tke : out_th;
#else
    const int slab = blockIdx.z;
#endif
    const int k0 = slab*(sz-2) + z - 1;
    const int i = min(max(i0,1),nx-1), j = min(max(j0,1),ny-1), k = min(max(k0,0),nz-1);
    const int here = j*nx + i, plane = nx*ny, at = k*plane + here;
    const int tile = sx*sy, t = z*tile + y*sx + x;
    const bool cell = x < sx-1 && y < sy-1 && z > 0 && z < sz-1
                   && i0 < nx && j0 < ny && k0 < nz;
    const bool ring = i0 == 0 || j0 == 0 || i0 == nx-1 || j0 == ny-1;

    // wrf_h1 and wrf_h2. Preserve the two reciprocals and the two products.
    real rho = wrf_rho(q,k,j,i);
    real cx = -msfu[j*(nx+1)+i] * ((0.5f*(kh[at-1]+kh[at]))*0.5f*(wrf_rho(q,k,j,i-1)+rho));
    real cy = -msfv[here] * ((0.5f*(kh[at-nx]+kh[at]))*0.5f*(wrf_rho(q,k,j-1,i)+rho));
    real zx0 = wrf_zx(q,k,j,i), zx1 = wrf_zx(q,k+1,j,i);
    real zy0 = wrf_zy(q,k,j,i), zy1 = wrf_zy(q,k+1,j,i);
    real tmpx = 0.5f*(zx0+zx1), tmpy = 0.5f*(zy0+zy1);
    real rz = wrf_rdzw(q,k,j,i);
    real rx = 2.0f/(1.0f/rz + 1.0f/wrf_rdzw(q,k,j,i-1));
    real ry = 2.0f/(1.0f/rz + 1.0f/wrf_rdzw(q,k,j-1,i));
    real map = msft[here];
    real mx = map*(0.25f*(zx0 + wrf_zx(q,k,j,i+1) + zx1 + wrf_zx(q,k+1,j,i+1)));
    real my = map*(0.25f*(zy0 + wrf_zy(q,k,j+1,i) + zy1 + wrf_zy(q,k+1,j+1,i)));
    real quotient = __fdiv_rn(G, dnw[k] * rz);
    real lo = les_exchange(q,khv,k,j,i), hi = les_exchange(q,khv,k+1,j,i);
    real zl = wrf_rdz(q,k,j,i), zu = wrf_rdz(q,k+1,j,i);
    __shared__ real fx[512], fy[512];

#ifdef GPUWM_LES_THERMAL
    {
        LesThermalField v{energy ? tke : theta, thb, plane, energy, thb3d != 0};
#else
    for (int n=0; n<count; ++n) {
        const real *v = fields.src[n];
        real *out = fields.out[n];
#endif
        real mid = v[at];
        real vx = __fmaf_rn(0.5f, les_weight(q,v,k+1,here,1),
                            __fmul_rn(-0.5f, les_weight(q,v,k,here,1)));
        real vy = __fmaf_rn(0.5f, les_weight(q,v,k+1,here,nx),
                            __fmul_rn(-0.5f, les_weight(q,v,k,here,nx)));
        fx[t] = cx * __fmaf_rn(-rx, tmpx*vx, __fmul_rn(rdx, mid-v[at-1]));
        fy[t] = cy * __fmaf_rn(-ry, tmpy*vy, __fmul_rn(rdy, mid-v[at-nx]));
        __syncthreads();
        if (cell && ring) {
            int index = k*plane + j0*nx + i0;
#ifdef GPUWM_LES_THERMAL
            out[index] = energy ? __fadd_rn(__fadd_rn(out[index], 0.f), 0.f) : 0.f;
#else
            out[index] = 0.0f;
#endif
        } else if (cell) {
            real divh = __fmaf_rn(map*rdy, fy[t+sx]-fy[t],
                                  __fmul_rn(map*rdx, fx[t+1]-fx[t]));
            real first = mx * (les_avg(q,fx,k+1,t+tile,1,tile)-les_avg(q,fx,k,t,1,tile));
            real second = my * (les_avg(q,fy,k+1,t+tile,sx,tile)-les_avg(q,fy,k,t,sx,tile));
            real d = __fmaf_rn(-rz, first, divh) - __fmul_rn(second, rz);
            real h = __fmaf_rn(quotient, d, 0.0f);
#ifdef GPUWM_LES_THERMAL
            real lower = k == 0 ? 0.f : lo*v.delta(at,at-plane)*zl;
            real upper = k+1 == nz ? 0.f : hi*v.delta(at+plane,at)*zu;
            real vd = __fdiv_rn(G*(upper-lower),dnw[k]);
            if (energy) {
                // The reference adds twice each pass separately to the RHS.
                // The vertical pass starts in a zero-filled temporary.
                real with_h = __fadd_rn(out[at], __fmul_rn(2.f,h));
                out[at] = __fadd_rn(with_h, __fmul_rn(2.f,__fadd_rn(0.f,vd)));
            } else {
                out[at] = __fadd_rn(h,vd);
            }
#else
            real lower = k == 0 ? 0.0f : lo*(mid-v[at-plane])*zl;
            real upper = k+1 == nz ? 0.0f : hi*(v[at+plane]-mid)*zu;
            out[at] = h + G*(upper-lower)/dnw[k];
#endif
        }
        __syncthreads();
    }
}
"""

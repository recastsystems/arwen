"""Evaluate specified-boundary LES stresses, in WRF arithmetic."""
from functools import lru_cache

import numpy as np

from gpuwm.core import les_fast
from gpuwm.core.device_cache import cuda_cache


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
    """Only a nest with forced edges, on the qualified compiler.

    Different compilers can contract the reference stresses differently.
    Leave the AD seam, the proof modes and the 2-D closure alone.
    """
    from gpuwm.core import regional_speed
    from gpuwm.core.storm_platform import audited_device
    from gpuwm.core.preflight import live_device_local_memory_profile
    if (cfg.km_opt not in (2, 3) or cfg.diff_opt != 2 or cfg.bl_pbl_physics
            or not les_fast.forced_edges(cfg)
            or (cfg.mp_physics != 18 and not (cfg.mp_physics == 8 and les_fast._storm_nest(cfg)))
            # Interior diffusion acts on thp + thb, whichever theta that is. Only the
            # surface and stability kernels differ, and those are the ordinary ones.
            or not (cfg.use_theta_m or les_fast._storm_nest(cfg)) or not cfg.moist
            or cfg.chem_sets or cfg.tracer_opt or cfg.tke_budget or cfg.m_opt
            or cfg.dfi_opt or cfg.hmix_k_diag or not cfg.mix_isotropic
            or not (cfg.v_sca_adv_order == cfg.v_mom_adv_order == 3
                    or les_fast._storm_nest(cfg) and {cfg.v_sca_adv_order, cfg.v_mom_adv_order} <= {3, 5})
            or cfg.h_sca_adv_order != 5 or cfg.h_mom_adv_order != 5
            or cfg.moist_adv_opt != 1
            or cfg.sf_sfclay_physics != 5 or cfg.sf_surface_physics != 3
            or not les_fast.rte_rrtmgp(cfg)
            or min(cfg.nx, cfg.ny, cfg.nz) < 3 or max(cfg.nx, cfg.ny, cfg.nz) >= 65535
            or (cfg.nz + 1) * (cfg.ny + 1) * (cfg.nx + 1) >= 2**30
            or not regional_speed.fast_defaults_active()
            or regional_speed._mode_now() != "fast" or regional_speed.wrf_exact_requested()
            or regional_speed._adjoint_attached()):
        return False
    return audited_device(live_device_local_memory_profile(), "LES_MIXING")


def _march_only():
    """Whether this card takes the scalars joined (`mix_all`) or not at all."""
    from gpuwm.core.preflight import live_device_local_memory_profile
    from gpuwm.core.storm_platform import MARCH_ONLY, checked
    return checked(getattr(live_device_local_memory_profile(), "compile_platform", None), MARCH_ONLY)


def _moisture_data(state, kh, rows):
    if not rows or len(rows) > _MAX_FIELDS:
        return None
    pairs = []
    slots = set()
    for field, _, coeff, _, _, slot, stagger in rows:
        if stagger or slot == "smag_rth" or coeff is not kh or field.shape != kh.shape:
            return None
        pairs.append((field, state.scratch(field.shape, slot)))
        slots.add(slot)
    khv = state.scratch(kh.shape, "smag_khv")
    if not all(a.dtype == np.float32 and a.flags.c_contiguous
               for pair in [*pairs, (kh, khv)] for a in pair):
        return None
    return pairs, slots, khv


def mix_moisture(state, cfg, kh, rows):
    """Return the held slots whose horizontal and vertical work is complete."""
    from gpuwm.core import dycore

    data = _moisture_data(state, kh, rows)
    if data is None or _march_only():
        return ()
    pairs, slots, khv = data
    common = dycore._wrf_smag_grid_args(state, cfg, time_t=True)
    if les_fast.selected("SCALAR_TILE", cfg):
        if les_fast.storm_operator(cfg, "BRICK"):
            _launch(common, kh.shape, state.phb.ndim == 3, kh, khv, pairs, brick=True)
        else:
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


_BRICK = (8, 8, 8)


def _brick_source():
    # Keep les_weight and the expression order intact, including at the
    # ground and lid. Only the scratch extents and strides become static.
    sx, sy, sz = _BRICK
    text = _CUDA
    for old, new in (
            ("void les_scalar_stress(", "void les_brick("),
            ("const int sx = blockDim.x, sy = blockDim.y, sz = blockDim.z;",
             f"constexpr int sx = {sx}, sy = {sy}, sz = {sz};"),
            ("real fx[512], fy[512];", "real fx[sx*sy*sz], fy[sx*sy*sz];")):
        if text.count(old) != 1:
            raise RuntimeError("LES moisture source moved: " + old)
        text = text.replace(old, new)
    return _grid_source() + text


@cuda_cache(maxsize=None)
def _brick_module():
    from gpuwm.core import kernels
    return kernels.compile_diffusion_source(
        _brick_source(), "gpuwm.core.les_brick_8_8_8_0", kernels.DIFFUSION_OPTIONS)


def _field_arg(pairs):
    desc = np.zeros((2, _MAX_FIELDS), np.uint64)
    for n, (field, tendency) in enumerate(pairs):
        desc[:, n] = field.data.ptr, tendency.data.ptr
    return desc.reshape(-1).view(np.dtype(("V", desc.nbytes)))


def _launch(common, shape, phb3d, kh, khv, pairs, *, compact=False, brick=False):
    nz, ny, nx = shape
    arg = _field_arg(pairs)
    block = _BRICK if brick else _moisture_block(nz, compact)
    bx, by, bz = block
    grid = ((nx - 1) // (bx - 1) + 1, (ny - 1) // (by - 1) + 1,
            (nz - 1) // (bz - 2) + 1)
    kernel = (_brick_module().get_function("les_brick") if brick
              else _module().get_function("les_scalar_stress"))
    kernel(grid, block, (*common, kh, khv, arg, np.int32(len(pairs)),
                       np.int32(nz), np.int32(ny), np.int32(nx), np.int32(phb3d)))


def mix_thermal(state, cfg, km, kh, theta):
    """Complete theta diffusion and, for an admitted storm, TKE diffusion.

    The shear and K launches finish reading deformation before these
    stores. Keep the existing surface launch and both open-ring resets.
    """
    from gpuwm.core import dycore

    # The dense TKE update must reproduce both FTZ passes of the RHS.
    energy = cfg.km_opt == 2 and les_fast.storm_operator(cfg, "TKE_DIFFUSION")
    if not energy and (cfg.km_opt != 3 or not les_fast.selected("THERMAL", cfg) or not _eligible(cfg)):
        return False
    data = _thermal_data(state, km, kh, theta, energy)
    if data is None or _march_only():
        return False
    args = dycore._wrf_smag_grid_args(state, cfg, time_t=True)
    _thermal_launch(args, state.phb.ndim == 3, energy, *data)
    return True


def _thermal_data(state, km, kh, theta, energy):
    thb = state.thb
    if thb.shape not in (kh.shape, (kh.shape[0],)):
        return None
    # Four exchange fields and both tendencies already have dedicated rows.
    th = state.scratch(kh.shape, "smag_rth")
    khv = state.scratch(kh.shape, "smag_khv")
    kmv = state.scratch(kh.shape, "smag_kmv")
    tke = state.tke0 if energy else theta
    rhs = state.scratch(kh.shape, "smag_rtke") if energy else th
    data = (kh, khv, km, kmv, theta, thb, tke, th, rhs)
    if not all(a.dtype == np.float32 and a.flags.c_contiguous for a in data):
        return None
    return data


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


# Theta, TKE and the moisture rows of the scheme, with the fields of one block:
# 16 rows for NSSL, 8 for Thompson.
_MARCH_GROUP = {18: 6, 10: 5}
_MARCH_VARIANTS = ((3, 32, 8), (3, 16, 16), (3, 16, 8), (6, 32, 8), (6, 16, 8), (6, 16, 16),
                   (5, 32, 8), (5, 16, 8), (5, 16, 16), (10, 16, 8), (10, 32, 4))


def mix_all(state, cfg, km, kh, theta, rows):
    """Finish the energy and brick passes together for the full inventory."""
    if (cfg.km_opt != 2 or not rows or len(rows) + 2 not in _MARCH_GROUP
            or not les_fast.storm_operator(cfg, "MARCH")
            or not les_fast.storm_operator(cfg, "TKE_DIFFUSION")
            or not supported(cfg) or not les_fast.selected("SCALAR_TILE", cfg)
            or not les_fast.storm_operator(cfg, "BRICK")):
        return False
    data = _thermal_data(state, km, kh, theta, True)
    if data is None:
        return False
    moisture = _moisture_data(state, kh, rows)
    if moisture is None:
        return False
    pairs, slots, _ = moisture
    if len(slots) != len(rows) or "smag_rtke" in slots:
        return False
    from gpuwm.core import dycore
    args = dycore._wrf_smag_grid_args(state, cfg, time_t=True)
    les_march(args, state.phb.ndim == 3, *data, pairs)
    return True


def _march_source(fields_per_group, tile_x, tile_y):
    if (fields_per_group, tile_x, tile_y) not in _MARCH_VARIANTS:
        raise ValueError("unsupported LES march variant")
    helpers = _CUDA[:_CUDA.index('extern "C" __global__')]
    return (_grid_source() + "\n#define GPUWM_LES_THERMAL 1\n" + helpers
            + f"constexpr int group = {fields_per_group}, sx = {tile_x}, sy = {tile_y};\n"
            + _MARCH_CUDA)


@cuda_cache(maxsize=None)
def _march_module(fields_per_group, tile_x, tile_y):
    from gpuwm.core import kernels
    return kernels.compile_diffusion_source(
        _march_source(fields_per_group, tile_x, tile_y),
        f"gpuwm.core.les_march_{fields_per_group}_{tile_x}_{tile_y}",
        kernels.DIFFUSION_OPTIONS)


def _march_grid(shape, count, fields_per_group, tile_x, tile_y):
    # West/south supply samples, east/north supply fluxes.
    _, ny, nx = shape
    return ((nx - 1) // (tile_x - 2) + 1, (ny - 1) // (tile_y - 2) + 1,
            count // fields_per_group)


def les_march(common, phb3d, kh, khv, km, kmv, theta, thb, tke, th, rhs, pairs,
              fields_per_group=None, tile_x=32, tile_y=8):
    """Launch one group of columns per block. Pairs are the moisture rows."""
    count = len(pairs) + 2
    group = fields_per_group or _MARCH_GROUP.get(count)
    if not group or count % group:
        raise ValueError("no LES march for this number of moisture rows")
    fields = _field_arg([(theta, th), (tke, rhs), *pairs])
    kernel = _march_module(group, tile_x, tile_y).get_function("les_march")
    grid = _march_grid(kh.shape, count, group, tile_x, tile_y)
    tail = tuple(map(np.int32, (thb.ndim == 3, *kh.shape, phb3d)))
    kernel(grid, (tile_x, tile_y, 1), (*common, kh, khv, km, kmv, thb, fields, *tail))


_CUDA = r"""
// Same options as the reference diffusion module. Fast numerics allows
// contraction. Spell out the sm_120 NVRTC order wherever a change of
// expression context (a loop or a shared-memory exchange) could alter it.
#ifndef GPUWM_WRF_EXACT_C_DIFFUSION
#error LES scalar mixing requires WRF diffusion arithmetic
#endif

#ifdef GPUWM_LES_THERMAL
// Only the two CuPy updates of rtke, each a float32 multiply followed
// by a separate in-place addition, flush inputs and outputs. Keep the
// diffusion and theta expressions in the original IEEE mode.
__device__ __forceinline__ real les_tke_accumulate(real seed, real increment) {
    real doubled, sum;
    asm("mul.rn.ftz.f32 %0, %1, 0f40000000;" : "=f"(doubled) : "f"(increment));
    asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(sum) : "f"(seed), "f"(doubled));
    return sum;
}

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
    __device__ __forceinline__ real value(int at, real raw) const {
        return energy ? raw : __fadd_rn(raw, __fsub_rn(b(at), 300.f));
    }
    __device__ __forceinline__ real operator[](int at) const {
        return value(at, var[at]);
    }
    __device__ __forceinline__ real delta(int hi, int lo, real d) const {
        return energy ? d : __fadd_rn(d, __fsub_rn(b(hi), b(lo)));
    }
    __device__ __forceinline__ real delta(int hi, int lo) const {
        return delta(hi, lo, __fsub_rn(var[hi], var[lo]));
    }
};
#endif

struct LesFields {
    const real *src[32];
    real *out[32];
};

// The weights, multiplication order and end rows are wrf_scalar_w_[xy]face.
// Only the interior stencil is common to the two directions.
__device__ __forceinline__
real les_weight(const WrfSmagGrid& q, int kw, real upper, real lower) {
    return __fmaf_rn(q.fnm[kw], upper, __fmul_rn(q.fnp[kw], lower));
}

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
    return les_weight(q, kw, v[at-offset] + v[at], v[at-plane-offset] + v[at-plane]);
}

__device__ __forceinline__
real les_avg(const WrfSmagGrid& q, int kw, real upper, real lower) {
    return __fmul_rn(0.5f, __fmaf_rn(q.fnp[kw], lower, __fmul_rn(q.fnm[kw], upper)));
}

__device__ __forceinline__
real les_avg(const WrfSmagGrid& q, const real *flux, int kw, int at, int offset, int plane) {
    if (kw == 0 || kw == q.nz) return 0.0f;
    return les_avg(q, kw, flux[at+offset] + flux[at], flux[at+offset-plane] + flux[at-plane]);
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
            out[index] = energy
                ? les_tke_accumulate(les_tke_accumulate(out[index], 0.f), 0.f)
                : 0.f;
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
                real with_h = les_tke_accumulate(out[at], h);
                out[at] = les_tke_accumulate(with_h, __fadd_rn(0.f,vd));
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


_MARCH_CUDA = r"""
#define M_INLINE __device__ __forceinline__
#define ADD __fadd_rn
#define SUB __fsub_rn
#define MUL __fmul_rn
#define DIV __fdiv_rn
#define FMA __fmaf_rn

constexpr int tile = sx*sy;
struct Samples {
    real value[group][tile];
    real base[tile], pert[tile], rho[tile], dz[tile], heat[tile], momentum[tile];
};

struct Flux {
    real x[group][tile], y[group][tile], zx[tile], zy[tile];
};

struct Column {
    real raw, west, south, wx, wy, delta, lower;
    real ax, ay;
};

struct History { real x, y, div; };
struct Level { real mx, my, rz, quotient, dnw, seed; };

M_INLINE real translate(real v, real b, bool theta) {
    return theta ? ADD(v,SUB(b,300.f)) : v;
}

M_INLINE real ground(const WrfSmagGrid& q, real a, real b, real c, real d) {
    return FMA(q.cf3,d,FMA(q.cf2,c,FMA(q.cf1,b,a)));
}

M_INLINE real extrapolate(real v, real below, real dnw, real dn) {
    return DIV(MUL(MUL(SUB(v,below),0.5f),dnw),dn);
}

M_INLINE real slope(const Samples& s, int t, int p, real rd) {
    return ADD(DIV(MUL(rd,SUB(s.base[t],s.base[p])),G),
               DIV(MUL(rd,SUB(s.pert[t],s.pert[p])),G));
}

M_INLINE real coeff(real map, real a, real b, real rho) {
    return MUL(-map,MUL(MUL(MUL(0.5f,ADD(a,b)),0.5f),rho));
}

M_INLINE real tendency(Level l, History f, real dx, real dy, real vd, bool energy) {
    real d = SUB(FMA(-l.rz,MUL(l.mx,dx),f.div),MUL(MUL(l.my,dy),l.rz));
    real h = FMA(l.quotient,d,0.f);
    return energy ? les_tke_accumulate(les_tke_accumulate(l.seed,h),ADD(0.f,vd)) : ADD(h,vd);
}

struct March {
    Column col[group];
    Level prev;
    real zlo, z, zx, zy, pairx, pairy, rho, hv, mv, base;
    real map, mu, mvv, n, l;
    int t, h, start;
    bool owner, ring;

    template<bool Lid>
    M_INLINE void step(const WrfSmagGrid& q, const real *kh, const real *khv,
                       const real *km, const real *kmv, const real *thb, bool spatial,
                       const LesFields& fields, int k, Samples& s, Flux& f,
                       History (&saved)[group][tile]) {
        const int nx = q.nx, plane = nx*q.ny, at = h+k*plane, above = at+plane;
        const int west = t-(threadIdx.x != 0), south = t-sx*(threadIdx.y != 0);
        const int next = Lid ? k-1 : k+1;
        const int other = h+next*plane;

        // Load the entire column slice before the first division.
        real b = q.phb[q.phb3d ? above : k+1], p = q.php[above];
        real alt = q.alt[at], vapor = q.qv[at];
        real heat = kh[at], momentum = km[at], vh = khv[at], vm = kmv[at];
        real dnw = q.dnw[k];
        real bn = thb[spatial ? other : next];
        real seed = !start && owner ? fields.out[1][at] : 0.f;
        real raw[group];
        #pragma unroll
        for (int r=0; r<group; ++r)
            raw[r] = fields.src[start+r][other];
        real wn = Lid ? 0.f : q.fnm[k+1], wp = Lid ? 0.f : q.fnp[k+1];
        real dn = Lid ? q.dn[k] : 1.f;

        real density = MUL(DIV(1.f,alt),q.moist ? ADD(1.f,vapor) : 1.f);
        real top = DIV(ADD(b,p),G);
        real rz = DIV(1.f,SUB(top,z)), zu = DIV(2.f,SUB(top,zlo));
        real dz = DIV(1.f,rz);
        real quotient = DIV(G,MUL(dnw,rz));
        s.base[t] = b; s.pert[t] = p; s.rho[t] = density; s.dz[t] = dz;
        s.heat[t] = heat; s.momentum[t] = momentum;
        #pragma unroll
        for (int r=0; r<group; ++r)
            s.value[r][t] = translate(raw[r],bn,start+r == 0);
        // All readers of the previous flux plane finish before its reuse.
        __syncthreads();

        real zx1 = slope(s,t,west,q.rdx), zy1 = slope(s,t,south,q.rdy);
        real rx = DIV(2.f,ADD(dz,s.dz[west])), ry = DIV(2.f,ADD(dz,s.dz[south]));
        real tmpx = MUL(0.5f,ADD(zx,zx1)), tmpy = MUL(0.5f,ADD(zy,zy1));
        real rhox = ADD(s.rho[west],density), rhoy = ADD(s.rho[south],density);
        real cx = coeff(mu,s.heat[west],heat,rhox), cy = coeff(mvv,s.heat[south],heat,rhoy);
        real tx = coeff(mu,s.momentum[west],momentum,rhox);
        real ty = coeff(mvv,s.momentum[south],momentum,rhoy);
        real mix = FMA(l,rho,MUL(n,density));
        real hi = -MUL(FMA(n,vh,MUL(l,hv)),mix), tv = -MUL(FMA(n,vm,MUL(l,mv)),mix);
        // At k the face with the saved delta closes the vertical term for k-1.
        real vd[group];
        if (k && owner && !ring) {
            #pragma unroll
            for (int r=0; r<group; ++r) {
                Column& c = col[r];
                real upper = MUL(MUL(start+r == 1 ? tv : hi,c.delta),zu);
                vd[r] = DIV(MUL(G,SUB(upper,c.lower)),prev.dnw);
                c.lower = upper;
            }
        }
        f.zx[t] = zx1; f.zy[t] = zy1;
        #pragma unroll
        for (int r=0; r<group; ++r) {
            Column& c = col[r];
            bool theta = start+r == 0, energy = start+r == 1;
            real mid = translate(c.raw,base,theta);
            real a = s.value[r][t], w = s.value[r][west], v = s.value[r][south];
            real wx, wy;
            if (Lid) {
                real end = ADD(mid,extrapolate(mid,a,dnw,dn));
                wx = ADD(ADD(end,c.west),extrapolate(c.west,w,dnw,dn));
                wy = ADD(ADD(end,c.south),extrapolate(c.south,v,dnw,dn));
            } else {
                wx = FMA(wn,ADD(w,a),MUL(wp,ADD(c.west,mid)));
                wy = FMA(wn,ADD(v,a),MUL(wp,ADD(c.south,mid)));
            }
            real vx = FMA(0.5f,wx,MUL(-0.5f,c.wx)), vy = FMA(0.5f,wy,MUL(-0.5f,c.wy));
            f.x[r][t] = MUL(energy ? tx : cx,FMA(-rx,MUL(tmpx,vx),MUL(q.rdx,SUB(mid,c.west))));
            f.y[r][t] = MUL(energy ? ty : cy,FMA(-ry,MUL(tmpy,vy),MUL(q.rdy,SUB(mid,c.south))));
            c.west = w; c.south = v; c.wx = wx; c.wy = wy;
        }
        __syncthreads();
        if (owner && !ring) {
            real east = f.zx[t+1], north = f.zy[t+sx];
            Level cur{MUL(map,MUL(0.25f,ADD(ADD(pairx,zx1),east))),
                      MUL(map,MUL(0.25f,ADD(ADD(pairy,zy1),north))),rz,quotient,dnw,seed};
            pairx = ADD(zx1,east); pairy = ADD(zy1,north);
            #pragma unroll
            for (int r=0; r<group; ++r) {
                Column& c = col[r];
                bool energy = start+r == 1;
                real x = f.x[r][t], e = f.x[r][t+1], y = f.y[r][t], u = f.y[r][t+sx];
                History value{ADD(e,x),ADD(u,y),FMA(MUL(map,q.rdy),SUB(u,y),
                              MUL(MUL(map,q.rdx),SUB(e,x)))};
                real ax = 0.f, ay = 0.f;
                real *out = fields.out[start+r];
                if (k) {
                    History old = saved[r][t];
                    ax = MUL(0.5f,FMA(l,old.x,MUL(n,value.x)));
                    ay = MUL(0.5f,FMA(l,old.y,MUL(n,value.y)));
                    out[at-plane] = tendency(prev,old,SUB(ax,c.ax),SUB(ay,c.ay),vd[r],energy);
                }
                if (Lid) {
                    real vd = DIV(MUL(G,SUB(0.f,c.lower)),dnw);
                    out[at] = tendency(cur,value,SUB(0.f,ax),SUB(0.f,ay),vd,energy);
                }
                c.ax = ax; c.ay = ay;
                saved[r][t] = value;
            }
            prev = cur;
        } else if (owner) {
            #pragma unroll
            for (int r=0; r<group; ++r) {
                fields.out[start+r][at] = start+r == 1
                    ? les_tke_accumulate(les_tke_accumulate(seed,0.f),0.f) : 0.f;
            }
        }
        #pragma unroll
        for (int r=0; r<group; ++r) {
            real delta = SUB(raw[r],col[r].raw);
            col[r].delta = start+r == 0 ? ADD(delta,SUB(bn,base)) : delta;
            col[r].raw = raw[r];
        }
        n = wn; l = wp; zlo = z; z = top; zx = zx1; zy = zy1;
        rho = density; hv = vh; mv = vm; base = bn;
    }
};

extern "C" __global__ __launch_bounds__(tile, (group == 3 && tile == 128 ? 640 : 512)/tile)
void les_march(WRF_SMAG_GRID_ARGS, const real *kh, const real *khv,
               const real *km, const real *kmv, const real *thb, const __grid_constant__ LesFields fields,
               int thb3d, int nz, int ny, int nx, int phb3d)
{
    constexpr int boundary_x = 1, boundary_y = 1;
    WRF_SMAG_MAKE_GRID;
    __shared__ Samples s;
    __shared__ Flux f;
    __shared__ History saved[group][tile];
    const int x = threadIdx.x, y = threadIdx.y;
    const int i0 = int(blockIdx.x)*(sx-2)+x-1, j0 = int(blockIdx.y)*(sy-2)+y-1;
    const int i = min(max(i0,0),nx-1), j = min(max(j0,0),ny-1);
    const int h = j*nx+i, plane = nx*ny, start = blockIdx.z*group;
    March m{};
    m.map = msft[h]; m.mu = msfu[j*(nx+1)+i]; m.mvv = msfv[h];
    m.t = y*sx+x; m.h = h; m.start = start;
    m.owner = x && y && x < sx-1 && y < sy-1 && i0 < nx && j0 < ny;
    m.ring = !i || !j || i == nx-1 || j == ny-1;
    m.z = m.zlo = wrf_exact_z_at_w(q,0,j,i);
    m.zx = wrf_zx(q,0,j,i); m.zy = wrf_zy(q,0,j,i);
    m.pairx = ADD(m.zx,wrf_zx(q,0,j,i+1));
    m.pairy = ADD(m.zy,wrf_zy(q,0,j+1,i));
    m.base = thb[thb3d ? h : 0];
    #pragma unroll
    for (int r=0; r<group; ++r) {
        const real *var = fields.src[start+r];
        bool theta = start+r == 0;
        int w = h-(i != 0), v = h-nx*(j != 0);
        auto sample = [&](int k, int a) {
            int at = k*plane+a;
            return translate(var[at],thb[thb3d ? at : k],theta);
        };
        real mid = sample(0,h), west = sample(0,w), south = sample(0,v);
        real b = FMA(cf3,sample(2,h),FMA(cf1,mid,MUL(cf2,sample(1,h))));
        m.col[r].raw = var[h]; m.col[r].west = west; m.col[r].south = south;
        m.col[r].wx = ground(q,b,west,sample(1,w),sample(2,w));
        m.col[r].wy = ground(q,b,south,sample(1,v),sample(2,v));
    }
    #pragma unroll 1
    for (int k=0; k<nz-1; ++k)
        m.step<false>(q,kh,khv,km,kmv,thb,thb3d,fields,k,s,f,saved);
    m.step<true>(q,kh,khv,km,kmv,thb,thb3d,fields,nz-1,s,f,saved);
}
"""

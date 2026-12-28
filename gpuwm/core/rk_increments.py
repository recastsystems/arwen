"""Accumulate the moist-theta RK sources in a single pass over the dry tendencies."""
from functools import lru_cache
import cupy as cp
import numpy as np

_CODE = r"""
// Combine only the three arrays of held increments. The RK tendency
// is already live; never pre-add two sources before adding to the
// current tendency. Each operator rounds like the individual launches.
extern "C" __global__
void held_increment(float* __restrict__ u, float* __restrict__ v, float* __restrict__ w,
                    float* __restrict__ th, const float* __restrict__ pu,
                    const float* __restrict__ pv, const float* __restrict__ pt,
                    const float* __restrict__ fu, const float* __restrict__ fv,
                    const float* __restrict__ fw, const float* __restrict__ ft,
                    const float* __restrict__ hd, const float* __restrict__ mub,
                    const float* __restrict__ mup, const float* __restrict__ c1,
                    const float* __restrict__ c2, const float* __restrict__ msft,
                    int nz, int ny, int nx)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int k = blockIdx.y;
    int plane = ny*nx, su = plane+ny, sv = plane+nx;
    if (c < su) {
        int i = k*su + c;
        u[i] = __fadd_rn(__fadd_rn(u[i],pu[i]),fu[i]);
    }
    if (c < sv) {
        int i = k*sv + c;
        v[i] = __fadd_rn(__fadd_rn(v[i],pv[i]),fv[i]);
    }
    if (c >= plane) return;
    int i = k*plane + c;
    float mu = __fadd_rn(mub[c],mup[c]);
    float mass = __fadd_rn(__fmul_rn(c1[k],mu),c2[k]);
    float heat = __fdiv_rn(__fmul_rn(mass,hd[i]),msft[c]);
    th[i] = __fadd_rn(__fadd_rn(__fadd_rn(th[i],pt[i]),heat),ft[i]);
    w[i] = __fadd_rn(w[i],fw[i]);
    if (k == nz-1) w[i+plane] = __fadd_rn(w[i+plane],fw[i+plane]);
}
"""
@lru_cache(maxsize=16)
def _kernel(device):
    from gpuwm.core.kernels import _load_module_preserving_subnormals
    from gpuwm.core.dycore_fast import FAST_UNIT_OPTIONS
    module = _load_module_preserving_subnormals("held_increment", _CODE, FAST_UNIT_OPTIONS)
    return module.get_function("held_increment")


def launch(state, physics):
    nz, ny, nx = state.rth_t.shape
    targets = (state.ru_t, state.rv_t, state.rw_t, state.rth_t)
    fixed = (state.scratch(state.ru_t.shape, "smag_ru"),
             state.scratch(state.rv_t.shape, "smag_rv"),
             state.scratch(state.rw_t.shape, "smag_rw"),
             state.scratch(state.rth_t.shape, "smag_rth"))
    grid = ((ny * nx + max(ny, nx) + 255) // 256, nz)
    _kernel(int(cp.cuda.Device().id))(
        grid, (256,),
        (*targets, physics.ru, physics.rv, physics.rtheta, *fixed, state.h_diabatic,
         state.mub2d, state.mup, state.c1h, state.c2h, state.msft,
         np.int32(nz), np.int32(ny), np.int32(nx)))


# The ordinary PGF helper spells out every unflushed pressure rounding.
# Rotation, in contrast, must still contract as it did in coriolis_map.
# Reuse those two bodies and intercept just their final tendency writes.
_MAPPED_ARGS = r"""
    float* __restrict__ th,
    const float* __restrict__ pu, const float* __restrict__ pv,
    const float* __restrict__ pt, const float* __restrict__ fu,
    const float* __restrict__ fv, const float* __restrict__ fw,
    const float* __restrict__ ft, const float* __restrict__ hd,
    const real* __restrict__ p, const real* __restrict__ pb,
    const real* __restrict__ al, const real* __restrict__ alt,
    const real* __restrict__ php, const real* __restrict__ phb,
    const real* __restrict__ mup, const real* __restrict__ mub2d,
    const real* __restrict__ c1h, const real* __restrict__ c2h,
    const real* __restrict__ rdnw, real cf1, real cf2, real cf3,
    int top_lid, real cfn, real cfn1,
    const real* __restrict__ cqu, const real* __restrict__ cqv,
"""

_MAPPED_CELL = r"""
    constexpr int boundary_x = 1, boundary_y = 1;
    constexpr int st = ny * nx, nxf = nx + 1, nyf = ny + 1;
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= st) return;
    int j = r / nx, i = r - j * nx;
    int k = blockIdx.y;
    int iu = k * ny * nxf + j * nxf + i;
    int iv = k * nyf * nx + j * nx + i;
    int idx = k * st + r;
    float du = 0.0f, dv = 0.0f, dw = 0.0f;
"""

# Pressure is subtracted from advection BEFORE adding the rotation term.
# In particular, never add a precomputed difference to the tendency.
_FACE = r"""
        int out = {index};
        real pg = pgf_face(cA, cB, k, st, nz, {rd}, 0.5f * {rd},
                           p, pb, al, alt, php, phb, mup, mub2d,
                           c1h, c2h, rdnw, fzm, fzp,
                           cf1, cf2, cf3, 1, top_lid, cfn, cfn1);
        d{axis} = rn_sub(r{axis}_t[out], rn_mul(cq{axis}[out], pg)) + t;
"""

_MAPPED_HELD = r"""
    // On the first and last normal faces only the held terms apply.
    // Keep the incoming sign of zero where the rotation stencil is absent.
    auto accumulate = [](float a, float b, float c) {
        return __fadd_rn(__fadd_rn(a, b), c);
    };
    real tu = accumulate(i ? du : ru_t[iu], pu[iu], fu[iu]);
    real tv = accumulate(j ? dv : rv_t[iv], pv[iv], fv[iv]);
#if PREPARE_RELAXATION
    // U and V each have a different high side. Their extra outer faces
    // below are always in the frame, as d is positive on this path.
    bool interior = i >= d && j >= d && i < nx - d && j < ny - d;
    if (i >= d && j >= d && i < nxf - d && j < ny - d) tu = __fadd_rn(tu, 0.0f);
    if (i >= d && j >= d && i < nx - d && j < nyf - d) tv = __fadd_rn(tv, 0.0f);
#endif
    ru_t[iu] = tu;
    rv_t[iv] = tv;
    if (r < ny) {
        int end = k * ny * nxf + (r + 1) * nxf - 1;
        ru_t[end] = accumulate(ru_t[end], pu[end], fu[end]);
    }
    if (r < nx) {
        int end = k * nyf * nx + st + r;
        rv_t[end] = accumulate(rv_t[end], pv[end], fv[end]);
    }
    real rw = __fadd_rn(k ? rw_t[idx] + dw : rw_t[idx], fw[idx]);
#if PREPARE_RELAXATION
    // openbc.cu w_damp after the held term and before the interior
    // addition. The CFL threshold is sensitive to contraction.
    if (k) {
        real m = __fadd_rn(__fmul_rn(c1f[k], __fadd_rn(mub2d[r], mup[r])), c2f[k]);
        real vert_cfl = fabsf(__fmul_rn(__fmul_rn(__fdiv_rn(ww[idx], m), rdnw[k]), dt));
        if (vert_cfl > onset) {
            real damp = __fmul_rn(copysignf(1.0f, w[idx]), 0.3f);
            damp = __fmul_rn(damp, __fsub_rn(vert_cfl, crit));
            rw = __fsub_rn(rw, __fmul_rn(damp, m));
        }
    }
    if (interior) rw = __fadd_rn(rw, 0.0f);
#endif
    rw_t[idx] = rw;
    if (k == nz - 1) {
        real top = __fadd_rn(rw_t[idx + st], fw[idx + st]);
#if PREPARE_RELAXATION
        if (interior) top = __fadd_rn(top, 0.0f);
#endif
        rw_t[idx + st] = top;
    }
    real mass = __fadd_rn(__fmul_rn(c1h[k], mut[r]), c2h[k]);
    real heat = __fdiv_rn(__fmul_rn(mass, hd[idx]), msft[r]);
    real tt = __fadd_rn(accumulate(th[idx], pt[idx], heat), ft[idx]);
#if PREPARE_RELAXATION
    if (interior) tt = __fadd_rn(tt, 0.0f);
#endif
    th[idx] = tt;
}
"""


def _mapped_source(shape, prepare=False):
    from gpuwm.core import kernel_shape, kernels
    pressure = kernels.module_source("dycore")
    pressure = pressure[:pressure.index('extern "C" __global__\nvoid slow_pgf(')]
    rotation = kernels.module_source("coriolis_map")
    start = rotation.index("static __device__ __forceinline__\nreal rw_at(")
    index = rotation.index("    int tid =", start)
    body = rotation.index("    // WRF open/specified bounds", index)
    source = (pressure + rotation[start:index] + _MAPPED_CELL
              + rotation[body:rotation.rindex("}")] + _MAPPED_HELD)
    edits = [
        ("int boundary_x, int boundary_y,", _MAPPED_ARGS),
        ("rw_t[(size_t)k * st + c] += e", "dw = e"),
        ("void coriolis_curvature(", "void mapped_dry_increment("),
    ]
    for axis, xyz in (("u", "ny, nxf"), ("v", "nyf, nx")):
        face = f"I3S(k, j, i, {xyz})"
        edits.append((f"r{axis}_t[{face}] += t;",
                      _FACE.format(axis=axis, index=face, rd="rdx" if axis == "u" else "rdy")))
    for old, new in edits:
        if source.count(old) != (2 if old.startswith("rw_t") else 1):
            raise RuntimeError(f"mapped RK stencil changed at {old!r}")
        source = source.replace(old, new)
    defines = tuple(zip(("GPUWM_SHAPE_NZ", "GPUWM_SHAPE_NY", "GPUWM_SHAPE_NX"), shape))
    source = kernel_shape.specialize_source(
        "coriolis_map", source.replace("size_t", "int"), defines,
        functions=("mapped_dry_increment",))
    if prepare:
        start = source.index("void mapped_dry_increment(")
        end = source.rindex(")", start, source.index("{", start))
        source = ("#define PREPARE_RELAXATION 1\n" + source[:end]
                  + ", const float* ww, float dt, float onset, float crit, int d"
                  + source[end:])
    # At 128 threads per block, eight blocks permit 64 registers per
    # thread on SM 12.0. The combined stencil fits without spills.
    return source.replace("void mapped_dry_increment(",
                          "void __launch_bounds__(128, 8) mapped_dry_increment(")


@lru_cache(maxsize=16)
def _mapped_kernel(device, shape, prepare=False):
    from gpuwm.core import kernels, dycore_fast
    module = kernels._load_module_preserving_subnormals(
        "mapped_dry_increment", _mapped_source(shape, prepare), dycore_fast.FAST_UNIT_OPTIONS)
    return module.get_function("mapped_dry_increment")


def launch_mapped(state, cfg, physics, ru, rv, cq):
    """Consume advection and buoyancy after the pure theta export."""
    _launch_mapped(state, cfg, physics, ru, rv, cq, ())


def launch_mapped_relaxed(state, cfg, physics, ru, rv, cq, ww, onset, width):
    """The explicit vertical transport path uses cfg.w_crit_cfl directly."""
    _launch_mapped(state, cfg, physics, ru, rv, cq,
                   (ww, np.float32(cfg.dt), np.float32(onset),
                    np.float32(cfg.w_crit_cfl), np.int32(width)))


def _launch_mapped(state, cfg, physics, ru, rv, cq, relaxation):
    nz, ny, nx = shape = state.p.shape
    fixed = (state.scratch(state.ru_t.shape, "smag_ru"),
             state.scratch(state.rv_t.shape, "smag_rv"),
             state.scratch(state.rw_t.shape, "smag_rw"),
             state.scratch(state.rth_t.shape, "smag_rth"))
    _mapped_kernel(int(cp.cuda.Device().id), shape, bool(relaxation))(
        ((ny * nx + 127) // 128, nz), (128,),
        (ru, rv, state.u, state.v, state.w, state.total_mu(),
         state.msft, state.msfu, state.msfv, state.f, state.e, state.sina, state.cosa,
         state.c1f, state.c2f, state.fnm, state.fnp,
         np.float32(1.0 / cfg.dx), np.float32(1.0 / cfg.dy),
         state.ru_t, state.rv_t, state.rw_t, state.rth_t,
         physics.ru, physics.rv, physics.rtheta, *fixed, state.h_diabatic,
         state.p, state.pb, state.al, state.alt,
         state.php, state.phb, state.mup, state.mub2d,
         state.c1h, state.c2h, state.rdnw, state.cf1, state.cf2, state.cf3,
         np.int32(cfg.top_lid), state.cfn, state.cfn1, cq[0], cq[1],
         np.int32(nz), np.int32(ny), np.int32(nx), *relaxation))


_THERMAL = r"""
extern "C" __global__
void mapped_theta_rate(float* __restrict__ thermal,
                       const float* __restrict__ qv, const float* __restrict__ dry,
                       const float* __restrict__ vapour, const float* __restrict__ msft,
                       float ratio, int plane)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= plane) return;
    int i = blockIdx.y * plane + col;
    float mapped = __fdiv_rn(vapour[i], msft[col]);
    float factor = __fadd_rn(1.0f, __fmul_rn(ratio, qv[i]));
    thermal[i] = __fadd_rn(__fmul_rn(factor, dry[i]),
        __fmul_rn(__fdiv_rn(__fmul_rn(ratio, thermal[i]), factor), mapped));
}

extern "C" __global__
void mixing_temperature(const float* __restrict__ thp, const float* __restrict__ base,
                        float* __restrict__ out, int size, int coordinate)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    // Coordinate diffusion and the sixth-order filter take different
    // departures. Preserve the intermediate rounding of each.
    out[i] = coordinate ? __fsub_rn(__fadd_rn(thp[i], base[i]), 300.0f)
                        : __fadd_rn(__fsub_rn(base[i], 300.0f), thp[i]);
}
"""


@lru_cache(maxsize=16)
def _thermal_module(device):
    from gpuwm.core.kernels import _load_module_preserving_subnormals
    from gpuwm.core.dycore_fast import FAST_UNIT_OPTIONS
    return _load_module_preserving_subnormals("rk_thermal", _THERMAL, FAST_UNIT_OPTIONS)


def _dense(a, shape):
    return (isinstance(a, cp.ndarray) and a.dtype == np.float32
            and a.shape == shape and a.flags.c_contiguous)


def convert_mapped_rate(state, physics, previous):
    """Use the private t_1 temperature for the converted rate at its last use."""
    from gpuwm.core import constants
    shape = state.thp.shape
    nz, ny, nx = shape
    if (not state.has_msf or nz > 65535 or nz * ny * nx >= 2**31
            or not _dense(state.msft, (ny, nx))
            or not all(_dense(a, shape) for a in
                       (previous, state.qv0, physics.rtheta, physics.rqv))):
        return False
    kernel = _thermal_module(int(cp.cuda.Device().id)).get_function("mapped_theta_rate")
    kernel(((ny * nx + 255) // 256, nz), (256,),
           (previous, state.qv0, physics.rtheta, physics.rqv, state.msft,
            np.float32(constants.RVOVRD), np.int32(ny * nx)))
    physics.rtheta = previous
    return True


def mixing_temperature(thp, base, out, *, coordinate):
    """Write the requested departure into the existing mixing workspace."""
    if thp.size >= 2**31 or not all(_dense(a, thp.shape) for a in (thp, base, out)):
        return False
    kernel = _thermal_module(int(cp.cuda.Device().id)).get_function("mixing_temperature")
    kernel(((thp.size + 255) // 256,), (256,),
           (thp, base, out, np.int32(thp.size), np.int32(coordinate)))
    return True

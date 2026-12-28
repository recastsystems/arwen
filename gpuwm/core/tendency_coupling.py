"""WRF's physics-tendency mass coupling and A-grid-to-C-grid faces, fused.

Every PBL scheme ends its step in :func:`gpuwm.core.physics.
couple_ysu_tendencies` and every cumulus and radiation call in
:func:`~gpuwm.core.physics.couple_column_tendencies`: multiply each A-grid rate
by ``c1h*mut+c2h`` (``calculate_phy_tend``), zero the boundary ring on a
specified or nested domain (``add_a2a``), interpolate momentum onto the C-grid
faces (``add_a2c_u``/``add_a2c_v``) and divide by the map factors
(``rk_addtend_dry``).  As CuPy array expressions that was about 20 full-volume
launches per call, every step, for work that reads each rate once.

Two kernels do the same writes:

* :func:`couple_mass` computes ``chm`` and every coupled scalar rate, the
  boundary ring and the theta map-factor division in one pass, and optionally
  the mass-coupled momentum ``chm*du`` and ``chm*dv`` for the faces;
* :func:`couple_faces` is ``_couple_momentum_to_faces`` for those two arrays:
  the periodic face average, its duplicated last face, the open and specified
  face masks, the staggered map-factor division and the measured closure of
  the duplicated face after that division.

Both are exact transcriptions of the expressions they replace, operation by
operation.  Every multiply, add and divide is its ``_rn`` intrinsic, so NVRTC
cannot contract ``c1h*mut + c2h`` into an FMA where CuPy rounded the product
first, and ``chm`` is recomputed per element with the same two roundings as
the broadcast array.  A zeroed ring element is still divided by its map
factor, as the expressions did.  Callers holding anything other than
C-contiguous float32 CuPy arrays keep the expressions; :func:`ready` is the
test.
"""

from __future__ import annotations

from contextvars import ContextVar
from functools import lru_cache

import numpy as np

from gpuwm.wrf_exact import ENABLED as WRF_EXACT

_SOURCE = r"""
#ifdef GPUWM_MASS_PLANES
using RateIndex = int;
#else
using RateIndex = long long;
#endif
extern "C" __global__
void couple_mass_rates(const float* c1h, const float* c2h, const float* mut,
                       const float* msft,
                       const float* in0, const float* in1, const float* in2,
                       const float* in3, const float* in4, const float* in5,
                       float* out0, float* out1, float* out2,
                       float* out3, float* out4, float* out5,
                       const unsigned int present, const unsigned int wanted,
                       const int nslot, const int theta_slot,
                       const float* du, const float* dv,
                       float* mass_u, float* mass_v, const int momentum,
                       const int mask_ring, const int has_msf,
                       const RateIndex nz, const RateIndex ny,
                       const RateIndex nx)
{
    const RateIndex plane = ny * nx;
#ifdef GPUWM_MASS_PLANES
    const int k = blockIdx.y;
    const int cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= plane) return;
    const int idx = k * plane + cell;
#else
    const RateIndex idx = (RateIndex)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nz * plane) return;
    const RateIndex k = idx / plane;
    const RateIndex cell = idx - k * plane;
#endif
    const RateIndex j = cell / nx;
    const RateIndex i = cell - j * nx;
    // chm = c1h[:, None, None] * mut[None] + c2h[:, None, None]
    const float chm = __fadd_rn(__fmul_rn(c1h[k], mut[cell]), c2h[k]);
    if (momentum) {
        mass_u[idx] = __fmul_rn(chm, du[idx]);
        mass_v[idx] = __fmul_rn(chm, dv[idx]);
    }
    const bool ring = mask_ring
        && (j == 0 || j == ny - 1 || i == 0 || i == nx - 1);
    const float* const in[6] = {in0, in1, in2, in3, in4, in5};
    float* const out[6] = {out0, out1, out2, out3, out4, out5};
#ifdef GPUWM_MASS_PLANES
    #pragma unroll
    for (int s = 0; s < 6; ++s) {
        if (s >= nslot) break;
#else
    for (int s = 0; s < nslot; ++s) {
#endif
        if (!((wanted >> s) & 1u)) continue;
        // chm * rate, or the zero stack a missing rate stands for.
        float value = ((present >> s) & 1u)
            ? __fmul_rn(chm, in[s][idx]) : 0.0f;
        if (ring) value = 0.0f;
        if (s == theta_slot && has_msf) value = __fdiv_rn(value, msft[cell]);
        out[s][idx] = value;
    }
}

extern "C" __global__
void couple_faces(const float* mass_u, const float* mass_v,
                  const float* msfu, const float* msfv,
                  float* ru, float* rv,
                  const int mask_ring, const int open_x, const int open_y,
                  const int has_msf,
                  const long long nz, const long long ny, const long long nx)
{
    const long long nu = nz * ny * (nx + 1);
    const long long nv = nz * (ny + 1) * nx;
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nu) {
        const long long row = nx + 1;
        const long long k = idx / (ny * row);
        const long long r = idx - k * ny * row;
        const long long j = r / row;
        const long long f = r - j * row;
        // ru = 0.5 * (mass_u + roll(mass_u, 1, axis=2)); face nx repeats 0.
        const long long e = (f == nx) ? 0 : f;
        const long long w = (e == 0) ? nx - 1 : e - 1;
        const long long base = (k * ny + j) * nx;
        float value = __fmul_rn(0.5f,
                                __fadd_rn(mass_u[base + e], mass_u[base + w]));
        if (mask_ring) {
            if (j == 0 || j == ny - 1 || f == 0 || f == nx) value = 0.0f;
        } else if (open_x) {
            if (f == 0 || f == nx) value = 0.0f;
        }
        if (has_msf) {
            // The duplicated face is closed to face 0 after the division.
            const bool closed = !(mask_ring || open_x) && f == nx;
            value = __fdiv_rn(value, msfu[j * row + (closed ? 0 : f)]);
        }
        ru[idx] = value;
        return;
    }
    const long long t = idx - nu;
    if (t >= nv) return;
    const long long k = t / ((ny + 1) * nx);
    const long long r = t - k * (ny + 1) * nx;
    const long long g = r / nx;
    const long long i = r - g * nx;
    // rv = 0.5 * (mass_v + roll(mass_v, 1, axis=1)); face ny repeats 0.
    const long long e = (g == ny) ? 0 : g;
    const long long s = (e == 0) ? ny - 1 : e - 1;
    const long long base = k * ny * nx;
    float value = __fmul_rn(0.5f, __fadd_rn(mass_v[base + e * nx + i],
                                            mass_v[base + s * nx + i]));
    if (mask_ring) {
        if (g == 0 || g == ny || i == 0 || i == nx - 1) value = 0.0f;
    } else if (open_y) {
        if (g == 0 || g == ny) value = 0.0f;
    }
    if (has_msf) {
        const bool closed = !(mask_ring || open_y) && g == ny;
#if GPUWM_WRF_EXACT_C_BIGSTEP
        value = __fmul_rn(value,
            __fdiv_rn(1.0f, msfv[(closed ? 0 : g) * nx + i]));
#else
        value = __fdiv_rn(value, msfv[(closed ? 0 : g) * nx + i]);
#endif
    }
    rv[t] = value;
}
"""

_THREADS = 256
#: Rate slots one mass launch couples.
MAX_SLOTS = 6
_MODULE = None


@lru_cache(maxsize=16)
def _plane_kernel(device):
    from gpuwm.core.kernels import _load_module_preserving_subnormals

    # CuPy RawModule enables FTZ on the ordinary mass coupling.
    module = _load_module_preserving_subnormals(
        "couple_mass_planes", _SOURCE, ("-std=c++17", "-ftz=true", "-DGPUWM_MASS_PLANES=1"))
    return module.get_function("couple_mass_rates")


def _kernel(name):
    global _MODULE
    if _MODULE is None:
        import cupy as cp
        from gpuwm.certify.kernel_manifest import record_module
        from gpuwm.core.kernels import _compile_observed

        # A forecast translation unit, so the kernel manifest records it
        # (tests/test_kernel_manifest.py SITE_FILES).  CuPy's default
        # options, stated so the record says what was compiled.
        module = cp.RawModule(code=_SOURCE, options=())
        _compile_observed(module, "gpuwm.core.tendency_coupling")
        record_module("gpuwm.core.tendency_coupling", source=_SOURCE, options=(),
                      module=module)
        _MODULE = module
    from gpuwm.core.launch_observer import observed
    return observed(_MODULE.get_function(name), "gpuwm.core.tendency_coupling", name)


def ready(state, *arrays, mut=None) -> bool:
    """True when the state's coupling arrays and ``arrays`` suit the kernels.

    Every array must be a C-contiguous float32 CuPy array; the rates must be
    ``(nz, ny, nx)``, ``mut`` (when given) ``(ny, nx)`` and the metric arrays
    their documented shapes.
    """
    try:
        import cupy as cp
    except ImportError:  # pragma: no cover - the driver imports CuPy
        return False

    def ok(a, shape):
        return (type(a) is cp.ndarray and a.dtype == np.float32
                and a.flags.c_contiguous and a.shape == shape)

    nz, ny, nx = (int(n) for n in state.p.shape)
    metrics = [(state.c1h, (nz,)), (state.c2h, (nz,))]
    if mut is not None:
        metrics.append((mut, (ny, nx)))
    if state.has_msf:
        metrics += [(state.msft, (ny, nx)), (state.msfu, (ny, nx + 1)),
                    (state.msfv, (ny + 1, nx))]
    return (all(ok(a, shape) for a, shape in metrics)
            and all(ok(a, (nz, ny, nx)) for a in arrays))


def _output(cp, shape, previous):
    """Reuse an owned, fully overwritten rate buffer when its layout fits."""
    if (type(previous) is cp.ndarray and previous.shape == shape
            and previous.dtype == cp.float32 and previous.flags.c_contiguous):
        return previous
    return cp.empty(shape, dtype=cp.float32)


# A PBL call feeds these two outputs directly into couple_faces on
# the same stream. The RK acoustic seed overwrites every U/V point.
_WIND_WORK = ContextVar("coupling_wind_work", default=None)
# Keep one-call status in this scope, never on a checkpointed driver.
_COMPOSED = ContextVar("coupling_composed_pbl", default=None)


def compute_before_acoustics(state, cfg):
    """Lend the uninitialized acoustic winds for the PBL call only."""
    token = _WIND_WORK.set(state)
    mark = _COMPOSED.set(None)
    try:
        return state.physics.compute(state, cfg)
    finally:
        _COMPOSED.reset(mark)
        _WIND_WORK.reset(token)


def _momentum_work(cp, state, shape, operands):
    if state is _WIND_WORK.get():
        size = int(np.prod(shape))
        u, v = state.u_pp, state.v_pp
        if all(type(a) is cp.ndarray and a.flags.c_contiguous
               and a.dtype == cp.float32 and a.size >= size for a in (u, v)):
            # Check actual subranges: a whole workspace can be one allocation.
            def distinct(a, b):
                return (a.data.ptr + a.nbytes <= b.data.ptr
                        or b.data.ptr + b.nbytes <= a.data.ptr)

            if distinct(u, v) and all(distinct(a, b) for a in (u, v) for b in operands):
                return (u.reshape(-1)[:size].reshape(shape),
                        v.reshape(-1)[:size].reshape(shape))
    return cp.empty(shape, dtype=cp.float32), cp.empty(shape, dtype=cp.float32)


def couple_mass(state, mut, slots, *, theta_slot, mask_ring, momentum=None,
                outputs=None):
    """Coupled scalar rates, and ``chm*du``/``chm*dv`` when ``momentum``.

    ``slots`` is a sequence of ``(rate, wanted)``: a wanted slot with no rate
    returns the coupled zero stack, an unwanted one returns ``None``.
    ``mut`` is ``state.total_mu()`` as the caller computed it.  Returns
    ``(outputs, mass_u, mass_v)``.
    """
    import cupy as cp

    nz, ny, nx = (int(n) for n in state.p.shape)
    slots = list(slots)
    if len(slots) > MAX_SLOTS:
        raise ValueError(f"at most {MAX_SLOTS} rate slots, got {len(slots)}")
    shape = (nz, ny, nx)
    previous = [None] * len(slots) if outputs is None else list(outputs)
    if len(previous) != len(slots):
        raise ValueError("one output buffer is required for each rate slot")
    outputs = [_output(cp, shape, old) if wanted else None
               for (_rate, wanted), old in zip(slots, previous)]
    present = sum(1 << s for s, (rate, _w) in enumerate(slots)
                  if rate is not None)
    wanted = sum(1 << s for s, (_r, w) in enumerate(slots) if w)
    # Unused pointer slots name a real array and are never dereferenced.
    anchor = mut
    ins = [rate if rate is not None else anchor for rate, _w in slots]
    outs = [o if o is not None else anchor for o in outputs]
    ins += [anchor] * (MAX_SLOTS - len(ins))
    outs += [anchor] * (MAX_SLOTS - len(outs))
    if momentum is None:
        du = dv = mass_u = mass_v = anchor
    else:
        du, dv = momentum
        mass_u, mass_v = _momentum_work(
            cp, state, shape, (du, dv, mut, state.msft if state.has_msf else mut,
                               state.c1h, state.c2h, *ins, *outs))
    msft = state.msft if state.has_msf else anchor
    total = nz * ny * nx
    from gpuwm.core import regional_speed
    if (momentum is not None and nz <= 65535 and total < 2**31 and not WRF_EXACT
            and regional_speed.fast_defaults_active() and not regional_speed._adjoint_attached()
            and regional_speed._mode_now() == "fast"):
        kernel = _plane_kernel(int(cp.cuda.Device().id))
        grid = ((ny * nx + _THREADS - 1) // _THREADS, nz)
        index = np.int32
    else:
        kernel = _kernel("couple_mass_rates")
        grid = ((total + _THREADS - 1) // _THREADS,)
        index = np.int64
    kernel(
        grid, (_THREADS,),
        (state.c1h, state.c2h, mut, msft, *ins, *outs,
         np.uint32(present), np.uint32(wanted), np.int32(len(slots)),
         np.int32(theta_slot), du, dv, mass_u, mass_v,
         np.int32(momentum is not None), np.int32(bool(mask_ring)),
         np.int32(bool(state.has_msf) and not WRF_EXACT),
         index(nz), index(ny), index(nx)))
    if momentum is None:
        mass_u = mass_v = None
    return outputs, mass_u, mass_v


def couple_faces(state, mass_u, mass_v, *, mask_ring, open_x, open_y,
                 outputs=None):
    """``_couple_momentum_to_faces`` in one launch; returns ``(ru, rv)``."""
    import cupy as cp

    nz, ny, nx = (int(n) for n in state.p.shape)
    old_u, old_v = (None, None) if outputs is None else outputs
    ru = _output(cp, (nz, ny, nx + 1), old_u)
    rv = _output(cp, (nz, ny + 1, nx), old_v)
    if state.has_msf:
        msfu, msfv = state.msfu, state.msfv
    else:
        msfu = msfv = mass_u
    total = ru.size + rv.size
    _kernel("couple_faces")(
        ((total + _THREADS - 1) // _THREADS,), (_THREADS,),
        (mass_u, mass_v, msfu, msfv, ru, rv,
         np.int32(bool(mask_ring)), np.int32(bool(open_x)),
         np.int32(bool(open_y)), np.int32(bool(state.has_msf) and not WRF_EXACT),
         np.int64(nz), np.int64(ny), np.int64(nx)))
    return ru, rv


@lru_cache(maxsize=16)
def _composed_kernel(device):
    from gpuwm.core.kernels import _load_module_preserving_subnormals

    # The original mass, faces and both CuPy additions all use FTZ.
    module = _load_module_preserving_subnormals(
        "couple_pbl_faces", _COMPOSED_SOURCE, ("-std=c++17", "-ftz=true"))
    return module.get_function("couple_pbl_faces")


def take_composed(pbl):
    """Consume only a fresh result produced inside compute_before_acoustics."""
    if pbl is None or _COMPOSED.get() is not pbl:
        return False
    _COMPOSED.set(None)
    return True


def couple_fresh_pbl(driver, state, cfg, rates):
    """Couple all six rates and fold the held sources into the fresh stack.

    Restricted to a specified ring with one evaluation per step. No later
    producer can change any held operand before _compose_tendencies. Read
    even the zero-backed components so signed zero and invalids still pass
    through both ordered adds.
    """
    if (state is None or _WIND_WORK.get() is not state or WRF_EXACT
            or driver is not state.physics or state is not driver.state
            or cfg.bl_pbl_physics != 5 or cfg.cu_physics or cfg.shcu_physics
            or not (cfg.specified or cfg.nested) or not state.has_msf
            or driver.fire_tendencies is not None or not driver.radiation_active
            or driver._wrf_rthraten is not None or rates.get("dqi") is None
            or getattr(cfg, "physics_order", "wrf") != "wrf"):
        return None
    import cupy as cp
    from gpuwm.core import cam5_coupling, launch_observer, regional_speed
    from gpuwm.core.physics_inventory import physics_reuses_pbl_composition

    if (getattr(cp.cuda.runtime, "is_hip", False) or cam5_coupling.selected(cfg)
            or not physics_reuses_pbl_composition(cfg) or launch_observer.OBSERVER is not None
            or not regional_speed.fast_defaults_active() or regional_speed._adjoint_attached()
            or regional_speed._mode_now() != "fast"):
        return None
    nz, ny, nx = state.p.shape
    shape_u, shape_v = (nz, ny, nx + 1), (nz, ny + 1, nx)
    if nz > 65535 or max(np.prod(shape_u), np.prod(shape_v)) >= 2**31:
        return None
    rad, cu = driver.radiation_tendencies, driver.cumulus_tendencies
    if any(getattr(src, key) is not None for src in (rad, cu)
           for key in ("rqr", "rqi", "rqs")):
        return None
    for a, shape in ((cu.ru, shape_u), (cu.rv, shape_v)):
        if (type(a) is not cp.ndarray or a.shape != shape
                or a.dtype != cp.float32 or not a.flags.c_contiguous):
            return None
    inputs = tuple(rates[k] for k in ("du", "dv", "dtheta", "dqv", "dqc", "dqi"))
    scalars = (rad.rtheta, rad.rqv, rad.rqc, cu.rtheta, cu.rqv, cu.rqc)
    mut = state.total_mu()
    if not ready(state, *inputs, *scalars, mut=mut):
        return None
    from gpuwm.core.physics import PhysicsTendencies
    ru, rv, rt, rq, rc, ri = (
        _output(cp, shape, None) for shape in (shape_u, shape_v) + (state.p.shape,) * 4)
    _composed_kernel(int(cp.cuda.Device().id))(
        ((ny * nx + _THREADS - 1) // _THREADS, nz), (_THREADS,),
        (state.c1h, state.c2h, mut, state.msft, state.msfu, state.msfv, *inputs,
         ru, rv, rt, rq, rc, ri, *scalars[:3], cu.ru, cu.rv, *scalars[3:],
         np.int32(ny), np.int32(nx)))
    result = PhysicsTendencies(ru, rv, rt, rq, rc, rqi=ri)
    _COMPOSED.set(result)
    return result


_COMPOSED_SOURCE = r"""
// One thread per mass cell also produces its west and south faces.
// As in couple_faces, the specified ring is masked BEFORE map division.
extern "C" __global__ void couple_pbl_faces(
    const float *c1, const float *c2, const float *mut,
    const float *mt, const float *mu, const float *mv,
    const float *du, const float *dv, const float *dt, const float *dq,
    const float *dc, const float *di,
    float *ru, float *rv, float *rt, float *rq, float *rc, float *ri,
    const float *st, const float *sq, const float *sc,
    const float *cu, const float *cv, const float *ct,
    const float *cq, const float *cc, int ny, int nx)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int plane = nx * ny;
    if (j >= plane) return;
    int k = blockIdx.y, i = k * plane + j;
    int y = j / nx, x = j - y * nx;
    float a = c1[k], b = c2[k];
    float m = __fadd_rn(__fmul_rn(a, mut[j]), b);
    bool ring = !x || !y || x == nx - 1 || y == ny - 1;
    float t = __fdiv_rn(ring ? 0.0f : __fmul_rn(m, dt[i]), mt[j]);
    float q = ring ? 0.0f : __fmul_rn(m, dq[i]);
    float c = ring ? 0.0f : __fmul_rn(m, dc[i]);
    ri[i] = ring ? 0.0f : __fmul_rn(m, di[i]);
    t = __fadd_rn(__fadd_rn(t, st[i]), ct[i]);
    q = __fadd_rn(__fadd_rn(q, sq[i]), cq[i]);
    c = __fadd_rn(__fadd_rn(c, sc[i]), cc[i]);
    rt[i] = t;
    rq[i] = q;
    rc[i] = c;
    float u = 0.0f, v = 0.0f;
    if (x && y && y != ny - 1) {
        float w = __fadd_rn(__fmul_rn(a, mut[j - 1]), b);
        u = __fmul_rn(0.5f, __fadd_rn(__fmul_rn(m, du[i]), __fmul_rn(w, du[i - 1])));
    }
    if (y && x && x != nx - 1) {
        float s = __fadd_rn(__fmul_rn(a, mut[j - nx]), b);
        v = __fmul_rn(0.5f, __fadd_rn(__fmul_rn(m, dv[i]), __fmul_rn(s, dv[i - nx])));
    }
    int iu = i + k * ny + y, iv = i + k * nx;
    u = __fdiv_rn(u, mu[j + y]);
    v = __fdiv_rn(v, mv[j]);
    u = __fadd_rn(u, cu[iu]);
    v = __fadd_rn(v, cv[iv]);
    ru[iu] = u;
    rv[iv] = v;
    if (x == nx - 1) {
        u = __fdiv_rn(0.0f, mu[j + y + 1]);
        u = __fadd_rn(u, cu[iu + 1]);
        ru[iu + 1] = u;
    }
    if (y == ny - 1) {
        v = __fdiv_rn(0.0f, mv[j + nx]);
        v = __fadd_rn(v, cv[iv + nx]);
        rv[iv + nx] = v;
    }
}
"""

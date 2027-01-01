"""Sixth-order scalar filter at its original point in the fixed tendencies."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

_BLOCK = (32, 8, 1)
_PER_THREAD = 2
#: Fields a block of the wide form holds, without and with the slope taper: the fastest of 1, 2, 3, 4 and 8 for 8 and 16 fields.
_WIDE = {False: 4, True: 2}


def _species(cfg):
    from gpuwm.core import moist
    if cfg.mp_physics == 8:
        return moist.SPECIES + moist.ICE_MASS_SPECIES + moist.THOMPSON_NUMBER_SPECIES
    return moist.SPECIES + moist.NSSL_SPECIES


def measured_rows(state, rows, cfg):
    """The run configuration can describe a larger domain than this work buffer."""
    from gpuwm.core.les_fast import within_reach
    diagnostic = cfg.mp_physics == 18 and getattr(cfg, "nssl_ccn_on", None) == 0
    if state.p.shape != (cfg.nz, cfg.ny, cfg.nx):
        nz, ny, nx = state.p.shape
        if not ((diagnostic or cfg.mp_physics == 8) and getattr(state, "_tile_buffer", False) and nz == cfg.nz
                and min(nx, ny) >= 7 and within_reach(cfg)):
            return False
    species = tuple("smag_r" + k for k in _species(cfg))
    actual = tuple(r[5] for r in rows if r[5] in species)
    # Diagnostic CCN still has a physical slot on the full solver ABI.
    # Never suppress its update or infer an empty field from its contents.
    if diagnostic and getattr(state, "qnn0", None) is None:
        return actual == tuple(k for k in species if k != "smag_rqnn")
    return len(species) == (8 if cfg.mp_physics == 8 else 16) and actual == species


def plan(state, cfg, rows, mut):
    """Batch only consecutive, distinct time-t scalar rows.

    The caller has already removed exempt and previously filtered rows.
    In particular, selecting by position in the original field inventory
    would put the wrong coefficient or tendency beside an exempt tracer.
    """
    if not (_takes(state, cfg) or beside_a_boundary_layer(state, cfg)):
        return None
    from gpuwm.core import dycore
    nz, ny, nx = shape = state.p.shape
    allowed = {"smag_r" + k for k in _species(cfg)}
    positions = [i for i, row in enumerate(rows) if row[5] in allowed]
    if not positions or positions[-1]-positions[0]+1 != len(positions) or len(positions) > 16:
        return None
    pairs, slots = [], []
    for i in positions:
        q, target, _, c1, c2, slot, stagger = rows[i]
        if (target is not None or stagger or c1 is not state.c1h or c2 is not state.c2h
                or q is not getattr(state, slot[6:] + "0", None)):
            return None
        pairs.append((q, state.existing_scratch(slot)))
        slots.append(slot)
    arrays = [a for pair in pairs for a in pair] + [mut, state.msft, state.c1h, state.c2h]
    sizes = [shape] * (2*len(pairs)) + [(ny, nx)]*2 + [(nz,)]*2
    if dycore.diff6_slope_limits(state, cfg):
        arrays += [state.phb, state.msfu, state.msfv]
        sizes += [(nz + 1, ny, nx), (ny, nx + 1), (ny + 1, nx)]
    if not _apart(arrays, sizes):
        return None
    # Only the fork has separate factors for different scalar rows.
    factor = np.float32(dycore._diff6_factor(cfg, slots[0]))
    dt = np.float32(dycore._diff6_dt(cfg, slots[0]))
    coef = factor * np.float32(.015625) / (np.float32(2.) * dt)
    return slots, pairs, coef


def _takes(state, cfg):
    """The configuration, size and numerics both packed launches are made for."""
    from gpuwm.core import dycore, les_fast, regional_speed
    from gpuwm.hip_backend import active as hip_active
    if (dycore.WRF_EXACT or dycore.BIGSTEP_ENABLED or regional_speed.wrf_exact_requested()
            or not regional_speed.fast_defaults_active() or regional_speed._mode_now() != "fast"
            or regional_speed._adjoint_attached() or hip_active()
            or cfg.mp_physics not in (8, 18) or not cfg.moist or cfg.km_opt not in (2, 3)
            or cfg.bl_pbl_physics or cfg.diff_opt != 2 or not (cfg.use_theta_m or cfg.km_opt == 2)
            or not les_fast.forced_edges(cfg)
            or cfg.diff_6th_opt != 2 or not les_fast.taper_checked(cfg)
            or cfg.chem_sets or cfg.dfi_opt or cfg.dt <= 0 or not state.has_msf):
        return False
    if cfg.mp_physics == 8 and cfg.km_opt != 2:
        return False
    nz, ny, nx = state.p.shape
    return (49 <= nz <= 320 and min(nx, ny) >= 7 and ny <= 65535 and nz * ny * nx < 2**30
            and hasattr(state, "existing_scratch"))


#: The rows beside the moist scalars, in the order of ``les_diff6_rows``: name, extra points of the array.
_ROWS = (("smag_ru", (0, 0, 1)), ("smag_rv", (0, 1, 0)), ("smag_rw", (1, 0, 0)), ("smag_rth", (0, 0, 0)), ("smag_rtke", (0, 0, 0)))


def beside_a_boundary_layer(state, cfg):
    """A forecast domain with a boundary-layer scheme and km_opt = 4 whose filter these launches hold, whatever its depth.

    The filter is the same operator there: it reads the fields at the step's start and adds to what the mixing left. Only
    the turbulence energy is not transported, so its row is missing. The words were compared where storm_platform lists
    FILTER_ROWS (:func:`gpuwm.core.les_fast.wide_filter`). ``GPUWM_LES_DIFF6_PACK=0`` turns it off.
    """
    import os

    from gpuwm.core import ad_seams, dycore, launch_observer, les_fast, regional_speed
    from gpuwm.hip_backend import active as hip_active
    if (os.environ.get("GPUWM_LES_DIFF6_PACK") == "0" or os.environ.get("GPUWM_LES_FAST") == "0"
            or cfg.km_opt != 4 or not cfg.bl_pbl_physics or cfg.diff_opt not in (1, 2) or cfg.mp_physics != 8 or not cfg.moist
            or cfg.diff_6th_opt != 2 or cfg.diff_6th_slopeopt not in (0, 1) or cfg.chem_sets or cfg.dfi_opt or cfg.dt <= 0
            or not les_fast.forced_edges(cfg) or type(state) is not dycore.DomainState):
        return False
    if (dycore.WRF_EXACT or dycore.BIGSTEP_ENABLED or regional_speed.wrf_exact_requested() or hip_active()
            or not regional_speed.fast_defaults_active() or regional_speed._mode_now() != "fast"
            or regional_speed._adjoint_attached() or ad_seams.HANDLER is not None or launch_observer.OBSERVER is not None):
        return False
    nz, ny, nx = state.p.shape
    return (state.p.shape == (cfg.nz, cfg.ny, cfg.nx) and 3 <= nz <= 8191 and min(nx, ny) >= 7 and ny <= 65535
            and nz * ny * nx < 2**30 and les_fast.wide_filter())


def plan_rows(state, cfg, rows, mut):
    """The wind, theta and TKE rows for one launch, or None.  THE COST THIS SAVES: five launches of the general kernel,
    each at twice the time a packed scalar takes."""
    wanted = _ROWS
    if not _takes(state, cfg):
        if not beside_a_boundary_layer(state, cfg):
            return None
        wanted = _ROWS[:4]                              # no turbulence energy there
    from gpuwm.core import dycore, les_fast, tke_budget
    if tke_budget.enabled(cfg) or not les_fast.wide_filter():
        return None
    found = {row[5]: row for row in rows}
    if any(name not in found for name, _ in wanted):
        return None
    nz, ny, nx = state.p.shape
    pairs, coefs, sizes = [], [], []
    for name, more in wanted:
        q, _, _, c1, c2, _, _ = found[name]
        own = (state.c1f, state.c2f) if name == "smag_rw" else (state.c1h, state.c2h)
        if c1 is not own[0] or c2 is not own[1]:
            return None
        shape = tuple(a + b for a, b in zip((nz, ny, nx), more))
        pairs.append((q, state.scratch(shape, name)))
        sizes += [shape, shape]
        coefs.append(np.float32(dycore._diff6_factor(cfg, name)) * np.float32(.015625)
                     / (np.float32(2.) * np.float32(dycore._diff6_dt(cfg, name))))
    arrays = [a for pair in pairs for a in pair] + [mut, state.msfu, state.msfv, state.msft, state.c1h, state.c2h,
                                                    state.c1f, state.c2f]
    sizes += [(ny, nx), (ny, nx + 1), (ny + 1, nx), (ny, nx), (nz,), (nz,), (nz + 1,), (nz + 1,)]
    if dycore.diff6_slope_limits(state, cfg):
        arrays.append(state.phb)
        sizes.append((nz + 1, ny, nx))
    if not _apart(arrays, sizes):
        return None
    return pairs, coefs


def _apart(arrays, sizes):
    """Whole FP32 arrays of these sizes, none over another."""
    if any(a is None or a.shape != expected or a.dtype != np.float32
           or not a.flags.c_contiguous or not hasattr(a.data, "ptr")
           for a, expected in zip(arrays, sizes)):
        return False
    spans = sorted((a.data.ptr, a.data.ptr + a.nbytes) for a in arrays)
    return not any(b > c for (_, b), (c, _) in zip(spans, spans[1:]))


def _source(nz):
    # Each pair spans nz consecutive blocks along grid.z. Retain the
    # original 64-level module verbatim, including its manifest identity.
    if nz == 64:
        return _CUDA
    if not 49 <= nz <= 320:
        raise ValueError("Unsupported LES diffusion depth")
    address = "int k = blockIdx.z & 63, first = (blockIdx.z >> 6) * FIELDS;"
    if _CUDA.count(address) != 1:
        raise RuntimeError("Missing LES diffusion level index")
    if nz > 80:
        # The deep form groups pairs within a level. All depths share
        # one binary. Field addresses and launch arguments are unchanged.
        return _CUDA.replace(address, """const int groups = (count + FIELDS - 1) / FIELDS;
    const int k = groups == 8 ? (blockIdx.z >> 3) :
                  groups == 4 ? (blockIdx.z >> 2) : blockIdx.z / groups;
    const int first = (blockIdx.z - k * groups) * FIELDS;""")
    return _CUDA.replace(address, f"int k = blockIdx.z % {nz}, first = (blockIdx.z / {nz}) * FIELDS;")


@lru_cache(maxsize=16)
def _kernel(device, nz):
    from gpuwm.core import kernels
    key = "gpuwm.core.les_diff6" if nz == 64 else f"gpuwm.core.les_diff6.k{nz}"
    if nz > 80:
        key = "gpuwm.core.les_diff6.deep"
    return kernels.compile_diffusion_source(
        _source(nz), key, kernels.DIFFUSION_OPTIONS
    ).get_function("les_diff6")


def launch(state, cfg, mut, batch):
    import cupy as cp
    from gpuwm.core import les_fast
    _, pairs, coef = batch
    nz, ny, nx = state.p.shape
    desc = np.zeros((2, 16), dtype=np.uint64)
    for i, (field, target) in enumerate(pairs):
        desc[:, i] = field.data.ptr, target.data.ptr
    by_value = desc.reshape(-1).view(np.dtype(("V", desc.nbytes)))
    if les_fast.wide_filter():
        kernel, fields, slope, across = _wide(state, cfg, mut, "les_diff6_wide")
        kernel((*across(0), nz*((len(pairs)+fields-1)//fields)), _BLOCK,
               (by_value, mut, state.msft, state.c1h, state.c2h, slope[0], state.msfu, state.msfv, coef, *slope[1:],
                np.int32(len(pairs)), np.int32(ny), np.int32(nx)))
        return
    grid = ((nx-4)//_BLOCK[0]+1, (ny-7)//_BLOCK[1]+1, nz*((len(pairs)+_PER_THREAD-1)//_PER_THREAD))
    _kernel(int(cp.cuda.Device().id), nz)(
        grid, _BLOCK, (by_value, mut, state.msft, state.c1h, state.c2h, coef,
                       np.int32(len(pairs)), np.int32(ny), np.int32(nx)))


def _wide(state, cfg, mut, name, energy=True):
    """A kernel of the wide form, its fields a block, its taper (base geopotential and the limits along x and y, which it does
    not read without one) and its blocks along x and y for fields with so many more points than cells.  NOAA's form filters up to the edge."""
    import cupy as cp
    from gpuwm.core import dycore
    limits = dycore.diff6_slope_limits(state, cfg)
    taper, edge = limits is not None, dycore.diff6_to_edge(cfg)
    _, ny, nx = state.p.shape

    def across(more):
        if edge:
            return (nx + more - 1)//_BLOCK[0] + 1, (ny + more - 1)//_BLOCK[1] + 1
        return (nx-4)//_BLOCK[0] + 1, (ny-7)//_BLOCK[1] + 1
    which = (int(cp.cuda.Device().id), taper, edge, name)
    return (_wide_kernel(*which) if energy else _wide_kernel(*which, False), _WIDE[taper],
            (state.phb, *limits) if taper else (mut, np.float32(0), np.float32(0)), across)


def launch_rows(state, cfg, mut, batch):
    import cupy as cp
    pairs, coefs = batch
    nz, ny, nx = state.p.shape
    desc = np.zeros(1, dtype=[("src", np.uint64, 5), ("out", np.uint64, 5), ("coef", np.float32, 5), ("pad", np.float32)])
    for i, (field, target) in enumerate(pairs):
        desc["src"][0, i], desc["out"][0, i], desc["coef"][0, i] = field.data.ptr, target.data.ptr, coefs[i]
    by_value = desc.view(np.dtype(("V", desc.nbytes)))
    kernel, _, slope, across = _wide(state, cfg, mut, "les_diff6_rows", energy=len(pairs) == 5)
    kernel((*across(1), 3*nz), _BLOCK,
           (by_value, mut, state.msfu, state.msfv, state.msft, state.c1h, state.c2h, state.c1f, state.c2f, *slope,
            np.int32(ny), np.int32(nx)))


@lru_cache(maxsize=16)
def _wide_module(device, taper, edge, energy=True):
    from gpuwm.core import kernels
    return kernels.compile_diffusion_source(f"#define FIELDS {_WIDE[taper]}\n#define TAPER {int(taper)}\n#define EDGE {int(edge)}\n" + _wide_source(energy),
                                            "gpuwm.core.les_diff6.wide" + ".taper" * taper + ".edge" * edge + ".no_energy" * (not energy),
                                            kernels.DIFFUSION_OPTIONS)


def _wide_source(energy):
    """The wide form's text; without turbulence energy its third launch holds w and theta alone."""
    if energy:
        return _WIDE_CUDA
    three = "filter<3, 0, true>(pack.src + 2, pack.out + 2, 3, 0.0f, pack.coef + 2,"
    if _WIDE_CUDA.count(three) != 1:
        raise RuntimeError("the wide filter's launch of w, theta and turbulence energy changed")
    return _WIDE_CUDA.replace(three, "filter<2, 0, true>(pack.src + 2, pack.out + 2, 2, 0.0f, pack.coef + 2,")


@lru_cache(maxsize=32)
def _wide_kernel(device, taper, edge, name, energy=True):
    return _wide_module(device, taper, edge, energy or name != "les_diff6_rows").get_function(name)


#: diff6.cu for a forced domain and the monotonic filter, with or without the slope taper, WRF's three cells from the
#: edge or up to it as NOAA's form (dycore.launch_diff6_to_edge, without its padded copies): ``les_diff6_wide`` for the packed scalars, ``les_diff6_rows`` for u, v, w, theta and TKE.  Words compared where storm_platform lists FILTER_ROWS.
_WIDE_CUDA = r"""
struct Fields {
    const float *src[16];
    float *out[16];
};

struct Rows {
    const float *src[5];
    float *out[5];
    float coef[5];
    float pad;
};

// EDGE: every point up to the edge of the domain, and beyond it the edge itself is read again. Otherwise a point keeps three cells of distance.
struct Place {
    int i, j, ny, nx;
};
#if EDGE
__device__ __forceinline__ int held(int n, int points) { return n < 0 ? 0 : n >= points ? points - 1 : n; }
#define FROM(field, row) (field)
#define AT(field, dj, di, rows, row) field[(size_t)held(o.j + (dj), rows) * (row) + held(o.i + (di), row)]
#else
#define FROM(field, row) ((field) + (size_t)o.j * (row) + o.i)
#define AT(field, dj, di, rows, row) field[(dj)*(row) + (di)]
#endif
#define P(dj, di) AT(p, dj, di, o.ny, o.nx)
#define U(dj, di) AT(u, dj, di, o.ny, o.nx + 1)
#define W(dj, di) AT(v, dj, di, o.ny + 1, o.nx)
#define M(dj, di) coupled(c1, AT(m, dj, di, o.ny, o.nx), c2)

struct Faces {
    float x0, x1, y0, y1;
};

__device__ __forceinline__ float face(float a, float b, float c, float d, float e, float f)
{
    const float delta = d - c;
    const float flux = __fmul_rn(10.f, delta) - __fmul_rn(5.f, e-b) + (f-a);
    return flux * delta <= 0.f ? 0.f : flux;
}

__device__ __forceinline__ float taper(float jump, float limit)
{
    return fmaxf(1.0f - __fdiv_rn(jump, limit), 0.0f);
}

__device__ __forceinline__ float coupled(float c1, float m, float c2)
{
    return __fmul_rn(c1, m) + c2;
}

// V: 0 mass points and w, 1 u, 2 v. At a staggered point the larger of the two jumps beside a face counts.
template<int V>
__device__ __forceinline__ Faces tapers(const float *p, const float *u, const float *v, Place o, float limit_x, float limit_y)
{
    float x0 = fabsf(P(0, 0) - P(0, -1)) * U(0, 0), x1 = fabsf(P(0, 1) - P(0, 0)) * U(0, 1);
    float y0 = fabsf(P(0, 0) - P(-1, 0)) * W(0, 0), y1 = fabsf(P(1, 0) - P(0, 0)) * W(1, 0);
    if (V == 1) {
        x1 = fmaxf(x1, x0);
        x0 = fmaxf(x0, fabsf(P(0, -1) - P(0, -2)) * U(0, -1));
        y0 = fmaxf(y0, fabsf(P(0, -1) - P(-1, -1)) * W(0, -1));
        y1 = fmaxf(y1, fabsf(P(1, -1) - P(0, -1)) * W(1, -1));
    } else if (V == 2) {
        x0 = fmaxf(x0, fabsf(P(-1, 0) - P(-1, -1)) * U(-1, 0));
        x1 = fmaxf(x1, fabsf(P(-1, 1) - P(-1, 0)) * U(-1, 1));
        y1 = fmaxf(y1, y0);
        y0 = fmaxf(y0, fabsf(P(-1, 0) - P(-2, 0)) * W(-1, 0));
    }
    return {taper(x0, limit_x), taper(x1, limit_x), taper(y0, limit_y), taper(y1, limit_y)};
}

// The mass on the four faces times the taper. Couple before averaging; the corner sums keep their order.
template<int V>
__device__ __forceinline__ Faces weights(const float *m, Place o, float c1, float c2, Faces s)
{
    const float center = M(0, 0), west = M(0, -1), south = M(-1, 0);
    float x0, x1, y0, y1;
    if (V == 1) {
        x0 = west;
        x1 = center;
        y0 = 0.25f * (M(-1, -1) + south + west + center);
        y1 = 0.25f * (west + center + M(1, -1) + M(1, 0));
    } else if (V == 2) {
        x0 = 0.25f * (M(-1, -1) + south + west + center);
        x1 = 0.25f * (south + M(-1, 1) + center + M(0, 1));
        y0 = south;
        y1 = center;
    } else {
        x0 = 0.5f * (west + center);
        x1 = 0.5f * (center + M(0, 1));
        y0 = 0.5f * (south + center);
        y1 = 0.5f * (center + M(1, 0));
    }
    return {__fmul_rn(s.x0, x0), __fmul_rn(s.x1, x1), __fmul_rn(s.y0, y0), __fmul_rn(s.y1, y1)};
}

struct Stencil {
    float x[7], y[7], carry;    // x[3] and y[3] are the point itself
};

// One level of N fields at points of kind V. With with_w the first field is w: full levels, and none at the ground.
template<int N, int V, bool with_w>
__device__ __forceinline__ void filter(const float *const *src, float *const *out, int count,
        float coef, const float *row_coef, const float *mut, const float *msfu, const float *msfv, const float *msft,
        const float *c1h, const float *c2h, const float *c1f, const float *c2f,
        const float *phb, float limit_x, float limit_y, int k, int ny, int nx)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y + (EDGE ? 0 : 3);
    const int width = nx + (V == 1), height = ny + (V == 2);
    if (EDGE ? i >= width || j >= height : i < 3 || i >= nx-3 || j >= ny-3) return;
    const Place o = {i, j, ny, nx};
    const size_t pos = ((size_t)k * height + j) * width + i;
#if EDGE
    int west[7], south[7];      // steps to the seven points of either row, stopped at the edge
    #pragma unroll
    for (int n = 0; n < 7; ++n) { west[n] = held(i+n-3, width) - i; south[n] = (held(j+n-3, height) - j) * width; }
#define ACROSS(n) west[n]
#define ALONG(n) south[n]
#else
#define ACROSS(n) ((n)-3)
#define ALONG(n) ((n)-3)*width
#endif
    const int begin = with_w && k == 0 ? 1 : 0;

    // Issue every load of the pack before the first sum: the loads then wait for memory together, not one field after another.
    Stencil q[N];
    #pragma unroll
    for (int r = 0; r < N; ++r) {
        if (r >= begin && r < count) {
            const float *p = src[r] + pos;
            #pragma unroll
            for (int n = 0; n < 7; ++n) q[r].x[n] = p[ACROSS(n)];
            #pragma unroll
            for (int n = 0; n < 7; ++n) q[r].y[n] = n == 3 ? q[r].x[3] : p[ALONG(n)];
            q[r].carry = out[r][pos];
        }
    }

    const float *u = FROM(msfu, nx + 1), *v = FROM(msfv, nx), *m = FROM(mut, nx);
    const float map = V == 1 ? U(0, 0) : V == 2 ? W(0, 0) : msft[(size_t)j * nx + i];
#if TAPER
    const Faces s = tapers<V>(FROM(phb + (size_t)k * ny * nx, nx), u, v, o, limit_x, limit_y);
#else
    const Faces s = {1.0f, 1.0f, 1.0f, 1.0f};
#endif
    const Faces half = weights<V>(m, o, c1h[k], c2h[k], s);
    Faces full;
    if (with_w && k != 0) full = weights<V>(m, o, c1f[k], c2f[k], s);

    #pragma unroll
    for (int r = 0; r < N; ++r) {
        if (r >= begin && r < count) {
            const float *a = q[r].x, *b = q[r].y;
            const Faces &w = with_w && r == 0 ? full : half;
            const float x0 = __fmul_rn(w.x0, face(a[0], a[1], a[2], a[3], a[4], a[5]));
            const float x1 = __fmul_rn(w.x1, face(a[1], a[2], a[3], a[4], a[5], a[6]));
            const float y0 = __fmul_rn(w.y0, face(b[0], b[1], b[2], b[3], b[4], b[5]));
            const float y1 = __fmul_rn(w.y1, face(b[1], b[2], b[3], b[4], b[5], b[6]));
            const float scale = __fmul_rn(row_coef ? row_coef[r] : coef, map);
            const float x = __fmul_rn(scale, x1 - x0), y = __fmul_rn(scale, y1 - y0);
            out[r][pos] = (q[r].carry + x) + y;
        }
    }
}

extern "C" __global__ void les_diff6_wide(const __grid_constant__ Fields pack,
        const float *mut, const float *msft, const float *c1h, const float *c2h,
        const float *phb, const float *msfu, const float *msfv,
        float coef, float limit_x, float limit_y, int count, int ny, int nx)
{
    const int groups = (count + FIELDS - 1) / FIELDS;
    const int k = blockIdx.z / groups;
    const int first = (blockIdx.z - k * groups) * FIELDS;
    filter<FIELDS, 0, false>(pack.src + first, pack.out + first, count - first, coef, nullptr,
        mut, msfu, msfv, msft, c1h, c2h, nullptr, nullptr, phb, limit_x, limit_y, k, ny, nx);
}

// Blocks of a level: u; v; and w, theta and TKE together. Without EDGE the high faces of u and v stay with diff6_seam.cu.
extern "C" __global__ void les_diff6_rows(const __grid_constant__ Rows pack,
        const float *mut, const float *msfu, const float *msfv, const float *msft,
        const float *c1h, const float *c2h, const float *c1f, const float *c2f,
        const float *phb, float limit_x, float limit_y, int ny, int nx)
{
    const int k = blockIdx.z / 3, kind = blockIdx.z - 3 * k;
    if (kind == 0)
        filter<1, 1, false>(pack.src, pack.out, 1, 0.0f, pack.coef,
            mut, msfu, msfv, msft, c1h, c2h, nullptr, nullptr, phb, limit_x, limit_y, k, ny, nx);
    else if (kind == 1)
        filter<1, 2, false>(pack.src + 1, pack.out + 1, 1, 0.0f, pack.coef + 1,
            mut, msfu, msfv, msft, c1h, c2h, nullptr, nullptr, phb, limit_x, limit_y, k, ny, nx);
    else
        filter<3, 0, true>(pack.src + 2, pack.out + 2, 3, 0.0f, pack.coef + 2,
            mut, msfu, msfv, msft, c1h, c2h, c1f, c2f, phb, limit_x, limit_y, k, ny, nx);
}
"""


#: The packed scalars without a taper, where the wide form was not compared.
_CUDA = r"""
struct Fields {
    const float *src[16];
    float *out[16];
};

__device__ __forceinline__ float face(float a, float b, float c, float d, float e, float f)
{
    const float delta = d - c;
    const float flux = __fmul_rn(10.f, delta) - __fmul_rn(5.f, e-b) + (f-a);
    return flux * delta <= 0.f ? 0.f : flux;
}

__device__ __forceinline__ float increment(const float *q, int stride, float lo, float hi)
{
    float a = q[-3*stride], b = q[-2*stride], c = q[-stride];
    float d = q[0], e = q[stride], f = q[2*stride], g = q[3*stride];
    return __fmul_rn(hi, face(b,c,d,e,f,g)) - __fmul_rn(lo, face(a,b,c,d,e,f));
}

extern "C" __global__ void les_diff6(
#if __CUDA_ARCH__ >= 700
        const __grid_constant__ Fields pack,
#else
        const Fields pack,
#endif
        const float *mut, const float *msft, const float *c1h, const float *c2h,
        float coef, int count, int ny, int nx)
{
    constexpr int FIELDS = 2;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 3;
    if (i < 3 || i >= nx-3 || j >= ny-3) return;
    int k = blockIdx.z & 63, first = (blockIdx.z >> 6) * FIELDS;
    int col = j*nx + i;
    int pos = k * (ny*nx) + col;
    float c1 = c1h[k], c2 = c2h[k];
    float m = __fmul_rn(c1, mut[col]) + c2;
    float mx0 = .5f*((__fmul_rn(c1, mut[col-1])+c2) + m);
    float mx1 = .5f*(m + (__fmul_rn(c1, mut[col+1])+c2));
    float my0 = .5f*((__fmul_rn(c1, mut[col-nx])+c2) + m);
    float my1 = .5f*(m + (__fmul_rn(c1, mut[col+nx])+c2));
    float scale = __fmul_rn(coef, msft[col]);
    #pragma unroll
    for (int lane=0; lane<FIELDS; ++lane) {
        int n = first+lane;
        if (n < count) {
            const float *q = pack.src[n]+pos;
            float *t = pack.out[n]+pos;
            float x = __fmul_rn(scale, increment(q, 1, mx0, mx1));
            float y = __fmul_rn(scale, increment(q, nx, my0, my1));
            *t = (*t + x) + y;
        }
    }
}
"""

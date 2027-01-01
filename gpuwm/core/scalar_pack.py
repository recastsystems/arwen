"""ArWen+: a stage's scalars transported together (``ARWEN_PLUS_SCALARS``; kernels/scalar_pack.cu).

``gpuwm.core.moist.advance_scalars_stage`` steps one species after another, eight to twelve launches each on the last
stage, and every launch reads the mass fluxes again.  Here up to :data:`STAGE_MAX` species share a launch on the first
two stages and :data:`LIMITER_MAX` on the last one, and the limiter forms its face fluxes where it uses them instead of
storing six face arrays a species.  The lateral tendency of every forced species is taken once a step, in a packed frame.

It holds a domain with specified or nested boundaries whose every species takes the ordinary route's fifth-order
advection and, on the last stage, the positive-definite limiter (option 1), WRF's WENO fluxes (3) or the limiter on
WENO fluxes (4), each species by its own option.  Anything else keeps the ordinary route, whole.
With implicit vertical advection the limiter takes the explicit share of the mass flux and the implicit share is then
solved on each updated species in place (``ieva.solve_updated``), as the ordinary route's fused limiter does.
"""
from __future__ import annotations

import struct
import threading
import weakref
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from types import SimpleNamespace
from pathlib import Path

import numpy as np

from gpuwm.core.settled import by_card
from gpuwm.core.state import DTYPE

PART = "ARWEN_PLUS_SCALARS"

#: Species a launch on stages one and two, and on the last stage: the stage's results wait in work arrays the
#: limiter's ordinary route already owns (:data:`WORK`), one per species there and up to three on the last stage.
STAGE_MAX = 6
LIMITER_MAX = 3

#: The work arrays, each at least a volume: the shared tendency, the limiter's scale and low-order divergence, and
#: its six face arrays.
WORK = ("moist_rq_t", "pd_scale", "pd_divlow", "pd_fxl", "pd_fxc", "pd_fyl", "pd_fyc", "pd_fzl", "pd_fzc")

#: Registers a thread may hold.  Left to the compiler, three scalars a launch took 130 and the last pass 1.4 ms on
#: 300 x 300 x 50 (compute capability 12.0), because a core then holds one block of threads; at 64 it takes 0.48 ms.
REGISTERS = 64

_BLOCK = (32, 8, 1)
_LINE = 256
_UNITS: dict = {}
_LOCK = threading.Lock()
_SPECIES: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_OCC: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()

# A pre-step zero map cannot certify a later stage after boundary exchange.
# Even a zero scalar must propagate undefined fluxes into the health check.
# The old, globally visible sparse-stage and R5 routes stay disabled. The
# step-local activity below meets both conditions (:func:`collect_activity`).
_USE_STAGE_OCCUPANCY = False
_COLLECT = ContextVar("scalar_collect_activity", default=None)

_JOINED_SWEEP = True


def activity_enabled(state=None) -> bool:
    """``GPUWM_SCALAR_ACTIVITY=0`` keeps every ordered stage dense, ``whole`` those of windows, ``windows`` all others."""
    import os
    form = os.environ.get("GPUWM_SCALAR_ACTIVITY", "1")
    if form == "0" or not _dense_enabled():
        return False
    if state is None or form not in ("whole", "windows"):
        return True
    return bool(getattr(state, "_tile_buffer", False)) == (form == "windows")


@contextmanager
def collect_activity(state):
    """Let the coordinate filter of this step record which blocks are dry.

    The record keeps its storage from step to step, never the permission
    to skip. Only the caller receives the fresh entry, for the RK sequence
    of the same step. It publishes nothing when the filter did not run.
    """
    previous = _OCC.get(state)
    if previous is not None:
        _OCC[state] = (previous[0], None)
    ticket = SimpleNamespace(state=state, entry=None)
    token = _COLLECT.set(ticket)
    try:
        yield ticket
        if ticket.entry is not None:
            _OCC[state] = ticket.entry
    finally:
        _COLLECT.reset(token)


def _stage_map(state, plan, rows, shape, first, rate):
    """The step's activity words for RK1 or RK2, or None for the dense stage.

    RK1 takes the entry its own filter published, once. RK2 follows only
    the RK1 that consumed it. Saved and held storage must be the recorded one.
    """
    entry = plan.occupancy
    if entry is None or rate is not None:
        return None
    buf, info = entry
    if first:
        if _OCC.get(state) is not entry:
            return None
        plan.owner = _OCC[state] = (buf, None)
    elif plan.owner is None or _OCC.get(state) is not plan.owner or plan.phase != 1:
        return None
    z, y, x = shape
    if (not info or info[0] != shape or buf.dtype != np.uint32
            or buf.shape != (5, ((x+31)//32) * ((y+7)//8) * z)
            or not buf.flags.c_contiguous):
        return None
    src, dst = info[1:3]
    if len(rows) != len(src) or len(rows) > 32:     # a word has a bit for each
        return None
    bits = set()
    for live, saved, _, fixed, *_ in rows:
        index = src.get(saved.data.ptr)
        if (fixed is None or index is None or not 0 <= index < len(rows)
                or dst.get(fixed.data.ptr) != index or index in bits):
            return None
        bits.add(index)
    if any(getattr(state, name) is not live or getattr(state, name + "0") is not saved
           for name, live, saved in plan.all_arrays):
        return None
    plan.phase = 1 if first else 2
    return entry


def work_slots(options) -> tuple:
    """The work arrays a domain's stages take, for the ``*_adv_opt`` values of its scalars: a stage's results alone
    where every one is 3 (WENO without a limiter), else :data:`WORK`."""
    return WORK[:STAGE_MAX] if set(options) == {3} else WORK


def unit_source() -> str:
    from gpuwm.core.dycore_fast import fast_div_source
    from gpuwm.core.kernels import module_source
    here = Path(__file__).with_name("kernels")
    return "\n".join((fast_div_source(module_source("pd_advection")),
                      (here / "lbc_state.cu").read_text(encoding="utf-8"),
                      (here / "scalar_pack.cu").read_text(encoding="utf-8")))


def _face_tiles(source: str, order: int) -> str:
    """Specialize the packed stencil for a 31 x 7 output tile in a 32 x 8 block.

    In the ordinary layout a single lane computes an extra x face, including a
    second copy of the whole stencil. Instead every lane forms its west face
    and every warp its south face. The last lane and last warp supply the
    neighbours only. They must participate through the barrier and *all*
    shuffles, even in the partial block. Only the cell writes are predicated.

    Keep the flux expressions, semi-Lagrangian fallback and source ordering in
    scalar_pack.cu as the single implementation. Specialize the stage and
    limiter together, checking the anchors before switching the launch grid.
    The fold and copy retain their original geometry.
    """
    # All arrays addressed by I3 and I3S fit signed 32-bit offsets here. Keep
    # the boundary table offsets (including their independent width) wide.
    header, stencil = source.split("real pack_high_x(", 1)
    # Only the I3/I3S macros in the preamble, not the LBC unit.
    header = "".join(line.replace("size_t", "int") if line.startswith(("#define I3(", "#define I3S("))
                     else line for line in header.splitlines(keepends=True))
    stencil = stencil.replace("size_t", "int")
    edits = (
        ("blockIdx.x * 32 + tx", "blockIdx.x * 31 + tx"),
        ("blockIdx.y * 8 + ty", "blockIdx.y * 7 + ty"),
        ("bool last = tx == 31 && active && i + 1 <= nx - 1;", "constexpr bool last = false;"),
        ("bool edge = ty == 7 && in_x && k < nz && j + 1 <= ny - 1;", "constexpr bool edge = false;"),
        ("if (!active) continue;", "if (!active || tx == 31 || ty == 7) continue;"),
        ("int has_msf, int vorder,", "int has_msf, int runtime_vorder,"),
        ("__shared__ real sy", f"constexpr int vorder = {order}; __shared__ real sy"),
        ("long_steps && active", f"{int(order == 5)} && active"),
    )
    for old, new in edits:
        if stencil.count(old) != 2:
            raise ValueError(f"scalar_pack stage/limiter tile anchor changed: {old}")
        stencil = stencil.replace(old, new)
    return header + "real pack_high_x(" + stencil


def _ordered_fluxes(s: str) -> str:
    """Match the ordinary mapped h5 path, including its FP32 roundings.

    The unlimited stage consumes the rounded x term first. On the last
    stage, pd_scale_phlow_2d forms the *uncoupled* low-order divergence.
    pd_apply_divlow_2d adds vertical, x and y corrections in that order.
    Combining low and correction on each face would round differently.
    Use the same face helpers and boundary ladder as the other packed case.
    """
    s = s.replace("real th = -(fx_r - fx_l) * dx_inv - (sy[n][ty + 1][tx] - sy[n][ty][tx]) * dy_inv;",
                  "real th = __fmaf_rn((sy[n][ty][tx]-sy[n][ty+1][tx]),dy_inv,__fmul_rn((fx_l - fx_r),dx_inv));")
    s = s.replace('tend = (has_msf ? (m * th) : th) - (fz1 - fz0) * rk;', 'tend = __fadd_rn(0.0f,__fmaf_rn(fz0 - fz1, rk, has_msf ? __fmul_rn(m,th) : th));')
    s = s.replace('real dh = dx_inv * (xl1 - xl0) + dy_inv * (yl1 - yl0);', 'real dh = __fmul_rn(dx_inv,xl1-xl0) + __fmul_rn(dy_inv,yl1-yl0);')
    a = s.index('        real dz = rk * (zl1 - zl0);')
    b = s.index('        p.sc[n][idx] = (fo', a)
    s = s[:a] + """        real dz = __fmul_rn(rk, zl1-zl0);
        real m2 = m*m;
        real loss = __fmaf_rn(m,dz,__fmul_rn(m2,dh));
        real ph_low = __fmaf_rn(chm0,q0[idx],-__fmul_rn(dt,loss));
        real xout = fmaxf(0.0f, xc1) - fminf(0.0f, xc0);
        real yout = fmaxf(0.0f, yc1) - fminf(0.0f, yc0);
        real zout = fminf(0.0f, zc1) - fmaxf(0.0f, zc0);
        real horiz = __fmaf_rn(dx_inv, xout, __fmul_rn(dy_inv, yout));
        real fo = dt * __fmaf_rn(m2, horiz, __fmul_rn(m * rk, zout));
""" + s[b:]
    a = s.index('            real x_l = xl0 +')
    b = s.index('            if (has_msf) t =', a)
    s = s[:a] + """            real x_l = pack_donor(xc0, sc[idx - 1], own);
            real x_r = pack_donor(xc1, own, sc[idx + 1]);
            real y_l = pack_donor(yc0, sc[idx - nx], own);
            real y_r = pack_donor(yc1, own, sc[idx + nx]);
            int plane = ny * nx;
            real z_b = pack_donor(zc0, own, sc[k > 0 ? idx - plane : idx]);
            real z_t = pack_donor(zc1, sc[k < nz - 1 ? idx + plane : idx], own);
            real dh = __fmul_rn(dx_inv,xl1-xl0)+__fmul_rn(dy_inv,yl1-yl0);
            real divlow=__fmaf_rn(-m,dh,-__fmul_rn(rk,zl1-zl0));
            t = divlow-rk*(z_t*zc1-z_b*zc0);
            t += -m*dx_inv*(x_r*xc1-x_l*xc0);
            t += -m*dy_inv*(y_r*yc1-y_l*yc0);
""" + s[b:]
    return s


def _ordered_ring_rate(source: str) -> str:
    """The advective rate a cumulus scheme reads, in the ordinary launch's roundings in the specified ring as well.

    flux_div_scalar_shfl leaves out only the divergence across the domain's edge, then forms the ring like every
    other cell. The generic packed text multiplies each face pair by the map factor first, which gives other last
    bits. Only a domain that ran the ordinary launches before (moist theta, arwen_plus.ordinary_words; mp_physics = 30)
    and whose cumulus scheme reads RQVFTEN takes this unit. Dry theta, and a main domain with Thompson or NSSL and diff_opt 1,
    have run the generic text since 3.1.2, and their forecasts keep its words.
    """
    a = source.index("                real div_x = (i == 0", source.index("void scalar_pack_stage("))
    end = "                adv = -div_x - div_y - (fz1 - fz0) * rk;\n"
    b = source.index(end, a) + len(end)
    return source[:a] + """                real edge = 0.0f;
                if (i > 0 && i < nx - 1) edge = __fmul_rn((fx_l - fx_r), dx_inv);
                if (j > 0 && j < ny - 1) edge = __fmaf_rn((sy[n][ty][tx] - sy[n][ty + 1][tx]), dy_inv, edge);
                real fz0 = pd_zface_half(q, w0, k, j, i, nz, ny, nx, fnm, fnp, vorder);
                real fz1 = pd_zface_half(q, w1, k + 1, j, i, nz, ny, nx, fnm, fnp, vorder);
                adv = __fadd_rn(0.0f, __fmaf_rn(fz0 - fz1, rk, has_msf ? __fmul_rn(m, edge) : edge));
""" + source[b:]


def _mark_occupied(source: str, *, joined=False) -> str:
    """Record activity of live and folded fields for each 32 x 8 fold block.

    The scale workspace is unused by the column sweep. Its first volume
    easily holds a word per block, with a bit per species. A nonzero
    source or boundary must count, even in a previously empty layer.
    """
    first = source.index("void scalar_pack_fold(")
    guard = "    if (i >= nx || j >= ny || k >= nz) return;"
    store = "        p.out[n][idx] = v;"
    a = source.index(guard, first)
    b = source.index(store, a) + len(store)
    close = "\n    }\n}"
    if not source.startswith(close, b):
        raise ValueError("scalar_pack_fold loop changed")
    head = source[:a]
    check = ""
    mask = "0x7fffffffu"
    if joined:
        head = head.replace("void scalar_pack_fold(ScalarPack p,", """void scalar_pack_joined_fold(ScalarPack p,
                      const real* ru, const real* rv, const real* rw,
                      const real* mut, const real* msf, const real* rdnw,
                      const real* fnm, const real* fnp, real dx, real dy,""")
        check = _JOINED_CHECK
        # A skipped copy must also leave the sign bit clear.
        mask = "0xffffffffu"
    body = source[a+len(guard):b]
    return head + """    unsigned active = 0;
    if (i < nx && j < ny) {
""" + body + """
        if ((__float_as_uint(v) | __float_as_uint(p.q[n][idx])) & """ + mask + """)
            active |= 1u << n;
    }
""" + check + """    }
    unsigned bits = 0;
#pragma unroll
    for (int n = 0; n < PACK_N; ++n) {
        bool present = __syncthreads_or(active & (1u << n));
        bits |= (unsigned)present << n;
    }
    if (threadIdx.x == 0 && threadIdx.y == 0)
        p.sc[0][(blockIdx.y * gridDim.x + blockIdx.x) * nz + k] = (real)bits;
}""" + source[b + len(close):]


_JOINED_CHECK = r"""    constexpr unsigned all = (1u << PACK_N) - 1;
    if (active != all) {
        // Bound mass * spacing / dt and check the update denominator.
        // A nonfinite wind can turn an empty stencil into a NaN.
        int col = j * nx + i;
        real layer = __fadd_rn(__fmul_rn(c1h[k], mut[col]), c2h[k]);
        constexpr real hi = 0x1p20f, lo = 0x1p-20f;
        bool safe = fabsf(c1h[k]) <= hi && fabsf(c2h[k]) <= hi && fabsf(mu0[col]) <= hi
                 && fabsf(dx) <= hi && fabsf(dx) >= lo && fabsf(dy) <= hi && fabsf(dy) >= lo
                 && isfinite(dt_eff) && fabsf(dt_eff) >= lo;
        // Issue the independent field reads together.
        safe &= fabsf(mut[col]) <= hi && layer != 0.f;
        safe &= msf[col] >= lo && msf[col] <= hi;
        safe &= isfinite(rdnw[k]);
        safe &= isfinite(ru[I3(k,j,i,ny,nx+1)]);
        safe &= isfinite(rv[I3(k,j,i,ny+1,nx)]);
        if (k) {
            safe &= isfinite(rw[idx]);
            safe &= fabsf(rdnw[k]+rdnw[k-1]) >= lo;
            safe &= isfinite(fnm[k]);
            safe &= isfinite(fnp[k]);
        }
        if (!safe) active = all;
    }
"""


# Two 18-warp blocks fit per SM at 56 registers per thread on SM120.
# Each block needs three rows beyond its output for faces and scales.
_SWEEP_ROWS = 18


def _sweep_rows(order):
    # With six resident levels the fifth-order column needs 64 registers.
    # Use 16 warps to keep two blocks resident without spilling.
    return 16 if order == 5 else _SWEEP_ROWS

_ORDERED_SWEEP = r"""
// The ordered h5/v3 positive-definite stage. Hold the update for k until
// the outgoing budget of k+1 is known. In particular, the eta correction
// is rounded once as a bottom face, but fused as the next lower cell's
// top face. Sharing a rounded product between them changes words.
struct PackPending {
    real low, x, y, z, source, mass, rk;
};

static __device__ __forceinline__
real pack_finish(PackPending v, real donor, real flux, real m, real dx_inv, real dy_inv,
                 real dt, bool ring, bool clamp)
{
    real t = 0.0f;
    if (!ring) {
        t = __fmaf_rn(-v.rk, __fmaf_rn(donor, flux, -v.z), v.low);
        t += -m * dx_inv * v.x;
        t += -m * dy_inv * v.y;
        t = __fmul_rn(t, m);
    }
    real out = __fdiv_rn(__fadd_rn(v.source, __fmul_rn(dt, t)), v.mass);
    return (!clamp || isnan(out) || out > 0.0f) ? out : 0.0f;
}

// The first parameter of PACK_LIMITER_ARGUMENTS is the by-value table.
// Index it with the block's species without copying it to thread locals.
#if __CUDA_ARCH__ >= 700
#define PACK_TABLE_QUALIFIER const __grid_constant__
#else
#define PACK_TABLE_QUALIFIER const
#endif
extern "C" __global__
void scalar_pack_sweep(PACK_TABLE_QUALIFIER PACK_LIMITER_ARGUMENTS)
{
    // 32 x H threads produce 29 x (H-3) columns. The outer scale on each
    // side needs a neighbour, and the last lane/warp supplies a face.
    // Interleave species so nearby blocks read the same velocity planes.
    constexpr int H = PACK_SWEEP_ROWS;
    __shared__ real low[H+1][32], cor[H+1][32], scale[H+2][32];
    int tx = threadIdx.x, ty = threadIdx.y;
    int i = blockIdx.x * 29 + tx - 1, j = (blockIdx.y / PACK_N) * (H-3) + ty - 1;
    bool active = unsigned(i) < unsigned(nx) && unsigned(j) < unsigned(ny);
    bool west = active && i >= 1, south = active && j >= 1;
    bool interior = west && south && i < nx-1 && j < ny-1;
    bool ring = i < spec_zone || i >= nx-spec_zone || j < spec_zone || j >= ny-spec_zone;
    bool write = active && tx > 0 && tx < 30 && ty > 0 && ty < H-2;
    int n = blockIdx.y % PACK_N;
    const real* __restrict__ q = p.q[n];
    const real* __restrict__ q0 = p.q0[n];
    real* __restrict__ result = p.out[n];
    bool clamp = p.flags[n] & 1;

    // Even the partial CTAs must reach both barriers and all shuffles.
    int col = active ? j * nx + i : 0, plane = ny * nx;
    int begin = 0, end = nz;
#if PACK_OCCUPIED
    // A donor scale sees one cell past our output and its horizontal
    // flux sees another three. Cover this box with at most 3 x 4 fold
    // blocks. Each warp checks up to 64 levels of one fold block.
    static_assert(H >= 12 && H <= 19, "four 8-row blocks must cover H+5 rows");
    int x0 = blockIdx.x * 29, y0 = (blockIdx.y / PACK_N) * (H-3);
#if PACK_ROLLING
    // The live rim may have been replaced by flow-dependent boundary
    // values since RK2. Never trim a column block that can see that rim.
    int guard = spec_zone + 4;
    bool full = x0 < guard || x0 + 29 > nx-guard || y0 < guard || y0 + H-3 > ny-guard;
    int bit = int(p.flags[n] >> 8);
    const unsigned* activity = reinterpret_cast<const unsigned*>(p.sc[0]);
#else
    constexpr bool full = false;
    int bit = n;
    const real* activity = p.sc[0];
#endif
    __shared__ int first, stop;
    if (tx == 0 && ty == 0) { first = full ? 0 : nz; stop = full ? nz : 0; }
    __syncthreads();
    int bx = max(x0-4, 0) / 32 + ty % 3;
    int by = max(y0-4, 0) / 8 + ty / 3;
    if (ty < 12 && bx*32 < nx && by*8 < ny && bx*32 <= x0+32 && by*8 <= y0+H) {
        const auto* flags = activity + (by * ((nx+31)/32) + bx) * nz;
        unsigned lo = __ballot_sync(0xffffffffu, tx < nz && ((int)flags[tx] & (1 << bit)));
        unsigned hi = __ballot_sync(0xffffffffu, tx+32 < nz && ((int)flags[tx+32] & (1 << bit)));
        if (tx == 0 && (lo | hi)) {
            atomicMin(&first, lo ? __ffs(lo)-1 : __ffs(hi)+31);
            atomicMax(&stop, hi ? 64-__clz(hi) : 32-__clz(lo));
        }
    }
    __syncthreads();
    // The vertical stencil reaches two levels, plus one for the donor.
    // Outside this interval both fluxes and the folded field vanish.
    // Only clamped rows enter this path, so the exact result is +0.
    begin = stop ? max(first-3, 0) : 0;
    end = stop ? min(stop+3, nz) : 0;
    if (write) {
#pragma unroll 1
        for (int k = 0; k < begin; ++k) result[k*plane+col] = 0.0f;
#pragma unroll 1
        for (int k = end; k < nz; ++k) result[k*plane+col] = 0.0f;
    }
    if (!end) return;
#endif
    real m = msf[col], mass = mut[col], old = mu_old[col];
    real xm = west ? mass + mut[col-1] : 1.0f;
    real ym = south ? mass + mut[col-nx] : 1.0f;
    real dxm = west ? (dx * 2.0f) / (m + msf[col-1]) : dx;
    real dym = south ? (dy * 2.0f) / (m + msf[col-nx]) : dy;
    real inv_dt = 1.0f / dt;
    real zl0 = 0.0f, zc0 = 0.0f, prev = 1.0f;
    real below_q = 0.0f, center = q[begin*plane+col];
    real above = nz > begin+1 ? q[(begin+1)*plane+col] : 0.0f;
    real donor = q0[begin*plane+col];
    PackPending pending;
#pragma unroll 1
    for (int k = begin; k < end; ++k) {
        int idx = k * plane + col;
        real c1 = c1h[k], c2 = c2h[k], rk = rdnw[k];
        real yl0 = 0.0f, yc0 = 0.0f;
        if (south) {
            PackFace yf = pack_face(rv[I3(k,j,i,ny+1,nx)], c1 * 0.5f * ym + c2, dym, dt, inv_dt);
            pack_flux_y(q, q0, yf, k, j, i, ny, nx, &yl0, &yc0);
        }
        low[ty][tx] = yl0;
        cor[ty][tx] = yc0;
        real xl0 = 0.0f, xc0 = 0.0f;
        if (west) {
            PackFace xf = pack_face(ru[I3(k,j,i,ny,nx+1)], c1 * 0.5f * xm + c2, dxm, dt, inv_dt);
            pack_flux_x(q, q0, xf, k, j, i, ny, nx, &xl0, &xc0);
        }
        real xl1 = __shfl_down_sync(0xffffffffu, xl0, 1);
        real xc1 = __shfl_down_sync(0xffffffffu, xc0, 1);

        // Only the top eta face is new. Carry its unscaled low flux
        // and correction into the next iteration as the bottom face.
        real zl1 = 0.0f, zc1 = 0.0f;
        real next_q = k+2 < nz ? q[idx+2*plane] : 0.0f;
        if (k+1 < nz) {
            real upper = q0[idx+plane];
            real v = rw[idx+plane];
            PackFace zf = pack_face(v, c1h[k+1] * mass + c2h[k+1], 2.0f / (rdnw[k+1] + rk), dt, inv_dt);
            zl1 = zf.scale * flux_upwind(donor, upper, zf.cr);
            real high = k == 0 || k == nz-2 ? v * (fnm[k+1] * above + fnp[k+1] * center)
                                             : pd_flux3(below_q, center, above, next_q, v);
            zc1 = high - zl1;
        }
        __syncthreads();  // y faces ready, prior scale reads finished
        real yl1 = low[min(ty+1,H-1)][tx], yc1 = cor[min(ty+1,H-1)][tx];
        real dh = __fmul_rn(dx_inv, xl1-xl0) + __fmul_rn(dy_inv, yl1-yl0);
        real dz = __fmul_rn(rk, zl1-zl0);
        real m2 = m * m;
        real loss = __fmaf_rn(m, dz, __fmul_rn(m2, dh));
        real ph_low = __fmaf_rn(c1 * old + c2, donor, -__fmul_rn(dt, loss));
        real xout = fmaxf(0.0f, xc1) - fminf(0.0f, xc0);
        real yout = fmaxf(0.0f, yc1) - fminf(0.0f, yc0);
        real zout = fminf(0.0f, zc1) - fmaxf(0.0f, zc0);
        real horiz = __fmaf_rn(dx_inv, xout, __fmul_rn(dy_inv, yout));
        real fo = dt * __fmaf_rn(m2, horiz, __fmul_rn(m * rk, zout));
        real own = interior && fo > ph_low ? fminf(1.0f, fmaxf(0.0f, ph_low / (fo + 1e-20f))) : 1.0f;
        scale[ty+1][tx] = own;
        real below = pack_donor(zc0, own, prev);
        if (write && k > begin)
            result[idx-plane] = pack_finish(pending, below, zc0, m, dx_inv, dy_inv, dt, ring, clamp);
        __syncthreads();  // scales ready, y face reads finished
        real x_l = pack_donor(xc0, __shfl_up_sync(0xffffffffu, own, 1), own);
        real x_r = pack_donor(xc1, own, __shfl_down_sync(0xffffffffu, own, 1));
        real y_l = pack_donor(yc0, scale[max(ty,1)][tx], own);
        real y_r = pack_donor(yc1, own, scale[min(ty+2,H)][tx]);
        pending.low = __fmaf_rn(-m, dh, -dz);
        pending.x = __fmaf_rn(x_r, xc1, -__fmul_rn(x_l, xc0));
        pending.y = __fmaf_rn(y_r, yc1, -__fmul_rn(y_l, yc0));
        pending.z = __fmul_rn(below, zc0);
        pending.source = __fmul_rn(__fadd_rn(__fmul_rn(c1, old), c2), donor);
        pending.mass = __fadd_rn(__fmul_rn(c1, mass), c2);
        pending.rk = rk;
        below_q = center; center = above; above = next_q;
        donor = k+1 < nz ? q0[idx+plane] : 0.0f;
        zl0 = zl1; zc0 = zc1; prev = own;
    }
    if (write)
        result[(end-1)*plane+col] = pack_finish(pending, 1.0f, 0.0f, m, dx_inv, dy_inv, dt, ring, clamp);
}
#undef PACK_TABLE_QUALIFIER
"""




def _ordered_fifth_stage(source):
    """Match the open-axis divergence even without a supplied frame.

    The scalar update only replaces the specified cells of a species
    that actually has a lateral tendency. Its pure advective rate is
    exported before that replacement, with independent x and y masks.
    """
    a = source.index("        real tend = 0.0f;", source.index("void scalar_pack_stage("))
    b = source.index("        if (p.phys[n] != nullptr)", a)
    return source[:a] + r"""        real th = 0.0f;
        if (i > 0 && i < nx-1) th += -(fx_r - fx_l) * dx_inv;
        if (j > 0 && j < ny-1) th += -(sy[n][ty+1][tx] - sy[n][ty][tx]) * dy_inv;
        real fz0 = pd_zface_half(q, w0, k, j, i, nz, ny, nx, fnm, fnp, vorder);
        real fz1 = pd_zface_half(q, w1, k+1, j, i, nz, ny, nx, fnm, fnp, vorder);
        real adv = (has_msf ? m * th : th) - (fz1 - fz0) * rk;
        if (p.lbc[n] != nullptr || (p.flags[n] & 2)) adv = __fadd_rn(0.f, adv);
        if (n == 0 && rate != nullptr)
            rate[idx] = __fmul_rn(__fdiv_rn(adv, chm0), m);
        real tend = __fmul_rn(adv, m);
        if (p.lbc[n] != nullptr && frame >= 0) {
            real edge_rate = p.lbc[n][k * frame_count + frame];
            tend = ring ? edge_rate : __fadd_rn(tend, edge_rate);
        }
""" + source[b:]


def _fifth_order_sweep():
    """Carry six estimates and the previous face through an ordered column.

    pd_vertical_sl overwrites only multi-cell faces. Its Courant test
    rounds two divisions separately, whereas pd_fluxes_fast divides
    by the product. Only the overwritten high flux uses the ordinary
    (non-reciprocal) vertical helpers. Keep the other sweep unchanged.
    """
    from gpuwm.core.kernels import module_source

    raw = module_source("pd_advection")
    def ordinary(name):
        a = raw.index("__device__ __forceinline__\nreal " + name + "(")
        return raw[a:raw.index("\n}", a)+2].replace(name + "(", "sl_" + name + "(")

    code = _ORDERED_SWEEP
    a = code.index("    real below_q =")
    b = code.index("    real donor =", a)
    code = code[:a] + """    real previous2 = 0.f, below_q = 0.f, center = q[col];
    real above = nz > 1 ? q[plane+col] : 0.f;
    real next_q = nz > 2 ? q[2*plane+col] : 0.f;
""" + code[b:]
    a = code.index("        real next_q =")
    b = code.index("        __syncthreads();  // y faces", a)
    code = code[:a] + """        int face = k+1;
        real ahead = k+3 < nz ? q[idx+3*plane] : 0.f;
        if (face < nz) {
            real upper = q0[idx+plane], v = rw[idx+plane];
            real spacing = __fdiv_rn(2.0f, rdnw[face] + rk);
            real layer = c1h[face] * mass + c2h[face];
            real cr = __fdiv_rn(__fdiv_rn(v*dt, spacing), layer);
            bool fifth = face >= 3 && face <= nz-3;
            real high;
            if (face > 1 && face < nz-1 && (cr > 1.f || cr < -1.f)) {
                // Same bounds, traversal and REAL(8) quotient as pd_vertical_sl.
                int shift = (int)copysignf(floorf(fabsf(cr)), cr);
                shift = min(max(shift, face == nz-2 ? -2 : -3), face == 2 ? 2 : 3);
                int first = cr > 1.f ? face-shift : face;
                int last = cr > 1.f ? face-1 : face-shift-1;
                real sum = 0.0f;
                for (int level = first; level <= last; ++level)
                    sum = sum + q0[level*plane+col];
                zl1 = __double2float_rn(__ddiv_rn((double)(v*sum),
                                       fmax(1.0e-15,(double)fabsf(cr))));
                high = fifth ? sl_pd_flux5v(previous2, below_q, center, above, next_q, ahead, v)
                             : sl_pd_flux3(below_q, center, above, next_q, v);
            } else {
                PackFace zf = pack_face(v, layer, spacing, dt, inv_dt);
                zl1 = zf.scale * flux_upwind(donor, upper, zf.cr);
                if (face == 1 || face == nz-1)
                    high = v * (fnm[face] * above + fnp[face] * center);
                else if (fifth)
                    high = pd_flux5v(previous2, below_q, center, above, next_q, ahead, v);
                else
                    high = pd_flux3(below_q, center, above, next_q, v);
            }
            zc1 = high - zl1;
        }
""" + code[b:]
    move = "below_q = center; center = above; above = next_q;"
    if code.count(move) != 1:
        raise ValueError("ordered sweep vertical window changed")
    code = code.replace(move, "previous2 = below_q; " + move + " next_q = ahead;")
    return "\n".join((ordinary("pd_flux3"), ordinary("pd_flux5v"), code))


def _checked_sweep():
    """The rolling sweep whose dry blocks rest on the vapor launch before it.

    A block of zeros gives +0 only while every factor of its fluxes is
    finite. The vapor sweep (one species, always dense) forms these factors
    anyway and leaves one word per block, ``p.sc[0]`` there and ``p.sc[1]``
    in the later launches, which take the dense form where it is set.
    """
    from gpuwm.core.regional_speed import _replace_exact

    checked = "#if PACK_N == 1\n%s#endif\n"
    code = _replace_exact(_ORDERED_SWEEP, (
        ("    int begin = 0, end = nz;\n#if PACK_OCCUPIED\n",
         "    int begin = 0, end = nz;\n"
         "    int certificate = (blockIdx.y / PACK_N) * gridDim.x + blockIdx.x;\n"
         "#if PACK_OCCUPIED && PACK_N != 1\n"),
        ("    bool full = x0 < guard || x0 + 29 > nx-guard || y0 < guard || y0 + H-3 > ny-guard;\n",
         "    bool full = x0 < guard || x0 + 29 > nx-guard || y0 < guard || y0 + H-3 > ny-guard\n"
         "             || reinterpret_cast<const unsigned*>(p.sc[1])[certificate];\n"),
        ("    real inv_dt = 1.0f / dt;\n",
         "    real inv_dt = 1.0f / dt;\n" + checked % (
             "    // The same face arithmetic as the limiter, including the ratios\n"
             "    // and scales which can overflow on finite inputs. One failing\n"
             "    // thread keeps the entire block dense for every species.\n"
             "    bool unsafe = !(isfinite(dx_inv) && isfinite(dy_inv) && isfinite(dt)\n"
             "                    && isfinite(inv_dt) && isfinite(m*m) && isfinite(mass)\n"
             "                    && isfinite(old) && isfinite(m*dx_inv) && isfinite(m*dy_inv)\n"
             "                    && isfinite(fnm[1]) && isfinite(fnp[1])\n"
             "                    && isfinite(fnm[nz-1]) && isfinite(fnp[nz-1]));\n"
             "    auto bad_face = [](PackFace f) {\n"
             "        return !(isfinite(f.vel) && isfinite(f.scale) && isfinite(f.cr));\n"
             "    };\n")),
        ("            pack_flux_y(q, q0, yf, k, j, i, ny, nx, &yl0, &yc0);\n",
         "            pack_flux_y(q, q0, yf, k, j, i, ny, nx, &yl0, &yc0);\n"
         + checked % "            unsafe |= bad_face(yf);\n"),
        ("            pack_flux_x(q, q0, xf, k, j, i, ny, nx, &xl0, &xc0);\n",
         "            pack_flux_x(q, q0, xf, k, j, i, ny, nx, &xl0, &xc0);\n"
         + checked % "            unsafe |= bad_face(xf);\n"),
        ("            zl1 = zf.scale * flux_upwind(donor, upper, zf.cr);\n",
         checked % "            unsafe |= bad_face(zf);\n"
         + "            zl1 = zf.scale * flux_upwind(donor, upper, zf.cr);\n"),
        ("        pending.mass = __fadd_rn(__fmul_rn(c1, mass), c2);\n",
         "        pending.mass = __fadd_rn(__fmul_rn(c1, mass), c2);\n" + checked % (
             "        unsafe |= !(pending.mass >= 0x1p-126f && isfinite(pending.mass)\n"
             "                    && isfinite(__fadd_rn(__fmul_rn(c1, old), c2))\n"
             "                    && isfinite(c1 * old + c2) && isfinite(rk) && isfinite(m * rk));\n")),
        ("        result[(end-1)*plane+col] = pack_finish(pending, 1.0f, 0.0f, m, dx_inv, dy_inv, dt, ring, clamp);\n",
         "        result[(end-1)*plane+col] = pack_finish(pending, 1.0f, 0.0f, m, dx_inv, dy_inv, dt, ring, clamp);\n"
         + checked % (
             "    int any_bad = __syncthreads_or(active && unsafe);\n"
             "    if (tx == 0 && ty == 0)\n"
             "        reinterpret_cast<unsigned*>(p.sc[0])[certificate] = any_bad;\n")),
    ), "rolling sweep checks")
    return _SWEEP_HIGH + _replace_exact(code, _SWEEP_LOADS, "rolling sweep loads")


_SWEEP_HIGH = r"""
// pack_high_x and pack_high_y on values that were read before.
static __device__ __forceinline__
real sweep_high(int d, real v, real m3, real m2, real m1, real c, real p1, real p2)
{
    if (d == 1) return 0.5f * v * (c + m1);
    if (d == 2) return pd_flux3h(m2, m1, c, p1, v);
    return pd_flux5(m3, m2, m1, c, p1, p2, v);
}
"""

#: The ordered sweep reads a wind, then its stencil, then the next wind, and waits for each. Here every value of a level
#: is asked for before the first is used. The statements that use them are the same.
_SWEEP_LOADS = (
    ("    PackPending pending;\n#pragma unroll 1\n",
     "    PackPending pending;\n"
     "    int xd = west ? min(i, nx-i) : 0;\n"
     "    int yd = south ? min(j, ny-j) : 0;\n#pragma unroll 1\n"),
    ("        real yl0 = 0.0f, yc0 = 0.0f;\n", """\
        // The rolling center and donor already hold q[idx] and q0[idx].
        bool top_face = k+1 < nz;
        bool weighted = top_face && (k == 0 || k == nz-2);
        real u = west ? ru[I3(k,j,i,ny,nx+1)] : 0.0f;
        real v_y = south ? rv[I3(k,j,i,ny+1,nx)] : 0.0f;
        real v = top_face ? rw[idx+plane] : 0.0f;
        real upper = top_face ? q0[idx+plane] : 0.0f;
        real next_q = k+2 < nz ? q[idx+2*plane] : 0.0f;
        real c1t = top_face ? c1h[k+1] : 0.0f;
        real c2t = top_face ? c2h[k+1] : 0.0f;
        real rkt = top_face ? rdnw[k+1] : 0.0f;
        real wm = weighted ? fnm[k+1] : 0.0f;
        real wp = weighted ? fnp[k+1] : 0.0f;
        real yold = south ? q0[idx-nx] : 0.0f;
        real ym1 = south ? q[idx-nx] : 0.0f;
        real ym2 = yd >= 2 ? q[idx-2*nx] : 0.0f;
        real yp1 = yd >= 2 ? q[idx+nx] : 0.0f;
        real ym3 = yd >= 3 ? q[idx-3*nx] : 0.0f;
        real yp2 = yd >= 3 ? q[idx+2*nx] : 0.0f;
        real xold = west ? q0[idx-1] : 0.0f;
        real xm1 = west ? q[idx-1] : 0.0f;
        real xm2 = xd >= 2 ? q[idx-2] : 0.0f;
        real xp1 = xd >= 2 ? q[idx+1] : 0.0f;
        real xm3 = xd >= 3 ? q[idx-3] : 0.0f;
        real xp2 = xd >= 3 ? q[idx+2] : 0.0f;

        real yl0 = 0.0f, yc0 = 0.0f;
"""),
    ("pack_face(rv[I3(k,j,i,ny+1,nx)], c1", "pack_face(v_y, c1"),
    ("            pack_flux_y(q, q0, yf, k, j, i, ny, nx, &yl0, &yc0);\n",
     "            yl0 = yf.scale * flux_upwind(yold, donor, yf.cr);\n"
     "            yc0 = sweep_high(yd, yf.vel, ym3, ym2, ym1, center, yp1, yp2) - yl0;\n"),
    ("pack_face(ru[I3(k,j,i,ny,nx+1)], c1", "pack_face(u, c1"),
    ("            pack_flux_x(q, q0, xf, k, j, i, ny, nx, &xl0, &xc0);\n",
     "            xl0 = xf.scale * flux_upwind(xold, donor, xf.cr);\n"
     "            xc0 = sweep_high(xd, xf.vel, xm3, xm2, xm1, center, xp1, xp2) - xl0;\n"),
    ("        real next_q = k+2 < nz ? q[idx+2*plane] : 0.0f;\n        if (k+1 < nz) {\n"
     "            real upper = q0[idx+plane];\n            real v = rw[idx+plane];\n"
     "            PackFace zf = pack_face(v, c1h[k+1] * mass + c2h[k+1], 2.0f / (rdnw[k+1] + rk), dt, inv_dt);\n",
     "        if (top_face) {\n"
     "            PackFace zf = pack_face(v, c1t * mass + c2t, 2.0f / (rkt + rk), dt, inv_dt);\n"),
    ("v * (fnm[k+1] * above + fnp[k+1] * center)", "v * (wm * above + wp * center)"),
    ("        donor = k+1 < nz ? q0[idx+plane] : 0.0f;\n", "        donor = upper;\n"),
)


_JOINED_CUDA = r"""
static __device__ __forceinline__
real joined_upwind(real a, real b, real cr)
{
    real pos = __fmul_rn(0.5f, fminf(1.f, __fadd_rn(cr, fabsf(cr))));
    real neg = __fmul_rn(0.5f, fmaxf(-1.f, __fadd_rn(cr, -fabsf(cr))));
    return __fmaf_rn(pos, a, __fmul_rn(neg, b));
}

// The eta axis reverses the sign of the dissipative term.
template<bool vertical>
static __device__ __forceinline__
real joined_high(real v, int d, real qm3, real qm2, real qm1, real q0, real qp1, real qp2)
{
    real sum = __fadd_rn(q0, qm1), diff = __fadd_rn(q0, -qm1);
    real sum2 = __fadd_rn(qp1, qm2), diff2 = __fadd_rn(qp1, -qm2);
    real center, diss;
    if (d == 2) {
        center = __fmaf_rn(7.f, sum, -sum2);
        diss = __fmaf_rn(3.f, diff, -diff2);
    } else {
        center = __fadd_rn(__fmaf_rn(37.f, sum, __fmul_rn(-8.f, sum2)), __fadd_rn(qp2, qm3));
        diss = __fadd_rn(__fmaf_rn(10.f, diff, __fmul_rn(-5.f, diff2)), __fadd_rn(qp2, -qm3));
    }
    real term = __fmul_rn(fabsf(v), diss);
    return __fmul_rn(__fmaf_rn(v, center, vertical ? term : -term),
                     d == 2 ? 0.0833333358168602f : 0.01666666753590107f);
}

static __device__ __forceinline__
void joined_horizontal(const real* q, const real* q0, int s, int d, PackFace face,
                       real center, real donor, real& low, real& cor)
{
    low = __fmul_rn(face.scale, joined_upwind(q0[-s], donor, face.cr));
    real c = q[-s];
    real high;
    if (d == 1)
        high = __fmul_rn(__fmul_rn(0.5f, face.vel), __fadd_rn(center, c));
    else
        high = joined_high<false>(face.vel, d, d > 2 ? q[-3*s] : 0.f, q[-2*s], c,
                                   center, q[s], d > 2 ? q[2*s] : 0.f);
    cor = __fadd_rn(high, -low);
}

static __device__ __forceinline__
real joined_share(const real* q0, int plane, real donor, real upper, real cr, int face, int nz)
{
    int far = pack_far(cr, face, nz);
    if (!far) return joined_upwind(donor, upper, cr);
    if (far > 0) {
        if (far > 1) donor = __fadd_rn(donor, q0[-plane]);
        if (far > 2) donor = __fadd_rn(donor, q0[-2*plane]);
        return donor;
    }
    if (far < -1) upper = __fadd_rn(upper, q0[2*plane]);
    if (far < -2) upper = __fadd_rn(upper, q0[3*plane]);
    return -upper;
}

struct JoinedPending {
    real dh, bottom, rk, source, mass;
};

static __device__ __forceinline__
real joined_finish(JoinedPending p, real top, real m, real dt, bool ring, bool clamp)
{
    real t = 0.f;
    if (!ring) {
        real dz = __fmul_rn(p.rk, __fadd_rn(top, -p.bottom));
        t = __fmul_rn(m, __fmaf_rn(-m, p.dh, -dz));
    }
    real out = __fdiv_rn(__fadd_rn(p.source, __fmul_rn(dt, t)), p.mass);
    return (!clamp || isnan(out) || out > 0.f) ? out : 0.f;
}

#if PACK_OCCUPIED
// One span per sweep tile and species follows the fold flags.
static __device__ __forceinline__
unsigned* joined_spans(real* flags, int nz, int ny, int nx)
{
    return reinterpret_cast<unsigned*>(flags + ((ny+7)/8) * ((nx+31)/32) * nz);
}

extern "C" __global__
void scalar_pack_joined_copy(ScalarPack p, int nz, int ny, int nx)
{
    int i = blockIdx.x * 29 + threadIdx.x, j = blockIdx.y * 13 + threadIdx.y;
    int k = blockIdx.z;
    if (threadIdx.x >= 29 || i >= nx || j >= ny) return;
    int idx = IDX3(k,j,i);
    const unsigned* spans = joined_spans(p.sc[0], nz, ny, nx);
#pragma unroll
    for (int n = 0; n < PACK_N; ++n) {
        unsigned span = spans[(blockIdx.y * PACK_N + n) * gridDim.x + blockIdx.x];
        if (k >= (span >> 16) && k < (span & 65535u))
            p.out[n][idx] = p.q[n][idx];
    }
}
#endif

#if __CUDA_ARCH__ >= 700
#define PACK_TABLE_QUALIFIER const __grid_constant__
#else
#define PACK_TABLE_QUALIFIER const
#endif
extern "C" __global__
void scalar_pack_joined_sweep(PACK_TABLE_QUALIFIER PACK_LIMITER_ARGUMENTS)
{
    constexpr int H = 16;
    __shared__ real low[H][32], cor[H][32], scale[H][32];
    int tx = threadIdx.x, ty = threadIdx.y, n = blockIdx.y % PACK_N;
    int x0 = blockIdx.x * 29, y0 = (blockIdx.y / PACK_N) * 13;
    int i = x0 + tx - 1, j = y0 + ty - 1;
    bool active = unsigned(i) < unsigned(nx) && unsigned(j) < unsigned(ny);
    bool west = active && i >= 1, south = active && j >= 1;
    bool interior = west && south && i < nx-1 && j < ny-1;
    bool ring = i < spec_zone || i >= nx-spec_zone || j < spec_zone || j >= ny-spec_zone;
    bool write = active && tx > 0 && tx < 30 && ty > 0 && ty < H-2;
    bool clamp = p.flags[n] & 1;
    const real* __restrict__ q = p.q[n];
    const real* __restrict__ q0 = p.q0[n];
    real* __restrict__ result = p.out[n];
    int col = active ? j * nx + i : 0, plane = ny * nx;
    int begin = 0, end = nz;
#if PACK_OCCUPIED
    __shared__ int first, stop;
    if (!tx && !ty) { first = nz; stop = 0; }
    __syncthreads();
    // Four cells on each side cover the stencil and the donor scale.
    int bx = max(x0-4, 0) / 32 + ty % 3, by = max(y0-4, 0) / 8 + ty / 3;
    if (ty < 12 && bx*32 < nx && by*8 < ny && bx*32 <= x0+32 && by*8 <= y0+16) {
        const real* flags = p.sc[0] + (by * ((nx+31)/32) + bx) * nz;
#pragma unroll 1
        for (int base = 0; base < nz; base += 32) {
            int k = base + tx;
            unsigned bits = __ballot_sync(0xffffffffu, k < nz && ((int)flags[k] & (1 << n)));
            if (!tx && bits) {
                atomicMin(&first, base + __ffs(bits) - 1);
                atomicMax(&stop, base + 32 - __clz(bits));
            }
        }
    }
    __syncthreads();
    begin = stop ? max(first-4, 0) : 0;
    end = stop ? min(stop+4, nz) : 0;
    if (!tx && !ty)
        joined_spans(p.sc[0], nz, ny, nx)[blockIdx.y*gridDim.x + blockIdx.x]
            = (unsigned(begin) << 16) | unsigned(end);
    // Keep the staged result exact even where the copy can skip it.
    if (write) {
#pragma unroll 1
        for (int k = 0; k < begin; ++k) result[k*plane+col] = 0.f;
#pragma unroll 1
        for (int k = end; k < nz; ++k) result[k*plane+col] = 0.f;
    }
    if (!end) return;
#endif
    real m = msf[col], mass = mut[col], old = mu_old[col];
    real xm = west ? __fadd_rn(mass, mut[col-1]) : 1.f;
    real ym = south ? __fadd_rn(mass, mut[col-nx]) : 1.f;
    real dxm = west ? __fdiv_rn(__fmul_rn(dx, 2.f), __fadd_rn(m, msf[col-1])) : dx;
    real dym = south ? __fdiv_rn(__fmul_rn(dy, 2.f), __fadd_rn(m, msf[col-nx])) : dy;
    real inv_dt = 1.f / dt;
    real zl0 = 0.f, zc0 = 0.f, prev = 1.f;
    real back = 0.f, below = 0.f, center = q[begin*plane+col];
    real above = begin+1 < nz ? q[(begin+1)*plane+col] : 0.f;
    real next = begin+2 < nz ? q[(begin+2)*plane+col] : 0.f;
    real donor = q0[begin*plane+col];
    JoinedPending pending;
#pragma unroll 1
    for (int k = begin; k < end; ++k) {
        int idx = k * plane + col;
        real c1 = c1h[k], c2 = c2h[k], rk = rdnw[k];
        real half_c1 = __fmul_rn(c1, 0.5f);
        real yl0 = 0.f, yc0 = 0.f;
        if (south) {
            PackFace yf = pack_face(rv[I3(k,j,i,ny+1,nx)], __fmaf_rn(half_c1, ym, c2), dym, dt, inv_dt);
            joined_horizontal(q+idx, q0+idx, nx, min(j,ny-j), yf, center, donor, yl0, yc0);
        }
        low[ty][tx] = yl0;
        cor[ty][tx] = yc0;
        real xl0 = 0.f, xc0 = 0.f;
        if (west) {
            PackFace xf = pack_face(ru[I3(k,j,i,ny,nx+1)], __fmaf_rn(half_c1, xm, c2), dxm, dt, inv_dt);
            joined_horizontal(q+idx, q0+idx, 1, min(i,nx-i), xf, center, donor, xl0, xc0);
        }
        real xl1 = __shfl_down_sync(0xffffffffu, xl0, 1);
        real xc1 = __shfl_down_sync(0xffffffffu, xc0, 1);

        int face = k+1;
        real ahead = k+3 < nz ? q[idx+3*plane] : 0.f;
        real upper = 0.f, zl1 = 0.f, zc1 = 0.f;
        if (face < nz) {
            upper = q0[idx+plane];
            real v = rw[idx+plane];
            real spacing = __fdiv_rn(2.f, __fadd_rn(rdnw[face], rk));
            real layer = __fmaf_rn(c1h[face], mass, c2h[face]);
            PackFace zf = pack_face(v, layer, spacing, dt, inv_dt);
            zl1 = __fmul_rn(zf.scale, joined_share(q0+idx, plane, donor, upper, zf.cr, face, nz));
            int d = min(face, nz-face);
            real high = d == 1 ? __fmul_rn(v, __fmaf_rn(fnm[face], above, __fmul_rn(fnp[face], center)))
                               : joined_high<true>(v, d, back, below, center, above, next, ahead);
            zc1 = __fadd_rn(high, -zl1);
        }

        __syncthreads();
        real yl1 = low[min(ty+1,H-1)][tx], yc1 = cor[min(ty+1,H-1)][tx];
        real dh = __fmaf_rn(dx_inv, __fadd_rn(xl1, -xl0), __fmul_rn(dy_inv, __fadd_rn(yl1, -yl0)));
        real dz = __fmul_rn(rk, __fadd_rn(zl1, -zl0));
        real m2 = __fmul_rn(m, m);
        real loss = __fmaf_rn(m2, dh, __fmul_rn(m, dz));
        real ph = __fmaf_rn(__fmaf_rn(c1, old, c2), donor, -__fmul_rn(dt, loss));
        real xo = __fadd_rn(fmaxf(0.f, xc1), -fminf(0.f, xc0));
        real yo = __fadd_rn(fmaxf(0.f, yc1), -fminf(0.f, yc0));
        real zo = __fadd_rn(fminf(0.f, zc1), -fmaxf(0.f, zc0));
        real horiz = __fmaf_rn(dx_inv, xo, __fmul_rn(dy_inv, yo));
        real fo = __fmul_rn(dt, __fmaf_rn(m2, horiz, __fmul_rn(__fmul_rn(m, rk), zo)));
        real own = interior && fo > ph ? fminf(1.f, fmaxf(0.f, __fdiv_rn(ph, __fadd_rn(fo, 1e-20f)))) : 1.f;
        scale[ty][tx] = own;

        // Both cells use the same rounded eta face.
        real bottom = __fmaf_rn(pack_donor(zc0, own, prev), zc0, zl0);
        if (write && k > begin)
            result[idx-plane] = joined_finish(pending, bottom, m, dt, ring, clamp);
        __syncthreads();
        real left = __shfl_up_sync(0xffffffffu, own, 1);
        real right = __shfl_down_sync(0xffffffffu, own, 1);
        real xl = __fmaf_rn(pack_donor(xc0, left, own), xc0, xl0);
        real xr = __fmaf_rn(pack_donor(xc1, own, right), xc1, xl1);
        real yl = __fmaf_rn(pack_donor(yc0, scale[max(ty-1,0)][tx], own), yc0, yl0);
        real yr = __fmaf_rn(pack_donor(yc1, own, scale[min(ty+1,H-1)][tx]), yc1, yl1);
        pending.dh = __fmaf_rn(dx_inv, __fadd_rn(xr, -xl), __fmul_rn(dy_inv, __fadd_rn(yr, -yl)));
        pending.bottom = bottom;
        pending.rk = rk;
        // Apply rounds both mass products before adding c2.
        pending.source = __fmul_rn(__fadd_rn(__fmul_rn(c1, old), c2), donor);
        pending.mass = __fadd_rn(__fmul_rn(c1, mass), c2);
        back = below; below = center; center = above; above = next; next = ahead;
        donor = upper; zl0 = zl1; zc0 = zc1; prev = own;
    }
    if (write)
        result[(end-1)*plane+col] = joined_finish(pending, 0.f, m, dt, ring, clamp);
}
#undef PACK_TABLE_QUALIFIER
"""


def _middle_stage(source):
    """Combine RK2's cell update with RK3's independent source fold.

    The stencil reads only q. Each thread consumes its own time-t and
    fixed values before reusing their locations for the estimate and
    folded donor. RK3 uses its own dt, and the original fixed, physics,
    lateral order of scalar_pack_fold.
    """
    begin = source.index("void scalar_pack_stage(")
    args = source.index("int frame_count)", begin)
    store = source.index("        p.out[n][idx] = __fdiv_rn(", args)
    end = source.index("\n", store)
    return (source[:args] + "int frame_count, real dt_final)"
            + source[args + len("int frame_count)"):store] + r"""        real previous = p.q0[n][idx];
        real updated = __fdiv_rn(__fadd_rn(__fmul_rn(chm0, previous), __fmul_rn(dt_eff, tend)), chm);
        real donor = __fadd_rn(previous, __fdiv_rn(__fmul_rn(dt_final, p.fix[n][idx]), chm0));
        if (p.phys[n] != nullptr)
            donor = __fadd_rn(donor, __fdiv_rn(__fmul_rn(dt_final, p.phys[n][idx]), chm0));
        if (frame >= 0 && p.lbc[n] != nullptr) {
            real edge = p.lbc[n][k * frame_count + frame];
            donor = __fadd_rn(donor, __fdiv_rn(__fmul_rn(dt_final, edge), chm0));
        }
        p.sc[n][idx] = donor;
        p.out[n][idx] = updated;""" + source[end:])


_BANDED_STAGE = r"""
// Ordered rolling RK1 and RK2. A whole block matches one activity word.
// Visit a short latitude band through all levels before the next band,
// so the neighbouring levels of all species fit together in L2.
// All loads of a cell are issued before the first one is used. Reading
// the held rate and the time-t value after the fluxes cost RK2 a third.
//
// PACK_NOTES is RK1 of a step whose filter keeps no activity record. It
// updates every cell and leaves the support of its own time-t and held
// values in start, for the RK2 of the same step.
extern "C" __global__
void scalar_pack_banded(ScalarPack p,
                        const real* __restrict__ ru, const real* __restrict__ rv,
                        const real* __restrict__ rw, const real* __restrict__ rdnw,
                        const real* __restrict__ fnm, const real* __restrict__ fnp,
                        const real* __restrict__ c1h, const real* __restrict__ c2h,
                        const real* __restrict__ mu0, const real* __restrict__ mu,
                        const real* __restrict__ msf, real dx_inv, real dy_inv, real dt_eff,
                        int nz, int ny, int nx, int spec_zone, int rings, int frame_count,
                        real dt_final, unsigned* start, const unsigned* fixed,
                        const unsigned* occ, unsigned* next)
{
    int bx = blockIdx.x, by = (int(blockIdx.z) / nz) * gridDim.y + blockIdx.y;
    int k = int(blockIdx.z) % nz, gx = gridDim.x;
    int x = bx * 32, y = by * 8, i = x + threadIdx.x, j = y + threadIdx.y;
    if (y >= ny) return;
    int b = (by * gx + bx) * nz + k;
#if PACK_NOTES
    unsigned notes = 0u;
#else
    // The post-stage flow boundary can change the first estimate within
    // spec_zone. Include those cells and their stencil reach unconditionally.
    int guard = max(rings, spec_zone + 3);
    bool boundary = x < guard || x + 32 > nx - guard || y < guard || y + 8 > ny - guard;
    unsigned mask = ~0u;
    if (!boundary) {
        // Bit 16 is TKE. Its boundary and its floor follow RK1, so its
        // words certify nothing.
        mask = (1u << 16) | start[b] | fixed[b] | occ[b] | occ[b-nz] | occ[b+nz] | occ[b-gx*nz] | occ[b+gx*nz]
             | occ[b-min(k,1)] | occ[b-min(k,2)] | occ[b+min(nz-k-1,1)] | occ[b+min(nz-k-1,2)];
    }
#endif

    unsigned bits = 0u;
    if (i < nx && j < ny) {
        int plane = ny * nx, col = j * nx + i, idx = k * plane + col;
        int frame = pack_frame_index(j, i, ny, nx, rings);
        int rx = (k * ny + j) * (nx + 1) + i, ry = (k * (ny + 1) + j) * nx + i;
        real v0 = rv[ry], v1 = rv[ry+nx], u0 = ru[rx], u1 = ru[rx+1];
        real w0 = rw[idx], w1 = rw[idx+plane], m = msf[col], rk = rdnw[k];
        real chm0 = __fadd_rn(__fmul_rn(c1h[k], mu0[col]), c2h[k]);
        real chm = __fadd_rn(__fmul_rn(c1h[k], mu[col]), c2h[k]);
        bool ring = i < spec_zone || i >= nx-spec_zone || j < spec_zone || j >= ny-spec_zone;
        bool inside = i >= 3 && i < nx-3 && j >= 3 && j < ny-3 && k >= 2 && k < nz-2;
#if !PACK_NOTES
        // A missing bit certifies positive zero (including both destinations
        // of RK2). Do not infer a zero quotient at invalid masses or winds.
        if (!(k >= 2 && k < nz-2 && chm0 >= 0x1p-126f && chm >= 0x1p-126f
              && isfinite(dt_eff) && isfinite(dt_final) && isfinite(dx_inv) && isfinite(dy_inv)
              && isfinite(chm0) && isfinite(chm) && isfinite(m) && isfinite(rk)
              && isfinite(u0) && isfinite(u1) && isfinite(v0) && isfinite(v1) && isfinite(w0) && isfinite(w1)))
            mask = ~0u;
#endif
#if PACK_MIDDLE
#pragma unroll 1
#else
#pragma unroll
#endif
        for (int n = 0; n < PACK_N; ++n) {
            unsigned bit = 1u << (p.flags[n] >> 8);
#if !PACK_NOTES
            if (!(mask & bit) && p.phys[n] == nullptr) {
                // RK2's destinations hold the time-t value and the held
                // rate, both +0 here. RK1 replaces the live value, which
                // physics may have touched since the filter.
#if !PACK_MIDDLE
                p.out[n][idx] = 0.0f;
#endif
                continue;
            }
#endif
            const real* q = p.q[n];
            real held = p.fix[n][idx];
            real previous = PACK_MIDDLE ? p.q0[n][idx] : q[idx];
            real physics = p.phys[n] != nullptr ? p.phys[n][idx] : 0.0f;
            real edge = frame >= 0 && p.lbc[n] != nullptr
                      ? p.lbc[n][k * frame_count + frame] : 0.0f;
            real tend = 0.0f;
            if (!ring) {
                real xl, xr, yl, yr, zl, zr;
                if (inside) {
                    const real* a = q + idx;
                    real center = PACK_MIDDLE ? a[0] : previous;
                    real xm1 = a[-1], xm2 = a[-2], xm3 = a[-3];
                    real xp1 = a[1], xp2 = a[2], xp3 = a[3];
                    real ym1 = a[-nx], ym2 = a[-2*nx], ym3 = a[-3*nx];
                    real yp1 = a[nx], yp2 = a[2*nx], yp3 = a[3*nx];
                    real zm1 = a[-plane], zm2 = a[-2*plane];
                    real zp1 = a[plane], zp2 = a[2*plane];
                    xl = pd_flux5(xm3, xm2, xm1, center, xp1, xp2, u0);
                    xr = pd_flux5(xm2, xm1, center, xp1, xp2, xp3, u1);
                    yl = pd_flux5(ym3, ym2, ym1, center, yp1, yp2, v0);
                    yr = pd_flux5(ym2, ym1, center, yp1, yp2, yp3, v1);
                    zl = pd_flux3(zm2, zm1, center, zp1, w0);
                    zr = pd_flux3(zm1, center, zp1, zp2, w1);
                } else {
                    xl = pack_high_x(q, u0, k, j, i, ny, nx);
                    xr = pack_high_x(q, u1, k, j, i+1, ny, nx);
                    yl = pack_high_y(q, v0, k, j, i, ny, nx);
                    yr = pack_high_y(q, v1, k, j+1, i, ny, nx);
                    zl = pd_zface_half(q, w0, k, j, i, nz, ny, nx, fnm, fnp, 3);
                    zr = pd_zface_half(q, w1, k+1, j, i, nz, ny, nx, fnm, fnp, 3);
                }
                real th = __fmaf_rn(yl-yr, dy_inv, __fmul_rn(xl-xr, dx_inv));
                tend = __fadd_rn(0.0f, __fmaf_rn(zl-zr, rk, __fmul_rn(m, th)));
            }
            tend = __fmul_rn(tend, m);
            if (frame >= 0 && p.lbc[n] != nullptr)
                tend = __fadd_rn(tend, edge);
            if (p.phys[n] != nullptr) tend = __fadd_rn(tend, physics);
            tend = __fadd_rn(tend, held);
#if PACK_NOTES
            if ((__float_as_uint(previous) | __float_as_uint(held)) != 0u) notes |= bit;
#endif
            real updated = __fdiv_rn(__fadd_rn(__fmul_rn(chm0, previous), __fmul_rn(dt_eff, tend)), chm);
#if PACK_MIDDLE
            // Fold in the original order and with RK3's dt. No other
            // thread reads this time-t cell or its fixed tendency.
            real donor = __fadd_rn(previous, __fdiv_rn(__fmul_rn(dt_final, held), chm0));
            if (p.phys[n] != nullptr)
                donor = __fadd_rn(donor, __fdiv_rn(__fmul_rn(dt_final, physics), chm0));
            if (frame >= 0 && p.lbc[n] != nullptr)
                donor = __fadd_rn(donor, __fdiv_rn(__fmul_rn(dt_final, edge), chm0));
            p.sc[n][idx] = donor;
            if (__float_as_uint(donor) != 0u) bits |= bit;
#endif
            if (__float_as_uint(updated) != 0u) bits |= bit;
            p.out[n][idx] = updated;
        }
    }
    // The next stencil needs the union across species batches. RK3
    // needs the support of both the high-order and low-order operands.
    // All lanes, including the ragged tile, participate.
#if __CUDA_ARCH__ >= 800
    bits = __reduce_or_sync(0xffffffffu, bits);
#else
    for (int s = 16; s; s >>= 1) bits |= __shfl_down_sync(0xffffffffu, bits, s);
#endif
    if (threadIdx.x == 0 && bits) atomicOr(next + b, bits);
#if PACK_NOTES
#if __CUDA_ARCH__ >= 800
    notes = __reduce_or_sync(0xffffffffu, notes);
#else
    for (int s = 16; s; s >>= 1) notes |= __shfl_down_sync(0xffffffffu, notes, s);
#endif
    if (threadIdx.x == 0 && notes) atomicOr(start + b, notes);
#endif
}
"""

#: The bit of the row that stands outside the activity record: TKE, always updated.
_ALWAYS = 16


_SWEEP_ROWS_R5 = 16

_R5_RK3_CUDA = r"""
extern "C" __global__
void scalar_pack_fold_r5(ScalarPack p,
                         const real* __restrict__ c1h, const real* __restrict__ c2h,
                         const real* __restrict__ mu0, real dt_eff,
                         int nz, int ny, int nx, int rings, int frame_count, int spec_zone,
                         const unsigned* __restrict__ occ_q0,
                         const unsigned* __restrict__ occ_fix,
                         const unsigned* __restrict__ occ_live)
{
    int i = blockIdx.x * 32 + threadIdx.x;
    int j = blockIdx.y * 8 + threadIdx.y;
    int k = blockIdx.z;
    int bidx = (blockIdx.y * gridDim.x + blockIdx.x) * nz + k;
    unsigned src_m = occ_q0[bidx] | occ_fix[bidx];
    unsigned live_m = occ_live[bidx];
    int x0 = blockIdx.x * 32, y0 = blockIdx.y * 8;
    bool block_ring = (x0 < rings) || (x0 + 31 >= nx - rings) || (y0 < rings) || (y0 + 7 >= ny - rings);
    bool flow_ring = (x0 < spec_zone) || (x0 + 31 >= nx - spec_zone) || (y0 < spec_zone) || (y0 + 7 >= ny - spec_zone);
    bool valid = (i < nx && j < ny && k < nz);
    int idx = valid ? ((k * ny + j) * nx + i) : 0;
    unsigned act_mask = 0u;
    unsigned live_out = 0u;
#pragma unroll
    for (int n = 0; n < PACK_N; ++n) {
        unsigned bit = (unsigned)(p.flags[n] >> 8);
        if (live_m & (1u << bit)) live_out |= (1u << n);
        if (((src_m & (1u << bit)) != 0u) || (p.phys[n] != nullptr)
                || (block_ring && p.lbc[n] != nullptr))
            act_mask |= (1u << n);
    }
    if (!act_mask && !flow_ring) {
        if (valid) {
#pragma unroll
            for (int n = 0; n < PACK_N; ++n) p.out[n][idx] = 0.0f;
        }
        if (threadIdx.x == 0 && threadIdx.y == 0) p.sc[0][bidx] = (real)live_out;
        return;
    }
    real chm0 = (valid && act_mask) ? __fadd_rn(__fmul_rn(c1h[k], mu0[j * nx + i]), c2h[k]) : 1.0f;
    int frame = (valid && act_mask && block_ring) ? pack_frame_index(j, i, ny, nx, rings) : -1;
    unsigned fold_bits = 0u;
#pragma unroll
    for (int n = 0; n < PACK_N; ++n) {
        if (!valid) continue;
        if (flow_ring && __float_as_uint(p.q[n][idx]) != 0u) fold_bits |= (1u << n);
        if (!(act_mask & (1u << n))) {
            p.out[n][idx] = 0.0f;
            continue;
        }
        real v = p.q0[n][idx];
        if (p.fix[n] != nullptr) v = __fadd_rn(v, __fdiv_rn(__fmul_rn(dt_eff, p.fix[n][idx]), chm0));
        if (p.phys[n] != nullptr) v = __fadd_rn(v, __fdiv_rn(__fmul_rn(dt_eff, p.phys[n][idx]), chm0));
        if (frame >= 0 && p.lbc[n] != nullptr)
            v = __fadd_rn(v, __fdiv_rn(__fmul_rn(dt_eff, p.lbc[n][k * frame_count + frame]), chm0));
        p.out[n][idx] = v;
        if (__float_as_uint(v) != 0u) fold_bits |= (1u << n);
    }
    __shared__ unsigned sh_f[8];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        fold_bits |= __shfl_down_sync(0xffffffffu, fold_bits, o);
    if (threadIdx.x == 0) sh_f[threadIdx.y] = fold_bits;
    __syncthreads();
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        unsigned bits = live_out;
#pragma unroll
        for (int w = 0; w < 8; ++w) bits |= sh_f[w];
        p.sc[0][bidx] = (real)bits;
    }
}

#if __CUDA_ARCH__ >= 700
#define PACK_R5_QUALIFIER const __grid_constant__
#else
#define PACK_R5_QUALIFIER const
#endif
extern "C" __global__
void scalar_pack_sweep_nz(PACK_R5_QUALIFIER PACK_LIMITER_ARGUMENTS,
                          unsigned short* __restrict__ span_out)
{
    constexpr int H = PACK_SWEEP_ROWS_R5;
    __shared__ real low[H+1][32], cor[H+1][32], scale[H+2][32];
    __shared__ int first, stop;
    int tx = threadIdx.x, ty = threadIdx.y;
    int x0 = blockIdx.x * 29, y0 = (blockIdx.y / PACK_N) * (H - 3);
    int i = x0 + tx - 1, j = y0 + ty - 1;
    bool active = unsigned(i) < unsigned(nx) && unsigned(j) < unsigned(ny);
    bool west = active && i >= 1, south = active && j >= 1;
    bool interior = west && south && i < nx - 1 && j < ny - 1;
    bool ring = i < spec_zone || i >= nx - spec_zone || j < spec_zone || j >= ny - spec_zone;
    bool write = active && tx > 0 && tx < 30 && ty > 0 && ty < H - 2;
    int n = blockIdx.y % PACK_N;
    const real* __restrict__ q = p.q[n];
    const real* __restrict__ q0 = p.q0[n];
    real* __restrict__ result = p.out[n];
    bool clamp = p.flags[n] & 1;
    int col = active ? j * nx + i : 0, plane = ny * nx;

    if (tx == 0 && ty == 0) { first = nz; stop = 0; }
    __syncthreads();
    int bx = max(x0 - 4, 0) / 32 + ty % 3;
    int by = max(y0 - 4, 0) / 8 + ty / 3;
    if (ty < 12 && bx * 32 < nx && by * 8 < ny && bx * 32 <= x0 + 32 && by * 8 <= y0 + H) {
        const real* flags = p.sc[0] + (by * ((nx + 31) / 32) + bx) * nz;
        unsigned lo = __ballot_sync(0xffffffffu, tx < nz && ((int)flags[tx] & (1 << n)));
        unsigned hi = __ballot_sync(0xffffffffu, tx + 32 < nz && ((int)flags[tx + 32] & (1 << n)));
        if (tx == 0 && (lo | hi)) {
            atomicMin(&first, lo ? __ffs(lo) - 1 : __ffs(hi) + 31);
            atomicMax(&stop, hi ? 64 - __clz(hi) : 32 - __clz(lo));
        }
    }
    __syncthreads();
    int begin = stop ? max(first - 3, 0) : 0;
    int end = stop ? min(stop + 3, nz) : 0;
    if (tx == 0 && ty == 0)
        span_out[blockIdx.y * gridDim.x + blockIdx.x] = (unsigned short)((begin << 8) | end);
    if (!end) return;

    real m = msf[col], mass = mut[col], old = mu_old[col];
    real xm = west ? mass + mut[col - 1] : 1.0f;
    real ym = south ? mass + mut[col - nx] : 1.0f;
    real dxm = west ? (dx * 2.0f) / (m + msf[col - 1]) : dx;
    real dym = south ? (dy * 2.0f) / (m + msf[col - nx]) : dy;
    real inv_dt = 1.0f / dt;
    real zl0 = 0.0f, zc0 = 0.0f, prev = 1.0f;
    real below_q = 0.0f, center = q[begin * plane + col];
    real above = nz > begin + 1 ? q[(begin + 1) * plane + col] : 0.0f;
    real donor = q0[begin * plane + col];
    PackPending pending;
#pragma unroll 1
    for (int k = begin; k < end; ++k) {
        int idx = k * plane + col;
        real c1 = c1h[k], c2 = c2h[k], rk = rdnw[k];
        real yl0 = 0.0f, yc0 = 0.0f;
        if (south) {
            PackFace yf = pack_face(rv[I3(k,j,i,ny+1,nx)], c1 * 0.5f * ym + c2, dym, dt, inv_dt);
            pack_flux_y(q, q0, yf, k, j, i, ny, nx, &yl0, &yc0);
        }
        low[ty][tx] = yl0;
        cor[ty][tx] = yc0;
        real xl0 = 0.0f, xc0 = 0.0f;
        if (west) {
            PackFace xf = pack_face(ru[I3(k,j,i,ny,nx+1)], c1 * 0.5f * xm + c2, dxm, dt, inv_dt);
            pack_flux_x(q, q0, xf, k, j, i, ny, nx, &xl0, &xc0);
        }
        real xl1 = __shfl_down_sync(0xffffffffu, xl0, 1);
        real xc1 = __shfl_down_sync(0xffffffffu, xc0, 1);
        real zl1 = 0.0f, zc1 = 0.0f;
        real next_q = k + 2 < nz ? q[idx + 2 * plane] : 0.0f;
        if (k + 1 < nz) {
            real upper = q0[idx + plane];
            real v = rw[idx + plane];
            PackFace zf = pack_face(v, c1h[k + 1] * mass + c2h[k + 1], 2.0f / (rdnw[k + 1] + rk), dt, inv_dt);
            zl1 = zf.scale * flux_upwind(donor, upper, zf.cr);
            real high = k == 0 || k == nz - 2 ? v * (fnm[k + 1] * above + fnp[k + 1] * center)
                                               : pd_flux3(below_q, center, above, next_q, v);
            zc1 = high - zl1;
        }
        __syncthreads();
        real yl1 = low[min(ty + 1, H - 1)][tx], yc1 = cor[min(ty + 1, H - 1)][tx];
        real dh = __fmul_rn(dx_inv, xl1 - xl0) + __fmul_rn(dy_inv, yl1 - yl0);
        real dz = __fmul_rn(rk, zl1 - zl0);
        real m2 = m * m;
        real loss = __fmaf_rn(m, dz, __fmul_rn(m2, dh));
        real ph_low = __fmaf_rn(c1 * old + c2, donor, -__fmul_rn(dt, loss));
        real xout = fmaxf(0.0f, xc1) - fminf(0.0f, xc0);
        real yout = fmaxf(0.0f, yc1) - fminf(0.0f, yc0);
        real zout = fminf(0.0f, zc1) - fmaxf(0.0f, zc0);
        real horiz = __fmaf_rn(dx_inv, xout, __fmul_rn(dy_inv, yout));
        real fo = dt * __fmaf_rn(m2, horiz, __fmul_rn(m * rk, zout));
        real own = interior && fo > ph_low ? fminf(1.0f, fmaxf(0.0f, ph_low / (fo + 1e-20f))) : 1.0f;
        scale[ty + 1][tx] = own;
        real below = pack_donor(zc0, own, prev);
        if (write && k > begin)
            result[idx - plane] = pack_finish(pending, below, zc0, m, dx_inv, dy_inv, dt, ring, clamp);
        __syncthreads();
        real x_l = pack_donor(xc0, __shfl_up_sync(0xffffffffu, own, 1), own);
        real x_r = pack_donor(xc1, own, __shfl_down_sync(0xffffffffu, own, 1));
        real y_l = pack_donor(yc0, scale[max(ty, 1)][tx], own);
        real y_r = pack_donor(yc1, own, scale[min(ty + 2, H)][tx]);
        pending.low = __fmaf_rn(-m, dh, -dz);
        pending.x = __fmaf_rn(x_r, xc1, -__fmul_rn(x_l, xc0));
        pending.y = __fmaf_rn(y_r, yc1, -__fmul_rn(y_l, yc0));
        pending.z = __fmul_rn(below, zc0);
        pending.source = __fmul_rn(__fadd_rn(__fmul_rn(c1, old), c2), donor);
        pending.mass = __fadd_rn(__fmul_rn(c1, mass), c2);
        pending.rk = rk;
        below_q = center; center = above; above = next_q;
        donor = k + 1 < nz ? q0[idx + plane] : 0.0f;
        zl0 = zl1; zc0 = zc1; prev = own;
    }
    if (write)
        result[(end - 1) * plane + col] = pack_finish(pending, 1.0f, 0.0f, m, dx_inv, dy_inv, dt, ring, clamp);
}
#undef PACK_R5_QUALIFIER

extern "C" __global__
void scalar_pack_copy_span(ScalarPack p, const unsigned short* __restrict__ span_in,
                           int sw_gx, int sw_h3, int nz, int ny, int nx)
{
    int tx = threadIdx.x, ty = threadIdx.y;
    int x0 = blockIdx.x * 32, y0 = blockIdx.y * 8;
    int i = x0 + tx, j = y0 + ty, k = blockIdx.z;
    __shared__ unsigned sm[PACK_N][2][3];
    __shared__ unsigned any_act;
    if (tx == 0 && ty == 0) any_act = 0u;
    __syncthreads();
    int sx0 = x0 / 29, sy0 = y0 / sw_h3;
    int tid = ty * 32 + tx;
    if (tid < PACK_N * 6) {
        int n = tid / 6, r = tid % 6;
        int dsy = r / 3, dsx = r % 3;
        int sx = sx0 + dsx, sy = sy0 + dsy;
        unsigned act = 0u;
        if (sx < sw_gx && sy * sw_h3 < ny && sx * 29 <= x0 + 31 && sy * sw_h3 <= y0 + 7) {
            unsigned short spv = span_in[(sy * PACK_N + n) * sw_gx + sx];
            int b = spv >> 8, e = spv & 0xff;
            if (k >= b && k < e) { act = 1u; atomicOr(&any_act, 1u); }
        }
        sm[n][dsy][dsx] = act;
    }
    __syncthreads();
    if (!any_act || i >= nx || j >= ny || k >= nz) return;
    int dsy = (j / sw_h3) - sy0;
    int dsx = (i / 29) - sx0;
    int idx = (k * ny + j) * nx + i;
#pragma unroll
    for (int n = 0; n < PACK_N; ++n) {
        if (sm[n][dsy][dsx]) p.out[n][idx] = p.q[n][idx];
    }
}
"""

_SPARSE_COPY_TILE = r"""
extern "C" __global__
void scalar_pack_copy_tile(ScalarPack p, int nz, int ny, int nx)
{
    int tx = threadIdx.x, ty = threadIdx.y;
    int i = blockIdx.x * 31 + tx, j = blockIdx.y * 7 + ty, k = blockIdx.z;
    if (tx >= 31 || ty >= 7 || i >= nx || j >= ny || k >= nz) return;
    const unsigned* occ_tile = reinterpret_cast<const unsigned*>(p.sc[0]);
    unsigned mask = occ_tile[(blockIdx.y * gridDim.x + blockIdx.x) * nz + k];
    if (!mask) return;
    int idx = (k * ny + j) * nx + i;
#pragma unroll
    for (int n = 0; n < PACK_N; ++n) {
        if (mask & (1u << (unsigned)(p.flags[n] >> 8)))
            p.out[n][idx] = p.q[n][idx];
    }
}
"""


def _sparse_stage(source: str) -> str:
    """Skip empty 31 x 7 x 1 tiles in ordered h5/v3 scalar_pack_stage using
    32 x 8 x 1 exact-zero occupancy bitmaps (preserving even -0.0f), with early
    CTA exit before velocity loads and live occupancy output for RK2/RK3."""
    anchor_head = (
        "    constexpr int vorder = 3; __shared__ real sy[PACK_N][9][32];\n"
        "    int tx = threadIdx.x, ty = threadIdx.y;\n"
        "    int i = blockIdx.x * 31 + tx, j = blockIdx.y * 7 + ty, k = blockIdx.z;"
    )
    new_head = r"""    constexpr int vorder = 3; __shared__ real sy[PACK_N][9][32];
    __shared__ unsigned sh_qmask, sh_smask;
    int tx = threadIdx.x, ty = threadIdx.y;
    int x0 = blockIdx.x * 31, y0 = blockIdx.y * 7;
    int i = x0 + tx, j = y0 + ty, k = blockIdx.z;
    int gx32 = (nx + 31) >> 5, gy8 = (ny + 7) >> 3;
    int gx31 = (nx + 30) / 31, gy7 = (ny + 6) / 7;
    int nblk = max(gx32 * gy8, gx31 * gy7) * nz;
    unsigned* occ_base = reinterpret_cast<unsigned*>(p.sc[0]);
    bool rk1_mode = (p.flags[0] & 2) != 0;
    const unsigned* occ_st = rk1_mode ? occ_base : (occ_base + 2 * nblk);
    const unsigned* occ_q0 = occ_base;
    const unsigned* occ_fx = occ_base + nblk;
    if (tx == 0 && ty == 0) { sh_qmask = 0u; sh_smask = 0u; }
    __syncthreads();
    {
        int tid_b = ty * 32 + tx;
        if (tid_b < 45) {
            int dk = (tid_b / 9) - 2;
            int rem = tid_b % 9;
            int dby = rem / 3, dbx = rem % 3;
            int bx = max(x0 - 3, 0) / 32 + dbx;
            int by = max(y0 - 3, 0) / 8 + dby;
            int kk = k + dk;
            if (kk >= 0 && kk < nz && bx < gx32 && by < gy8
                && bx * 32 <= x0 + 33 && by * 8 <= y0 + 9) {
                unsigned w = occ_st[(by * gx32 + bx) * nz + kk];
                if (w) atomicOr(&sh_qmask, w);
            }
        } else if (tid_b < 49) {
            int s = tid_b - 45;
            int dbx = s & 1, dby = s >> 1;
            int bx = (x0 >> 5) + dbx;
            int by = (y0 >> 3) + dby;
            if (k < nz && bx < gx32 && by < gy8
                && bx * 32 <= x0 + 30 && by * 8 <= y0 + 6) {
                int bidx = (by * gx32 + bx) * nz + k;
                unsigned w = occ_q0[bidx] | occ_fx[bidx];
                if (w) atomicOr(&sh_smask, w);
            }
        }
    }
    __syncthreads();
    bool flow_ring = !rk1_mode && ((x0 < spec_zone + 3) || (x0 + 30 >= nx - spec_zone - 3)
                                || (y0 < spec_zone + 3) || (y0 + 6 >= ny - spec_zone - 3));
    unsigned qmask = flow_ring ? 0xffffffffu : sh_qmask, smask = sh_smask;
    bool block_ring = (x0 < rings) || (x0 + 30 >= nx - rings) || (y0 < rings) || (y0 + 6 >= ny - rings);
    unsigned b_qact = 0u, b_sact = 0u;
#pragma unroll
    for (int n = 0; n < PACK_N; ++n) {
        unsigned bit = (unsigned)(p.flags[n] >> 8);
        if ((qmask & (1u << bit)) || (n == 0 && rate != nullptr)) b_qact |= (1u << n);
        if ((smask & (1u << bit)) || (p.phys[n] != nullptr) || (block_ring && p.lbc[n] != nullptr)) b_sact |= (1u << n);
    }
    if ((b_qact | b_sact) == 0u) return;"""
    if source.count(anchor_head) != 1:
        raise ValueError("scalar_pack_stage sparse head anchor changed")
    source = source.replace(anchor_head, new_head, 1)

    old_y = """    bool south = active && j >= 1;
    real v0 = south ? rv[I3(k, j, i, ny + 1, nx)] : 0.0f;
    constexpr bool edge = false;
    real v1 = edge ? rv[I3(k, j + 1, i, ny + 1, nx)] : 0.0f;
#pragma unroll
    for (int n = 0; n < PACK_N; ++n) {
        sy[n][ty][tx] = south ? pack_high_y(p.q[n], v0, k, j, i, ny, nx) : 0.0f;
        if (ty == 7) sy[n][8][tx] = edge ? pack_high_y(p.q[n], v1, k, j + 1, i, ny, nx) : 0.0f;
    }
    __syncthreads();

    bool west = active && i >= 1;
    real u0 = west ? ru[I3(k, j, i, ny, nx + 1)] : 0.0f;"""
    new_y = """    bool south = active && j >= 1;
    if (b_qact) {
        real v0 = south ? rv[I3(k, j, i, ny + 1, nx)] : 0.0f;
#pragma unroll
        for (int n = 0; n < PACK_N; ++n) {
            if (b_qact & (1u << n)) {
                sy[n][ty][tx] = south ? pack_high_y(p.q[n], v0, k, j, i, ny, nx) : 0.0f;
                if (ty == 7) sy[n][8][tx] = 0.0f;
            }
        }
        __syncthreads();
    }

    bool west = active && i >= 1;
    real u0 = (b_qact && west) ? ru[I3(k, j, i, ny, nx + 1)] : 0.0f;"""
    if source.count(old_y) != 1:
        raise ValueError("scalar_pack_stage sparse y anchor changed")
    source = source.replace(old_y, new_y, 1)

    old_w = """        w0 = rw[idx];
        w1 = rw[IDX3(k + 1, j, i)];"""
    new_w = """        if (b_qact) {
            w0 = rw[idx];
            w1 = rw[IDX3(k + 1, j, i)];
        }"""
    if source.count(old_w) != 1:
        raise ValueError("scalar_pack_stage sparse w anchor changed")
    source = source.replace(old_w, new_w, 1)

    old_x = """#pragma unroll
    for (int n = 0; n < PACK_N; ++n) {
        const real* q = p.q[n];
        real fx_l = west ? pack_high_x(q, u0, k, j, i, ny, nx) : 0.0f;
        real fx_r = __shfl_down_sync(0xffffffffu, fx_l, 1);
        if (last) fx_r = pack_high_x(q, u1, k, j, i + 1, ny, nx);
        if (!active || tx == 31 || ty == 7) continue;"""
    new_x = """    unsigned out_bits = 0u;
#pragma unroll
    for (int n = 0; n < PACK_N; ++n) {
        unsigned bit = (unsigned)(p.flags[n] >> 8);
        if (!(b_qact & (1u << n))) {
            if (!(b_sact & (1u << n)) || !active || tx == 31 || ty == 7) continue;
            real tend = 0.0f;
            if (frame >= 0 && p.lbc[n] != nullptr)
                tend = __fadd_rn(tend, p.lbc[n][(int)k * frame_count + frame]);
            if (p.phys[n] != nullptr) tend = __fadd_rn(tend, p.phys[n][idx]);
            if (p.fix[n] != nullptr) tend = __fadd_rn(tend, p.fix[n][idx]);
            real out_v = __fdiv_rn(__fadd_rn(__fmul_rn(chm0, p.q0[n][idx]), __fmul_rn(dt_eff, tend)), chm);
            p.out[n][idx] = out_v;
            if (__float_as_uint(out_v) != 0u) out_bits |= (1u << bit);
            continue;
        }
        const real* q = p.q[n];
        real fx_l = west ? pack_high_x(q, u0, k, j, i, ny, nx) : 0.0f;
        real fx_r = __shfl_down_sync(0xffffffffu, fx_l, 1);
        if (last) fx_r = pack_high_x(q, u1, k, j, i + 1, ny, nx);
        if (!active || tx == 31 || ty == 7) continue;"""
    if source.count(old_x) != 1:
        raise ValueError("scalar_pack_stage sparse x anchor changed")
    source = source.replace(old_x, new_x, 1)

    old_store = """#else
        p.out[n][idx] = __fdiv_rn(__fadd_rn(__fmul_rn(chm0, p.q0[n][idx]), __fmul_rn(dt_eff, tend)), chm);
#endif
    }
}"""
    new_store = """#else
        real out_v = __fdiv_rn(__fadd_rn(__fmul_rn(chm0, p.q0[n][idx]), __fmul_rn(dt_eff, tend)), chm);
        p.out[n][idx] = out_v;
        if (__float_as_uint(out_v) != 0u) out_bits |= (1u << bit);
#endif
    }
    __shared__ unsigned sh_o0[8], sh_o1[8];
    if (ty < 7 && k < nz) {
        int bx0 = x0 >> 5;
        int bx1 = min(x0 + 30, nx - 1) >> 5;
        unsigned my_b = (active && tx < 31) ? out_bits : 0u;
        int my_bx = i >> 5;
        unsigned m0 = (my_bx == bx0) ? my_b : 0u;
        unsigned m1 = (my_bx == bx1) ? my_b : 0u;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            m0 |= __shfl_down_sync(0xffffffffu, m0, o);
            m1 |= __shfl_down_sync(0xffffffffu, m1, o);
        }
        if (tx == 0) {
            sh_o0[ty] = (j < ny) ? m0 : 0u;
            sh_o1[ty] = (j < ny) ? m1 : 0u;
        }
    }
    __syncthreads();
    if (ty == 0 && tx == 0 && k < nz) {
        int bx0 = x0 >> 5;
        int bx1 = min(x0 + 30, nx - 1) >> 5;
        int by0 = y0 >> 3;
        int by1 = min(y0 + 6, ny - 1) >> 3;
        unsigned b00 = 0u, b01 = 0u, b10 = 0u, b11 = 0u;
#pragma unroll
        for (int r = 0; r < 7; ++r) {
            int rby = (y0 + r) >> 3;
            if (rby == by0) { b00 |= sh_o0[r]; b01 |= sh_o1[r]; }
            else            { b10 |= sh_o0[r]; b11 |= sh_o1[r]; }
        }
        unsigned* occ_live_out = rk1_mode ? (occ_base + 2 * nblk) : (occ_base + 4 * nblk);
        if (b00) atomicOr(occ_live_out + (by0 * gx32 + bx0) * nz + k, b00);
        if (bx1 != bx0 && b01) atomicOr(occ_live_out + (by0 * gx32 + bx1) * nz + k, b01);
        if (by1 != by0 && b10) atomicOr(occ_live_out + (by1 * gx32 + bx0) * nz + k, b10);
        if (by1 != by0 && bx1 != bx0 && b11) atomicOr(occ_live_out + (by1 * gx32 + bx1) * nz + k, b11);
        if (!rk1_mode) {
            unsigned tw = 0u;
            unsigned act_b = b_qact | b_sact;
#pragma unroll
            for (int n = 0; n < PACK_N; ++n) {
                if (act_b & (1u << n)) tw |= (1u << (unsigned)(p.flags[n] >> 8));
            }
            if (tw) {
                unsigned* occ_tile = occ_base + 3 * nblk;
                atomicOr(occ_tile + (blockIdx.y * gridDim.x + blockIdx.x) * nz + k, tw);
            }
        }
    }
}"""
    if source.count(old_store) != 1:
        raise ValueError("scalar_pack_stage sparse store anchor changed")
    source = source.replace(old_store, new_store, 1)
    return source + _SPARSE_COPY_TILE


# Visit all vertical levels in a narrow horizontal band before moving
# north. The order of lanes inside a 31 x 7 face tile does not change.
_DENSE_ROWS = 10


def _dense_grid(tile_grid):
    x, rows, levels = tile_grid
    groups = (rows + _DENSE_ROWS - 1) // _DENSE_ROWS
    if groups <= 1 or groups > 65535 or levels * _DENSE_ROWS > 65535:
        return None
    return x, levels * _DENSE_ROWS, groups


def _dense_stage_source(source):
    """Permute block coordinates only. Each valid block keeps all 256 lanes."""
    a = source.index("void scalar_pack_stage(")
    b = source.index("\n}", a)
    stage = source[a:b]
    origin = "j = blockIdx.y * 7 + ty, k = blockIdx.z;"
    if stage.count(origin) != 1:
        raise ValueError("scalar_pack_stage face-tile layout changed")
    band = f"""j = (blockIdx.z * {_DENSE_ROWS} + blockIdx.y % {_DENSE_ROWS}) * 7 + ty,
        k = blockIdx.y / {_DENSE_ROWS};
    if (j - ty >= ny) return;"""
    return source[:a] + stage.replace(origin, band) + source[b:]


def _dense_enabled():
    import os
    from gpuwm.core import regional_speed as speed
    return (os.environ.get("GPUWM_DENSE_SCALAR_BANDS", "1") == "1"
            and speed.fast_defaults_active() and speed._mode_now() == "fast"
            and not speed.wrf_exact_requested() and not speed._adjoint_attached())


def _storm_stage_columns(state, cfg, final):
    """Local output area. Keep input strides and every stencil lane."""
    if (not getattr(state, "_tile_buffer", False) or cfg.mp_physics != 18
            or cfg.spec_zone != 1 or cfg.time_step_sound <= 0
            or (cfg.h_sca_adv_order, cfg.h_mom_adv_order) != (5, 5)
            or not _dense_enabled()):
        return None
    from gpuwm.core.nssl2_window import active_columns
    # The final sweep feeds local MP and the two-column gust halo.
    # Before RK3 keep its acoustic reach, one more face for CQ, one
    # staggered point and one boundary cell. This also covers the four
    # cells needed for the limiter, including its donor's far face.
    radius = 2 if final else 2 + cfg.time_step_sound + 3
    return active_columns(state, cfg, radius)


def _banded_grid(grid, box):
    """Fixed activity blocks, with the last latitude band padded."""
    gx, gy, nz = grid
    origin = ()
    band = 20
    if box is not None:
        bx, by = box.x // 32, box.y // 8
        past_y = (box.y + box.height + 7) // 8
        gx = (box.x + box.width + 31) // 32 - bx
        gy = past_y - by
        band = min(band, gy)
        origin = (np.int32(bx), np.int32(by), np.int32(past_y))
    return (gx, band, ((gy + band - 1) // band) * nz), origin


def _sweep_grid(box, height, count):
    return ((box.width + 28) // 29, -(-box.height // (height - 3)) * count, 1)


def _window_source(source, final):
    # Move entire face blocks, including the helper lanes. A partial high
    # block may still write unused halo columns, never past the old bounds.
    if final:
        head = "void scalar_pack_sweep(PACK_TABLE_QUALIFIER PACK_LIMITER_ARGUMENTS)"
        coords = "int i = blockIdx.x * 29 + tx - 1, j = (blockIdx.y / PACK_N) * (H-3) + ty - 1;"
    else:
        head = "void scalar_pack_stage(ScalarPack p,"
        coords = "int i = blockIdx.x * 31 + tx, j = blockIdx.y * 7 + ty, k = blockIdx.z;"
    if source.count(head) != 1:
        raise RuntimeError("unexpected scalar block signature")
    start = source.index(head)
    body = source[start:source.index("\n}", start)]
    if body.count(coords) != 1:
        raise RuntimeError("unexpected scalar block coordinates")
    moved = head.replace("(", "(int origin_x, int origin_y, ", 1)
    xy = coords.replace("i = ", "i = origin_x + ").replace("j = ", "j = origin_y + ")
    return source.replace(body, body.replace(head, moved).replace(coords, xy), 1)


def _activity_unit(stage, count, *, middle=False, sweep=False, window=False, noted=False):
    """Direct compiler inputs shared by the ordered loader and early predictions."""
    from gpuwm.core.dycore_fast import FAST_UNIT_OPTIONS
    from gpuwm.core.regional_speed import _replace_exact

    if sweep:
        variant = "rolling"
        registers = 56
        body = _checked_sweep()
        if window:
            # Keep the certificate launch-relative, but test the shifted stencil.
            body = _replace_exact(_window_source(body, True), (
                ("int x0 = blockIdx.x * 29, y0 = (blockIdx.y / PACK_N) * (H-3);",
                 "int x0 = origin_x + blockIdx.x * 29, y0 = origin_y + (blockIdx.y / PACK_N) * (H-3);"),
                # Only active writers reach this store. Avoid spilling col across the loop.
                ("result[(end-1)*plane+col]", "result[((end-1)*ny+j)*nx+i]"),
            ), "rolling sweep window")
        source = (stage + "\n#define PACK_ROLLING 1\n"
                  + f"\n#define PACK_SWEEP_ROWS {_sweep_rows(3)}\n#define PACK_OCCUPIED 1\n" + body)
    else:
        variant = "note0" if noted else f"band{int(middle)}"
        registers = 48
        body = _BANDED_STAGE
        if window:
            body = _replace_exact(body, (
                ("void scalar_pack_banded(ScalarPack p,",
                 "void scalar_pack_banded(int first_x, int first_y, int past_y, ScalarPack p,"),
                ("int bx = blockIdx.x, by = (int(blockIdx.z) / nz) * gridDim.y + blockIdx.y;",
                 "int bx = first_x + blockIdx.x, by = first_y + (int(blockIdx.z) / nz) * gridDim.y + blockIdx.y;"),
                ("gx = gridDim.x;", "gx = (nx + 31) / 32;"),
                ("if (y >= ny) return;", "if (by >= past_y) return;"),
            ), "banded stage window")
        source = stage + f"\n#define PACK_MIDDLE {int(middle)}\n#define PACK_NOTES {int(noted)}\n" + body
    name = f"scalar_pack[{count},{variant}{',window' if window else ''}]"
    return name, source, FAST_UNIT_OPTIONS + (f"-DPACK_N={count}", f"-maxrregcount={registers}")


@by_card()
def _kernel(name: str, count: int, weno: bool = False, order: int = 0, ordered=False, occupied=False, sparse_stage=False, r5_rk3=False, *, dense=False, window=False, ring_rate=False):
    """A batch of ``count`` scalars, ``order`` zero for the generic layout, ``weno`` with WRF's WENO fluxes for the last
    stage of options 3 and 4 (gpuwm.core.advection.WENO_SCALAR_TIER)."""
    import cupy as cp    # here, so that a host without CuPy can read unit_source
    joined = name.startswith("scalar_pack_joined_")
    if joined and ring_rate:
        raise ValueError("no joined pass forms the ring's rate")
    rolling_sweep = name == "scalar_pack_rolling_sweep"
    if rolling_sweep:
        name = "scalar_pack_sweep"
    noted = name == "scalar_pack_banded_noted"
    banded = noted or name in ("scalar_pack_banded_first", "scalar_pack_banded_middle")
    middle = name in ("scalar_pack_middle", "scalar_pack_banded_middle")
    if banded:
        name = "scalar_pack_banded"
    elif middle:
        name = "scalar_pack_stage"
    key = (int(cp.cuda.Device().id), count, bool(weno), order, ordered, occupied,
           middle, bool(sparse_stage), bool(r5_rk3), banded, rolling_sweep, dense, window, bool(ring_rate), joined, noted)
    module = _UNITS.get(key)
    if module is None:
        with _LOCK:
            module = _UNITS.get(key)
            if module is None:
                from gpuwm.core.advection import WENO_SCALAR_TIER
                from gpuwm.core.dycore_fast import FAST_UNIT_OPTIONS
                from gpuwm.core.kernels import _load_module_preserving_subnormals
                tier = tuple(f"-D{define}={value}" for define, value in WENO_SCALAR_TIER) if weno else ()
                source = unit_source()
                if ordered:
                    source = _ordered_fluxes(source)
                    if order == 5:
                        source = _ordered_fifth_stage(source)
                    elif ring_rate:
                        source = _ordered_ring_rate(source)
                if order:
                    source = _face_tiles(source, order)
                if banded or rolling_sweep:
                    unit = _activity_unit(source, count, middle=middle, sweep=rolling_sweep, window=window, noted=noted)
                    module = _UNITS[key] = _load_module_preserving_subnormals(*unit)
                    return module.get_function(name)
                if middle:
                    source = _middle_stage(source)
                if dense:
                    source = _dense_stage_source(source)
                if sparse_stage:
                    source = _sparse_stage(source)
                sweep = ordered and order in (3, 5) and count <= LIMITER_MAX
                if joined:
                    if occupied:
                        source = _mark_occupied(source, joined=True)
                    source += f"\n#define PACK_OCCUPIED {int(occupied)}\n" + _JOINED_CUDA
                if sweep:
                    if occupied:
                        source = _mark_occupied(source)
                    source += (f"\n#define PACK_SWEEP_ROWS {_sweep_rows(order)}\n#define PACK_OCCUPIED {int(occupied)}\n"
                               + (_fifth_order_sweep() if order == 5 else _ORDERED_SWEEP))
                    if r5_rk3:
                        source += f"\n#define PACK_SWEEP_ROWS_R5 {_SWEEP_ROWS_R5}\n" + _R5_RK3_CUDA
                # Large ordered packs only use the unlimited stage and
                # copy. With 48 registers a 256-thread CTA leaves room
                # for a fifth resident CTA on SM120.
                registers = REGISTERS
                if sweep:
                    registers = 64 if r5_rk3 or order == 5 else 56
                elif ordered and count > LIMITER_MAX:
                    registers = 48
                variant = ",dense" if dense else ""
                if joined:
                    variant = ",joined" + variant
                if window:
                    source = _window_source(source, name == "scalar_pack_sweep")
                    variant += ",window"
                if ring_rate:
                    variant += ",rate"
                module = _UNITS[key] = _load_module_preserving_subnormals(
                    f"scalar_pack[{count}{',weno' if weno else ''}{',sp' if sparse_stage else ''}"
                    f"{',r5' if r5_rk3 else ''}{variant}]", source,
                    FAST_UNIT_OPTIONS + (f"-DPACK_N={count}", f"-maxrregcount={registers}") + tier)
    return module.get_function(name)


# Neighbours in shared memory, filled once a level: 14.3 to 13.5 ms for 157 scalars of 200x160x49 on an RTX 5070 Ti. 64 registers
# keep two blocks on a processor; with 96 only one fits and it is slower than reading each face from global memory.
_PLANES_SWEEP = r"""
#ifndef PLANES_VORDER
#define PLANES_VORDER 5
#endif

#ifndef PLANES_VALUES
#define PLANES_VALUES

static __device__ __forceinline__
real planes_high_x(real qm3, real qm2, real qm1, real q0, real qp1, real qp2,
                  real vel, int f, int nx)
{
    int d = min(f, nx - f);
    if (d == 1)
        return 0.5f * vel * (q0 + qm1);
    if (d == 2)
        return pd_flux3h(qm2, qm1, q0, qp1, vel);
    return pd_flux5(qm3, qm2, qm1, q0, qp1, qp2, vel);
}

static __device__ __forceinline__
real planes_high_y(real qm3, real qm2, real qm1, real q0, real qp1, real qp2,
                  real vel, int g, int ny)
{
    int d = min(g, ny - g);
    if (d == 1)
        return 0.5f * vel * (q0 + qm1);
    if (d == 2)
        return pd_flux3h(qm2, qm1, q0, qp1, vel);
    return pd_flux5(qm3, qm2, qm1, q0, qp1, qp2, vel);
}

// Only the first 31 columns need y faces and the first H-1 rows need x faces.
// Number the five extra rows first, then the five extra values in each row.
template<int H>
static __device__ __forceinline__
void planes_halo(real (&s)[H+5][37], const real* q, int h,
                int x0, int y0, int k, int ny, int nx)
{
    int x, y;
    if (h < 5*31) {
        x = h % 31;
        int r = h / 31;
        y = r < 3 ? r - 3 : H + r - 3;
    } else {
        int a = h - 5*31;
        int c = a % 5;
        x = c < 3 ? c - 3 : 32 + c - 3;
        y = a / 5;
    }
    int i = x0 + x, j = y0 + y;
    bool valid = unsigned(i) < unsigned(nx) && unsigned(j) < unsigned(ny);
    // A short final tile may start on a reduced-order face.
    valid = valid && x >= x0 - nx && y >= y0 - ny;
    s[y+3][x+3] = valid ? q[I3(k, j, i, ny, nx)] : 0.0f;
}
#endif

static __device__ __forceinline__
void planes_flux_x(real qm3, real qm2, real qm1, real q0, real qp1, real qp2,
                  real left, real center, const PackFace& f, int face, int nx,
                  real* low, real* cor)
{
    real fl = f.scale * flux_upwind(left, center, f.cr);
    *low = fl;
    *cor = planes_high_x(qm3, qm2, qm1, q0, qp1, qp2, f.vel, face, nx) - fl;
}

static __device__ __forceinline__
void planes_flux_y(real qm3, real qm2, real qm1, real q0, real qp1, real qp2,
                  real lower, real center, const PackFace& f, int face, int ny,
                  real* low, real* cor)
{
    real fl = f.scale * flux_upwind(lower, center, f.cr);
    *low = fl;
    *cor = planes_high_y(qm3, qm2, qm1, q0, qp1, qp2, f.vel, face, ny) - fl;
}

#if __CUDA_ARCH__ >= 700
#define PLANES_QUALIFIER const __grid_constant__
#else
#define PLANES_QUALIFIER const
#endif
extern "C" __global__
void scalar_pack_sweep_planes(PLANES_QUALIFIER PACK_LIMITER_ARGUMENTS)
{
    constexpr int vorder = PLANES_VORDER;
    constexpr int H = PACK_SWEEP_ROWS;
    __shared__ real s[H+5][37], d[H+1][33];
    __shared__ real low[H][32], cor[H][32], scale[H+2][32];
    if (nz <= 0) return;

    // The outer cells supply scales, and the final lane and row supply faces.
    int tx = threadIdx.x, ty = threadIdx.y;
    int x0 = int(blockIdx.x) * 29 - 1;
    int y0 = int(blockIdx.y / PACK_N) * (H-3) - 1;
    int i = x0 + tx, j = y0 + ty;
    bool active = unsigned(i) < unsigned(nx) && unsigned(j) < unsigned(ny);
    bool west = active && i >= 1 && ty < H-1;
    bool south = active && j >= 1 && tx < 31;
    bool interior = west && south && i < nx-1 && j < ny-1;
    bool ring = i < spec_zone || i >= nx-spec_zone || j < spec_zone || j >= ny-spec_zone;
    bool write = active && tx > 0 && tx < 30 && ty > 0 && ty < H-2;
    int n = blockIdx.y % PACK_N;
    const real* __restrict__ q = p.q[n];
    const real* q0 = p.q0[n];
    real* __restrict__ result = p.out[n];
    bool clamp = p.flags[n] & 1;

    int col = active ? j * nx + i : 0, plane = ny * nx;
    int begin = 0, end = nz;
    real m = msf[col], mass = mut[col], old = mu_old[col];
    real xm = west ? mass + mut[col-1] : 1.0f;
    real ym = south ? mass + mut[col-nx] : 1.0f;
    real dxm = west ? (dx * 2.0f) / (m + msf[col-1]) : dx;
    real dym = south ? (dy * 2.0f) / (m + msf[col-nx]) : dy;
    real inv_dt = 1.0f / dt;
    real zl0 = 0.0f, zc0 = 0.0f, prev = 1.0f;
    real previous2 = 0.f, below_q = 0.f, center = active ? q[col] : 0.f;
    real above = active && nz > 1 ? q[plane+col] : 0.f;
    real next_q = active && nz > 2 ? q[2*plane+col] : 0.f;
    real prior2 = 0.f, prior = 0.f, donor = active ? q0[col] : 0.f;
    real upper = active && nz > 1 ? q0[plane+col] : 0.f;
    real next_d = active && nz > 2 ? q0[2*plane+col] : 0.f;
    PackPending pending;
#pragma unroll 1
    for (int k = begin; k < end; ++k) {
        int idx = k * plane + col;
        int x = tx + 3, y = ty + 3;
        s[y][x] = center;
        d[ty+1][tx+1] = donor;
        // The donor plane needs only one extra row and one extra column.
        constexpr int side = 31 + H - 1;
        for (int h = ty*32 + tx; h < 6*side; h += H*32) {
            if (h < 5*side) {
                planes_halo<H>(s, q, h, x0, y0, k, ny, nx);
            } else {
                int a = h - 5*side;
                int u = a < 31 ? a : -1, v = a < 31 ? -1 : a - 31;
                int ii = x0 + u, jj = y0 + v;
                bool valid = unsigned(ii) < unsigned(nx) && unsigned(jj) < unsigned(ny);
                d[v+1][u+1] = valid ? q0[I3(k, jj, ii, ny, nx)] : 0.0f;
            }
        }
        __syncthreads();  // Both planes are ready.

        real c1 = c1h[k], c2 = c2h[k], rk = rdnw[k];
        real yl0 = 0.0f, yc0 = 0.0f;
        if (south) {
            PackFace yf = pack_face(rv[I3(k,j,i,ny+1,nx)], c1 * 0.5f * ym + c2, dym, dt, inv_dt);
            planes_flux_y(s[y-3][x], s[y-2][x], s[y-1][x], s[y][x], s[y+1][x], s[y+2][x],
                         d[ty][tx+1], d[ty+1][tx+1], yf, j, ny, &yl0, &yc0);
        }
        low[ty][tx] = yl0;
        cor[ty][tx] = yc0;
        real xl0 = 0.0f, xc0 = 0.0f;
        if (west) {
            PackFace xf = pack_face(ru[I3(k,j,i,ny,nx+1)], c1 * 0.5f * xm + c2, dxm, dt, inv_dt);
            planes_flux_x(s[y][x-3], s[y][x-2], s[y][x-1], s[y][x], s[y][x+1], s[y][x+2],
                         d[ty+1][tx], d[ty+1][tx+1], xf, i, nx, &xl0, &xc0);
        }
        real xl1 = __shfl_down_sync(0xffffffffu, xl0, 1);
        real xc1 = __shfl_down_sync(0xffffffffu, xc0, 1);

        // Carry both parts of the upper flux into the next level.
        real zl1 = 0.0f, zc1 = 0.0f;
        int face = k+1;
        real ahead = active && k+3 < nz ? q[idx+3*plane] : 0.f;
        real ahead_d = active && k+3 < nz ? q0[idx+3*plane] : 0.f;
        if (active && face < nz) {
            real v = rw[idx+plane];
            real spacing = __fdiv_rn(2.0f, rdnw[face] + rk);
            real layer = c1h[face] * mass + c2h[face];
            real cr = __fdiv_rn(__fdiv_rn(v*dt, spacing), layer);
            bool fifth = vorder == 5 && face >= 3 && face <= nz-3;
            real high;
            if (face > 1 && face < nz-1 && (cr > 1.f || cr < -1.f)) {
                // Sum in ascending level order, including for downward flow.
                int shift = (int)copysignf(floorf(fabsf(cr)), cr);
                shift = min(max(shift, face == nz-2 ? -2 : -3), face == 2 ? 2 : 3);
                int first = cr > 1.f ? face-shift : face;
                int last = cr > 1.f ? face-1 : face-shift-1;
                real sum = 0.0f;
                for (int level = first; level <= last; ++level) {
                    real sample = level == k-2 ? prior2 : level == k-1 ? prior :
                                  level == k ? donor : level == k+1 ? upper :
                                  level == k+2 ? next_d : ahead_d;
                    sum = sum + sample;
                }
                zl1 = __double2float_rn(__ddiv_rn((double)(v*sum),
                                       fmax(1.0e-15,(double)fabsf(cr))));
                high = fifth ? sl_pd_flux5v(previous2, below_q, center, above, next_q, ahead, v)
                             : sl_pd_flux3(below_q, center, above, next_q, v);
            } else {
                PackFace zf = pack_face(v, layer, spacing, dt, inv_dt);
                zl1 = zf.scale * flux_upwind(donor, upper, zf.cr);
                if (face == 1 || face == nz-1)
                    high = v * (fnm[face] * above + fnp[face] * center);
                else if (fifth)
                    high = pd_flux5v(previous2, below_q, center, above, next_q, ahead, v);
                else
                    high = pd_flux3(below_q, center, above, next_q, v);
            }
            zc1 = high - zl1;
        }
        __syncthreads();  // y faces ready, prior scale reads finished
        real yl1 = low[min(ty+1,H-1)][tx], yc1 = cor[min(ty+1,H-1)][tx];
        real dh = __fmul_rn(dx_inv, xl1-xl0) + __fmul_rn(dy_inv, yl1-yl0);
        real dz = __fmul_rn(rk, zl1-zl0);
        real m2 = m * m;
        real loss = __fmaf_rn(m, dz, __fmul_rn(m2, dh));
        real ph_low = __fmaf_rn(c1 * old + c2, donor, -__fmul_rn(dt, loss));
        real xout = fmaxf(0.0f, xc1) - fminf(0.0f, xc0);
        real yout = fmaxf(0.0f, yc1) - fminf(0.0f, yc0);
        real zout = fminf(0.0f, zc1) - fmaxf(0.0f, zc0);
        real horiz = __fmaf_rn(dx_inv, xout, __fmul_rn(dy_inv, yout));
        real fo = dt * __fmaf_rn(m2, horiz, __fmul_rn(m * rk, zout));
        real own = interior && fo > ph_low ? fminf(1.0f, fmaxf(0.0f, ph_low / (fo + 1e-20f))) : 1.0f;
        scale[ty+1][tx] = own;
        real below = pack_donor(zc0, own, prev);
        if (write && k > begin)
            result[idx-plane] = pack_finish(pending, below, zc0, m, dx_inv, dy_inv, dt, ring, clamp);
        __syncthreads();  // scales ready, y face reads finished
        real x_l = pack_donor(xc0, __shfl_up_sync(0xffffffffu, own, 1), own);
        real x_r = pack_donor(xc1, own, __shfl_down_sync(0xffffffffu, own, 1));
        real y_l = pack_donor(yc0, scale[max(ty,1)][tx], own);
        real y_r = pack_donor(yc1, own, scale[min(ty+2,H)][tx]);
        pending.low = __fmaf_rn(-m, dh, -dz);
        pending.x = __fmaf_rn(x_r, xc1, -__fmul_rn(x_l, xc0));
        pending.y = __fmaf_rn(y_r, yc1, -__fmul_rn(y_l, yc0));
        pending.z = __fmul_rn(below, zc0);
        pending.source = __fmul_rn(__fadd_rn(__fmul_rn(c1, old), c2), donor);
        pending.mass = __fadd_rn(__fmul_rn(c1, mass), c2);
        pending.rk = rk;
        previous2 = below_q; below_q = center; center = above; above = next_q; next_q = ahead;
        prior2 = prior; prior = donor; donor = upper; upper = next_d; next_d = ahead_d;
        zl0 = zl1; zc0 = zc1; prev = own;
    }
    if (write)
        result[(end-1)*plane+col] = pack_finish(pending, 1.0f, 0.0f, m, dx_inv, dy_inv, dt, ring, clamp);
}
#undef PLANES_QUALIFIER
"""

#: The last stage of the rolling fifth-order pack with its neighbours read once a level; registers a thread.
_SWEEP_PLANES, _SWEEP_PLANES_REGISTERS = True, 64


def _sweep_planes_kernel(count: int):
    import cupy as cp
    key = (int(cp.cuda.Device().id), "planes", count, _SWEEP_PLANES_REGISTERS)
    module = _UNITS.get(key)
    if module is None:
        with _LOCK:
            module = _UNITS.get(key)
            if module is None:
                from gpuwm.core.dycore_fast import FAST_UNIT_OPTIONS
                from gpuwm.core.kernels import _load_module_preserving_subnormals
                source = (_face_tiles(_ordered_fifth_stage(_ordered_fluxes(unit_source())), 5)
                          + f"\n#define PACK_SWEEP_ROWS {_sweep_rows(5)}\n#define PACK_OCCUPIED 0\n" + _fifth_order_sweep()
                          + _PLANES_SWEEP)
                module = _UNITS[key] = _load_module_preserving_subnormals(
                    f"scalar_pack[{count},planes]", source,
                    FAST_UNIT_OPTIONS + (f"-DPACK_N={count}", f"-maxrregcount={_SWEEP_PLANES_REGISTERS}"))
    return module.get_function("scalar_pack_sweep_planes")


def warm_units(device: int, options=(1,)) -> list:
    """The tiled units for every scalar count (1 to :data:`STAGE_MAX`), compiled on ``device``: the
    pre-warm's route to this chained unit (gpuwm/kernel_prewarm.py ``_DEVICE_LOADERS``).  ``options`` are the
    ``*_adv_opt`` values the run's scalars take: 3 and 4 add the WENO unit at the counts their last stage launches."""
    import cupy as cp
    with cp.cuda.Device(device):
        units = [_kernel("scalar_pack_apply", count, False, order)
                 for order in (3, 5) for count in range(1, STAGE_MAX + 1)]
        most = STAGE_MAX if 3 in options else LIMITER_MAX if 4 in options else 0
        return units + [_kernel("scalar_pack_apply", count, True) for count in range(1, most + 1)]


def _batches(rows: list, most: int) -> list:
    """``rows`` in as few parts of at most ``most`` as it takes, the parts' sizes within one of each other."""
    parts = -(-len(rows) // most)
    size, longer = divmod(len(rows), parts)
    out, at = [], 0
    for part in range(parts):
        n = size + (part < longer)
        out.append(rows[at:at + n])
        at += n
    return out


def _by_value(*columns):
    """A struct of pointers passed by value, as a one-element host array (CuPy bounds scalar arguments to 16 bytes)."""
    words = [word for column in columns for word in column]
    pack, kind = _packer(len(words))
    return np.frombuffer(pack(*words), kind)


@lru_cache(maxsize=None)
def _packer(count: int):
    return struct.Struct(f"{count}Q").pack, np.dtype(("V", 8 * count))


def _ptr(array) -> int:
    return 0 if array is None else array.data.ptr


#: The last stages the packed launches carry: positive definite, WENO, positive-definite WENO.
OPTIONS = frozenset((1, 3, 4))


def _species(state, cfg):
    """``(name, clamp, option)`` of every scalar the stage moves, or None when one of them has another last stage."""
    options = (cfg.moist_adv_opt, cfg.scalar_adv_opt, cfg.tracer_adv_opt, cfg.tracer_opt, cfg.madwrf_opt,
               len(_table(state)))
    if cfg.mp_physics == 30:
        from gpuwm.core.fast_sbm_groups import waiting
        options += (waiting(state),)
    known = _SPECIES.get(state)
    if known is None or known[0] != options:
        from gpuwm.core.regional_speed import note_slow_path
        known = _SPECIES[state] = (options, _find_species(state, cfg, note_slow_path))
    return known[1]


def _table(state):
    """The fields of the outside boundary table attached to ``state``; every interval of a series has the same."""
    intervals = getattr(getattr(state, "_lateral_boundary_device", None), "intervals", None)
    return intervals[0].fields if intervals else {}


def _forced(cfg, names, fields):
    """Which of ``names`` a boundary table with ``fields`` forces, and those it holds from the first stage on."""
    from gpuwm.boundary_fields import HELD_BOUNDARY_FIELDS, potential_external_scalar_fields
    from gpuwm.core.moist import TRACER_NAMES
    from gpuwm.ingest import lateral_bc as lbc
    if cfg.nested:
        return [name for name in names if name in fields], frozenset()
    held = frozenset(name for name in potential_external_scalar_fields(cfg) if name in fields)
    return [name for name in names if name in fields and (
        name in held or (name in lbc.COUPLED_SCALAR_STATE_FIELDS and name not in TRACER_NAMES
                         and name not in HELD_BOUNDARY_FIELDS))], held


def check_frame(state, cfg) -> None:
    """Refuse, before the first step, a domain whose joined scalars are forced from more rows than the frame has.

    :func:`_find_species` gives such a domain the ordinary launches, so this is the net under it: should the two ever
    part, the run says so while nothing has been computed, and not in its first step."""
    from gpuwm.core.arwen_plus import SCALAR_FRAMES
    if len(_table(state)) <= SCALAR_FRAMES:
        return
    count = len(_forced(cfg, [name for name, _, _ in _find_species(state, cfg) or ()], _table(state))[0])
    if count > SCALAR_FRAMES:
        raise ValueError(
            f"the boundary table of this domain forces {count} scalars, and the frame of the joined scalar transport has "
            f"{SCALAR_FRAMES} rows. Nothing was computed. ARWEN_PLUS_SCALARS=0 runs the domain with a launch for each scalar.")


def _find_species(state, cfg, say=None):
    from gpuwm.core import moist
    from gpuwm.core.dyn_lightning import DYN_LIGHTNING_SCALARS
    out = []
    for name in moist.moist_species(state):
        option = moist.transport_option(state, cfg, name)
        if option not in OPTIONS:
            return None
        out.append((name, name not in moist.TR17_NAMES and name not in DYN_LIGHTNING_SCALARS, option))
    from gpuwm.core.arwen_plus import SCALAR_FRAMES
    if len(out) <= SCALAR_FRAMES:
        return out
    if cfg.mp_physics != 30 or cfg.nested:
        return None
    # The frame holds a row a FORCED scalar. The boundary table of a main domain has no spectral bin, so its 142 bins
    # take the packed launches without a row. The table of a one-way child has them all (gpuwm.offline_child_bins).
    count = len(_forced(cfg, [name for name, _, _ in out], _table(state))[0])
    if count <= SCALAR_FRAMES:
        return out
    if say is not None:
        say(PART, f"the boundary table of this domain forces {count} scalars, and the joined transport has a frame of "
                  f"{SCALAR_FRAMES} rows")
    return None


def holds(state, cfg) -> bool:
    """Whether this domain's scalars take the packed launches, on every stage of a step."""
    from gpuwm.core import arwen_plus, ieva, moist
    from gpuwm.core.advection import (FIFTH_ORDER_STENCIL_AXIS, VERTICAL_ADV_ORDERS, integrating_backward,
                                      scalar_horizontal_order, vertical_orders)
    if moist.WRF_EXACT or not (arwen_plus.on(PART, cfg) or arwen_plus.moist_part(PART, cfg)):
        return False
    if cfg.nested and arwen_plus.les_inner(cfg):
        # A live parent supplies every transported scalar. With a partial table the ordinary
        # first two stages retain advection along the unforced edge. The packed stage assumes
        # a table replaces that tendency. Keep the ordinary updates for such a caller.
        fields = _table(state)
        if any(name not in fields for name in moist.moist_species(state)):
            return False
    nz, ny, nx = state.p.shape
    return ((cfg.specified or cfg.nested) and scalar_horizontal_order(cfg) == 5
            and vertical_orders(cfg)[0] in VERTICAL_ADV_ORDERS and min(ny, nx) >= FIFTH_ORDER_STENCIL_AXIS
            and cfg.cu_physics != 16 and not integrating_backward() and float(getattr(cfg, "dt", 0.0)) >= 0
            and getattr(state, "etanew_restart_state", None) is None
            and not getattr(state, "stock_pd_vertical", False)
            and bool(_species(state, cfg))
            # The column solve on an updated scalar ends in the floor at zero, and needs the default's rows.  It takes the
            # sources with it, folded as they are into the time-t scalar with 1 and 4; with 3 WRF adds them, and floors,
            # after the solve.
            and (not ieva.enabled(cfg) or (ieva.flux_form() and not ieva.legacy(cfg)
                                           and all(clamp and option != 3 for _, clamp, option in _species(state, cfg)))))


def _lateral(state, cfg, names, take: bool):
    """The packed lateral tendency of each forced species, ``{name: array}``, its frame, and the species whose
    boundary the table gives (they take no flow-dependent boundary); taken from the time-t state on the first stage
    and kept for the step, as WRF keeps ``moist_tend`` and ``scalar_tend``."""
    from gpuwm.ingest import lateral_bc as lbc
    if state.lateral_boundaries is None:
        return {}, (0, 0), ()
    interval, dtbc, dt, spec_exp = lbc._active_device_interval(state, cfg)
    forced, held = _forced(cfg, names, interval.fields)
    if not forced:
        return {}, (0, 0), ()
    nz, ny, nx = state.p.shape
    rings = max(cfg.spec_zone, cfg.relax_zone)
    sides = lbc._relax_side_mask(state.lateral_boundaries)
    if take:
        lbc._validate_relaxation_window(ny, nx, rings, sides, "scalar specified/relaxation")
    rings = lbc._frame_rings(ny, nx, rings)
    frame = lbc._perimeter_count(ny, nx, rings)
    from gpuwm.core.arwen_plus import SCALAR_FRAMES
    if len(forced) > SCALAR_FRAMES:
        raise RuntimeError(f"{len(forced)} forced scalars; the packed frame has {SCALAR_FRAMES} rows")
    room = state.scratch((SCALAR_FRAMES, nz, frame), "arwen_plus_scalar_frame")
    out = {name: room[n] for n, name in enumerate(forced)}
    if not take:
        return out, (rings, frame), forced
    width = interval.fields[forced[0]].west.value.shape[-1]
    fcx, gcx = lbc._resident_weights(state, width, cfg.spec_zone, cfg.relax_zone, dt, spec_exp,
                                     wrf_real=bool(cfg.nested), timescale_s=lbc.relax_timescale_seconds(cfg))
    advected = getattr(state.lateral_boundaries, "advected_condensate", ())
    for part in _batches(forced, STAGE_MAX):
        mask = sum(1 << i for i, name in enumerate(part) if name in advected) if advected else 0
        tables, sources, masses = [], [], []
        for name in part:
            boundary = interval.fields[name]
            for side in (boundary.west, boundary.east, boundary.south, boundary.north):
                tables += [side.value.data.ptr, side.tendency.data.ptr]
            # A species held from the first stage relaxes to the live pair, the others to the time-t one
            # (lateral_bc.apply_state_scalar_lateral_boundary's two callers).
            live = name in held
            source = lbc.specified_vapor_source(state, cfg, name) if live else getattr(state, name + "0")
            sources.append(_ptr(getattr(state, name) if source is None else source))
            masses.append(_ptr(state.mup if source is None else state.mup0))
        _kernel("scalar_pack_frame", len(part), False, 3 if (nz + 1) * (ny + 1) * (nx + 1) < 2**31 else 0)(
            ((nz * frame + _LINE - 1) // _LINE,), (_LINE,),
            (_by_value(tables, sources, masses, [_ptr(out[name]) for name in part],
                       (mask,)),
             state.mub2d, state.c1h, state.c2h, fcx, gcx, np.float32(dtbc), np.int32(width),
             np.int32(cfg.spec_zone), np.int32(cfg.relax_zone), np.int32(rings),
             np.int32(nz), np.int32(ny), np.int32(nx), np.int32(frame), np.int32(sides)))
    return out, (rings, frame), forced


class _RollingSources(dict):
    """Step-local fixed sources, valid until their last read on stage 2."""

    def __init__(self, fixed, arrays, dt_final, tke=None):
        super().__init__(fixed)
        # The separate RK stage unit holds the original qh pointer
        # across all three stages. Preserve that address for hail.
        self.arrays = [(n, a, b) for n, a, b in arrays if n != "qh"]
        self.all_arrays = arrays
        # Only the unlimited stages share the moisture stencil. The TKE
        # limiter reads the RK2 estimate after restore, from tke0.
        self.tke = tke
        if tke is not None:
            self.arrays.append(("tke", tke[0], tke[1]))
        self.dt_final = DTYPE(dt_final)
        self.exposed = False
        self.occupancy = None
        self.noted = False
        self.sweep_ready = False
        self.owner = None
        self.phase = 0

    def expose(self, state):
        # Flow-dependent boundaries, EOS and CQ read the RK2 estimate.
        # Acoustic graphs retain their original state and dry operands.
        self.exposed = True
        for name, _, saved in self.arrays:
            setattr(state, name, saved)

    def restore(self, state):
        if self.exposed:
            for name, live, _ in self.arrays:
                setattr(state, name, live)
            self.exposed = False


def _own_record(state, arrays, fixed, shape):
    """An activity record without words, for a step whose filter keeps none. RK1 writes them (PACK_NOTES).

    They come from the values RK1 itself steps, so nothing before it (a
    move of the nest, a boundary, a nudged rate) can leave a stale one.
    """
    import cupy as cp
    nz, ny, nx = shape
    planes = (5, ((nx + 31) // 32) * ((ny + 7) // 8) * nz)
    previous = _OCC.get(state)
    buf = previous[0] if previous is not None else None
    if buf is None or buf.shape != planes or buf.device.id != int(cp.cuda.Device().id):
        buf = cp.empty(planes, dtype=cp.uint32)
    entry = (buf, (shape, {saved.data.ptr: bit for bit, (_, _, saved) in enumerate(arrays)},
                   {fixed[name].data.ptr: bit for bit, (name, _, _) in enumerate(arrays)}, False))
    _OCC[state] = entry
    return entry


def _exchange_after_first():
    """RK2 follows the words of RK1, so no exchange may lie between."""
    from gpuwm.core import dycore
    return dycore._stage_exchange_after(0)


def _stage_hook_installed():
    from gpuwm.core import dycore
    return getattr(dycore._STAGE_BOUNDARY, "hook", None) is not None


def rolling_sources(state, cfg, fixed, dt_final, *, occupancy=None):
    """Rotate distinct buffers in ordered Thompson and NSSL steps.

    ``occupancy`` is the activity record of this step's filter
    (:func:`collect_activity`), or None for dense stages.

    The caller excludes whole-RK capture. A stage exchange can fill a
    previously empty halo block without updating the activity record. So
    the caller collects none when one follows RK1, and the final sweep
    after the exchange that follows RK2 does not read it.
    """
    if _USE_STAGE_OCCUPANCY and _stage_hook_installed():
        return None
    import cupy as cp
    from gpuwm.core import ad_seams, arwen_plus, dycore_fast, launch_observer
    from gpuwm.core.advection import vertical_orders
    inner = arwen_plus.les_inner(cfg)
    # The spectral bins roll at either vertical order. Their implicit share is solved on the finished scalar, which the
    # last stage has then written where the state keeps it.
    spectral = cfg.mp_physics == 30
    if (cfg.mp_physics not in (8, 18, 30) or not (inner or cfg.specified and not cfg.nested) or not state.has_msf
            or not fixed or cfg.spec_zone < 1 or (cfg.zadvect_implicit and not spectral)
            or getattr(state, "_dfi_diagnostics", None) is not None
            or getattr(state, "chem", None) is not None
            or launch_observer.OBSERVER is not None or ad_seams.HANDLER is not None
            or not (spectral or arwen_plus.moist_part(PART, cfg)) or not dycore_fast.advection_enabled()
            or vertical_orders(cfg)[0] not in ((3, 5) if spectral else (3,)) or not holds(state, cfg)):
        return None
    nz, ny, nx = shape = state.p.shape
    species = _species(state, cfg)
    if ((nz + 1) * (ny + 1) * (nx + 1) >= 2**30
            or -(-ny // (_SWEEP_ROWS - 3)) * LIMITER_MAX > 65535
            or (not spectral and len(species) != (8 if cfg.mp_physics == 8 else 16))
            or any(opt != 1 for _, _, opt in species)):
        return None
    if cfg.mp_physics == 8:
        # Keep the ordinary slots for extended inventories and other closures.
        from gpuwm.core.moist import ICE_MASS_SPECIES, SPECIES, THOMPSON_NUMBER_SPECIES
        if tuple(name for name, _, _ in species) != SPECIES + ICE_MASS_SPECIES + THOMPSON_NUMBER_SPECIES:
            return None
    arrays = [(name, getattr(state, name), getattr(state, name + "0")) for name, _, _ in species]
    operands = [(live, saved, fixed.get(name)) for name, live, saved in arrays]
    tke = None
    if getattr(state, "tke", None) is not None:
        # A seventeenth row has no boundary table or activity bit.
        # Its saved and held values share the RK2 lifetime of moisture.
        # Keep the original route if a sparse plan is in use.
        if _USE_STAGE_OCCUPANCY or cfg.km_opt != 2 or not (inner or arwen_plus.les_child(cfg)):
            return None
        tke = (state.tke, state.tke0, state.existing_scratch("smag_rtke"))
        operands.append(tke)
        if not arwen_plus.les_roll_tke():
            tke = None
    starts = []
    for row in operands:
        for a in row:
            if (not isinstance(a, cp.ndarray) or a.shape != shape
                    or a.dtype != np.float32 or not a.flags.c_contiguous):
                return None
            starts.append(a.data.ptr)
    starts.sort()
    if any(j - i < state.p.nbytes for i, j in zip(starts, starts[1:])):
        return None
    plan = _RollingSources(fixed, arrays, dt_final, tke)
    if occupancy is not None and tke is None:
        plan.occupancy = occupancy
    elif not spectral and activity_enabled(state) and not _exchange_after_first():
        # Only NSSL's filter keeps the record, and a large-eddy nest runs none.
        plan.occupancy = _own_record(state, arrays, fixed, shape)
        plan.noted = True
    return plan



_SPARSE_STAGE_ORDER = (
    "qv", "qnn", "qvolg", "qvolh", "qg", "qng",
    "qs", "qns", "qh", "qnh", "qi",
    "qc", "qndrop", "qr", "qnr", "qni",
)
_SPARSE_RK3_ORDER = (
    "qv", "qnn", "qvolg", "qvolh", "qg", "qng",
    "qs", "qns", "qh", "qnh", "qi", "qni",
    "qr", "qnr", "qc", "qndrop",
)
_SPARSE_STAGE_RANK = {nm: idx for idx, nm in enumerate(_SPARSE_STAGE_ORDER)}
_SPARSE_RK3_RANK = {nm: idx for idx, nm in enumerate(_SPARSE_RK3_ORDER)}
_THOMPSON_STAGE_RANK = {nm: idx for idx, nm in enumerate(("qv", "qs", "qg", "qi", "qc", "qr", "qnr", "qni"))}
_THOMPSON_RK3_RANK = {nm: idx for idx, nm in enumerate(("qv", "qs", "qg", "qi", "qni", "qc", "qr", "qnr"))}


def _group_sparse_rows(rows_named: list, mp_physics: int, final: bool) -> list:
    if mp_physics == 18:
        rank = _SPARSE_RK3_RANK if final else _SPARSE_STAGE_RANK
    elif mp_physics == 8:
        rank = _THOMPSON_RK3_RANK if final else _THOMPSON_STAGE_RANK
    else:
        return [r for _, r in rows_named]
    ordered = sorted(enumerate(rows_named), key=lambda it: (rank.get(it[1][0], 100 + it[0]), it[0]))
    return [r for _, (_, r) in ordered]


def advance(state, cfg, ru, rv, ww, mu0, mu, dt_eff, *, final: bool, first: bool, physics_tendencies,
            fixed_tendencies, export: bool, implicit=None, ordered=False):
    """One stage of every scalar; returns the species the boundary table gives (their edge rows are done).
    ``implicit`` is the last stage's split of ``ww`` into its explicit and implicit shares, None without one."""
    if implicit is not None:
        ww = implicit[0]
    from gpuwm.core import arwen_plus
    from gpuwm.core.advection import vertical_orders
    shape = nz, ny, nx = state.p.shape
    species = _species(state, cfg)
    lateral, (rings, frame), forced = _lateral(state, cfg, [name for name, _, _ in species], first)
    volume = nz * ny * nx
    sizes = (np.int32(nz), np.int32(ny), np.int32(nx))
    grid = ((nx + 31) // 32, (ny + 7) // 8, nz)
    line = ((volume + _LINE - 1) // _LINE,)
    dt_eff, vorder = DTYPE(dt_eff), vertical_orders(cfg)[0]
    # Include the staggered mass fluxes and the vertical top face in
    # the index bound. The spec zone excludes the outermost cell.
    tiles = (vorder in (3, 5) and cfg.spec_zone >= 1
             and (nz + 1) * (ny + 1) * (nx + 1) < 2**31)
    # The ordinary route has separate folded inputs and staged outputs.
    # Nonrolling Thompson shares an extra slot for occupancy. Both schemes can
    # reuse the private stage storage when the caller supplied a plan.
    height = _sweep_rows(vorder)
    sweep_y = -(-ny // (height - 3))
    sweep = (ordered and tiles and vorder in (3, 5) and state.has_msf and sweep_y * LIMITER_MAX <= 65535
             and all(option == 1 for _, _, option in species))
    rolling = isinstance(fixed_tendencies, _RollingSources)
    joined = (_JOINED_SWEEP and final and not ordered and not rolling and tiles and vorder == 5
              and state.has_msf and sweep_y * LIMITER_MAX <= 65535 and nz <= 65535
              and all(option == 1 for _, _, option in species))
    roll = rolling and not first
    middle = roll and not final
    if roll and (not sweep or (implicit is not None and not final) or final != fixed_tendencies.exposed):
        raise RuntimeError("inconsistent ordered scalar stage sequence")
    # The ordinary final fold can still mark its own live inputs after
    # the exchange. Earlier activity records cannot certify those inputs.
    stage_occupancy = _USE_STAGE_OCCUPANCY and not _stage_hook_installed()
    mark = sweep and vorder == 3 and (cfg.mp_physics == 8 or stage_occupancy and cfg.mp_physics == 18) and nz <= 64
    limit = 2 if ordered and cfg.mp_physics == 18 else LIMITER_MAX
    # With separate rolling outputs the sweep is independent of the
    # three reusable workspace slots. Interleave four species per launch.
    rolling_sweep = (roll and final and not _stage_hook_installed()
                     and fixed_tendencies.sweep_ready and sweep and vorder == 3 and nz <= 64
                     and fixed_tendencies.phase == 2 and _OCC.get(state) is fixed_tendencies.owner
                     and 4 * sweep_y <= 65535 and all(clamp for _, clamp, _ in species))
    if rolling_sweep:
        limit = 4
    mark = mark or joined
    compact = joined or (sweep and limit == LIMITER_MAX)
    if compact:
        slots = WORK[:2 * limit + int(mark)] if final else WORK[:STAGE_MAX]
    else:
        slots = WORK[:6] if limit == 2 else work_slots({option for _, _, option in species})
    if roll:
        slots = ()
    room = [state.scratch(_shape(slot, shape), slot) for slot in (slots if final or not first else ())]
    tile_grid = ((nx + 30) // 31, (ny + 6) // 7, nz)
    dx_inv, dy_inv = DTYPE(1.0 / cfg.dx), DTYPE(1.0 / cfg.dy)
    has_msf, spec_zone = np.int32(state.has_msf), np.int32(cfg.spec_zone)
    rows_named = [(name, (getattr(state, name), getattr(state, name + "0"),
             physics_tendencies.scalar_for(name) if physics_tendencies is not None else None,
             fixed_tendencies.get(name) if fixed_tendencies is not None else None,
             lateral.get(name), clamp, option)) for name, clamp, option in species]
    rows = [r for _, r in rows_named]
    beside = []
    if rolling and not final and fixed_tendencies.tke is not None:
        # The specified outer cell is replaced by TKE's flow boundary.
        # It takes no entry in the table of sixteen forced rings. Bound it
        # after this update. RK2 folds the source for the ordinary PD solve.
        live_tke, saved_tke, rate_tke = fixed_tendencies.tke
        beside = [(live_tke, saved_tke, None, rate_tke, None, False, 1)]
        rows += beside
    if roll and final:
        # RK2 remains the stencil. Use the original live arrays as output
        # and the former fixed slots as the already folded donor.
        rows = [(row[0], saved if name == "qh" else original, *row[2:])
                for row, (name, original, saved) in zip(rows, fixed_tendencies.all_arrays)]
        if rolling_sweep:
            # Only the number of launches changes. Preserve Registry order,
            # including hail, whose live and saved pointers did not rotate.
            bitmap, info = fixed_tendencies.occupancy
            row_bits = {a.data.ptr: info[1][saved.data.ptr]
                        for (a, *_), (_, _, saved) in zip(rows, fixed_tendencies.all_arrays)}
    # Check if coordinate_filter recorded exact-zero occupancy bitmaps for RK1/RK2/RK3.
    occ_entry = _OCC.get(state) if stage_occupancy else None
    occ_buf, occ_info = occ_entry if occ_entry is not None else (None, None)
    use_sparse_stage = False
    use_r5_rk3 = False
    src_map = None
    if (not middle and not roll and ordered and tiles and vorder == 3
            and occ_buf is not None and occ_info is not None and occ_info[0] == shape):
        src_map, dst_map = occ_info[1], occ_info[2]
        rk2_live_valid = len(occ_info) >= 4 and bool(occ_info[3])
        if all(row[1].data.ptr in src_map
               and (row[3] is None or (row[3].data.ptr in dst_map
                                       and dst_map[row[3].data.ptr] == src_map[row[1].data.ptr]))
               for row in rows):
            if not final:
                if len(rows) >= 4:
                    use_sparse_stage = True
                    if first:
                        occ_buf[2].fill(0)
                    else:
                        occ_buf[3].fill(0)
                        occ_buf[4].fill(0)
            elif rk2_live_valid and mark:
                sw_h3_r5 = _SWEEP_ROWS_R5 - 3
                sw_gx_r5 = (nx + 28) // 29
                sw_gy_r5 = -(-ny // sw_h3_r5)
                if (sw_gy_r5 * LIMITER_MAX <= 65535
                        and sw_gy_r5 * LIMITER_MAX * sw_gx_r5 * 2 <= occ_buf[3].nbytes):
                    use_r5_rk3 = True
    rate = getattr(state, "rqvften", None) if export and not final else None
    # Only the rolling contract guarantees distinct stencil, saved
    # and held rows through the fold. The activity words name the same
    # storage and belong to this step alone.
    entry = None
    if rolling and not final and sweep and implicit is None:
        entry = _stage_map(state, fixed_tendencies, rows[:len(species)], shape, first, rate)
    box = None
    if (roll and ordered and tiles and vorder == 3 and not mark and not use_sparse_stage
            and rate is None and fixed_tendencies.tke is None):
        box = _storm_stage_columns(state, cfg, final)
    banded = entry is not None
    if banded:
        occ_buf, info = entry
        src_map = info[1]
        band_grid, origin = _banded_grid(grid, box)
        banded = band_grid[2] <= 65535
        if banded:
            occ_buf[2 if first else 4].fill(0)
            if first and fixed_tendencies.noted:
                occ_buf[0].fill(0)
            fixed_tendencies.sweep_ready = middle
    if rolling and not final and not banded:
        fixed_tendencies.occupancy = None
    if use_sparse_stage or use_r5_rk3 or banded:
        rows = _group_sparse_rows(rows_named, cfg.mp_physics, final) + beside
    launches = [] if final else [(0, part) for part in _batches(rows, STAGE_MAX)]
    # The last stage launches each option's species on their own: 3 is one more unlimited stage, on WENO fluxes and
    # with the floor at zero; 1 and 4 fold their sources into the time-t scalar and limit.
    for option in sorted({row[6] for row in rows}) if final else ():
        own = [row for row in rows if row[6] == option]
        launches += [(option, part) for part in _batches(own, STAGE_MAX if option == 3 else limit)]
    if not final and use_sparse_stage and not first:
        _OCC[state] = (occ_buf, (occ_info[0], occ_info[1], occ_info[2], True))
    elif final and occ_entry is not None:
        _OCC[state] = (occ_buf, None)
    # The rolling contract keeps the entire stencil disjoint from
    # every destination. RK2 reads its aliased saved and held entries
    # only in the one lane that replaces them. No occupancy assumption.
    # A full rank window can use the resident block order. Keep the
    # shifted grid for cropped windows and the old order on streamed tiles.
    dense_grid = None
    if (rolling and not final and not banded and not use_sparse_stage
            and cfg.mp_physics == 18 and ordered and tiles and vorder == 3
            and rate is None and fixed_tendencies.tke is None and box is None
            and (not getattr(state, "_tile_buffer", False) or _stage_hook_installed())
            and _dense_enabled()):
        dense_grid = _dense_grid(tile_grid)
    if not banded:
        origin = () if box is None else (np.int32(box.x), np.int32(box.y))
        if box is not None and middle:
            tile_grid = ((box.width + 30) // 31, (box.height + 6) // 7, nz)
    if rolling_sweep:
        # Every other species reads the verdict of the vapor launch, which
        # runs to completion before them on this stream.
        launches = [(1, rows[:1])] + [(1, part) for part in _batches(rows[1:], limit)]
    for option, part in launches:
        n, weno, limited = len(part), option in (3, 4), option in (1, 4)
        order = vorder if tiles and not weno else 0
        stencil_grid = tile_grid if order else grid
        live, start = [_ptr(row[0]) for row in part], [_ptr(row[1]) for row in part]
        sources = [[_ptr(row[column]) for row in part] for column in (2, 3, 4)]
        nothing, clamps = [0] * n, [int(row[5]) for row in part]
        occupied = False
        sp_used = False
        r5_used = False
        ring_rate = (rate is not None and ordered and order != 5
                     and (cfg.mp_physics == 30 or arwen_plus.ordinary_words(cfg)))
        if not limited:
            if ordered and order == 5:
                # Vapor accumulates into a zeroed tendency even without LBCs.
                if part[0][0] is state.qv:
                    clamps[0] |= 2
            # On the first stage the live scalar is still the time-t one, so its copy is the stencil and the result
            # goes straight into the state.
            out = start if middle else live if first else [_ptr(array) for array in room[:n]]
            if banded:
                # The record names every species (_stage_map); TKE has no place in it.
                flags = [src_map.get(addr, _ALWAYS) << 8 for addr in start]
                pack = _by_value(live if middle else start, start, *sources, out,
                                 sources[1] if middle else nothing, flags)
                noted = fixed_tendencies.noted
                unit = ("scalar_pack_banded_middle" if middle else
                        "scalar_pack_banded_noted" if noted else "scalar_pack_banded_first")
                _kernel(unit, n, False, 3, True, window=box is not None)(
                    band_grid, _BLOCK,
                    (*origin, pack, ru, rv, ww, state.rdnw, state.fnm, state.fnp, state.c1h, state.c2h,
                     mu0, mu, state.msft, dx_inv, dy_inv, dt_eff, *sizes, spec_zone, np.int32(rings),
                     np.int32(frame), fixed_tendencies.dt_final, occ_buf[0], occ_buf[0 if noted else 1],
                     occ_buf[0 if first else 2], occ_buf[2 if first else 4]))
            elif middle:
                _kernel("scalar_pack_middle", n, weno, order, ordered,
                        dense=dense_grid is not None, window=box is not None, ring_rate=ring_rate)(
                    dense_grid or stencil_grid, _BLOCK,
                    (*origin, _by_value(live, start, *sources, out, sources[1], clamps), ru, rv, ww,
                     state.rdnw, state.fnm, state.fnp, state.c1h, state.c2h, mu0, mu, state.msft,
                     np.uint64(_ptr(rate)), dx_inv, dy_inv, dt_eff) + sizes
                    + (has_msf, np.int32(5 if weno else vorder), spec_zone, np.int32(rings), np.int32(frame),
                       fixed_tendencies.dt_final))
            elif use_sparse_stage and not weno and order == 3:
                sp_used = True
                sp_flags = [int(row[5]) | (2 if first else 0) | (src_map[row[1].data.ptr] << 8) for row in part]
                sp_sc = [occ_buf.data.ptr] + [0] * (n - 1)
                _kernel("scalar_pack_stage", n, False, 3, True, False, True, ring_rate=ring_rate)(
                    stencil_grid, _BLOCK,
                    (_by_value(start if first else live, start, *sources, out, sp_sc, sp_flags), ru, rv, ww,
                     state.rdnw, state.fnm, state.fnp, state.c1h, state.c2h, mu0, mu, state.msft,
                     np.uint64(_ptr(rate)), dx_inv, dy_inv, dt_eff) + sizes
                    + (has_msf, np.int32(3), spec_zone, np.int32(rings), np.int32(frame)))
            else:
                _kernel("scalar_pack_stage", n, weno, order, ordered, dense=dense_grid is not None,
                        ring_rate=ring_rate)(
                    dense_grid or stencil_grid, _BLOCK,
                    (_by_value(start if first else live, start, *sources, out, nothing, clamps), ru, rv, ww,
                     state.rdnw, state.fnm, state.fnp, state.c1h, state.c2h, mu0, mu, state.msft,
                     np.uint64(_ptr(rate)), dx_inv, dy_inv, dt_eff) + sizes
                    + (has_msf, np.int32(5 if weno else vorder), spec_zone, np.int32(rings), np.int32(frame)))
            rate = None
        else:
            if roll:
                out, folded, scale = start, sources[1], nothing
                if rolling_sweep:
                    occupied = True
                    # Plane 3 is disjoint from the RK2 activity words.
                    scale = ([bitmap[3].data.ptr] if n == 1 else
                             [bitmap[4].data.ptr, bitmap[3].data.ptr] + [0] * (n-2))
                    clamps = [c | (row_bits[addr] << 8) for c, addr in zip(clamps, live)]
            else:
                out = [_ptr(array) for array in room[:n]]
                occupied = mark and all(clamps)
                if compact:
                    folded = [_ptr(array) for array in room[limit:limit + n]]
                    scale = [_ptr(room[2 * limit])] * n if occupied else nothing
                else:
                    scale = [_ptr(array) for array in room[limit:limit + n]]
                    folded = [_ptr(array) for array in room[2 * limit:2 * limit + n]]
            if not roll and use_r5_rk3 and occupied and sweep and not weno and order == 3:
                r5_used = True
                r5_flags = [int(row[5]) | (src_map[row[1].data.ptr] << 8) for row in part]
                _kernel("scalar_pack_fold_r5", n, False, 3, True, True, False, True)(
                    grid, _BLOCK,
                    (_by_value(live, start, *sources, folded, scale, r5_flags), state.c1h, state.c2h, mu0, dt_eff)
                    + sizes + (np.int32(rings), np.int32(frame), spec_zone, occ_buf[0], occ_buf[1], occ_buf[4]))
                sw_h3_r5 = _SWEEP_ROWS_R5 - 3
                sw_gx_r5 = (nx + 28) // 29
                sw_gy_r5 = -(-ny // sw_h3_r5)
                span_buf = occ_buf[3]
                r5_args = (
                    _by_value(live, folded, nothing, nothing, nothing, out, scale, r5_flags), ru, rv, ww, mu0, mu,
                    state.c1h, state.c2h, state.rdnw, state.fnm, state.fnp, state.msft,
                    DTYPE(cfg.dx), DTYPE(cfg.dy), dx_inv, dy_inv, dt_eff) + sizes + (
                    has_msf, np.int32(3), np.int32(0), spec_zone, span_buf)
                _kernel("scalar_pack_sweep_nz", n, False, 3, True, True, False, True)(
                    (sw_gx_r5, sw_gy_r5 * n, 1), (32, _SWEEP_ROWS_R5, 1), r5_args)
            else:
                if not roll:
                    fold, extra = "scalar_pack_fold", ()
                    if joined and occupied:
                        fold = "scalar_pack_joined_fold"
                        extra = (ru, rv, ww, mu, state.msft, state.rdnw, state.fnm, state.fnp,
                                 DTYPE(cfg.dx), DTYPE(cfg.dy))
                    _kernel(fold, n, weno, order, ordered, occupied)(
                        grid, _BLOCK,
                        (_by_value(live, start, *sources, folded, scale, clamps), *extra,
                         state.c1h, state.c2h, mu0, dt_eff)
                        + sizes + (np.int32(rings), np.int32(frame)))
                arguments = (
                    _by_value(live, folded, nothing, nothing, nothing, out, scale, clamps), ru, rv, ww, mu0, mu,
                    state.c1h, state.c2h, state.rdnw, state.fnm, state.fnp, state.msft,
                    DTYPE(cfg.dx), DTYPE(cfg.dy), dx_inv, dy_inv, dt_eff) + sizes + (
                    # advect_scalar_wenopd: fifth order, and the upwind low-order flux on every vertical face
                    has_msf, np.int32(5 if weno else vorder), np.int32(vorder == 5 and not weno), spec_zone)
                if sweep or joined:
                    # One block traverses a tile of columns for one species.
                    sweep_grid = ((nx + 28) // 29, sweep_y * n, 1)
                    unit = "scalar_pack_rolling_sweep" if rolling_sweep else "scalar_pack_sweep"
                    if joined:
                        unit = "scalar_pack_joined_sweep"
                    if box is not None:
                        sweep_grid = _sweep_grid(box, height, n)
                        arguments = origin + arguments
                    kernel = (_sweep_planes_kernel(n) if _SWEEP_PLANES and roll and unit == "scalar_pack_sweep" and order == 5
                              and not weno and not occupied and box is None and ordered else
                              _kernel(unit, n, weno, order, ordered, occupied, window=box is not None))
                    kernel(sweep_grid, (32, height, 1), arguments)
                else:
                    _kernel("scalar_pack_scale", n, weno, order, ordered)(stencil_grid, _BLOCK, arguments)
                    _kernel("scalar_pack_apply", n, weno, order, ordered)(stencil_grid, _BLOCK, arguments)
        if (final or not first) and not roll:
            if joined and occupied:
                _kernel("scalar_pack_joined_copy", n, False, 5, False, True)(
                    (sweep_grid[0], sweep_y, nz), (32, 13, 1),
                    (_by_value(out, nothing, nothing, nothing, nothing, live, scale, clamps), *sizes))
            elif r5_used:
                _kernel("scalar_pack_copy_span", n, False, 3, True, True, False, True)(
                    grid, _BLOCK,
                    (_by_value(out, nothing, nothing, nothing, nothing, live, nothing, r5_flags),
                     occ_buf[3], np.int32(sw_gx_r5), np.int32(sw_h3_r5), *sizes))
            elif sp_used:
                cp_sc = [occ_buf[3].data.ptr] + [0] * (n - 1)
                _kernel("scalar_pack_copy_tile", n, False, 3, True, False, True)(
                    stencil_grid, _BLOCK,
                    (_by_value(out, nothing, nothing, nothing, nothing, live, cp_sc, sp_flags), *sizes))
            else:
                _kernel("scalar_pack_copy", n, weno, order, ordered, occupied)(
                    line, (_LINE,), (_by_value(out, nothing, nothing, nothing, nothing, live, nothing, clamps),
                                     np.int32(volume)))
    if implicit is not None:
        from gpuwm.core import ieva
        done = 1 if roll else 0     # with rolling buffers the last stage reads row[0] and leaves the result in row[1]
        ieva.solve_updated_rows(state, [row[done] for _, part in launches for row in part], implicit[1], mu, dt_eff,
                                ring=cfg.spec_zone)
    if roll:
        for name, original, saved in fixed_tendencies.all_arrays:
            if name == "qh":
                original[...] = saved
    if middle:
        fixed_tendencies.expose(state)
    elif roll:
        fixed_tendencies.restore(state)
    return forced


def _shape(slot: str, shape) -> tuple:
    """The shape the ordinary route gives a work slot (gpuwm.core.moist)."""
    nz, ny, nx = shape
    return {"pd_fxl": (nz, ny, nx + 1), "pd_fxc": (nz, ny, nx + 1), "pd_fyl": (nz, ny + 1, nx),
            "pd_fyc": (nz, ny + 1, nx), "pd_fzl": (nz + 1, ny, nx), "pd_fzc": (nz + 1, ny, nx)}.get(slot, shape)

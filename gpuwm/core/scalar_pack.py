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

import threading
import weakref
from pathlib import Path

import numpy as np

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
# Keep the ordered dense path until both conditions can be proved on device.
_USE_STAGE_OCCUPANCY = False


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


def _mark_occupied(source: str) -> str:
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
    return source[:a] + """    unsigned active = 0;
    if (i < nx && j < ny) {
""" + source[a+len(guard):b] + """
        if ((__float_as_uint(v) | __float_as_uint(p.q[n][idx])) & 0x7fffffffu)
            active |= 1u << n;
    }
    }
    unsigned bits = 0;
#pragma unroll
    for (int n = 0; n < PACK_N; ++n) {
        bool present = __syncthreads_or(active & (1u << n));
        bits |= (unsigned)present << n;
    }
    if (threadIdx.x == 0 && threadIdx.y == 0)
        p.sc[0][(blockIdx.y * gridDim.x + blockIdx.x) * nz + k] = (real)bits;
}""" + source[b + len(close):]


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
extern "C" __global__
void scalar_pack_banded(ScalarPack p,
                        const real* __restrict__ ru, const real* __restrict__ rv,
                        const real* __restrict__ rw, const real* __restrict__ rdnw,
                        const real* __restrict__ fnm, const real* __restrict__ fnp,
                        const real* __restrict__ c1h, const real* __restrict__ c2h,
                        const real* __restrict__ mu0, const real* __restrict__ mu,
                        const real* __restrict__ msf, real dx_inv, real dy_inv, real dt_eff,
                        int nz, int ny, int nx, int spec_zone, int rings, int frame_count,
                        real dt_final, const unsigned* start, const unsigned* fixed,
                        const unsigned* occ, unsigned* next)
{
    int bx = blockIdx.x, by = (int(blockIdx.z) / nz) * gridDim.y + blockIdx.y;
    int k = int(blockIdx.z) % nz, gx = gridDim.x;
    int x = bx * 32, y = by * 8, i = x + threadIdx.x, j = y + threadIdx.y;
    if (y >= ny) return;
    int b = (by * gx + bx) * nz + k;
    // The post-stage flow boundary can change the first estimate within
    // spec_zone. Include those cells and their stencil reach unconditionally.
    int guard = max(rings, spec_zone + 3);
    bool boundary = x < guard || x + 32 > nx - guard || y < guard || y + 8 > ny - guard;
    unsigned mask = ~0u;
    if (!boundary) {
        mask = start[b] | fixed[b] | occ[b] | occ[b-nz] | occ[b+nz] | occ[b-gx*nz] | occ[b+gx*nz]
             | occ[b-min(k,1)] | occ[b-min(k,2)] | occ[b+min(nz-k-1,1)] | occ[b+min(nz-k-1,2)];
    }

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
        // A missing bit certifies positive zero (including both destinations
        // of RK2). Do not infer a zero quotient at invalid masses or winds.
        if (!(chm0 > 0 && chm > 0 && isfinite(chm0) && isfinite(chm) && isfinite(m) && isfinite(rk)
              && isfinite(u0) && isfinite(u1) && isfinite(v0) && isfinite(v1) && isfinite(w0) && isfinite(w1)))
            mask = ~0u;
#if PACK_MIDDLE
#pragma unroll 1
#else
#pragma unroll
#endif
        for (int n = 0; n < PACK_N; ++n) {
            unsigned bit = 1u << (p.flags[n] >> 8);
            // The four-species Thompson packs carry dense PBL pointers
            // even for dry blocks. A raw +0 is safe here. A negative
            // zero or a subnormal still takes the full update.
            if (!(mask & bit) && (p.phys[n] == nullptr
#if PACK_N == 4
                                  || !__float_as_uint(p.phys[n][idx])
#endif
                                 )) continue;
            const real* q = p.q[n];
            real tend = 0.0f;
            if (!ring) {
                real xl, xr, yl, yr, zl, zr;
                if (inside) {
                    const real* a = q + idx;
                    xl = pd_flux5(a[-3], a[-2], a[-1], a[0], a[1], a[2], u0);
                    xr = pd_flux5(a[-2], a[-1], a[0], a[1], a[2], a[3], u1);
                    yl = pd_flux5(a[-3*nx], a[-2*nx], a[-nx], a[0], a[nx], a[2*nx], v0);
                    yr = pd_flux5(a[-2*nx], a[-nx], a[0], a[nx], a[2*nx], a[3*nx], v1);
                    zl = pd_flux3(a[-2*plane], a[-plane], a[0], a[plane], w0);
                    zr = pd_flux3(a[-plane], a[0], a[plane], a[2*plane], w1);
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
                tend = __fadd_rn(tend, p.lbc[n][k * frame_count + frame]);
            if (p.phys[n] != nullptr) tend = __fadd_rn(tend, p.phys[n][idx]);
            real held = p.fix[n][idx];
            tend = __fadd_rn(tend, held);
            real previous = PACK_MIDDLE ? p.q0[n][idx] : q[idx];
            real updated = __fdiv_rn(__fadd_rn(__fmul_rn(chm0, previous), __fmul_rn(dt_eff, tend)), chm);
#if PACK_MIDDLE
            // Fold in the original order and with RK3's dt. No other
            // thread reads this time-t cell or its fixed tendency.
            real donor = __fadd_rn(previous, __fdiv_rn(__fmul_rn(dt_final, held), chm0));
            if (p.phys[n] != nullptr)
                donor = __fadd_rn(donor, __fdiv_rn(__fmul_rn(dt_final, p.phys[n][idx]), chm0));
            if (frame >= 0 && p.lbc[n] != nullptr) {
                real edge = p.lbc[n][k * frame_count + frame];
                donor = __fadd_rn(donor, __fdiv_rn(__fmul_rn(dt_final, edge), chm0));
            }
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
}
"""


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


def _kernel(name: str, count: int, weno: bool = False, order: int = 0, ordered=False, occupied=False, sparse_stage=False, r5_rk3=False):
    """A batch of ``count`` scalars, ``order`` zero for the generic layout, ``weno`` with WRF's WENO fluxes for the last
    stage of options 3 and 4 (gpuwm.core.advection.WENO_SCALAR_TIER)."""
    import cupy as cp    # here, so that a host without CuPy can read unit_source
    rolling_sweep = name == "scalar_pack_rolling_sweep"
    if rolling_sweep:
        name = "scalar_pack_sweep"
    banded = name in ("scalar_pack_banded_first", "scalar_pack_banded_middle")
    middle = name in ("scalar_pack_middle", "scalar_pack_banded_middle")
    if banded:
        name = "scalar_pack_banded"
    elif middle:
        name = "scalar_pack_stage"
    key = (int(cp.cuda.Device().id), count, bool(weno), order, ordered, occupied,
           middle, bool(sparse_stage), bool(r5_rk3), banded, rolling_sweep)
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
                if order:
                    source = _face_tiles(source, order)
                if banded:
                    source += f"\n#define PACK_MIDDLE {int(middle)}\n" + _BANDED_STAGE
                elif middle:
                    source = _middle_stage(source)
                if sparse_stage:
                    source = _sparse_stage(source)
                sweep = rolling_sweep or (ordered and order in (3, 5) and count <= LIMITER_MAX)
                if sweep:
                    if rolling_sweep:
                        source += "\n#define PACK_ROLLING 1\n"
                    elif occupied:
                        source = _mark_occupied(source)
                    source += (f"\n#define PACK_SWEEP_ROWS {_sweep_rows(order)}\n#define PACK_OCCUPIED {int(occupied)}\n"
                               + (_fifth_order_sweep() if order == 5 else _ORDERED_SWEEP))
                    if r5_rk3:
                        source += f"\n#define PACK_SWEEP_ROWS_R5 {_SWEEP_ROWS_R5}\n" + _R5_RK3_CUDA
                # Large ordered packs only use the unlimited stage and
                # copy. With 48 registers a 256-thread CTA leaves room
                # for a fifth resident CTA on SM120.
                registers = REGISTERS
                if banded:
                    # Two four-row Thompson packs, or three 6/5/5 NSSL packs.
                    registers = (64 if count == 4 else 56) if middle else 48
                elif sweep:
                    registers = 64 if r5_rk3 or order == 5 else 56
                elif ordered and count > LIMITER_MAX:
                    registers = 48
                variant = f",band{int(middle)}" if banded else ",rolling" if rolling_sweep else ""
                module = _UNITS[key] = _load_module_preserving_subnormals(
                    f"scalar_pack[{count}{',weno' if weno else ''}{',sp' if sparse_stage else ''}"
                    f"{',r5' if r5_rk3 else ''}{variant}]", source,
                    FAST_UNIT_OPTIONS + (f"-DPACK_N={count}", f"-maxrregcount={registers}") + tier)
    return module.get_function(name)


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
    words = np.concatenate([np.asarray(column, dtype=np.uint64).reshape(-1) for column in columns])
    return words.view(np.dtype(("V", words.nbytes)))


def _ptr(array) -> int:
    return 0 if array is None else array.data.ptr


#: The last stages the packed launches carry: positive definite, WENO, positive-definite WENO.
OPTIONS = frozenset((1, 3, 4))


def _species(state, cfg):
    """``(name, clamp, option)`` of every scalar the stage moves, or None when one of them has another last stage."""
    options = (cfg.moist_adv_opt, cfg.scalar_adv_opt, cfg.tracer_adv_opt, cfg.tracer_opt, cfg.madwrf_opt)
    known = _SPECIES.get(state)
    if known is None or known[0] != options:
        known = _SPECIES[state] = (options, _find_species(state, cfg))
    return known[1]


def _find_species(state, cfg):
    from gpuwm.core import moist
    from gpuwm.core.dyn_lightning import DYN_LIGHTNING_SCALARS
    out = []
    for name in moist.moist_species(state):
        option = moist.transport_option(state, cfg, name)
        if option not in OPTIONS:
            return None
        out.append((name, name not in moist.TR17_NAMES and name not in DYN_LIGHTNING_SCALARS, option))
    from gpuwm.core.arwen_plus import SCALAR_FRAMES
    return out if len(out) <= SCALAR_FRAMES else None


def holds(state, cfg) -> bool:
    """Whether this domain's scalars take the packed launches, on every stage of a step."""
    from gpuwm.core import arwen_plus, ieva, moist
    from gpuwm.core.advection import (FIFTH_ORDER_STENCIL_AXIS, VERTICAL_ADV_ORDERS, integrating_backward,
                                      scalar_horizontal_order, vertical_orders)
    if moist.WRF_EXACT or not (arwen_plus.on(PART, cfg) or arwen_plus.moist_part(PART, cfg)):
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
    from gpuwm.boundary_fields import HELD_BOUNDARY_FIELDS, potential_external_scalar_fields
    from gpuwm.core.moist import TRACER_NAMES
    from gpuwm.ingest import lateral_bc as lbc
    if state.lateral_boundaries is None:
        return {}, (0, 0), ()
    interval, dtbc, dt, spec_exp = lbc._active_device_interval(state, cfg)
    if cfg.nested:
        forced, held = [name for name in names if name in interval.fields], frozenset()
    else:
        held = frozenset(name for name in potential_external_scalar_fields(cfg) if name in interval.fields)
        forced = [name for name in names if name in interval.fields and (
            name in held or (name in lbc.COUPLED_SCALAR_STATE_FIELDS and name not in TRACER_NAMES
                             and name not in HELD_BOUNDARY_FIELDS))]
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
    room = state.scratch((SCALAR_FRAMES, nz, frame), "arwen_plus_scalar_frame")
    out = {name: room[n] for n, name in enumerate(forced)}
    if not take:
        return out, (rings, frame), forced
    width = interval.fields[forced[0]].west.value.shape[-1]
    fcx, gcx = lbc._resident_weights(state, width, cfg.spec_zone, cfg.relax_zone, dt, spec_exp,
                                     wrf_real=bool(cfg.nested), timescale_s=lbc.relax_timescale_seconds(cfg))
    for part in _batches(forced, STAGE_MAX):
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
            (_by_value(tables, sources, masses, [_ptr(out[name]) for name in part]),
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
        self.sweep_ready = False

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


def rolling_sources(state, cfg, fixed, dt_final):
    """Rotate distinct buffers in ordered Thompson and NSSL steps.

    The caller excludes stage hooks and whole-RK capture. The ordinary
    packed path remains available for individual stage calls.
    """
    import cupy as cp
    from gpuwm.core import ad_seams, arwen_plus, dycore_fast, launch_observer
    from gpuwm.core.advection import vertical_orders
    if (cfg.mp_physics not in (8, 18) or not cfg.specified or cfg.nested or not state.has_msf
            or not fixed or cfg.spec_zone < 1 or cfg.zadvect_implicit
            or getattr(state, "_dfi_diagnostics", None) is not None
            or getattr(state, "chem", None) is not None
            or launch_observer.OBSERVER is not None or ad_seams.HANDLER is not None
            or not arwen_plus.moist_part(PART, cfg) or not dycore_fast.advection_enabled()
            or vertical_orders(cfg)[0] != 3 or not holds(state, cfg)):
        return None
    nz, ny, nx = shape = state.p.shape
    species = _species(state, cfg)
    if ((nz + 1) * (ny + 1) * (nx + 1) >= 2**30
            or -(-ny // (_SWEEP_ROWS - 3)) * LIMITER_MAX > 65535
            or len(species) != (8 if cfg.mp_physics == 8 else 16)
            or any(opt != 1 for _, _, opt in species)):
        return None
    if cfg.mp_physics == 8:
        # The mapped filter emits the two support maps before the RK loop.
        # Keep the ordinary slots for extended inventories and other closures.
        from gpuwm.core.moist import ICE_MASS_SPECIES, SPECIES, THOMPSON_NUMBER_SPECIES
        if tuple(name for name, _, _ in species) != SPECIES + ICE_MASS_SPECIES + THOMPSON_NUMBER_SPECIES:
            return None
        entry = _OCC.get(state)
        if entry is None or entry[1] is None or entry[1][0] != shape:
            return None
    arrays = [(name, getattr(state, name), getattr(state, name + "0")) for name, _, _ in species]
    operands = [(live, saved, fixed.get(name)) for name, live, saved in arrays]
    tke = None
    if getattr(state, "tke", None) is not None:
        # A seventeenth row has no boundary table or activity bit.
        # Its saved and held values share the RK2 lifetime of moisture.
        # Keep the original route if a sparse plan is in use.
        if _USE_STAGE_OCCUPANCY or cfg.km_opt != 2 or not arwen_plus.les_child(cfg):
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
    return _RollingSources(fixed, arrays, dt_final, tke)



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
    roll = rolling and not first
    middle = roll and not final
    if roll and (not sweep or implicit is not None or final != fixed_tendencies.exposed):
        raise RuntimeError("inconsistent ordered scalar stage sequence")
    mark = sweep and vorder == 3 and (cfg.mp_physics == 8 or _USE_STAGE_OCCUPANCY and cfg.mp_physics == 18) and nz <= 64
    limit = 2 if ordered and cfg.mp_physics == 18 else LIMITER_MAX
    # With separate rolling outputs the sweep is independent of the
    # three reusable workspace slots. Interleave four species per launch.
    rolling_sweep = (roll and final and fixed_tendencies.sweep_ready and mark
                     and 4 * sweep_y <= 65535 and all(clamp for _, clamp, _ in species))
    if rolling_sweep:
        limit = 4
    compact = sweep and limit == LIMITER_MAX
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
    if rolling and not final and fixed_tendencies.tke is not None:
        # The specified outer cell is replaced by TKE's flow boundary.
        # It takes no entry in the table of sixteen forced rings. Bound it
        # after this update. RK2 folds the source for the ordinary PD solve.
        live_tke, saved_tke, rate_tke = fixed_tendencies.tke
        rows.append((live_tke, saved_tke, None, rate_tke, None, False, 1))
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
    occ_entry = _OCC.get(state) if _USE_STAGE_OCCUPANCY else None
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
    # and held rows through the fold. Use the same occupancy record that
    # was validated against those pointers at the start of this step.
    if rolling and first:
        fixed_tendencies.occupancy = occ_entry if use_sparse_stage else None
    banded = (rolling and not final and rate is None and occ_entry is not None
              and fixed_tendencies.occupancy is occ_entry)
    if banded:
        src_map = occ_info[1]
        band = 12 if cfg.mp_physics == 8 else 20
        bands = (grid[1] + band - 1) // band
        band_grid = (grid[0], band, bands * nz)
        banded = bands * nz <= 65535
        if banded and middle:
            occ_buf[4].fill(0)
            fixed_tendencies.sweep_ready = True
    if use_sparse_stage or use_r5_rk3 or banded:
        rows = _group_sparse_rows(rows_named, cfg.mp_physics, final)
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
        if not limited:
            if ordered and order == 5:
                # Vapor accumulates into a zeroed tendency even without LBCs.
                if part[0][0] is state.qv:
                    clamps[0] |= 2
            # On the first stage the live scalar is still the time-t one, so its copy is the stencil and the result
            # goes straight into the state.
            out = start if middle else live if first else [_ptr(array) for array in room[:n]]
            if banded:
                flags = [src_map[addr] << 8 for addr in start]
                pack = _by_value(live if middle else start, start, *sources, out,
                                 sources[1] if middle else nothing, flags)
                unit = "scalar_pack_banded_middle" if middle else "scalar_pack_banded_first"
                _kernel(unit, n, False, 3, True)(
                    band_grid, _BLOCK,
                    (pack, ru, rv, ww, state.rdnw, state.fnm, state.fnp, state.c1h, state.c2h,
                     mu0, mu, state.msft, dx_inv, dy_inv, dt_eff, *sizes, spec_zone, np.int32(rings),
                     np.int32(frame), fixed_tendencies.dt_final, occ_buf[0], occ_buf[1],
                     occ_buf[2 if middle else 0], occ_buf[4 if middle else 2]))
            elif middle:
                _kernel("scalar_pack_middle", n, weno, order, ordered)(
                    stencil_grid, _BLOCK,
                    (_by_value(live, start, *sources, out, sources[1], clamps), ru, rv, ww,
                     state.rdnw, state.fnm, state.fnp, state.c1h, state.c2h, mu0, mu, state.msft,
                     np.uint64(_ptr(rate)), dx_inv, dy_inv, dt_eff) + sizes
                    + (has_msf, np.int32(5 if weno else vorder), spec_zone, np.int32(rings), np.int32(frame),
                       fixed_tendencies.dt_final))
            elif use_sparse_stage and not weno and order == 3:
                sp_used = True
                sp_flags = [int(row[5]) | (2 if first else 0) | (src_map[row[1].data.ptr] << 8) for row in part]
                sp_sc = [occ_buf.data.ptr] + [0] * (n - 1)
                _kernel("scalar_pack_stage", n, False, 3, True, False, True)(
                    stencil_grid, _BLOCK,
                    (_by_value(start if first else live, start, *sources, out, sp_sc, sp_flags), ru, rv, ww,
                     state.rdnw, state.fnm, state.fnp, state.c1h, state.c2h, mu0, mu, state.msft,
                     np.uint64(_ptr(rate)), dx_inv, dy_inv, dt_eff) + sizes
                    + (has_msf, np.int32(3), spec_zone, np.int32(rings), np.int32(frame)))
            else:
                _kernel("scalar_pack_stage", n, weno, order, ordered)(
                    stencil_grid, _BLOCK,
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
                    scale = [bitmap[4].data.ptr] * n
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
                    _kernel("scalar_pack_fold", n, weno, order, ordered, occupied)(
                        grid, _BLOCK,
                        (_by_value(live, start, *sources, folded, scale, clamps), state.c1h, state.c2h, mu0, dt_eff)
                        + sizes + (np.int32(rings), np.int32(frame)))
                arguments = (
                    _by_value(live, folded, nothing, nothing, nothing, out, scale, clamps), ru, rv, ww, mu0, mu,
                    state.c1h, state.c2h, state.rdnw, state.fnm, state.fnp, state.msft,
                    DTYPE(cfg.dx), DTYPE(cfg.dy), dx_inv, dy_inv, dt_eff) + sizes + (
                    # advect_scalar_wenopd: fifth order, and the upwind low-order flux on every vertical face
                    has_msf, np.int32(5 if weno else vorder), np.int32(vorder == 5 and not weno), spec_zone)
                if sweep:
                    # One block traverses an entire 29 x 15 set of columns
                    # for one species. Rolling storage separates both stencil
                    # operands from the destination through the whole sweep.
                    sweep_grid = ((nx + 28) // 29, sweep_y * n, 1)
                    unit = "scalar_pack_rolling_sweep" if rolling_sweep else "scalar_pack_sweep"
                    _kernel(unit, n, weno, order, ordered, occupied)(
                        sweep_grid, (32, height, 1), arguments)
                else:
                    _kernel("scalar_pack_scale", n, weno, order, ordered)(stencil_grid, _BLOCK, arguments)
                    _kernel("scalar_pack_apply", n, weno, order, ordered)(stencil_grid, _BLOCK, arguments)
        if (final or not first) and not roll:
            if r5_used:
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
            for row in part:
                ieva.solve_updated(state, row[0], implicit[1], mu, dt_eff, ring=cfg.spec_zone)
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

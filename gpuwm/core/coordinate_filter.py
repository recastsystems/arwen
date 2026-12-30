"""Mapped mass rows and dry rows, model-level mixing plus untapered sixth-order diffusion.

Share the masses, map factors and Kh across scalars. Keep the FP32 grouping
of diff6.cu and the zero, horizontal, x-filter, y-filter accumulation order.
For bounded non-periodic dry rows (u, v, w, theta), fuse diff_opt1, untapered
diff6 (including the u/v seam faces) and use the original CuPy division
for the final map-factor coupling.
"""
from functools import lru_cache

_CUDA = r"""
struct MixRows {
    const float* source[MIX_ROWS];
    float* dest[MIX_ROWS];
#if SAVE_SOURCES
    float* saved[MIX_ROWS];
#endif
};

__device__ __forceinline__
float diff6_increment(const float* f, int p, int stride,
                      float mlo, float mhi, float factor) {
    float left = f[p-stride], center = f[p], right = f[p+stride];
    float lo = __fmul_rn(10.0f, center - left)
             - __fmul_rn(5.0f, right - f[p-2*stride]) + (f[p+2*stride] - f[p-3*stride]);
    float hi = __fmul_rn(10.0f, right - center)
             - __fmul_rn(5.0f, f[p+2*stride] - left) + (f[p+3*stride] - f[p-2*stride]);
    if (lo * (center - left) <= 0.0f) lo = 0.0f;
    if (hi * (right - center) <= 0.0f) hi = 0.0f;
    return __fmul_rn(factor, __fmul_rn(mhi, hi) - __fmul_rn(mlo, lo));
}

extern "C" __global__
void __launch_bounds__(256, 5) coordinate_filter(MixRows rows, const float* __restrict__ kh, const float* __restrict__ mut,
                       const float* __restrict__ c1, const float* __restrict__ c2, const float* __restrict__ msft,
                       const float* __restrict__ msfu, const float* __restrict__ msfv,
                       float rdx, float rdy, float coef, int nz, int ny, int nx,
                       unsigned* __restrict__ occ_q, unsigned* __restrict__ occ_f)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z;
    unsigned act_q = 0u, act_f = 0u;
    if (i < nx && j < ny) {
        int idx = (k * ny + j) * nx + i;
        Diff1 q = {rows.source[0],kh,mut,c1,c2,rows.source[0],msft,msfu,msfv,nz,ny,nx,0,1,1,0,rdx,rdy};
        bool filter = i >= 3 && j >= 3 && i < nx - 3 && j < ny - 3;
        float m = q.mass(k,j,i);
        float ml = 0.5f * (q.mass(k,j,i-1) + m), mr = 0.5f * (m + q.mass(k,j,i+1));
        float mb = 0.5f * (q.mass(k,j-1,i) + m), mt = 0.5f * (m + q.mass(k,j+1,i));
        float factor = __fmul_rn(coef, msft[j*nx+i]);
#pragma unroll
        for (int n = 0; n < MIX_ROWS; ++n) {
            q.field = rows.source[n];
            float t = d1add(0.0f, wrf_diff_opt1_value(q,k,j,i));
            if (filter) {
                t = d1add(t, diff6_increment(q.field, idx, 1, ml, mr, factor));
                t = d1add(t, diff6_increment(q.field, idx, nx, mb, mt, factor));
            }
            rows.dest[n][idx] = t;
#if SAVE_SOURCES
            // qv0 is already complete. Store the other center words
            // directly, including -0, subnormals and NaN payloads.
            if (n != 0) rows.saved[n][idx] = q.field[idx];
#endif
            if (occ_q != nullptr) {
                if (__float_as_uint(q.field[idx]) != 0u) act_q |= (1u << n);
                if (__float_as_uint(t) != 0u) act_f |= (1u << n);
            }
        }
    }
    if (occ_q != nullptr) {
        __shared__ unsigned sh_q[8], sh_f[8];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            act_q |= __shfl_down_sync(0xffffffffu, act_q, o);
            act_f |= __shfl_down_sync(0xffffffffu, act_f, o);
        }
        if (threadIdx.x == 0) {
            sh_q[threadIdx.y] = act_q;
            sh_f[threadIdx.y] = act_f;
        }
        __syncthreads();
        if (threadIdx.x == 0 && threadIdx.y == 0) {
            unsigned qbits = 0u, fbits = 0u;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                qbits |= sh_q[w];
                fbits |= sh_f[w];
            }
            int bidx = (blockIdx.y * gridDim.x + blockIdx.x) * nz + k;
            occ_q[bidx] = qbits;
            occ_f[bidx] = fbits;
        }
    }
}
"""

_DRY_CUDA = r"""
__device__ __forceinline__
float d6_inc_ptr(const float* f, int p, int stride,
                 float mlo, float mhi, float factor) {
    float left = f[p - stride], center = f[p], right = f[p + stride];
    float lo = __fmul_rn(10.0f, center - left)
             - __fmul_rn(5.0f, right - f[p - 2 * stride]) + (f[p + 2 * stride] - f[p - 3 * stride]);
    float hi = __fmul_rn(10.0f, right - center)
             - __fmul_rn(5.0f, f[p + 2 * stride] - left) + (f[p + 3 * stride] - f[p - 2 * stride]);
    if (lo * (center - left) <= 0.0f) lo = 0.0f;
    if (hi * (right - center) <= 0.0f) hi = 0.0f;
    return __fmul_rn(factor, __fmul_rn(mhi, hi) - __fmul_rn(mlo, lo));
}

__device__ __forceinline__
float d6_theta_val(const float* thp, const float* thb, int p) {
    return thb != nullptr ? __fadd_rn(__fsub_rn(thb[p], 300.0f), thp[p]) : thp[p];
}

__device__ __forceinline__
float d6_inc_theta(const float* thp, const float* thb, int p, int stride,
                   float mlo, float mhi, float factor) {
    float left = d6_theta_val(thp, thb, p - stride);
    float center = d6_theta_val(thp, thb, p);
    float right = d6_theta_val(thp, thb, p + stride);
    float lo = __fmul_rn(10.0f, center - left)
             - __fmul_rn(5.0f, right - d6_theta_val(thp, thb, p - 2 * stride))
             + (d6_theta_val(thp, thb, p + 2 * stride) - d6_theta_val(thp, thb, p - 3 * stride));
    float hi = __fmul_rn(10.0f, right - center)
             - __fmul_rn(5.0f, d6_theta_val(thp, thb, p + 2 * stride) - left)
             + (d6_theta_val(thp, thb, p + 3 * stride) - d6_theta_val(thp, thb, p - 2 * stride));
    if (lo * (center - left) <= 0.0f) lo = 0.0f;
    if (hi * (right - center) <= 0.0f) hi = 0.0f;
    return __fmul_rn(factor, __fmul_rn(mhi, hi) - __fmul_rn(mlo, lo));
}

extern "C" __global__
void __launch_bounds__(256, 5) coordinate_filter_dry(
    const float* __restrict__ field, const float* __restrict__ xk,
    const float* __restrict__ mut, const float* __restrict__ c1, const float* __restrict__ c2,
    const float* __restrict__ base,
    const float* __restrict__ msft, const float* __restrict__ msfu, const float* __restrict__ msfv,
    const float* __restrict__ d6_field, const float* __restrict__ d6_thb,
    float* __restrict__ dest,
    float rdx, float rdy, float coef, int nz, int ny, int nx)
{
    constexpr int STAG = DRY_STAG;
    constexpr int IS_THETA = DRY_IS_THETA;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z;
    int nxs = nx + (STAG == 1);
    int nys = ny + (STAG == 2);
    int nzs = nz + (STAG == 3);
    if (i >= nxs || j >= nys || k >= nzs) return;
    int idx = (k * nys + j) * nxs + i;
    Diff1 q = {field, xk, mut, c1, c2, base, msft, msfu, msfv, nz, ny, nx, STAG, 1, 1, IS_THETA, rdx, rdy};
    float t = d1add(0.0f, wrf_diff_opt1_value(q, k, j, i));
    float map_v = (STAG == 1) ? msfu[j * (nx + 1) + i]
                : (STAG == 2) ? msfv[j * nx + i]
                : msft[j * nx + i];
    bool filter = (i >= 3) && (i <= nx - 4 + (STAG == 1))
               && (j >= 3) && (j <= ny - 4 + (STAG == 2))
               && (STAG != 3 || (k >= 1 && k <= nz - 1));
    if (filter) {
        float c1k = c1[k], c2k = c2[k];
        auto cm = [&](int jj, int ii) -> float {
            return __fadd_rn(__fmul_rn(c1k, mut[jj * nx + ii]), c2k);
        };
        float mx0, mx1, my0, my1;
        if (STAG == 1) {
            float m_l = cm(j, i - 1), m_c = cm(j, i);
            float m_bl = cm(j - 1, i - 1), m_bc = cm(j - 1, i);
            float m_tl = cm(j + 1, i - 1), m_tc = cm(j + 1, i);
            mx0 = m_l;
            mx1 = m_c;
            my0 = 0.25f * (((m_bl + m_bc) + m_l) + m_c);
            my1 = 0.25f * (((m_l + m_c) + m_tl) + m_tc);
        } else if (STAG == 2) {
            float m_b = cm(j - 1, i), m_c = cm(j, i);
            float m_bl = cm(j - 1, i - 1), m_br = cm(j - 1, i + 1);
            float m_cl = cm(j, i - 1), m_cr = cm(j, i + 1);
            mx0 = 0.25f * (((m_bl + m_b) + m_cl) + m_c);
            mx1 = 0.25f * (((m_b + m_br) + m_c) + m_cr);
            my0 = m_b;
            my1 = m_c;
        } else {
            float m_c = cm(j, i);
            mx0 = 0.5f * (cm(j, i - 1) + m_c);
            mx1 = 0.5f * (m_c + cm(j, i + 1));
            my0 = 0.5f * (cm(j - 1, i) + m_c);
            my1 = 0.5f * (m_c + cm(j + 1, i));
        }
        float factor = __fmul_rn(coef, map_v);
        if (IS_THETA) {
            t = d1add(t, d6_inc_theta(d6_field, d6_thb, idx, 1, mx0, mx1, factor));
            t = d1add(t, d6_inc_theta(d6_field, d6_thb, idx, nxs, my0, my1, factor));
        } else {
            t = d1add(t, d6_inc_ptr(d6_field, idx, 1, mx0, mx1, factor));
            t = d1add(t, d6_inc_ptr(d6_field, idx, nxs, my0, my1, factor));
        }
    }
    dest[idx] = t;
}
"""

def _unit(cfg):
    from gpuwm.core.wrf_later import chosen
    return chosen("diff_opt1", cfg)


@lru_cache(maxsize=32)
def _kernel(device, count, save=False, unit="diff_opt1"):
    from gpuwm.core import kernels, wrf_later
    code = wrf_later.source(unit) + f"\n#define MIX_ROWS {count}\n#define SAVE_SOURCES {int(save)}\n" + _CUDA
    module = kernels.compile_diffusion_source(
        code, f"coordinate_filter_occ[{count},{int(save)}]{unit.removeprefix('diff_opt1')}", kernels.module_options("diff_opt1"))
    return module.get_function("coordinate_filter")


@lru_cache(maxsize=32)
def _dry_kernel(device, stag, is_theta, unit="diff_opt1"):
    from gpuwm.core import kernels, wrf_later
    code = (wrf_later.source(unit)
            + f"\n#define DRY_STAG {int(stag)}\n#define DRY_IS_THETA {int(bool(is_theta))}\n"
            + _DRY_CUDA)
    module = kernels.compile_diffusion_source(
        code, f"coordinate_filter_dry[{stag},{int(bool(is_theta))}]{unit.removeprefix('diff_opt1')}",
        kernels.module_options("diff_opt1"))
    return module.get_function("coordinate_filter_dry")


def launch_dry(state, cfg, field, xk, mut, c1, c2, base, d6_field, dest,
               stag: int, is_theta: bool, factor: float, dt: float, divide_msf: bool):
    import cupy as cp
    import numpy as np

    nz, ny, nx = state.p.shape
    nlev, nys, nxs = field.shape
    grid = ((nxs + 31) // 32, (nys + 7) // 8, nlev)
    coef = np.float32(factor) * np.float32(0.015625) / (np.float32(2.0) * np.float32(dt))
    d6_thb = state.thb if (is_theta and state.thb.ndim == 3) else np.uint64(0)
    device = int(cp.cuda.Device().id)
    _dry_kernel(device, stag, is_theta, _unit(cfg))(
        grid, (32, 8, 1),
        (field, xk, mut, c1, c2, base, state.msft, state.msfu, state.msfv,
         d6_field, d6_thb, dest,
         np.float32(1 / cfg.dx), np.float32(1 / cfg.dy), coef,
         np.int32(nz), np.int32(ny), np.int32(nx)))
    if divide_msf:
        # Match _couple_dry_mixing_map_factor even on subnormal inputs.
        # diff_opt1's division can retain words that CuPy flushes to zero.
        msf = state.msfu if stag == 1 else state.msfv if stag == 2 else state.msft
        dest[:] /= msf[None]


def launch(state, cfg, rows, kh, mut, factor, dt, *, snapshot=None):
    import cupy as cp
    import numpy as np
    from gpuwm.core import scalar_pack as _sp
    from gpuwm.core.scalar_pack import _by_value, _batches

    nz, ny, nx = kh.shape
    gx32, gy8 = (nx + 31) // 32, (ny + 7) // 8
    grid = (gx32, gy8, nz)
    coef = np.float32(factor) * np.float32(0.015625) / (np.float32(2.0) * np.float32(dt))
    args = (kh, mut, state.c1h, state.c2h, state.msft, state.msfu, state.msfv,
            np.float32(1 / cfg.dx), np.float32(1 / cfg.dy), coef,
            np.int32(nz), np.int32(ny), np.int32(nx))
    device = int(cp.cuda.Device().id)
    batches = _batches(rows, 16)
    if snapshot and (len(batches) != 1 or len(snapshot) + 1 != len(rows)
                     or any(saved is not x for (_, saved), (x, _) in zip(snapshot, rows[1:]))):
        for live, saved in snapshot:
            saved[...] = live
        snapshot = None
    ticket = _sp._COLLECT.get()
    record_occ = (ticket is not None and ticket.state is state
                  and len(batches) == 1 and len(rows) == 16
                  and not cp.cuda.get_current_stream().is_capturing())
    occ_q = occ_f = np.uint64(0)
    if record_occ:
        nblk = gx32 * gy8 * nz
        prev = _sp._OCC.get(state)
        occ = prev[0] if prev is not None else None
        if occ is None or occ.shape != (5, nblk) or occ.device.id != device:
            occ = cp.empty((5, nblk), dtype=cp.uint32)
        occ_q, occ_f = occ[0], occ[1]
        batch = batches[0]
        ticket.entry = (
            occ,
            (
                (nz, ny, nx),
                {x.data.ptr: idx for idx, (x, _) in enumerate(batch)},
                {y.data.ptr: idx for idx, (_, y) in enumerate(batch)},
                False,
            ),
        )
    else:
        if ticket is not None and ticket.state is state:
            ticket.entry = None
    # Kh, masses and map factors are disjoint from the tendency rows.
    # Read them once for the whole NSSL inventory when it fits.
    for batch in batches:
        src = [x.data.ptr for x, _ in batch]
        dest = [y.data.ptr for _, y in batch]
        if snapshot:
            # The occupancy map above still names the saved arrays used
            # by scalar transport, independently of where we read them.
            live = [src[0]] + [x.data.ptr for x, _ in snapshot]
            pointers = _by_value(live, dest, src)
        else:
            pointers = _by_value(src, dest)
        _kernel(device, len(batch), bool(snapshot), _unit(cfg))(grid, (32, 8, 1), (pointers, *args, occ_q, occ_f))

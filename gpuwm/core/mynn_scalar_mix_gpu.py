"""Device launchers for the MYNN mixscalars arms (W4 full admission, GPU).

Launches the two kernels of the NEW translation unit
``gpuwm/core/kernels/mynn_scalar_mix.cu`` — the frozen ``mynn_pbl.cu`` is
never touched.  CPU reference of record: :mod:`gpuwm.core.mynn_scalar_mix`
(bit-exact vs the anchored ``w4-oracle-fixtures`` family); the
probe harness ``tools/mynn_pbl_wrf461_oracle/probe_mynn_scalar_mix_gpu.py``
gates these launchers against it column-for-column over every fixture case.

The separate local diffusion solve can share one matrix across species.
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

from gpuwm.core.kernels import get_kernel

DTYPE = np.float32
_TPB = 128
_BATCH = True
_BATCH_TPB = 64
_BATCH_MODULES = {}
_BATCH_LOCK = threading.Lock()
_BATCH_NAMES = tuple(f"scalar_pblmix_batch<{n}>" for n in range(1, 6))
#: CuPy adds the switch for the smallest numbers itself. Named here as well, NVRTC 12.8 refused the program.
_BATCH_OPTIONS = ("-std=c++17", "-fmad=true")

_BATCH_SOURCE = r"""
template<int N>
__global__ void scalar_pblmix_batch(
    const real* __restrict__ q0, const real* __restrict__ q1,
    const real* __restrict__ q2, const real* __restrict__ q3,
    const real* __restrict__ q4,
    real* __restrict__ r0, real* __restrict__ r1,
    real* __restrict__ r2, real* __restrict__ r3, real* __restrict__ r4,
    const real* __restrict__ dz, const real* __restrict__ rho,
    const real* __restrict__ kh, real dt_scalar, const real* __restrict__ dt_col,
    real* __restrict__ work, int nz, int ncol, int lo, int pitch,
    int dz_pitch, int rho_pitch)
{
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= ncol) return;
    const real* const q[] = {q0, q1, q2, q3, q4};
    real* const rate[] = {r0, r1, r2, r3, r4};
    const real dt = dt_col ? dt_col[col] : dt_scalar;
    const int top = nz - 1;
    real* const a = work + col;
    real* const b = a + nz * ncol;
    real rhs[N];

    real z = dz[top * dz_pitch + col];
    real density = rho[top * rho_pitch + col];
    real upper = 0.0f, next_a = 0.0f, next_b = 1.0f;
    #pragma unroll 1
    for (int k = top; k >= 0; --k) {
        const int i = k * pitch + lo + col;
        real qk[N];
        #pragma unroll
        for (int s = 0; s < N; ++s)
            qk[s] = q[s][i];

        real lower = 0.0f, z_below = 0.0f, rho_below = 0.0f;
        if (k > 0) {
            z_below = dz[(k - 1) * dz_pitch + col];
            rho_below = rho[(k - 1) * rho_pitch + col];
            const real diffusivity = kh[i];
            const real rhoz = SMX_DIV(
                SMX_ADD(SMX_MUL(density, z_below), SMX_MUL(rho_below, z)),
                SMX_ADD(z_below, z));
            lower = SMX_DIV(SMX_MUL(SMX_MUL(2.0f, rhoz), diffusivity),
                            SMX_ADD(z, z_below));
        }
        real ak = 0.0f, bk = 1.0f, ck = 0.0f;
        if (k != top) {
            ak = SMX_DIV(SMX_DIV(SMX_MUL(-lower, dt), z), density);
            bk = SMX_ADD(1.0f, SMX_DIV(SMX_DIV(
                SMX_MUL(dt, SMX_ADD(lower, upper)), z), density));
            ck = SMX_DIV(SMX_DIV(SMX_MUL(-upper, dt), z), density);
        }
        #pragma unroll
        for (int s = 0; s < N; ++s) {
            real d = qk[s];
            if (k != top)
                d = SMX_SUB(d, SMX_DIV(SMX_MUL(ck, rhs[s]), next_b));
            rate[s][i] = rhs[s] = d;
        }
        if (k != top)
            bk = SMX_SUB(bk, SMX_DIV(SMX_MUL(ck, next_a), next_b));
        a[k * ncol] = next_a = ak;
        b[k * ncol] = next_b = bk;
        upper = lower;
        z = z_below;
        density = rho_below;
    }

    real prev_b = 1.0f;
    #pragma unroll 1
    for (int k = 0; k < nz; ++k) {
        const int i = k * pitch + lo + col;
        const real ak = a[k * ncol], bk = b[k * ncol];
        real qk[N], down[N];
        #pragma unroll
        for (int s = 0; s < N; ++s) {
            qk[s] = q[s][i];
            down[s] = rate[s][i];
        }
        #pragma unroll
        for (int s = 0; s < N; ++s) {
            real d = down[s];
            // The top row still multiplies by zero.
            if (k != 0)
                d = SMX_SUB(d, SMX_DIV(SMX_MUL(ak, rhs[s]), prev_b));
            rhs[s] = d;
            const real solved = SMX_DIV(d, bk);
            rate[s][i] = SMX_DIV(SMX_SUB(solved, qk[s]), dt);
        }
        prev_b = bk;
    }
}
"""


def _batch_source():
    path = Path(__file__).with_name("kernels") / "mynn_scalar_mix.cu"
    helpers = path.read_text(encoding="utf-8").split('extern "C"', 1)[0]
    return "typedef float real;\n" + helpers + _BATCH_SOURCE


def _kernel(count):
    import cupy as cp

    device = int(cp.cuda.runtime.getDevice())
    module = _BATCH_MODULES.get(device)
    if module is None:
        with _BATCH_LOCK:
            module = _BATCH_MODULES.get(device)
            if module is None:
                source = _batch_source()
                module = cp.RawModule(code=source, options=_BATCH_OPTIONS,
                                      name_expressions=_BATCH_NAMES)
                module.compile()
                from gpuwm.certify.kernel_manifest import record_module
                record_module("gpuwm.core.mynn_scalar_mix_gpu:scalar_pblmix_batch", source=source,
                              options=_BATCH_OPTIONS, module=module)
                _BATCH_MODULES[device] = module
    return module.get_function(_BATCH_NAMES[count - 1])


#: Must match SMX_SOLVE_SCRATCH_FLOATS in kernels/mynn_scalar_mix.cu.
def _solve_scratch_floats(nz: int) -> int:
    return 7 * nz + 1


def _device_2d(cp, value, shape, name):
    array = cp.asfortranarray(cp.asarray(value, dtype=DTYPE))
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {array.shape}")
    return array


def mynn_mix_scalar_columns_cuda(
    qn, dz, rho, dfh, s_aw, s_awqn, delt, *, scratch=None,
):
    """One stock qn tridiagonal solve + tendency for a column batch.

    Device twin of :func:`gpuwm.core.mynn_scalar_mix.mix_scalar_column`;
    the ``dtz``/``rhoinv``/``khdz``/``hdz``/``dzinv`` arrays the CPU
    reference consumes are rebuilt in-kernel op-for-op from the primitive
    driver arrays (``module_bl_mynn.F:4137-4171`` construction including
    the ``:4163-4169`` stability floors).  Returns ``(qn2, dqn)`` on
    device, both ``(ncol, nz)``.
    """

    import cupy as cp

    qn = cp.asfortranarray(cp.asarray(qn, dtype=DTYPE))
    if qn.ndim != 2:
        raise ValueError("qn must have shape (ncol, nz)")
    ncol, nz = qn.shape
    if nz < 4:
        raise ValueError("MYNN mixscalars solve requires nz >= 4")
    dz = _device_2d(cp, dz, (ncol, nz), "dz")
    rho = _device_2d(cp, rho, (ncol, nz), "rho")
    dfh = _device_2d(cp, dfh, (ncol, nz), "dfh")
    s_aw = _device_2d(cp, s_aw, (ncol, nz + 1), "s_aw")
    s_awqn = _device_2d(cp, s_awqn, (ncol, nz + 1), "s_awqn")
    delt = cp.asfortranarray(cp.asarray(delt, dtype=DTYPE))
    if delt.shape != (ncol,):
        raise ValueError(f"delt must have shape ({ncol},)")
    qn2 = cp.empty((ncol, nz), dtype=DTYPE, order="F")
    dqn = cp.empty((ncol, nz), dtype=DTYPE, order="F")
    if scratch is None:
        scratch = cp.empty((ncol, _solve_scratch_floats(nz)), dtype=DTYPE, order="F")
    blocks = (ncol + _TPB - 1) // _TPB
    kernel = get_kernel("mynn_scalar_mix", "mynn_mix_scalar_columns")
    kernel(
        (blocks,), (_TPB,),
        (qn, dz, rho, dfh, s_aw, s_awqn, delt, qn2, dqn, scratch,
         np.int32(nz), np.int32(ncol)),
    )
    return qn2, dqn


def mynn_dmp_qn_flux_columns_cuda(
    qn, dz, zw, up_w, up_a, ent, rhoz, psig_w, plume_active,
    limiter_adjustment, *, scratch=None,
):
    """One species' ``s_awqn`` for a column batch.

    Device twin of :func:`gpuwm.core.mynn_scalar_mix.dmp_qn_flux_column`.
    ``up_w``/``up_a`` are ``(ncol, nz+1, nup)`` (``up_a`` PRE-limiter),
    ``ent`` is ``(ncol, nz, nup)``, ``rhoz`` is ``(ncol, nz)``;
    ``psig_w``/``limiter_adjustment`` are ``(ncol,)`` float32 and
    ``plume_active`` is ``(ncol,)`` int32 (WRF's ``NUP2 > 0`` gate).
    Returns ``s_awqn`` on device, ``(ncol, nz+1)``.
    """

    import cupy as cp

    qn = cp.asfortranarray(cp.asarray(qn, dtype=DTYPE))
    if qn.ndim != 2:
        raise ValueError("qn must have shape (ncol, nz)")
    ncol, nz = qn.shape
    up_w = cp.ascontiguousarray(
        cp.asarray(up_w, dtype=DTYPE).transpose(1, 2, 0)).transpose(2, 0, 1)
    if up_w.ndim != 3 or up_w.shape[:2] != (ncol, nz + 1):
        raise ValueError("up_w must have shape (ncol, nz+1, nup)")
    nup = up_w.shape[2]
    dz = _device_2d(cp, dz, (ncol, nz), "dz")
    zw = _device_2d(cp, zw, (ncol, nz + 1), "zw")
    up_a = cp.ascontiguousarray(
        cp.asarray(up_a, dtype=DTYPE).transpose(1, 2, 0)).transpose(2, 0, 1)
    if up_a.shape != (ncol, nz + 1, nup):
        raise ValueError(f"up_a must have shape ({ncol},{nz + 1},{nup})")
    ent = cp.ascontiguousarray(
        cp.asarray(ent, dtype=DTYPE).transpose(1, 2, 0)).transpose(2, 0, 1)
    if ent.shape != (ncol, nz, nup):
        raise ValueError(f"ent must have shape ({ncol},{nz},{nup})")
    rhoz = _device_2d(cp, rhoz, (ncol, nz), "rhoz")
    psig_w = cp.asfortranarray(cp.asarray(psig_w, dtype=DTYPE))
    limiter_adjustment = cp.ascontiguousarray(
        cp.asarray(limiter_adjustment, dtype=DTYPE))
    plume_active = cp.ascontiguousarray(
        cp.asarray(plume_active, dtype=np.int32))
    for name, array in (("psig_w", psig_w), ("plume_active", plume_active),
                        ("limiter_adjustment", limiter_adjustment)):
        if array.shape != (ncol,):
            raise ValueError(f"{name} must have shape ({ncol},)")
    s_awqn = cp.empty((ncol, nz + 1), dtype=DTYPE, order="F")
    if scratch is None:
        scratch = cp.empty((ncol, (nz + 1) * nup), dtype=DTYPE, order="F")
    blocks = (ncol + _TPB - 1) // _TPB
    kernel = get_kernel("mynn_scalar_mix", "mynn_dmp_qn_flux_columns")
    kernel(
        (blocks,), (_TPB,),
        (qn, dz, zw, up_w, up_a, ent, rhoz, psig_w, plume_active,
         limiter_adjustment, s_awqn, scratch,
         np.int32(nz), np.int32(nup), np.int32(ncol)),
    )
    return s_awqn


def scalar_pblmix_columns_cuda(qn, dz, rho, exch_h, delt, *, scratch=None):
    """WRF ``diff4d`` local scalar diffusion, in level-major column batches.

    Arrays have shape ``(ncol, nz)`` and include the prescribed top layer.
    ``exch_h`` is MYNN's output diffusivity (m2/s), at each layer's lower
    interface. Scalar number mixing ratios are passed without the humidity
    conversion applied to water species. Returns the solved number mixing
    ratio and its rate per second; the caller performs dry-mass coupling.
    Scratch is ``(ncol, 5*nz+1)`` FP32, so callers can reuse it per chunk.
    """
    import cupy as cp

    qn = cp.asfortranarray(cp.asarray(qn, dtype=DTYPE))
    if qn.ndim != 2 or qn.shape[1] < 2:
        raise ValueError("scalar_pblmix requires (ncol, nz) with nz >= 2")
    ncol, nz = qn.shape
    dz = _device_2d(cp, dz, qn.shape, "dz")
    rho = _device_2d(cp, rho, qn.shape, "rho")
    exch_h = _device_2d(cp, exch_h, qn.shape, "exch_h")
    delt = cp.ascontiguousarray(cp.broadcast_to(
        cp.asarray(delt, dtype=DTYPE), (ncol,)))
    solved = cp.empty(qn.shape, dtype=DTYPE, order="F")
    rate = cp.empty(qn.shape, dtype=DTYPE, order="F")
    if scratch is None:
        scratch = cp.empty((ncol, 5 * nz + 1), dtype=DTYPE, order="F")
    elif (scratch.shape != (ncol, 5 * nz + 1)
          or scratch.dtype != DTYPE or not scratch.flags.f_contiguous):
        raise ValueError("scalar_pblmix scratch must be FP32 Fortran-order "
                         "with shape (ncol, 5*nz+1)")
    get_kernel("mynn_scalar_mix", "scalar_pblmix_columns")(
        ((ncol + _TPB - 1) // _TPB,), (_TPB,),
        (qn, dz, rho, exch_h, delt, solved, rate, scratch,
         np.int32(nz), np.int32(ncol)),
    )
    return solved, rate


def _level_pitch(cp, a, name, n, nz, device):
    if (not isinstance(a, cp.ndarray) or a.dtype != DTYPE or a.shape != (n, nz)
            or (n > 1 and a.strides[0] != 4) or a.strides[1] % 4
            or a.strides[1] < 4 * n or a.strides[1] * nz >= 4 * 2**31
            or a.device.id != device):
        raise ValueError(f"{name} must be FP32 ({n}, {nz}) with contiguous levels")
    return np.int32(a.strides[1] // 4)


def _prepare_batch(sources, exch_h, delt, rates, scratch):
    """Check the domain and bind its pointers once before the walk."""
    import cupy as cp

    count = len(sources)
    if not 1 <= count <= 5 or len(rates) != count:
        return None
    device = cp.cuda.runtime.getDevice()
    if (not isinstance(exch_h, cp.ndarray) or exch_h.ndim != 2
            or exch_h.shape[0] < 2 or exch_h.size >= 2**31):
        return None
    nz, total = exch_h.shape
    for a in (exch_h, *sources, *rates):
        if (not isinstance(a, cp.ndarray) or a.dtype != DTYPE or a.shape != (nz, total)
                or not a.flags.c_contiguous or a.device.id != device):
            return None
    if (not isinstance(scratch, cp.ndarray) or scratch.dtype != DTYPE
            or not (scratch.flags.c_contiguous or scratch.flags.f_contiguous)
            or scratch.device.id != device):
        raise ValueError("scratch must be contiguous FP32 storage")
    if isinstance(delt, cp.ndarray):
        if (delt.dtype != DTYPE or delt.ndim != 1 or not delt.flags.c_contiguous
                or delt.device.id != device):
            raise ValueError("device delt must be a contiguous FP32 vector for this chunk")
        dt, dt_col = DTYPE(0), delt
    else:
        if np.ndim(delt) != 0:
            raise ValueError("host delt must be a scalar")
        dt, dt_col = DTYPE(delt), np.uint64(0)

    pad = (np.uint64(0),) * (5 - count)
    fields = (*sources, *pad, *rates, *pad)
    kernel = _kernel(count)

    def launch(lo, hi, dz, rho, chunk_exch_h=None):
        if not 0 <= lo < hi <= total:
            raise ValueError("columns must be a nonempty slice of the domain")
        n = hi - lo
        dz_pitch = _level_pitch(cp, dz, "dz", n, nz, device)
        rho_pitch = _level_pitch(cp, rho, "rho", n, nz, device)
        if scratch.size < 2 * nz * n:
            raise ValueError("scratch must hold at least 2*nz*ncol FP32 values")
        if isinstance(delt, cp.ndarray) and delt.size != n:
            raise ValueError("device delt must have one value per column")
        kernel(
            ((n + _BATCH_TPB - 1) // _BATCH_TPB,), (_BATCH_TPB,),
            (*fields, dz, rho, exch_h, dt, dt_col, scratch,
             np.int32(nz), np.int32(n), np.int32(lo), np.int32(total), dz_pitch, rho_pitch),
        )
    return launch


def scalar_pblmix_batch_cuda(sources, dz, rho, exch_h, delt, rates, *, columns, scratch):
    """Write the rates for columns [lo, hi) of one to five nonoverlapping fields.

    Sources, rates and exch_h cover the domain in (nz, total) order. The
    (hi-lo, nz) dz and rho views already start at lo. Pass delt as a host
    scalar or device vector for this chunk. Only the first 2*nz*(hi-lo)
    floats of the supplied work buffer are used.
    """
    launch = _prepare_batch(sources, exch_h, delt, rates, scratch)
    if launch is None:
        raise ValueError("expected 1 to 5 source/rate pairs and exch_h in FP32 C order (nz, total)")
    lo, hi = columns
    launch(lo, hi, dz, rho)


def scalar_pblmix_chunks(sources, exch_h, delt, rates, scratch):
    """Select one diffusion path for the whole column walk."""
    import cupy as cp

    if _BATCH:
        batch = _prepare_batch(sources, exch_h, delt, rates, scratch)
        if batch is not None:
            return batch

    def separate(lo, hi, dz, rho, chunk_exch_h=None):
        n, nz = dz.shape
        work = scratch[:n * (5 * nz + 1)].reshape((n, 5 * nz + 1), order="F")
        if chunk_exch_h is None:
            chunk_exch_h = cp.asfortranarray(exch_h[:, lo:hi].T)
        for source, target in zip(sources, rates):
            solved, rate = scalar_pblmix_columns_cuda(
                cp.asfortranarray(source[:, lo:hi].T), dz, rho, chunk_exch_h, delt, scratch=work)
            target[:, lo:hi] = rate.T
            del solved, rate
    return separate


__all__ = ["mynn_mix_scalar_columns_cuda", "mynn_dmp_qn_flux_columns_cuda",
           "scalar_pblmix_columns_cuda", "scalar_pblmix_batch_cuda", "scalar_pblmix_chunks"]

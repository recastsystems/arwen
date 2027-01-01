"""The MYNN PBL coupling layer: WRF's ``mynnedmf_wrapper_run``, on device.

``module_pbl_driver.F:1660-1721`` does **not** call ``mynn_bl_driver``.  It
calls ``mynnedmf_wrapper_run`` (``module_bl_mynn_wrapper.F``), and that
wrapper owns three things the column solver does not:

* the mixing-ratio to specific-humidity conversion on the way in
  (``:453-475``) and the reverse on the tendencies and the subgrid cloud
  water on the way out (``:587-607``);
* ``initflag = 1`` on ``itimestep == 1`` and 0 afterwards (``:1643-1647``),
  which is what selects ``mym_initialize`` over the carried state; and
* the per-``j``-row packing that gpuwm replaces with a single
  level-major column chunk, since every column is independent.

Keeping it in its own module rather than inside :mod:`gpuwm.core.physics`
means the unit conversions live next to the source anchor that justifies
them.  Losing either one is a silent O(qv) bias in the moisture tendency,
not a crash, which is the kind of defect that survives a smoke test.
"""

from __future__ import annotations

from collections.abc import Mapping

import threading
import numpy as np

from gpuwm.core import settled
from gpuwm.core.device_cache import cuda_cache
from gpuwm.core.kernels import get_kernel
from gpuwm.core.mynn_pbl_gpu import (
    _MynnOutputs,
    _flag_launch,
    _flag_mask,
    _nonfinite,
    mynn_bl_driver_cuda,
    mynn_pbl_kernel,
)
from gpuwm.core.mynn_pbl_scratch import (
    MYNN_PBL_COLUMN_CHUNK,
    MYNN_PBL_STAGE_LAYERS,
    MYNN_PBL_TENDENCY_FIELDS,
    MynnPblScratch,
    SLOT_STAGE_DX,
    SLOT_STAGE_LAYER,
    SLOT_ZERO_COLUMN,
    mynn_pbl_tendency_field_shapes,
    mynn_column_pieces,
    resolve_mynn_column_chunk,
)
# CuPy, or None on a machine without it (gpuwm.core.state): planning a physics selection imports this module and
# touches no card, so CuPy is needed only where the card is used.
from gpuwm.core.state import DTYPE, cp


from gpuwm.core.physics_inventory import MYNN_PBL_STATE_3D  # noqa: F401  (one home; re-exported here)


#: Solver output name -> the ``PhysicsDriver.fields`` key it persists into.
_STATE_FIELD = {
    "qke": "qke", "tsq": "tsq", "qsq": "qsq", "cov": "cov",
    "el": "el_pbl", "sh": "sh3d", "sm": "sm3d",
    "qc_bl": "qc_bl", "qi_bl": "qi_bl", "cldfra_bl": "cldfra_bl",
}

from gpuwm.core.physics_inventory import (  # noqa: F401  (one home; re-exported here)
    MYNN_PBL_DIAGNOSTICS_2D,
    MYNN_PBL_DIAGNOSTICS_INT_2D,
)


_TPB = 128
#: Full MYNN wrapper call requires the lowest five model levels.
VERTICAL_LEVEL_BOUNDS = (5, None)

#: WRF Registry packages whose moist state declares ``F_QS``.  The PBL
#: driver forwards that generated flag at ``module_pbl_driver.F:873-878``.
#:
#: ``28`` (Registry.EM_COMMON:3036, package ``thompsonaero``:
#: ``moist:qv,qc,qr,qi,qs,qg``) belongs here for exactly the reason 8 does,
#: and was missing while mp_physics=28 was being ported: with the flag false
#: ``module_bl_mynn.F:734`` and ``:876`` substitute ``sqs = 0``, so MYNN saw
#: no snow at all under the one Thompson variant whose package declares it,
#: and ``:1324`` skipped ``rqsblten``.  MEASURED on the committed WRF v4.6.1
#: MYNN driver oracle's ``snow_anvil`` column (max sqs 4.08e-05): the
#: substitution drove ``qi_bl`` from 5.4863e-07 to exactly 0 and moved
#: ``qc_bl``, ``cldfra_bl``, ``rqvblten``, ``rthblten`` and ``exch_h`` with
#: it.  ``gpuwm/physics_registry_v2.json`` has published 28 as a
#: flag_qs-true selector since the scheme was registered; the two are bound
#: together by ``tests/test_physics_registry.py::
#: test_the_registry_flag_qs_contract_is_the_one_the_shipped_runtime_applies``.
#: 9 (Milbrandt-Yau) belongs here for the same Registry reason:
#: ``Registry.EM_COMMON:3025`` declares ``package milbrandt2mom
#: mp_physics==9 - moist:qv,qc,qr,qi,qs,qg,qh``, so F_QS is true and
#: MYNN must see the scheme's snow.
#:
#: ``mp_physics = 50`` (P3 one-category) is deliberately ABSENT, and it is
#: the one selector whose absence needs no apology: P3 carries a single ice
#: category and its Registry package is ``moist:qv,qc,qr,qi`` with no ``qs``
#: at all (``Registry.EM_COMMON:3038``), so WRF's ``F_QS`` is false and
#: MYNN's ``sqs = 0`` is the scheme's own answer rather than a withheld
#: field.  Contrast mp=28, which HAD snow and was wrongly excluded here.
#:
#: 16 (WDM6) belongs here on the same Registry reading:
#: ``Registry.EM_COMMON:3031`` declares ``package wdm6scheme
#: mp_physics==16 - moist:qv,qc,qr,qi,qs,qg;scalar:qnn,qnc,qnr``, so F_QS
#: is true and the scheme's snow is MYNN's to see.
#: 13 (SBU-YLin): ``package sbu_ylinscheme mp_physics==13 -
#: moist:qv,qc,qr,qi,qs`` (Registry.EM_COMMON:3029), so F_QS is true.
#:
#: A named scheme (gpuwm/microphysics_schemes.py) joins from its own row: it
#: belongs here exactly when its mass species carry ``qs``.
from gpuwm.core.mynn_pbl_metadata import MYNN_SNOW_MICROPHYSICS  # noqa: E402



def mynn_flag_qs(mp_physics: int) -> bool:
    """Return WRF v4.6.1's Registry-derived ``FLAG_QS`` for ``mp_physics``."""

    return int(mp_physics) in MYNN_SNOW_MICROPHYSICS


#: Layer inputs the driver reads straight out of ``atmosphere``, paired with
#: the key they arrive under.  ``w`` is WRF's staggered vertical velocity
#: indexed kts..kte -- the LOWER interface of each mass layer, not a layer
#: mean (``module_pbl_driver.F:1663`` binds ``w=w``).
_ATMOSPHERE_LAYERS = (
    ("dz", "dz"), ("u", "u"), ("v", "v"), ("th", "theta"),
    ("p", "pressure"), ("exner", "exner"), ("rho", "rho"),
    ("tk", "temperature"), ("qv", "qv"), ("qc", "qc"), ("qi", "qi"),
    ("qs", "qs"),
)
#: Per-column inputs that are contiguous prefixes of a ``(ny, nx)`` field and
#: therefore need no staging buffer at all: a chunk of one is a contiguous
#: slice.
_COLUMN_FIELDS = (
    ("xland", "xland"), ("ts", "tsk"), ("ps", "psfc"), ("ust", "ust"),
    ("hfx", "hfx"), ("qfx", "qfx"), ("wspd", "wspd"), ("pblh", "pblh"),
    ("rmol", "rmol"),
)
#: Solver output -> the returned A-grid tendency name.
_TENDENCY_OUT = (
    ("rublten", "du"), ("rvblten", "dv"), ("rthblten", "dtheta"),
    ("rqvblten", "dqv"), ("rqcblten", "dqc"), ("rqiblten", "dqi"),
)


#: Stage B (W4 full admission): solver qn name -> (state scalar attribute,
#: returned tendency name).  ``qnbca`` is absent because WOOF's mp=28 state
#: carries no black-carbon number.  WRF v4.6.1's mp=28 Registry package DOES
#: declare it (Registry.EM_COMMON:3036 ``thompsonaero``
#: ``scalar:...,qnifa,qnbca``), so WRF runs this solve with F_QNBCA true on
#: its own qnbca field.  The runtime therefore passes FLAG_QNBCA true, as
#: WRF does, with a zero column: the solve on an exactly-zero column with an
#: exactly-zero flux is exactly zero, and no qnbca tendency is returned.
#: tests/test_mynn_wrf461_wrapper_columns_gpu.py grades this option set
#: (``mixscalars``) against WRF's own wrapper with the same zero column.
MYNN_MIXSCALARS_QN = (
    ("qnc", "nc", "dnc"),
    ("qni", "ni", "dni"),
    ("qnwfa", "nwfa", "dnwfa"),
    ("qnifa", "nifa", "dnifa"),
)


_MYNN_SCALAR_WORK: dict[tuple[int, int, int], cp.ndarray] = {}


def written_fields(options, fields, tendencies, numbers) -> dict:
    """``{name: array}`` for every array a warm call writes, as :func:`mynn_pbl_step` writes them.

    A window of a domain in tiles takes the columns an earlier window has solved
    (gpuwm.core.window_share). All of them must arrive: some are the window's own.
    """
    version = options.get("bl_mynn_version", "wrf_461")
    wrf471 = version in ("wrf_471", "wrf_480")
    names = [field for name, field in _STATE_FIELD.items()
             if not (version == "wrf_471" and options.get("icloud_bl", 1) == 0
                     and name in ("qc_bl", "qi_bl", "cldfra_bl"))]
    names += ["exch_h", "exch_m", "pblh", "rmol", "kpbl"]
    names += [name for name in (*MYNN_PBL_DIAGNOSTICS_2D, *MYNN_PBL_DIAGNOSTICS_INT_2D)
              if not (wrf471 and (options.get("bl_mynn_edmf", 1) == 0 or name == "ktop_plume"))]
    if wrf471:
        from gpuwm.core.mynn471_gpu import BUDGET, PLUMES
        names += [name for name in (*BUDGET, *PLUMES) if name in fields]
    if version == "wrf_480" and options.get("bl_mynn_edmf", 1) > 0:
        from gpuwm.core.mynn480_gpu import EDMF_2D_NEW
        names += [name for name in EDMF_2D_NEW if name in fields]
    if options.get("bl_mynn_tkeadvect", False):
        names.append("qke_adv")
    return ({name: fields[name] for name in names}
            | {f"rate {name}": array for name, array in (*tendencies.items(), *numbers.items())})


def _borrow_mynn_scalar_work(size: int) -> cp.ndarray:
    """Per-(device, thread, stream) reusable scalar-diffusion scratch (PTDS-safe)."""
    stream = cp.cuda.get_current_stream()
    if stream.ptr and stream.is_capturing():
        # Kept alive for the captured graph's replays, one per capturing stream
        # and size (device_cache.capture_scratch).
        from gpuwm.core.device_cache import capture_scratch, keep_capture_scratch
        key, kept = capture_scratch("mynn_scalar_work", size, DTYPE)
        if kept is not None:
            return kept
        return keep_capture_scratch(key, cp.empty(size, dtype=DTYPE))
    key = (int(cp.cuda.runtime.getDevice()), threading.get_ident(), int(stream.ptr))
    buf = _MYNN_SCALAR_WORK.get(key)
    if buf is None or buf.size < size:
        buf = cp.empty(size, dtype=DTYPE)
        _MYNN_SCALAR_WORK[key] = buf
    return buf[:size]


def _scalar_work(need: int) -> cp.ndarray:
    from gpuwm.core import regional_speed
    from gpuwm.core.device_cache import stream_capturing
    # Inside a graph capture the work is the capture's retained one.
    return (_borrow_mynn_scalar_work(need) if (regional_speed.mynn_scratch_enabled() or stream_capturing())
            else cp.empty(need, dtype=DTYPE))


def _number_diffusion(source, out, exch_h, delt, piece):
    """WRF's diff4d of the wrapper's number concentrations, a call per chunk, on the EXCH_H the driver writes."""
    from gpuwm.core.mynn_scalar_mix_gpu import scalar_pblmix_chunks
    nz, ncol = exch_h.shape
    return scalar_pblmix_chunks(
        [source[solver] for solver, _, _ in MYNN_MIXSCALARS_QN], exch_h, DTYPE(delt),
        [out[name].reshape(nz, ncol) for _, _, name in MYNN_MIXSCALARS_QN], _scalar_work(piece * (5 * nz + 1)))


def release_mynn_scalar_work_cache() -> None:
    """Drop cached MYNN scalar-diffusion work buffers."""
    _MYNN_SCALAR_WORK.clear()




@cuda_cache(maxsize=None)
def _copy_columns_kernel():
    # The table travels with the launch. A device table uploaded by the
    # host for every piece can serialize streams and cannot be captured.
    return cp.RawKernel(r"""
struct Transfer {
    unsigned *dst;
    const unsigned *src;
    long long dst_pitch, src_pitch;
    unsigned count, width;
};
struct Table { Transfer rows[48]; };
extern "C" __global__ void mynn_copy_columns(Table table) {
    const Transfer row = table.rows[blockIdx.y];
    unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned k = blockIdx.z;
    if (c >= row.width || k * row.width >= row.count) return;
    row.dst[row.dst_pitch * k + c] = row.src[row.src_pitch * k + c];
}
""", "mynn_copy_columns", options=("-std=c++17",))


def _copy_columns(pairs):
    # Field counts and shapes are checked here because more microphysics
    # species or an unfamiliar layout must keep the generic copy route.
    from gpuwm.core.mynn471_gpu import copy_many
    if len(pairs) > 48:
        return copy_many(pairs)
    table = np.zeros(48, dtype="u8,u8,i8,i8,u4,u4")
    width = height = 0
    for i, (dst, src) in enumerate(pairs):
        if (dst.shape != src.shape or dst.ndim not in (1, 2)
                or dst.dtype != src.dtype or dst.dtype.itemsize != 4
                or dst.strides[-1] != 4 or src.strides[-1] != 4
                or not 0 < dst.size <= 0x7fffffff):
            return copy_many(pairs)
        table[i] = (dst.data.ptr, src.data.ptr, dst.strides[0] // 4,
                    src.strides[0] // 4, dst.size, dst.shape[-1])
        width = max(width, dst.shape[-1])
        height = max(height, dst.size // dst.shape[-1])
    # Bound grid z and the unsigned index product, including short rows.
    if height > 65535 or width * height > 0x7fffffff:
        return copy_many(pairs)
    _copy_columns_kernel()(((width + 255) // 256, len(pairs), height), (256,),
                           (table.view("V1920"),))


@cuda_cache(maxsize=None)
def _stage_kernels():
    # The atmosphere is rebuilt each step and its planes can move between
    # pool allocations. Only this address list needs refreshing before
    # replay. Its small by-value upload stays ordered on the caller stream.
    # Bind the stage layout by name. The four conversions use the same
    # unflushed, rounded operations as mynn_wrapper_to_specific, including
    # when CuPy compiles this gather with FTZ on.
    layout = "".join(f"#define PLANE_{k} {i}\n" for i, k in enumerate(MYNN_PBL_STAGE_LAYERS))
    source = layout + r"""
struct SourceList { const unsigned *p[32]; };
extern "C" __global__ void mynn_bind_sources(
        const unsigned **dst, SourceList fields) {
    dst[threadIdx.x] = fields.p[threadIdx.x];
}
// Same FP32 predicates and compilation options as mynn_verdict.
// Avoid atomics for valid input, including zero hydrometeors.
__device__ __forceinline__ void observe(unsigned *checks, int plane, float v) {
    bool positive = plane == PLANE_dz || plane == PLANE_p ||
                    plane == PLANE_exner || plane == PLANE_rho || plane == PLANE_tk;
    unsigned bits = (!isfinite(v) ? 1u : 0u) | (positive && v <= 0.0f ? 2u : 0u);
    if (bits) atomicOr(checks + plane, bits);
}
extern "C" __global__ void mynn_stage_columns(
        unsigned *stage, const unsigned *const *fields,
        int lo, int n, int ncol, int nz, int specific, unsigned *checks) {
    const unsigned *field = fields[blockIdx.z];
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (!field || i >= n) return;
    const int k = blockIdx.y;
    if (specific && blockIdx.z == PLANE_qv) {
        const size_t src = (size_t)k * ncol + lo + i;
        const size_t dst = (size_t)k * n + i;
        const size_t plane = (size_t)nz * n;
        const int in[] = {PLANE_qv, PLANE_qc, PLANE_qi, PLANE_qs};
        const int out[] = {PLANE_sqv, PLANE_sqc, PLANE_sqi, PLANE_sqs};
        float denom;
        asm("add.rn.f32 %0, %1, %2;" : "=f"(denom) : "f"(1.0f), "f"(__uint_as_float(field[src])));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float x = __uint_as_float(fields[in[j]][src]), y;
            asm("div.rn.f32 %0, %1, %2;" : "=f"(y) : "f"(x), "f"(denom));
            stage[out[j] * plane + dst] = __float_as_uint(y);
            if (checks && j < 3) observe(checks, out[j], y);
        }
        return;
    }
    if (specific && (blockIdx.z == PLANE_qc || blockIdx.z == PLANE_qi || blockIdx.z == PLANE_qs)) return;
    unsigned value = field[(size_t)k * ncol + lo + i];
    stage[((size_t)blockIdx.z * nz + k) * n + i] = value;
    if (checks && blockIdx.z <= PLANE_tk)
        observe(checks, blockIdx.z, __uint_as_float(value));
}
extern "C" __global__ void mynn_store_specific(
        const float *sqv, const float *qv, const float *qc, const float *qi,
        const float *cloud, const float *ice, float *dv, float *dc, float *di,
        float *cb, float *ib, int lo, int n, int ncol) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t src = (size_t)blockIdx.y * n + i;
    const size_t dst = (size_t)blockIdx.y * ncol + lo + i;
    const float *in[] = {qv, qc, qi, cloud, ice};
    float *out[] = {dv, dc, di, cb, ib};
    float denom;
    asm("sub.rn.f32 %0, %1, %2;" : "=f"(denom) : "f"(1.0f), "f"(sqv[src]));
#pragma unroll
    for (int j = 0; j < 5; ++j) {
        float y;
        asm("div.rn.f32 %0, %1, %2;" : "=f"(y) : "f"(in[j][src]), "f"(denom));
        out[j][dst] = y;
    }
}
"""
    module = cp.RawModule(code=source, options=("-std=c++17",))
    from gpuwm.certify.kernel_manifest import record_module
    record_module("gpuwm.core.mynn_pbl_runtime:stage_columns", source=source, options=("-std=c++17",),
                  module=module)
    return (module.get_function("mynn_bind_sources"), module.get_function("mynn_stage_columns"),
            module.get_function("mynn_store_specific"))


def _bind_sources(work, source, *, warm_461=False):
    if (len(MYNN_PBL_STAGE_LAYERS) > 32
            or not all(a.dtype == DTYPE and a.flags.c_contiguous for a in source.values())):
        return None
    if warm_461:
        # No carried cloud on this route. The gather writes at most
        # through QSQ, and even a short last piece uses a prefix of the
        # same allocation. Keep the address list at a fixed aligned
        # offset beyond every live plane for the duration of the walk.
        buf = work._buffers[SLOT_STAGE_LAYER]
        used = (MYNN_PBL_STAGE_LAYERS.index("qsq") + 1) * work.chunk * work.nz
    else:
        buf = work._buffers[SLOT_STAGE_DX]
        used = work.chunk
    end = buf.size & ~1
    if end < used + 64 or buf.data.ptr % 8:
        return None
    table = buf[end - 64:end].view(cp.uint64)
    pointers = np.zeros(32, dtype=np.uint64)
    for i, name in enumerate(MYNN_PBL_STAGE_LAYERS):
        # A warm WRF 4.6.1 step overwrites the old cloud, variance
        # diagnostics and length. Only qke and qsq carry into its solves.
        if warm_461 and name in _STATE_FIELD and name not in ("qke", "qsq"):
            continue
        if name in source:
            pointers[i] = source[name].data.ptr
    bind, _, _ = _stage_kernels()
    bind((1,), (32,), (table, pointers.view("V256")))
    return table


def _replayable(state, source, options, dx, *, initflag, stochastic,
                wrf471, mixscalars_on, scalar_diffusion_on, fused, w30):
    if (state is None or initflag or stochastic or wrf471 or mixscalars_on
            or scalar_diffusion_on or fused is not None or w30
            or options.get("bl_mynn_tkeadvect", False)
            or not np.isscalar(dx) or source["dz"].size < 65536
            or not all(isinstance(v, (int, float, str, bool, np.generic, type(None)))
                       for v in options.values())):
        return False
    from gpuwm.core import arwen_plus, joined_planes, physics_graph, regional_speed
    return (arwen_plus._word("ARWEN_PLUS") is not False
            and arwen_plus._word("ARWEN_PLUS_MYNN") is not False
            and joined_planes.allowed()
            and regional_speed.fast_libm_enabled() and physics_graph.graphs_allowed()
            and not cp.cuda.get_current_stream().is_capturing())


def cycled_start_is_calm(lowest_level) -> bool:
    """Whether a cycled start's QKE is below WRF's floor everywhere, so that it is seeded anew."""
    return float(lowest_level.max()) < float(DTYPE(0.0002))


def bind_cycled_start(cfg, windows, lowest_levels, *, agree=None) -> None:
    """Give every window of a domain the domain's own answer to :func:`cycled_start_is_calm`.

    ``lowest_levels`` cover the domain between them, or this host's part of it with ``agree`` to join the hosts' answers.
    THE BREAKAGE THIS PREVENTS: a run in tiles or over several cards
    asked each window by itself, so a window of calm air was seeded anew where the whole run kept its start, and the two
    were other forecasts from the first step.
    """
    if not getattr(cfg, "cycling", False) or int(cfg.bl_pbl_physics) != 5:
        return
    calm = all([cycled_start_is_calm(level) for level in lowest_levels])
    if agree is not None:
        calm = all(agree(calm))
    for window in windows:
        window.physics.mynn_cycled_start_is_calm = calm


#: The names of ``fields`` the fused driver reads or writes.
_FUSED_FIELDS = tuple(dict.fromkeys((
    *_STATE_FIELD.values(), *(key for _, key in _COLUMN_FIELDS), "kpbl", "exch_h", "exch_m",
    *MYNN_PBL_DIAGNOSTICS_2D, *MYNN_PBL_DIAGNOSTICS_INT_2D)))
_TENDENCY_SLOTS = tuple(mynn_pbl_tendency_field_shapes(1, 1, 1))


def _carried(atmosphere) -> list:
    """The atmosphere the driver reads: made anew on each step, so its addresses may move (Launches.moving)."""
    return [atmosphere[key] for _, key in _ATMOSPHERE_LAYERS]


def _fused_question(state, atmosphere, fields, w, dx, delt, mp_physics, chunk, scalar_pblmix, options):
    """Everything the fused driver's launches rest on besides the workspace: compared whole, on every call."""
    from gpuwm.core import arwen_plus_mynn, mynn_pbl_gpu
    return (float(dx), float(delt), int(mp_physics), chunk, int(scalar_pblmix), options,
            arwen_plus_mynn.columns, mynn_pbl_gpu.mynn_pbl_kernel, mynn_pbl_gpu.get_kernel,
            settled.form(_carried(atmosphere)),
            settled.layout([fields[name] for name in _FUSED_FIELDS]), settled.layout((w,)))


def _fused_workspace(state, slots, lease):
    """The addresses the launches found their work in: the borrowed block and the state's own slots."""
    held = state._scratch
    return (None if lease is None else (lease.block.buffer.data.ptr, lease.block.capacity),
            settled.layout([held.get(slot) for slot in slots]))


def _fused_again(state, question, atmosphere, fields, qn_scalars, delt, columns):
    """The fused driver's launches of the call before, when nothing they rest on moved; the results, or None.

    Thrown away by: a switch, the numerics mode, an observer or adjoint (gpuwm.core.settled); another step length,
    spacing, option or column piece; an atmosphere array of another shape; a field, ``w``, a scratch slot or the
    borrowed block at another address.  ``columns`` (first, last) has launches of its own: a window in tiles solves
    those no earlier window has solved.  The driver's own checks need no second reading: they are questions about exactly these."""
    held = settled.domain(state).get(("mynn fused", *columns))
    if held is None or held[0] is not settled.answers() or held[1] != question:
        return None
    slots, need, offset, workspace, launches, pieces = held[2:]
    lease = None if need is None else state.transient_block().lease("mynn_pbl", need)
    try:
        if _fused_workspace(state, slots, lease) != workspace:
            return None
        if lease is not None:
            lease.offset = offset
        if not launches.again(_carried(atmosphere)):
            return None
    finally:
        if lease is not None:
            lease.close()
    tendencies = {name: state._scratch[slot] for name, slot in zip(MYNN_PBL_TENDENCY_FIELDS, _TENDENCY_SLOTS)}
    if qn_scalars is None:
        return tendencies
    # The number species keep arrays of their own on every call, so their launches are worked out here.
    nz, ny, nx = shape = tendencies["du"].shape
    flat = (nz, ny * nx)
    source = {solver: qn_scalars[name].reshape(flat) for solver, name, _ in MYNN_MIXSCALARS_QN if name in qn_scalars}
    out = {name: cp.zeros(shape, dtype=DTYPE) for _, _, name in MYNN_MIXSCALARS_QN}
    dz, rho, exch_h = (a.reshape(flat) for a in (atmosphere["dz"], atmosphere["rho"], fields["exch_h"]))
    diffuse = _number_diffusion(source, out, exch_h, delt, pieces[0][1] - pieces[0][0])
    for lo, hi in pieces:
        diffuse(lo, hi, dz[:, lo:hi].T, rho[:, lo:hi].T)
    tendencies.update(out)
    return tendencies


def mynn_pbl_step(
    atmosphere: Mapping[str, cp.ndarray],
    fields: Mapping[str, cp.ndarray],
    *,
    w: cp.ndarray,
    dx: float | cp.ndarray,
    delt: float,
    itimestep: int,
    mp_physics: int,
    state=None,
    column_chunk: int | None = None,
    qn_scalars: Mapping[str, cp.ndarray] | None = None,
    scalar_pblmix: int = 0,
    spp_pbl: int = 0,
    pattern_spp_pbl=None,
    check_tendencies=None,
    **options,
) -> dict[str, cp.ndarray]:
    """Run one MYNN PBL call and write its state back into ``fields``.

    Returns the A-grid tendency set (``du``/``dv``/``dtheta``/``dqv``/
    ``dqc``/``dqi``) in the same shape and units
    :func:`gpuwm.core.physics.couple_ysu_tendencies` consumes, so the
    mass-coupling and C-grid interpolation stay one implementation.

    ``itimestep`` is WRF's, one-based: the first model step is 1 and selects
    the ``mym_initialize`` cold start.  ``options`` are the MYNN identity
    knobs, forwarded verbatim to the driver so the refusal for an unported
    branch comes from the routine that would have had to implement it.

    The domain is walked in equal pieces of at most ``column_chunk``
    columns (:func:`gpuwm.core.mynn_pbl_scratch.resolve_mynn_column_chunk`,
    this process's settled width, by default -- the same width the
    preflight registry sized the shared arena with;
    :func:`gpuwm.core.mynn_pbl_scratch.mynn_column_pieces` makes the pieces
    equal, so no call is a short remainder).
    Every MYNN kernel gives one CUDA thread one complete column and reads no
    neighbour, so the chunk boundary is not a seam: the split is bitwise
    identical to the single wide call at every width measured, and that is
    asserted in ``tests/test_mynn_pbl_scratch.py`` rather than assumed.  What
    it buys is a working set that no longer grows with ``ny * nx`` -- the
    whole reason a preflight could not price this scheme before.
    """

    if int(itimestep) < 1:
        raise ValueError("MYNN PBL itimestep is one-based and starts at 1")
    theta = atmosphere["theta"]
    nz, ny, nx = theta.shape
    if nz < VERTICAL_LEVEL_BOUNDS[0]:
        raise ValueError(
            f"MYNN PBL requires at least {VERTICAL_LEVEL_BOUNDS[0]} "
            "vertical levels")
    ncol = ny * nx
    from gpuwm.core.spp_kernel_sources import spp_flag
    stochastic = spp_flag(spp_pbl, "spp_pbl")
    stochastic_flat = None
    if stochastic:
        if (not isinstance(pattern_spp_pbl, cp.ndarray)
                or pattern_spp_pbl.shape != (nz, ny, nx)
                or pattern_spp_pbl.dtype != DTYPE
                or pattern_spp_pbl.device.id != theta.device.id):
            raise ValueError("MYNN SPP requires float32 pattern_spp_pbl[nz,ny,nx] on the atmosphere device")
        if not bool(cp.all(cp.isfinite(pattern_spp_pbl)).item()):
            raise ValueError("MYNN SPP pattern must be finite")
        stochastic_flat = pattern_spp_pbl.reshape(nz, ncol)
    if w.shape[0] < nz:
        raise ValueError("MYNN PBL needs w on the lower interface of each "
                         "layer, i.e. at least nz levels")

    chunk = (resolve_mynn_column_chunk(nz) if column_chunk is None
             else int(column_chunk))
    if chunk < 1:
        raise ValueError("MYNN PBL column_chunk must be a positive integer")
    chunk = min(chunk, ncol)

    # In a window of a domain in tiles, the rows an earlier window of this step
    # has solved come from it, and the walk starts below them. The first call
    # reduces over the domain, so it takes every column.
    first, last, strips = 0, ncol, None
    if state is not None and int(itimestep) != 1:
        from gpuwm.core import window_share
        strips = window_share.group("mynn", state)
        if strips is not None:
            part = strips.part((int(itimestep), float(delt)))
            first, last = part.y * nx, (part.y + part.height) * nx

    question = None
    if (state is not None and int(itimestep) != 1 and not stochastic and np.ndim(dx) == 0
            and options.get("bl_mynn_version") == "gsd_41" and int(options.get("bl_mynn_mixscalars", 0)) != 1
            and not settled.capturing()):
        question = _fused_question(state, atmosphere, fields, w, dx, delt, mp_physics, chunk, scalar_pblmix,
                                   dict(options))
        result = _fused_again(state, question, atmosphere, fields,
                              qn_scalars if scalar_pblmix == 1 else None, delt, (first, last))
        if result is not None:
            if strips is not None:
                strips.join(written_fields(options, fields, result, {}))
            if check_tendencies is not None:
                check_tendencies(result)
            return result

    from gpuwm.core import mynn_w30
    v611 = options.get("bl_mynn_version") == "mynn_v611"
    # The whole domain in one launch on the model's own arrays: no work slots.
    whole_611 = (v611 and first == 0 and last == ncol and not stochastic and not mynn_w30.enabled()
                 and int(options.get("tke_budget", 0)) == 0)
    if state is None:
        work = None if whole_611 else MynnPblScratch.standalone(chunk, nz)
        tendencies = {name: cp.zeros((nz, ny, nx), dtype=DTYPE)
                      for name in MYNN_PBL_TENDENCY_FIELDS}
    else:
        work = None if whole_611 else MynnPblScratch.from_state(
            state, chunk, nz, bl_mynn_version=options.get("bl_mynn_version", "wrf_461"))
        tendencies = {
            name: state.scratch(shape, slot) for name, (slot, shape) in zip(
                MYNN_PBL_TENDENCY_FIELDS,
                mynn_pbl_tendency_field_shapes(nz, ny, nx).items())
        }
        if options.get("bl_mynn_version", "wrf_461") == "wrf_471":
            work._mynn471_graph_owner = state

    # Stage B (W4 full admission): the qn columns for the five stock
    # mixscalars solves.  Key-off runs never enter this block, stage no
    # extra arrays, and pass no extra driver keys -- bit-identity of the
    # mixscalars=0 path is by construction.  The per-chunk level-major
    # copies below are plain pool allocations, accepted behind the key
    # (the priced-scratch discipline covers the always-on path only).
    # wrf_471 and wrf_480 are the two whole-column generated solvers; they
    # share the wrapper staging below. wrf480 marks 4.8.0's driver changes.
    wrf480 = options.get("bl_mynn_version") == "wrf_480"
    wrf471 = options.get("bl_mynn_version") == "wrf_471" or wrf480
    rthraten_override = options.pop("rthraten_field", None)
    mixscalars_on = (
        int(options.get("bl_mynn_mixscalars", 0)) == 1
        or (v611 and qn_scalars is not None
            and (int(options.get("bl_mynn_mixaerosols", 0)) == 1
                 or int(options.get("bl_mynn_mixnumcon", 0)) == 1))
    )
    scalar_diffusion_on = scalar_pblmix == 1
    qn_source: dict[str, cp.ndarray] = {}
    qn_out: dict[str, cp.ndarray] = {}
    if mixscalars_on or scalar_diffusion_on:
        if qn_scalars is None:
            raise TypeError(
                "PBL scalar mixing requires qn_scalars (the mp=28 "
                "nc/ni/nwfa/nifa fields); the caller owns the presence "
                "check so the refusal names the missing state, not a "
                "KeyError inside a chunk loop")
        for solver_name, state_name, _ in MYNN_MIXSCALARS_QN:
            if state_name in qn_scalars:
                qn_source[solver_name] = qn_scalars[state_name].reshape(nz, ncol)
        qn_out = {out_name: cp.zeros((nz, ny, nx), dtype=DTYPE)
                  for _, _, out_name in MYNN_MIXSCALARS_QN}
    if mixscalars_on:
        if v611:      # no scheme here carries black carbon numbers, and 6.1.1 asks for each family by itself
            options.setdefault("flag_qnbca", False)
        # The driver's fixture-pinned combo requires all five qn flags.
        for flag in ("flag_qnc", "flag_qni", "flag_qnwfa", "flag_qnifa",
                     "flag_qnbca"):
            solver_name = flag.removeprefix("flag_")
            if wrf471:
                from gpuwm.config import MYNN_QN_FLAG_SPECIES
                options.setdefault(flag, solver_name in MYNN_QN_FLAG_SPECIES.get(int(mp_physics),()))
            else:
                options.setdefault(flag, True)

    # Flat (nz, ncol) / (ncol,) views.  Reshape on a C-contiguous field is a
    # view, so nothing here is a copy.
    source = {name: atmosphere[key].reshape(nz, ncol)
              for name, key in _ATMOSPHERE_LAYERS}
    source["w"] = cp.ascontiguousarray(w[:nz]).reshape(nz, ncol)
    for solver_name, field_name in _STATE_FIELD.items():
        source[solver_name] = fields[field_name].reshape(nz, ncol)
    if options.get("bl_mynn_tkeadvect", False) and int(itimestep) != 1:
        # Stage the transported carrier into the existing priced QKE
        # column slot. A cold call still stages QKE for initialization,
        # whose source routine replaces QKE_ADV with its initialized QKE.
        source["qke"] = fields["qke_adv"].reshape(nz, ncol)
    flat_columns = {name: fields[key].reshape(ncol)
                    for name, key in _COLUMN_FIELDS}
    flat_kpbl = fields["kpbl"].reshape(ncol)
    out_state = {name: fields[field].reshape(nz, ncol)
                 for name, field in _STATE_FIELD.items()}
    out_state["exch_h"] = fields["exch_h"].reshape(nz, ncol)
    out_state["exch_m"] = fields["exch_m"].reshape(nz, ncol)
    flat_tendencies = {name: array.reshape(nz, ncol)
                       for name, array in tendencies.items()}

    initflag = 1 if int(itimestep) == 1 else 0
    if (initflag and options.get("cycling", False)
            and options.get("initialize_qke") is None):
        # WRF v4.6.1 :661-671 and the fork :4007-4018: a cycled
        # start keeps the input QKE unless its lowest-level maximum is
        # below 0.0002.  WRF reduces over its tile; the decision here is the
        # domain's, made once before the column pieces, so every piece
        # takes the same branch (one WRF tile spanning the domain).
        options = dict(options, initialize_qke=cycled_start_is_calm(source["qke"][0]))
    w30 = mynn_w30.enabled()
    if w30:
        mynn_w30.check_version(options.get("bl_mynn_version", "wrf_461"))
    piece = mynn_column_pieces(last - first, chunk)
    diffuse = (_number_diffusion(qn_source, qn_out, out_state["exch_h"], delt, piece)
               if scalar_diffusion_on else None)
    # ARWEN_PLUS (experimental, opt-in): the warm gsd_41 step in eleven launches, read and written in place.
    from gpuwm.core import arwen_plus
    fused = None
    if arwen_plus.on("ARWEN_PLUS_MYNN"):
        from gpuwm.core import arwen_plus_mynn
        if arwen_plus_mynn.applies(options, source, initflag=initflag, stochastic=bool(stochastic)):
            fused = arwen_plus_mynn.columns
    from gpuwm.core.mynn471_gpu import copy_many
    replay = _replayable(state, source, options, dx, initflag=initflag, stochastic=stochastic,
                         wrf471=wrf471, mixscalars_on=mixscalars_on,
                         scalar_diffusion_on=scalar_diffusion_on, fused=fused, w30=w30)
    copy_fields = _copy_columns if replay else copy_many

    launches = settled.Launches(_carried(atmosphere))
    source_table = None
    # The absent MP28 species is a read-only zero input on every piece.
    # Reuse one dense prefix even when the last piece is shorter.
    zero_qnbca = (cp.zeros(piece * nz, dtype=DTYPE)
                  if mixscalars_on and fused is None else None)

    if whole_611:
        from gpuwm.core.mynn_v611_gpu import driver_direct_nz_nc
        driver_direct_nz_nc(
            source=source, out_state=out_state, flat_tendencies=flat_tendencies,
            flat_columns=flat_columns, fields=fields, atmosphere=atmosphere,
            w_full=w, qn_source=qn_source, qn_out=qn_out,
            dx=dx, delt=float(delt), initflag=initflag, mp_physics=int(mp_physics),
            options=options, rthraten_override=rthraten_override, state=state,
        )
        if diffuse is not None:
            dz_f = source["dz"].T
            rho_f = source["rho"].T
            exch_f = out_state["exch_h"].T
            for lo in range(first, last, piece):
                hi = min(lo + piece, last)
                diffuse(lo, hi, cp.asfortranarray(dz_f[lo:hi]), cp.asfortranarray(rho_f[lo:hi]), cp.asfortranarray(exch_f[lo:hi]))
        if strips is not None:
            strips.join(written_fields(options, fields, tendencies, qn_out))
        result = dict(tendencies)
        result.update(qn_out)
        if check_tendencies is not None:
            check_tendencies(result)
        return result

    def walk():
        # The input piece is staged before any carried output is replaced.
        # Destinations must be ordinary, disjoint, full-width fields.
        state_dest = {}
        if source_table is not None and warm_461:
            names = ("qke", "tsq", "qsq", "cov", "exch_m", "exch_h")
            state_dest = {name: out_state[name] for name in names}
            state_dest.update(du=flat_tendencies["du"], dv=flat_tendencies["dv"],
                              dth=flat_tendencies["dtheta"])
            buffers = (*out_state.values(), *flat_tendencies.values(), *flat_columns.values())
            intervals = sorted((a.data.ptr, a.data.ptr + a.nbytes) for a in buffers)
            if (not all(a.flags.c_contiguous for a in buffers)
                    or not all(a.dtype == DTYPE for a in state_dest.values())
                    or any(p[1] > q[0] for p, q in zip(intervals, intervals[1:]))):
                state_dest = {}
        for lo in range(first, last, piece):
            hi = min(lo + piece, last)
            n = hi - lo
            if fused is not None:
                fused(lo, hi, work=work, source=source, flat_columns=flat_columns, out_state=out_state,
                      flat_tendencies=flat_tendencies, fields=fields, dx=dx, delt=delt, options=options,
                      scalars=diffuse, run=launches)
                continue
            stage = work.group(SLOT_STAGE_LAYER, MYNN_PBL_STAGE_LAYERS, (n, nz))
            # The generated routes' pack reads any strided input, so only the
            # mixing ratios the specific-content conversion and post_run use are
            # staged; every other input is packed straight from its state
            # field (the same words the staging copy would have carried).
            direct = wrf471 and not scalar_diffusion_on
            # One batched launch for the staging copies (the same words as the
            # per-field assignments; perf/308-hrrr-suite-memory: 27 copy launches
            # a chunk on the split solver).
            staged_checks = None
            if source_table is None:
                copy_fields([(stage[name].T, source[name][:, lo:hi])
                             for name in (("qv", "qc", "qi", "qs") if direct else source)])
            else:
                _, gather, _ = _stage_kernels()
                checks = np.uint64(0)
                if warm_461 and n * nz >= len(MYNN_PBL_STAGE_LAYERS):
                    # Warm conversion bypasses the old mixing-ratio planes.
                    # Keep one predicate word per immutable staged input
                    # here until both sites have recorded their status.
                    checks = stage["qv"].ravel(order="F")[:len(MYNN_PBL_STAGE_LAYERS)]
                    checks.fill(0)
                    staged_checks = {
                        (stage[name].data.ptr, n * nz): checks.data.ptr + 4 * i
                        for i, name in enumerate(MYNN_PBL_STAGE_LAYERS)
                        if name in ("dz", "u", "v", "w", "th", "p", "exner", "rho",
                                    "tk", "sqv", "sqc", "sqi")
                    }
                gather(((n + 255) // 256, nz, len(MYNN_PBL_STAGE_LAYERS)), (256,),
                       (stage[MYNN_PBL_STAGE_LAYERS[0]], source_table,
                        np.int32(lo), np.int32(n), np.int32(ncol), np.int32(nz), np.int32(warm_461), checks))

            def staged(name):
                return source[name][:, lo:hi].T if direct and name not in ("qv", "qc", "qi", "qs") else stage[name]

            # --- module_bl_mynn_wrapper.F:453-475 mixing ratio -> specific -----
            count = n * nz
            blocks = (count + _TPB - 1) // _TPB
            if source_table is None or not warm_461:
                get_kernel("mynn_pbl", "mynn_wrapper_to_specific")(
                    (blocks,), (_TPB,),
                    (stage["qv"], stage["qc"], stage["qi"], stage["qs"],
                     stage["sqv"], stage["sqc"], stage["sqi"], stage["sqs"],
                     np.int32(count)),
                )

            spacing = work.one(SLOT_STAGE_DX, (n,))
            spacing[...] = DTYPE(dx) if np.ndim(dx) == 0 else dx.reshape(-1)[lo:hi]
            zeros_column = work.one(SLOT_ZERO_COLUMN, (n,))
            values = {name: stage[name] for name in ("sqv", "sqc", "sqi", "sqs")}
            values.update({name: staged(name) for name in
                           ("dz", "u", "v", "w", "th", "p", "exner", "rho", "tk")})
            if options.get("bl_mynn_version", "wrf_461") == "gsd_41":
                values.update({name: stage[name] for name in ("qv", "qc", "qi")})
            elif v611:
                values.update({name: stage[name] for name in ("qv", "qc", "qi", "qs")})
                if w.shape[0] >= nz + 1:
                    values["w"] = cp.asfortranarray(w[:nz + 1].reshape(nz + 1, ncol)[:, lo:hi].T)
                if "p_interface" in atmosphere and atmosphere["p_interface"].shape[0] >= nz + 1:
                    values["pint"] = cp.asfortranarray(atmosphere["p_interface"][:nz + 1].reshape(nz + 1, ncol)[:, lo:hi].T)
                for _sf in ("qsfc", "ch", "znt"):
                    if _sf in fields:
                        values[_sf] = fields[_sf].reshape(ncol)[lo:hi]
                _rth_src = rthraten_override if rthraten_override is not None else fields.get("rthraten")
                if _rth_src is not None:
                    values["rthraten"] = cp.asfortranarray(_rth_src.reshape(nz, ncol)[:, lo:hi].T)
            if w30:
                # GPUWM_MYNN_W30=1: the columns are dry mixing ratios over dry-air
                # density, in and out; no conversion either way.
                values.update({"s" + name: stage[name] for name in ("qv", "qc", "qi", "qs")})
                stage["rho"][...] = stage["rho"] / (DTYPE(1.0) + stage["qv"])
            for solver_name in _STATE_FIELD:
                values[solver_name] = staged(solver_name)
            if options.get("bl_mynn_tkeadvect", False):
                values["qke_adv"] = staged("qke")
            values["dx"] = spacing
            # gpuwm has no ocean-current coupling; WRF's uncoupled path passes
            # the zero-initialised UOCE/VOCE arrays (Registry default 0.0).
            values["uoce"] = zeros_column
            values["voce"] = zeros_column
            for name in flat_columns:
                values[name] = flat_columns[name][lo:hi]
            values["kpbl"] = flat_kpbl[lo:hi]
            if wrf471:
                # WRF 4.7.1's active top-down radiative input is held between
                # radiation calls; the compile-time topdown switch is zero.
                if "rthraten" in fields:
                    values["rthraten1"] = cp.asfortranarray(fields["rthraten"].reshape(nz,ncol)[:,lo:hi].T)
            if stochastic:
                values["rstoch"] = cp.asfortranarray(stochastic_flat[:, lo:hi].T)
            if mixscalars_on:
                for solver_name, _, _ in MYNN_MIXSCALARS_QN:
                    if solver_name in qn_source:
                        values[solver_name] = cp.asfortranarray(qn_source[solver_name][:, lo:hi].T)
                # WOOF's mp=28 carries no qnbca; the zero column solves to
                # exactly zero (see MYNN_MIXSCALARS_QN).
                values["qnbca"] = zero_qnbca[:n * nz].reshape((n, nz), order="F")

            if state_dest:
                outputs = {k: v[:, lo:hi].T for k, v in state_dest.items()}
            out = mynn_bl_driver_cuda(
                values, initflag=initflag, delt=DTYPE(delt), scratch=work,
                flag_qs=mynn_flag_qs(mp_physics), spp_pbl=spp_pbl, **options,
                **({"_publish": _MynnOutputs(ncol, outputs)} if state_dest else {}),
                **({"_staged_checks": staged_checks} if staged_checks else {}),
            )

            # --- module_bl_mynn_wrapper.F:587-607 specific -> mixing ratio -----
            # gsd_41 already returns mixing-ratio tendencies from the updated
            # vapour and keeps its in-cloud QC_BL as written.
            # On replay, send the five converted products to their final
            # locations without first writing them back to the work block.
            direct_post = (source_table is not None and warm_461
                           and all(a.dtype == DTYPE and a.flags.c_contiguous
                                   for a in flat_tendencies.values()))
            if direct_post:
                _, _, publish = _stage_kernels()
                publish(((n + 255) // 256, nz), (256,),
                        (stage["sqv"], out["rqvblten"], out["rqcblten"], out["rqiblten"],
                         out["qc_bl"], out["qi_bl"], flat_tendencies["dqv"],
                         flat_tendencies["dqc"], flat_tendencies["dqi"],
                         out_state["qc_bl"], out_state["qi_bl"],
                         np.int32(lo), np.int32(n), np.int32(ncol)))
            elif v611:
                pass  # NCAR MYNN-EDMF v6.1.1 performs pre_run and post_run internally on dry mixing ratios
            elif wrf480:
                from gpuwm.core.mynn480_gpu import post_run
                post_run(stage, out, delt, column_mass=options.get("mynn_column_mass", False))
            elif wrf471:
                from gpuwm.core.mynn471_gpu import post_run
                post_run(stage, out, delt, icloud=options.get("icloud_bl",1),
                         column_mass=options.get("mynn_column_mass", False))
            elif not w30:
                mynn_pbl_kernel("mynn_wrapper_from_specific",
                            options.get("bl_mynn_version", "wrf_461"))(
                (blocks,), (_TPB,),
                (stage["sqv"], out["rqvblten"], out["rqcblten"],
                 out["rqiblten"], out["qc_bl"], out["qi_bl"], np.int32(count)),
            )

            # Every route's write-backs go out as one batched copy
            # (by-value table on replay), the same words as the plain
            # assignments: about 40 copy launches a chunk became one.
            copies = []

            def put(target, value):
                if copies is None:
                    target[...] = value
                else:
                    copies.append((target, value))
            for name, target in out_state.items():
                if name in state_dest:
                    continue
                if direct_post and name in ("qc_bl", "qi_bl"):
                    continue
                if wrf471 and not wrf480 and options.get("icloud_bl",1)==0 and name in ("qc_bl","qi_bl","cldfra_bl"):
                    continue
                put(target[:, lo:hi], out[name].T)
            if wrf471 or v611:
                from gpuwm.core.mynn471_gpu import BUDGET, PLUMES
                for name in (*BUDGET,*PLUMES):
                    if name in out and name in fields:
                        put(fields[name][:nz].reshape(nz,ncol)[:,lo:hi], out[name].T)
            if wrf480:
                # WRF 4.8.0 driver :633-642: written only when EDMF is on.
                from gpuwm.core.mynn480_gpu import EDMF_2D_NEW
                for name in EDMF_2D_NEW:
                    if name in fields and options.get("bl_mynn_edmf", 1) > 0:
                        put(fields[name].reshape(ncol)[lo:hi], out[name])
            if options.get("bl_mynn_tkeadvect", False):
                put(fields["qke_adv"].reshape(nz, ncol)[:, lo:hi], out["qke_adv"].T)
            for name in ("pblh", "rmol", "kpbl"):
                put(fields[name].reshape(ncol)[lo:hi], out[name])
            for name in (*MYNN_PBL_DIAGNOSTICS_2D, *MYNN_PBL_DIAGNOSTICS_INT_2D):
                if wrf471 and (options.get("bl_mynn_edmf",1)==0 or name=="ktop_plume"):
                    continue
                put(fields[name].reshape(ncol)[lo:hi], out[name])
            for solver_name, tendency_name in _TENDENCY_OUT:
                if state_dest and tendency_name in ("du", "dv", "dtheta"):
                    continue
                if direct_post and tendency_name in ("dqv", "dqc", "dqi"):
                    continue
                put(flat_tendencies[tendency_name][:, lo:hi], out[solver_name].T)
            if copies:
                copy_fields(copies)
            if mixscalars_on:
                for solver_name, _, out_name in MYNN_MIXSCALARS_QN:
                    qn_out[out_name].reshape(nz, ncol)[:, lo:hi] = (
                        out[f"r{solver_name}blten"].T)
            if diffuse is not None:
                # The ordered copy above published out["exch_h"].T to the state.
                # Diffusion replaces any plume rates.
                diffuse(lo, hi, stage["dz"], stage["rho"], out["exch_h"])

    local_checks = None
    if replay:
        from gpuwm.core.physics_graph import StepGraph
        # Reuse the state's MYNN graph cache. Checkpoints classify this
        # cache as rebuilt infrastructure. Generated columns use tuple
        # keys, so the split driver has a separate entry.
        graphs = getattr(state, "_mynn471_graphs", None)
        if graphs is None:
            graphs = state._mynn471_graphs = {}
        warm_461 = options.get("bl_mynn_version", "wrf_461") == "wrf_461"
        source_table = _bind_sources(work, source, warm_461=warm_461)
        if warm_461 and source_table is not None:
            # Align successive work levels to a warp. Keep the same
            # piece count and capacity, and avoid a small final launch.
            aligned = (piece + 31) // 32 * 32
            count = last - first
            tail = count - ((count - 1) // piece) * aligned
            if aligned <= chunk and tail >= piece // 2:
                piece = aligned
        graph = graphs.get("split")
        if graph is None:
            graph = graphs["split"] = StepGraph("MYNN boundary layer")

        # Capture the whole walk, leaving the lease and full-width outputs
        # with their normal owners. The StepGraph includes the ledger in
        # its key and re-registers all health sites after every replay.
        # Every pointer in a launch, including the state-backed scratch
        # lease, must still describe the same view on replay. In particular
        # another physics call can grow and rebind the transient block.
        def addresses(group):
            return tuple((name, a.data.ptr, a.shape, a.strides, a.dtype)
                         for name, a in group.items())

        diagnostics = {k: fields[k] for k in (
            "kpbl", *MYNN_PBL_DIAGNOSTICS_2D, *MYNN_PBL_DIAGNOSTICS_INT_2D)}
        key = (nz, ncol, first, last, chunk, piece, int(mp_physics), DTYPE(dx).tobytes(),
               DTYPE(delt).tobytes(), tuple(sorted(options.items())),
               addresses(source) if source_table is None else source_table.data.ptr,
               addresses(out_state), addresses(flat_columns),
               addresses(flat_tendencies), addresses(diagnostics), addresses(work._buffers))
        from gpuwm.core import health_ledger
        if health_ledger.active() is not None:
            graph.run(key, walk)
        else:
            # Standalone downscale has no outer ledger. Check all pieces
            # together and drain before any tendency can reach dynamics.
            local_checks = graphs.get("split_ledger")
            if local_checks is None:
                # One slot each for plume input, solve input and output.
                local_checks = graphs["split_ledger"] = health_ledger.HealthLedger(capacity=4)
            with health_ledger.deferring(local_checks):
                graph.run(key, walk)
    else:
        walk()
    if strips is not None:
        strips.join(written_fields(options, fields, tendencies, qn_out))

    lease = getattr(work, "_lease", None)
    if (question is not None and fused is not None and launches.whole
            and (lease is None or lease.offset <= lease.block.capacity)):
        slots = (*work._kept_slots, *_TENDENCY_SLOTS)
        settled.domain(state)["mynn fused", first, last] = (
            settled.answers(), question, slots, None if lease is None else work._lease_need,
            0 if lease is None else lease.offset, _fused_workspace(state, slots, lease), launches,
            [(lo, min(lo + piece, last)) for lo in range(first, last, piece)])
    # Every view of the borrowed workspace is dead here: the chunk loop has
    # copied each output into its state field or tendency slot.
    work.close()
    result = dict(tendencies)
    if w30:
        mynn_w30.check_step(result, fields, options.get("bl_mynn_version", "wrf_461"))
    result.update(qn_out)
    if local_checks is not None:
        # Standalone calls have no enclosing step ledger. Include the
        # full-width output scan in the same read as all input checks.
        # A tiled sweep supplying its own ledger never drains here.
        if check_tendencies is not None:
            with health_ledger.deferring(local_checks):
                check_tendencies(result)
        local_checks.drain()
    elif check_tendencies is not None:
        check_tendencies(result)
    return result


#: Validity words for :func:`validate_mynn_tendencies`, which has no
#: workspace to draw from because ``physics.py`` calls it on the returned
#: fields.  Built on first use rather than at import so a CPU-only test run
#: can import this module, and held for the life of the process: six int32 words,
#: allocated once per device and stream, never per step.
#:
#: KEYED BY DEVICE AND STREAM, so concurrent slabs never share writable words.  Held as a single array
#: it was allocated on whichever device ran MYNN first, and a second device
#: in the same process then reduced into it -- CuPy refuses that outright
#: ("The device where the array resides (0) is different from the current
#: device (1). Peer access is unavailable"), which is the polite version of
#: the same defect that kills RRTMGP's k-distribution with an illegal
#: address.  MEASURED on a dual-4090: with this held per process, the
#: ``full+MYNN`` and ``full+MYNN+Noah-MP`` rungs cannot run on two cards in
#: one process at all.
_VALIDITY_FLAGS: dict[tuple[int, int], cp.ndarray] = {}


def release_mynn_stream_scratch(*, device_id, stream):
    """Retire the finished queue's validity words and its scalar-diffusion work."""
    device_id = int(device_id)
    if int(cp.cuda.runtime.getDevice()) != device_id:
        raise ValueError("MYNN scratch release requires the owning CUDA device")
    stream.synchronize()
    key = (device_id, int(stream.ptr))
    present = key in _VALIDITY_FLAGS
    _VALIDITY_FLAGS.pop(key, None)
    _DEFERRED_VALIDITY_FLAGS.pop(key, None)
    for work in [work for work in tuple(_MYNN_SCALAR_WORK) if (work[0], work[2]) == key]:
        _MYNN_SCALAR_WORK.pop(work, None)
    return {"validity_flags": int(present)}


def _validity_flags() -> cp.ndarray:
    key = (int(cp.cuda.Device().id), int(cp.cuda.get_current_stream().ptr))
    flags = _VALIDITY_FLAGS.get(key)
    if flags is None:
        flags = cp.zeros(len(MYNN_PBL_TENDENCY_FIELDS), dtype=cp.int32)
        _VALIDITY_FLAGS[key] = flags
    return flags


_DEFERRED_VALIDITY_FLAGS: dict[tuple[int, int], cp.ndarray] = {}


def _deferred_validity_flags() -> cp.ndarray:
    """33 int32 words per device and stream: up to 32 verdicts and the
    status word the health ledger reads (held for the process, like
    :func:`_validity_flags`)."""
    key = (int(cp.cuda.Device().id), int(cp.cuda.get_current_stream().ptr))
    flags = _DEFERRED_VALIDITY_FLAGS.get(key)
    if flags is None:
        flags = cp.zeros(33, dtype=cp.int32)
        _DEFERRED_VALIDITY_FLAGS[key] = flags
    return flags


def validate_mynn_tendencies(out: Mapping[str, cp.ndarray]) -> None:
    """Refuse a non-finite MYNN tendency before it reaches RK3.

    The YSU path has the same guard for the same reason: a NaN that enters
    the slow-tendency slot is unattributable one step later.

    ``bool(cp.isfinite(a).all())`` per field allocated a full ``(nz, ny,
    nx)`` boolean temporary and synchronised six times -- 105.8 MiB of
    per-step churn at the d04 nest, on arrays that had just been produced
    without any.  The reduction writes one int32 word per field and the six
    are read together; ``tests/test_mynn_pbl_scratch.py`` pins the two
    spellings against each other rather than assuming they agree.
    """

    names = tuple(out)
    if not names:
        return
    from gpuwm.core import health_ledger
    if health_ledger.active() is not None and len(names) <= 32:
        # Inside a forecast step with a health ledger: fold the words into
        # one status word the ledger reads when the step returns, as
        # mynn_pbl_gpu._first_refusal does for MYNN's input checks, instead
        # of draining the launch queue on every step (perf/308-hrrr-suite-
        # memory: the one per-step host read the MYNN path still made).
        # Error-only, so a healthy step is unchanged; a non-finite tendency
        # raises the same message at the drain.
        flags = _deferred_validity_flags()
        _flag_launch(_nonfinite(), [out[name] for name in names],
                     flags[:len(names)])
        status = flags[len(names):len(names) + 1].view(cp.uint32)
        from gpuwm.core import joined_planes
        if not joined_planes.flag_word(flags[:len(names)], status):
            status.fill(0)
            for bit in range(len(names)):
                status |= (flags[bit:bit + 1] != 0).astype(cp.uint32) << cp.uint32(bit)

        def describe(bits: int) -> None:
            first = (bits & -bits).bit_length() - 1
            raise FloatingPointError(
                f"MYNN PBL produced a non-finite {names[first]} tendency"
                + health_ledger.deferred_note())

        health_ledger.read_status(status, site="mynn-tendency-output",
                                  describe=describe)
        return
    mask = _flag_mask(_nonfinite(), [out[name] for name in names],
                      _validity_flags())
    for name, nonfinite in zip(names, mask):
        if nonfinite:
            raise FloatingPointError(
                f"MYNN PBL produced a non-finite {name} tendency")


__all__ = [
    "MYNN_PBL_DIAGNOSTICS_2D",
    "MYNN_PBL_DIAGNOSTICS_INT_2D",
    "MYNN_SNOW_MICROPHYSICS",
    "MYNN_PBL_STATE_3D",
    "mynn_flag_qs",
    "mynn_pbl_step",
    "validate_mynn_tendencies",
]

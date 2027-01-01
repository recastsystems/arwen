"""Winter boundary layer: a stage behind MYNN, in its own GPU step (``winter_pbl = true``, off by default).

One step of the ``hrrr_next`` suite (:mod:`gpuwm.named_suite`; woof-nam runs the same module).  It changes MYNN's
heat, moisture and wind tendencies and the boundary-layer height in place, before wind farms, mass coupling and
gravity-wave drag.  Warm daytime columns over snow-free land keep MYNN's own tendencies.  It takes no horizontal
gradients, so it is column by column and tiles and card splits see the same words.

The kernel is ``kernels/winter_pbl.cu``, compiled for the card at hand and recorded in the kernel manifest.  The stage
keeps nothing in the model state: its diagnostics live beside the state and are made again after a restart.
"""
from __future__ import annotations

import ctypes as ct
from pathlib import Path
import threading
import weakref

ABI_VERSION = 0x00010000
CHUNK = 262144

_LOCK = threading.RLock()
_ENGINE: "_WinterPblEngine | None" = None
_DIAG_CACHE: "weakref.WeakKeyDictionary[object, tuple[tuple[int, int], object, dict]]" = weakref.WeakKeyDictionary()
_DX_CACHE: "weakref.WeakKeyDictionary[object, tuple[tuple[int, int, float], object]]" = weakref.WeakKeyDictionary()

#: What the scheme's unit is compiled with; its source stands alone, without the shared preamble.
KERNEL_OPTIONS = ("--std=c++17", "--use_fast_math")


class HexPblField(ct.Structure):
    _fields_ = [
        ("data", ct.c_void_p),
        ("sc", ct.c_int64),
        ("sk", ct.c_int64),
    ]


class HexPblJob(ct.Structure):
    _fields_ = [
        ("abi_version", ct.c_uint32),
        ("struct_bytes", ct.c_uint32),
        ("ncell", ct.c_int32),
        ("nlev", ct.c_int32),
        ("dt", ct.c_float),
        ("flags", ct.c_uint32),
        ("theta", HexPblField),
        ("temp", HexPblField),
        ("pressure", HexPblField),
        ("rho", HexPblField),
        ("dz", HexPblField),
        ("u", HexPblField),
        ("v", HexPblField),
        ("w", HexPblField),
        ("qv", HexPblField),
        ("qke", HexPblField),
        ("qc", HexPblField),
        ("qi", HexPblField),
        ("qr", HexPblField),
        ("qs", HexPblField),
        ("qg", HexPblField),
        ("cloud", HexPblField),
        ("dx_m", HexPblField),
        ("hfx", HexPblField),
        ("qfx", HexPblField),
        ("ust", HexPblField),
        ("hpbl", HexPblField),
        ("xland", HexPblField),
        ("tskin", HexPblField),
        ("snowc", HexPblField),
        ("u10", HexPblField),
        ("v10", HexPblField),
        ("kzh", HexPblField),
        ("kzm", HexPblField),
        ("strain", HexPblField),
        ("div_h", HexPblField),
        ("zeta", HexPblField),
        ("grad_thv", HexPblField),
        ("lap_theta", HexPblField),
        ("lap_qv", HexPblField),
        ("lap_u", HexPblField),
        ("lap_v", HexPblField),
        ("rthblten", HexPblField),
        ("rqvblten", HexPblField),
        ("rublten", HexPblField),
        ("rvblten", HexPblField),
        ("gust10", HexPblField),
        ("uh_2_5km", HexPblField),
        ("scp", HexPblField),
        ("stp", HexPblField),
        ("vis_m", HexPblField),
        ("ceil_m", HexPblField),
        ("sbcape", HexPblField),
        ("sbcin", HexPblField),
        ("srh01", HexPblField),
        ("srh03", HexPblField),
        ("shear06", HexPblField),
        ("p_sgs", HexPblField),
        ("maxmf_ng", HexPblField),
        ("ztop_ng", HexPblField),
        ("trigger", HexPblField),
        ("kzh_eff", HexPblField),
        ("kzm_eff", HexPblField),
        ("dqke", HexPblField),
    ]


class HexPblSolarArgs(ct.Structure):
    _fields_ = [
        ("job", HexPblJob),
        ("gsw", HexPblField),
        ("snowc", HexPblField),
    ]


DIAG_NAMES = (
    "gust10", "uh_2_5km", "scp", "stp", "vis_m", "ceil_m",
    "sbcape", "sbcin", "srh01", "srh03", "shear06",
    "p_sgs", "maxmf_ng", "ztop_ng", "trigger",
)


def enabled(cfg) -> bool:
    """Whether the configuration switches the stage on."""
    return bool(getattr(cfg, "winter_pbl", False))


def _kernel_path() -> Path:
    return Path(__file__).resolve().parent / "kernels" / "winter_pbl.cu"


class _WinterPblEngine:
    def __init__(self) -> None:
        self._jit_mods: dict[int, tuple[object, object]] = {}
        self._arg_pool: dict[int, list[tuple[object, object, object, object]]] = {}
        self._pool_lock = threading.Lock()
        if not _kernel_path().is_file():
            raise RuntimeError(
                f"winter boundary layer: built-in kernel source missing at {_kernel_path()!r}"
            )

    def _get_jit(self, device_id: int):
        cached = self._jit_mods.get(device_id)
        if cached is not None:
            return cached
        import cupy as cp
        from gpuwm import nvrtc_ptx_cache as compiler
        from gpuwm.certify.kernel_manifest import record_module
        from gpuwm.kernel_compile_notice import observe_module_compile

        source = _kernel_path().read_text(encoding="utf-8")
        options = KERNEL_OPTIONS
        key = "gpuwm.core.kernels:winter_pbl"
        with cp.cuda.Device(device_id), observe_module_compile(key):
            binary, _ = compiler.compile_using_nvrtc(
                source, options, None, "winter_pbl.cu"
            )
            mod = cp.cuda.function.Module()
            mod.load(binary.encode() if isinstance(binary, str) else binary)
            fn = mod.get_function("winter_pbl_step_fused_solar_ptr")
        record_module(key, source=source, options=options, module=None)
        cached = (mod, fn)
        self._jit_mods[device_id] = cached
        return cached

    def launch(self, job: HexPblJob, gsw_f: HexPblField, snowc_f: HexPblField, stream_ptr: int, dev_id: int) -> None:
        if job.ncell == 0:
            return
        import cupy as cp
        import numpy as np
        _, fn = self._get_jit(dev_id)
        pack = HexPblSolarArgs(job=job, gsw=gsw_f, snowc=snowc_f)
        raw = bytes(pack)
        nbytes = len(raw)
        slot = None
        with self._pool_lock:
            pool = self._arg_pool.setdefault(dev_id, [])
            for idx, cand in enumerate(pool):
                if cand[0].nbytes == nbytes and cand[3].done:
                    slot = pool.pop(idx)
                    break
        if slot is None:
            with cp.cuda.Device(dev_id):
                abuf = cp.empty(nbytes, dtype=cp.uint8)
                evt = cp.cuda.Event(disable_timing=True)
            hbuf = cp.cuda.alloc_pinned_memory(nbytes)
            hview = np.frombuffer(hbuf, dtype=np.uint8, count=nbytes)
        else:
            abuf, hbuf, hview, evt = slot
        hview[...] = np.frombuffer(raw, dtype=np.uint8)
        cp.cuda.runtime.memcpyAsync(
            int(abuf.data.ptr), int(hbuf.ptr), nbytes,
            cp.cuda.runtime.memcpyHostToDevice, int(stream_ptr),
        )
        block = 128
        grid = (int(job.ncell) + block - 1) // block
        fn((grid,), (block,), (abuf,))
        evt.record(cp.cuda.get_current_stream())
        with self._pool_lock:
            self._arg_pool.setdefault(dev_id, []).append((abuf, hbuf, hview, evt))


def _get_engine() -> _WinterPblEngine:
    global _ENGINE
    with _LOCK:
        if _ENGINE is None:
            _ENGINE = _WinterPblEngine()
        return _ENGINE


def _empty_field() -> HexPblField:
    return HexPblField(None, 0, 0)


def _field_from_array(arr, *, expect_3d: bool, nc: int, nz: int, layout: str = "auto") -> HexPblField:
    if arr is None:
        return _empty_field()
    import cupy as cp
    if not isinstance(arr, cp.ndarray):
        raise RuntimeError(f"winter boundary layer: expected CuPy GPU array, got {type(arr).__name__}")
    if arr.dtype != cp.float32:
        raise RuntimeError(f"winter boundary layer: expected float32 GPU array, got {arr.dtype}")
    if arr.data.ptr & 3:
        raise RuntimeError("winter boundary layer: unaligned GPU pointer")
    if expect_3d:
        if arr.ndim == 3:
            if arr.shape[0] == nz and arr.shape[1] * arr.shape[2] == nc:
                if not arr.flags.c_contiguous:
                    raise RuntimeError("winter boundary layer: 3D (nz,ny,nx) array must be C-contiguous")
                return HexPblField(int(arr.data.ptr), 1, int(nc))
            if arr.shape[0] == nz + 1 and arr.shape[1] * arr.shape[2] == nc:
                if not arr.flags.c_contiguous:
                    raise RuntimeError("winter boundary layer: staggered (nz+1,ny,nx) array must be C-contiguous")
                return HexPblField(int(arr.data.ptr), 1, int(nc))
        elif arr.ndim == 2:
            is_zn = arr.shape == (nz, nc) or arr.shape == (nz + 1, nc)
            is_nz = arr.shape == (nc, nz) or arr.shape == (nc, nz + 1)
            if is_zn and is_nz:
                if layout == "nz_nc":
                    is_nz = False
                elif layout == "nc_nz":
                    is_zn = False
                elif arr.flags.f_contiguous and not arr.flags.c_contiguous:
                    # Fortran (nc, nz) column-major has stride (1, nc)
                    is_zn = False
                else:
                    # Default C-order (nz, nc) has stride (nc, 1)
                    is_nz = False
            if is_zn:
                sc = int(arr.strides[1] // 4)
                sk = int(arr.strides[0] // 4)
                return HexPblField(int(arr.data.ptr), sc, sk)
            if is_nz:
                sc = int(arr.strides[0] // 4)
                sk = int(arr.strides[1] // 4)
                return HexPblField(int(arr.data.ptr), sc, sk)
        raise RuntimeError(f"winter boundary layer: unsupported 3D shape {arr.shape} for (nc={nc}, nz={nz})")
    else:
        if arr.size != nc or not arr.flags.c_contiguous:
            raise RuntimeError(
                f"winter boundary layer: 2D/1D field must be contiguous with size {nc}, got shape={arr.shape}"
            )
        return HexPblField(int(arr.data.ptr), 1, 0)


def _offset_field(f: HexPblField, c0: int) -> HexPblField:
    if not f.data:
        return f
    return HexPblField(int(f.data) + int(c0) * int(f.sc) * 4, f.sc, f.sk)


def get_last_diagnostics(state) -> dict | None:
    entry = _DIAG_CACHE.get(state)
    return None if entry is None else entry[2]


def _diag_slab(state, ny: int, nx: int):
    import cupy as cp
    entry = _DIAG_CACHE.get(state)
    if entry is not None and entry[0] == (ny, nx):
        return entry[2]
    slab = cp.zeros((len(DIAG_NAMES), ny, nx), dtype=cp.float32)
    diags = {name: slab[i] for i, name in enumerate(DIAG_NAMES)}
    _DIAG_CACHE[state] = ((ny, nx), slab, diags)
    return diags


def _dx_field(state, ny: int, nx: int, dx_val: float):
    import cupy as cp
    key = (ny, nx, float(dx_val))
    entry = _DX_CACHE.get(state)
    if entry is not None and entry[0] == key:
        return entry[1]
    arr = cp.full((ny, nx), cp.float32(dx_val), dtype=cp.float32)
    _DX_CACHE[state] = (key, arr)
    return arr


def run_columns(
    *,
    fields: dict,
    nc: int,
    nz: int,
    dt: float,
    flags: int = 0,
    diags_out: dict | None = None,
    layout: str = "auto",
) -> dict:
    """The stage on 32-bit arrays shaped (nz, ny, nx), (nc, nz) or (nz, nc).

    Changes ``rthblten``, ``rqvblten``, ``rublten``, ``rvblten`` and ``hpbl`` in place.  The horizontal gradients (strain,
    div_h, zeta, grad_thv, lap_*) are left out unless given.
    """
    import cupy as cp
    if nc <= 0 or nz <= 0:
        raise ValueError(f"winter boundary layer: invalid dimensions nc={nc}, nz={nz}")
    if not (dt > 0.0):
        raise ValueError(f"winter boundary layer: dt must be positive, got {dt!r}")

    req3 = ("theta", "temp", "pressure", "rho", "dz", "u", "v", "w", "qv", "qke",
            "rthblten", "rqvblten", "rublten", "rvblten")
    req2 = ("dx_m", "hfx", "qfx", "ust", "hpbl")
    missing = [k for k in (*req3, *req2) if fields.get(k) is None]
    if missing:
        raise RuntimeError("winter boundary layer: missing required field(s): " + ", ".join(missing))

    eng = _get_engine()
    dev_id = int(fields["theta"].device.id)
    stream_ptr = int(cp.cuda.get_current_stream().ptr)

    f3 = {k: _field_from_array(fields.get(k), expect_3d=True, nc=nc, nz=nz, layout=layout)
          for k in (*req3, "qc", "qi", "qr", "qs", "qg", "cloud", "kzh", "kzm",
                    "strain", "div_h", "zeta", "grad_thv",
                    "lap_theta", "lap_qv", "lap_u", "lap_v",
                    "kzh_eff", "kzm_eff", "dqke")}
    f2 = {k: _field_from_array(fields.get(k), expect_3d=False, nc=nc, nz=nz)
          for k in (*req2, "xland", "tskin", "snowc", "u10", "v10", "gsw")}

    if diags_out is None:
        slab = cp.zeros((len(DIAG_NAMES), nc), dtype=cp.float32)
        diags_out = {name: slab[i] for i, name in enumerate(DIAG_NAMES)}
    fd = {name: _field_from_array(diags_out.get(name), expect_3d=False, nc=nc, nz=nz)
          for name in DIAG_NAMES}

    for c0 in range(0, nc, CHUNK):
        n_chunk = min(CHUNK, nc - c0)
        job = HexPblJob()
        job.abi_version = ABI_VERSION
        job.struct_bytes = ct.sizeof(HexPblJob)
        job.ncell = int(n_chunk)
        job.nlev = int(nz)
        job.dt = float(dt)
        job.flags = int(flags)
        for k, fld in f3.items():
            setattr(job, k, _offset_field(fld, c0))
        for k, fld in f2.items():
            # Without the snow cover the winter rule acts on the warm nose alone
            if k not in ("gsw", "snowc"):
                setattr(job, k, _offset_field(fld, c0))
        for k, fld in fd.items():
            setattr(job, k, _offset_field(fld, c0))
        gsw_c = _offset_field(f2["gsw"], c0)
        snowc_c = _offset_field(f2["snowc"], c0)
        eng.launch(job, gsw_c, snowc_c, stream_ptr, dev_id)

    return diags_out


def apply_to_arwen_state(
    state,
    cfg,
    atmosphere: dict,
    fields: dict,
    rates: dict,
    *,
    dt: float,
    dx_m=None,
) -> dict:
    """The stage after MYNN, before wind farms, mass coupling and gravity-wave drag."""
    if int(getattr(cfg, "bl_pbl_physics", 0)) != 5:
        raise RuntimeError(
            f"winter boundary layer: requires MYNN PBL (bl_pbl_physics=5), got {getattr(cfg, 'bl_pbl_physics', None)!r}"
        )
    th = atmosphere["theta"]
    nz, ny, nx = th.shape
    nc = ny * nx
    dx_arr = dx_m
    if dx_arr is None or not hasattr(dx_arr, "shape") or getattr(dx_arr, "size", 0) != nc:
        dx_val = float(getattr(cfg, "dx", 3000.0))
        dx_arr = _dx_field(state, ny, nx, dx_val)
    diags = _diag_slab(state, ny, nx)

    w_arr = getattr(state, "w", None)
    if w_arr is None:
        raise RuntimeError("winter boundary layer: state.w is required and missing")

    gsw_arr = fields.get("gsw")
    if gsw_arr is None:
        swd = fields.get("swdown")
        alb = fields.get("albedo")
        if swd is not None and alb is not None:
            gsw_arr = swd * (1.0 - alb)
        else:
            gsw_arr = swd

    payload = {
        "theta": atmosphere["theta"],
        "temp": atmosphere["temperature"],
        "pressure": atmosphere["pressure"],
        "rho": atmosphere["rho"],
        "dz": atmosphere["dz"],
        "u": atmosphere["u"],
        "v": atmosphere["v"],
        "w": w_arr,
        "qv": atmosphere["qv"],
        "qke": fields.get("qke"),
        "qc": atmosphere.get("qc"),
        "qi": atmosphere.get("qi"),
        "qr": getattr(state, "qr", None),
        "qs": atmosphere.get("qs"),
        "qg": getattr(state, "qg", None),
        "cloud": fields.get("cldfra_bl"),
        "dx_m": dx_arr,
        "hfx": fields.get("hfx"),
        "qfx": fields.get("qfx"),
        "ust": fields.get("ust"),
        "hpbl": fields.get("pblh"),
        "xland": fields.get("xland"),
        "tskin": fields.get("tsk"),
        "snowc": fields.get("snowc"),
        "u10": fields.get("u10"),
        "v10": fields.get("v10"),
        "kzh": fields.get("exch_h"),
        "kzm": fields.get("exch_m"),
        "gsw": gsw_arr,
        # No horizontal gradients: no added plumes and no gray-zone 3-D turbulence.
        "strain": None,
        "div_h": None,
        "zeta": None,
        "grad_thv": None,
        "lap_theta": None,
        "lap_qv": None,
        "lap_u": None,
        "lap_v": None,
        "rthblten": rates.get("dtheta"),
        "rqvblten": rates.get("dqv"),
        "rublten": rates.get("du"),
        "rvblten": rates.get("dv"),
    }
    return run_columns(
        fields=payload,
        nc=nc,
        nz=nz,
        dt=float(dt),
        diags_out=diags,
        layout="nz_nc",
    )

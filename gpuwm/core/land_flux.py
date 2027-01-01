"""Land flux: the surface fluxes after the RUC land surface, in their own GPU step (``land_flux = true``, off by default).

Runs behind ``ruc_version = "ruc_8c9f1a8"`` (one step of the ``hrrr_next`` suite, :mod:`gpuwm.named_suite`; woof-nam runs
the same module).  It changes sensible and latent heat, moisture flux, ground flux and albedo in place and nothing else:
``dH + dLH - dGRDFLX`` is 0 to 32-bit rounding (about 3e-5 W/m2), and skin temperature, SST, T2 and Q2 stay as the land
surface left them.  Column by column, so tiles and card splits see the same words.

The kernel is ``kernels/land_flux.cu``, compiled for the card at hand and recorded in the kernel manifest.
"""
from __future__ import annotations

import ctypes as ct
from pathlib import Path
import threading

ABI_VERSION = 0x00010000
NSOIL = 9
CHUNK = 262144

GROUND_UP = 0x00000001
VEG_PERCENT = 0x00000002
USGS = 0x00000004
KNOWN_FLAGS = GROUND_UP | VEG_PERCENT | USGS

_POINTER_FIELDS = (
    "smois", "sh2o", "tslb",
    "t_atm", "qv_atm", "psfc", "wspd", "gsw", "glw", "xland",
    "ivgtyp", "isltyp", "vegfra",
    "snow", "snowh", "snowc", "sst", "xice",
    "lai", "sr", "rainncv", "frc_urb2d",
    "hfx", "qfx", "lh", "grdflx",
    "skintemp", "sfc_albedo", "t2m", "q2",
)
_SOIL_FIELDS = frozenset(("smois", "sh2o", "tslb"))
_INTEGER_FIELDS = frozenset(("ivgtyp", "isltyp"))
_MUTATED_FIELDS = ("hfx", "qfx", "lh", "grdflx", "sfc_albedo")
_OUTPUT_FIELDS = ("hfx", "qfx", "lh", "grdflx", "skintemp", "sfc_albedo", "t2m", "q2")

#: What the scheme's unit is compiled with; its source stands alone, without the shared preamble.
KERNEL_OPTIONS = ("--std=c++17", "--use_fast_math")


def parse_bool_switch(value, name: str) -> bool:
    """A switch by one rule here and in woof-nam.

    Accepts:
      - Python ``bool`` (``True`` / ``False``)
      - Python ``int`` ``0`` or ``1``, no other number
      - Case-insensitive strings ``"true"``, ``"false"``, ``".true."``, ``".false."``
    Refuses everything else by name (including ``"off"``, ``"no"``, ``"F"``, ``".F."``,
    ``"yes"``, ``"on"``, ``"0"``, ``"1"``, ``2``, ``-1``, ``1.0``).
    """
    if type(value) is bool:
        return value
    if type(value) is int and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        tok = value.strip().lower()
        if tok in ("true", ".true."):
            return True
        if tok in ("false", ".false."):
            return False
    raise ValueError(
        f"{name} must be a boolean (true/false, .true./.false., or 0/1), got {value!r}"
    )


class HexLsmJob(ct.Structure):
    _fields_ = [
        ("abi_version", ct.c_uint32),
        ("struct_bytes", ct.c_uint32),
        ("nCells", ct.c_int32),
        ("nSoil", ct.c_int32),
        ("soil_cell_stride", ct.c_int32),
        ("soil_level_stride", ct.c_int32),
        ("flags", ct.c_uint32),
        ("dt", ct.c_float),
        ("lv", ct.c_float),
        ("ice_threshold", ct.c_float),
    ] + [(name, ct.c_void_p) for name in _POINTER_FIELDS]


if ct.sizeof(ct.c_void_p) != 8 or HexLsmJob.smois.offset != 40 or ct.sizeof(HexLsmJob) != 280:
    raise RuntimeError("land flux: 64-bit HexLsmJob ABI layout mismatch")

_LOCK = threading.Lock()
_ENGINE: "_LandFluxEngine | None" = None


def _kernel_path() -> Path:
    return Path(__file__).resolve().parent / "kernels" / "land_flux.cu"


class _LandFluxEngine:
    def __init__(self) -> None:
        self._jit_mods: dict[int, tuple[object, object]] = {}
        self._arg_pool: dict[int, list[tuple[object, object, object, object]]] = {}
        self._pool_lock = threading.Lock()
        if not _kernel_path().is_file():
            raise RuntimeError(
                f"land flux: built-in kernel source missing at {_kernel_path()!r}"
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
        key = "gpuwm.core.kernels:land_flux"
        with cp.cuda.Device(device_id), observe_module_compile(key):
            binary, _ = compiler.compile_using_nvrtc(
                source, options, None, "land_flux.cu"
            )
            mod = cp.cuda.function.Module()
            mod.load(binary.encode() if isinstance(binary, str) else binary)
            fn = mod.get_function("land_flux_step_fused_ptr")
        record_module(key, source=source, options=options, module=None)
        cached = (mod, fn)
        self._jit_mods[device_id] = cached
        return cached

    def launch(self, job: HexLsmJob, stream_ptr: int, dev_id: int) -> None:
        if job.nCells == 0:
            return
        import cupy as cp
        import numpy as np
        _, fn = self._get_jit(dev_id)
        raw = bytes(job)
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
        grid = (int(job.nCells) + block - 1) // block
        fn((grid,), (block,), (abuf,))
        evt.record(cp.cuda.get_current_stream())
        with self._pool_lock:
            self._arg_pool.setdefault(dev_id, []).append((abuf, hbuf, hview, evt))


def _get_engine() -> _LandFluxEngine:
    global _ENGINE
    with _LOCK:
        if _ENGINE is None:
            _ENGINE = _LandFluxEngine()
        return _ENGINE


def _check_1d_or_2d(arr, name: str, nc: int, dev_id: int):
    import cupy as cp
    if not isinstance(arr, cp.ndarray):
        raise RuntimeError(f"land flux: {name} must be a CuPy GPU array, got {type(arr).__name__}")
    expected = cp.int32 if name in _INTEGER_FIELDS else cp.float32
    if arr.dtype != expected:
        raise RuntimeError(f"land flux: {name} expected {expected}, got {arr.dtype}")
    if int(arr.device.id) != dev_id:
        raise RuntimeError(f"land flux: {name} resides on wrong CUDA device")
    if arr.size != nc or not arr.flags.c_contiguous:
        raise RuntimeError(f"land flux: {name} must be C-contiguous with {nc} cells, got shape={arr.shape}")
    if arr.data.ptr & 3:
        raise RuntimeError(f"land flux: {name} pointer is not 4-byte aligned")
    return arr


def _soil_strides(arr, name: str, nc: int, dev_id: int, soil_layout: str = "auto") -> tuple[int, int]:
    import cupy as cp
    if not isinstance(arr, cp.ndarray):
        raise RuntimeError(f"land flux: {name} must be a CuPy GPU array, got {type(arr).__name__}")
    if arr.dtype != cp.float32:
        raise RuntimeError(f"land flux: {name} expected float32, got {arr.dtype}")
    if int(arr.device.id) != dev_id:
        raise RuntimeError(f"land flux: {name} resides on wrong CUDA device")
    if arr.data.ptr & 3:
        raise RuntimeError(f"land flux: {name} pointer is not 4-byte aligned")
    if soil_layout not in ("auto", "soil_first", "cell_major"):
        raise ValueError(f"land flux: invalid soil_layout={soil_layout!r}")
    if arr.ndim == 3 and arr.shape[0] == NSOIL and arr.shape[1] * arr.shape[2] == nc and arr.flags.c_contiguous:
        if soil_layout == "cell_major":
            raise RuntimeError(f"land flux: {name} shape {arr.shape} conflicts with soil_layout='cell_major'")
        return 1, nc
    if arr.ndim == 2:
        if soil_layout == "soil_first":
            if arr.shape != (NSOIL, nc):
                raise RuntimeError(f"land flux: {name} expected shape ({NSOIL}, {nc}) for soil_first, got {arr.shape}")
            cs, ls = int(arr.strides[1]), int(arr.strides[0])
        elif soil_layout == "cell_major":
            if arr.shape != (nc, NSOIL):
                raise RuntimeError(f"land flux: {name} expected shape ({nc}, {NSOIL}) for cell_major, got {arr.shape}")
            cs, ls = int(arr.strides[0]), int(arr.strides[1])
        else:
            if arr.shape == (NSOIL, NSOIL) and nc == NSOIL:
                raise ValueError(
                    f"land flux: ambiguous ({NSOIL}, {NSOIL}) 2D soil array {name!r}; "
                    "pass soil_layout='soil_first' or soil_layout='cell_major' explicitly"
                )
            if arr.shape == (NSOIL, nc):
                cs, ls = int(arr.strides[1]), int(arr.strides[0])
            elif arr.shape == (nc, NSOIL):
                cs, ls = int(arr.strides[0]), int(arr.strides[1])
            else:
                raise RuntimeError(f"land flux: unsupported soil shape {arr.shape} for (nc={nc}, nSoil={NSOIL})")
        if cs <= 0 or ls <= 0 or cs % 4 or ls % 4:
            raise RuntimeError(f"land flux: invalid soil strides ({cs}, {ls}) for {name}")
        return cs // 4, ls // 4
    raise RuntimeError(f"land flux: unsupported soil shape {arr.shape} for {name}")


def _array_byte_span(arr) -> tuple[int, int]:
    """Return conservative contiguous byte span [lo, hi) for overlap detection."""
    base = int(arr.data.ptr)
    item = int(arr.dtype.itemsize)
    if arr.size == 0:
        return base, base
    lo = 0
    hi = 0
    for dim, stride in zip(arr.shape, arr.strides):
        if dim <= 1:
            continue
        delta = (int(dim) - 1) * int(stride)
        if delta < 0:
            lo += delta
        else:
            hi += delta
    return base + lo, base + hi + item


def run_columns(
    *,
    fields: dict,
    nc: int,
    dt: float,
    flags: int = GROUND_UP | VEG_PERCENT,
    lv: float = 2500000.0,
    ice_threshold: float = 0.02,
    soil_layout: str = "auto",
) -> None:
    """The stage on 32-bit arrays, column by column.

    Changes ``hfx``, ``qfx``, ``lh``, ``grdflx`` and ``sfc_albedo`` in place; ``skintemp``, ``t2m``, ``q2`` and ``sst`` are
    read only.
    """
    import cupy as cp
    if nc <= 0:
        raise ValueError(f"land flux: invalid nc={nc}")
    if not (0.0 < float(dt) <= 7200.0):
        raise ValueError(f"land flux: dt must lie in (0, 7200], got {dt!r}")
    if type(flags) is not int or flags < 0 or (flags & ~KNOWN_FLAGS) != 0:
        raise ValueError(f"land flux: unknown or invalid flags=0x{int(flags) if isinstance(flags, int) else 0:x} (known=0x{KNOWN_FLAGS:x})")
    if not (1.0e6 <= float(lv) <= 4.0e6):
        raise ValueError(f"land flux: lv={lv!r} outside [1e6, 4e6] J/kg")
    if not (0.0 < float(ice_threshold) <= 1.0):
        raise ValueError(f"land flux: ice_threshold={ice_threshold!r} outside (0, 1]")

    req = (
        "smois", "sh2o", "tslb", "t_atm", "qv_atm", "psfc", "wspd",
        "gsw", "glw", "xland", "ivgtyp", "isltyp", "vegfra",
        "snow", "snowh", "snowc",
        "hfx", "qfx", "lh", "grdflx", "skintemp", "sfc_albedo", "t2m", "q2",
    )
    missing = [k for k in req if fields.get(k) is None]
    if missing:
        raise RuntimeError("land flux: missing required field(s): " + ", ".join(missing))

    dev_id = int(fields["hfx"].device.id)
    stream_ptr = int(cp.cuda.get_current_stream().ptr)
    eng = _get_engine()

    soil_stride = None
    for nm in ("smois", "sh2o", "tslb"):
        st = _soil_strides(fields[nm], nm, nc, dev_id, soil_layout=soil_layout)
        if soil_stride is None:
            soil_stride = st
        elif soil_stride != st:
            raise RuntimeError("land flux: smois/sh2o/tslb must have matching strides")
    cs, ls = soil_stride
    max_soil_idx = (nc - 1) * cs + (NSOIL - 1) * ls
    if max_soil_idx > 2147483647:
        raise ValueError(f"land flux: soil index {max_soil_idx} exceeds int32 range")

    for nm in _POINTER_FIELDS:
        if nm in _SOIL_FIELDS:
            continue
        arr = fields.get(nm)
        if arr is not None:
            _check_1d_or_2d(arr, nm, nc, dev_id)

    # BREAKAGE PREVENTED: a field changed in place that shares memory with another would change that one too.
    spans = {nm: _array_byte_span(fields[nm]) for nm in _POINTER_FIELDS if fields.get(nm) is not None}
    for m_nm in _MUTATED_FIELDS:
        m_lo, m_hi = spans[m_nm]
        for o_nm, (o_lo, o_hi) in spans.items():
            if o_nm == m_nm:
                continue
            if m_lo < o_hi and o_lo < m_hi:
                raise RuntimeError(
                    f"land flux: mutated buffer {m_nm!r} [{m_lo:#x},{m_hi:#x}) overlaps {o_nm!r} [{o_lo:#x},{o_hi:#x})"
                )

    ptrs = {nm: (int(fields[nm].data.ptr) if fields.get(nm) is not None else 0) for nm in _POINTER_FIELDS}
    cell_bytes = {nm: (4 * cs if nm in _SOIL_FIELDS else 4) for nm in _POINTER_FIELDS}

    for offset in range(0, nc, CHUNK):
        count = min(CHUNK, nc - offset)
        job = HexLsmJob()
        job.abi_version = ABI_VERSION
        job.struct_bytes = ct.sizeof(HexLsmJob)
        job.nCells = int(count)
        job.nSoil = NSOIL
        job.soil_cell_stride = int(cs)
        job.soil_level_stride = int(ls)
        job.flags = int(flags)
        job.dt = float(dt)
        job.lv = float(lv)
        job.ice_threshold = float(ice_threshold)
        for nm in _POINTER_FIELDS:
            base = ptrs[nm]
            setattr(job, nm, (base + offset * cell_bytes[nm]) if base else 0)
        eng.launch(job, stream_ptr, dev_id)


def apply_to_arwen_state(
    state,
    cfg,
    atmosphere: dict,
    fields: dict,
    *,
    dt: float,
    precipitation=None,
    ruc_params=None,
    live=None,
) -> None:
    """The stage right after the RUC land surface (9 soil levels).

    ``live`` holds the land step's own arrays when the call comes from inside that step (RUC 8c9f1a8); they stand in
    the place of ``fields``'s.
    """
    import cupy as cp
    if int(getattr(cfg, "sf_surface_physics", 0)) != 3:
        raise RuntimeError(
            f"land flux: requires RUC LSM (sf_surface_physics=3), got {getattr(cfg, 'sf_surface_physics', None)!r}"
        )
    smois = fields.get("smois")
    if smois is None or smois.shape[0] != NSOIL:
        raise RuntimeError(
            f"land flux: requires 9-level RUC soil state, got shape={getattr(smois, 'shape', None)!r}"
        )
    nc = int(fields["tsk"].size)
    if live is not None:
        fields = {**fields, **live}

    # First atmospheric level T, qv, and surface pressure
    t_atm = cp.ascontiguousarray(atmosphere["temperature"][0], dtype=cp.float32)
    qv_atm = cp.ascontiguousarray(atmosphere["qv"][0], dtype=cp.float32)
    psfc = fields.get("psfc")
    if psfc is None:
        psfc = cp.ascontiguousarray(atmosphere["pressure"][0], dtype=cp.float32)
    else:
        psfc = cp.ascontiguousarray(psfc, dtype=cp.float32)

    # The wind the surface layer formed its fluxes with (gust part included).  BREAKAGE PREVENTED:
    # with the 10 m wind, which is weaker, dew, evaporation and the urban store took another wind.
    u10 = fields.get("u10")
    v10 = fields.get("v10")
    if fields.get("wspd") is not None:
        wspd = fields["wspd"]
    elif u10 is not None and v10 is not None:
        wspd = cp.hypot(cp.ascontiguousarray(u10, dtype=cp.float32), cp.ascontiguousarray(v10, dtype=cp.float32))
    else:
        wspd = cp.hypot(
            cp.ascontiguousarray(atmosphere["u"][0], dtype=cp.float32),
            cp.ascontiguousarray(atmosphere["v"][0], dtype=cp.float32),
        )

    use_albsol = int(getattr(cfg, "alb_sol", 0)) == 1
    alb_field = fields["albsol"] if (use_albsol and "albsol" in fields) else fields.get("albedo")
    gsw = fields.get("gsw")
    if gsw is None:
        swd = fields.get("swdown")
        if swd is not None and alb_field is not None:
            gsw = cp.ascontiguousarray(swd * (cp.float32(1.0) - alb_field), dtype=cp.float32)
        elif swd is not None:
            gsw = cp.ascontiguousarray(swd, dtype=cp.float32)

    rainncv = None
    if precipitation is not None:
        rainncv = getattr(precipitation, "rain_nonconvective", None)
    if rainncv is None:
        rainncv = fields.get("rainncv")

    use_real_urb = parse_bool_switch(
        getattr(cfg, "land_flux_use_urban_frac", False),
        "land_flux_use_urban_frac",
    )
    if use_real_urb:
        frc_urb = fields.get("frc_urb2d")
        if frc_urb is None:
            raise ValueError(
                "land flux: land_flux_use_urban_frac=True requested, but frc_urb2d is absent; "
                "refusing silent fallback to constant 0.85 urban fraction"
            )
    else:
        frc_urb = None

    flags = GROUND_UP | VEG_PERCENT
    dataset_id = getattr(ruc_params, "dataset_identifier", "") if ruc_params is not None else ""
    if str(dataset_id).upper() == "USGS":
        flags |= USGS
    ice_thr = float(getattr(ruc_params, "xice_threshold", 0.02)) if ruc_params is not None else (
        0.02 if int(getattr(cfg, "fractional_seaice", 0)) == 1 else 0.5
    )

    payload = {
        "smois": fields["smois"],
        "sh2o": fields["sh2o"],
        "tslb": fields["tslb"],
        "t_atm": t_atm,
        "qv_atm": qv_atm,
        "psfc": psfc,
        "wspd": cp.ascontiguousarray(wspd, dtype=cp.float32),
        "gsw": gsw,
        "glw": fields.get("glw"),
        "xland": fields.get("xland"),
        "ivgtyp": fields.get("ivgtyp"),
        "isltyp": fields.get("isltyp"),
        "vegfra": fields.get("vegfra"),
        "snow": fields.get("snow"),
        "snowh": fields.get("snowh"),
        "snowc": fields.get("snowc"),
        "sst": fields.get("sst"),
        "xice": fields.get("xice"),
        "lai": fields.get("lai"),
        "sr": fields.get("sr"),
        "rainncv": rainncv,
        "frc_urb2d": frc_urb,
        "hfx": fields.get("hfx"),
        "qfx": fields.get("qfx"),
        "lh": fields.get("lh"),
        "grdflx": fields.get("grdflx"),
        "skintemp": fields.get("tsk"),
        "sfc_albedo": alb_field,
        "t2m": fields.get("t2"),
        "q2": fields.get("q2"),
    }
    run_columns(
        fields=payload,
        nc=nc,
        dt=float(dt),
        flags=flags,
        lv=2500000.0,
        ice_threshold=ice_thr,
        soil_layout="soil_first",
    )

"""Wet hail: growth and shedding of wet hail behind TEMPO, with its radar (``wet_hail = true``, off by default).

One step of the ``hrrr_next`` suite (:mod:`gpuwm.named_suite`; woof-nam runs the same module).  Off, nothing here is
imported.  On, after TEMPO's last inner step:
  - the hail step runs once a model step over ``wet_hail_phys_frac`` of it and changes potential temperature, vapour,
    rain, graupel, their numbers and the graupel volume; cloud, ice and snow stay as they are (cloud water rimes only
    with ``wet_hail_cloud_riming``);
  - where a frame asks for reflectivity, the S-band radar of the corrected spectra replaces it, blended with the plain
    one by ``wet_hail_refl_blend`` (1: the corrected one alone), held to [-35, 95] dBZ;
  - the largest hail diameter of the column is formed with the radar, at every call unless the host asks for it with
    the reflectivity alone; TEMPO's own value stays where the radar gives none.
Units: graupel volume in L/kg inside the kernel and m3/kg in the model; dry air density; heights of the lower faces.

The kernel is ``kernels/wet_hail.cu``, compiled for the card at hand and recorded in the kernel manifest.
"""
from __future__ import annotations

import ctypes as ct
import os
import threading
import weakref
from pathlib import Path
from typing import Any

import cupy as cp

from gpuwm.core import constants as c
from gpuwm.core.state import DTYPE

P = ct.c_void_p
F = ct.c_float
I = ct.c_int

_DEFAULT_CHUNK = 16384
#: The work fields of the columns done at once: of every layer, and one a column.
_COLUMN_LAYERS = ("th", "p", "rho", "z", "dz", "w", "qv", "qc", "qr", "qi", "qs", "qg", "nc", "nr", "ni", "ng", "qb", "zeros3",
                  "scr0", "scr1", "scr2", "scr3", "scr4", "scr5", "scr6", "scr7", "zh", "zdr", "kdp", "cc")
_COLUMN_FACES = ("zeros2", "area_default", "shi", "mesh", "posh", "dmax", "flash", "fed", "volume")

#: What the scheme's unit is compiled with; its source stands alone, without the shared preamble.
KERNEL_OPTIONS = ("--std=c++17", "--use_fast_math")


class _TempoJob(ct.Structure):
    """The radar's argument block, as the kernel reads it (312 bytes)."""

    _fields_ = [
        ("nc", I), ("nz", I), ("band", I), ("radar_alt_m", F),
        ("T", P), ("pressure", P), ("rho", P), ("z", P), ("dz", P),
        ("qv", P), ("qc", P), ("qr", P), ("nr", P), ("qs", P), ("qi", P),
        ("qg", P), ("ng", P), ("volg", P), ("u", P), ("v", P), ("w", P),
        ("x", P), ("y", P), ("area", P),
        ("fs", P), ("fg", P), ("zh", P), ("zv", P), ("zdr", P), ("kdp", P),
        ("cc", P), ("ldr", P), ("vt", P), ("vr", P),
        ("shi", P), ("mesh", P), ("posh", P), ("dmax", P),
        ("flash", P), ("fed", P), ("volume", P),
    ]


_BRIDGE = (
    "th", "qv", "qc", "nc", "qr", "nr", "qg", "ng", "qb", "qs",
    "z", "dz", "p", "rho", "w", "qi", "ni",
)

# Pack, unpack and radar store; the graupel volume (blockIdx.z == 8) goes from m^3/kg to L/kg and back.
_CUDA = r"""
#define VIEW(x) float *x, long long x##_ld
#define PAIR(x) VIEW(x), float *x##_buf
#define BRIDGE PAIR(th), PAIR(qv), PAIR(qc), PAIR(nc), PAIR(qr), PAIR(nr), \
    PAIR(qg), PAIR(ng), PAIR(qb), PAIR(qs), PAIR(z), PAIR(dz), PAIR(p), \
    PAIR(rho), PAIR(w), PAIR(qi), PAIR(ni)

extern "C" __global__ void tempo_ng_pack(int base, int n, int nz, VIEW(pii),
    BRIDGE, int guard, float *zero_qc, float *zero_nc)
{
    __shared__ float tile[32][33];
    const float *src;
    float *dst;
    long long ld;
#define PICK(i,x) case i: src=x; ld=x##_ld; dst=x##_buf; break
    switch (blockIdx.z) {
        PICK(0,th); PICK(1,qv); PICK(2,qc); PICK(3,nc); PICK(4,qr);
        PICK(5,nr); PICK(6,qg); PICK(7,ng); PICK(8,qb); PICK(9,qs);
        PICK(10,z); PICK(11,dz); PICK(12,p); PICK(13,rho); PICK(14,w);
        PICK(15,qi); PICK(16,ni);
        default: return;
    }
#undef PICK
    const int x = threadIdx.x, y = threadIdx.y;
    const int c = blockIdx.x * 32, k = blockIdx.y * 32;
    for (int r = y; r < 32; r += 8) {
        if (c+x < n && k+r < nz) {
            float v = src ? src[(k+r)*ld + base+c+x] : 0.0f;
            if (blockIdx.z == 0)
                v = __fmul_rn(v, pii[(k+r)*pii_ld + base+c+x]);
            else if (blockIdx.z == 8)
                v = __fmul_rn(v, 1000.0f);  // TP9: model volg m^3/kg -> TEMPO L/kg
            tile[r][x] = v;
        }
    }
    __syncthreads();
    for (int r = y; r < 32; r += 8) {
        if (c+r < n && k+x < nz) {
            const int j = (c+r)*nz + k+x;
            dst[j] = tile[x][r];
            if (guard && blockIdx.z == 0) zero_qc[j] = zero_nc[j] = 0.0f;
        }
    }
}

__device__ float lower_val(float x, float lo) {
    return isnan(x) ? x : fmaxf(x, lo);
}

extern "C" __global__ void tempo_ng_unpack(int base, int n, int nz, VIEW(pii),
    BRIDGE, int hail, int cloud)
{
    const int b = blockIdx.x*32 + threadIdx.x, k = blockIdx.y*8 + threadIdx.y;
    if (b >= n || k >= nz) return;
    const int c = base + b, j = b*nz + k;
#define SAVE(x) do { float v = x##_buf[j]; \
    if (x && isfinite(v) && v >= 0.0f) x[k*x##_ld + c] = v; } while (0)
    if (hail) {
        SAVE(qv);
        if (cloud) { SAVE(qc); SAVE(nc); }
        SAVE(nr);
        const float t = __fdiv_rn(th_buf[j], lower_val(pii[k*pii_ld + c], 0.05f));
        if (t > 150.0f && t < 1200.0f) th[k*th_ld + c] = t;
        SAVE(qr);
        SAVE(qg);
        SAVE(ng);
        {
            float v = qb_buf[j];
            if (qb && isfinite(v) && v >= 0.0f) {
                qb[k*qb_ld + c] = __fmul_rn(v, 1.0e-3f);  // TP9: TEMPO L/kg -> model m^3/kg
            }
        }
    }
#undef SAVE
}

extern "C" __global__ void tempo_ng_radar_store(int base, int n, int nz,
    VIEW(refl), int write_refl, float *hail_out, const float *zh, const float *dmax_mm,
    int hail_in_metres)
{
    const int b = blockIdx.x*32 + threadIdx.x, k = blockIdx.y*8 + threadIdx.y;
    if (b >= n || k >= nz) return;
    if (write_refl && refl) {
        const float v = zh[b*nz + k];
        if (v >= -35.f && v <= 95.f) refl[k*refl_ld + base + b] = v;
    }
    if (k == 0 && hail_out) {
        const float mm = dmax_mm[b];
        const float m = __fmul_rn(mm, 1.e-3f);
        if (isfinite(mm) && m >= 0.f && m <= 0.25f) {
            hail_out[base + b] = hail_in_metres ? m : mm;
        }
    }
}
"""


def enabled(cfg: Any) -> bool:
    """Whether the configuration switches the stage on."""
    return bool(getattr(cfg, "wet_hail", False))


def _resolve_options(cfg: Any) -> dict[str, Any]:
    refl_mode = str(getattr(cfg, "wet_hail_refl_mode", "nexrad_realistic")).strip().lower()
    if refl_mode not in ("legacy", "nexrad_realistic"):
        raise ValueError(f"wet hail: unknown refl_mode={refl_mode!r}")

    blend_val = float(getattr(cfg, "wet_hail_refl_blend", 1.0))
    if not (-float("inf") < blend_val < float("inf")) or not (0.0 <= blend_val <= 1.0):
        raise ValueError(f"wet hail: refl_blend must be in [0, 1], got {blend_val!r}")

    phys_frac = float(getattr(cfg, "wet_hail_phys_frac", 0.25))
    if not (0.0 <= phys_frac <= 1.0):
        raise ValueError(f"wet hail: phys_frac must be in [0, 1], got {phys_frac!r}")

    do_phys = bool(getattr(cfg, "wet_hail_physics", True))
    do_radar = bool(getattr(cfg, "wet_hail_radar", True))
    hail_qc = bool(getattr(cfg, "wet_hail_cloud_riming", False))
    protected = False

    return {
        "refl_mode": refl_mode,
        "refl_blend": 0.0 if refl_mode == "legacy" else blend_val,
        "phys_frac": phys_frac,
        "do_phys": do_phys,
        "do_radar": do_radar,
        "hail_qc": hail_qc,
        "protected": protected,
    }


class _WetHailEngine:
    """The hail step and the radar in chunks of columns, on each card; its work arrays stand outside the model state."""

    def __init__(self) -> None:
        self._jit_mods: dict[int, tuple[Any, Any, Any]] = {}

        self.chunk_cells = _DEFAULT_CHUNK
        self._bridge_mods: dict[int, tuple[Any, Any, Any, Any]] = {}

    def _get_bridge_kernels(self, device_id: int):
        cached = self._bridge_mods.get(device_id)
        if cached is not None:
            return cached
        from gpuwm import nvrtc_ptx_cache as compiler
        from gpuwm.certify.kernel_manifest import record_module
        from gpuwm.kernel_compile_notice import observe_module_compile
        options = ("--std=c++17", "--fmad=false", "--prec-div=true")
        key = "gpuwm.core.kernels:wet_hail_bridge"
        with cp.cuda.Device(device_id), observe_module_compile(key):
            binary, _ = compiler.compile_using_nvrtc(
                _CUDA, options, None, "wet_hail_bridge.cu"
            )
            mod = cp.cuda.function.Module()
            mod.load(binary.encode() if isinstance(binary, str) else binary)
            fn_pack = mod.get_function("tempo_ng_pack")
            fn_unpack = mod.get_function("tempo_ng_unpack")
            fn_rstore = mod.get_function("tempo_ng_radar_store")
        record_module(key, source=_CUDA, options=options, module=None)
        cached = (mod, fn_pack, fn_unpack, fn_rstore)
        self._bridge_mods[device_id] = cached
        return cached

    def _get_jit_kernels(self, device_id: int):
        cached = self._jit_mods.get(device_id)
        if cached is not None:
            return cached
        from gpuwm import nvrtc_ptx_cache as compiler
        from gpuwm.certify.kernel_manifest import record_module
        from gpuwm.kernel_compile_notice import observe_module_compile
        kpath = Path(__file__).resolve().parent / "kernels" / "wet_hail.cu"
        source = kpath.read_text(encoding="utf-8")
        options = KERNEL_OPTIONS
        key = "gpuwm.core.kernels:wet_hail"
        with cp.cuda.Device(device_id), observe_module_compile(key):
            binary, _ = compiler.compile_using_nvrtc(
                source, options, None, "wet_hail.cu"
            )
            mod = cp.cuda.function.Module()
            mod.load(binary.encode() if isinstance(binary, str) else binary)
            fn_hail = mod.get_function("t04_step")
            fn_rad = mod.get_function("tempo_columns_sb_flat")
        record_module(key, source=source, options=options, module=None)
        cached = (mod, fn_hail, fn_rad)
        self._jit_mods[device_id] = cached
        return cached

    @staticmethod
    def _grid_bufs(array, nz: int, ny: int, nx: int) -> dict[str, cp.ndarray]:
        return {"rho_dry": array((nz, ny, nx), cp.float32), "z_lower": array((nz, ny, nx), cp.float32),
                "area": array((ny, nx), cp.float32), "hail_tmp": array((ny, nx), cp.float32)}

    def _column_bufs(self, array, device_id: int, chunk: int, nz: int) -> dict[str, Any]:
        """The fields of the columns done at once, one behind another in the memory of the call."""
        buf: dict[str, Any] = {name: array((chunk, nz), cp.float32) for name in _COLUMN_LAYERS}
        buf |= {name: array((chunk,), cp.float32) for name in _COLUMN_FACES}
        for name in ("zeros3", "zeros2"):
            buf[name].fill(0)
        buf["area_default"].fill(cp.float32(9.0e6))
        _, buf["tempo_ng_pack"], buf["tempo_ng_unpack"], buf["tempo_ng_radar_store"] = self._get_bridge_kernels(device_id)
        return buf

    def run_columns(
        self,
        *,
        array,
        fields: dict[str, cp.ndarray],
        dt: float,
        refl_out: cp.ndarray | None,
        refl_due: bool,
        hail_out: cp.ndarray | None,
        hail_in_metres: bool,
        area_1d: cp.ndarray | None,
        opts: dict[str, Any],
    ) -> None:
        required = (
            "pii", "th", "p", "rho", "z", "dz", "w",
            "qv", "qc", "nc", "qr", "nr", "qi", "ni", "qs", "qg", "ng", "qb",
        )
        missing = [k for k in required if fields.get(k) is None]
        if missing:
            raise RuntimeError(
                "wet hail: missing required field(s): " + ", ".join(missing)
            )

        nz, cells = fields["qv"].shape
        if nz <= 0 or cells <= 0 or cells * nz >= 2**31:
            raise ValueError(f"wet hail: invalid grid shape {(nz, cells)}")
        dev_id = int(fields["qv"].device.id)
        if dev_id != cp.cuda.runtime.getDevice():
            raise ValueError("wet hail: arrays must reside on the active CUDA device")

        do_phys = bool(opts["do_phys"])
        do_radar = bool(opts["do_radar"])
        phys_dt = float(opts["phys_frac"]) * float(dt)
        do_hail = do_phys and phys_dt > 0.0
        hail_qc = bool(opts["hail_qc"])
        refl_mode = opts["refl_mode"]
        refl_blend = float(opts["refl_blend"])
        protected = bool(opts.get("protected", False))
        refl_code = (1 if protected else 2) if (refl_mode == "nexrad_realistic" and refl_blend > 0.0) else 0

        if do_radar and refl_due and refl_out is None:
            raise RuntimeError("wet hail: refl_due=True requires a valid refl_out buffer")

        def view2(name: str, a: cp.ndarray):
            if (
                not isinstance(a, cp.ndarray)
                or a.device.id != dev_id
                or a.dtype != cp.float32
                or a.shape != (nz, cells)
                or a.data.ptr % 4
                or a.strides[0] % 4
                or a.strides[1] != 4
                or a.strides[0] < cells * 4
            ):
                raise ValueError(
                    f"wet hail: invalid FP32 layout for {name}: shape={getattr(a, 'shape', None)} "
                    f"dtype={getattr(a, 'dtype', None)} strides={getattr(a, 'strides', None)}"
                )
            return a, cp.int64(a.strides[0] // 4)

        chunk = min(self.chunk_cells, cells)
        buf = self._column_bufs(array, dev_id, chunk, nz)
        stream_ptr = P(int(cp.cuda.get_current_stream().ptr))

        pack_args = view2("pii", fields["pii"])
        for name in _BRIDGE:
            pack_args += (*view2(name, fields[name]), buf[name])

        guard = cp.int32(1 if (do_hail and not hail_qc) else 0)
        planes = len(_BRIDGE)

        if refl_due and refl_out is not None:
            refl_v, refl_ld = view2("refl_out", refl_out)
        else:
            refl_v, refl_ld = cp.uint64(0), cp.int64(0)

        if do_radar:
            if hail_out is None or hail_out.shape != (cells,) or hail_out.dtype != cp.float32 or not hail_out.flags.c_contiguous:
                raise ValueError("wet hail: hail_out must be contiguous 1-D FP32 of length cells")

        if area_1d is not None:
            if area_1d.shape != (cells,) or area_1d.dtype != cp.float32 or not area_1d.flags.c_contiguous:
                raise ValueError("wet hail: area_1d must be contiguous 1-D FP32 of length cells")

        for c0 in range(0, cells if (do_hail or do_radar) else 0, chunk):
            c1 = min(c0 + chunk, cells)
            nc_c = c1 - c0

            extent = (cp.int32(c0), cp.int32(nc_c), cp.int32(nz))
            blocks_t = ((nc_c + 31) // 32, (nz + 31) // 32, planes)
            buf["tempo_ng_pack"](
                blocks_t,
                (32, 8),
                (*extent, *pack_args, guard, buf["scr6"], buf["scr7"]),
            )

            if do_hail:
                qc_arr = buf["qc"] if hail_qc else buf["scr6"]
                nc_arr = buf["nc"] if hail_qc else buf["scr7"]
                _, fn_hail, _ = self._get_jit_kernels(dev_id)
                count_h = nc_c * nz
                fn_hail(
                    ((count_h + 255) // 256,), (256,),
                    (
                        cp.int32(count_h), cp.float32(phys_dt),
                        buf["rho"], buf["p"], buf["w"],
                        buf["th"], buf["qv"], qc_arr, nc_arr,
                        buf["qr"], buf["nr"], buf["qg"], buf["ng"], buf["qb"],
                        buf["scr0"], buf["scr1"], buf["scr2"], buf["scr3"], buf["scr4"],
                    ),
                )

                blocks_u = ((nc_c + 31) // 32, (nz + 7) // 8)
                buf["tempo_ng_unpack"](
                    blocks_u,
                    (32, 8),
                    (*extent, *pack_args, cp.int32(1), cp.int32(1 if hail_qc else 0)),
                )

            if do_radar:
                area_arr = area_1d[c0:c1] if area_1d is not None else buf["area_default"]
                _, _, fn_rad = self._get_jit_kernels(dev_id)
                fn_rad(
                    ((nc_c + 3) // 4,), (128,),
                    (
                        cp.int32(nc_c), cp.int32(nz), cp.int32(0), cp.float32(0.0),
                        cp.int32(refl_code), cp.float32(refl_blend),
                        buf["th"], buf["p"], buf["rho"], buf["z"], buf["dz"],
                        buf["qv"], buf["qc"], buf["qr"], buf["nr"], buf["qs"],
                        buf["qi"], buf["qg"], buf["ng"], buf["qb"],
                        buf["zeros3"], buf["zeros3"], buf["w"],
                        buf["zeros2"], buf["zeros2"], area_arr,
                        buf["scr0"], buf["scr1"], buf["zh"], buf["scr2"],
                        buf["zdr"], buf["kdp"], buf["cc"], buf["scr3"],
                        buf["scr4"], buf["scr5"],
                        buf["shi"], buf["mesh"], buf["posh"], buf["dmax"],
                        buf["flash"], buf["fed"], buf["volume"],
                    ),
                )

                blocks_r = ((nc_c + 31) // 32, (nz + 7) // 8)
                buf["tempo_ng_radar_store"](
                    blocks_r,
                    (32, 8),
                    (
                        *extent,
                        refl_v, refl_ld,
                        cp.int32(1 if refl_due else 0),
                        hail_out,
                        buf["zh"], buf["dmax"],
                        cp.int32(1 if hail_in_metres else 0),
                    ),
                )


def held_bytes(nz: int, columns: int) -> int:
    """The work memory of one call: two fields of the domain, and those of the columns done at once."""
    chunk = min(_DEFAULT_CHUNK, int(columns))
    layers, faces = len(_COLUMN_LAYERS), len(_COLUMN_FACES)
    return (4 * int(nz) * (2 * int(columns) + layers * chunk) + 4 * (2 * int(columns) + faces * chunk)
            + 512 * (4 + layers + faces))       # each array starts on a boundary of 512 bytes


_ENGINE: _WetHailEngine | None = None
_ENGINE_LOCK = threading.Lock()
# The hail diameter of the last call by state, outside the state so that a restart holds what it held.
_LAST_HAIL_MM: weakref.WeakKeyDictionary[Any, cp.ndarray] = weakref.WeakKeyDictionary()


def pop_last_hail_mm(state: Any) -> cp.ndarray | None:
    """Retrieve and clear the transient hail diameter (mm) produced for ``state``."""
    return _LAST_HAIL_MM.pop(state, None)


def _get_engine() -> _WetHailEngine:
    global _ENGINE
    with _ENGINE_LOCK:
        if _ENGINE is None:
            _ENGINE = _WetHailEngine()
        return _ENGINE


def apply_to_arwen_state(
    state: Any,
    cfg: Any,
    dt: float,
    *,
    th: cp.ndarray,
    pii: cp.ndarray,
    dz: cp.ndarray,
    w_mass: cp.ndarray,
    sfc: dict[str, cp.ndarray],
    refl_out: cp.ndarray | None,
    refl_10cm_due: bool,
) -> None:
    """The stage after TEMPO's last inner step, before the precipitation is summed and the reflectivity is stored.

    It keeps nothing in ``state.scratch``, so a restart holds what it held; the hail diameter (mm) a column host asks for
    waits in :func:`pop_last_hail_mm`.  ``sfc['max_hail_diameter_column']`` keeps TEMPO's value with the radar off and
    where the radar gives none.
    """
    from gpuwm.core.transient_block import lent
    nz, ny, nx = state.p.shape
    with lent(state, "wet_hail", held_bytes(nz, ny * nx)) as (array, _):
        _apply(array, state, cfg, dt, th=th, pii=pii, dz=dz, w_mass=w_mass, sfc=sfc, refl_out=refl_out,
               refl_10cm_due=refl_10cm_due)


def _apply(array, state, cfg, dt, *, th, pii, dz, w_mass, sfc, refl_out, refl_10cm_due) -> None:
    opts = _resolve_options(cfg)
    if (not refl_10cm_due) and getattr(state, "_radar_stage_on_refl_due", False):
        opts = dict(opts)
        opts["do_radar"] = False
    eng = _get_engine()

    nz, ny, nx = state.p.shape
    nc = ny * nx
    gb = eng._grid_bufs(array, nz, ny, nx)

    if getattr(state, "alt", None) is None:
        raise RuntimeError("wet hail: state.alt (1/rho_dry) is required and missing")
    rho_dry = gb["rho_dry"]
    cp.divide(DTYPE(1.0), state.alt, out=rho_dry)

    phb = state.phb if state.phb.ndim == 3 else state.phb[:, None, None]
    z_lower = gb["z_lower"]
    cp.add(phb[:-1], state.php[:-1], out=z_lower)
    z_lower /= DTYPE(c.G)

    for req_name in ("qv", "qc", "nc", "qr", "nr", "qi", "ni", "qs", "qg", "ng", "volg"):
        if getattr(state, req_name, None) is None:
            raise RuntimeError(f"wet hail: required state field {req_name!r} is missing")

    writable_copies: list[tuple[cp.ndarray, cp.ndarray]] = []

    def flat3(name: str, a: cp.ndarray | None, *, writable: bool = False) -> cp.ndarray:
        if a is None:
            raise RuntimeError(f"wet hail: required state field {name!r} is missing")
        if a.flags.c_contiguous and a.dtype == cp.float32:
            return a.reshape(nz, nc)
        arr = cp.ascontiguousarray(a, dtype=cp.float32)
        if writable:
            writable_copies.append((a, arr))
        return arr.reshape(nz, nc)

    fields = {
        "pii": flat3("pii", pii),
        "th": flat3("th", th, writable=True),
        "p": flat3("p", state.p),
        "rho": flat3("rho", rho_dry),
        "z": flat3("z_lower", z_lower),
        "dz": flat3("dz", dz),
        "w": flat3("w_lower", w_mass),
        "qv": flat3("qv", state.qv, writable=True),
        "qc": flat3("qc", state.qc, writable=bool(opts["hail_qc"])),
        "nc": flat3("nc", state.nc, writable=bool(opts["hail_qc"])),
        "qr": flat3("qr", state.qr, writable=True),
        "nr": flat3("nr", state.nr, writable=True),
        "qi": flat3("qi", state.qi),
        "ni": flat3("ni", state.ni),
        "qs": flat3("qs", state.qs),
        "qg": flat3("qg", state.qg, writable=True),
        "ng": flat3("ng", state.ng, writable=True),
        "qb": flat3("volg", state.volg, writable=True),
    }

    area_1d = None
    dx_val = getattr(cfg, "dx", None)
    dy_val = getattr(cfg, "dy", None)
    if dx_val and dy_val and float(dx_val) > 0.0 and float(dy_val) > 0.0:
        msftx = getattr(state, "msftx", None)
        msfty = getattr(state, "msfty", None)
        area_buf = gb["area"]
        if msftx is not None and msfty is not None:
            cp.divide(DTYPE(float(dx_val) * float(dy_val)), msftx * msfty, out=area_buf)
        else:
            area_buf.fill(DTYPE(float(dx_val) * float(dy_val)))
        area_1d = area_buf.reshape(nc)

    hail_tmp = None
    if opts["do_radar"]:
        hail_tmp = gb["hail_tmp"]
        hail_tmp.fill(cp.float32(cp.nan))

    refl_flat = None
    if refl_10cm_due:
        if refl_out is None:
            raise RuntimeError("wet hail: refl_10cm_due=True but refl_out is None")
        if not (refl_out.flags.c_contiguous and refl_out.dtype == cp.float32 and refl_out.shape == (nz, ny, nx)):
            raise RuntimeError("wet hail: refl_out must be contiguous FP32 (nz, ny, nx)")
        refl_flat = refl_out.reshape(nz, nc)

    eng.run_columns(
        array=array,
        fields=fields,
        dt=float(dt),
        refl_out=refl_flat,
        refl_due=bool(refl_10cm_due),
        hail_out=(hail_tmp.reshape(nc) if hail_tmp is not None else None),
        hail_in_metres=False,  # sfc['max_hail_diameter_column'] is in millimetres.
        area_1d=area_1d,
        opts=opts,
    )

    # Copy the fields that are not contiguous back.
    for orig, tmp in writable_copies:
        orig[...] = tmp.astype(orig.dtype, copy=False)

    # TEMPO's own value stays with the radar off and where the radar gives none.
    # For a column host.
    if opts["do_radar"] and hail_tmp is not None:
        valid = cp.isfinite(hail_tmp)
        native_hail = sfc.get("max_hail_diameter_column")
        if native_hail is not None and native_hail.shape == (ny, nx):
            cp.copyto(native_hail, hail_tmp.astype(native_hail.dtype, copy=False), where=valid)
            _LAST_HAIL_MM[state] = native_hail.copy()
        else:
            out_h = cp.where(valid, hail_tmp, cp.float32(0.0))
            sfc["max_hail_diameter_column"] = out_h
            _LAST_HAIL_MM[state] = out_h.copy()
    elif "max_hail_diameter_column" in sfc:
        _LAST_HAIL_MM[state] = sfc["max_hail_diameter_column"].copy()

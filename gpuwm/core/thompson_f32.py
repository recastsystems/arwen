"""Opt-in binary32 Thompson (mp_physics=8, classic WRF 4.6.1 generation): ``GPUWM_THOMPSON_F32=1``.

EXPERIMENTAL, off by default.  The classic Thompson unit (kernels/thompson.cu) keeps WRF's
REAL*8 collection and freezing tables and its REAL*8 rate arithmetic: 140 ``const double*``
table parameters and about 6,400 FP64 instructions in its PTX.  Cards whose FP64 runs at
1/64 of FP32 (RTX 5090, RTX PRO 6000, B300 class) pay for each of them.

With the switch on:

* the unit is compiled as a separate virtual unit, ``thompson_f32``, whose source is the
  ordinary unit with every ``double`` made ``float`` and every unsuffixed floating literal
  made a ``float`` literal (the table ABI is binary32), so the ordinary unit, its cache
  entries and its manifest rows are untouched;
* the launch wrapper hands each kernel a binary32 copy of every float64 table it is given
  (made once per table on its card and kept while the table lives); every other argument
  is passed as it is (the state is already binary32).

What it changes: Thompson's rates and its table lookups round to binary32.  It runs the limiter the
same run runs without it: every binary32 unit is rewritten from the source the ordinary route compiles,
so in a fast run at ArWen's doors that is the closed limiter (gpuwm.core.thompson_closed), and with
``GPUWM_THOMPSON_CLOSED=0`` WRF's.  It is refused under strict numerics and ``GPUWM_WRF_EXACT=1``; the
WRF 4.4 generated column route (thompson_column) is not touched.
With the switch off nothing here runs and the forecast is byte-identical.

THE BREAKAGE THIS PREVENTS (3.0.16 cut): the aerosol-aware units were rewritten from the
ordinary files as written, so a run with the switch kept WRF's limiter, which creates water
(gpuwm.core.thompson_closed), where the run without it did not; on one aerosol column test rain number
was 6.2 percent off the default route.  They are now composed from the closed form first
(:func:`_closed_form`).
"""
from __future__ import annotations

import re
import threading
from contextlib import contextmanager

ENV = "GPUWM_THOMPSON_F32"
UNIT = "thompson"
F32_UNIT = "thompson_f32"


#: An unsuffixed decimal floating literal (C/C++): 1.0, .5, 2., 1e-3, 3.5E+04.
_FLOAT_LITERAL = re.compile(
    r"(?<![\w.])((?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+)(?![\w.])")
_DOUBLE = re.compile(r"\bdouble\b")



AEROSOL_F32_UNITS = frozenset((
    "thompson_aerosol_warm_f32",
    "thompson_aerosol_cold_f32",
    "thompson_aerosol_sat_f32",
    "thompson_aerosol_sed_f32",
    "thompson_aerosol_state_f32",
))


def enabled() -> bool:
    """True when ``GPUWM_THOMPSON_F32=1`` (or ``GPUWM_FWD_SPEED_ALL=1`` with it not set to 0).

    Refused under strict numerics, WRF-exact, or while an adjoint launch observer is active.
    """
    from gpuwm.core import regional_speed
    by = regional_speed.requested_by(ENV)
    if by is None:
        return False
    if by == regional_speed.BY_DEFAULT:
        return regional_speed.fast_default_holds(ENV)
    regional_speed.refuse_under_wrf_exact(f"{by}=1")
    from gpuwm import numerics
    if numerics.mode() == "strict":
        raise ValueError(f"{by}=1 is refused under strict numerics (--numerics strict / GPUWM_WRF_EXACT=1)")
    from gpuwm.core import launch_observer
    if launch_observer.OBSERVER is not None:
        # A launch observer is the regional adjoint's tape (and its checks): its Thompson rules
        # are the ordinary unit's, and thompson_f32 has none.
        raise ValueError(f"{by}=1 has no adjoint and is refused while a launch observer is attached; unset it")
    return True


_HEX_FLOAT_LITERAL = re.compile(
    r"(?<![\w.])(0[xX][0-9a-fA-F]+(?:\.[0-9a-fA-F]*)?[pP][+-]?\d+)(?![\w.])"
)


def _literal_to_float(match: re.Match) -> str:
    text = match.group(1)
    value = float(text)
    if value != 0.0 and not (1.1754943508222875e-38 <= abs(value) <= 3.4028234663852886e+38):
        raise ValueError(f"{ENV}: literal {text} has no binary32 normal value")
    return text + "f"


def _literal_to_float_clamped(match: re.Match) -> str:
    """The aerosol units' literals: a subnormal one becomes 0, one beyond binary32 its largest
    value (the aerosol sources hold such guards; the classic unit holds none and refuses one)."""
    text = match.group(1)
    value = float(text)
    if value != 0.0 and abs(value) < 1.1754943508222875e-38:
        return "0.0f"
    if abs(value) > 3.4028234663852886e+38:
        return "-3.4028234e+38f" if value < 0 else "3.4028234e+38f"
    return text + "f"


def _hex_literal_to_float(match: re.Match) -> str:
    return match.group(1) + "f"


def _strip_comments_and_rewrite_f32(source: str) -> str:
    out = []
    i = 0
    n = len(source)
    code_start = 0

    def flush_code(end_idx: int):
        if end_idx <= code_start:
            return
        chunk = source[code_start:end_idx]
        chunk = _DOUBLE.sub("float", chunk)
        chunk = _HEX_FLOAT_LITERAL.sub(_hex_literal_to_float, chunk)
        chunk = _FLOAT_LITERAL.sub(_literal_to_float_clamped, chunk)
        out.append(chunk)

    while i < n:
        ch = source[i]
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            flush_code(i)
            j = source.find("\n", i)
            if j < 0:
                j = n
            out.append(source[i:j])
            i = j
            code_start = i
            continue
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            flush_code(i)
            j = source.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append(source[i:j])
            i = j
            code_start = i
            continue
        if ch in ('"', "'"):
            flush_code(i)
            q = ch
            j = i + 1
            while j < n:
                if source[j] == "\\":
                    j += 2
                    continue
                if source[j] == q:
                    j += 1
                    break
                j += 1
            out.append(source[i:j])
            i = j
            code_start = i
            continue
        i += 1
    flush_code(n)
    return "".join(out)



#: The step of a replayed graph (gpuwm.core.physics_graph): two module words and their setters,
#: prepended to every binary32 unit.  With ``thompson_graph_dt_active`` 0 (every eager call) a
#: kernel takes the ``dt`` it is passed; a graph sets it to 1 as its first node and back to 0 as
#: its last, so a replay reads the step from ``thompson_graph_dt`` instead of the scalar the
#: capture recorded.
_GRAPH_DT_GLOBALS = """
__device__ float thompson_graph_dt = 0.0f;
__device__ int thompson_graph_dt_active = 0;
extern "C" __global__ void thompson_set_graph_dt(float v) { thompson_graph_dt = v; }
extern "C" __global__ void thompson_set_graph_dt_active(int active) { thompson_graph_dt_active = active; }
"""

#: The closed limiter's bound picks on compute capability 12.0 (gpuwm.core.thompson_closed, SPEED) read
#: binary64 bit patterns in inline PTX.  A binary32 unit takes their portable branch (fmax and ==, which
#: they equal on every input): the PTX of a binary64 word does not compile on a binary32 operand.
_SM120_PICKS = re.compile(r"__CUDA_ARCH__\s*==\s*1200")

_KERNEL_HEADER = re.compile(r'(extern\s+"C"\s+__global__[^{]*\{)')
_DT_PARAMETER = re.compile(r"\bfloat\s+dt\b")
_DEFINE = re.compile(r"#define\s+([A-Za-z0-9_]+)\s+((?:[^\n]*\\\n)*[^\n]*)")


def _inject_graph_dt_override(source: str) -> str:
    """Every kernel with a ``float dt`` parameter (spelled out, or inside a parameter macro)
    starts with ``if (thompson_graph_dt_active) dt = thompson_graph_dt;``."""
    dt_macros = {m.group(1) for m in _DEFINE.finditer(source)
                 if _DT_PARAMETER.search(m.group(2))}

    def repl(m):
        header = m.group(1)
        if _DT_PARAMETER.search(header) or any(
                re.search(rf"\b{re.escape(mac)}\b", header) for mac in dt_macros):
            return header + "\n    if (thompson_graph_dt_active) dt = thompson_graph_dt;\n"
        return header
    return _GRAPH_DT_GLOBALS + "\n" + _KERNEL_HEADER.sub(repl, source)


#: Compiles an aerosol-aware unit of another generation (the operational HRRR's WRF 3.9 fork, the hail-aware
#: scheme) with the replayed graph's step words, as every binary32 unit has them.  gpuwm.core.kernels
#: .module_source_int_defines reads it.
#: THE BREAKAGE THIS PREVENTS (3.0.20, the HRRR suite's nest): those kernels took the step as a scalar, so a graph held
#: one step length and the adaptive clock made a new graph at every change.  Each kept about 6 MB; a 3-1 km nest filled a
#: 16 GB card after 3 h 13 min of forecast.
GRAPH_STEP_DEFINE = ("THOMPSON_AA_GRAPH_STEP", 1)

_GRAPH_DT_STATE: dict = {}
_GRAPH_DT_LOCKS: dict = {}
_GRAPH_DT_LAST: dict = {}
_TABLE_LOCK = threading.Lock()


@contextmanager
def graph_step(dt: float, units: tuple[str, ...]):
    """The step words of one microphysics call: written, read and released in turn by the ranks of one card.

    THE BREAKAGE THIS PREVENTS (mp_physics = 28, a card named twice in ``[devices]``): each rank launches on its own
    stream and the words are one per card, so a rank read a step length, and tables, the other had not written yet: up to
    0.63 K and 0.47 g/kg off one card after two steps, with nothing delayed in three of four runs."""
    import cupy as cp
    card, stream = int(cp.cuda.Device().id), cp.cuda.get_current_stream()
    with _TABLE_LOCK:
        lock = _GRAPH_DT_LOCKS.setdefault(card, threading.RLock())
    with lock:
        last = _GRAPH_DT_LAST.get(card)
        if last is not None and last[0] != stream.ptr:
            stream.wait_event(last[1])
        try:
            yield sync_graph_dt(dt, units)
        finally:
            _GRAPH_DT_LAST[card] = (stream.ptr, stream.record())


def _unit_kernel(unit: str, func: str):
    from gpuwm.core import thompson_fast_pow
    if unit == thompson_fast_pow.F32_UNIT:
        return thompson_fast_pow.get_kernel(func, unit)
    if unit in AEROSOL_F32_UNITS:
        # the module the current call launches: the active generation's
        from gpuwm.core.thompson_aerosol_launch import aerosol_kernel
        return aerosol_kernel(unit[:-4], func)
    from gpuwm.core.kernels import get_kernel as _get
    return _get(unit, func)


def classic_unit() -> str:
    """The binary32 unit the classic adapter's launches reach (with GPUWM_THOMPSON_FAST_POW,
    its algebraic-power form)."""
    from gpuwm.core import thompson_fast_pow
    return thompson_fast_pow.F32_UNIT if thompson_fast_pow.enabled() else F32_UNIT


def sync_graph_dt(dt: float, units: tuple[str, ...]):
    """The step in every unit's ``thompson_graph_dt`` and in one device word (returned), written
    on the current stream only when the step changes.  The word is held per card."""
    import cupy as cp
    import numpy as np
    dev_id = int(cp.cuda.Device().id)
    st = _GRAPH_DT_STATE.get(dev_id)
    if st is None:
        from gpuwm.core.kept_on_card import for_the_run
        with for_the_run():
            st = _GRAPH_DT_STATE[dev_id] = {
                "dt_dev": cp.empty((1,), dtype=cp.float32), "last_dt": None, "synced": set()}
    dt_f = float(np.float32(dt))
    if st["last_dt"] != dt_f:
        st["dt_dev"].fill(np.float32(dt_f))
        st["last_dt"] = dt_f
        st["synced"].clear()
    from gpuwm.core.thompson_aerosol_launch import active_hail_aware, active_thompson_version
    generation = (active_thompson_version(), active_hail_aware())
    for unit in units:
        if (unit, generation) not in st["synced"]:
            _unit_kernel(unit, "thompson_set_graph_dt")((1,), (1,), (np.float32(dt_f),))
            st["synced"].add((unit, generation))
    return st["dt_dev"]


def set_graph_dt_active(units: tuple[str, ...], active: int) -> None:
    """``thompson_graph_dt_active`` of every unit (a graph's first and last nodes)."""
    import numpy as np
    for unit in units:
        _unit_kernel(unit, "thompson_set_graph_dt_active")((1,), (1,), (np.int32(active),))


def _closed_form(file_name: str, text: str) -> str:
    """``text`` (the ordinary ``file_name``) as the ordinary route compiles it in this process: with
    Thompson's closed limiter where it holds (gpuwm.core.thompson_closed), under the same test that
    gpuwm.core.kernels._unit_text and _extra_header_text apply to the ordinary units."""
    from gpuwm.core import micro_w30, thompson_closed
    if micro_w30.enabled() or thompson_closed.enabled():
        text = thompson_closed.patched(file_name, text)
    from gpuwm.core.pass_bound import bounded
    return bounded(text)


def _empty_warm(source: str) -> str:
    """All warm rates vanish without drops or frozen mass to melt."""
    marker = "    if (!entry_warm) return;"
    if source.count(marker) != 1:
        raise RuntimeError("Thompson warm source entry changed")
    # Wet-bulb temperature only enters collisions with frozen particles,
    # collection by graupel and the melt terms. Without either mass there
    # is also no rain/snow pair to balance (both rates are zero).
    start = source.index("void thompson_warm_frozen_source_network(")
    formula = "const float wet_bulb = thompson_wet_bulb_temperature("
    pos = source.index(formula, start, source.index("\n}", start))
    source = source[:pos] + source[pos:].replace(formula, """const float wet_bulb =
        qs[idx] == 0.0f && qg[idx] == 0.0f ? 273.15f : thompson_wet_bulb_temperature(""", 1)
    return source.replace(marker, marker + """
    // The melt markers have been cleared. Only take the shortcut with
    // canonical zeros, so the rain and graupel number bounds are no-ops.
    if ((__float_as_uint(qc[idx]) | __float_as_uint(qr[idx]) |
         __float_as_uint(qs[idx]) | __float_as_uint(qg[idx]) |
         __float_as_uint(nr[idx]) | __float_as_uint(graupel_number_per_kg[idx])) == 0u
        && qv[idx] > 0.0f) return;
""")


def _level_masks(block: str, species: str) -> str:
    """Use a bit per level to find the nearest defined velocity above k.

    The 8 x 64 launch has one thread per possible level. Only set bits,
    and read them after the existing barrier for the velocity arrays.
    Reduce the integer substep count and top by column at the last barrier.
    """
    block = block.replace("    __shared__ int column_nstep[8], column_top[8];\n", "")
    block = block.replace(", steps[64][8], tops[64][8];", ";")
    flags = [("defined", "active")]
    if species == "snow":
        flags.append(("rain_defined", "active_rain"))
    for flag, mask in flags:
        start = block.index(f"        if (!{flag}[k][c])")
        end = block.index("\n        }", start)
        barrier = block.rindex("    __syncthreads();", 0, start)
        # Retain the actual velocity loads from this species' loop.
        assignment = block.index("\n", block.index(f"if ({flag}[above][c])", start)) + 1
        loads = block[assignment:block.index("                    break;", assignment, end)]
        block = (block[:barrier] + f"    if ({flag}[k][c]) atomicOr(&{mask}[c], 1ull << k);\n"
                 + block[barrier:start] + f"""        if (!{flag}[k][c]) {{
            const int offset = __ffsll({mask}[c] >> k);
            if (offset) {{
                const int above = k + offset - 1;
""" + loads + "            }" + block[end:])
    # After publishing the mask, no other thread needs the flag.
    block = block.replace('__shared__ int defined[64][8]', 'int defined')
    block = block.replace(', rain_defined[64][8]', ', rain_defined')
    block = block.replace('defined[k][c]', 'defined')
    start = block.index("    steps[k][c] = nstep;")
    end = block.index("    const float onstep =", start)
    return block[:start] + """    if (nstep > 1) atomicMax(&column_nstep[c], nstep);
    if (sediment_top > 0) atomicMax(&column_top[c], sediment_top);
    __syncthreads();
    nstep = column_nstep[c];
    sediment_top = min(column_top[c], nz - 2);
""" + block[end:]


def _empty_fallout(source: str) -> str:
    """Skip the velocity and flux passes only if all eight columns are empty."""
    # The ice kernel retains the existing number even at zero mass. Rain
    # clears its number. Snow and rain may accumulate earlier surface flux.
    updates = {
        "ice": ("qi", "qi[cell] += 0.0f; ni[cell] += 0.0f;",
                "rainncv[column] = snowncv[column] = 0.0f;\n"
                "            snownc[column] += 0.0f;"),
        "rain": ("qr", "qr[cell] = nr[cell] = 0.0f;",
                 "rainncv[column] = accumulate_surface ? rainncv[column] + 0.0f : 0.0f;"),
        "snow": ("qs", "qs[cell] = 0.0f;",
                 "rainncv[column] = accumulate_surface ? rainncv[column] + 0.0f : 0.0f;\n"
                 "            snowncv[column] = accumulate_surface ? snowncv[column] + 0.0f : 0.0f;\n"
                 "            snownc[column] += 0.0f;"),
    }
    for species, (field, write, surface) in updates.items():
        start = source.index(f"void thompson_{species}_sediment_levels_64_with_")
        end = source.index("\n}", start)
        block = _level_masks(source[start:end], species)
        source = source[:start] + block + source[end:]
        rain_mask = ", active_rain[8]" if species == "snow" else ""
        rain_init = " active_rain[c] = 0;" if species == "snow" else ""
        pos = source.index("    __shared__ float mass_flux", start, source.index("\n}", start))
        source = source[:pos] + f"""
    __shared__ unsigned long long active[8]{rain_mask};
    __shared__ int column_nstep[8], column_top[8];
    if (k == 0) {{
        active[c] = 0;{rain_init}
        column_nstep[c] = 1;
        column_top[c] = 0;
    }}
    const bool valid = column < ny * nx && k < nz;
    const size_t cell = (size_t)k * ny * nx + column;
    if (!__syncthreads_or(valid && {field}[cell] != 0.0f)) {{
        if (valid) {{ {write} }}
        if (valid && k == 0) {{
            rainnc[column] += 0.0f;
            {surface}
        }}
        return;
    }}
""" + source[pos:]
    return source


def _moist_entry(source: str) -> str:
    """Add a moist, closed, classic entry without changing the old ABI.

    Prepare produces each level's temperature and removes trace masses.
    Only that same level is read by layer air, graupel number and the
    column presence test. The calling stream clears the column flags
    before launch so a level cannot erase another level's vote.
    """
    start = source.index('extern "C" __global__ void thompson_adapter_prepare(')
    end = source.index("\n}", start)
    prep = source[start:end]
    entry = source.index('extern "C" __global__ void thompson_adapter_entry(')
    body = source[source.index("    graupel_number_per_kg[idx] =", entry):
                  source.index("\n}", entry)]
    prep = prep.replace("thompson_adapter_prepare(", "thompson_start_moist(")
    prep = prep.replace("    , const float* __restrict__ qv\n", """    , const float* __restrict__ qv, const float* __restrict__ pressure,
      float* __restrict__ graupel_number_per_kg, float* __restrict__ layer_air,
      float* __restrict__ saved_vapour
""")
    prep = prep.replace("        micro_columns[idx] = 0.0f;\n", "")
    from gpuwm.core.kernels import module_source
    fall = module_source("thompson_fall")
    layer = fall.index("void thompson_layer_air(")
    store = fall[fall.index("    layer_air[idx] =", layer):fall.index("\n}", layer)]
    air = "    saved_vapour[idx] = qv[idx];\n" + store + "\n"
    combined = (source + "\n#define GPUWM_USE_THETA_M 1\n" + prep + "\n"
                + air + body + "\n}\n#undef GPUWM_USE_THETA_M\n")
    from gpuwm.core.regional_speed import fast_defaults_active
    if not fast_defaults_active():
        return combined
    return combined + _compact_warm(combined) + _adjust_and_fall(combined)


def _compact_warm(source: str) -> str:
    """List exactly the cells that reach the warm network's rate calculation.

    The cold kernel only updates ice number in entry-warm cells, and the warm
    network does not consume ice number. Both masks can therefore be cleared
    at entry. The saved vapour and the original signed-zero test still decide
    which cells are processed. The list is unordered and each cell is local.
    """
    def block(name):
        a = source.index('extern "C" __global__ void ' + name + '(')
        return source[a:source.index("\n}", a) + 2]

    def edit(text, old, new):
        if text.count(old) != 1:
            raise RuntimeError(f"Thompson fast source anchor changed: {old}")
        return text.replace(old, new)

    entry = block("thompson_start_moist")
    entry = edit(entry, "thompson_start_moist(", "thompson_start_list(")
    entry = edit(entry, "float* __restrict__ saved_vapour",
                 "float* __restrict__ saved_vapour, float* __restrict__ snow_melt_marker")
    # th is dead until the final theta conversion. Do not let another
    # lane's ordinary theta store overwrite a compacted index.
    entry = edit(entry, "    th[idx] = theta;", "")
    entry = edit(entry, "    warm_entry[idx] = temp >= 273.15f ? 1.0f : 0.0f;", """
    warm_entry[idx] = 0.0f;
    snow_melt_marker[idx] = 0.0f;""")
    entry = entry[:-2] + r"""
    unsigned live = __activemask();
    bool active = temp >= 273.15f && ((__float_as_uint(qc[idx]) | __float_as_uint(qr[idx]) |
         __float_as_uint(qs[idx]) | __float_as_uint(qg[idx]) | __float_as_uint(nr[idx]) |
         __float_as_uint(graupel_number_per_kg[idx])) != 0u || !(qv[idx] > 0.0f));
    unsigned lanes = __ballot_sync(live, active);
    if (active) {
        int* count = reinterpret_cast<int*>(layer_air + size);
        int* indices = reinterpret_cast<int*>(th);
        int lane = threadIdx.x & 31;
        int leader = __ffs(lanes) - 1;
        int start = 0;
        if (lane == leader) start = atomicAdd(count, __popc(lanes));
        int pos = __shfl_sync(lanes, start, leader) + __popc(lanes & ((1u << lane) - 1u));
        indices[pos] = idx;
    }
}"""
    warm = block("thompson_warm_frozen_source_network")
    warm = edit(warm, "thompson_warm_frozen_source_network(", "thompson_warm_list(")
    warm = edit(warm, "float dt, int size)",
                "float dt, int size, const int* __restrict__ indices, const int* __restrict__ count)")
    # Keep the graph dt override and the entire original process body.
    a = warm.index("    const int idx =")
    b = warm.index("    const float temp0", a)
    warm = warm[:a] + """
    const int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= count[0]) return;
    const int idx = indices[u];
""" + warm[b:]
    return "\n#define GPUWM_USE_THETA_M 1\n" + entry + "\n#undef GPUWM_USE_THETA_M\n" + warm + "\n"


def _adjust_and_fall(source: str) -> str:
    """Reuse the existing saturation, rain and air formulas for a single cell."""
    start = source.index('__device__ __forceinline__ void thompson_rain_evaporation_impl(')
    evap = source[start:source.index("\n}", start) + 2]
    index = "const int idx = blockIdx.x * blockDim.x + threadIdx.x;"
    if evap.count(index) != 1:
        raise RuntimeError("Thompson rain evaporation index changed")
    evap = evap.replace(index, "const int idx = 0;").replace("thompson_rain_evaporation_impl(", "evap_cell(")
    return "\n" + evap + "\n" + _ADJUST_AND_FALL


_ADJUST_AND_FALL = r"""
extern "C" __global__ void thompson_adjust_and_fall(
        float* __restrict__ t, const float* __restrict__ p, float* __restrict__ qv,
        float* __restrict__ qc, float* __restrict__ qr, float* __restrict__ nr, const float* __restrict__ qg,
        float* __restrict__ ref_t, float* __restrict__ frozen, float* __restrict__ rain,
        float* __restrict__ layer, const float* __restrict__ melt, int* __restrict__ rcol,
        int* __restrict__ gcol, int* __restrict__ ccol, float dt, int size, int columns)
{
    if (thompson_graph_dt_active) dt = thompson_graph_dt;
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i>=size) return;
    int col = i%columns;
    float r = qr[i], td = t[i], v = qv[i], c = qc[i], pr = p[i];
    // These two tests precede the overwrite of the entry graupel
    // flag with the reference temperature and any rain evaporation.
    if (r > 1.0e-12f) atomicExch(rcol+col, __float_as_int(1.0f));
    if (ref_t[i] != 0.0f && qg[i] > 1.0e-12f) atomicExch(gcol+col, __float_as_int(1.0f));
    float source, prev, cond, flag;
    thompson_cloud_saturation_adjust_impl(&td, &pr, &v, &c, &source, &prev, &cond, 0, &flag);
    if (flag > 1.0e-12f) atomicExch(ccol+col, __float_as_int(1.0f));
    ref_t[i] = prev;
    // The cloud flag is taken after saturation. The reference
    // density and condensation decision stay local until evaporation.
    float own = layer[i], density = 0.0f;
    if (!(r <= 1.0e-12f)) {
        float number = nr[i], marker = melt[i];
        evap_cell(&r,&number,&td,&pr,&v,&density,nullptr,&marker,&source,&cond,dt,1,true);
        qr[i]=r;
        nr[i]=number;
    }
    if (__float_as_uint(td)!=__float_as_uint(t[i])) t[i]=td;
    if (__float_as_uint(v)!=__float_as_uint(qv[i])) qv[i]=v;
    if (__float_as_uint(c)!=__float_as_uint(qc[i])) qc[i]=c;
    // Same layer density and signed rain marker as thompson_fall_air.
    frozen[i]=own;
    rain[i]=density == 0.0f ? density : (density < 0.0f ? -own : own);
    layer[i] = own * (287.04f * td * (fmaxf(1.0e-10f, v) + 0.622f)) * (1.0f / 0.622f);
}
"""


def launch_adjust_and_fall(state, temperature, ref_t, frozen, rain, interface_scratch,
                           melt, rain_columns, graupel_columns, cloud_columns, dt):
    """Take pre-adjustment column masks before their carriers change roles."""
    import numpy as np
    from gpuwm.core import thompson_fast_pow

    kernel = thompson_fast_pow.get_kernel("thompson_adjust_and_fall", thompson_fast_pow.F32_UNIT)
    for mask in (rain_columns, graupel_columns, cloud_columns):
        mask.fill(0)
    size = state.qv.size
    kernel(((size + 255) // 256,), (256,),
           (temperature, state.p, state.qv, state.qc, state.qr, state.nr, state.qg,
            ref_t, frozen, rain, interface_scratch, melt, rain_columns, graupel_columns,
            cloud_columns, np.float32(dt), np.int32(size), np.int32(rain_columns.size)))
    return interface_scratch[:-1]


def launch_moist_entry(state, th, pii, temperature, dz, entry_graupel,
                       warm_entry, graupelncv, micro_columns, shadow,
                       interface_scratch, *, snow_marker=None):
    """Classic moist-theta fast entry with the original scratch layout."""
    import numpy as np

    from gpuwm.core import constants, thompson_fast_pow
    from gpuwm.core.thompson import _validate_fields

    layer_air = interface_scratch[:-1]
    shape, size = _validate_fields(dict(
        thp=state.thp, th=th, pii=pii, temperature=temperature, dz=dz,
        saved_theta=state.h_diabatic, qc=state.qc, qi=state.qi, ni=state.ni,
        qr=state.qr, nr=state.nr, qs=state.qs, qg=state.qg,
        entry_graupel=entry_graupel, warm_entry=warm_entry,
        pressure=state.p, qv=state.qv, graupel_number_shadow=shadow,
        layer_air=layer_air))
    nz, ny, nx = shape
    interface = (nz + 1, ny, nx)
    if state.php.shape != interface or state.php.dtype != np.float32:
        raise ValueError(f"php must be float32 {interface}")
    if state.thb.shape not in (shape, (nz,)) or state.phb.shape not in (interface, (nz + 1,)):
        raise ValueError("thb and phb must be full or vertical-only")
    for field in (graupelncv, micro_columns):
        if field.shape != (ny, nx) or field.dtype != np.float32:
            raise ValueError(f"Thompson column output must be float32 {(ny, nx)}")
    saved = state.scratch(shape, "mp_theta_m_qv_before")
    extra = ()
    name = "thompson_start_moist"
    if snow_marker is not None:
        # The last interface is outside the layer-air array. Reserve
        # its first word as a counter through the warm call only.
        interface_scratch[-1].reshape(-1)[:1].fill(0)
        name = "thompson_start_list"
        extra = (snow_marker,)
    kernel = thompson_fast_pow.get_kernel(name, thompson_fast_pow.F32_UNIT)
    micro_columns.fill(0)
    kernel(((size + 255) // 256,), (256,),
           (state.thb, state.thp, state.phb, state.php, th, pii, temperature,
            dz, state.h_diabatic, state.qc, state.qi, state.ni, state.qr,
            state.nr, state.qs, state.qg, entry_graupel, warm_entry,
            graupelncv, micro_columns, np.float32(constants.G), np.int32(size),
            np.int32(ny * nx), np.int32(state.thb.ndim == 3),
            np.int32(state.phb.ndim == 3), state.qv, state.p, shadow,
            layer_air, saved, *extra))


def launch_warm_list(state, shadow, melt, snow, temperature, table_owner, dt, th, interfaces):
    """Consume the list before saturation adjustment takes back th."""
    import numpy as np
    from gpuwm.core import thompson_fast_pow
    tables = table_owner.cold_source_tables
    unit = thompson_fast_pow.get_kernel("thompson_warm_list", thompson_fast_pow.F32_UNIT)
    size = state.qv.size
    threads = 128
    _Binary32Launch(unit, classic=True)(
        ((size + threads - 1) // threads,), (threads,),
        (state.qc, state.qr, state.nr, state.qs, state.qg, shadow, melt, snow,
         temperature, state.p, state.qv, tables.rain_cloud_efficiency,
         table_owner.t_Efsw, *tables.rain_snow_tables, *tables.rain_graupel_tables,
         np.float32(dt), np.int32(size), th, interfaces[-1]))


def rewrite_source(source: str) -> str:
    """The binary32 form of the classic Thompson unit's source (tables, rates, literals).

    ``source`` is the unit as the ordinary route composes it (gpuwm.core.kernels.module_source, which
    carries the closed limiter where it holds)."""
    out = _SM120_PICKS.sub("0", source)
    # Classic Bigg freezing uses the same zero-based ice nuclei bin 27
    # in every lookup. Match the single resident slice in _binary32_table.
    if "void thompson_frozen_vapor_cloud_network(" in out:
        marker = "const int nuclei_bin = 27;"
        if out.count(marker) != 7 or out.count("(size_t)45 * (size_t)nuclei_bin") != 7:
            raise RuntimeError("Thompson freezing table addressing changed")
        out = out.replace(marker, "const int nuclei_bin = 0;")
    if "void thompson_ice_sediment_levels_64_with_" in out:
        out = _empty_fallout(out)
    if "void thompson_warm_frozen_source_network(" in out:
        out = _empty_warm(out)
    out = _DOUBLE.sub("float", out)
    out = _FLOAT_LITERAL.sub(_literal_to_float, out)
    out = _inject_graph_dt_override(out)
    return "// GPUWM_THOMPSON_F32=1: binary32 tables, rates and literals\n" + out


def rewrite_aerosol_source(unit_name: str, kernel_dir) -> str:
    """The binary32 form of an aerosol-aware Thompson unit (``mp_physics = 28``; 3.0.12).

    The unit's source and the shared ``thompson_aerosol_common.cuh`` with every ``double``
    made ``float``, floating literals made binary32, the binary64 round-to-nearest words and
    libm calls made their binary32 forms, ``thompson_aa_add/sub/mul/div`` made plain operators
    (so multiply-adds contract, but where :func:`_remainders_rounded` says), and the binary64 software libm header
    replaced by CUDA's binary32 libm.  ``common.cuh`` is prepended unchanged.  The unit and the shared header are first
    composed as the ordinary route composes them (:func:`_closed_form`: the closed limiter where it
    holds) and take the corrections the ordinary route gives them (:func:`gpuwm.core.kernels.fast_fix_text`), so the
    switch changes the rounding and not the limiter.  The ordinary units are untouched.
    """
    from pathlib import Path
    kdir = Path(kernel_dir)
    common = (kdir / "common.cuh").read_text(encoding="utf-8")
    aa_common = _closed_form("thompson_aerosol_common.cuh",
                             (kdir / "thompson_aerosol_common.cuh").read_text(encoding="utf-8"))
    unit_src = _closed_form(f"{unit_name}.cu", (kdir / f"{unit_name}.cu").read_text(encoding="utf-8"))
    fast_libm_shim = """
// GPUWM_THOMPSON_F32=1: CUDA's binary32 libm in place of the software binary64 words
#define gfk_exp expf
#define gfk_log logf
#define gfk_pow powf
#define gfk_d2f_rn(x) ((float)(x))
#define glibc_exp expf
#define glibc_log logf
#define glibc_pow powf
__device__ __forceinline__ float thompson_aa_d2f(float y) { return y; }
__device__ __forceinline__ float thompson_aa_expf(float x) { return expf(x); }
__device__ __forceinline__ float thompson_aa_logf(float x) { return logf(x); }
__device__ __forceinline__ float thompson_aa_powf(float x, float y) { return powf(x, y); }
__device__ __forceinline__ float thompson_aa_log10f(float x) { return log10f(x); }
__device__ __forceinline__ float thompson_aa_exp(float x) { return expf(x); }
__device__ __forceinline__ float thompson_aa_log(float x) { return logf(x); }
__device__ __forceinline__ float thompson_aa_pow(float x, float y) { return powf(x, y); }
__device__ __forceinline__ float thompson_aa_log10(float x) { return log10f(x); }
__device__ __forceinline__ float thompson_aa_hypot(float x, float y) { return hypotf(x, y); }
__device__ __forceinline__ float thompson_aa_log1p(float x) { return log1pf(x); }
__device__ __forceinline__ float thompson_aa_atan2(float y, float x) { return atan2f(y, x); }
"""
    if unit_name == "thompson_aerosol_sat":
        unit_src = unit_src.replace("thompson_aa_bound_rain_number", "thompson_aa_sat_bound_rain_number")
    body = _strip_comments_and_rewrite_f32(aa_common + "\n" + unit_src)
    for pat, repl in [
        (r"\b__dmul_rn\s*\(", "__fmul_rn("),
        (r"\b__dadd_rn\s*\(", "__fadd_rn("),
        (r"\b__dsub_rn\s*\(", "__fsub_rn("),
        (r"\b__ddiv_rn\s*\(", "__fdiv_rn("),
        (r"\b__dsqrt_rn\s*\(", "__fsqrt_rn("),
        (r"\b__double2float_rn\s*\(", "(float)("),
        (r"\b__fma_rn\s*\(", "__fmaf_rn("),
        (r"\bfabs\s*\(", "fabsf("),
        (r"\bfmax\s*\(", "fmaxf("),
        (r"\bfmin\s*\(", "fminf("),
        (r"\bsqrt\s*\(", "sqrtf("),
        (r"\bexp\s*\(", "expf("),
        (r"\blog\s*\(", "logf("),
        (r"\blog10\s*\(", "log10f("),
        (r"\bpow\s*\(", "powf("),
        (r"\bhypot\s*\(", "hypotf("),
        (r"\batan2\s*\(", "atan2f("),
        (r"\bsin\s*\(", "sinf("),
        (r"\bcos\s*\(", "cosf("),
        (r"\bfloor\s*\(", "floorf("),
        (r"\bceil\s*\(", "ceilf("),
        (r"\brint\s*\(", "rintf("),
    ]:
        body = re.sub(pat, repl, body)
    # thompson_aa_add/sub/mul/div as plain operators (multiply-adds may contract)
    body = body.replace("return __fadd_rn(a, b);", "return a + b;")
    body = body.replace("return __fsub_rn(a, b);", "return a - b;")
    body = body.replace("return __fmul_rn(a, b);", "return a * b;")
    body = body.replace("return __fdiv_rn(a, b);", "return a / b;")
    body = _remainders_rounded(unit_name, body)
    body = _inject_graph_dt_override(body)
    from gpuwm.core.kernels import fast_fix_text
    return common + "\n" + fast_libm_shim + "\n" + fast_fix_text(unit_name) + body


#: Where WRF's rounding of a product decides whether a species a step has used up is wholly gone: by unit, the kernel,
#: the products kept rounded in it, and how many there are.
_REMAINDERS = {
    "thompson_aerosol_sed": ("thompson_aa_final_phase_cleanup", r"thompson_aa_mul\(", 23),            # :3943-3973
    "thompson_aerosol_state": ("thompson_aa_terminal_rain_ice", r"thompson_aa_mul\((?=\w+ten\[)", 4),   # :4023-4053
}


def _remainders_rounded(unit_name: str, body: str) -> str:
    """``body`` with the products of :data:`_REMAINDERS` rounded on their own, as WRF rounds them.

    THE BREAKAGE THIS PREVENTS (21 Dec 2026): all cloud below -38 C freezes at the end of a step, and what is left of it
    is the rounding of ``qc + qcten*DT`` after ``qcten - xrc*odt``.  Compiled into fused multiply-adds, cloud of 1e-12 to
    1e-10 kg/kg was left in 36 of 100 frozen cells at an 18 s step, and the next step froze it again with its droplets.
    WRF's column leaves it in 6 of 100, and so do these products now.  The working
    cloud is applied with the same rounding (gpuwm.core.microphysics_aerosol._MP28_AXPY_SRC)."""
    if unit_name not in _REMAINDERS:
        return body
    kernel, product, expected = _REMAINDERS[unit_name]
    start = body.index(f"void {kernel}(")
    end = body.index('extern "C"', start)
    text, count = re.subn(product, "__fmul_rn(", body[start:end])
    if count != expected:
        raise ValueError(f"{kernel} has {count} of these products, {expected} expected: kernels/{unit_name}.cu moved")
    return body[:start] + text + body[end:]


_AEROSOL_MODULES: dict = {}


def aerosol_module(module: str):
    """The binary32 form of the aerosol-aware unit ``module`` (``<module>_f32``) on the current
    card, composed by :func:`rewrite_aerosol_source` and compiled here, outside the shared kernel
    loader (whose bytes the strict word proofs pin), with the ordinary unit's options."""
    import cupy as cp
    key = (module, int(cp.cuda.Device().id))
    compiled = _AEROSOL_MODULES.get(key)
    if compiled is None:
        with _ROUTER_LOCK:
            compiled = _AEROSOL_MODULES.get(key)
            if compiled is None:
                from gpuwm.core.kernels import MODULE_KEY_ROOT, _KDIR, module_options
                source = rewrite_aerosol_source(module, _KDIR)
                options = tuple(module_options(module))
                manifest_key = f"{MODULE_KEY_ROOT}:{module}_f32"
                from gpuwm.kernel_compile_notice import observe_module_compile
                with observe_module_compile(manifest_key):
                    compiled = cp.RawModule(code=source, options=options)
                    compiled.compile()
                from gpuwm.certify.kernel_manifest import record_module
                record_module(manifest_key, source=source, options=options, module=compiled)
                _AEROSOL_MODULES[key] = compiled
    return compiled


def aerosol_get_kernel(module: str, func: str):
    return _Binary32Launch(aerosol_module(module).get_function(func))


# --- launches ---------------------------------------------------------------------------------

_F32_TABLES: dict = {}


def _binary32_table(array, *, classic=False):
    """A binary32 copy of a float64 device table, made once per (card, address, shape) and kept."""
    import cupy as cp
    from gpuwm.core.build_spill import shared_allocator
    # Only classic mp=8 has a fixed nuclei bin. Aerosol-aware Thompson
    # reads the full fourth axis, even when it shares the same FP64 owner.
    single_bin = classic and array.shape in ((37, 37, 45, 55), (37, 100, 45, 55))
    key = (int(array.device.id), int(array.data.ptr), array.shape, array.strides, single_bin)
    stream = cp.cuda.get_current_stream()
    entry = _F32_TABLES.get(key)
    if entry is None or entry[0] is not array:
        with _TABLE_LOCK:
            entry = _F32_TABLES.get(key)
            if entry is None or entry[0] is not array:
                order = "F" if array.flags.f_contiguous and not array.flags.c_contiguous else "C"
                with cp.cuda.using_allocator(shared_allocator()):
                    values = array[..., 27] if single_bin else array
                    copy = cp.array(values, dtype=cp.float32, order=order)
                # The streams that may read the copy: its writer, and each other once it has waited for the write.
                entry = _F32_TABLES[key] = (array, copy, stream.record(), {stream.ptr})
    if stream.ptr not in entry[3]:
        stream.wait_event(entry[2])
        entry[3].add(stream.ptr)
    return entry[1]


def release_tables() -> None:
    _F32_TABLES.clear()


class _Binary32Launch:
    """Call a ``thompson_f32`` kernel with every float64 device table replaced by its binary32 copy."""

    __slots__ = ("_kernel", "_classic")

    def __init__(self, kernel, *, classic=False):
        self._classic = classic
        self._kernel = kernel

    def __call__(self, grid, block, args, *rest, **kwargs):
        import cupy as cp
        import numpy as np
        converted = []
        for value in args:
            if isinstance(value, cp.ndarray) and value.dtype == np.float64:
                value = _binary32_table(value, classic=self._classic)
            elif isinstance(value, (np.float64, float)) and not isinstance(value, bool):
                value = np.float32(value)
            converted.append(value)
        return self._kernel(grid, block, tuple(converted), *rest, **kwargs)

    def __getattr__(self, name):
        return getattr(self._kernel, name)


def get_kernel(func: str):
    from gpuwm.core.kernels import get_kernel as _get
    return _Binary32Launch(_get(F32_UNIT, func), classic=True)


_ROUTER_LOCK = threading.Lock()


def route_launches() -> None:
    """Give the classic adapter's launches the units the switches name (binary32, algebraic powers); thompson.py's bytes stay.

    Every caller of a launch in ``gpuwm.core.thompson`` calls this first.  THE BREAKAGE THIS PREVENTS: the start's cloud
    sizes are launched before the first microphysics, so the first forecast of a process took them from the ordinary unit
    and every later one from the binary32 unit; the two parted in the last bits from the first radiation on.
    """
    from gpuwm.core import thompson_fast_pow
    if enabled() or thompson_fast_pow.enabled():
        install_launch_router()


def install_launch_router() -> None:
    """Route the classic adapter's ``get_kernel("thompson", ...)`` to the binary32 unit while the switch is on.

    Installed once per process, the first time an enabled run reaches Thompson; it reads the switch
    on every launch, so with the switch off it hands out the ordinary kernels.  thompson.py's bytes
    stay as frozen (tests/test_mp8_frozen.py pins them).  The two moist-theta adapter tiers
    (``thompson_adapter_prepare``/``finish`` with GPUWM_USE_THETA_M) are loaded through
    ``get_kernel_int_defines`` and keep the ordinary unit.
    """
    from gpuwm.core import thompson as _thompson
    with _ROUTER_LOCK:
        if getattr(_thompson.get_kernel, "_thompson_f32_router", False):
            return
        ordinary = _thompson.get_kernel

        def router(name, func, *rest):
            if name == UNIT and not rest:
                from gpuwm.core import thompson_fast_pow
                fast_pow = thompson_fast_pow.enabled()
                if enabled():
                    if fast_pow:
                        # Both switches: the binary32 unit of the algebraic-power source.
                        return _Binary32Launch(thompson_fast_pow.get_kernel(
                            func, thompson_fast_pow.F32_UNIT), classic=True)
                    return get_kernel(func)
                if fast_pow:
                    return thompson_fast_pow.get_kernel(func)
            return ordinary(name, func, *rest)

        router._thompson_f32_router = True
        router._ordinary = ordinary
        _thompson.get_kernel = router

"""Generated column units deeper than 64 levels.

The generated Thompson column (``thompson_column``, the WRF 4.4 generation),
UDM (mp_physics 27) and RCON (mp_physics 29) keep every column array of
their one-thread-per-column driver in the thread's local frame, sized by a
compiled capacity of 64 levels.  The driver reserves the local frame for the
card's whole resident-thread capacity, so a deeper frame does not fit a
card: at 128 levels it is 26 GB (Thompson column), 20 GB (UDM) or 34 GB
(RCON) on a 170-SM card, and 8 to 14 GB on a 70-SM card with 16 GB.

Above 64 levels the same unit is compiled with its column arrays moved to
a device workspace: each ``T name[<CAP expression>];`` declaration of the
unit and its generated header becomes a :data:`LANE` object at a byte offset
fixed when the source is composed.  The 32 threads of a warp lie next to each
other in it, as the driver lays the frame, so a level is one memory line for
the warp (gpuwm.core.column_lanes does the same for the WSM family).  The
device functions that take such arrays take the object in the pointer's place.
No statement, expression or order changes, only where the words live, so a
column gives the same words through the workspace route as through the
frame (tests/test_deep_columns_gpu.py).  The launcher runs the columns in
chunks so the workspace stays near :data:`WORKSPACE_BUDGET_BYTES`, and the
preparation gate prices it (gpuwm.core.preflight).

At 64 levels or fewer nothing here runs: every unit compiles its shipped
string.
"""
from __future__ import annotations

import re
from functools import lru_cache

#: The unit -> its capacity define.
UNITS = {
    "thompson_column": "THOMPSON_COLUMN_KMAX",
    "udm": "UDM_COLUMN_KMAX",
    "rcon": "RCON_COLUMN_KMAX",
}

#: The device functions of each unit that are handed column arrays.
_TAKES_COLUMNS = {
    "thompson_column": ("tc_any", "mp_thompson", "calc_effectrad", "calc_refl10cm"),
    "udm": ("tc_any", "udm2d", "slope_rain", "slope_graupel", "slope_hail", "slope_cloud", "slope_snow",
            "semi_lagrangian", "cldf_diag", "adjust_number_concent", "find_cloud_top", "udm_mp_reflectivity",
            "udm_mp_effective_radius"),
    "rcon": ("tc_any", "mp_rcon", "calc_effectrad", "calc_refl10cm"),
}

#: The object a moved array becomes, and the address of an element of one.
LANE = """\
// GPUWM_COLUMN_WORKSPACE: column arrays in a device workspace, the 32
// threads of a warp side by side (gpuwm.core.column_workspace).
__shared__ char* gpuwm_cws_shared;
#define GPUWM_CWS_STRIDE {stride}ull
template <class T> struct GpuwmLane {{
    T* p;
    __device__ __forceinline__ T& operator[](long long k) const {{ return p[k * 32]; }}
    __device__ __forceinline__ GpuwmLane operator+(long long k) const {{ return GpuwmLane{{p + k * 32}}; }}
}};
template <class T> __device__ __forceinline__ GpuwmLane<T> gpuwm_cws(unsigned long long offset)
{{
    const unsigned int thread = blockIdx.x * blockDim.x + threadIdx.x;
    return GpuwmLane<T>{{(T*)(gpuwm_cws_shared + (unsigned long long)(thread >> 5) * 32ull * GPUWM_CWS_STRIDE
                            + 32ull * offset) + (thread & 31u)}};
}}
template <class T> __device__ __forceinline__ GpuwmLane<T> gpuwm_at(GpuwmLane<T> a, long long k) {{ return a + k; }}
template <class T> __device__ __forceinline__ T* gpuwm_at(T* a, long long k) {{ return a + k; }}
"""

#: The capacities that stay in the frame.
FRAME_CAPACITIES = (64,)

#: The integer define that asks for the workspace route.
WORKSPACE_DEFINE = "GPUWM_COLUMN_WORKSPACE"

#: Deepest column the workspace route compiles (the dynamical core's own
#: ceiling, gpuwm.core.acoustic.MAX_ACOUSTIC_LEVELS).
MAX_LEVELS = 1024

#: Deep capacities round nz up to this many levels, so a sweep over nz
#: does not compile a module per level.
DEEP_STEP = 32

#: Columns per launch are chosen so one chunk's workspace stays near this, as in gpuwm.core.column_lanes, whose
#: workspace it shares.  90,000 wet columns on an RTX 5070 Ti, 80 levels: UDM 1,973 ms a call at 1 GiB and 1,925 at 2,
#: RCON 890 and 982.
WORKSPACE_BUDGET_BYTES = 1 << 30

_SIZES = {"float": 4, "double": 8, "int": 4, "bool": 1}
_ALIGN = 8

_DECLARATION = re.compile(
    r"(?m)^(?P<indent>[ \t]*)(?P<type>float|double|int|bool)[ \t]+"
    r"(?P<items>[A-Za-z_]\w*[ \t]*\[[^\]\n]*\][ \t]*"
    r"(?:,[ \t]*[A-Za-z_]\w*[ \t]*\[[^\]\n]*\][ \t]*)*);")
_ITEM = re.compile(r"([A-Za-z_]\w*)[ \t]*\[([^\]\n]*)\]")


def capacity(nz: int) -> int:
    """The compiled capacity a column of ``nz`` levels takes."""
    nz = int(nz)
    if nz < 1:
        raise ValueError(f"nz must be positive, got {nz}")
    for tier in FRAME_CAPACITIES:
        if nz <= tier:
            return tier
    if nz > MAX_LEVELS:
        raise ValueError(
            f"generated column units hold at most {MAX_LEVELS} levels on the "
            f"workspace route, got nz={nz}: the dynamical core's implicit "
            "solve stops there")
    return -(-nz // DEEP_STEP) * DEEP_STEP


def uses_workspace(nz: int) -> bool:
    return capacity(nz) > FRAME_CAPACITIES[-1]


def unit_defines(unit: str, nz: int) -> tuple[tuple[str, int], ...]:
    """The integer defines the unit compiles with for ``nz`` levels."""
    cap = capacity(nz)
    defines = ((UNITS[unit], cap),)
    return defines + ((WORKSPACE_DEFINE, 1),) if cap > FRAME_CAPACITIES[-1] else defines


def _elements(expression: str, macro: str, cap: int) -> int:
    text = expression.replace(macro, str(int(cap)))
    if not re.fullmatch(r"[0-9+*\-() \t]+", text):
        raise ValueError(f"column array bound {expression!r} is not an integer expression")
    value = int(eval(text, {"__builtins__": {}}, {}))  # digits and + - * ( ) only
    if value < 1:
        raise ValueError(f"column array bound {expression!r} is not positive")
    return value


def to_workspace(text: str, unit: str, cap: int) -> tuple[str, int]:
    """``text`` (the unit's header and body) with its capacity-sized arrays
    moved to the workspace; returns ``(source, bytes per column)``."""
    from gpuwm.core.column_lanes import _close, _take_lanes
    macro = UNITS[unit]
    offset = 0
    moved = 0
    for function in _TAKES_COLUMNS[unit]:
        text = _take_lanes(text, function)

    def declaration(match):
        nonlocal offset, moved
        kind = match.group("type")
        size = _SIZES[kind]
        kept, pointers = [], []
        for name, bound in _ITEM.findall(match.group("items")):
            if macro not in bound:
                kept.append(f"{name}[{bound}]")
                continue
            offset = -(-offset // _ALIGN) * _ALIGN
            pointers.append(f"GpuwmLane<{kind}> {name} = gpuwm_cws<{kind}>({offset}ull);")
            offset += size * _elements(bound, macro, cap)
            moved += 1
        if not pointers:
            return match.group(0)
        out = " ".join(pointers)
        if kept:
            out = f"{kind} {', '.join(kept)}; " + out
        return match.group("indent") + out

    body = _DECLARATION.sub(declaration, text)
    left = [line for line in body.splitlines()
            if macro in line and "#define" not in line and "#ifndef" not in line]
    if left:
        raise ValueError(f"{unit}: capacity-sized storage the workspace route "
                         f"cannot move: {left[:3]}")
    if not moved:
        raise ValueError(f"{unit}: no capacity-sized column array found")
    stride = -(-offset // 16) * 16

    # ``(&name[expression])`` handed to a function is the column from there on.
    pieces, last = [], 0
    for match in re.finditer(r"\(&(\w+)\[", body):
        if match.start() < last:
            raise ValueError(f"{unit}: an address inside an address: {match.group(0)}")
        end = _close(body, match.end(), "[", "]")
        if body[end] == ")":
            pieces += [body[last:match.start()], f"gpuwm_at({match.group(1)},", body[match.end():end - 1], ")"]
            last = end + 1
    body = "".join(pieces) + body[last:]

    pieces, last, entries = [], 0, 0
    for match in re.finditer(r'extern "C" __global__ void \w+\(', body):
        depth, k = 1, match.end()
        while depth:
            depth += {"(": 1, ")": -1}.get(body[k], 0)
            k += 1
        brace = body.index("{", k)
        pieces += [body[last:k - 1], ", char* gpuwm_cws_param, int gpuwm_col0)",
                   body[k:brace + 1],
                   "\n    if(threadIdx.x==0)gpuwm_cws_shared=gpuwm_cws_param;__syncthreads();"]
        last = brace + 1
        entries += 1
    pieces.append(body[last:])
    body = "".join(pieces)
    if entries != 1:
        raise ValueError(f"{unit}: expected one entry kernel, found {entries}")
    kernel_at = body.index('extern "C" __global__')
    index = re.compile(r"blockIdx\.x\s*\*\s*blockDim\.x\s*\+\s*threadIdx\.x")
    tail, count = index.subn("gpuwm_col0+blockIdx.x*blockDim.x+threadIdx.x",
                             body[kernel_at:], count=1)
    if count != 1:
        raise ValueError(f"{unit}: entry kernel has no one-thread-per-column index")
    body = body[:kernel_at] + tail
    return LANE.format(stride=stride) + body, stride


@lru_cache(maxsize=None)
def stride_bytes(unit: str, cap: int) -> int:
    """Workspace bytes one column of ``unit`` takes at capacity ``cap``."""
    from gpuwm.core.kernels import _KDIR, _extra_header_text, _unit_text
    text = _extra_header_text(unit, _KDIR) + _unit_text(unit, _KDIR)
    return to_workspace(text, unit, cap)[1]


def chunk_columns(unit: str, nz: int, columns: int, budget: int | None = None) -> int:
    """Columns per launch on the workspace route (a multiple of 32), as the plan prices it or in ``budget`` bytes."""
    per = stride_bytes(unit, capacity(nz))
    chunk = max(32, ((budget or WORKSPACE_BUDGET_BYTES) // per) // 32 * 32)
    return min(chunk, -(-int(columns) // 32) * 32)


def workspace_bytes(unit: str, nz: int, columns: int) -> int:
    """Device bytes the workspace route allocates for one launch, or zero."""
    if not uses_workspace(nz):
        return 0
    return chunk_columns(unit, nz, columns) * stride_bytes(unit, capacity(nz))


def launch(kernel, unit: str, nz: int, columns: int, args, *, block: int = 32):
    """Launch ``kernel`` over ``columns`` columns on the workspace route."""
    import numpy as np
    from gpuwm.core.column_lanes import take
    chunk, workspace = take(lambda budget: chunk_columns(unit, nz, columns, budget), stride_bytes(unit, capacity(nz)))
    for first in range(0, int(columns), chunk):
        count = min(chunk, int(columns) - first)
        kernel(((count + block - 1) // block,), (block,),
               tuple(args) + (workspace, np.int32(first)))


__all__ = [
    "DEEP_STEP", "FRAME_CAPACITIES", "LANE", "MAX_LEVELS", "UNITS", "WORKSPACE_BUDGET_BYTES",
    "WORKSPACE_DEFINE", "capacity", "chunk_columns", "launch", "stride_bytes",
    "to_workspace", "unit_defines", "uses_workspace", "workspace_bytes",
]

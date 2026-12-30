"""Columns deeper than a unit's own per-thread arrays.

The units below run one thread per column and keep every column array in the
thread's local frame, at a compiled depth: 80 levels for the WSM and WDM
microphysics, 128 for BouLac, MYJ, MYJURB and QNSE, :data:`LIN_FRAME_LEVELS` for Lin.  WRF has no such number:
its columns are automatic arrays of the domain's own depth.  A deeper frame
would hold them, but the driver reserves the frame for every thread the card
can keep resident, whatever the domain's size: about 3 GiB for WDM6 at 200
levels on a 16 GB card.

Above the shipped depth the same text is compiled with its column arrays in a
device workspace instead.  ``T name[KMAX];`` becomes a :data:`LANE` object at
an offset fixed when the source is composed; the 32 threads of a warp lie next
to each other in it, as the driver lays the frame, so a level is one memory
line for the warp.  The device functions that take such arrays take the object
in the pointer's place.  No statement, expression or order changes.  The
launcher walks the domain in chunks of columns so the workspace stays inside
:data:`WORKSPACE_BUDGET_BYTES`, and gpuwm.core.preflight prices it.

At or below the shipped depth nothing here runs: every unit compiles the text
it compiled before.
"""
from __future__ import annotations

import re
from functools import lru_cache

#: Up to this many levels Lin keeps its 73 arrays in the frame, and its radar reflectivity the 13 of its own. A deeper
#: column runs from the workspace.
LIN_FRAME_LEVELS = 128

#: unit -> (its depth define, the deepest frame it ships).
UNITS = {
    "wsm3": ("WSM3_KMAX", 80),
    "wsm5": ("WSM5_KMAX", 80),
    "wsm7": ("WSM7_KMAX", 80),
    "wdm5": ("WDM5_KMAX", 80),
    "wdm6": ("WDM6_KMAX", 80),
    "wdm7": ("WDM6_KMAX", 80),
    "boulac": ("BOULAC_KMAX", 128),
    "myjpbl": ("MYJ_KMAX", 128),
    "myjurb": ("MYJ_KMAX", 128),
    "qnsepbl": ("QNSE_KMAX", 128),
    "lin": ("LIN_KMAX", LIN_FRAME_LEVELS),
    "lin_refl": ("REFL_KMAX", LIN_FRAME_LEVELS),
}

#: The device functions of each unit that are handed column arrays.
_TAKES_COLUMNS = {
    "wsm3": ("wsm3_nislfv",),
    "wsm5": ("wsm5_nislfv",),
    "wsm7": ("wsm7_nislfv",),
    "wdm5": ("wdm5_sediment_snow", "wdm_plm_arrival", "wdm_plm_remap", "wdm_sediment_ice"),
    "wdm6": ("wdm6_rain_substep", "wdm6_plm_arrival", "wdm6_plm_remap",
             "wdm6_sediment_snow_graupel", "wdm6_sediment_ice"),
    "wdm7": ("wdm6_plm_arrival", "wdm6_plm_remap", "wdm6_sediment_snow_graupel", "wdm6_sediment_ice",
             "wdm7_sediment_hail"),
    "boulac": ("bl_invert",),
    "myjpbl": (),
    "myjurb": (),
    "qnsepbl": ("mf_bl89_ml", "mf_bl89_tables", "mf_tridiag_explicit", "mf_entr_detr"),
    "lin": ("lin_satadj", "lin_clphy1d"),
    "lin_refl": (),
}

#: Entries that do not run one thread per column; the deep text leaves them out.
_NOT_COLUMNS = {"wsm7": ("wsm7_remap_probe",),
                # the entries of the text it shares with the other schemes, which their own units run
                "lin_refl": ("refl10cm_morrison_column", "refl10cm_thompson_column", "refl10cm_kessler_cell",
                             "refl10cm_wsm6_column")}

#: Deep depths are rounded up to this many levels, so nests of several depths
#: share a module.
DEEP_STEP = 32

#: One chunk's workspace stays inside this. Every plan is priced with it.
WORKSPACE_BUDGET_BYTES = 1 << 30

#: What a workspace may grow to where a whole run's admission left the room (:func:`plan_room`). 90,000 columns of 300
#: levels cost Lin 102 ms a call in 12 launches and 51 ms in 4 (RTX 5080). The words do not depend on it.
WORKSPACE_MOST_BYTES = 3 << 30

#: Left free beside it, as the wide call of the older RRTMG leaves it.
ROOM_MARGIN_BYTES = 1 << 30

#: Columns a chunk is a multiple of (the widest launch block of the units).
_BLOCK = 128

#: Local frame left to a unit whose arrays are in the workspace: spills and
#: fixed scratch.  A ceiling over the driver's readings
#: (tests/test_column_lanes_gpu.py reads them back).
FRAME_BYTES = 512

_SIZES = {"float": 4, "real": 4, "double": 8, "int": 4, "bool": 1, "unsigned char": 1}
_ALIGN = 8

_DECLARATION = re.compile(
    r"(?m)^(?P<indent>[ \t]*)(?P<type>float|real|double|int|bool|unsigned char)[ \t]+"
    r"(?P<items>[A-Za-z_]\w*[ \t]*\[[^\]\n]*\][ \t]*"
    r"(?:,[ \t]*[A-Za-z_]\w*[ \t]*\[[^\]\n]*\][ \t]*)*);")
_ITEM = re.compile(r"([A-Za-z_]\w*)[ \t]*\[([^\]\n]*)\]")
_ENTRY = re.compile(r'extern "C" __global__ void (\w+)\(')
_INDEX = re.compile(r"blockIdx\.x\s*\*\s*blockDim\.x\s*\+\s*threadIdx\.x")
#: Local names for one of several columns (``float* var = comp ? vk : uk;``).
_ALIAS = re.compile(r"(?m)^([ \t]*)(?:float|real)\s*\*\s*(var|q|out|zdelt|zhl) = ")

#: The object a moved array becomes.
LANE = """\
__shared__ char* gpuwm_lane_base;
#define GPUWM_LANE_BYTES {stride}ull
template <class T> struct GpuwmLane {{
    T* p;
    __device__ __forceinline__ T& operator[](long long k) const {{ return p[k * 32]; }}
    __device__ __forceinline__ bool operator!=(decltype(nullptr)) const {{ return p != nullptr; }}
    __device__ __forceinline__ explicit operator bool() const {{ return p != nullptr; }}
}};
template <class T> __device__ __forceinline__ GpuwmLane<T> gpuwm_lane(unsigned long long offset)
{{
    const unsigned int thread = blockIdx.x * blockDim.x + threadIdx.x;
    return GpuwmLane<T>{{(T*)(gpuwm_lane_base + (unsigned long long)(thread >> 5) * 32ull * GPUWM_LANE_BYTES
                            + 32ull * offset) + (thread & 31u)}};
}}
"""


def macro(unit: str) -> str:
    """The unit's depth define."""
    return UNITS[unit][0]


def shipped(unit: str) -> int:
    """The deepest column the unit's own frame holds."""
    return UNITS[unit][1]


def deep(unit: str, nz: int) -> bool:
    """Whether a column of ``nz`` levels runs from the workspace."""
    return int(nz) > shipped(unit)


def capacity(unit: str, nz: int) -> int:
    """The compiled depth a deep column of ``nz`` levels takes."""
    return max(shipped(unit), -(-int(nz) // DEEP_STEP) * DEEP_STEP)


def defines(unit: str, nz: int) -> tuple[tuple[str, int], ...]:
    """The depth define a deep column compiles with; none for the others."""
    return ((macro(unit), capacity(unit, nz)),) if deep(unit, nz) else ()


def composed_depth(unit: str, given) -> int:
    """The deep depth asked for by a unit's defines, or zero."""
    if unit not in UNITS:
        return 0
    depth = int(dict(given).get(macro(unit), 0))
    return depth if deep(unit, depth) else 0


def _close(text: str, start: int, opening: str, closing: str) -> int:
    """Index after the bracket that closes the one before ``start``."""
    depth, k = 1, start
    while depth:
        depth += {opening: 1, closing: -1}.get(text[k], 0)
        k += 1
    return k


def _elements(bound: str, names, depth: int) -> int:
    text = re.sub(r"\b(?:%s)\b" % "|".join(names), str(int(depth)), bound)
    if not re.fullmatch(r"[0-9+*\-() \t]+", text):
        raise ValueError(f"column array bound {bound!r} is not an integer expression")
    return int(eval(text, {"__builtins__": {}}, {}))  # digits and + - * ( ) only


def _take_lanes(text: str, function: str) -> str:
    """``function`` with a deduced type in place of each pointer parameter."""
    head = re.compile(r"(?m)^(?:template\s*<(?P<given>[^>]*)>\s*)?(?P<lead>(?:static\s+|inline\s+)*"
                      r"__device__[^;{}()]*?\b" + function + r"\s*\()")
    found = list(head.finditer(text))
    if len(found) != 1:
        raise ValueError(f"expected one device function {function}, found {len(found)}")
    match = found[0]
    end = _close(text, match.end(), "(", ")") - 1
    types: list[str] = []

    def parameter(pointer):
        types.append(f"GpuwmP{len(types)}")
        return f"{types[-1]} {pointer.group(1)}"

    rewritten = re.sub(r"(?:const\s+)?\b(?:float|real|double|bool)\s*\*\s*(?:__restrict__\s+)?(\w+)",
                       parameter, text[match.end():end])
    if not types:
        raise ValueError(f"{function} takes no pointer")
    names = [match.group("given")] if match.group("given") else []
    names += [f"class {name}" for name in types]
    return (text[:match.start()] + f"template <{', '.join(names)}>\n" + match.group("lead")
            + rewritten + text[end:])


def to_lanes(text: str, unit: str, depth: int) -> tuple[str, int]:
    """``text`` with its column arrays in the workspace: ``(source, bytes per column)``."""
    for entry in _NOT_COLUMNS.get(unit, ()):
        start = text.index(f'extern "C" __global__ void {entry}(')
        body = text.index("{", _close(text, text.index("(", start) + 1, "(", ")"))
        text = text[:start] + text[_close(text, body + 1, "{", "}"):]
    for function in _TAKES_COLUMNS[unit]:
        text = _take_lanes(text, function)
    text = _ALIAS.sub(r"\1auto \2 = ", text)
    text = re.sub(r"(,\s*)nullptr\b", r"\1GpuwmLane<float>{nullptr}", text)

    names = (macro(unit), "KMAX")
    named = re.compile(r"\b(?:%s)\b" % "|".join(names))
    entries = [(m.start(), _close(text, text.index("{", _close(text, m.end(), "(", ")")) + 1, "{", "}"))
               for m in _ENTRY.finditer(text)]
    if not entries:
        raise ValueError(f"{unit}: no column entry")

    def scope(at: int) -> int:
        return next((i for i, (a, b) in enumerate(entries) if a <= at < b), -1)

    # The device functions' arrays come first; each entry's follow them, and
    # the entries share that room because one launch runs one of them.
    ends = {-1: 0}
    for where in range(-1, len(entries)):
        offset = ends[-1]
        for match in _DECLARATION.finditer(text):
            if scope(match.start()) == where:
                for _, bound in _ITEM.findall(match.group("items")):
                    if named.search(bound):
                        offset = (-(-offset // _ALIGN) * _ALIGN
                                  + _SIZES[match.group("type")] * _elements(bound, names, depth))
        ends[where] = offset
    stride = -(-max(ends.values()) // _ALIGN) * _ALIGN
    if not stride:
        raise ValueError(f"{unit}: no column array found")
    at = {where: ends[-1] for where in range(len(entries))}
    at[-1] = 0

    def declaration(match):
        where, kind, out = scope(match.start()), match.group("type"), []
        kept = []
        for name, bound in _ITEM.findall(match.group("items")):
            if not named.search(bound):
                kept.append(f"{name}[{bound}]")
                continue
            offset = -(-at[where] // _ALIGN) * _ALIGN
            out.append(f"const GpuwmLane<{kind}> {name} = gpuwm_lane<{kind}>({offset}ull);")
            at[where] = offset + _SIZES[kind] * _elements(bound, names, depth)
        if not out:
            return match.group(0)
        if kept:
            out.insert(0, f"{kind} {', '.join(kept)};")
        return match.group("indent") + " ".join(out)

    text = _DECLARATION.sub(declaration, text)
    left = re.search(r"\w+[ \t]*\[[^\]\n]*\b(?:%s)\b[^\]\n]*\]" % "|".join(names),
                     re.sub(r"//[^\n]*", "", text))
    if left:
        raise ValueError(f"{unit}: a column array the workspace cannot take: {left.group(0)}")

    pieces, last = [], 0
    for match in _ENTRY.finditer(text):
        close = _close(text, match.end(), "(", ")") - 1
        brace = text.index("{", close)
        body = _close(text, brace + 1, "{", "}")
        inside, count = _INDEX.subn("gpuwm_col0 + blockIdx.x * blockDim.x + threadIdx.x",
                                    text[brace + 1:body])
        if count != 1:
            raise ValueError(f"{unit}: {match.group(1)} is not one thread a column")
        pieces += [text[last:close], ", char* gpuwm_lane_param, int gpuwm_col0", text[close:brace + 1],
                   "\n    if (threadIdx.x == 0) gpuwm_lane_base = gpuwm_lane_param;\n    __syncthreads();",
                   inside]
        last = body
    text = "".join(pieces) + text[last:]
    return LANE.format(stride=stride) + text, stride


@lru_cache(maxsize=None)
def _stride(unit: str, depth: int) -> int:
    from gpuwm.core.kernels import _KDIR, _extra_header_text, _unit_text
    text = _extra_header_text(unit, _KDIR) + "\n" + _unit_text(unit, _KDIR)
    return to_lanes(text, unit, depth)[1]


def stride_bytes(unit: str, nz: int) -> int:
    """Workspace bytes one deep column of ``nz`` levels takes."""
    return _stride(unit, capacity(unit, nz))


def chunk_columns(unit: str, nz: int, columns: int, budget: int | None = None) -> int:
    """Columns a launch takes at a time, in the workspace every plan prices or in ``budget`` bytes."""
    room = max(1, (budget or WORKSPACE_BUDGET_BYTES) // stride_bytes(unit, nz) // _BLOCK)
    return min(room, -(-int(columns) // _BLOCK)) * _BLOCK


def workspace_bytes(unit: str, nz: int, columns: int) -> int:
    """Device bytes one launch's workspace takes: zero up to the shipped depth."""
    if not deep(unit, nz):
        return 0
    return chunk_columns(unit, nz, columns) * stride_bytes(unit, nz)


#: (device, thread, stream) -> the workspace its launches take in turn.
_HELD: dict = {}


def held_workspace(nbytes: int):
    """At least ``nbytes`` for one deep unit's launch, kept from call to call.

    Breakage this prevents: given back to the pool after each call, 2 GiB were broken by the next small array, and the
    next window's call needed 2 GiB more beside them (UDM at 80 levels in four tiles, priced 9,181 MiB, ran out of 9,216).
    """
    import threading
    import cupy as cp
    from gpuwm.core.device_cache import capture_scratch, keep_capture_scratch
    key, kept = capture_scratch("deep_columns", int(nbytes), "u1")
    if key is not None:         # a captured launch keeps this address
        return kept if kept is not None else keep_capture_scratch(key, cp.empty(int(nbytes), dtype=cp.uint8))
    key = (int(cp.cuda.runtime.getDevice()), threading.get_ident(), int(cp.cuda.get_current_stream().ptr))
    if key not in _HELD or _HELD[key].nbytes < nbytes:
        if _HELD.pop(key, None) is not None:
            cp.get_default_memory_pool().free_all_blocks()
        _HELD[key] = cp.empty(int(nbytes), dtype=cp.uint8)
    return _HELD[key]


#: Bytes one workspace may take beyond the priced ones, and the (device, thread, stream) that took them.
_ROOM = {"bytes": 0, "need": 0, "taker": None}


def plan_room(left_bytes: int, need_bytes: int = 0) -> None:
    """What the admission of a whole run of ``need_bytes`` left free of the card; 0 for every other run.

    Read once, at the admission: a workspace that grew into whatever is free when it is asked for would take what the
    run's own radiation or its next nest was priced to have.
    """
    most = WORKSPACE_MOST_BYTES - WORKSPACE_BUDGET_BYTES
    _ROOM.update(bytes=max(0, min(most, int(left_bytes) - ROOM_MARGIN_BYTES)), need=int(need_bytes), taker=None)


def _beyond_the_plan(nbytes: int, priced: int):
    """The kept workspace at ``nbytes``, not the ``priced`` bytes of the plan; None where only those may be had."""
    if not _ROOM["bytes"]:
        return None
    import threading
    import cupy as cp
    from gpuwm.core.card_memory import free_and_total
    from gpuwm.core.device_cache import stream_capturing
    if stream_capturing():      # a captured launch keeps a workspace of its own beside this one
        return None
    key = (int(cp.cuda.runtime.getDevice()), threading.get_ident(), int(cp.cuda.get_current_stream().ptr))
    if _ROOM["taker"] not in (None, key):
        return None
    kept = _HELD.get(key)
    if kept is not None and kept.nbytes >= nbytes:
        return kept
    free = free_and_total()[0] + cp.get_default_memory_pool().free_bytes() + (0 if kept is None else kept.nbytes)
    try:
        if free < nbytes + ROOM_MARGIN_BYTES:       # another program took it since
            raise MemoryError
        del kept
        workspace = held_workspace(nbytes)
    except MemoryError:                             # CuPy's OutOfMemoryError is one
        plan_room(0)
        return None
    _ROOM["taker"] = key
    print(f"deep columns: {nbytes / 2 ** 30:.2f} GiB of card memory for their arrays, not the "
          f"{priced / 2 ** 30:.2f} the plan prices, for fewer launches a step. The run needs up to "
          f"{(_ROOM['need'] + nbytes - priced) / 2 ** 30:.2f} GiB of the card; some radiation schemes take more while it is free",
          flush=True)
    return workspace


def take(columns_in, stride: int):
    """``(columns a launch takes, its workspace)``: ``columns_in(budget)`` columns of ``stride`` bytes each."""
    chunk = columns_in(WORKSPACE_BUDGET_BYTES)
    more = columns_in(WORKSPACE_BUDGET_BYTES + _ROOM["bytes"])
    if more > chunk:
        workspace = _beyond_the_plan(more * stride, chunk * stride)
        if workspace is not None:
            return more, workspace
    return chunk, held_workspace(chunk * stride)


def release_workspaces() -> None:
    """Give the kept workspaces back, once nothing runs in them."""
    if _HELD:
        import cupy as cp
        cp.cuda.Device().synchronize()
        _HELD.clear()


def launch(kernel, unit: str, nz: int, columns: int, args, *, block: int) -> None:
    """Run ``kernel`` over ``columns`` columns, ``block`` threads a block."""
    columns = int(columns)
    if not deep(unit, nz):
        kernel(((columns + block - 1) // block,), (block,), tuple(args))
        return
    import numpy as np
    chunk, workspace = take(lambda budget: chunk_columns(unit, nz, columns, budget), stride_bytes(unit, nz))
    for first in range(0, columns, chunk):
        count = min(chunk, columns - first)
        kernel(((count + block - 1) // block,), (block,), tuple(args) + (workspace, np.int32(first)))


__all__ = ["DEEP_STEP", "FRAME_BYTES", "LANE", "UNITS", "WORKSPACE_BUDGET_BYTES", "WORKSPACE_MOST_BYTES", "capacity",
           "chunk_columns", "composed_depth", "deep", "defines", "held_workspace", "launch", "macro", "plan_room", "release_workspaces",
           "shipped",
           "stride_bytes", "take", "to_lanes", "workspace_bytes"]

"""The lateral-boundary kernels of the 3.0.12 nest and relaxation speed-ups, composed beside ``lbc_state``.

One unit, ``lbc_nest``: the ordinary ``lbc_state`` unit's source, then

- ``state_specified_relaxation_one_pass``: ``state_specified_relaxation`` rewritten
  (:func:`one_pass_source`) to form the held relaxation and apply it in one pass, writing what a
  held call into a zeroed buffer followed by an apply call writes (the specified rows
  ``specified + 0``, the relaxed frame ``tend + held``);
- ``kernels/lbc_nest.cu``: the resident FORCE's parent ring coupling and the inflow seeding's
  one-launch increment.

It is composed and compiled HERE, not in ``kernels/lbc_state.cu`` or the shared kernel loader: the
WRF 4.7.1 small-step oracle and the frozen-module pins seal those bytes, and these kernels run only
outside strict numerics (the callers keep the ordinary forms there).  It compiles through the loader's
direct NVRTC helper with the options the ordinary unit's RawModule route ends with
(``-std=c++17 -ftz=true``), as ``gpuwm.core.dycore_fast``'s composed units do, so the shared helpers
and the rewritten kernel's arithmetic compile as the ordinary unit's.
"""
from __future__ import annotations

import threading
from pathlib import Path

from gpuwm.core.settled import by_card

UNIT = "lbc_nest"
#: Effective compile options of the composed unit (see the module docstring).
OPTIONS = ("-std=c++17", "-ftz=true")

_KDIR = Path(__file__).resolve().parent / "kernels"
_MODULES = {}
_LOCK = threading.Lock()

_KERNEL_HEAD = 'extern "C" __global__\nvoid state_specified_relaxation('
_ONE_PASS_EDITS = (
    # The held call starts from the zeroed buffer; here from zero.
    ("    real result = field_tend[idx];\n",
     "    real result = 0.0f;\n"),
    # Specified rows: the apply call writes specified + held, the held word being +0.
    ("        result = clear_specified ? 0.0f : specified;\n",
     "        field_tend[idx] = __fadd_rn(specified, 0.0f);\n        return;\n"),
    # Every other frame cell: the apply call writes tend + held.
    ("    if (add_held) result = __fadd_rn(result, held[idx]);\n    field_tend[idx] = result;\n",
     "    field_tend[idx] = __fadd_rn(field_tend[idx], result);\n"),
)


def one_pass_source(lbc_state_source: str) -> str:
    """``state_specified_relaxation_one_pass``: the ordinary kernel with the three edits above.

    Same parameters (``held``, ``clear_specified`` and ``add_held`` are not read).  Raises when an
    anchor moved, so a changed ordinary kernel cannot leave a stale one-pass form.
    """
    start = lbc_state_source.index(_KERNEL_HEAD)
    brace = lbc_state_source.index("{", start)
    depth, i = 0, brace
    while True:
        ch = lbc_state_source[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        i += 1
    kernel = lbc_state_source[start:i + 1]
    for anchor, replacement in _ONE_PASS_EDITS:
        if kernel.count(anchor) != 1:
            raise RuntimeError(
                f"state_specified_relaxation moved: expected one {anchor.strip()!r}, "
                f"found {kernel.count(anchor)}")
        kernel = kernel.replace(anchor, replacement)
    kernel = kernel.replace("void state_specified_relaxation(",
                            "void state_specified_relaxation_one_pass(", 1)
    return ("\n// The one-pass held relaxation (gpuwm/core/lbc_nest_units.py:one_pass_source).\n"
            + kernel + "\n")


_STRIP_BODY = r"""
// Each block covers 32 points along the edge and eight distances.
// Group zero owns distances 0..6. Each subsequent group overlaps the
// previous two rows, using its local rows 0 and 7 as read-only halos.
// The first group alone writes its local row 0 (always specified).
{
    __shared__ real diff[8][34];
    int k = blockIdx.z;
    int side = blockIdx.y & 3;
    int group = blockIdx.y >> 2;
    bool row = side < 2;
    bool high = side & 1;
    bool owned = (relax_sides & (1 << side)) != 0;
    int along = row ? nx : ny;
    int across = row ? ny : nx;
    int base = 32 * blockIdx.x;
    if (base >= along) return;
    int lane = threadIdx.x;
    int x = row ? (lane & 31) : (lane >> 3);
    int local = row ? (lane >> 5) : (lane & 7);
    int d = group * 6 + local;
    const real* vals = row ? (high ? north : south) : (high ? east : west);
    const real* rates = row ? (high ? north_t : south_t) : (high ? east_t : west_t);

    // The first and last thread along a strip also load a halo.
    for (int offset = 0; offset <= 1; ++offset) {
        if (!owned || d > relax_zone || (offset && x != 0 && x != 31)) break;
        int p = x + 1 + (offset ? (x == 0 ? -1 : 1) : 0);
        int q = min(max(base + p - 1, 0), along - 1);
        int r = high ? across - 1 - d : d;
        int j = row ? r : q, i = row ? q : r;
        size_t b = row ? ((size_t)k * width + d) * nx + i
                       : ((size_t)k * ny + j) * width + d;
        diff[local][p] = lbc_value(vals, rates, b, dtbc)
                   - coupled_current(kind, k, j, i, mub2d, mup, u, v, w, thp, thb, php,
                                     scalar, c1h, c2h, c1f, c2f, msft, msfu, msfv,
                                     has_msf, thb_3d, ny, nx);
    }
    __syncthreads();
    if (local == 7 || (group && local == 0)) return;
    int q = base + x;
    int trim = row ? d : d + 1;  // south and north own corners
    // The outer specified ring still belongs to all four sides. For
    // the relaxed rows an actual domain edge reaches all the way to a
    // perpendicular seam's specified row. Where neither side is active
    // use the original corner rule to add the zero held tendency once.
    int lo = trim, hi = trim;
    if (d >= spec_zone) {
        int adjacent = row ? (relax_sides >> 2) : relax_sides;
        if (owned) {
            if (!(adjacent & 1)) lo = spec_zone;
            if (!(adjacent & 2)) hi = spec_zone;
        } else {
            if (adjacent & 1) lo = relax_zone;
            if (adjacent & 2) hi = relax_zone;
        }
    }
    if (d >= relax_zone || q < lo || q >= along - hi) return;
    int r = high ? across - 1 - d : d;
    int j = row ? r : q, i = row ? q : r;
    size_t idx = I3(k, j, i, ny, nx);
    if (d < spec_zone) {
        size_t b = row ? ((size_t)k * width + d) * nx + i
                       : ((size_t)k * ny + j) * width + d;
        field_tend[idx] = __fadd_rn(rates[b], 0.0f);
        return;
    }
    if (!owned) {
        real zero = divide_msf ? __fdiv_rn(0.0f, msft[(size_t)j * nx + i]) : 0.0f;
        field_tend[idx] = __fadd_rn(field_tend[idx], zero);
        return;
    }
    real f0 = diff[local][x+1];
    real sum = diff[local][x] + diff[local][x+2] + diff[local-1][x+1] + diff[local+1][x+1];
    real result = 0.0f;
    result += fcx[d] * f0 - gcx[d] * (sum - 4.0f * f0);
    if (divide_msf) result = __fdiv_rn(result, msft[(size_t)j * nx + i]);
    field_tend[idx] = __fadd_rn(field_tend[idx], result);
}

"""


def _strip_source(base: str) -> str:
    start = base.index(_KERNEL_HEAD)
    head = base[start:base.index("{", start)]
    return head.replace("void state_specified_relaxation(", "void relax_dry_strip(") + _STRIP_BODY


def unit_source() -> str:
    """The exact source of the composed unit."""
    from gpuwm.core.kernels import module_source
    base = module_source("lbc_state")
    return (base + one_pass_source(base) + "\n"
            + (_KDIR / "lbc_nest.cu").read_text(encoding="utf-8"))


@by_card(rests_on=lambda: (id(_MODULES),))
def get_kernel(func: str, *, rk_stage=False):
    """``func`` from the composed unit, compiled once per card."""
    import cupy as cp
    from gpuwm import numerics
    # Keyed on the numerics mode too: the compile hook drops no-contraction
    # options in fast mode, so a module is one mode's.
    key = (int(cp.cuda.Device().id), numerics.mode())
    module = _MODULES.get(key)
    if module is None:
        with _LOCK:
            module = _MODULES.get(key)
            if module is None:
                from gpuwm.core.kernels import _load_module_preserving_subnormals
                module = _load_module_preserving_subnormals(UNIT, unit_source(), OPTIONS)
                _MODULES[key] = module
    from gpuwm.core import launch_observer
    ordinary = module.get_function(func)
    if (func == "state_specified_relaxation_one_pass"
            and launch_observer.OBSERVER is None and numerics.mode() == "fast"):
        from gpuwm.core import arwen_plus
        if arwen_plus.on("ARWEN_PLUS_ACOUSTIC"):
            return _strip_launch(_strip_kernel(key), ordinary, rk_stage=rk_stage)
    return launch_observer.observed(ordinary, f"gpuwm.core.lbc_nest_units:{UNIT}", func)


def _strip_kernel(key):
    """Use a separate module, keeping the ordinary kernel and tape source unchanged."""
    key = (*key, "strip")
    mod = _MODULES.get(key)
    if mod is None:
        with _LOCK:
            mod = _MODULES.get(key)
            if mod is None:
                from gpuwm.core.kernels import _load_module_preserving_subnormals, module_source
                base = module_source("lbc_state")
                text = base[:base.index(_KERNEL_HEAD)] + _strip_source(base)
                mod = _load_module_preserving_subnormals(UNIT + "_strip", text, OPTIONS)
                _MODULES[key] = mod
    return mod.get_function("relax_dry_strip")


def _strip_launch(strip, ordinary, *, rk_stage=False):
    """Only the joined RK tail opts into multiple strips across the frame."""
    def choose(grid, block, words):
        """The kernel, grid and block for a launch whose last fifteen arguments are ``words``."""
        width, spec, relax, apply = map(int, words[-15:-11])
        nz, ny, nx = map(int, words[-5:-2])
        groups = max(1, (relax + 4) // 6)
        if (apply and 1 <= spec <= relax and (groups == 1 or rk_stage)
                and width > relax and min(nx, ny) > 2 * relax
                and nz <= 65535 and 4 * groups <= 65535):
            return strip, ((max(nx, ny) + 31) // 32, 4 * groups, nz), (256,)
        return ordinary, grid, block

    def launch(grid, block, args):
        kernel, grid, block = choose(grid, block, args)
        kernel(grid, block, args)

    launch.choose = choose
    return launch

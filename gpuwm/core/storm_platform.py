"""Compiler evidence for storm operators and child memory accounting.

Rows are ordered by preference. A word comparison never grants a memory
discount. A price-only entry never enables an operator.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
import sys


# Each word comparison is independent. The ordered UV, W and scalar
# stresses share one comparison and must fall back together.
TRANSPORT = "LES_ROUTES"
DIFF6 = "LES_DIFF6_PACK"
RADAR = "NSSL_STORM"
MIXING = "ORDERED_MIXING"
STORM = frozenset({TRANSPORT, DIFF6, RADAR, MIXING})
# Other operators have separate evidence, even on the same generation.
ALL_PARTS = STORM | {"LES_MIXING", "LES_NSSL_80", "SHINHONG"}

# W stress arithmetic selects a source variant without granting approval.
W_PAIRED = "W_PAIRED"
W_SPLIT = "W_SPLIT"
# The horizontal mixing of scalars with one set of metrics (arwen_plus_mixing) writes this compiler's own choice of
# joined multiply-adds out by hand. Elsewhere the ordinary launch stays, without a notice: its words are the same.
SCALAR_METRICS = "SCALAR_METRICS"
# The wide form of the sixth-order filter (les_diff6._WIDE_CUDA): wind, theta and turbulence energy in one launch, the
# scalars with all reads of a pack first, both with or without the slope taper. Here its words were compared with those of
# the ordinary launches. Elsewhere those stay, also without a notice, and the packed scalars keep their form without a taper.
FILTER_ROWS = "FILTER_ROWS"
# Where the passes for heat, turbulence energy and moisture by themselves are slower than the ordinary ones, a large-eddy
# nest takes them only joined (les_mixing.mix_all).
MARCH_ONLY = "march_only"

# The fallout of columns above 128 levels (nssl2_fast) was compared here alone.
NSSL_ABOVE_128 = "nssl_above_128"

# One line per compiler. Only members of ALL_PARTS grant approval.
# Lowercase terms require independent allocation or stack measurements.
AUDITED_PLATFORMS = {
    ("120", "13.4.92"): ALL_PARTS | {SCALAR_METRICS, FILTER_ROWS, NSSL_ABOVE_128, "child_views", "nssl_64",
                         "child_pool", "les_pool", "whole_nssl", "rte_levels"},
    # The large-eddy mixing of this compiler equals itself whole, in windows, in slabs and after a restart, and differs from
    # the ordinary steps by rounding.
    ("120", "12.9.86"): STORM | {"LES_MIXING", W_SPLIT, FILTER_ROWS, "nssl_64"},
    ("120", "13.2.86"): STORM | {W_PAIRED, "nssl_64"},
    ("120", "13.3.33"): {"child_views"},
    # On sm_89 the fast steps equal one another: a whole nest, its windows, its slabs and a restart.
    # They differ from the ordinary steps by rounding. Turbulence energy differs most where turbulence sets in:
    # rounding decides whether a column starts a few steps earlier.
    # windows_decide: a whole nest takes the storm radar only where its windows take it too.
    ("89", "13.4.92"): {TRANSPORT, DIFF6, RADAR, MIXING, "LES_MIXING", "LES_NSSL_80", SCALAR_METRICS, FILTER_ROWS, "nssl_64",
                        "rte_levels", "windows_decide"},
    ("89", "13.2.86"): {"nssl_64", "rte_levels"},
    ("89", "13.0.88"): {"nssl_64", "rte_levels"},
    ("89", "12.9.86"): {TRANSPORT, DIFF6, RADAR, MIXING, "LES_MIXING", SCALAR_METRICS, FILTER_ROWS, "nssl_64", "rte_levels",
                        "windows_decide"},
    ("89", "13.2.51"): {"legacy_shin"},
    # sm_86, read on an RTX 3090: a severe nest, a large-eddy nest and one of 1 km equal themselves whole, in windows and
    # after a restart. march_only: the scalars of a large-eddy nest take the joined step, or the ordinary ones.
    ("86", "13.4.92"): {TRANSPORT, DIFF6, RADAR, MIXING, "LES_MIXING", SCALAR_METRICS, "windows_decide", MARCH_ONLY},
    ("86", "12.9.86"): {TRANSPORT, DIFF6, RADAR, MIXING, "LES_MIXING", SCALAR_METRICS, "windows_decide", MARCH_ONLY},
}

_LABELS = {
    TRANSPORT: "LES transport", DIFF6: "the sixth-order scalar filter",
    RADAR: "NSSL storm radar", MIXING: "ordered mixing",
    "LES_MIXING": "LES stresses", "LES_NSSL_80": "deep NSSL fallout",
    "SHINHONG": "the boundary-layer column sweep",
}


def checked(platform, part):
    """A missing or incomplete fingerprint cannot establish a match."""
    return (isinstance(platform, tuple) and len(platform) == 2
            and isinstance(platform[0], str) and isinstance(platform[1], str)
            and part in AUDITED_PLATFORMS.get(platform, ()))


# A review can enter the run scope again to size windows or start the
# solver. Keep its one notice, and reset on all exits including failures.
_run = ContextVar("storm_platform_notice", default=None)


@contextmanager
def run_scope(cupy_build, *, quiet=False):
    if _run.get() is not None:
        yield
        return
    token = _run.set({"sent": quiet, "build": cupy_build})
    try:
        yield
    finally:
        _run.reset(token)


def needs_notice():
    run = _run.get()
    return run is not None and not run["sent"]


@lru_cache(maxsize=128)
def _explain_mismatch(sm, installed, part, major, candidates):
    label = {"120": "RTX 50", "89": "RTX 40", "86": "RTX 30"}.get(sm)
    device = f"{label} (sm_{sm})" if label else f"sm_{sm}"
    text = (f"Some fast parts are off. NVRTC {installed} has not passed "
            f"the checks for {_LABELS[part]} on {device}. ")
    if not candidates:
        return text + "No checked compiler is available for this part on this generation."
    if major is None:
        return text + "Check which CUDA version your CuPy build supports before changing NVRTC."
    for version in candidates:
        if version.partition(".")[0] == str(major):
            package = "nvidia-cuda-nvrtc" if major >= 13 else f"nvidia-cuda-nvrtc-cu{major}"
            return text + f"To enable it, run python -m pip install {package}=={version}"
    family = candidates[0].partition(".")[0]
    return (text + f"No checked build fits CuPy for CUDA {major}. "
            f"The checked configuration needs cupy-cuda{family}x in a compatible environment.")


def _notice(platform, part):
    run = _run.get()
    if not needs_notice() or not isinstance(platform, tuple) or len(platform) != 2:
        return
    sm, installed = platform
    if not all(isinstance(item, str) and item and item != "unavailable" for item in platform):
        return
    run["sent"] = True
    candidates = tuple(sorted((version for (arch, version), parts in AUDITED_PLATFORMS.items()
                               if sm == arch and part in parts),
                              key=lambda version: [int(x) for x in version.split(".")], reverse=True))
    try:
        major, _ = run["build"]()
    except Exception:
        # A broken distribution record must not stop the forecast.
        major = None
    print(_explain_mismatch(sm, installed, part, major, candidates),
          file=sys.stderr, flush=True)


def filter_rows_off(device) -> str:
    """Why the sixth-order filter of wind, theta and turbulence energy keeps its ordinary launches on this card; "" when it
    takes the one launch, or when nothing is known about the card."""
    said = wide_filter_uncompared(device)
    return said and f"ordinary launches, the same result a little slower: {said}"


def wide_filter_uncompared(device) -> str:
    """Where the wide form of the sixth-order filter was not compared, or "" where it was or the card is unknown."""
    platform = getattr(device, "compile_platform", None)
    if checked(platform, FILTER_ROWS) or not isinstance(platform, tuple) or len(platform) != 2:
        return ""
    sm, installed = platform
    card = {"120": "RTX 50", "89": "RTX 40", "86": "RTX 30"}.get(sm, f"sm_{sm}")
    known = [version for (arch, version), parts in AUDITED_PLATFORMS.items() if arch == sm and FILTER_ROWS in parts]
    if known:
        return f"the faster form was not compared with NVRTC {installed} on {card}, only with {' and '.join(known)}"
    return f"the faster form was not compared on {card}"


def audited_device(device, part=None):
    """Check a named operator last. An inventory query alone stays silent."""
    if device is None or device.backend != "cuda":
        return False
    platform = device.compile_platform
    if part is None:
        return any(checked(platform, name) for name in ALL_PARTS)
    if part not in ALL_PARTS:
        return False
    if checked(platform, part):
        return True
    _notice(platform, part)
    return False

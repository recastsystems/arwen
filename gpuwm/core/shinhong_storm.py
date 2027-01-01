"""WRF 4.8 Shin-Hong columns in a few passes, or with shared tridiagonal sweeps.

The column of :data:`ONE_PASS` reads each input level once, keeps the neighbours in registers and stores nothing that the next
level does not need.  It writes the words of the separate loops.  ``GPUWM_SHINHONG_ONE_PASS=0`` takes the shared sweeps,
``GPUWM_STORM_SHINHONG=0`` neither.
"""
import os
from pathlib import Path

from gpuwm.core.device_cache import cuda_cache


#: Fewest and most levels whose columns were compared, word for word, with the separate sweeps (the unit's own bound is 128).
LEVELS = (20, 128)
ONE_PASS = "shinhong480_one_pass"


def eligible(nz, flags, topo, resident_slab=None):
    """Only the nonlocal column without SCU or dissipation; its storage, resident or its own, does not matter to it."""
    if (not LEVELS[0] <= nz <= LEVELS[1] or flags != 1 or topo is not None
            or os.environ.get("GPUWM_STORM_SHINHONG") == "0"):
        return False
    from gpuwm.core import ad_seams, launch_observer, regional_speed
    from gpuwm.core.preflight import live_device_local_memory_profile
    if (not regional_speed.fast_defaults_active() or regional_speed._mode_now() != "fast"
            or regional_speed.wrf_exact_requested() or regional_speed._adjoint_attached()
            or ad_seams.HANDLER is not None or launch_observer.OBSERVER is not None):
        return False
    from gpuwm.core.storm_platform import audited_device
    return audited_device(live_device_local_memory_profile(), "SHINHONG")


def one_pass_wanted(uoce=None):
    """Whether an eligible column runs in a few passes: the text has no ocean currents."""
    return uoce is None and os.environ.get("GPUWM_SHINHONG_ONE_PASS") != "0"


def one_pass_source(generation="wrf_480"):
    """The ordinary unit, whose helpers it needs, and the column in a few passes behind it."""
    from gpuwm.core import kernels
    text = (Path(__file__).with_name("kernels") / "shinhong_480_one_pass.cu").read_text(encoding="utf-8")
    return (kernels.module_source("shinhong_480") + f"\n#define SHINHONG_481 {int(generation == 'wrf_481')}\n" + text)


def source(generation="wrf_480"):
    """Keep the ordinary translation unit intact for every other call."""
    from gpuwm.core import kernels, regional_speed
    src = kernels.module_source("shinhong_480")
    path = Path(__file__).with_name("kernels") / "fast" / "shinhong_480.cu.diff"
    sections = regional_speed.parse_fast_diff(path.read_text(encoding="utf-8"))
    if not sections:
        raise RuntimeError("Missing Shin-Hong sweep sections")
    for n, (old, new) in enumerate(sections, 1):
        if src.count(old) != 1:
            raise RuntimeError(f"Shin-Hong sweep section {n} no longer matches the column")
        src = src.replace(old, new, 1)
    if generation == "wrf_481":
        from gpuwm.core.shinhong_generations import shinhong481_source
        return shinhong481_source(src)
    return src


@cuda_cache(maxsize=None)
def kernel(generation="wrf_480"):
    from gpuwm.core import kernels
    module = kernels.compile_noftz_module("shinhong_480", source(generation),
                                         "gpuwm.core.shinhong_storm:column"
                                         + ("[SHINHONG_WRF=481]" if generation == "wrf_481" else ""))
    return module.get_function("shinhong480_column")


@cuda_cache(maxsize=None)
def one_pass_kernel(generation="wrf_480"):
    from gpuwm.core import kernels
    module = kernels.compile_noftz_module("shinhong_480", one_pass_source(generation),
                                         "gpuwm.core.shinhong_storm:one_pass"
                                         + ("[SHINHONG_WRF=481]" if generation == "wrf_481" else ""))
    return module.get_function(ONE_PASS)

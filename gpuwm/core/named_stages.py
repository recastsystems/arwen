"""The kernels of the four added stages of a named suite, compiled ahead of the forecast (gpuwm.kernel_prewarm)."""
from __future__ import annotations

from gpuwm.named_suite import MODULE_SWITCHES


def warm(device_id: int, *stages: str) -> None:
    """Compile what ``stages`` (every stage without a name) launches, by the loaders the forecast uses.

    THE BREAKAGE THIS PREVENTS (31 Dec 2026): the units had no loader here, the child that compiles ahead looked for a
    source file named after them and ended, and the forecast compiled every kernel of the suite inside its first step.
    """
    from gpuwm.core import land_flux, rad_shade, wet_hail, winter_pbl

    for stage in stages or MODULE_SWITCHES:
        if stage == "wet_hail":
            engine = wet_hail._get_engine()
            engine._get_bridge_kernels(device_id)
            engine._get_jit_kernels(device_id)
        elif stage == "winter_pbl":
            winter_pbl._get_engine()._get_jit(device_id)
        elif stage == "land_flux":
            land_flux._get_engine()._get_jit(device_id)
        elif stage == "rad_shade":
            rad_shade._get_rad_kernel("rad_shade_hybrid_couple_sw_kernel")
        else:
            raise ValueError(f"no stage of a named suite: {stage!r}")

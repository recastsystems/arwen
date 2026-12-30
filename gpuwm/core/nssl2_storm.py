"""Resident MP18 storm physics using the default radar and concentration slab."""
from __future__ import annotations

import os

from gpuwm.core import nssl2_fast


def eligible(state, cfg, mode):
    """Check the resident radar path at setup and again with the warm MP18 hooks."""
    from gpuwm import fp32
    from gpuwm.core import ad_seams, launch_observer, regional_speed
    from gpuwm.core.nssl2_contract import two_moment_hail_density
    from gpuwm.core.storm_platform import audited_device, checked
    from gpuwm.core.preflight import live_device_local_memory_profile
    if not two_moment_hail_density(mode):
        return False
    if mode.predicted_ccn:
        if cfg.nz != 49 or cfg.bl_pbl_physics != 11 or cfg.sf_surface_physics != 2:
            return False
    else:
        # The outer preparation gate checks the default shape and warm
        # bound hooks. Only the fixed-background form may omit out_qnn.
        if (cfg.nssl_ccn_on != 0 or not 49 <= cfg.nz <= 128
                or cfg.bl_pbl_physics not in (0, 5) or cfg.sf_surface_physics != 3
                or not nssl2_fast.diagnostic_ccn_enabled()):
            return False
    # This standalone window prepares and restores its specified rim
    # outside the MP18 binding. The same distinct-buffer checks and
    # one-call radar receipt as for the full grid still apply.
    from tilestream.physics_inventory import _mynn_severe
    whole_only = mode.predicted_ccn or not _mynn_severe(cfg)
    if whole_only and getattr(state, "_tile_buffer", False):
        return False
    if (os.environ.get("GPUWM_STORM_NSSL", "1") != "1"
            or not cfg.specified or cfg.nested
            or cfg.mp_physics != 18 or not cfg.nwp_diagnostics or cfg.gsd_diagnostics
            or not cfg.use_theta_m or cfg.mp_zero_out or cfg.cu_physics
            or cfg.nssl_cccn != 0.5e9
            or (cfg.h_mom_adv_order, cfg.h_sca_adv_order) != (5, 5)
            or (cfg.v_mom_adv_order, cfg.v_sca_adv_order) != (3, 3)
            or ad_seams.HANDLER is not None or launch_observer.OBSERVER is not None
            or regional_speed.wrf_exact_requested() or regional_speed._mode_now() != "fast"
            or not nssl2_fast.enabled() or not fp32.takes("nssl2_radardd02")):
        return False
    device = live_device_local_memory_profile()
    # Where the fast words are not the ordinary ones, a whole nest keeps the words of its windows.
    if whole_only and device is not None and checked(device.compile_platform, "windows_decide"):
        return False
    return audited_device(device, "NSSL_STORM")


def source(*, diagnostic=False):
    """Insert the selected radar body before each existing NUCOND export.

    Radar needs the concentrations before scatter, including the graupel
    intercept repair even on the clear exit. Its normal translation unit
    uses binary32 here, while NUCOND by itself is outside the rewrite list.
    Obtain the effective radar text before composing the two units.
    """
    from gpuwm import fp32
    from gpuwm.core import kernels
    unit = "nssl2_diagnostics"
    radar = fp32.source_for(kernels.module_source(unit), kernels.module_options(unit))
    start = radar.index('void nssl2_radardd02(')
    body = radar[radar.index("    const float rho = air_density[idx];", start):
                 radar.index("\n}", start)]
    if (body.count("temperature_k") != 1 or "(void)temperature_k;" not in body
            or "double" in body):
        raise RuntimeError("MP18 storm radar inputs or arithmetic changed")
    body = body.replace("    (void)temperature_k;", "")
    nucond = nssl2_fast._source("nssl2_nucond_scatter", diagnostic=diagnostic)
    entry = "void nssl2_nucond_default("
    radii = "    float cloud_radius = 2.51e-6f;"
    if nucond.count(entry) != 1 or nucond.count(radii) != 2:
        raise RuntimeError("MP18 storm NUCOND export layout changed")
    nucond = nucond.replace(entry, "void nssl2_nucond_storm(\n    float* __restrict__ refl_10cm,")
    return nucond.replace(radii, "    {\n" + body + "\n    }\n" + radii)


class RadarScatter(nssl2_fast.NucondScatter):
    """A one-call receipt for radar, effective radii and Registry exports."""

    def __init__(self, workspace, registry, radii, reflectivity, *, window=None):
        super().__init__(workspace, registry, radii)
        self.reflectivity = reflectivity
        self.window = window

    def launch(self, grid, block, args):
        # Same fixed-coefficient ABI as NucondScatter. Diagnostic CCN
        # is a private workspace moment on both exits, even with radar.
        unit = "nssl2_storm_diagnostic_ccn" if args and not args[-1] else "nssl2_storm"
        outputs = (self.reflectivity, *self.outputs, *args)
        if self.window is None:
            nssl2_fast.kernel(unit, "nssl2_nucond_storm")(grid, block, outputs)
        else:
            kernel = nssl2_fast.kernel(unit, "nssl2_nucond_storm", windowed=True)
            self.window.launch(kernel, block, outputs)
        self.done = True


def published(scatter, reflectivity):
    """A fallback within NUCOND must still receive the separate radar launch."""
    return (isinstance(scatter, RadarScatter) and scatter.done
            and scatter.reflectivity is reflectivity)

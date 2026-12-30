"""Directional copies for a standalone, prepared Thompson root.

The GSD solver and NWP diagnostics read a different set of arrays from
the offline MYNN child. Keep the child's gate, arena and cadence separate.
"""
from __future__ import annotations

from contextlib import contextmanager

from tilestream.nudging_windows import leased
from tilestream import physics_inventory as inv
from tilestream.seam_carriers import CUMULUS_TENDENCIES, PBL_EVERY_STEP, SHARED_ZERO

_HELD_ZEROS = CUMULUS_TENDENCIES | SHARED_ZERO


def eligible(cfg):
    from gpuwm.core.sea_windows import without_updates
    cfg = without_updates(cfg)
    from gpuwm.config import radiation_scheme_ids
    from gpuwm.core import regional_speed as speed
    from gpuwm.core.storm_scale_fast import multirate_physics_requested
    from gpuwm.wrf_exact import ENABLED

    return (getattr(cfg, "mp_physics", None) == 8
            and cfg.nz == 49 and cfg.thompson_version == "wrf_461"
            and cfg.grid_id == 1 and cfg.specified and not cfg.nested
            and cfg.bl_pbl_physics == 5 and cfg.bl_mynn_version == "gsd_41"
            and cfg.bldt == 0 and cfg.sf_sfclay_physics == 5
            and cfg.sf_surface_physics == 3 and cfg.num_soil_layers == 9
            and cfg.isfflx == 1 and cfg.moist and not cfg.use_theta_m
            and cfg.physics_order == "wrf" and cfg.wind_farm_scheme == "off"
            and cfg.ra_rrtmg_variant == "rte-rrtmgp" and radiation_scheme_ids(cfg) == (4, 4)
            and not any(getattr(cfg, key, 0) for key in (
                "cu_physics", "shcu_physics", "chem_sets", "sf_ocean_physics",
                "sf_urban_physics", "ifire", "dfi_opt", "sst_update", "slope_rad",
                "swint_opt", "spp_pbl", "bl_mynn_tkeadvect", "bl_mynn_mixscalars",
                "obs_nudge_opt", "gsd_diagnostics", "pbl3d_opt", "afwa_diag_opt",
                "solar_diagnostics", "lightning_option", "use_adaptive_time_step"))
            and not ENABLED and not speed.wrf_exact_requested()
            and not multirate_physics_requested()
            and speed.fast_defaults_active() and speed._mode_now() == "fast"
            and not speed._adjoint_attached())


class RootInventory(inv.StepInventory):
    """Leave the store complete, including the full restart and NWP state."""

    @contextmanager
    def sweep(self, run, cfg, control, scalars, *, refl_due=False, publish_ephemeral=True):
        if (not eligible(cfg) or run.pre_step_hook is not None
                or leased(run)
                or any(t.physics.eclipse is not None for t in run.tiles)):
            self.invalidate()
            yield
            return

        if self.zeros is None:
            # Validate every bit at first use and after apply_restart.
            # The five disabled cumulus and four unforced radiation
            # components have no producer. The inherited copy selector
            # restores their +0 prefixes before the gather event.
            self.zeros = (_HELD_ZEROS if inv._all_zero_words(run.store, _HELD_ZEROS)
                          else frozenset())
        from gpuwm.core.physics_inventory import physics_reuses_pbl_composition

        # dycore.step rebuilds the pressure diagnostics ahead of NWP
        # and physics. RUC and GSD do not consume smcrel or tke_pbl.
        # In particular, keep REFL_10CM on ordinary NWP steps and keep
        # all of the old GSD cloud and variance fields as inputs.
        inputs = self.zeros | inv._UNUSED | inv._EOS_OUTPUTS
        self.outputs = self.zeros | inv._UNUSED      # none of them is a field of the sea temperature update

        values = dict(control.values) if control is not None else {}
        if (physics_reuses_pbl_composition(cfg)
                and all(values.get("surface_pbl_due_override",
                                   t.physics.surface_pbl_due_override) in (None, True)
                        for t in run.tiles)):
            inputs |= PBL_EVERY_STEP | {"fields/exch_h", "fields/exch_m"}

        # Radiation step selection belongs to physics. Compare the actual
        # call count at scatter, including forced calls after a restart.
        # Always gather glw, swdown, gsw and the coupled rtheta forcing.
        count = (scalars or {}).get("call_counts", {}).get("radiation")
        if count is not None and all(
                getattr(t.physics, k, None) is None for t in run.tiles
                for k in ("swint", "topo_shortwave", "urban_coupler")):
            inputs |= inv._RADIATION_OUTPUTS | inv._RAD_ONLY_2D_IO
            self.radiation_count = count
            self.rad_held_out = inv._RAD_ONLY_2D_IO | inv._RAD_HELD_2D_OUT
        self.inputs = inputs
        try:
            yield
        finally:
            self.inputs = self.outputs = self.rad_held_out = frozenset()
            self.radiation_count = None

"""Storage of paired RTE-RRTMGP solves on prepared, moist MYNN roots."""
from __future__ import annotations

from dataclasses import replace
import os


def paired(model):
    """Restrict the paired inventory to the two standalone fast suites."""
    cfg = model.cfg
    if (cfg.mp_physics not in (8, 18) or cfg.grid_id != 1 or not 49 <= cfg.nz <= 80
            or cfg.bl_pbl_physics != 5 or cfg.sf_sfclay_physics != 5
            or cfg.bl_mynn_version != "wrf_461" or cfg.mynn_sfclay_variant != "wrf_461"
            or not cfg.use_theta_m or not cfg.moist or not cfg.moist_cq
            or cfg.diff_opt != 1 or cfg.km_opt != 4 or cfg.physics_order != "wrf"
            or cfg.nested or not cfg.specified or cfg.bldt or not cfg.isfflx
            or len(model.experiment.domains) != 1 or model.cam_ozone or model.follower_slots
            or getattr(model, "offline_non_pool_bytes", 0) or getattr(model.options, "resident_snapshot_bytes", 0)
            or getattr(model.options, "store", None) != "host"
            or getattr(model.profile, "backend", None) != "cuda"
            or cfg.ra_rrtmg_variant != "rte-rrtmgp" or cfg.icloud != 1
            or cfg.wind_farm_scheme != "off" or cfg.zadvect_implicit
            or any(getattr(cfg, k, 0) for k in (
                "cu_physics", "shcu_physics", "chem_sets", "cu_rad_feedback",
                "aer_ra_feedback", "oz_phys_2015", "slope_rad", "aer_opt",
                "sf_urban_physics", "sf_surface_mosaic", "spp_lsm", "ifire",
                "dfi_opt", "sst_update", "swint_opt", "use_adaptive_time_step",
                "bl_mynn_mixscalars", "bl_mynn_tkeadvect", "solar_diagnostics",
                "gsd_diagnostics", "sf_ocean_physics", "pbl3d_opt"))
            or any(os.environ.get(k, "").strip() for k in (
                "GPUWM_RRTMGP_COLUMN_CHUNK", "GPUWM_MYNN_COLUMN_CHUNK",
                "GPUWM_MYNN_RADIATION_CLOUD"))):
        return False
    if cfg.sf_surface_physics == 3 and cfg.num_soil_layers == 9:
        # RUC roots carry the configured NWP, hail and UH stacks in the
        # ordinary domain inventory. None is a paired gas workspace.
        if cfg.mp_physics == 8:
            if cfg.thompson_version != "wrf_461":
                return False
        elif not _fixed_ccn(cfg):
            return False
    elif not (cfg.mp_physics == 18 and cfg.sf_surface_physics == 2
              and cfg.num_soil_layers == 4 and cfg.enable_severe_diagnostics
              and cfg.nwp_diagnostics == 1 and cfg.uh_layers == 1):
        return False

    from gpuwm.config import DEFAULT_COLUMN_CHUNK, radiation_scheme_ids
    from gpuwm.core import preflight, regional_speed as speed, rrtmg_fast
    from gpuwm.wrf_exact import ENABLED
    return (preflight.envelope_platform() == "linux"
            and model.experiment.column_chunk == DEFAULT_COLUMN_CHUNK
            and radiation_scheme_ids(cfg) == (4, 4)
            and speed.fast_defaults_active() and speed._mode_now() == "fast"
            and not ENABLED and not speed.wrf_exact_requested() and not speed._adjoint_attached()
            and speed.fast_libm_enabled("fast") and rrtmg_fast.enabled(rrtmgp=True))


def _fixed_ccn(cfg):
    """The two-moment hail and density package with prescribed CCN."""
    from gpuwm.core import nssl2_contract
    return (cfg.nssl_ccn_on == 0
            and nssl2_contract.resolve_nssl2_mode_for_config(cfg)
            == replace(nssl2_contract.DEFAULT_MODE, predicted_ccn=False))

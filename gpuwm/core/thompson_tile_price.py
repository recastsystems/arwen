"""Physical inventory for the prepared Thompson / MYNN root, per stream."""
from __future__ import annotations

import os


def paired(model):
    """Use the two fused gas solves only for their guarded production path."""
    c = model.cfg
    if (c.mp_physics != 8 or c.nz != 49 or c.bl_pbl_physics != 5
            or c.bl_mynn_version != "gsd_41" or c.sf_sfclay_physics != 5
            or c.sf_surface_physics != 3 or c.num_soil_layers != 9
            or c.thompson_version != "wrf_461" or c.use_theta_m != 0
            or c.grid_id != 1 or not c.specified or c.nested or not c.moist
            or c.ra_rrtmg_variant != "rte-rrtmgp" or c.icloud != 1
            or c.cu_physics or c.shcu_physics or c.chem_sets or c.cu_rad_feedback
            or c.aer_ra_feedback or c.oz_phys_2015 or c.slope_rad or c.aer_opt
            or c.sf_urban_physics or c.sf_surface_mosaic or c.spp_lsm or c.ifire
            or c.dfi_opt or c.sst_update or not c.isfflx or c.bldt or c.bl_mynn_mixscalars
            or c.bl_mynn_tkeadvect or c.zadvect_implicit or c.use_adaptive_time_step
            or c.km_opt != 4 or c.diff_opt != 2 or c.physics_order != "wrf"
            or not c.moist_cq or (c.moist_adv_opt, c.scalar_adv_opt, c.momentum_adv_opt) != (1, 1, 1)
            or len(model.experiment.domains) != 1 or model.cam_ozone or model.follower_slots
            or getattr(model.options, "resident_snapshot_bytes", 0)
            or getattr(model.options, "store", None) != "host"
            or getattr(model.profile, "backend", None) != "cuda"
            or any(os.environ.get(k, "").strip() for k in (
                "GPUWM_RRTMGP_COLUMN_CHUNK", "GPUWM_MYNN_COLUMN_CHUNK",
                "GPUWM_MYNN_RADIATION_CLOUD"))):
        return False
    from gpuwm.config import DEFAULT_COLUMN_CHUNK, radiation_scheme_ids
    from gpuwm.core import preflight, regional_speed as speed, rrtmg_fast

    return (preflight.envelope_platform() == "linux"
            and model.experiment.column_chunk == DEFAULT_COLUMN_CHUNK
            and radiation_scheme_ids(c) == (4, 4)
            and speed.fast_defaults_active() and speed._mode_now() == "fast"
            and not speed.wrf_exact_requested() and not speed._adjoint_attached()
            and speed.fast_libm_enabled("fast") and rrtmg_fast.enabled(rrtmgp=True))


def _views(items):
    """Fixed per-stream owners. MYNN, mixing, acoustic, scalar and MP order."""
    from gpuwm.core import step_scratch as step

    omit = {"pd_scale", "pd_divlow", "mp_thompson_frozen_reference_temperature",
            "mp_thompson_graupel_number_shadow"}
    owners = {**step._MIXING, **step._MICROPHYSICS, **step._SCALARS}
    saved = 0
    for name, owner in owners.items():
        if name not in omit and name in items and owner in items:
            src, dst = items[owner], items[name]
            if (src.category == dst.category == "scratch"
                    and src.dtype == dst.dtype == "float32"
                    and src.itemsize == dst.itemsize == 4 and src.nbytes >= dst.nbytes):
                saved += dst.nbytes
    return saved

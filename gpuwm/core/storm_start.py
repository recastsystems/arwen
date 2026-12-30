"""Report compiler fallbacks at forecast setup, before the first solve."""
from gpuwm.core import storm_platform


def notice_scope():
    """Share the notice between nested forecast, review and child calls."""
    from gpuwm.core.arwen_plus import set_off
    from gpuwm.nvrtc_pairing import cupy_cuda_major

    return storm_platform.run_scope(cupy_cuda_major, quiet=set_off())


def report_resident(state, cfg):
    """Use the live selectors for paths first reached on a later step.

    The LES selectors already run while settling the child. A tiled
    scratch owner cannot qualify a resident column or radar callback.
    """
    if not storm_platform.needs_notice():
        return
    from gpuwm.core import arwen_plus

    mp = getattr(cfg, "mp_physics", None)
    if mp == 28 and arwen_plus.settled_aerosol_child(cfg):
        from gpuwm.core import arwen_plus_mixing, mixing_ordered
        if arwen_plus_mixing.smag_enabled(cfg) and arwen_plus_mixing._ordered_child(cfg):
            mixing_ordered.qualified(state, cfg)
    if mp != 18:
        return
    binding = getattr(getattr(state, "physics", None), "nssl2_binding", None)
    if binding is None:
        return
    hooks = getattr(binding, "hooks", None)
    if (getattr(cfg, "nwp_diagnostics", 0) and getattr(binding, "shapes", None) == (0.0, 1.0)
            and getattr(hooks, "nucond_qvexcess", None) is not None
            and hooks.nucond_qvexcess is hooks._ss_consumer):
        from gpuwm.core import nssl2_storm
        nssl2_storm.eligible(state, cfg, binding.mode)
    if (arwen_plus._OFFLINE_CHILD.get()[0] and cfg.bl_pbl_physics == 11
            and cfg.shinhong_version in ("wrf_481", "wrf_480") and not cfg.topo_wind):
        from gpuwm.core import shinhong, shinhong_storm
        from gpuwm.core.rrtmgp import resident_step
        flags = shinhong.shinhong480_flags(
            nonlocal_flux=cfg.shinhong_nonlocal_flux,
            scu_mixing=cfg.shinhong_scu_mixing,
            ke_dissipation=cfg.shinhong_ke_dissipation)
        with resident_step(state):
            slab = shinhong.resident_shinhong_storage(state, cfg)
        shinhong_storm.eligible(cfg.nz, flags, None, slab)

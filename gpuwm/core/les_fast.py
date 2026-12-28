"""Independent LES opt-ins and the tested subset of GPUWM_LES_FAST."""

import os


QUALIFIED = frozenset()
_KM3 = frozenset({"SCALAR_STRESS", "MOMENTUM", "ROUTES", "SCALAR_TILE", "THERMAL"})


def _qualified(cfg):
    """Limit joint selection to the measured child and operator family."""
    if (getattr(cfg, "km_opt", None) == 3
            and (cfg.nx, cfg.ny, cfg.nz) == (450, 450, 49)
            and cfg.dx == cfg.dy == 100. and cfg.dt == .4
            and not (cfg.enable_severe_diagnostics or cfg.nwp_diagnostics or cfg.gsd_diagnostics or cfg.uh_layers)
            and cfg.mp_physics == 18 and cfg.diff_opt == 2 and not cfg.bl_pbl_physics
            and cfg.moist_adv_opt == cfg.scalar_adv_opt == cfg.momentum_adv_opt == cfg.tke_adv_opt == 1
            and cfg.time_step_sound == 4 and not cfg.zadvect_implicit):
        return _KM3
    return QUALIFIED


def selected(part, cfg):
    """Explicit zero wins. The original scalar-stress opt-in retains its gate.

    The new parts require the measured configuration even on explicit
    request. The raw launch helpers have no configuration or automatic
    opt-in. Each caller also checks its numerical and observer gates.
    """
    value = os.environ.get("GPUWM_LES_" + part)
    if value is not None:
        if value != "1":
            return False
        return cfg is None or part == "SCALAR_STRESS" or part in _qualified(cfg)
    return os.environ.get("GPUWM_LES_FAST") == "1" and part in _qualified(cfg)

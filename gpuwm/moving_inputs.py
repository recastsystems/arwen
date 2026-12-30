"""Lifetime of preparation and writer policy for a single following child."""

from contextlib import contextmanager
from contextvars import ContextVar
import os


_policy = ContextVar("moving_history_policy", default=None)


def history_policy():
    return _policy.get()


def prepares_ahead():
    """``GPUWM_FOLLOW_AHEAD=off`` leaves the next segment's work to its own start; the files are the same."""
    return os.environ.get("GPUWM_FOLLOW_AHEAD", "").strip().lower() not in ("0", "off", "false", "no")


@contextmanager
def moving_inputs():
    from gpuwm.core.regional_speed import fast_defaults_active
    from gpuwm.io.history_pacing import HistoryPace
    from gpuwm.moving_compile import compile_scope

    from gpuwm.moving_restart import checkpoint_scope
    from gpuwm.moving_window import window_scope

    enabled = fast_defaults_active()
    ahead = enabled and prepares_ahead()
    token = _policy.set(HistoryPace() if enabled else None)
    try:
        with window_scope(ahead), checkpoint_scope(ahead), compile_scope(ahead):
            yield
    finally:
        _policy.reset(token)


def first_parent(contract, placement, cfg):
    """Decode frame zero beside the first ground build, before any upload."""
    from gpuwm import downscale_pricing
    from gpuwm.core.build_spill import available_host_bytes
    from gpuwm.core.regional_speed import strict_requested
    from gpuwm.moving_publication import active
    from gpuwm.offline_child import InitialDonors

    if (not active() or strict_requested() or os.environ.get("GPUWM_FAST_DEFAULTS", "").strip() == "0"
            or cfg.mp_physics != 18 or contract.source_mp_physics != cfg.mp_physics):
        return None
    first = contract.frames[0]
    levels = first.dimensions.get("bottom_top")
    if not levels:
        return None
    cells = placement.parent_nx * placement.parent_ny * levels
    if available_host_bytes() <= (downscale_pricing.analysis_host_bytes(cfg)
                                  + cells * downscale_pricing.ANALYSIS_BYTES_PER_CELL):
        return None
    donors = InitialDonors(first.path, for_strip=False)
    donors.start(first.path, contract.source_mp_physics, int(cfg.use_theta_m))
    return donors

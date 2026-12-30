"""Name the settings that keep a large-eddy nest on the ordinary steps.

The answer comes from the gate itself. Starting from settings it accepts,
the nest's own values are put in one group after another, and a group that
closes the gate is named and left out. A limit that moves in the gate
therefore moves here without a second edit.
"""
import os
from gpuwm.config import resized

#: Accepted values of every setting the gate reads. Settings that only have a meaning together share a row.
ACCEPTED = (
    dict(mp_physics=18), dict(thompson_version="wrf_461"),
    dict(nssl_2moment_on=-1, nssl_density_on=-1, nssl_hail_on=-1, nssl_3moment=0), dict(nssl_ccn_on=0),
    dict(km_opt=2), dict(diff_opt=2), dict(mix_isotropic=1), dict(bl_pbl_physics=0),
    dict(use_theta_m=1), dict(moist=True), dict(moist_cq=True),
    dict(nx=260), dict(ny=260), dict(nz=64), dict(dx=300.0), dict(dy=300.0), dict(dt=1.0),
    dict(use_adaptive_time_step=False),
    dict(spec_zone=1), dict(relax_zone=6), dict(specified=True, nested=False, open_x=False, open_y=False),
    dict(ra_physics=4, ra_lw_physics=-1, ra_sw_physics=-1), dict(ra_rrtmg_variant="rte-rrtmgp"),
    dict(sf_sfclay_physics=5), dict(sf_surface_physics=3, num_soil_layers=9),
    dict(sf_surface_mosaic=0), dict(sf_urban_physics=0), dict(cu_physics=0), dict(shcu_physics=0),
    dict(diff_6th_opt=2), dict(diff_6th_factor=0.12), dict(diff_6th_slopeopt=0), dict(diff_6th_form="wrf_461"),
    dict(rain_mix6_off=False), dict(moist_mix6_off=False), dict(tke_mix2_off=False),
    dict(h_mom_adv_order=5), dict(h_sca_adv_order=5),
    dict(v_mom_adv_order=3, v_sca_adv_order=3, zadvect_implicit=0),
    dict(momentum_adv_opt=1), dict(moist_adv_opt=1), dict(scalar_adv_opt=1), dict(tke_adv_opt=1),
    dict(rk_ord=3), dict(time_step_sound=4), dict(zadvect_implicit_variant="wrf_471"),
    dict(tke_budget=0), dict(mix_full_fields=False), dict(hmix_k_diag=False), dict(m_opt=0),
    dict(hailcast_opt=-1), dict(gsd_diagnostics=0),
    dict(chem_sets=""), dict(tracer_opt=0), dict(madwrf_opt=0), dict(dfi_opt=0), dict(obs_nudge_opt=0),
    dict(bl_mynn_mixscalars=0), dict(bl_mynn_tkeadvect=False),
)

#: The size of the grid: the line gives the nearest size the fast steps reach.
_RANGES = ("nx", "ny", "nz", "dx", "dy")

#: Switches a user can set that turn the fast steps off by themselves.
_SWITCHES = (("GPUWM_LES_FAST", "0"), ("GPUWM_LES_ROUTES", "0"), ("ARWEN_PLUS", "0"),
             ("GPUWM_FAST_DEFAULTS", "0"), ("GPUWM_WRF_EXACT", "1"), ("GPUWM_NUMERICS", "strict"))


def _open(cfg):
    from gpuwm.core import arwen_plus, les_fast
    return "ROUTES" in les_fast._qualified(cfg) and arwen_plus._les_suite(cfg)


def _diffusion(cfg):
    """The diffusion takes its fast form, whatever the transport does."""
    from gpuwm.core import les_fast, les_mixing
    return les_mixing.supported(cfg) and les_fast.selected("MOMENTUM", cfg)


def _filter_only(cfg):
    """All large-eddy parts are fast but the packed sixth-order filter."""
    from gpuwm.core import arwen_plus, les_fast
    return arwen_plus.les_child(cfg) and not les_fast.selected("DIFF6_PACK", cfg)


def _filter(cfg):
    from gpuwm.core import les_fast
    return les_fast._storm_filter(cfg) and les_fast.taper_checked(cfg)


def _card(cfg):
    """Behind a setting of the sixth-order filter that is slower only because of this card or compiler: what is missing there."""
    from gpuwm.core import les_fast
    from gpuwm.core.preflight import live_device_local_memory_profile
    from gpuwm.core.storm_platform import wide_filter_uncompared
    if not les_fast._storm_filter(cfg) or les_fast.taper_checked(cfg):
        return ""
    missing = wide_filter_uncompared(live_device_local_memory_profile())
    return f" ({missing})" if missing else ""


def _nearest(cfg, key, good, value, gate):
    """The accepted value next to ``value``, found by halving the way from ``good``."""
    if isinstance(good, int):
        while abs(good - value) > 1:
            middle = (good + value) // 2
            if gate(resized(cfg, **{key: middle})):
                good = middle
            else:
                value = middle
        return good
    for _ in range(40):
        middle = (good + value) / 2
        if gate(resized(cfg, **{key: middle})):
            good = middle
        else:
            value = middle
    return good


def _phrase(cfg, good, own, gate):
    """What the nest has. Never the value the gate wants: the line must not
    read like advice to change the physics of a run for the sake of speed."""
    said = ", ".join(f"{key} = {value}" for key, value in own.items() if value != good[key])
    key = next(iter(good))
    if key in _RANGES:
        limit = _nearest(cfg, key, good[key], own[key], gate)
        side = "at most" if own[key] > good[key] else "at least"
        return f"{said} ({side} {limit:g})"
    return said


def settings(cfg, gate=_open):
    """The settings of this nest, one phrase each, that close the gate of the fast large-eddy steps."""
    if gate(cfg):
        return []
    said, trial = [], resized(cfg, **{k: v for row in ACCEPTED for k, v in row.items() if hasattr(cfg, k)})
    if not gate(trial):
        return ["a setting outside the list of the fast steps"]
    for row in ACCEPTED:
        good = {k: v for k, v in row.items() if hasattr(cfg, k)}
        own = {k: getattr(cfg, k) for k in good}
        if own == good:
            continue
        step = resized(trial, **own)
        if gate(step):
            trial = step
        else:
            said.append(_phrase(trial, good, own, gate))
    return said


def stopped_by(cfg):
    """Why this large-eddy nest runs the ordinary steps; empty if it takes the fast ones."""
    from gpuwm.core import arwen_plus

    if arwen_plus.les_child(cfg):
        said = settings(cfg, _filter) if _filter_only(cfg) else []
        return said and [*said[:-1], said[-1] + _card(cfg)]
    said = settings(cfg)
    if said:
        return said
    switches = [f"{key}={os.environ[key]}" for key, off in _SWITCHES
                if os.environ.get(key, "").strip().lower() == off]
    return switches or ["this card, driver or compiler has no checked form of them"]


def window(stepper):
    """The settings of one window of a nest in windows, edges included, or None for a nest in one piece.

    The fast parts are asked with these in every step. They carry the size of the nest, which decides.
    """
    run = getattr(stepper, "_run", None)
    for one in (run, *getattr(run, "runs", ())):
        if getattr(one, "tile_cfg", None) is not None:
            return one.tile_cfg
    return None


def window_line(cfg, own):
    """The line for a nest whose windows ``own`` are too narrow for its two bands of edge rows, which its full size holds.

    Every other setting of a window is that of the nest, and its limits are asked with the size of the nest.
    """
    from gpuwm.core import arwen_plus

    if arwen_plus.les_child(own) or not arwen_plus.les_child(cfg):
        return ""
    said = line([f"relax_zone = {own.relax_zone}"], own)
    windows = f"the windows of this nest ({own.nx} x {own.ny} cells with their edges)"
    return (said.replace("this nest takes", f"{windows} take", 1) if said.startswith("this nest")
            else said.replace("this nest", windows, 1))


def line(reasons, cfg=None):
    """One plain line for the start of the run, or an empty string."""
    if not reasons:
        return ""
    what = ("the sixth-order filter of the moisture fields in this nest takes the ordinary steps, all else the fast ones"
            if cfg is not None and _filter_only(cfg) else
            "the transport of moisture and TKE in this nest takes the ordinary steps, its diffusion the fast ones"
            if cfg is not None and _diffusion(cfg) else
            "this nest takes the ordinary large-eddy steps, not the fast ones")
    return (what + ", because of: " + "; ".join(reasons)
            + ". The forecast is the same to rounding; only the step takes longer.")

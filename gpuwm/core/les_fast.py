"""Select the measured LES operators for a large-eddy nest, downscaled or inside a running forecast."""

import os

from gpuwm.config import nest_size_of
from gpuwm.core.settled import by_configuration, card


QUALIFIED = frozenset()
_KM3 = frozenset({"SCALAR_STRESS", "MOMENTUM", "ROUTES", "SCALAR_TILE", "THERMAL"})


_KM2 = _KM3 - {"THERMAL"}
_DIFF6 = frozenset({"DIFF6_PACK"})
# Transport and the packed filter are graded independently of stresses.
_AUDIT = {"ROUTES": "LES_ROUTES", "DIFF6_PACK": "LES_DIFF6_PACK"}


def inner_nest(cfg):
    """A nest inside a running forecast: its parent steps beside it and hands it its edge in every step.

    The configuration says so itself, on every thread and in every window, so such a nest needs no scope around
    its step. A main domain and a downscale child are both ``specified``.
    """
    return bool(getattr(cfg, "nested", False) and not (cfg.specified or cfg.open_x or cfg.open_y))


def forced_edges(cfg):
    """All four edges come from a table: a downscale child or a nest inside a running forecast.

    The diffusion and the sixth-order filter read no table. They ask only which outer rows they leave alone, and
    ``dycore._boundary_x`` gives both kinds of nest the same rows.
    """
    return bool(cfg.specified and not (cfg.nested or cfg.open_x or cfg.open_y)) or inner_nest(cfg)


def steady_clock(cfg):
    """The step length this diffusion is compared with: a fixed one, or inside a running forecast an adaptive one.

    Each adaptive step comes with a configuration of its own, its ``dt`` and its number of sound steps in it. The
    diffusion and the filter take ``dt`` as an argument and do not read the other.
    """
    return not cfg.use_adaptive_time_step or inner_nest(cfg)


def is_nest(cfg):
    """A nest and not a main domain: the scope of the downscale commands says it, or the configuration."""
    from gpuwm.core import arwen_plus
    return arwen_plus._OFFLINE_CHILD.get()[0] or inner_nest(cfg)


def rte_rrtmgp(cfg):
    """RTE+RRTMGP on both streams, written as ``ra_physics = 4`` or as the pair ``ra_lw_physics = ra_sw_physics = 4``.

    ``config.radiation_scheme_ids`` resolves both to the same schemes. It
    refuses a contradiction, which a gate must answer with no instead.
    """
    pair = (getattr(cfg, "ra_lw_physics", -1), getattr(cfg, "ra_sw_physics", -1))
    return (getattr(cfg, "ra_rrtmg_variant", None) == "rte-rrtmgp"
            and (getattr(cfg, "ra_physics", 0), pair) in ((4, (-1, -1)), (4, (4, 4)), (0, (4, 4))))


def wide_filter():
    """Whether the words of the wide form of the sixth-order filter were compared on this card and compiler: it reads a
    whole pack of fields before the first sum, takes the slope taper and also filters wind, theta and TKE."""
    from gpuwm.core.preflight import live_device_local_memory_profile
    from gpuwm.core.storm_platform import FILTER_ROWS, checked
    return checked(getattr(live_device_local_memory_profile(), "compile_platform", None), FILTER_ROWS)


def taper_checked(cfg):
    """Only the wide form of the packed filter has the slope taper and the points up to the edge (NOAA's form)."""
    more = cfg.diff_6th_slopeopt or getattr(cfg, "diff_6th_form", "wrf_461") == "noaa_wrf39"
    return not more or cfg.diff_6th_slopeopt in (0, 1) and wide_filter()


def _storm_filter(cfg):
    """The bounded scalar filter does not use the radiation clock."""
    if getattr(cfg, "km_opt", None) != 2:
        return False
    if getattr(cfg, "mp_physics", None) == 8:
        if not (cfg.thompson_version == "wrf_461" and cfg.sf_surface_physics == 3
                and cfg.sf_sfclay_physics == 5 and rte_rrtmgp(cfg)):
            return False
    else:
        from gpuwm.core.nssl2_contract import two_moment_hail_density_config
        if (getattr(cfg, "mp_physics", None) != 18 or getattr(cfg, "nssl_ccn_on", None) not in (-1, 0)
                or not two_moment_hail_density_config(cfg)):
            return False

    return (forced_edges(cfg)
            and 49 <= cfg.nz <= 320 and min(cfg.nx, cfg.ny) >= 7
            and cfg.dt > 0 and steady_clock(cfg)
            and cfg.diff_opt == 2 and not cfg.bl_pbl_physics and cfg.moist and cfg.use_theta_m in (0, 1)
            and cfg.diff_6th_opt == 2 and cfg.diff_6th_slopeopt in (0, 1)
            and cfg.diff_6th_form in ("wrf_461", "noaa_wrf39") and cfg.rk_ord == 3
            and not (cfg.rain_mix6_off or cfg.moist_mix6_off or cfg.chem_sets or cfg.dfi_opt)
            and cfg.h_mom_adv_order == cfg.h_sca_adv_order == 5
            and cfg.v_mom_adv_order in (3, 5) and cfg.v_sca_adv_order in (3, 5)
            and within_reach(cfg))


def _diff6_candidate(cfg):
    """The scalar filter reads current geometry and fixed mixing tendencies.

    The TKE field is no part of the pack. With the slope taper the base
    geopotential and the spacing enter, both fixed over a run.
    """
    if (getattr(cfg, "km_opt", None) == 2 or getattr(cfg, "nssl_ccn_on", None) == 0
            or getattr(cfg, "mp_physics", None) == 8):
        return _storm_filter(cfg)
    if not (getattr(cfg, "specified", False) and not (cfg.nested or cfg.open_x or cfg.open_y)
            and cfg.nz == 64 and not cfg.use_adaptive_time_step
            and cfg.mp_physics == 18 and cfg.moist and cfg.use_theta_m == 1
            and cfg.diff_opt == 2 and not cfg.bl_pbl_physics
            and cfg.diff_6th_opt == 2 and cfg.diff_6th_factor == .12
            and not (cfg.diff_6th_slopeopt or cfg.rain_mix6_off or cfg.moist_mix6_off)
            and cfg.diff_6th_form == "wrf_461" and cfg.rk_ord == 3
            and cfg.h_mom_adv_order == cfg.h_sca_adv_order == 5
            and cfg.v_mom_adv_order == cfg.v_sca_adv_order == 3
            and cfg.moist_adv_opt == cfg.scalar_adv_opt == cfg.momentum_adv_opt == cfg.tke_adv_opt == 1
            and cfg.time_step_sound == 4 and not cfg.zadvect_implicit
            and not (cfg.chem_sets or cfg.dfi_opt or cfg.tke_budget)):
        return False
    return (cfg.km_opt == 3 and cfg.nx == cfg.ny == 450
            and cfg.dx == cfg.dy == 100. and cfg.dt == .4
            and not (cfg.enable_severe_diagnostics or cfg.nwp_diagnostics
                     or cfg.gsd_diagnostics or cfg.uh_layers))



def _storm_inventory(cfg):
    """Inventory common to the ordered km2 stage, momentum and scalar stresses."""
    if cfg.mp_physics == 8:
        # The ordered Thompson branch checks its own eight-field inventory
        # and per-stage activity maps before it can roll a TKE row.
        return True
    if cfg.mp_physics != 18 or getattr(cfg, "nssl_ccn_on", None) not in (-1, 0):
        return False
    from gpuwm.core.nssl2_contract import two_moment_hail_density_config

    # The resolved activation mode affects NSSL, not the prognostic
    # buffers. qnn stays in the MP18 pack of sixteen, zeroes included.
    return (cfg.nssl_2moment_on == cfg.nssl_density_on == cfg.nssl_hail_on == -1
            and not cfg.nssl_3moment and two_moment_hail_density_config(cfg))


#: The smallest nest with fast steps, in cells a side. The kernels ask for less:
#: 3 cells in the diffusion, 7 in the packed filter, the stencil in the
#: transport. A window has its edges on both sides, so none is narrower than that.
LEAST_SIDE = 48
#: The largest nest with fast steps, by its longer and its shorter side for
#: NSSL and by its longer one for Thompson: compared up to here. No kernel has
#: an array or a stack that grows with it, and the 32-bit indices reach
#: 2880 x 2880 x 128 cells. A child of its own and a nest inside a running
#: forecast have the same sizes: both launch the same kernels.
MOST_SIDE = 2880
MOST_SHORT_SIDE = 640
MOST_SIDE_THOMPSON = 500
#: The general spacing limit and the limit of running nests and square moist-theta children, in metres.
COARSEST, COARSEST_INNER = 400., 1000.


def within_reach(cfg):
    """Whether the nest that ``cfg`` describes or is a piece of is within the largest size with fast steps.

    The size of the whole nest decides, for its windows on one card, its slabs over several and a restart alike.
    On some cards the fast words are not the ordinary ones, and there a piece that answered with a size of its
    own would give the nest another forecast. The configuration carries the size, so nests of several sizes
    in one process each keep their own.
    """
    nx, ny = nest_size_of(cfg)
    return (max(nx, ny) <= MOST_SIDE
            and (min(nx, ny) <= MOST_SHORT_SIDE if cfg.mp_physics == 18 else max(nx, ny) <= MOST_SIDE_THOMPSON))


def _storm_nest(cfg):
    """The child can be priced before entering the execution scope.

    DX, DY and DT are operands of the ordinary expressions. No kernel and no
    buffer changes shape or branch with them, so the range is only the span
    of the word comparisons. The downscale comparisons beyond 400 m used
    square cells, moist theta and explicit third-order vertical transport.
    """
    if getattr(cfg, "km_opt", None) != 2 or not _storm_inventory(cfg):
        return False
    extended = inner_nest(cfg) or (
        cfg.specified and cfg.dx == cfg.dy and cfg.use_theta_m == 1
        and not cfg.use_adaptive_time_step and cfg.time_step_sound == 4
        and cfg.v_mom_adv_order == cfg.v_sca_adv_order == 3 and not cfg.zadvect_implicit)
    coarsest = COARSEST_INNER if extended else COARSEST
    return (49 <= cfg.nz <= 320
            and 10. <= cfg.dx <= coarsest and 10. <= cfg.dy <= coarsest and cfg.dt > 0
            and cfg.hailcast_opt == -1
            and not (cfg.gsd_diagnostics or cfg.chem_sets or cfg.tracer_opt or cfg.madwrf_opt)
            and forced_edges(cfg)
            and min(nest_size_of(cfg)) >= LEAST_SIDE and within_reach(cfg))


def vertical_transport(cfg):
    """The vertical forms the ordered moisture transport has.

    Third order, explicit; or for a storm nest with dry theta the pair that
    HRRR regions carry, fifth order with the partly implicit column solve.
    The fifth-order sweep keeps the ordinary order of terms, and the solve
    is the ordinary one, field by field. TKE takes its own path there.
    """
    orders = cfg.v_mom_adv_order, cfg.v_sca_adv_order
    if orders == (3, 3) and not cfg.zadvect_implicit:
        return True
    return orders == (5, 5) and cfg.zadvect_implicit == 1 and cfg.use_theta_m == 0 and _storm_nest(cfg)


def _km2_candidate(cfg):
    """Common prerequisites for 3-D diffusion with prognostic TKE."""
    if not is_nest(cfg):
        return False
    return (_storm_nest(cfg) and steady_clock(cfg)
            and cfg.h_mom_adv_order == cfg.h_sca_adv_order == 5
            and cfg.v_mom_adv_order in (3, 5) and cfg.v_sca_adv_order in (3, 5)
            # The factor is an argument of either filter, and only the filter reads
            # the slope taper.
            and cfg.diff_6th_opt == 2 and cfg.diff_6th_factor > 0 and cfg.diff_6th_slopeopt in (0, 1)
            and not (cfg.tke_budget or cfg.tke_mix2_off or cfg.mix_full_fields)
            and cfg.mix_isotropic == 1 and cfg.use_theta_m in (0, 1)
            and cfg.sf_sfclay_physics == 5 and cfg.sf_surface_physics == 3
            and rte_rrtmgp(cfg))


def _qualified(cfg):
    """A child may qualify independently for mixing and the scalar filter."""
    parts = _mixing_parts(cfg)
    if ((getattr(cfg, "km_opt", None) == 2
         or getattr(cfg, "km_opt", None) == 3 and getattr(cfg, "nz", None) == 64
         or getattr(cfg, "nssl_ccn_on", None) == 0 or getattr(cfg, "mp_physics", None) == 8)
            and _diff6_candidate(cfg)):
        return parts | _DIFF6
    return parts


def _deep_child(cfg):
    """The fixed 100 m offline child, including review before solver creation."""
    from gpuwm.core import arwen_plus
    return (arwen_plus._OFFLINE_CHILD.get()[0]
            and getattr(cfg, "nz", None) == 80
            and cfg.radt == 0.2 and cfg.diff_6th_opt == 2 and cfg.diff_6th_factor == 0.12
            and not (cfg.open_x or cfg.open_y or cfg.tke_budget or cfg.mix_full_fields)
            and cfg.moist and cfg.moist_cq and not (cfg.chem_sets or cfg.tracer_opt or cfg.dfi_opt)
            and cfg.nssl_icdx == cfg.nssl_icdxhl == 6
            and (cfg.nx, cfg.ny, cfg.nz) == (450, 450, 80)
            and cfg.dx == cfg.dy == 100.0 and cfg.dt == 0.4
            and cfg.grid_id == 3 and cfg.km_opt == 3 and cfg.diff_opt == 2
            and cfg.mix_isotropic == 1 and not cfg.bl_pbl_physics
            and cfg.use_theta_m == 1 and cfg.mp_physics == 18
            and cfg.time_step_sound == 4 and cfg.specified and not cfg.nested
            and cfg.moist_adv_opt == cfg.scalar_adv_opt == 1
            and cfg.h_sca_adv_order == 5 and cfg.v_sca_adv_order == 3
            and cfg.nssl_2moment_on == cfg.nssl_ccn_on == cfg.nssl_density_on == cfg.nssl_hail_on == -1
            and cfg.nssl_cccn == 0.5e9 and (cfg.nssl_alphah, cfg.nssl_alphahl) == (0., 1.)
            and cfg.h_mom_adv_order == 5 and cfg.v_mom_adv_order == 3
            and cfg.momentum_adv_opt == cfg.tke_adv_opt == 1
            and cfg.spec_zone == 1 and cfg.relax_zone == 6 and cfg.lake_state_source == "forcing"
            and cfg.sf_sfclay_physics == 5 and cfg.sf_surface_physics == 3
            and cfg.ra_physics == 4 and cfg.ra_rrtmg_variant == "rte-rrtmgp"
            and not (cfg.uh_layers or cfg.gsd_diagnostics or cfg.nssl_3moment
                     or cfg.enable_severe_diagnostics or cfg.zadvect_implicit
                     or cfg.cu_physics or cfg.nwp_diagnostics or cfg.use_adaptive_time_step))


def _mixing_parts(cfg):
    if (os.environ.get("GPUWM_LES_FAST") == "1" and getattr(cfg, "nz", None) == 80
            and _deep_child(cfg)):
        return frozenset({"SCALAR_STRESS", "ROUTES"})
    closure = getattr(cfg, "km_opt", None)
    if closure not in (2, 3) or (closure == 2 and not _km2_candidate(cfg)):
        return QUALIFIED
    if ((cfg.mp_physics != 18 and not (closure == 2 and cfg.mp_physics == 8))
            or cfg.diff_opt != 2 or cfg.bl_pbl_physics
            or not (cfg.moist_adv_opt == cfg.scalar_adv_opt == cfg.momentum_adv_opt == cfg.tke_adv_opt == 1)
            or cfg.time_step_sound != 4 and not (cfg.use_adaptive_time_step and closure == 2 and inner_nest(cfg))
            or (closure == 3 and cfg.zadvect_implicit)):
        return QUALIFIED
    # The radiation interval, the diagnostics and the droplet setting do
    # not enter these kernels.
    if closure == 2:
        # Diffusion acts on the fields at the start of the step and reads no
        # advection setting. Only the ordered transport depends on them.
        return _KM2 if vertical_transport(cfg) else _KM2 - {"ROUTES"}
    # Retain the previously qualified opt-in for km3.
    if ((cfg.nx, cfg.ny, cfg.nz) == (450, 450, 49)
            and cfg.dx == cfg.dy == 100. and cfg.dt == .4
            and not (cfg.enable_severe_diagnostics or cfg.nwp_diagnostics or cfg.gsd_diagnostics or cfg.uh_layers)):
        return _KM3
    return QUALIFIED


def _scope():
    from gpuwm.core import arwen_plus
    return (arwen_plus._OFFLINE_CHILD.get(),), card()


@by_configuration(rests_on=_scope)
def selected(part, cfg):
    """Explicit zero wins. The original scalar-stress opt-in retains its gate.

    The new parts require the measured configuration even on explicit
    request. The raw launch helpers have no configuration or automatic
    opt-in. Each caller also checks its numerical and observer gates.
    """
    if part == "DIFF6_PACK" and cfg is not None and not taper_checked(cfg):
        return False
    value = os.environ.get("GPUWM_LES_" + part)
    if value is not None:
        if value != "1":
            return False
        return cfg is None or part == "SCALAR_STRESS" or part in _qualified(cfg)
    request = os.environ.get("GPUWM_LES_FAST")
    if request is not None:
        return request == "1" and part in _qualified(cfg)
    if cfg is None or part not in _qualified(cfg):
        return False
    # Keep neighbouring storm layouts explicit even if they can use the filter alone.
    if (cfg.km_opt == 2 and cfg.nz == 64 and not _mixing_parts(cfg)
            and not (part == "DIFF6_PACK" and _storm_filter(cfg))):
        return False
    if cfg.km_opt == 3 and cfg.nz == 49:
        return False
    from gpuwm.core import regional_speed, ad_seams, launch_observer
    from gpuwm.core.storm_platform import audited_device
    from gpuwm.core.preflight import live_device_local_memory_profile

    if (not is_nest(cfg) or not regional_speed.fast_defaults_active()
            or regional_speed._mode_now() != "fast" or regional_speed.wrf_exact_requested()
            or regional_speed._adjoint_attached() or ad_seams.HANDLER is not None
            or launch_observer.OBSERVER is not None):
        return False
    return audited_device(live_device_local_memory_profile(), _AUDIT.get(part, "LES_MIXING"))


def selection_report(cfg):
    """Report the selected operators, including any individual vetoes."""
    from gpuwm.core import arwen_plus

    # The ordered stage also needs the run's own gate. Name it only when it is used.
    parts = sorted(p for p in _qualified(cfg) if selected(p, cfg)
                   and (p != "ROUTES" or arwen_plus.les_child(cfg)))
    # These are eligibility checks. A launch still checks the actual buffers.
    extra = []
    if "SCALAR_STRESS" in parts:
        if storm_operator(cfg, "TKE_DIFFUSION"):
            extra.append("TKE_DIFFUSION")
        if storm_operator(cfg, "HEAD"):
            extra.append("HEAD")
        if "MOMENTUM" in parts and storm_operator(cfg, "WIND"):
            extra.append("WIND")
        if "SCALAR_TILE" in parts and storm_operator(cfg, "BRICK"):
            extra.append("BRICK")
            # The marching form takes both launches together.
            if "TKE_DIFFUSION" in extra and storm_operator(cfg, "MARCH"):
                extra.append("MARCH")
        if (64 <= cfg.nz <= 320 and arwen_plus.moist_coordinates(cfg)
                and storm_operator(cfg, "STREAM_COLUMNS")):
            extra.append("STREAM_COLUMNS")
    report = dict(form="fast" if parts else "ordinary", parts=parts,
                  eligible_storm_operators=extra,
                  GPUWM_LES_FAST=os.environ.get("GPUWM_LES_FAST", "auto"))
    if "DIFF6_PACK" in parts and cfg.km_opt == 2:
        # The one launch of the other five rows was compared on fewer cards and compilers than the packed scalars.
        from gpuwm.core.preflight import live_device_local_memory_profile
        from gpuwm.core.storm_platform import filter_rows_off
        if off := filter_rows_off(live_device_local_memory_profile()):
            report["wind_theta_tke_filter"] = off
    return report


def storm_operator(cfg, name):
    """Honor the aggregate LES veto and each independent operator veto."""
    if (os.environ.get("GPUWM_LES_" + name, "1") != "1"
            or getattr(cfg, "mp_physics", None) not in (8, 18)
            or not _storm_nest(cfg) or os.environ.get("GPUWM_LES_ROUTES", "1") != "1"):
        return False
    if name in ("TKE_DIFFUSION", "BRICK", "HEAD", "WIND", "MARCH"):
        # These belong to the diffusion and need no ordered transport.
        return selected("SCALAR_STRESS", cfg) and mixing_eligible(cfg)
    if not selected("ROUTES", cfg):
        return False
    from gpuwm.core import arwen_plus
    return arwen_plus.les_child(cfg) and mixing_eligible(cfg)


def mixing_eligible(cfg):
    """Share the forecast-only eligibility check with the domain summary."""
    from gpuwm.core import les_mixing
    return les_mixing._eligible(cfg)


def nssl_label(run, *, checked):
    """Name the configured fast work, without probing a device to print a line.

    Preparation needs the production binding. The GS and fallout shortcuts
    also check live data on each warm step. Output calls can use other paths.
    """
    if getattr(run, "mp_physics", None) != 18:
        return ""
    # A standalone preparation has no forecast preflight profile. Reporting
    # a line must not initialize the forecast or probe for a device.
    import sys
    if "gpuwm.core.preflight" not in sys.modules:
        return ""
    from gpuwm.core import preflight, regional_speed

    if ((not checked and not preflight._LIVE_DEVICE_PROFILE) or regional_speed.wrf_exact_requested()
            or regional_speed._mode_now() != "fast"):
        return ""
    from gpuwm.core import nssl2_contract, nssl2_fast, nssl2_shape

    if not nssl2_fast.enabled():
        return ""
    # An admitted LES mix has already checked the profile. The accessor
    # also respects supplied profiles that do not populate the live cache.
    profile = preflight.live_device_local_memory_profile()
    if profile is None or profile.backend != "cuda":
        return ""
    name = "NSSL field preparation"
    if not profile.compile_platform or profile.compile_platform[0] != "120":
        return name
    if not nssl2_contract.two_moment_hail_density_config(run):
        return name
    mode = nssl2_contract.resolve_nssl2_mode_for_config(run)
    diagnostic_enabled = getattr(nssl2_fast, "diagnostic_ccn_enabled", None)
    if not mode.predicted_ccn and not (
            diagnostic_enabled and diagnostic_enabled()
            and 49 <= run.nz <= 128 and run.nssl_cccn == 0.5e9):
        return name
    if nssl2_shape.resolved_shapes(run.nssl_alphah, run.nssl_alphahl,
                                   run.nssl_icdx, run.nssl_icdxhl) != nssl2_shape.DEFAULT_SHAPES:
        return name
    warm = []
    if not run.cu_physics:
        warm.append("prepared GS")
        if run.nssl_cccn == 0.5e9 and nssl2_fast.direct_fall(run.nz):
            warm.append("direct fallout")
    if run.nssl_cccn == 0.5e9 and rte_rrtmgp(run):
        warm.append("NUCOND/scatter")
    return name + (" (" + ", ".join(warm) + " on eligible steps)" if warm else "")

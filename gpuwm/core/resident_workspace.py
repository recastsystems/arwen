"""Single-stream resident scratch for MYNN and RUC.

Use the same allocation table at admission and after attachment. Every
owner is initialized again by its ordinary producer. No pressure, soil,
moisture, radiation rate, accumulated diagnostic or checkpoint value
is released here. The previous physics theta and the carried outer
column of ww_pp remain private.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from math import prod
import os
import sys

import numpy as np

from gpuwm.core import step_scratch as slots


@dataclass(frozen=True)
class Layout:
    block: tuple
    owners: tuple
    loans: tuple
    air: tuple
    capacity: int = 0
    nssl_rows: tuple = ()
    mode: object = None
    #: Rows of the block beyond the ones :data:`step_scratch._AFTER_PHYSICS` names.
    late: tuple = ()

    def released(self):
        return {name for name, _, _ in self.block + self.loans + self.air + self.nssl_rows + self.late}


# The only face coupling users of the perturbations before the
# acoustic seed are u_pp and v_pp. Neither participates here. ru_t
# holds total water. The other four tendencies are seeded after PBL.
_MOIST_AIR = {
    "z_interface": "ph_pp", "p_interface": "w_pp",
    "theta": "th_pp", "exner": "p_pp", "rho": "p_pp_old", "dz": "al_pp",
    "temperature": "rv_t", "pressure": "rw_t", "u": "rth_t", "v": "rph_t",
}
# Coordinate coefficients and theta finish before acoustic init.
# Each scalar stage begins after acoustic finish. Microphysics, then
# HAILCAST, follow the final consumption of all the held tendencies.
_MOIST_LOANS = {
    **slots._SCALARS, **slots._OUTSIDE_RK, **slots._MICROPHYSICS,
    "smag_km": "p_pp", "smag_kh": "p_pp_old",
    "diff1_theta_work": "al_pp", "pd_scale": "al_pp",
    "moist_rq_t": "p_pp", "pd_divlow": "p_pp_old",
    "mp_theta_m_qv_before": "rph_t",
}
# Dry theta with full horizontal mixing (diff_opt 2), all on the one
# compute stream: physics -> mixing -> held sum -> stages -> microphysics.
# Both seeds of the small steps write every word of the eight
# perturbations at each stage (small_step_zero_pp_3d_fast,
# small_step_init_3d_fast), and the start of a stage writes every word of
# the five tendencies. So neither group holds a value during physics or
# mixing. The faces of this form are coupled from winds of their own, so
# u_pp and v_pp are free as well, and rth_t stays free for the number
# rates of the aerosol-aware scheme.
_DRY_AIR = {**_MOIST_AIR, "u": "u_pp", "v": "v_pp"}
# The fused mixing's ten planes, its coefficients, the filter's rows and
# the four dry mixing rates are alive together, and only until the held
# sum is formed. Each has an owner that is first written in a stage.
_DRY_LOANS = {
    **slots._SCALARS, **slots._OUTSIDE_RK, **slots._MICROPHYSICS,
    "smag_km": "p_pp", "smag_kh": "p_pp_old",
    "smag_ru": "ru_t", "smag_rv": "rv_t", "smag_rw": "rw_t", "smag_rth": "rth_t",
    "arwen_plus_phiw": "ph_pp", "arwen_plus_t12": "w_pp",
    "arwen_plus_rho3d": "th_pp", "arwen_plus_m2": "al_pp",
    "arwen_plus_m0": "acoustic_c2a", "arwen_plus_m1": "acoustic_th_pp_old",
    "arwen_plus_cx": "acoustic_cqu", "arwen_plus_cy": "acoustic_cqv",
    "arwen_plus_zfx": "rk_ru", "arwen_plus_zfy": "rk_rv",
    "diff6_x": "rk_ru_m", "diff6_y": "rk_rv_m", "diff6_z": "rk_ww_m",
    "diff6_m": "acoustic_gamma",
    "pd_scale": "al_pp", "moist_rq_t": "p_pp", "pd_divlow": "p_pp_old",
    # The layer weights die inside the preparation of the profile.
    "physics_prep_layer": "rph_t",
}
# Written after physics and read for the last time before the next one.
# The physics block has more rows than _AFTER_PHYSICS uses: these take
# what is left of it, in this order, and stay private where it is full.
_DRY_LATE = (
    "arwen_plus_fix_ru", "arwen_plus_fix_rv", "arwen_plus_fix_rw", "arwen_plus_fix_rth",
    "smag_rnc", "smag_rnwfa", "smag_rnifa", "ieva_wwe", "ieva_wwi",
    "diff6_edge_field", "diff6_edge_tend", "diff6_edge_phb",
    "hail_column_workspace", "arwen_plus_scalar_frame",
)
# The aerosol-aware microphysics follows the last stage, which was the
# last reader of the held sum and of the mixing rates of the numbers.
_AEROSOL_LOANS = {
    "mp_thompson_aero_ncten": "smag_rnc",
    "mp_thompson_aero_nwfaten": "smag_rnwfa",
    "mp_thompson_aero_nifaten": "smag_rnifa",
    "mp_thompson_aero_condensation_rate": "smag_rnr",
    "mp_thompson_aero_ni_entry": "smag_rni",
    "mp_thompson_aero_entry_density": "arwen_plus_fix_ru",
    "mp_thompson_aero_tau1_density": "arwen_plus_fix_rv",
    "mp_thompson_aero_nwfa_work_m3": "arwen_plus_fix_rw",
    "mp_thompson_aero_qcten": "arwen_plus_fix_rth",
}
_EXTRA = {
    8: slots._MIXING,
    18: slots._RESIDENT_PHASES[1],
    28: {**slots._MIXING, **_AEROSOL_LOANS},
}
_ACTIVE = ContextVar("resident_mynn_step", default=None)


def fixed_ccn(cfg):
    from gpuwm.core.nssl2_contract import DEFAULT_MODE, resolve_nssl2_mode_for_config
    return (cfg.mp_physics == 18 and cfg.nssl_ccn_on == 0
            and resolve_nssl2_mode_for_config(cfg) == replace(DEFAULT_MODE, predicted_ccn=False))


def _moist_form(cfg):
    """Moist theta on the coordinate form, as the mapped solver takes it."""
    from gpuwm.core import arwen_plus
    return (cfg.bl_mynn_version == "wrf_461" and cfg.use_theta_m and cfg.diff_opt == 1 and cfg.mp_physics in (8, 18)
            and cfg.v_sca_adv_order == cfg.v_mom_adv_order == 3
            and arwen_plus.moist_part("ARWEN_PLUS_SCALARS", cfg)
            and arwen_plus.moist_part("ARWEN_PLUS_MIXING", cfg))


def dry_form(cfg):
    """Dry theta with full horizontal mixing, every step of it on the fused launches.

    The loans follow the lifetimes of those launches. The ordinary ones
    keep other arrays from one phase to the next, so a run with one of
    these parts off is not this form.
    """
    from gpuwm.core import arwen_plus, dycore_fast
    return (cfg.mp_physics in (8, 18, 28) and not cfg.use_theta_m and cfg.diff_opt == 2
            and cfg.bl_mynn_version == "gsd_41"
            and cfg.v_sca_adv_order == cfg.v_mom_adv_order == 5
            and cfg.zadvect_implicit in (0, 1) and cfg.zadvect_implicit_variant == "wrf_471"
            and all(arwen_plus.on(part, cfg) for part in (
                "ARWEN_PLUS_MIXING", "ARWEN_PLUS_RK3_SLOW", "ARWEN_PLUS_SCALARS", "ARWEN_PLUS_ACOUSTIC"))
            and dycore_fast.slow_enabled())


def _cumulus(cfg):
    """Grell-Freitas-Li beside the aerosol-aware scheme: its columns work in the physics block (:func:`idle_block`)."""
    return (cfg.cu_physics == 3 and cfg.cu_gf_version == "gfl_873b414" and cfg.mp_physics == 28
            and not cfg.use_theta_m and not cfg.spp_conv)


def _suite(cfg):
    """The microphysics and the radiation call it is planned with, and what only that pair may turn on."""
    from gpuwm.config import radiation_scheme_ids
    from gpuwm.core import rrtmg_fast
    if radiation_scheme_ids(cfg) != (4, 4):
        return False
    if cfg.mp_physics == 28:
        # The legacy radiation borrows the physics block, one wave of
        # columns at a time. The drag, the lakes and the number rates of
        # the boundary layer work inside the physics call.
        return (cfg.thompson_version == "wrf_39_noaa" and cfg.ra_rrtmg_variant == "rrtmg_legacy"
                and cfg.mynn_sfclay_variant == "gsl_wrf39" and cfg.scalar_pblmix == 1
                and cfg.gwd_opt in (0, 3) and cfg.sf_lake_physics in (0, 1)
                and cfg.aer_opt in (0, 3) and dry_form(cfg))
    return (cfg.ra_rrtmg_variant == "rte-rrtmgp" and rrtmg_fast.enabled(rrtmgp=True)
            and not cfg.scalar_pblmix and not cfg.gwd_opt and not cfg.sf_lake_physics
            and not cfg.aer_opt
            and (dry_form(cfg) or not (cfg.zadvect_implicit or cfg.use_adaptive_time_step)))


def _nssl_mode(cfg):
    """The two modes the sixteen-row binding has: diagnosed CCN, and in the dry form the default with its own row."""
    from gpuwm.core.nssl2_contract import DEFAULT_MODE, resolve_nssl2_mode_for_config
    return fixed_ccn(cfg) or (not cfg.use_theta_m and resolve_nssl2_mode_for_config(cfg) == DEFAULT_MODE)


def supported(cfg):
    """The mapped solver in its two forms. Attachment guards belong to the caller."""
    from gpuwm.core import launch_observer, regional_speed as speed
    from gpuwm.core.physics_inventory import physics_reuses_pbl_composition
    physics = sys.modules.get("gpuwm.core.physics")
    if cfg.mp_physics == 18:
        from gpuwm.core import nssl2_shape as ns
        if (not _nssl_mode(cfg) or ns.resolved_shapes(
                cfg.nssl_alphah, cfg.nssl_alphahl, cfg.nssl_icdx, cfg.nssl_icdxhl)
                != ns.DEFAULT_SHAPES):
            return False
    elif cfg.mp_physics != 28 and (cfg.mp_physics != 8 or cfg.thompson_version != "wrf_461"):
        return False
    return (cfg.bl_pbl_physics == cfg.sf_sfclay_physics == 5
            and cfg.sf_surface_physics == 3 and cfg.num_soil_layers == 9
            and not cfg.bl_mynn_tkeadvect
            and not cfg.bl_mynn_mixscalars
            and cfg.specified and not cfg.nested and cfg.rk_ord == 3
            and cfg.moist and cfg.moist_cq
            and cfg.km_opt == 4 and not cfg.hmix_k_diag
            and not cfg.m_opt and (not cfg.mix_full_fields or not cfg.use_theta_m)
            and cfg.moist_adv_opt == cfg.scalar_adv_opt == cfg.momentum_adv_opt == 1
            and cfg.h_sca_adv_order == cfg.h_mom_adv_order == 5
            and not cfg.bldt and not cfg.umove and not cfg.vmove
            and not cfg.sf_urban_physics and not cfg.sf_surface_mosaic
            and (not cfg.cu_physics or _cumulus(cfg)) and not cfg.shcu_physics and not cfg.chem_sets
            and not cfg.dfi_opt and not cfg.madwrf_opt and not cfg.tracer_opt
            and not cfg.ifire and cfg.wind_farm_scheme == "off"
            and not cfg.obs_nudge_opt
            and cfg.physics_order == "wrf" and physics_reuses_pbl_composition(cfg)
            and (physics is None or physics.private_mynn_outputs())
            and launch_observer.OBSERVER is None and speed.fast_defaults_active()
            and speed._mode_now() == "fast" and not speed.wrf_exact_requested()
            and not speed._adjoint_attached() and speed.phy_prep_reuse_enabled("fast")
            and (_moist_form(cfg) or dry_form(cfg))
            and _suite(cfg) and cfg.icloud == cfg.icloud_bl == cfg.use_mp_re == 1
            and not cfg.cu_rad_feedback and not cfg.aer_ra_feedback
            and not cfg.oz_phys_2015 and not cfg.gsd_diagnostics
            and not any(os.environ.get(k, "").strip() for k in (
                "GPUWM_RK3_GRAPH", "GPUWM_RRTMGP_COLUMN_CHUNK", "GPUWM_MYNN_COLUMN_CHUNK",
                "GPUWM_MYNN_RADIATION_CLOUD")))


def _late_rows(items, capacity, pitch, block):
    """Free rows of the block for :data:`_DRY_LATE`; a wide array takes two neighbours."""
    known = {i for k, i in slots._AFTER_PHYSICS.items() if k not in items}
    free = set(range(capacity // pitch)) - {i for _, i, _ in block} - known
    out = []
    for name in _DRY_LATE:
        if name not in items or items[name].dtype != "float32":
            continue
        need = -(-items[name].nbytes // pitch)
        row = next((i for i in sorted(free) if free.issuperset(range(i, i + need))), None)
        if row is not None:
            free.difference_update(range(row, row + need))
            out.append((name, row, items[name].shape))
    return tuple(out)


def make_layout(items, capacity, pitch, loans, atmosphere, *, rows=(), mode=None,
                block_limit=None, late=False):
    """Return the supported views, charging every private fallback."""
    def fits(key, owner):
        return (key in items and owner in items
                and items[key].dtype == items[owner].dtype == "float32"
                and items[key].nbytes <= items[owner].nbytes)

    air = {"atmosphere/" + k: v for k, v in atmosphere.items()}
    if not all(fits(k, v) for k, v in air.items()):
        return None
    block = tuple((k, i, items[k].shape) for k, i in slots._AFTER_PHYSICS.items()
                  if k in items and k not in loans
                  and (block_limit is None or i < block_limit)
                  and items[k].dtype == "float32" and items[k].nbytes <= pitch
                  and i * pitch + items[k].nbytes <= capacity)
    if block_limit is not None and len(block) != block_limit:
        return None
    late = _late_rows(items, capacity, pitch, block) if late else ()
    placed = {k for k, _, _ in late}
    views = tuple((k, v, items[k].shape) for k, v in loans.items() if k not in placed and fits(k, v))
    roots = {v for _, v, _ in views} | set(air.values())
    roots -= {k for k, _, _ in views + block + rows + late}
    owners = tuple((k, items[k].shape) for k in sorted(roots)
                   if items[k].category == "scratch")
    return Layout(block, owners, views,
                  tuple((k, v, items[k].shape) for k, v in air.items()),
                  capacity, rows, mode, late)


def layout(cfg, items, *, capacity=0):
    """``capacity``: what else borrows the block during physics, where that is more than MYNN and the land take."""
    from gpuwm.core import child_memory as cm
    from gpuwm.core.transient_block import ALIGN
    from gpuwm.core.mynn_pbl_scratch import SLOT_ZERO_FACE
    if (not supported(cfg) or SLOT_ZERO_FACE not in items
            or "ruc/sfctmp_outputs" not in items or "ruc/sfctmp_workspace" not in items):
        return None
    x, y, z = cfg.nx, cfg.ny, cfg.nz
    pitch = cm._up(4 * (z * y * x + max(z * x, z * y, y * x)), ALIGN)
    capacity = max(capacity, cm._shared_block(cfg, items)[0])
    mode = None
    rows = ()
    if cfg.mp_physics == 18:
        from gpuwm.core.nssl2_contract import resolve_nssl2_mode_for_config
        slab = items.get("nssl2_driver_state")
        if (slab is None or slab.shape != (16, z, y, x) or slab.dtype != "float32"):
            return None
        mode = resolve_nssl2_mode_for_config(cfg)
        offsets = {**slots._NSSL_TENDENCIES, **slots._NSSL_PBL}
        rows = tuple((k, i, items[k].shape) for k, i in offsets.items()
                     if k in items and items[k].shape == (z, y, x)
                     and items[k].dtype == "float32")
    loans, air = (_MOIST_LOANS, _MOIST_AIR) if cfg.use_theta_m else (_DRY_LOANS, _DRY_AIR)
    return make_layout(items, capacity, pitch, {**_EXTRA[cfg.mp_physics], **loans}, air,
                       rows=rows, mode=mode, late=not cfg.use_theta_m)


def radiation_bytes(cfg, top_pa):
    from gpuwm.core.child_memory import _radiation
    return _radiation(cfg, top_pa, blocked=True)


def active(state):
    return _ACTIVE.get() is state


def idle_block(state):
    """The physics block for a scheme that runs between its leases during physics, or None.

    A whole domain has one by its memory plan, a window's buffer where the plan of the windows gave cumulus room in it
    (gpuwm.core.gfl_lanes.work_in_block)."""
    block = getattr(state, "_transient_block", None)
    if block is None or block.active is not None or not (block.lends_cumulus or active(state)):
        return None
    return block


def spare_block(state):
    """The physics block of a domain without such a plan, for a guest that takes no more than it has, or None.

    MYNN's split solver keeps the block for the whole run (gpuwm.core.transient_block), and between its calls nobody
    works there. Where the step's own arrays are cut from it (``keeps_views``) somebody does.
    """
    block = getattr(state, "_transient_block", None)
    if block is None or block.active is not None or block.keeps_views or not block.capacity:
        return None
    return block


@contextmanager
def step(state, *, air):
    # The number rates of the aerosol-aware scheme are formed in place,
    # with rth_t for the column mass (physics._resident_mynn_numbers).
    numbers = getattr(getattr(state, "physics", None), "mp_physics", None) == 28
    with slots.shin_step(state, air=air):
        token = _ACTIVE.set(state)
        if numbers:
            state._aerosol_resident = True
        try:
            yield
        finally:
            _ACTIVE.reset(token)
            if numbers:
                del state._aerosol_resident


def bind(state, plan, *, capacity=None):
    """Attach the priced views before the first RK or MP recording."""
    from gpuwm.core.transient_block import ALIGN
    if getattr(state, "_scratch_arena", None) is not None:
        raise ValueError("resident physics requires private scratch")
    if getattr(state, "physics", None) is not None:
        from gpuwm.core.physics import PhysicsDriver, private_mynn_outputs
        driver = state.physics
        if (not private_mynn_outputs() or type(driver) is not PhysicsDriver
                or driver.state is not state or driver.wind_farm is not None
                or any(k in vars(driver) for k in ("_couple_pbl_slot", "_run_mynn_pbl"))):
            raise ValueError("resident physics requires the original MYNN output owners")
    block = state.transient_block()
    block.lease("resident_physics", plan.capacity if capacity is None else capacity).close()
    block.keeps_views = True
    views = {}
    if plan.mode is not None:
        from gpuwm.core.nssl2_default_hooks import NSSL2ProductionBinding
        old_binding = state.physics.nssl2_binding
        if not isinstance(old_binding, NSSL2ProductionBinding) or old_binding.mode != plan.mode:
            raise ValueError("resident NSSL mode changed after pricing")
        old_binding.validate(state, old_binding.dt_s)
        slab = state._scratch["nssl2_driver_state"]
        if (slab.shape != (16, *state.p.shape) or slab.dtype != np.float32
                or not slab.flags.c_contiguous):
            raise ValueError("invalid NSSL workspace for resident step")
        for name, row, shape in plan.nssl_rows:
            views[name] = slab[row].reshape(shape)
    for name, row, shape in plan.block:
        view = slots._after_physics(state, row, shape)
        if view is None:
            raise ValueError(f"missing resident physics row for {name}")
        views[name] = view
    if plan.late:
        z, y, x = state.p.shape
        pitch = -(-4 * (z * y * x + max(z * y, z * x, y * x)) // ALIGN) * ALIGN
        for name, row, shape in plan.late:
            start, size = row * pitch, 4 * prod(shape)
            if start + size > state._transient_block.buffer.nbytes:
                raise ValueError(f"missing resident physics row for {name}")
            views[name] = state._transient_block.buffer[start:start + size].view(np.float32).reshape(shape)
    # The named allocation sites stay visible to the scratch inventory
    # audit. Do not accept an arbitrary slot from a serialized layout.
    z, y, x = state.p.shape
    u, v, w = (z, y, x + 1), (z, y + 1, x), (z + 1, y, x)
    m = state.p.shape
    factories = {
        "mynn_pbl_out_dqc": lambda: state.scratch(m, "mynn_pbl_out_dqc"),
        "mynn_pbl_out_dqi": lambda: state.scratch(m, "mynn_pbl_out_dqi"),
        "mynn_pbl_out_dqv": lambda: state.scratch(m, "mynn_pbl_out_dqv"),
        "mynn_pbl_out_dtheta": lambda: state.scratch(m, "mynn_pbl_out_dtheta"),
        "mynn_pbl_out_du": lambda: state.scratch(m, "mynn_pbl_out_du"),
        "mynn_pbl_out_dv": lambda: state.scratch(m, "mynn_pbl_out_dv"),
        "acoustic_cqu": lambda: state.scratch(u, "acoustic_cqu"),
        "acoustic_cqv": lambda: state.scratch(v, "acoustic_cqv"),
        "acoustic_cqw": lambda: state.scratch(w, "acoustic_cqw"),
        "acoustic_c2a": lambda: state.scratch(m, "acoustic_c2a"),
        "acoustic_a": lambda: state.scratch(w, "acoustic_a"),
        "acoustic_alpha": lambda: state.scratch(w, "acoustic_alpha"),
        "acoustic_gamma": lambda: state.scratch(w, "acoustic_gamma"),
        "acoustic_th_pp_old": lambda: state.scratch(m, "acoustic_th_pp_old"),
        "arwen_plus_fix_ru": lambda: state.scratch(u, "arwen_plus_fix_ru"),
        "arwen_plus_fix_rv": lambda: state.scratch(v, "arwen_plus_fix_rv"),
        "arwen_plus_fix_rw": lambda: state.scratch(w, "arwen_plus_fix_rw"),
        "arwen_plus_fix_rth": lambda: state.scratch(m, "arwen_plus_fix_rth"),
        "rk_ru": lambda: state.scratch(u, "rk_ru"),
        "rk_rv": lambda: state.scratch(v, "rk_rv"),
        "rk_ru_m": lambda: state.scratch(u, "rk_ru_m"),
        "rk_rv_m": lambda: state.scratch(v, "rk_rv_m"),
        "rk_ww_m": lambda: state.scratch(w, "rk_ww_m"),
        "smag_rnc": lambda: state.scratch(m, "smag_rnc"),
        "smag_rni": lambda: state.scratch(m, "smag_rni"),
        "smag_rnifa": lambda: state.scratch(m, "smag_rnifa"),
        "smag_rnr": lambda: state.scratch(m, "smag_rnr"),
        "smag_rnwfa": lambda: state.scratch(m, "smag_rnwfa"),
        "smag_rth": lambda: state.scratch(m, "smag_rth"),
        "smag_ru": lambda: state.scratch(u, "smag_ru"),
        "smag_rv": lambda: state.scratch(v, "smag_rv"),
        "smag_rw": lambda: state.scratch(w, "smag_rw"),
    }
    for name, shape in plan.owners:
        views[name] = factories[name]()
        if views[name].shape != shape:
            raise ValueError(f"unexpected MP28 scratch shape for {name}")

    def prefix(owner, shape):
        src = views[owner] if owner in views else getattr(state, owner)
        count = prod(shape)
        if src.dtype != np.float32 or not src.flags.c_contiguous or src.size < count:
            raise ValueError(f"invalid resident physics storage for {owner}")
        return src.reshape(-1)[:count].reshape(shape)

    for name, owner, shape in plan.loans:
        views[name] = prefix(owner, shape)
    for name, view in views.items():
        old = state._scratch.get(name)
        if old is not None and (view.shape != old.shape or view.dtype != old.dtype):
            raise ValueError(f"resident physics layout differs for {name}")
    air = {name.split("/")[1]: prefix(owner, shape) for name, owner, shape in plan.air}
    if plan.mode is None:
        state._scratch.update(views)
    else:
        # The production callbacks hold the arrays as well as the registry.
        # Keep the selector and all coefficients exactly as attached.
        from gpuwm.core.nssl2_default_hooks import make_nssl2_production_binding
        previous = state._scratch.copy()
        state._scratch.update(views)
        try:
            state.physics.nssl2_binding = make_nssl2_production_binding(
                state, old_binding.dt_s, mode=old_binding.mode,
                nssl_cccn=old_binding.nssl_cccn, shapes=old_binding.shapes)
        except Exception:
            state._scratch.clear()
            state._scratch.update(previous)
            raise
    return air

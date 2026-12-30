"""Reuse scratch after its final consumer, retaining all named arrays.

Dynamics and microphysics are ordered on the domain compute stream. The
RK stage finishes its acoustic loop before advancing the positive-definite
scalars. The next stage rebuilds the acoustic coefficients. Only after the
final scalar stage does the step epilogue run MP. RK flux means retain their own distinct slices through the final
consumption. Theta time levels, history planes and precipitation fields
are never borrowed. These are lifetime constraints in addition to the write-before-
read audit in preflight.
"""
from __future__ import annotations

import math
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np


# Simultaneously live flux arrays use distinct backings. A vertical face
# stack has room for a horizontal face only on some grids, so the view
# builder checks actual element counts.
_SCALARS = {
    "pd_fxl": "acoustic_cqu", "pd_fyl": "acoustic_cqv",
    "pd_fzl": "acoustic_cqw", "pd_fzc": "acoustic_a",
    "pd_fxc": "acoustic_alpha", "pd_fyc": "acoustic_gamma",
    "pd_scale": "acoustic_c2a", "pd_divlow": "acoustic_th_pp_old",
}
_MICROPHYSICS = {
    "mp_th": "acoustic_c2a", "mp_pii": "acoustic_cqu",
    "mp_dz8w": "acoustic_cqv", "mp_z8w": "acoustic_cqw",
    "mp_rho": "acoustic_a",
    "mp_thompson_temperature": "acoustic_alpha",
    "mp_thompson_frozen_reference_density": "acoustic_gamma",
    "mp_thompson_frozen_reference_temperature": "acoustic_th_pp_old",
    "mp_thompson_rain_reference_density": "smag_rqv",
    "mp_thompson_snow_melt_marker": "smag_rqc",
    "mp_thompson_graupel_melt_marker": "smag_rqr",
    "mp_thompson_snow_velocity_boost": "smag_rqi",
    "mp_thompson_graupel_number_shadow": "smag_rqs",
}
# The MYNN A-grid outputs are dead once couple_ysu_tendencies
# has produced the held, mass-coupled tendencies. Smagorinsky is
# prepared afterwards (dycore.step), before entering RK.
_MIXING = {
    "smag_rqv": "mynn_pbl_out_dqv", "smag_rqc": "mynn_pbl_out_dqc",
    "smag_rqi": "mynn_pbl_out_dqi", "smag_rqs": "mynn_pbl_out_dtheta",
    "smag_rqr": "mynn_pbl_out_du", "smag_rqg": "mynn_pbl_out_dv",
}
# NSSL gathers its 16 concentrations from prognostics in the epilogue
# (nssl2_driver_support.gather_initialize_and_sediment). By then all held
# scalar diffusion tendencies have been consumed. The driver binding keeps
# the original tensor and every tendency gets one different contiguous row.
_NSSL_TENDENCIES = {"smag_r" + name: i for i, name in enumerate((
    "qv", "qc", "qr", "qi", "qs", "qg", "qh", "qndrop",
    "qnr", "qni", "qns", "qng", "qnh", "qnn", "qvolg", "qvolh"))}


# The six PBL outputs are live only through PBL coupling, before the
# held mixing tendencies. NSSL overwrites all 16 planes after RK.
_NSSL_PBL = {key: i for i, key in enumerate(_MIXING.values())}

# These stages are disjoint from the RK tendencies. The stage prologue
# clears or seeds all five tendencies *after* non-MP physics; the diagnostic
# consumes the final fields after the last RK update (dycore.step).
_OUTSIDE_RK = {
    "physics_qtot": "ru_t",
    "hail_temperature": "ru_t", "hail_height": "rv_t",
    "hail_density": "rw_t", "hail_column_workspace": "rph_t",
    "refl_t": "rth_t",
}


# The transient block is used during physics.compute, before
# prepare_fixed_tendencies and the three RK stages, on the same stream.
# Each entry here has a fixed offset in the *existing* block. Reserve no
# new memory. The original slice retains its backing should the block grow.
# An acoustic coefficient may then also serve a scalar flux and finally
# a microphysics temporary. No two RK arrays here overlap.
_AFTER_PHYSICS = {key: i for i, key in enumerate((
    "acoustic_cqu", "acoustic_cqv", "acoustic_cqw", "acoustic_c2a",
    "acoustic_a", "acoustic_alpha", "acoustic_gamma", "acoustic_th_pp_old",
    "rk_ru", "rk_rv", "rk_ww", "rk_ru_m", "rk_rv_m", "rk_ww_m",
    "smag_ru", "smag_rv", "smag_rw", "smag_rth", "smag_rni", "smag_rnr",
    "smag_km", "smag_kh", "diff1_theta_work", "diff6_m",
    "moist_rq_t", "moist_pd_q0", "diff6_x", "diff6_y", "diff6_z",
))}


# Optional spill space after the MYNN block on a deep NSSL domain.
_LAND_WORK = {_AFTER_PHYSICS[key]: i for i, key in enumerate((
    "rk_rv_m", "rk_ww_m", "smag_ru", "smag_rv", "smag_rw", "smag_rth",
    "smag_km", "smag_kh",
))}


def _disjoint(left, right):
    return (left.data.ptr + left.nbytes <= right.data.ptr
            or right.data.ptr + right.nbytes <= left.data.ptr)


def _land_work(state, index, pitch, size, shape):
    """Use an idle full-width RUC SFCTMP work stack on this stream.

    This is the unnamed, uninitialized scratch allocation only, never
    flags, outputs, the pointer table or any of the cached land state.
    Its lifetime ends at ruc_fused.step's epilogue on the same stream.
    Fixed offsets independent of the MYNN block's capacity prevent a
    later allocation choosing an already occupied slice.
    """
    if index not in _LAND_WORK or "nssl2_driver_state" not in state._scratch:
        return None
    import sys
    mod = sys.modules.get("gpuwm.core.ruc_gpu")
    cache = getattr(mod, "_SFCTMP_SCRATCH", None)
    if not cache:
        return None
    import cupy as cp
    _, ny, nx = state.p.shape
    key = (int(state.p.device.id), cp.cuda.get_current_stream().ptr, ny * nx, 9)
    record = cache.get(key)
    if not isinstance(record, tuple) or not record:
        return None
    storage = record[0]
    offset = _LAND_WORK[index] * pitch
    if (not isinstance(storage, cp.ndarray) or storage.dtype != np.float32
            or storage.ndim != 1 or not storage.flags.c_contiguous
            or offset + size > storage.nbytes
            or not _disjoint(storage, state._transient_block.buffer)
            or not _disjoint(storage, state._scratch["nssl2_driver_state"])):
        return None
    return storage[offset // 4:(offset + size) // 4].reshape(shape)


# The nine-soil fused RUC driver fills the first hundred rows of scalar
# inputs/work and six soil profiles starting at row 168, after 45 rows
# of soil inputs beginning at row 123. These intervals do not include
# the pointer lists, status words or any driver-owned prognostic.
_RUC_DRIVER_ROWS = {_AFTER_PHYSICS[k]: row for k, row in (
    ("rk_ww", 0), ("rk_ru_m", 50), ("rk_ww_m", 123), ("rk_rv_m", 173))}


def _ruc_driver_work(state, index, size, shape):
    """For the resident child only, after RUC commit on this stream."""
    import sys
    row = _RUC_DRIVER_ROWS.get(index)
    if (row is None or "smag_km" not in state._scratch
            or state._scratch["smag_km"] is not getattr(state, "p_pp", None)):
        return None
    mod = sys.modules.get("gpuwm.core.ruc_fused")
    cache = getattr(mod, "_WORKSPACES", None)
    if not cache:
        return None
    import cupy as cp
    from gpuwm.core.transient_block import ALIGN
    nz, ny, nx = state.p.shape
    key = (int(state.p.device.id), (ny, nx), 9, cp.cuda.get_current_stream().ptr)
    storage = getattr(cache.get(key), "storage", None)
    if (nz != 49 or not isinstance(storage, cp.ndarray) or storage.dtype != np.float32
            or storage.shape != (223, ny * nx) or not storage.flags.c_contiguous
            or not _disjoint(storage, state._transient_block.buffer)
            or not _disjoint(storage, state._scratch["nssl2_driver_state"])):
        return None
    base = 123 if row >= 123 else 0
    first = -(-(base * ny * nx * 4) // ALIGN) * ALIGN
    pitch = -(-(50 * ny * nx * 4) // ALIGN) * ALIGN
    start = first + (0 if row == base else pitch)
    stop = (223 if base else 100) * ny * nx * 4
    if size > pitch or start + size > stop:
        return None
    return storage.reshape(-1)[start // 4:(start + size) // 4].reshape(shape)


def _after_physics(state, index, shape):
    from gpuwm.core.transient_block import ALIGN
    block = getattr(state, "_transient_block", None)
    if block is None or block.active is not None or block.buffer is None:
        return None
    nz, ny, nx = state.p.shape
    # At most one extra staggered plane, along any of the three axes.
    largest = nz * ny * nx + max(nz * ny, nz * nx, ny * nx)
    pitch = -(-(largest * 4) // ALIGN) * ALIGN
    offset = index * pitch
    size = math.prod(shape) * 4
    if size > pitch:
        return None
    if offset + size > block.capacity:
        view = _ruc_driver_work(state, index, size, shape)
        if view is not None:
            return view
        return _land_work(state, index, pitch, size, shape)
    # The slot keeps the view for the run, and the view keeps the buffer on the card.
    block.keeps_views = True
    return block.buffer[offset:offset + size].view(np.float32).reshape(shape)


def borrow_step_scratch(state, slot, shape, dtype):
    """A contiguous prefix of an already allocated, currently dead array."""
    source = _SCALARS.get(slot) or _MICROPHYSICS.get(slot)
    row = _NSSL_TENDENCIES.get(slot)
    index = _AFTER_PHYSICS.get(slot)
    outside = _OUTSIDE_RK.get(slot)
    pbl = _NSSL_PBL.get(slot)
    if source is None and row is None and index is None and outside is None and pbl is None:
        return None
    mp = getattr(getattr(state, "physics", None), "mp_physics", None)
    if mp not in (8, 18) or dtype != np.float32:
        return None
    if outside is not None and mp != 18:
        return None
    if pbl is not None:
        if mp != 18:
            return None
        row = pbl
    if row is not None:
        if mp == 18:
            source = "nssl2_driver_state"
        else:
            source = _MIXING.get(slot)
            row = None
            if source is None:
                return None
    elif slot.startswith("mp_thompson_") and mp != 8:
        return None

    from gpuwm.core import regional_speed
    if not regional_speed.fast_defaults_active() or regional_speed._adjoint_attached():
        return None
    if index is not None:
        return _after_physics(state, index, shape)
    buf = (getattr(state, outside, None) if outside is not None
           else state._scratch.get(source))
    if buf is None or buf.dtype != dtype or not buf.flags.c_contiguous:
        return None
    if row is not None:
        if buf.shape != (len(_NSSL_TENDENCIES), *shape):
            return None
        return buf[row]
    count = math.prod(shape)
    if buf.size < count:
        return None
    return buf.reshape(-1)[:count].reshape(shape)


# Resident child only. The state constructor creates hail buffers before
# attaching physics. The MP18 binding also allocates its three outputs
# before state.physics exists. Rebind once, after any restart has finished
# writing, while no CUDA graph can yet hold the old pointers.
_RESIDENT_PHASES = (
    {"physics_prep_layer": "rv_t"},
    {"nssl2_fused_temperature": "ru_t", "nssl2_primary_ice_target": "rv_t",
     "nssl2_nucond_ss": "rw_t", "mp_theta_m_qv_before": "rph_t"},
    {k: v for k, v in _OUTSIDE_RK.items() if k.startswith("hail_")},
)


# These owners have no input values at the start of the RK loop.
# stage_fluxes, sumflux and the CQ and acoustic coefficient producers
# seed them after PhysicsDriver.compute has returned. The previous
# physics theta survives into RK and is deliberately NOT in this list.
_SHIN_AIR = {
    "theta": "rk_ru", "exner": "rk_rv", "z_interface": "rk_ww",
    "u": "rk_ru_m", "v": "rk_rv_m", "p_interface": "rk_ww_m",
    "temperature": "acoustic_cqu", "pressure": "acoustic_cqv",
    "rho": "acoustic_cqw", "dz": "acoustic_c2a",
}
_AIR = ContextVar("resident_shin_atmosphere", default=None)


def shin_air_bytes(cfg, items, aliases):
    """Overlap only complete FP32 destinations with independent RK slots."""
    if cfg.umove or cfg.vmove or cfg.bldt or cfg.shcu_physics or cfg.cu_physics:
        return 0
    total = 0
    for field, owner in _SHIN_AIR.items():
        air = items.get("atmosphere/" + field)
        rk = items.get(owner)
        if (rk is None or air is None or owner in aliases
                or rk.dtype != "float32" or air.dtype != "float32"
                or air.nbytes > rk.nbytes):
            return 0
        total += air.nbytes
    return total


def bind_shin_air(state):
    """After frame zero or restore, allocate the ordinary RK owners once."""
    z, y, x = state.p.shape
    u, v, w = (z, y, x + 1), (z, y + 1, x), (z + 1, y, x)
    owners = {
        "rk_ru": state.scratch(u, "rk_ru"),
        "rk_rv": state.scratch(v, "rk_rv"),
        "rk_ww": state.scratch(w, "rk_ww"),
        "rk_ru_m": state.scratch(u, "rk_ru_m"),
        "rk_rv_m": state.scratch(v, "rk_rv_m"),
        "rk_ww_m": state.scratch(w, "rk_ww_m"),
        "acoustic_cqu": state.scratch(u, "acoustic_cqu"),
        "acoustic_cqv": state.scratch(v, "acoustic_cqv"),
        "acoustic_cqw": state.scratch(w, "acoustic_cqw"),
        "acoustic_c2a": state.scratch(state.p.shape, "acoustic_c2a"),
    }
    views = {}
    for name, key in _SHIN_AIR.items():
        a = owners[key]
        shape = w if name.endswith("_interface") else state.p.shape
        n = math.prod(shape)
        if a.dtype != np.float32 or not a.flags.c_contiguous or a.size < n:
            raise ValueError(f"invalid {key} storage for resident {name}")
        for prior in views.values():
            disjoint = (not np.shares_memory(a, prior) if isinstance(a, np.ndarray)
                        else _disjoint(a, prior))
            if not disjoint:
                raise ValueError(f"overlap in resident atmosphere owner {key}")
        views[name] = a.reshape(-1)[:n].reshape(shape)
    return views


@contextmanager
def shin_step(state, *, air):
    """Give only the initial fused preparation this step's RK storage."""
    from gpuwm.core.rrtmgp import resident_step
    with resident_step(state):
        token = _AIR.set((state, air))
        try:
            yield
        finally:
            _AIR.reset(token)


def take_shin_air(state):
    entry = _AIR.get()
    if entry is not None and entry[0] is state:
        _AIR.set(None)
        return entry[1]
    return None


def shin_epilogue_layout(cfg, items):
    """Prefix loans for a priced single-card Shin-Hong child, after RK.

    The surface and PBL schemes lend nothing here. At the end of the
    microphysics call moist_physics_finish consumes the vapour snapshot.
    Only then may HAILCAST use rph_t. Hail returns before severe diagnostics
    use rw_t. The next stage recreates all four tendency arrays.
    """
    from gpuwm.core import launch_observer
    if (not cfg.specified or cfg.nested or cfg.chem_sets or cfg.dfi_opt
            or cfg.madwrf_opt or cfg.tracer_opt or cfg.rk_ord != 3
            or cfg.diff_opt != 1 or cfg.km_opt != 4 or not cfg.moist_cq
            or launch_observer.OBSERVER is not None):
        return ()
    slots = {"mp_theta_m_qv_before": "rph_t", **_RESIDENT_PHASES[2]}
    # A fixed-width HAILCAST column workspace can exceed rph_t on small
    # grids. Keep that allocation private without losing the other loans.
    return tuple((slot, owner, tuple(items[slot].shape))
                 for slot, owner in slots.items()
                 if slot in items and owner in items
                 and items[slot].nbytes <= items[owner].nbytes
                 and items[slot].dtype == items[owner].dtype == "float32")


def bind_shin_epilogue(state, layout):
    """After restore, before any graph, change only rebuilt scratch views."""
    views = {}
    for slot, owner, shape in layout:
        src = getattr(state, owner)
        old = state._scratch.get(slot)
        size = math.prod(shape)
        if (src.dtype != np.float32 or not src.flags.c_contiguous or src.size < size
                or (old is not None and (old.shape != shape or old.dtype != src.dtype))):
            raise ValueError(f"resident storage differs from the priced {slot} layout")
        views[slot] = src.reshape(-1)[:size].reshape(shape)
    state._scratch.update(views)


def shin_scalar_layout(cfg, items):
    """Use the same pre/post-acoustic boundaries as prepare_resident_nssl.

    The fixed horizontal diffusion coefficient and coordinate theta
    are finished before the first acoustic seed. Later stages add the
    held tendencies, not the coefficients. Each scalar pass starts
    after the acoustic finish and before the next seed. Do not lend
    ww_pp, whose outer column carries across steps.
    """
    if (cfg.diff_opt != 1 or cfg.km_opt != 4 or cfg.moist_adv_opt != 1
            or cfg.hmix_k_diag or cfg.m_opt or cfg.cu_physics or cfg.shcu_physics):
        return ()
    owners = {"smag_km": "p_pp", "smag_kh": "p_pp_old",
              "moist_rq_t": "p_pp", "pd_divlow": "p_pp_old", "pd_scale": "al_pp"}
    return tuple((k, owner, tuple(items[k].shape)) for k, owner in owners.items()
                 if k in items and owner in items and items[k].shape == items[owner].shape
                 and items[k].dtype == items[owner].dtype == "float32")


def shin_nssl_layout(items):
    """The three production hooks use independent, completed RK tendencies."""
    views = []
    for slot, owner in _RESIDENT_PHASES[1].items():
        if not slot.startswith("nssl2_"):
            continue
        target, source = items.get(slot), items.get(owner)
        if (target is None or source is None or target.dtype != "float32"
                or source.dtype != "float32" or source.nbytes < target.nbytes):
            return ()
        views.append((slot, owner, tuple(target.shape)))
    return tuple(views)


def bind_shin_nssl(state, layout):
    """Rebind after restore, including the pointers cached by the MP18 hooks."""
    from gpuwm.core.nssl2_default_hooks import (
        NSSL2ProductionBinding, make_nssl2_production_binding)
    from gpuwm.core.nssl2_contract import DEFAULT_MODE

    driver = state.physics
    old = driver.nssl2_binding
    if not isinstance(old, NSSL2ProductionBinding) or old.mode != DEFAULT_MODE:
        raise ValueError("resident Shin-Hong requires the priced NSSL2 binding")
    old.validate(state, old.dt_s)
    previous = {name: state._scratch[name] for name, _, _ in layout}
    bind_shin_epilogue(state, layout)
    try:
        driver.nssl2_binding = make_nssl2_production_binding(
            state, old.dt_s, mode=old.mode, nssl_cccn=old.nssl_cccn, shapes=old.shapes)
    except Exception:
        state._scratch.update(previous)
        raise


def _phase_views(state, *, les=False):
    # physics_qtot uses ru_t and refl_t uses rth_t on either side of RK.
    # The NSSL solve precedes hail.update, which fetches the named arrays
    # afresh. Neither phase reads the five completed RK tendencies.
    views = {}
    for slots in _RESIDENT_PHASES:
        for name, owner in slots.items():
            old = state._scratch.get(name)
            if old is None and name not in ("mp_theta_m_qv_before", "physics_prep_layer"):
                continue
            shape = old.shape if old is not None else state.p.shape
            src = getattr(state, owner, None)
            size = math.prod(shape)
            # HAILCAST has seven stacks of up to 32768 columns, wider
            # than the RK plane on a 450 x 450 nest. Its existing private
            # workspace can stay in place without losing the other loans.
            if (les and name == "hail_column_workspace" and src is not None
                    and size > src.size):
                continue
            if (src is None or src.dtype != np.float32 or not src.flags.c_contiguous
                    or size > src.size or (old is not None and old.dtype != src.dtype)):
                return {}
            views[name] = src.reshape(-1)[:size].reshape(shape)
    return views


def fixed_ccn_workspace(cfg):
    """Only the standard MYNN two-moment layout with diagnosed CCN.

    The gather still owns all sixteen rows, including the diagnosed
    number row. Do not enable the predicted-CCN kernels or discard QNN.
    """
    from dataclasses import replace
    from gpuwm.core import nssl2_contract as contract, nssl2_shape as shapes

    if (cfg.mp_physics == 18 and cfg.bl_pbl_physics == 5 and cfg.nssl_ccn_on == 0
            and shapes.resolved_shapes(cfg.nssl_alphah, cfg.nssl_alphahl,
                                       cfg.nssl_icdx, cfg.nssl_icdxhl) == shapes.DEFAULT_SHAPES):
        mode = contract.resolve_nssl2_mode_for_config(cfg)
        if mode == replace(contract.DEFAULT_MODE, predicted_ccn=False):
            return mode
    return None


def prepare_resident_nssl(state, cfg) -> bool:
    """Set up the offline resident MP18 child after attach and restore."""
    from gpuwm.core import arwen_plus, regional_speed
    import os
    les = (os.environ.get("GPUWM_LES_LATE_NSSL", "1") == "1"
           and arwen_plus.les_child(cfg)
           and arwen_plus.moist_part("ARWEN_PLUS_SCALARS", cfg)
           and arwen_plus.moist_part("ARWEN_PLUS_RK3_SLOW", cfg))
    if (cfg.mp_physics != 18 or not cfg.specified or cfg.nested
            or not cfg.use_theta_m or cfg.use_adaptive_time_step
            or cfg.sf_sfclay_physics != 5 or cfg.bl_mynn_mixscalars
            or cfg.sf_urban_physics or cfg.sf_surface_mosaic
            or (cfg.bl_pbl_physics != 5 and not les) or cfg.sf_surface_physics != 3
            or cfg.cu_physics or cfg.shcu_physics or cfg.chem_sets
            or getattr(state, "_scratch_arena", None) is not None
            or not regional_speed.fast_defaults_active()
            or regional_speed._adjoint_attached()):
        return False
    import cupy as cp
    from gpuwm.core.nssl2_default_hooks import (
        NSSL2ProductionBinding, make_nssl2_production_binding)
    from gpuwm.core.nssl2_contract import DEFAULT_MODE
    from tilestream.device_window import _rejoin_zeros

    driver = state.physics
    binding = getattr(driver, "nssl2_binding", None)
    if not isinstance(binding, NSSL2ProductionBinding):
        return False
    expected = fixed_ccn_workspace(cfg) if getattr(cfg, "nssl_ccn_on", -1) == 0 else DEFAULT_MODE
    if binding.mode != expected:
        return False
    binding.validate(state, binding.dt_s)
    views = _phase_views(state, les=les)
    if not views:
        return False
    if (cfg.km_opt == 4 and cfg.diff_opt == 1 and not cfg.hmix_k_diag
            and not cfg.m_opt and cfg.nz == 49 and cfg.num_soil_layers == 9):
        # The fixed horizontal coefficients and theta work have their
        # last readers before the first acoustic initialization. That
        # launch initializes all three mass perturbations anew. Never
        # borrow ww_pp, which carries its boundary across steps.
        views.update(smag_km=state.p_pp, smag_kh=state.p_pp_old,
                     diff1_theta_work=state.al_pp)
        # scalar_pack consumes the saved flux means after the finish
        # kernel has read the acoustic perturbations. These three work
        # volumes are complete writes on each stage. pd_scale also backs
        # the earlier theta mixing workspace, separate from km and kh.
        if cfg.moist_adv_opt == 1:
            views.update(moist_rq_t=state.p_pp, pd_divlow=state.p_pp_old,
                         pd_scale=state.al_pp)
    if les:
        # The two horizontal coefficients expire before the acoustic
        # initialization. The three scalar work rows begin after its
        # finish. The vertical pair and the held TKE source stay private.
        # None of these rows depends on RUC's fixed 49-level layout.
        views.update(smag_km=state.p_pp, smag_kh=state.p_pp_old,
                     moist_rq_t=state.p_pp, pd_divlow=state.p_pp_old,
                     pd_scale=state.al_pp)
    state._scratch.update(views)
    driver.nssl2_binding = make_nssl2_production_binding(
        state, binding.dt_s, mode=binding.mode,
        nssl_cccn=binding.nssl_cccn, shapes=binding.shapes)
    del binding
    _rejoin_zeros(driver, cfg, cp)
    # HAILCAST's absent-species input is read-only. With no cumulus
    # scheme rqv is a structural zero too. Preserve even a negative zero.
    hail = state._scratch.get("hail_zero")
    quiet = getattr(driver.cumulus_tendencies, "rqv", None)
    if (isinstance(hail, cp.ndarray) and isinstance(quiet, cp.ndarray)
            and hail.shape == quiet.shape and quiet.flags.c_contiguous
            and hail.dtype == quiet.dtype == cp.float32
            and not bool(cp.any(quiet.view(cp.uint32)))
            and not bool(cp.any(hail.view(cp.uint32)))):
        state._scratch["hail_zero"] = quiet.view()
    del hail
    cp.get_default_memory_pool().free_all_blocks()
    return True

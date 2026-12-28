"""Single-stream storage for the moist Thompson aerosol-aware step.

A layout is made from the same item sizes used for admission. Bind only
after restore and analysis output, before any step capture. Tile replicas
and unpriced runs keep ordinary independent allocations.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
from math import prod
import os
import sys

import numpy as np

from gpuwm.core import step_scratch as slots


def supported(cfg):
    """Additional restrictions on the legacy MP28 child contract."""
    from gpuwm.core import arwen_plus, launch_observer
    from gpuwm.core.physics_inventory import physics_reuses_pbl_composition
    physics = sys.modules.get("gpuwm.core.physics")
    return ((physics is None or physics.private_mynn_outputs())
            and cfg.use_theta_m == 1 and cfg.diff_opt == 1 and cfg.rk_ord == 3
            and not cfg.zadvect_implicit and not cfg.bldt
            and not cfg.umove and not cfg.vmove and not cfg.aer_opt
            and not cfg.sf_lake_physics and not cfg.gwd_opt and not cfg.tke_budget
            and not cfg.madwrf_opt and not cfg.tracer_opt and not cfg.spp_lsm
            and not cfg.cycling and not cfg.sst_update and not cfg.fractional_seaice
            and cfg.icloud == cfg.icloud_bl == cfg.use_mp_re == cfg.isfflx == 1
            and launch_observer.OBSERVER is None and physics_reuses_pbl_composition(cfg)
            and not arwen_plus.requested()
            and not os.environ.get("GPUWM_RK3_GRAPH", "").strip())


# Physics returns before the first fixed-tendency producer. Six other
# scalar tendencies are the MYNN A-grid outputs through coupling. None
# of these nine mixing arrays can itself live inside the physics lease.
_AIR = {
    "theta": "smag_ru", "exner": "smag_rv", "p_interface": "smag_rw",
    "z_interface": "rph_t", "u": "smag_rnr", "v": "smag_rni",
    "rho": "smag_rnc", "dz": "smag_rnwfa", "pressure": "smag_rnifa",
    "temperature": "smag_rth",
}

# WRF39 initializes every accumulator, entry snapshot and fall reference
# before use. Scalar transport has consumed *all* fixed tendencies by
# then. Never include the precipitation, optical or reflectivity outputs.
_EXTRA = {
    "mp_thompson_aero_ncten": "smag_rnc",
    "mp_thompson_aero_nwfaten": "smag_rnwfa",
    "mp_thompson_aero_nifaten": "smag_rnifa",
    "mp_thompson_aero_entry_density": "smag_ru",
    "mp_thompson_aero_tau1_density": "smag_rv",
    "mp_thompson_aero_nwfa_work_m3": "smag_rw",
    "mp_thompson_aero_qcten": "smag_rth",
    "mp_thompson_aero_condensation_rate": "smag_rnr",
    "mp_thompson_aero_ni_entry": "smag_rni",
}


@dataclass(frozen=True)
class Layout:
    block: tuple
    owners: tuple
    loans: tuple
    air: tuple

    def released(self):
        return {name for name, _, _ in self.block + self.loans + self.air}


def layout(items, capacity, pitch):
    """The first ten disjoint rows have no consumers during physics."""
    block = tuple((name, row, items[name].shape)
                  for name, row in slots._AFTER_PHYSICS.items()
                  if row < 10 and name in items
                  and items[name].nbytes <= pitch
                  and row * pitch + items[name].nbytes <= capacity)
    # A mass-grid perturbation is seeded from scratch after fixed mixing.
    # The scalar tendency is consumed after the acoustic finish. ww_pp
    # carries a boundary value to the next step and is never available.
    # Diffusion's four work arrays die before the first acoustic stage.
    # The three mean fluxes are zeroed or seeded on its first substep.
    # No saved flux crosses this boundary. The positive-definite base and
    # coordinate temperature occupy al_pp on opposite sides of acoustics.
    loans = {**slots._MIXING, **slots._SCALARS, **slots._OUTSIDE_RK,
             **slots._MICROPHYSICS, **_EXTRA,
             "mp_theta_m_qv_before": "rph_t", "smag_km": "p_pp",
             "smag_kh": "p_pp_old", "diff1_theta_work": "al_pp",
             "moist_rq_t": "p_pp", "moist_pd_q0": "al_pp",
             "diff6_x": "rk_ru_m", "diff6_y": "rk_rv_m",
             "diff6_z": "rk_ww_m", "diff6_m": "acoustic_gamma"}
    air = {"atmosphere/" + name: owner for name, owner in _AIR.items()}

    def fits(name, owner):
        return (name in items and owner in items
                and items[name].nbytes <= items[owner].nbytes
                and items[name].dtype == items[owner].dtype == "float32")

    if len(block) != 10 or not all(fits(k, v) for k, v in air.items()):
        return None
    views = tuple((k, v, items[k].shape) for k, v in loans.items() if fits(k, v))
    roots = {v for _, v, _ in views} | set(air.values())
    roots -= {k for k, _, _ in views + block}
    owners = tuple((name, items[name].shape) for name in sorted(roots)
                   if items[name].category == "scratch")
    return Layout(block, owners, views,
                  tuple((k, v, items[k].shape) for k, v in air.items()))


def estimate(cfg, old, items):
    """Reconcile the existing child account with this binding."""
    from gpuwm.core.child_memory import _up, _MIB, _POOL_BIN
    from gpuwm.core.transient_block import ALIGN

    x, y, z = cfg.nx, cfg.ny, cfg.nz
    n = x * y
    pitch = _up(4 * (n * z + max(n, x * z, y * z)), ALIGN)
    plan = layout(items, old.shared_block_bytes, pitch)
    if plan is None or "mynn_scalar/local_diffusion_peak" not in items:
        return None
    mass = _up(4 * n * z)
    # The moist preparation writes its interface pressure directly.
    # Leave a charge for any other unrecognized scratch or transient.
    saved = sum(_up(items[name].nbytes) for name in plan.released()
                if not name.startswith("atmosphere/"))
    if "physics_prep_layer" in items:
        saved += _up(items["physics_prep_layer"].nbytes)
    air = sum(_up(items[name].nbytes) for name, _, _ in plan.air)
    # Count both banks of six coupled rates through replacement, plus
    # old and new number rates and all the local scalar column scratch.
    from gpuwm.core.mynn_pbl_scratch import SLOT_ZERO_FACE
    width = items[SLOT_ZERO_FACE].shape[0] // (z + 1)
    fresh = sum(_up(i.nbytes) for k, i in items.items()
                if k.startswith("pbl_tendencies/"))
    # The separate face kernel consumes a fresh pair of mass-grid winds.
    # MP28 does not take the pre-acoustic wind loan of the mapped suite.
    fresh += 2 * mass
    numbers = 8 * mass + _up(4 * ((8 * z + 2) * width + 1)) + 4096
    return replace(old, aerosol_layout=plan,
                   backing_bytes=old.backing_bytes - saved,
                   ordinary=old.ordinary - saved - air - old.pbl_workspace_bytes
                   + numbers + fresh,
                   pbl_workspace_bytes=numbers + fresh,
                   radiation=old.radiation - saved - air,
                   history=old.history - saved, checkpoint=old.checkpoint - saved,
                   reserve=max(old.reserve, _up(max(5 * pitch, 256 * _MIB), _POOL_BIN)))


def bind(state, estimate):
    """Attach the priced views before the first RK or MP recording."""
    plan = estimate.aerosol_layout
    if getattr(state, "_scratch_arena", None) is not None:
        raise ValueError("resident MP28 requires private scratch")
    if getattr(state, "physics", None) is not None:
        from gpuwm.core.physics import PhysicsDriver, private_mynn_outputs
        driver = state.physics
        if (not private_mynn_outputs() or type(driver) is not PhysicsDriver
                or driver.state is not state or driver.wind_farm is not None
                or any(k in vars(driver) for k in ("_couple_pbl_slot", "_run_mynn_pbl"))):
            raise ValueError("resident MP28 requires the original MYNN output owners")
    state.transient_block().lease("resident_mp28", estimate.shared_block_bytes).close()
    views = {}
    for name, row, shape in plan.block:
        view = slots._after_physics(state, row, shape)
        if view is None:
            raise ValueError(f"missing resident MP28 row for {name}")
        views[name] = view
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
            raise ValueError(f"invalid resident MP28 storage for {owner}")
        return src.reshape(-1)[:count].reshape(shape)

    for name, owner, shape in plan.loans:
        views[name] = prefix(owner, shape)
    for name, view in views.items():
        old = state._scratch.get(name)
        if old is not None and (view.shape != old.shape or view.dtype != old.dtype):
            raise ValueError(f"resident MP28 layout differs for {name}")
    air = {name.split("/")[1]: prefix(owner, shape) for name, owner, shape in plan.air}
    state._scratch.update(views)
    return air


@contextmanager
def step(state, *, air):
    """Limit private MYNN rate reuse to a step, never the checkpoint."""
    with slots.shin_step(state, air=air):
        state._aerosol_resident = True
        try:
            yield
        finally:
            del state._aerosol_resident

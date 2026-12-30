"""Single-stream storage for the moist Thompson aerosol-aware step.

A layout is made from the same item sizes used for admission. Bind only
after restore and analysis output, before any step capture. Tile replicas
and unpriced runs keep ordinary independent allocations.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import os
import sys


from gpuwm.core import step_scratch as slots
from gpuwm.core.resident_workspace import Layout, make_layout, bind as bind_layout


def _one_form(cfg):
    """All steps ordinary, or all of them joined: the loans below hold for either.

    The joined launches finish every array they lend at the same point of the step as the ordinary ones: the
    coefficients and the filter's rows before the first small step, the held mixing rates with the last scalar
    stage.  A run with some of the parts was never compared."""
    from gpuwm.core import arwen_plus
    parts = [arwen_plus.moist_part(part, cfg) for part in (*arwen_plus.DYNAMICS, "ARWEN_PLUS_LAND")]
    with arwen_plus.in_nest(cfg):
        return all(parts) if arwen_plus.requested() else not any(parts)


def supported(cfg):
    """Additional restrictions on the legacy MP28 child contract."""
    from gpuwm.core import launch_observer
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
            and _one_form(cfg)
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


def layout(items, capacity, pitch):
    """The first ten disjoint rows have no consumers during physics."""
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
    return make_layout(items, capacity, pitch, loans, _AIR, block_limit=10)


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
    return bind_layout(state, estimate.aerosol_layout)


@contextmanager
def step(state, *, air):
    """Limit private MYNN rate reuse to a step, never the checkpoint."""
    with slots.shin_step(state, air=air):
        state._aerosol_resident = True
        try:
            yield
        finally:
            del state._aerosol_resident

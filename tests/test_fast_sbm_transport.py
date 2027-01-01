"""The spectral bins' transport behind the stages (gpuwm/core/fast_sbm_transport.py) writes the words of the ordinary route.

The breakages these prevent: a bin that takes its neighbour's values or rates in a group, a stage run with another stage's
fluxes, a boundary row taken twice or not at all, a block left out within reach of a cell that holds something, a route that is taken where it does not hold the options, and a memory plan
that prices the time-t copies such a run does not have.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from conftest import requires_gpu
from gpuwm.config import RunConfig

COORDINATE = dict(diff_opt=1, km_opt=4, v_sca_adv_order=3)
REAL_SPACE = dict(diff_opt=2, km_opt=4, bl_pbl_physics=5, v_sca_adv_order=5)
MOIST = dict(REAL_SPACE, use_theta_m=1, v_sca_adv_order=3)             # a WRF namelist that leaves use_theta_m out


def options(**changes):
    return {**dict(moist=True, mp_physics=30, specified=True, nested=False, spec_zone=1, relax_zone=4, spec_bdy_width=5,
                   h_sca_adv_order=5, h_mom_adv_order=5, moist_adv_opt=1, scalar_adv_opt=1), **changes}


@pytest.fixture
def fast(monkeypatch):
    from gpuwm import numerics
    from gpuwm.core import arwen_plus, dycore_fast
    from gpuwm.wrf_exact import ENABLED
    if ENABLED:
        pytest.skip("strict numerics keeps the ordinary route")
    monkeypatch.setattr(numerics, "_mode", "fast")
    for name in ("on", "moist_part"):
        monkeypatch.setattr(arwen_plus, name, lambda part, cfg=None: True)
    monkeypatch.setattr(dycore_fast, "advection_enabled", lambda: True)


@pytest.mark.parametrize("changes, held", [
    (COORDINATE, True), (REAL_SPACE, True), (MOIST, True), ({**COORDINATE, "moist_adv_opt": 3}, False), ({**COORDINATE, "nested": True}, False),
    ({**COORDINATE, "mp_physics": 8}, False), ({**COORDINATE, "h_sca_adv_order": 3}, False), ({**COORDINATE, "scalar_pblmix": 1}, False)])
def test_only_the_options_it_holds_take_it_and_the_plan_follows(fast, changes, held):
    from gpuwm.core import fast_sbm_groups as t
    from gpuwm.core.fast_sbm_contract import BIN_SPECIES
    cfg = RunConfig(nx=40, ny=36, nz=12, dx=3000., dy=3000., ztop=12000., dt=15., run_seconds=60., **options(**changes))
    assert t.planned(cfg) is held
    slots = t.scratch_slots(cfg)
    assert bool(slots) is held and all(name.startswith("sbm_group_") for name in slots)
    assert set(BIN_SPECIES).isdisjoint(t.saved_species(cfg)) is held


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("changes, nz, sparse", [
    (COORDINATE, 12, False), (REAL_SPACE, 12, False), ({**COORDINATE, "v_sca_adv_order": 5, "zadvect_implicit": 1}, 12, False),
    ({**REAL_SPACE, "v_sca_adv_order": 3}, 12, False), ({**COORDINATE, "diff_6th_opt": 2}, 12, False),
    (COORDINATE, 12, True), (REAL_SPACE, 12, True), (REAL_SPACE, 70, True), ({**REAL_SPACE, "v_sca_adv_order": 3}, 70, True),
    (MOIST, 12, False), ({**MOIST, "diff_6th_opt": 2}, 12, False), ({**MOIST, "v_sca_adv_order": 5}, 70, True),
    ({**REAL_SPACE, "spec_zone": 2, "relax_zone": 3}, 12, True), ({**COORDINATE, "spec_zone": 2, "relax_zone": 3}, 12, True)])
@pytest.mark.parametrize("bins, nx", [(8, 75), (32, 59)])       # 59 = two blocks of the last stage and one column of a third
def test_a_step_ends_in_the_words_of_the_ordinary_route(fast, monkeypatch, changes, nz, sparse, bins, nx):
    import cupy as cp
    from gpuwm.core import dycore, fast_sbm_groups as groups, fast_sbm_transport as t
    from gpuwm.core.fast_sbm_contract import BIN_SPECIES
    from gpuwm.verify.npref import random_acoustic_state
    for name in ("apply_state_lateral_boundaries", "apply_state_boundary_values"):          # no boundary file here
        monkeypatch.setattr(dycore, name, lambda *a, **k: None)
    monkeypatch.setattr(dycore, "physics_enabled", lambda cfg: False)                        # and no physics driver
    monkeypatch.setattr(dycore, "apply_microphysics", lambda state, *a, **k: None)
    monkeypatch.setattr(groups, "widest", lambda cfg, room: bins)                             # and no physics block to borrow
    planned, launched, out = groups.planned, [], {}
    finish = t.Step.finish
    monkeypatch.setattr(t.Step, "finish", lambda self: launched.append(1) or finish(self))
    for grouped in (False, True):
        monkeypatch.setattr(groups, "planned", planned if grouped else lambda cfg: False)
        state, cfg = random_acoustic_state(seed=11, nz=nz, ny=37, nx=nx if sparse else nx - 30, hybrid_opt=2, hill_height=300.0, msf_amp=0.1, f_amp=1e-4,
                                           moist=True, mp_physics=30)
        cfg = dataclasses.replace(cfg, dt=cfg.dt * 12 / nz, **options(**changes))      # thinner layers, shorter steps
        rng = np.random.default_rng(5)
        for index, name in enumerate(("qv", "qc", "qr", *BIN_SPECIES)):
            holds = rng.random(state.p.shape) < .6              # many cells of a bin hold nothing
            if sparse and index > 2:                            # a few cells, or none at all: most blocks have nothing within reach
                holds[...] = False
                holds.ravel()[rng.integers(0, holds.size, index % 6)] = True
            here = rng.random(state.p.shape) * holds
            getattr(state, name)[...] = cp.asarray(1e-3 * here, dtype=cp.float32)
        for old, new in (("u0", "u"), ("v0", "v"), ("w0", "w"), ("thp0", "thp"), ("php0", "php"), ("mup0", "mup")):
            getattr(state, old)[...] = getattr(state, new)
        for _ in range(2):
            dycore.step(state, cfg)
        out[grouped] = {n: cp.asnumpy(getattr(state, n)) for n in ("u", "v", "w", "thp", "mup", "qv", "qc", "qr", *BIN_SPECIES)}
    assert len(launched) == 2
    for name, want in out[False].items():
        assert np.isfinite(want).all() and (sparse or want.any()), name
        assert np.array_equal(want.view(np.uint32), out[True][name].view(np.uint32)), name

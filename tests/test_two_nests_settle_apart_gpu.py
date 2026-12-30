"""Two nests stepped in turn by one process write the words that each writes alone.

BREAKAGE PREVENTED: what settle_child settled stood in the environment and in its module, so the second nest of a process
decided for the first.  A large-eddy nest of 49 levels, one with dry theta and one of 40 levels, for which no fast form is
checked, step in turn here: three different answers.
"""
from __future__ import annotations

import numpy as np
import pytest

from conftest import requires_gpu
from test_les_gate_reason import _storm

pytestmark = [requires_gpu, pytest.mark.gpu]
STEPS = 6
ALONE = {}            # the words of each nest stepped by itself


def _nest(**changes):
    from tilestream.harness import GEOGRAPHY_OVERRIDES
    ground = {key: value for key, value in GEOGRAPHY_OVERRIDES.items() if key not in ("dx", "dy")}
    return _storm(nx=60, ny=52, **{"nz": 49, **ground, **changes})


@pytest.fixture(autouse=True)
def fast_process(monkeypatch):
    from gpuwm import numerics
    from gpuwm.core import dycore
    if dycore.WRF_EXACT:
        pytest.skip("strict numerics refuses the fast steps")
    monkeypatch.delenv("ARWEN_PLUS", raising=False)
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setattr(numerics, "_mode", "fast")


def _stepper(cfg):
    from gpuwm.core import dycore
    from gpuwm.ingest.lateral_bc import bind_lateral_boundary_clock
    from tilestream.ranks_gate import _clock, fixture
    state, _bundle = fixture(cfg)
    clock = _clock(cfg)
    bind_lateral_boundary_clock(state, clock)

    def step():
        clock.step_ticks = int(round(cfg.dt * clock.tick_den))
        clock.dt_fp32 = np.float32(cfg.dt)
        if clock.lbc_reset_due():
            clock.mark_force()
        clock.prepare_step()
        dycore.step(state, cfg)
        clock.advance()
    return state, step


def _words(state):
    import cupy as cp
    from gpuwm.core import streaming
    assert bool(cp.isfinite(state.w).all() and cp.isfinite(state.p).all())
    return {name: cp.asnumpy(value).tobytes() for name, value in streaming.streamed_store_inventory()(state).items()}


def _run(cfgs):
    from gpuwm.core import arwen_plus
    with arwen_plus.offline_child_scope():
        for cfg in cfgs:
            arwen_plus.settle_child(cfg)
        nests = []
        for cfg in cfgs:
            with arwen_plus.in_nest(cfg):
                nests.append(_stepper(cfg))
        for _ in range(STEPS):
            for _state, step in nests:
                step()
        return [_words(state) for state, _step in nests]


@pytest.mark.parametrize("order", [(0, 1, 2), (2, 1, 0)], ids=["fast first", "ordinary first"])
def test_in_turn(order):
    from gpuwm.core import arwen_plus
    make = (_nest, lambda: _nest(use_theta_m=0), lambda: _nest(nz=40))
    with arwen_plus.offline_child_scope():
        suites = []
        for one in make:
            cfg = one()
            arwen_plus.settle_child(cfg)
            suites.append(cfg.settled_suite)
    if not suites[0].les:
        pytest.skip("no fast large-eddy steps are checked for this card and compiler")
    assert not any(suites[a].same(suites[b]) for a, b in ((0, 1), (0, 2), (1, 2)))
    for n, one in enumerate(make):
        if n not in ALONE:
            ALONE[n] = _run([one()])[0]
    together = _run([make[n]() for n in order])
    for n, got in zip(order, together):
        assert got.keys() == ALONE[n].keys()
        assert [name for name in got if got[name] != ALONE[n][name]] == []

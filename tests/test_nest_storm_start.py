"""The startup adapter has a finite lifetime, and cold-only selects its work."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.config import RunConfig, validate_run_config
from gpuwm.core.nest_startup import Startup, fraction
from gpuwm.offline_child_geography import default_child_pressure
from gpuwm.io.restart import configuration_echo


def test_no_change_to_the_checkpoint_when_off():
    cfg = _config()
    assert not cfg.nest_storm_start
    assert "nest_storm_start" not in configuration_echo(cfg)
    bad = replace(cfg, nest_storm_start="false")
    with pytest.raises(ValueError, match="nest_storm_start"):
        validate_run_config(bad)


def test_pressure_scope(monkeypatch):
    from gpuwm import wrf_exact
    monkeypatch.setattr(wrf_exact, "ENABLED", False)
    fine = SimpleNamespace(dx=500., dy=500., mp_physics=8)
    assert default_child_pressure(False, cfg=fine) == "parent"
    assert default_child_pressure(False, cfg=fine, own=False) == "balanced"
    assert default_child_pressure(True, cfg=fine) == "balanced"
    fine.dx = fine.dy = 3000.
    assert default_child_pressure(False, cfg=fine) == "balanced"
    fine.dx = fine.dy = 1000.
    monkeypatch.setattr(wrf_exact, "ENABLED", True)
    assert default_child_pressure(False, cfg=fine) == "balanced"


@pytest.mark.parametrize("floor", [4, 8])
def test_first_minute_and_detach(floor):
    cfg = _config(dt=5., time_step_sound=floor)
    counts = []
    original_weight = cfg.epssm

    def step(state, cfg, *, refl_10cm_due):
        counts.append(cfg.time_step_sound)
        assert cfg.smdiv / cfg.time_step_sound == pytest.approx(.1 / floor)
        assert cfg.epssm == (1.0 if floor < 6 and len(counts) <= 12 else original_weight)

    solver = [step]
    startup = Startup(None, None)
    solver[0] = startup.wrap(step, lambda fn: solver.__setitem__(0, fn))
    for _ in range(36):
        solver[0](None, cfg, refl_10cm_due=False)
    assert solver[0] is step
    assert counts == [max(floor, 6)] * 12 + [floor] * 24
    assert cfg.time_step_sound == floor
    assert [fraction(s) for s in (-1, 0, 90, 180, 185)] == [0, 0, .5, 1, 1]


def test_adapter_continues_the_lapse_instead_of_starting_over():
    # A solver warming the ground concurrently must keep its own changes.
    fields = {"tsk": np.array(284.), "tslb": np.array(280.)}
    state = SimpleNamespace(physics=SimpleNamespace(fields=fields))
    def solve(state, cfg):
        fields["tsk"] += .25
    restored = []
    solver = Startup(None, 2., elapsed=90).wrap(solve, restored.append)
    for _ in range(9):
        solver(state, _config(dt=10.))
    assert restored == [solve]
    assert fields["tsk"] == pytest.approx(284 + 1 + .25*9)
    assert fields["tslb"] == pytest.approx(281)


def _config(dt=5., time_step_sound=4):
    return RunConfig(nx=48, ny=54, nz=15, dx=1000., dy=1000., ztop=9000.,
                     dt=dt, time_step_sound=time_step_sound, run_seconds=3600.)


def test_two_schedule_legs_finish_one_start():
    from gpuwm.core.nest_startup import install
    node = SimpleNamespace(cfg=SimpleNamespace(grid_id=3), _nest_startup=Startup(None, None))
    seen = []
    def original(state, cfg):
        seen.append(cfg.time_step_sound)
    for leg in range(2):
        local = {}
        install(node, local, original)
        for _ in range(18):
            local[3](None, _config())
        assert (3 in local) == (leg == 0)
    assert not hasattr(node, "_nest_startup")
    assert seen == [6]*12 + [4]*24


def test_prepared_parent_is_shared_across_storm_start_choices():
    from gpuwm.hrrr_route_inputs import round_trip_exempt_run_fields
    from gpuwm.ingest.prepared_cache import (compare_prepared_domain_config,
                                              effective_prepared_domain_config)

    plain = effective_prepared_domain_config({"run": {}})
    enabled = effective_prepared_domain_config({"run": {"nest_storm_start": True}})
    assert compare_prepared_domain_config(plain, enabled) == ([], [])
    assert "nest_storm_start" in round_trip_exempt_run_fields()


@pytest.mark.parametrize("already_adjusted", [True, False])
def test_higher_ground_has_one_cooling_increment(already_adjusted):
    from gpuwm.core.nest_startup import _initial_lapse

    lapse = np.array([[-.65, 0.]])
    land = np.array([[290., 285.]])
    start = land + lapse if already_adjusted else land.copy()
    state = SimpleNamespace(physics=SimpleNamespace(fields={
        "tsk": start.copy(), "tslb": np.stack([start, start])}))
    increment = _initial_lapse(state, lapse, already_adjusted)
    np.testing.assert_allclose(state.physics.fields["tsk"], land)
    step = Startup(None, increment).wrap(lambda *a: None, lambda f: None)
    for _ in range(36):
        step(state, _config(dt=5.))
    np.testing.assert_allclose(state.physics.fields["tsk"], land + lapse)
    np.testing.assert_allclose(state.physics.fields["tslb"], np.stack([land + lapse]*2))

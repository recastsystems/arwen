"""Card memory that is gone at the birth of a nest does not end the run."""
from dataclasses import replace
from types import SimpleNamespace
import gc
import sys
import weakref

import numpy as np
import pytest

from gpuwm.core.spawn_runner import SpawnRunner
from test_nest_spawn_init import _live_parent
from test_spawn_runner import (_CountingCoupler, _CountingPreparer, _Prepared,
                               _leg_walk_case)


def _longer(exp, seconds, **child):
    return replace(exp, run_seconds=seconds, domains=tuple(
        replace(dc, run=replace(dc.run, run_seconds=seconds),
                **(child if dc.grid_id == 2 else {}))
        for dc in exp.domains))


def _walk(monkeypatch, exp, *, preparer=None, child_materializer=None):
    from gpuwm.runtime import walk_spawn_legs
    from gpuwm.verify.cases.nest_ideal_common import assemble_idealized_tree

    monkeypatch.setattr("gpuwm.core.dycore.step", lambda *_a, **_k: None)
    parent, grids = _live_parent(exp)
    runner = SpawnRunner.from_experiment(
        exp, on_child_built=preparer or _CountingPreparer(), array_module=np,
        child_materializer=child_materializer)
    model = assemble_idealized_tree(
        runner.active, parent.state, grids=(grids[0],),
        coupler_factory=_CountingCoupler,
        domain_preparer=lambda *_a, **_k: None)
    model._prepared_by_grid_id = {1: _Prepared()}
    model._spawn_runner = runner
    walk_spawn_legs(model, exp, None, spawn_runner=runner, writers=None,
                    lbc_interval_s=None, coupler_factory=_CountingCoupler,
                    validate_state=False)
    return model, runner


def test_the_run_goes_on_and_the_nest_is_born_when_there_is_room(monkeypatch, capsys):
    """Before: the refusal of the memory check at the birth ended the run, hours in."""
    from gpuwm.ingest.nest_spawn_init import admit_spawned_child, spawn_child_from_parent

    asked = []

    def materialize(child_dc, parent_node, **kwargs):
        asked.append(float(parent_node.clock.elapsed_seconds))
        if len(asked) == 1:
            admit_spawned_child(child_dc, parent_node, free_bytes=1024)
        return spawn_child_from_parent(child_dc, parent_node, **kwargs)

    model, runner = _walk(monkeypatch, _longer(_leg_walk_case(), 360.0),
                          child_materializer=materialize)
    assert asked == [120.0, 240.0]
    assert float(model.root.clock.elapsed_seconds) == 360.0
    assert sorted(model.nodes_by_grid_id) == [1, 2]
    assert runner.spawns_executed == 1 and runner.birth_times == {2: 240.0}
    said = capsys.readouterr().out
    assert "d02 waits at 120 s" in said and "The run goes on" in said


def test_a_birth_leaves_room_for_the_work_of_the_next_step(monkeypatch):
    """Before: the nest was built on the blocks of its parent's radiation call, and that call ended the run."""
    from gpuwm.core.resident_admission import MEMORY_GATE_OVERRIDE_ENV
    from gpuwm.ingest.nest_spawn_init import (
        SpawnMemoryShort, admit_spawned_child, step_work_bytes)

    monkeypatch.delenv(MEMORY_GATE_OVERRIDE_ENV, raising=False)

    exp = _leg_walk_case()
    parent, _grids = _live_parent(exp)
    child = exp.domains[1]
    radiating = replace(child, run=replace(child.run, ra_lw_physics=1, ra_sw_physics=1, radt=5.0))
    work = step_work_bytes(radiating, p_top=5000.0)
    assert work > step_work_bytes(child, p_top=5000.0)
    alone = admit_spawned_child(child, parent, free_bytes=1 << 40)["need_bytes"]
    assert admit_spawned_child(child, parent, free_bytes=alone)["fits"]
    with pytest.raises(SpawnMemoryShort, match="for the work of a step") as short:
        admit_spawned_child(child, parent, free_bytes=alone, work_bytes=work)
    assert short.value.plain.startswith("it needs ")
    monkeypatch.setenv(MEMORY_GATE_OVERRIDE_ENV, "1")
    assert step_work_bytes(radiating, p_top=5000.0) == 0


def test_another_fault_at_a_birth_is_not_taken_for_missing_memory(monkeypatch):
    def materialize(child_dc, parent_node, **kwargs):
        raise ValueError("a defect")

    with pytest.raises(ValueError, match="a defect"):
        _walk(monkeypatch, _leg_walk_case(), child_materializer=materialize)


def test_a_retired_nest_leaves_the_card(monkeypatch):
    """Before: the spawn runner held its fields until the same slot was filled again."""
    from gpuwm.core.nest_lifecycle import RetireConfig

    born = []

    class Preparer(_CountingPreparer):
        def __call__(self, initialized, child_dc, parent_node):
            super().__call__(initialized, child_dc, parent_node)
            born.append(weakref.ref(initialized.state))

    exp = _longer(_leg_walk_case(), 480.0, retire=RetireConfig(
        trigger="time", at_s=120.0, min_lifetime_s=0.0))
    model, runner = _walk(monkeypatch, exp, preparer=Preparer())
    assert sorted(model.nodes_by_grid_id) == [1] and runner.retired == {2}
    gc.collect()
    assert len(born) == 1 and born[0]() is None


def _fits(planned, **over):
    from gpuwm.ingest.nest_spawn_init import SpawnMemoryShort
    from gpuwm.ingest.streamed_spawn import birth_that_fits

    said, tried = [], []
    full = over.pop("full", ())

    def build(name):
        def run(*decision):
            tried.append(name + (f":{decision[0].name}" if decision else ""))
            if tried[-1] in full:
                raise SpawnMemoryShort(f"{tried[-1]} does not fit")
            return tried[-1]
        return run

    now = SimpleNamespace(name="now", stream=True, tile_nx=30, tile_ny=20, detail={
        "reconstruction_default_allocator_bytes": 1 << 30})
    options = dict(planned=planned, whole=build("whole"), windows=build("windows"),
                   replan=lambda room: now, room=lambda: 2 << 30,
                   give_back=lambda: tried.append("give back"),
                   short=lambda error: isinstance(error, SpawnMemoryShort),
                   log=said.append)
    options.update(over)
    return (lambda: birth_that_fits(SimpleNamespace(grid_id=2), **options)), tried, said, now


def test_the_roads_of_a_birth_in_their_order():
    from gpuwm.ingest.nest_spawn_init import SpawnMemoryShort

    birth, tried, said, _now = _fits(None)
    assert birth() == ("whole", None) and tried == ["whole"] and not said

    birth, tried, said, now = _fits(None, full=("whole",))
    assert birth() == ("windows:now", now)
    assert tried == ["whole", "give back", "whole", "give back", "windows:now"]
    assert "born in windows" in said[0] and "same result" in said[0]

    plan = SimpleNamespace(name="plan", stream=True)
    birth, tried, _said, _now = _fits(plan)
    assert birth() == ("windows:plan", plan) and tried == ["windows:plan"]

    birth, tried, _said, _now = _fits(plan, full=("windows:plan", "windows:now"))
    with pytest.raises(SpawnMemoryShort, match="windows:now does not fit"):
        birth()


def test_no_windows_fit_means_the_nest_waits_with_the_reason():
    from gpuwm.core.streaming import StreamingRefused
    from gpuwm.ingest.nest_spawn_init import SpawnMemoryShort

    def replan(_room):
        raise StreamingRefused("no tile fits", resource="vram")

    birth, _tried, _said, _now = _fits(None, full=("whole",), replan=replan)
    with pytest.raises(SpawnMemoryShort, match="2.00 GiB is too little for it in windows.*no tile fits"):
        birth()


@pytest.mark.parametrize("limit, room", [(0, 9_300), (4_000, 2_500), (1_000, 0), (90_000, 9_300)])
def test_the_room_of_a_birth_stays_inside_the_pools_limit(monkeypatch, limit, room):
    """Red before: 9,300 in every case, so the nest was let in and the first step after it had no memory."""
    from gpuwm.core import preflight
    from gpuwm.ingest.nest_spawn_init import card_free_bytes
    pool = SimpleNamespace(free_bytes=lambda: 300, used_bytes=lambda: 1_500, get_limit=lambda: limit)
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(get_default_memory_pool=lambda: pool))
    monkeypatch.setattr(preflight, "device_free_and_total_bytes", lambda: (9_000, 16_000))
    assert card_free_bytes() == room

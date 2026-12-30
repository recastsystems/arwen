"""A nest with a ``time`` trigger is born at the time it declares.

The spawn walk asked its watches only on the leg lattice, the root's
history interval by default, so ``at_s = 300`` under hourly history was
born at 3600 s, and in a run shorter than an hour never.  The walk now ends
a leg on the instant of every ``time`` trigger (birth, retirement, re-arm)
and keeps the lattice for everything that reads a field.

Real clocks, real schedules and the real executor; only
``gpuwm.core.dycore.step`` is stood in, as in ``test_spawn_runner``.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from gpuwm.core import uh_diag
from gpuwm.core.nest_lifecycle import RearmConfig, RetireConfig
from gpuwm.core.nest_spawn import SpawnConfig
from gpuwm.core.spawn_runner import SpawnRunner
from test_nest_spawn_init import _live_parent
from test_spawn_runner import (_CountingCoupler, _CountingPreparer, _Prepared,
                               _leg_walk_case)

ROOT_STEP = 60.0


def _case(*, run_s, root_history_s, at_s=300.0, child_history_s=60.0, **child):
    exp = _leg_walk_case()

    def timed(dc, history, **extra):
        return replace(dc, history_interval_s=history, **extra,
                       run=replace(dc.run, run_seconds=run_s, output_interval_s=history))

    return replace(exp, run_seconds=run_s, domains=(
        timed(exp.domains[0], root_history_s),
        timed(exp.domains[1], child_history_s,
              spawn=SpawnConfig(trigger="time", at_s=at_s), **child)))


def _tree(monkeypatch, dexp, *, stepped):
    from gpuwm.verify.cases.nest_ideal_common import assemble_idealized_tree

    parent, grids = _live_parent(dexp)
    monkeypatch.setattr("gpuwm.core.dycore.step",
                        lambda state, cfg, **_k: stepped.append(cfg.grid_id))
    runner = SpawnRunner.from_experiment(
        dexp, on_child_built=_CountingPreparer(), array_module=np)
    model = assemble_idealized_tree(
        runner.active, parent.state, grids=(grids[0],),
        coupler_factory=_CountingCoupler, domain_preparer=lambda *_a, **_k: None)
    model._prepared_by_grid_id = {1: _Prepared()}
    return model, runner


def _walk(model, dexp, runner, **kwargs):
    from gpuwm.runtime import walk_spawn_legs

    return walk_spawn_legs(model, dexp, None, spawn_runner=runner, writers=None,
                           lbc_interval_s=None, coupler_factory=_CountingCoupler,
                           validate_state=False, **kwargs)


def _carry_to(model, seconds):
    """The clocks as a restore of a checkpoint taken at ``seconds`` leaves them."""
    for node in model.walk_parent_first():
        clock = node.clock
        clock.ticks = int(round(float(seconds) * clock.tick_den))
        clock.step_count = max(
            0, (clock.ticks - clock.spec.start_ticks) // clock.spec.step_ticks)
    model._resumed = True
    model._resume_committed_history_grid_ids = frozenset()


def _events(runner, event):
    return [row["elapsed_seconds"] for row in runner.receipts if row["event"] == event]


@pytest.mark.parametrize("run_s", [1200.0, 7200.0])
def test_a_300_s_birth_lands_at_300_s_under_hourly_history(monkeypatch, run_s):
    """Both halves of the defect: in the 7200 s run the nest was born at
    3600 s, and in the 1200 s run it was never born."""
    dexp = _case(run_s=run_s, root_history_s=3600.0)
    stepped, frames = [], []
    model, runner = _tree(monkeypatch, dexp, stepped=stepped)
    _walk(model, dexp, runner, history_handler=lambda _model, node, _ticks: frames.append(
        (int(node.cfg.grid_id), float(node.clock.elapsed_seconds))))

    assert runner.birth_times == {2: 300.0}
    assert _events(runner, "spawned") == [300.0]
    assert stepped.count(1) == run_s / ROOT_STEP
    assert stepped.count(2) == 3 * (run_s - 300.0) / ROOT_STEP
    assert float(model.root.clock.elapsed_seconds) == run_s
    # The extra leg end publishes nothing of the parent's: its frames stay on
    # its own hourly calendar.
    assert [t for gid, t in frames if gid == 1] == [
        t for t in (0.0, 3600.0, 7200.0) if t <= run_s]
    assert min(t for gid, t in frames if gid == 2) == 300.0


def test_a_nest_born_during_the_run_smooths_its_parent_as_the_file_asks(monkeypatch):
    """``[experiment] smooth_option`` reached the nests of the start and not one born later: its feedback left the
    parent unsmoothed, and said nothing."""
    dexp = replace(_case(run_s=600.0, root_history_s=600.0), feedback=1, smooth_option=2)
    model, runner = _tree(monkeypatch, dexp, stepped=[])
    _walk(model, dexp, runner)
    assert runner.birth_times == {2: 300.0}
    coupler = model.node(2).coupler
    assert (coupler.feedback, coupler.smooth_option) == (1, 2)


@pytest.mark.parametrize("at_s, change_s, expected", [
    (300.0, 1200.0, [300.0, 600.0, 1200.0, 2100.0, 3000.0]),
    (1500.0, 1200.0, [1500.0, 2100.0, 3000.0]),
    # No frame of the first interval between the birth and the change.
    (900.0, 1080.0, [900.0, 1980.0, 2880.0])])
def test_a_born_nest_changes_its_history_interval_with_the_run(monkeypatch, at_s, change_s, expected):
    """Breakage: ``history_interval_change_s`` was counted from the birth, so
    the frames after it fell off the parent's times and the last was lost."""
    dexp = _case(run_s=3000.0, root_history_s=600.0, child_history_s=600.0, at_s=at_s)
    dexp = replace(dexp, domains=tuple(replace(dc, run=replace(
        dc.run, history_interval2_s=900.0, history_interval_change_s=change_s))
        for dc in dexp.domains))
    frames = []
    model, runner = _tree(monkeypatch, dexp, stepped=[])
    _walk(model, dexp, runner, history_handler=lambda _model, node, _ticks: frames.append(
        (int(node.cfg.grid_id), float(node.clock.elapsed_seconds))))
    outer = [t for gid, t in frames if gid == 1]
    assert outer == [0.0, 600.0] + ([1200.0, 2100.0, 3000.0] if change_s == 1200.0 else [1980.0, 2880.0])
    assert [t for gid, t in frames if gid == 2] == expected


def test_at_s_zero_is_born_one_root_step_in(monkeypatch):
    dexp = _case(run_s=1200.0, root_history_s=3600.0, at_s=0.0)
    model, runner = _tree(monkeypatch, dexp, stepped=[])
    _walk(model, dexp, runner)
    assert runner.birth_times == {2: ROOT_STEP}


def test_a_timed_episode_retires_and_rearms_on_its_own_times(monkeypatch):
    """``retire.at_s`` is episode age and ``cooldown_s`` follows the
    retirement: 300 + 420 = 720, 720 + 180 = 900, 900 + 420 = 1320."""
    dexp = _case(run_s=1800.0, root_history_s=3600.0,
                 retire=RetireConfig(trigger="time", at_s=420.0),
                 rearm=RearmConfig(max_firings=2, cooldown_s=180.0))
    model, runner = _tree(monkeypatch, dexp, stepped=[])
    _walk(model, dexp, runner)
    assert _events(runner, "spawned") == [300.0, 900.0]
    retired = [row["elapsed_seconds"] for row in runner.receipts if row.get("retired_grid_ids")]
    assert retired == [720.0, 1320.0]
    assert runner.episodes == {2: 2}


def test_a_resume_on_the_birth_instant_births_the_nest_there(monkeypatch):
    """A checkpoint is written before its boundary is asked, so the resume
    owes the birth, between two ticks of the lattice as on one."""
    from gpuwm.runtime import resume_boundary_due

    dexp = _case(run_s=1200.0, root_history_s=3600.0)
    stepped = []
    model, runner = _tree(monkeypatch, dexp, stepped=stepped)
    _carry_to(model, 240.0)
    assert not resume_boundary_due(model, runner, leg=3600.0, total=1200.0)
    _carry_to(model, 300.0)
    assert resume_boundary_due(model, runner, leg=3600.0, total=1200.0)
    _walk(model, dexp, runner)
    assert runner.birth_times == {2: 300.0} and runner.spawns_executed == 1
    assert stepped.count(1) == 15 and stepped.count(2) == 45


def _asked_and_window(monkeypatch, dexp, *, carried_from=None, window_at_stop=None, at=()):
    """Every boundary asked, the window at each time in ``at`` before it is asked, and what the runner did.

    Each root step puts its own end time into the window at its own cell.
    """
    model, runner = _tree(monkeypatch, dexp, stepped=[])
    root = model.root
    window = root.state.scratch((int(root.cfg.run.ny), int(root.cfg.run.nx)), uh_diag.UH_SPAWN_WINDOW_SLOT)

    def step(state, cfg, **_k):
        if cfg.grid_id == 1:
            count = int(round(float(root.clock.elapsed_seconds) / ROOT_STEP))
            window[count % window.shape[0], 0] = np.float32((count + 1) * ROOT_STEP)

    monkeypatch.setattr("gpuwm.core.dycore.step", step)
    asked, held = [], {}
    ask = runner.on_leg_boundary

    def watched(tree, **kwargs):
        asked.append(kwargs["t"])
        held[kwargs["t"]] = np.array(window)
        return ask(tree, **kwargs)

    monkeypatch.setattr(runner, "on_leg_boundary", watched)
    if carried_from is not None:
        window[...] = window_at_stop
        _carry_to(model, carried_from)
    _walk(model, dexp, runner, restart_handler=None)
    return asked, held, runner


def _with_watch(dexp, **spawn):
    slot = replace(dexp.domains[1], grid_id=3, run=replace(dexp.domains[1].run, grid_id=3),
                   spawn=SpawnConfig(trigger="uh", **spawn))
    return replace(dexp, domains=(*dexp.domains, slot))


def _window_after(steps, shape):
    window = np.zeros(shape, dtype=np.float32)
    for count in range(steps):
        window[count % shape[0], 0] = np.float32((count + 1) * ROOT_STEP)
    return window


def test_a_run_carried_on_from_before_a_timed_birth_keeps_the_window(monkeypatch):
    """The straight run goes from the start to the birth in one leg.  A run carried on at a tick between them took a
    boundary there and emptied the window, so the checkpoint at the birth differed in this one array."""
    dexp = _case(run_s=1200.0, root_history_s=300.0, at_s=600.0)
    asked, held, runner = _asked_and_window(monkeypatch, dexp)
    assert asked == [600.0] and runner.birth_times == {2: 600.0}
    again, kept, carried = _asked_and_window(
        monkeypatch, dexp, carried_from=300.0, window_at_stop=_window_after(5, held[600.0].shape))
    assert again == asked and carried.birth_times == runner.birth_times
    np.testing.assert_array_equal(kept[600.0], held[600.0])


@pytest.mark.parametrize("earliest_s", [0.0, 900.0])
def test_a_watch_beside_a_timed_nest_is_asked_alike_after_a_stop(monkeypatch, earliest_s):
    """A nest that waits for rotation reads the window, so the straight run takes every tick, also before the watch
    opens.  A run carried on from before both births takes the same ones, and the watch sees the same window."""
    dexp = _with_watch(_case(run_s=1500.0, root_history_s=300.0, at_s=600.0),
                       threshold=1.0e6, earliest_s=earliest_s, latest_s=1500.0)
    asked, held, runner = _asked_and_window(monkeypatch, dexp)
    assert asked == [300.0, 600.0, 900.0, 1200.0]
    again, kept, carried = _asked_and_window(
        monkeypatch, dexp, carried_from=300.0, window_at_stop=held[300.0])
    assert again == asked and carried.birth_times == runner.birth_times == {2: 600.0}
    for t in asked:
        np.testing.assert_array_equal(kept[t], held[t])


def _overlapping(merge_overlap=0.5, *, second_at=(None, None), watched=False):
    """Two timed nests, born at 300 and 600 s, and on wish a third that waits for rotation and never sees it."""
    dexp = _case(run_s=2700.0, root_history_s=300.0, at_s=300.0,
                 retire=RetireConfig(trigger="time", at_s=1800.0, merge_overlap=merge_overlap))
    first = dexp.domains[1]
    second = replace(first, grid_id=3, run=replace(first.run, grid_id=3),
                     i_parent_start=second_at[0] or first.i_parent_start,
                     j_parent_start=second_at[1] or first.j_parent_start,
                     spawn=SpawnConfig(trigger="time", at_s=600.0),
                     retire=RetireConfig(trigger="time", at_s=1800.0))
    third = replace(first, grid_id=4, run=replace(first.run, grid_id=4), retire=None,
                    spawn=SpawnConfig(trigger="uh", threshold=1.0e6, earliest_s=0.0, latest_s=2700.0))
    return replace(dexp, domains=(dexp.domains[0], first, second, *((third,) if watched else ())))


def _lives(monkeypatch, dexp, *stops):
    """What ended when and why, the births, the steps of d02 and d03, and the boundaries asked."""
    stepped, asked = [], []
    model, runner = _tree(monkeypatch, dexp, stepped=stepped)
    root = model.root
    root.state.scratch((int(root.cfg.run.ny), int(root.cfg.run.nx)), uh_diag.UH_SPAWN_WINDOW_SLOT)
    ask = runner.on_leg_boundary
    monkeypatch.setattr(runner, "on_leg_boundary", lambda tree, **k: (asked.append(k["t"]), ask(tree, **k))[1])
    for until in stops:
        _walk(model, replace(dexp, run_seconds=until), runner)
        model._resumed = True                           # as a checkpoint of this time is carried on
    ends = {row["grid_id"]: (row["t"], row.get("stop_reason")) for receipt in runner.receipts
            for row in receipt.get("lifecycle_receipts", ()) if row.get("retire")}
    return (ends, runner.birth_times, stepped.count(2), stepped.count(3)), asked


@pytest.mark.parametrize("stop", [600.0, 900.0, 1200.0])
def test_a_stop_changes_nothing_for_merged_nests(monkeypatch, stop):
    straight, _asked = _lives(monkeypatch, _overlapping(), 2700.0)
    assert _lives(monkeypatch, _overlapping(), stop, 2700.0)[0] == straight


@pytest.mark.parametrize("watched", [False, True])
def test_the_younger_of_two_timed_nests_merges_at_the_next_boundary(monkeypatch, watched):
    """The walk ran past it when no other nest asked for boundaries, and the merger never came."""
    (ends, _births, _d02, _d03), asked = _lives(monkeypatch, _overlapping(watched=watched), 2700.0)
    assert ends == {3: (900.0, "merged"), 2: (2100.0, "time")}
    assert watched or asked == [300.0, 600.0, 900.0, 2100.0]


@pytest.mark.parametrize("case", ["no merge_overlap", "too little overlap"])
def test_no_boundary_is_added_where_nothing_can_merge(monkeypatch, case):
    if case == "no merge_overlap":
        dexp = _overlapping(None)
    else:
        first = _overlapping().domains[1]
        dexp = _overlapping(1.0, second_at=(first.i_parent_start + 1, None))
    (ends, _births, _d02, _d03), asked = _lives(monkeypatch, dexp, 2700.0)
    assert {gid: why for gid, (_t, why) in ends.items()} == {2: "time", 3: "time"}
    assert asked == [300.0, 600.0, 2100.0, 2400.0]


def test_a_run_that_names_no_merge_overlap_keeps_its_births_and_ends(monkeypatch):
    """Two timed nests over the same ground, as the walk treated them before it looked for mergers."""
    from gpuwm.core.spawn_runner import SpawnRunner

    now = _lives(monkeypatch, _overlapping(None), 2700.0)
    assert now[0][0] == {2: (2100.0, "time"), 3: (2400.0, "time")} and now[0][1] == {2: 300.0, 3: 600.0}
    monkeypatch.setattr(SpawnRunner, "_merger_due", lambda self, t: False)
    assert _lives(monkeypatch, _overlapping(None), 2700.0) == now


def test_the_nests_of_storm_nests_and_nest_at_are_looked_at_everywhere_already():
    """They name merge_overlap by themselves, also those born at a set time: their end reads a window that is emptied at
    each look, so the walk takes every boundary and no merger of theirs moves."""
    from gpuwm import storm_nests
    from gpuwm.core.storm_tracking import STASH_BACKED_FIELDS

    for detector in storm_nests.DETECTORS:
        written = storm_nests._retire({**storm_nests.DEFAULTS, "detector": detector})
        assert written["trigger"] in STASH_BACKED_FIELDS and written["merge_overlap"]


def test_a_run_that_follows_a_nest_owes_every_tick_at_a_stop(monkeypatch):
    from gpuwm.runtime import resume_boundary_due

    dexp = _case(run_s=1800.0, root_history_s=300.0, at_s=900.0)
    model, runner = _tree(monkeypatch, dexp, stepped=[])
    for t, cadence, owed in ((600.0, None, False), (600.0, 300.0, True), (900.0, None, True), (660.0, 300.0, False)):
        _carry_to(model, t)
        assert resume_boundary_due(model, runner, leg=300.0, total=1800.0, relocation_cadence_s=cadence) is owed


def test_a_field_watch_is_not_asked_between_two_ticks_of_its_lattice(monkeypatch):
    """Two slots on the root: d02 timed at 60 s, d03 on updraft helicity.  The
    boundary taken for d02 must not evaluate d03 or spend the "strongest since
    I last looked" window d03 reads at 120 s."""
    dexp = _case(run_s=240.0, root_history_s=120.0, at_s=60.0)
    uh = replace(dexp.domains[1], grid_id=3,
                 run=replace(dexp.domains[1].run, grid_id=3),
                 spawn=SpawnConfig(trigger="uh", threshold=100.0, earliest_s=0.0,
                                   latest_s=240.0))
    dexp = replace(dexp, domains=(*dexp.domains, uh))
    model, runner = _tree(monkeypatch, dexp, stepped=[])
    root = model.root
    window = root.state.scratch((int(root.cfg.run.ny), int(root.cfg.run.nx)),
                                uh_diag.UH_SPAWN_WINDOW_SLOT)
    window[...] = np.float32(7.5)

    seen = []
    ask = runner.on_leg_boundary

    def watched(tree, **kwargs):
        record = ask(tree, **kwargs)
        seen.append((kwargs["t"], float(np.asarray(window).max())))
        return record

    monkeypatch.setattr(runner, "on_leg_boundary", watched)
    _walk(model, dexp, runner)
    assert runner.birth_times == {2: 60.0}
    assert seen == [(60.0, 7.5), (120.0, 0.0)]
    looked = [row["t"] for entry in runner.receipts for row in entry.get("watch_receipts", ())
              if row.get("grid_id") == 3 and "t" in row]
    assert looked == [120.0]


def test_a_birth_time_inside_a_root_step_takes_the_next_root_step():
    """``at_s`` is checked on the parent's step, which below d01 is finer than
    the root's; a leg can only end on a whole root step."""
    dexp = _case(run_s=1200.0, root_history_s=3600.0, at_s=320.0)
    runner = SpawnRunner.from_experiment(
        dexp, on_child_built=lambda *_a: None, array_module=np)
    assert runner.next_timed_instant(0.0) == 360.0
    assert not runner.timed_action_owed(300.0) and runner.timed_action_owed(360.0)


@pytest.mark.parametrize("at_s, born", [(120.0, 360.0), (300.0, 360.0), (420.0, 420.0)])
def test_a_birth_inside_the_digital_filter_waits_for_the_first_step_of_the_forecast(at_s, born):
    """THE BREAKAGE: dfi_opt = 1 begins the forecast in the middle of its pass, here at 300 s.  A birth due before that
    was past already, and the nest was born at the next history time of the outer domain, here never."""
    dexp = _case(run_s=1200.0, root_history_s=3600.0, at_s=at_s)
    root = replace(dexp.domains[0], run=replace(dexp.domains[0].run, dfi_opt=1, dfi_fwdstop_seconds=600))
    runner = SpawnRunner.from_experiment(
        replace(dexp, domains=(root, dexp.domains[1])), on_child_built=lambda *_a: None, array_module=np)
    assert runner.next_timed_instant(300.0) == born


def test_a_fractional_root_step_keeps_the_declared_instant():
    """dt = 20/3 s: 300 s is 45 steps exactly, and no float may make it 46."""
    dexp = _case(run_s=1200.0, root_history_s=3600.0)
    root = replace(dexp.domains[0], time_step=6, time_step_fract_num=2, time_step_fract_den=3)
    runner = SpawnRunner.from_experiment(
        replace(dexp, domains=(root, dexp.domains[1])), on_child_built=lambda *_a: None,
        array_module=np)
    assert runner.next_timed_instant(0.0) == 300.0


def test_an_adaptive_clock_goes_on_through_a_leg_end(monkeypatch):
    """The walk resolves the calendar anew at every leg end.  The step an
    adaptive clock had reached, its count and its controller's memory were lost
    there, so each leg began again at the configured time step."""
    from gpuwm.runtime import _retarget_tree_schedule

    dexp = _case(run_s=1200.0, root_history_s=3600.0)
    model, runner = _tree(monkeypatch, dexp, stepped=[])
    _retarget_tree_schedule(model, runner.active, 300.0, None)
    clock = model.root.clock
    configured = clock.step_ticks
    _carry_to(model, 300.0)
    memory = {"last_dt_num": 90, "last_dt_den": 1}
    clock.step_count, clock.step_ticks, clock.adaptive_state = 4, configured * 3 // 2, memory
    clock.dt_fp32 = np.float32(90.0)
    _retarget_tree_schedule(model, runner.active, 1200.0, None)
    after = model.root.clock
    assert after.elapsed_seconds == 300.0 and after.run_ticks / after.tick_den == 1200.0
    assert (after.step_count, after.step_ticks, float(after.dt_fp32)) == (4, configured * 3 // 2, 90.0)
    assert after.adaptive_state is memory
    # A fixed clock keeps no memory and its count stays the division it was.
    after.adaptive_state = None
    _retarget_tree_schedule(model, runner.active, 1200.0, None)
    assert (model.root.clock.step_count, model.root.clock.step_ticks) == (5, configured)


@pytest.mark.parametrize("at_s", [300.0, None])
def test_the_outer_boundary_follows_the_model_time_through_every_leg(monkeypatch, at_s):
    """The root's lateral boundary reads the model time off the clock it was
    bound to before the run.  The walk gave the root another one at its first
    leg, so a run with a nest to be born kept the boundary of its first instant
    to the end.  Here the boundary's time is read inside every root step, for a
    nest born at 300 s and for one that waits the whole run."""
    from types import SimpleNamespace

    dexp = _case(run_s=1200.0, root_history_s=600.0, at_s=at_s or 0.0)
    if at_s is None:
        dexp = replace(dexp, domains=(dexp.domains[0], replace(
            dexp.domains[1], spawn=SpawnConfig(trigger="uh", threshold=1.0e6,
                                               earliest_s=0.0, latest_s=1200.0))))
    model, runner = _tree(monkeypatch, dexp, stepped=[])
    root = model.root
    root.state.scratch((int(root.cfg.run.ny), int(root.cfg.run.nx)),
                       uh_diag.UH_SPAWN_WINDOW_SLOT)[...] = np.float32(0.0)
    boundary = SimpleNamespace(clock=root.clock, rolling=False)
    seen = []

    def step(state, cfg, **_kwargs):
        if cfg.grid_id == 1:
            seen.append((float(boundary.clock.elapsed_seconds), float(boundary.clock.dtbc_fp32),
                         float(root.clock.elapsed_seconds)))

    monkeypatch.setattr("gpuwm.core.dycore.step", step)
    _walk(model, dexp, runner)
    assert len(seen) == 1200.0 / ROOT_STEP
    assert [held for held, _dtbc, _now in seen] == [now for _held, _dtbc, now in seen]
    assert seen[-1][0] == 1200.0 - ROOT_STEP and seen[-1][1] == 1200.0
    assert runner.birth_times == ({} if at_s is None else {2: 300.0})


@pytest.mark.parametrize("at_s, start_s", [(0.0, 0), (300.0, 600)])
def test_a_parent_strip_runs_on_through_the_birth_of_a_nest(monkeypatch, tmp_path, at_s, start_s):
    """Breakage: every leg sealed the strips as if the run had ended there, and
    a nest born one step in (``--nest-at``), or before the strip starts, stopped
    the run at its birth with "parent strip did not capture two snapshots"."""
    import json

    from gpuwm import parent_strip as ps

    dexp = _case(run_s=1200.0, root_history_s=3600.0, at_s=at_s)
    model, runner = _tree(monkeypatch, dexp, stepped=[])
    model.root.state.physics = None
    monkeypatch.setattr(ps.StripOutput, "_fields", staticmethod(_Counted))
    monkeypatch.setenv(ps._ENV, json.dumps(dict(
        boxes=[((20, 18, 45, 45, 3), 0)], points=[], steps=2,
        delay=start_s, automatic=False, child_dt=None)))
    _walk(model, dexp, runner, output_directory=tmp_path)
    assert runner.birth_times == {2: max(at_s, ROOT_STEP)}
    [path] = (tmp_path / "wrfout").glob("*.gstrip")
    header = ps._header(path)
    assert not header.get("live")
    assert [row[0] for row in header["index"]] == list(range(int(start_s // 60), 21, 2))
    assert model._open_strips is None


class _Counted:
    """Any history field of the parent, on its mass or staggered grid."""

    def __init__(self, state, _stepper):
        self.state = state

    def __getitem__(self, name):
        shape = {"U": self.state.u, "V": self.state.v, "W": self.state.w,
                 "PH": self.state.php, "PHB": self.state.php, "MU": self.state.mup,
                 "MUB": self.state.mup}.get(name, self.state.thp).shape
        return np.ones(shape, dtype=np.float32)

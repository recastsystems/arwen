"""Moves, births, starts and cadences that fall between two steps of the outer domain.

An 18 s step does not divide 300 s.  Every such time was refused ("it can
never fire"), or passed the check and stopped the run at its first leg
boundary.  Each is now taken on the first step at or after it, as wrf.exe
takes its history alarm, a move and a nest's start, and the load names the
time used.  A time on a step is what it was.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta
from fractions import Fraction
from types import SimpleNamespace

import pytest

from gpuwm.core import uh_diag
from gpuwm.core.clock import build_schedule, execute_schedule, resolve_clock
from gpuwm.core.nest_spawn import SpawnConfig
from gpuwm.core.relocation_runner import ManualMoveProvider, RelocationRunner
from gpuwm.core.storm_tracking import FollowConfig, StormTracker
from gpuwm.experiment import RelocationConfig, ScheduledRelocationMove, load_experiment
from test_clock import _chain_experiment
from test_experiment import _write
from test_timed_nest_births import _carry_to, _case, _tree, _walk

STEP = 18
MOVES = (ScheduledRelocationMove(300.0, 1, 0), ScheduledRelocationMove(600.0, 0, 2),
         ScheduledRelocationMove(605.0, 3, -1), ScheduledRelocationMove(900.0, -1, 0))


def _schedule(step=STEP):
    return SimpleNamespace(period_ticks=step, clock=SimpleNamespace(tick_den=1))


def _runner(cadence, moves=(), provider=None, step=STEP):
    follow = None if moves else FollowConfig(
        field="uh", threshold=50.0, fallback_threshold=25.0, search_margin_cells=10, min_shift_cells=1,
        max_shift_cells=4, cooldown_seconds=300.0)
    return RelocationRunner(
        config=RelocationConfig(enabled=True, grid_id=2, cadence_seconds=cadence,
                                moves=moves, follow=follow),
        schedule=_schedule(step), provider=provider, on_child_built=lambda *a: None)


def _due(runner, upto, step=STEP, adaptive=False):
    cfg = SimpleNamespace(grid_id=1, run=SimpleNamespace(use_adaptive_time_step=adaptive))
    model = SimpleNamespace(root=SimpleNamespace(cfg=cfg), schedule=_schedule(step))
    return [t for t in range(0, upto + 1, step)
            if runner.is_due(model, {1: SimpleNamespace(ticks=t)})]


# --- the times used ------------------------------------------------------

def test_a_time_between_two_steps_is_taken_at_the_later_one():
    from gpuwm.experiment import step_at_or_after

    assert [int(step_at_or_after(t, Fraction(18))) for t in (1, 18, 300, 306, 900)] == [
        18, 18, 306, 306, 900]
    assert step_at_or_after(100.0, Fraction(20, 3)) == 100
    assert step_at_or_after(101.0, Fraction(20, 3)) == Fraction(320, 3)
    # 33.333333 s is five steps of 20/3 s written in decimals.
    assert step_at_or_after(33.333333, Fraction(20, 3)) == Fraction(100, 3)


@pytest.mark.parametrize("cadence, expected", [
    (300.0, [306, 612, 900, 1206]), (9.0, list(range(18, 1207, 18))),
    (360.0, [360, 720, 1080])])
def test_a_cadence_acts_on_the_first_step_at_or_after_each_multiple(cadence, expected):
    assert _due(_runner(cadence), 1206) == expected


def test_the_looks_of_a_follower_are_the_history_times_of_its_parent():
    """A reflectivity follower reads the plane its parent keeps at history times."""
    exp = _chain_experiment((1,), run_seconds=1800.0)
    root = exp.domains[0]
    root = replace(root, time_step=STEP, history_interval_s=300.0, run=replace(
        root.run, dt=float(STEP), output_interval_s=300.0, radt=0.0, cudt_minutes=0.0))
    exp = replace(exp, run_seconds=1800.0, restart_interval_s=0.0, domains=(root,))
    clock = resolve_clock(exp)
    frames = [t // clock.tick_den for t in clock.root.history_offsets(clock.run_ticks)]
    assert frames[1:] == _due(_runner(300.0), 1800) == [306, 612, 900, 1206, 1512, 1800]


def test_an_adaptive_clock_looks_at_the_multiples_themselves():
    runner = _runner(300.0)
    clocks = {1: SimpleNamespace(ticks=290)}
    assert runner.next_deadline_ticks(clocks) == 300
    assert _due(runner, 900, step=10, adaptive=True) == []  # its nominal step is 18 s
    model = SimpleNamespace(schedule=_schedule(), root=SimpleNamespace(cfg=SimpleNamespace(
        grid_id=1, run=SimpleNamespace(use_adaptive_time_step=True))))
    assert [t for t in range(1, 901)
            if runner.is_due(model, {1: SimpleNamespace(ticks=t)})] == [300, 600, 900]


# --- moves ---------------------------------------------------------------

def _asked(provider, times):
    return {t: got for t in times if (got := provider(None, None, float(t))) is not None}


def test_a_move_is_taken_once_and_moves_of_one_step_are_one_move():
    provider = ManualMoveProvider(MOVES)
    provider.window_seconds = float(STEP)
    assert _asked(provider, range(STEP, 1801, STEP)) == {306: (1, 0), 612: (3, 1), 900: (-1, 0)}
    assert provider.unconsumed() == () and provider.behind_the_clock() == ()


@pytest.mark.parametrize("resumed_at, behind, taken", [
    (612, 1, {612: (3, 1), 900: (-1, 0)}), (630, 3, {900: (-1, 0)})])
def test_a_run_carried_on_takes_the_moves_the_first_part_did_not(resumed_at, behind, taken):
    """A checkpoint is written before the moves of its own time."""
    provider = ManualMoveProvider(MOVES)
    provider.window_seconds = float(STEP)
    assert _asked(provider, range(resumed_at, 1801, STEP)) == taken
    assert len(provider.behind_the_clock()) == behind


def test_the_runner_gives_the_moves_the_length_of_its_step():
    provider = ManualMoveProvider((ScheduledRelocationMove(300.0, 1, 0),))
    runner = _runner(None, moves=MOVES, provider=provider)
    asked = []

    class Stop(Exception):
        pass

    def node(_grid_id):
        asked.append(provider.window_seconds)
        raise Stop

    cfg = SimpleNamespace(grid_id=1, run=SimpleNamespace(use_adaptive_time_step=False))
    model = SimpleNamespace(root=SimpleNamespace(cfg=cfg), schedule=_schedule(), node=node)
    with pytest.raises(Stop):
        runner.on_period_begin(model, {1: SimpleNamespace(ticks=306, elapsed_seconds=306.0)})
    assert asked == [18.0]


# --- a rule that asks how long ago the last look was ---------------------

def test_a_cooldown_of_one_cadence_does_not_skip_a_look():
    """612 and 900 s are 288 s apart; a 300 s cooldown must not skip 900 s."""
    from gpuwm.core.storm_tracking import _waited

    tracker = StormTracker(FollowConfig(
        field="uh", threshold=50.0, fallback_threshold=25.0, search_margin_cells=10, min_shift_cells=1,
        max_shift_cells=4, cooldown_seconds=300.0))
    _runner(300.0, provider=tracker)
    assert tracker.uneven_cadence_seconds == 300.0
    assert _waited(900.0, 612.0, tracker.uneven_cadence_seconds) == 300.0
    assert _waited(612.0, 306.0, tracker.uneven_cadence_seconds) == 306.0
    even = StormTracker(tracker.config)
    _runner(360.0, provider=even)
    assert even.uneven_cadence_seconds is None and _waited(720.0, 360.0, None) == 360.0


def test_a_track_has_a_row_for_every_interval(tmp_path):
    from gpuwm.core.storm_track_writer import TrackConfig, TrackWriter

    def rows(cadence, interval):
        writer = TrackWriter(TrackConfig("track.csv", interval_seconds=interval),
                             initial_time=datetime(2026, 9, 9), outdir=tmp_path / f"{cadence}{interval}")
        follow = FollowConfig(field="pressure", threshold=1010.0, level_hpa=0,
                              search_margin_cells=10, min_shift_cells=1, max_shift_cells=4,
                              cooldown_seconds=0.0)
        runner = RelocationRunner(
            config=RelocationConfig(enabled=True, grid_id=2, cadence_seconds=cadence, follow=follow),
            schedule=_schedule(), track_writer=writer, on_child_built=lambda *a: None)
        fix, out = SimpleNamespace(found=None, evidence={}), []
        for t in [0, *_due(runner, 1800)]:
            if (writer.emit(fix, t=float(t), parent_state=None) or {}).get("no_signal"):
                out.append(t)
        writer.close()
        return out

    assert rows(300.0, 300.0) == [0, 306, 612, 900, 1206, 1512, 1800]
    assert rows(300.0, 600.0) == [0, 612, 1206, 1800]
    assert rows(360.0, 360.0) == [0, 360, 720, 1080, 1440, 1800]


@pytest.mark.parametrize("elapsed, nearest, wanted", [
    (0.0, None, 306.0), (306.0, None, 612.0),
    # An adaptive clock can stand between the multiple and its step, where a
    # checkpoint of 600 s is written: the look of 612 s is still to come.
    (600.0, None, 612.0), (605.0, None, 612.0), (612.0, None, 900.0),
    # The first look that reads the field at or after a known time.
    (306.0, 612.0, 612.0), (306.0, 601.0, 612.0), (306.0, 613.0, 900.0)])
def test_a_run_carried_on_between_a_multiple_and_its_step_keeps_the_look(
        elapsed, nearest, wanted):
    from types import SimpleNamespace

    from gpuwm.runtime import spawn_leg_boundary

    root = SimpleNamespace(time_step=18, time_step_fract_num=0, time_step_fract_den=1)
    runner = SimpleNamespace(
        needs_boundaries=True, experiment=SimpleNamespace(root=root),
        next_timed_instant=lambda t: None, next_decision_time=lambda t: nearest)
    assert spawn_leg_boundary(runner, elapsed, leg=300.0, total=1800.0) == wanted
    if nearest is None:
        # A follower that keeps the leg on its own interval, as well.
        assert spawn_leg_boundary(runner, elapsed, leg=1800.0, total=1800.0,
                                  relocation_cadence_s=300.0) == wanted


# --- births and the legs of a run with nests born during it --------------

def _at_step(exp, step):
    """The 60 s case at another outer step."""
    def stepped(dc):
        dt = float(step) if dc.parent_id == 0 else float(step) / dc.parent_time_step_ratio
        root = dict(time_step=int(step)) if dc.parent_id == 0 else {}
        return replace(dc, run=replace(dc.run, dt=dt), **root)
    return replace(exp, domains=tuple(stepped(dc) for dc in exp.domains))


def test_a_birth_between_two_steps_is_on_the_later_one(monkeypatch):
    dexp = _at_step(_case(run_s=1800.0, root_history_s=900.0, at_s=300.0,
                          child_history_s=900.0), STEP)
    stepped = []
    model, runner = _tree(monkeypatch, dexp, stepped=stepped)
    _walk(model, dexp, runner)
    assert runner.birth_times == {2: 306.0}
    assert stepped.count(1) == 100 and stepped.count(2) == 3 * (1800 - 306) // STEP


@pytest.mark.parametrize("look", ["history", "cadence_s"])
def test_the_watch_of_a_nest_is_asked_on_steps(monkeypatch, look):
    """A 300 s look at an 18 s step stopped the run at 300 s: the leg's end
    was no whole number of steps."""
    from gpuwm.runtime import _spawn_leg_seconds, resume_boundary_due

    dexp = _at_step(_case(run_s=1800.0, root_history_s=300.0 if look == "history" else 900.0,
                          child_history_s=900.0), STEP)
    root, slot = dexp.domains
    dexp = replace(dexp, domains=(root, replace(slot, spawn=SpawnConfig(
        trigger="uh", threshold=75.0, earliest_s=0.0, latest_s=1800.0,
        cadence_s=300.0 if look == "cadence_s" else None))))
    assert _spawn_leg_seconds(dexp) == 300.0
    def tree():
        model, runner = _tree(monkeypatch, dexp, stepped=[])
        run = model.root.cfg.run
        model.root.state.scratch((int(run.ny), int(run.nx)), uh_diag.UH_SPAWN_WINDOW_SLOT)
        return model, runner

    model, runner = tree()
    asked = []
    real = runner.on_leg_boundary
    monkeypatch.setattr(runner, "on_leg_boundary",
                        lambda model, *, t, **kw: (asked.append(t), real(model, t=t, **kw))[1])
    _walk(model, dexp, runner)
    assert asked == [306.0, 612.0, 900.0, 1206.0, 1512.0]
    # A run carried on from a checkpoint at one of these owes the question.
    model, runner = tree()
    for t, owed in ((306.0, True), (324.0, False), (900.0, True), (288.0, False)):
        _carry_to(model, t)
        assert resume_boundary_due(model, runner, leg=300.0, total=1800.0) is owed


# --- the start of a nest that starts later -------------------------------

def _late(offset_s, *, step=54, ratio=3, run_s=7560.0, history=3600.0, adaptive=False, **nest):
    exp = _chain_experiment((1, ratio), run_seconds=run_s)
    domains = []
    for dc in exp.domains:
        dt = float(step) if dc.parent_id == 0 else float(step) / ratio
        run = replace(dc.run, dt=dt, output_interval_s=history, cu_physics=0, ra_physics=0,
                      ra_lw_physics=0, ra_sw_physics=0, bl_pbl_physics=0, sf_sfclay_physics=0,
                      sf_surface_physics=0, use_adaptive_time_step=adaptive)
        extra = (dict(time_step=step) if dc.parent_id == 0 else
                 dict(start_time=exp.start_time + timedelta(seconds=offset_s), **nest))
        domains.append(replace(dc, run=run, history_interval_s=history, **extra))
    return replace(exp, restart_interval_s=0.0, domains=tuple(domains))


@pytest.mark.parametrize("adaptive", [False, True])
def test_a_late_nest_opens_on_the_next_step_and_keeps_its_hours(adaptive):
    exp = _late(3600.0, adaptive=adaptive)
    clock = resolve_clock(exp)
    nest, den = clock.spec(2), clock.tick_den
    assert nest.start_ticks == 3618 * den            # 67 steps of 54 s
    assert exp.domain_start_offset_exact(2) == 3600  # the time its input is dated
    frames = [3618 + t / den for t in nest.history_offsets(clock.run_ticks - nest.start_ticks)]
    assert frames == [3618.0, 7200.0]
    assert nest.interval_origin == 3600 * den


def test_a_late_nest_steps_from_the_step_it_opens_on():
    exp = _late(3600.0)
    clock = resolve_clock(exp)
    clocks = {gid: clock.domain_clock(gid) for gid in (1, 2)}
    first, frames = [], []
    execute_schedule(
        build_schedule(exp, clock), clocks=clocks,
        on_step=lambda gid, c: first.append(getattr(c, "ticks", c)) if gid == 2 and not first else None,
        on_history=lambda gid, ticks: frames.append(ticks) if gid == 2 else None)
    assert first == [3618] and frames == [3618, 7200]


def test_a_late_nests_quick_looks_and_full_frames_keep_their_hours():
    from gpuwm.io.wrfout import quicklook_selection

    exp = _late(3600.0, run_s=10800.0, history=900.0, full_history_interval_s=3600.0)
    clock = resolve_clock(exp)
    spec = clock.spec(2)
    node = SimpleNamespace(clock=clock.domain_clock(2), cfg=SimpleNamespace(
        full_history_interval_s=3600.0, quicklook_output="quick"))
    at = [spec.start_ticks + t for t in spec.history_offsets(clock.run_ticks - spec.start_ticks)]
    assert at == [3618, 4500, 5400, 6300, 7200, 8100, 9000, 9900, 10800]
    full = [t for t in at if quicklook_selection(node, t) is None]
    assert full == [3618, 7200, 10800]
    # The maxima a frame carries run from the last full frame before it.
    assert [spec.last_window_offset(t - 3618) + 3618 for t in (3636, 4500, 7182, 7200, 9000)] == [
        3618, 3618, 3618, 7200, 7200]


def test_a_nest_of_a_late_nest_opens_on_its_parents_step():
    exp = _late(3600.0)
    third = replace(exp.domains[1], grid_id=3, parent_id=2, parent_time_step_ratio=3,
                    run=replace(exp.domains[1].run, dt=6.0))
    for asked, used in ((3600.0, 3618), (3625.0, 3636), (3636.0, 3636)):
        tree = replace(exp, domains=(*exp.domains, replace(
            third, start_time=exp.start_time + timedelta(seconds=asked))))
        assert tree.domain_first_step_offset_exact(3) == used


@pytest.mark.parametrize("offset_s", [0.0, 60.0, 5400.0])
def test_a_start_on_a_step_is_what_it_was(offset_s):
    exp = _late(offset_s, step=60)
    assert exp.domain_first_step_offset_exact(2) == exp.domain_start_offset_exact(2)
    spec = resolve_clock(exp).spec(2)
    assert (spec.start_ticks, spec.history_begin_ticks, spec.history_birth_frame,
            spec.interval_origin_ticks) == (offset_s, 0, False, None)


# --- what the load says --------------------------------------------------

@pytest.mark.parametrize("d02, said", [
    ("start_time = 1974-04-03T12:00:50",
     "the nest starts at the next one, 60 s into the run, from the input of its start_time"),
    ('spawn = { trigger = "time", at_s = 70.0 }', "the nest is born at the next one, 120 s"),
    ('spawn = { trigger = "uh", threshold = 75.0, earliest_s = 60.0, latest_s = 3600.0, cadence_s = 100.0 }',
     "its trigger is asked on the first step at or after each interval, at 120 s, 240 s, 300 s"),
    ("moves = [{ at_seconds = 70.0, di_parent_cells = 1 }]",
     "the nest moves at the next one, 120 s"),
])
def test_the_load_names_the_time_used(tmp_path, capsys, d02, said):
    load_experiment(_write(tmp_path, d02=d02))
    assert said in " ".join(capsys.readouterr().err.split())


def test_the_load_says_nothing_for_times_on_a_step(tmp_path, capsys):
    for d02 in ("start_time = 1974-04-03T12:01:00", 'spawn = { trigger = "time", at_s = 120.0 }',
                "moves = [{ at_seconds = 60.0, di_parent_cells = 1 }]"):
        load_experiment(_write(tmp_path, d02=d02))
    said = capsys.readouterr().err
    assert "outer domain" not in said and "of its parent" not in said


@pytest.mark.parametrize("d02", [
    'spawn = { trigger = "time", at_s = 3590.0 }',
    "moves = [{ at_seconds = 3590.0, di_parent_cells = 1 }]",
    "start_time = 1974-04-03T12:59:50"])
def test_a_time_inside_the_last_step_is_refused(tmp_path, d02):
    """Taken at the end of that step it would be the end of the run."""
    from test_experiment import BASE

    text = BASE.format(experiment="restart_interval_s = 0.0", shared="", d01="", d02=d02)
    import re
    text = re.sub(r"run_seconds = [0-9.]+", "run_seconds = 3600.0", text)
    with pytest.raises(ValueError, match="end of the run|past|never"):
        load_experiment(_write(tmp_path, text=text))

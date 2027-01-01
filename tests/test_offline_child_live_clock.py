"""A downscaled child on the variable step: its dates, its clock after a stop, and where its steps end."""
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.offline_child_clock import LiveSteps, clock_block, mark_at, mark_seconds, set_clock
from gpuwm.offline_child_run import _SegmentCounts, _child_boundary_clock, child_cadence


def _cfg(**changes):
    from gpuwm.config import RunConfig
    return RunConfig(**{**dict(
        nx=40, ny=40, nz=30, ztop=16000.0, dx=1000.0, dy=1000.0, dt=5.0, grid_id=2, specified=True, run_seconds=600.0,
        output_interval_s=60.0, restart_interval_s=300.0, use_adaptive_time_step=True), **changes})


def _clock(cfg, seams=None, interval=60.0):
    cadence = child_cadence(cfg, health_interval_seconds=60.0)
    return _child_boundary_clock(cfg, lbc_interval_seconds=interval, steps=cadence.steps,
                                 output_steps=cadence.output_steps, seam_seconds=seams), cadence


@pytest.fixture
def courant(monkeypatch):
    """The step's Courant numbers, as (vertical, horizontal), without a card."""
    dycore = pytest.importorskip("gpuwm.core.dycore")
    now = [0.4, 0.4]
    monkeypatch.setattr(dycore, "take_adaptive_cfl", lambda grid_id: tuple(now))
    monkeypatch.setattr(dycore, "enable_wrf_cfl_recording", lambda: None)
    monkeypatch.setattr(dycore, "reset_wrf_cfl_recording", lambda: None)
    return now


def _run(clock, cadence, cfg, courant, *, until=None):
    child = SimpleNamespace(physics=None, elapsed_seconds=0.0)
    live = LiveSteps(clock, child, cfg, None, unit=mark_seconds(cfg), dates=cadence.checkpoint_due)
    rows = []
    for mark in live.numbers():
        if clock.lbc_reset_due():
            clock.mark_force()
        clock.prepare_step()
        clock.advance()
        rows.append((mark, clock.step_ticks, float(clock.dtbc_fp32), live.cfg.dt, live.cfg.time_step_sound))
        # A flow that quickens: the step has to follow.
        courant[0] = min(2.0, 0.3 + 0.02 * clock.step_count) * live.cfg.dt / 5.0
        if until is not None and clock.elapsed_seconds >= until:
            break
    return rows


def test_the_dates_of_a_variable_child_are_clock_marks():
    cadence = child_cadence(_cfg(), health_interval_seconds=60.0)
    assert mark_seconds(_cfg()) == Fraction(1, 100)
    assert (cadence.steps, cadence.output_steps, cadence.restart_steps) == (60000, 6000, 30000)
    assert cadence.checkpoint_due == {30000, 60000}
    fixed = child_cadence(_cfg(use_adaptive_time_step=False), health_interval_seconds=60.0)
    assert mark_seconds(_cfg(use_adaptive_time_step=False)) is None
    assert (fixed.steps, fixed.output_steps, fixed.checkpoint_due) == (120, 12, {60, 120})


def test_marks_are_whole_or_between_two():
    assert mark_at(300, 3) == 100 and isinstance(mark_at(300, 3), int)
    assert mark_at(301, 3) == Fraction(301, 3) and mark_at(301, 3) % 100 != 0


def test_the_steps_vary_and_land_on_every_date(courant):
    cfg = _cfg()
    clock, cadence = _clock(cfg)
    rows = _run(clock, cadence, cfg, courant)
    ends = [mark for mark, *_ in rows]
    assert set(range(6000, 60001, 6000)) <= set(ends)
    assert ends[-1] == cadence.steps and clock.ticks == clock.run_ticks
    assert len({ticks for _, ticks, *_ in rows}) > 3
    assert all(dt == pytest.approx(ticks / clock.tick_den) for _, ticks, _, dt, _ in rows)
    # The edge's own time starts again with each of the parent's frames.
    for end, _, into, *_ in rows:
        assert into == pytest.approx((end - 1) % 6000 / 100 + 0.01, abs=2e-3)


def test_the_steps_land_on_uneven_parent_frames(courant):
    cfg = _cfg(output_interval_s=300.0)
    seams = (0.0, 47.0, 180.0, 511.0)
    clock, cadence = _clock(cfg, seams=seams, interval=331.0)
    rows = _run(clock, cadence, cfg, courant)
    ends = {mark for mark, *_ in rows}
    assert {4700, 18000, 51100} <= ends and 33100 not in ends
    first = {end: into for end, _, into, *_ in rows}
    for seam in (4700, 18000, 51100):
        after = min(end for end in ends if end > seam)
        assert first[after] == pytest.approx((after - seam) / 100, abs=1e-3)


def test_a_child_carried_on_takes_the_steps_of_the_unbroken_one(courant):
    cfg = _cfg()
    clock, cadence = _clock(cfg)
    whole = _run(clock, cadence, cfg, courant)
    courant[:] = [0.4, 0.4]
    first, _ = _clock(cfg)
    before = _run(first, cadence, cfg, courant, until=300.0)
    header = clock_block(first)
    second, _ = _clock(cfg)
    set_clock(second, 30000 * second.tick_den // 100, header)
    assert (second.ticks, second.step_count) == (first.ticks, first.step_count)
    # A new process has measured no Courant number yet; the step to a date remembers the one before.
    courant[:] = [0.0, 0.0]
    after = _run(second, cadence, cfg, courant)
    assert before + after == whole


def test_a_checkpoint_of_a_fixed_step_is_refused_by_name():
    clock, _ = _clock(_cfg())
    with pytest.raises(ValueError, match="use_adaptive_time_step = false"):
        set_clock(clock, 30000, {"dtbc_fp32_bits": 0})


def test_a_reader_counts_steps_and_not_marks(courant):
    cfg = _cfg()
    clock, cadence = _clock(cfg)
    told = _SegmentCounts.of(SimpleNamespace(), None, clock, None, mark_seconds(cfg))
    assert told.step(cadence.steps) == 120
    live = LiveSteps(clock, SimpleNamespace(physics=None, elapsed_seconds=0.0), cfg, None, unit=mark_seconds(cfg),
                     dates=cadence.checkpoint_due)
    steps = live.numbers()
    mark = next(steps)
    clock.prepare_step()
    clock.advance()
    assert live.told(mark) == 1
    assert live.told(cadence.steps) > 1


def test_the_calendar_of_the_physics_is_the_ordinary_runs():
    cfg = _cfg(sf_sfclay_physics=1, bl_pbl_physics=1, bldt=0.0, ra_lw_physics=4, ra_sw_physics=4, radt=12.0)
    clock, _ = _clock(cfg)
    assert clock.spec.radt_ticks == 12 * 60 * clock.tick_den
    assert clock.spec.bldt_ticks == clock.spec.step_ticks
    fixed, _ = _clock(_cfg(use_adaptive_time_step=False))
    assert fixed.spec.radt_ticks is None and fixed.spec.lbc_round_ticks == 1
    np.testing.assert_equal(fixed.tick_den, 1)


@pytest.mark.parametrize("where", ["in the step", "while the next step's length is chosen"])
def test_a_lost_stop_ends_a_variable_child_before_its_next_step(monkeypatch, where):
    """The step loop of ``_run`` with a stop that nobody passes on: its length may have been chosen, no step is taken."""
    import signal

    from gpuwm import signal_report
    dycore = pytest.importorskip("gpuwm.core.dycore")
    clock, cadence = _clock(_cfg())

    def lost():
        try:
            signal.raise_signal(signal.SIGINT)
            for _ in range(1000):               # the handler runs at one of these
                pass
        except BaseException:
            pass

    def courant_numbers(grid_id):
        if where != "in the step" and clock.step_count == 3 and signal_report.ASKED is None:
            lost()
        return 0.4, 0.4

    monkeypatch.setattr(dycore, "take_adaptive_cfl", courant_numbers)
    monkeypatch.setattr(dycore, "enable_wrf_cfl_recording", lambda: None)
    monkeypatch.setattr(dycore, "reset_wrf_cfl_recording", lambda: None)
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with pytest.raises(KeyboardInterrupt), signal_report.no_stop_is_lost():
            live = LiveSteps(clock, SimpleNamespace(physics=None, elapsed_seconds=0.0), _cfg(), None,
                             unit=mark_seconds(_cfg()), dates=cadence.checkpoint_due)
            for _mark in live.numbers():
                if signal_report.ASKED is not None:
                    signal_report.stop_now()
                if clock.lbc_reset_due():
                    clock.mark_force()
                clock.prepare_step()
                clock.advance()
                if where == "in the step" and clock.step_count == 3:
                    lost()
    finally:
        signal.signal(signal.SIGINT, before)
    assert clock.step_count == 3 and clock.ticks < clock.run_ticks


def test_the_step_loop_looks_for_a_stop_first_with_either_step():
    """The loop itself needs a card, so its head is read."""
    import ast
    import inspect
    import textwrap

    from gpuwm import offline_child_run
    tree = ast.parse(textwrap.dedent(inspect.getsource(offline_child_run._run)))
    loops = [node for node in ast.walk(tree) if isinstance(node, ast.For) and "live.numbers()" in ast.unparse(node.iter)]
    assert len(loops) == 1 and "range(first_step, steps + 1)" in ast.unparse(loops[0].iter)
    assert ast.unparse(loops[0].body[0]) == "if signal_report.ASKED is not None:\n    signal_report.stop_now()"

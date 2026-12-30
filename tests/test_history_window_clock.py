"""The interval maxima begin at the frames that were written.

``UP_HELI_MAX``, ``W_UP_MAX``, ``REFD_MAX``, ``WSPD10MAX`` and ``W_MEAN`` say
"in history interval".  The window was restarted on multiples of the interval
from the domain's own start, and only when a step began within a hundredth of
a step of one.  Hourly frames at a 54 s step are written at 3618, 7236 and
10800 s, so the first restart came at 10800 s: the second hour's maxima held
the first hour's storm and the third hour's held both.  A nest born at 660 s
with hourly frames restarted at 4260 s, and what it did between 3600 and 4260 s
was in neither frame.
"""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.core import clock as clocks
from gpuwm.core import nwp_diagnostics as nwp
from gpuwm.core.state import refresh_model_time


def _spec(step, interval, *, start=0, begin=0, birth=False, interval2=None, change=0):
    unit = 1 if interval == 0 or interval % step == 0 else step
    return clocks.DomainTicks(
        grid_id=1, parent_id=0, parent_time_step_ratio=1, step_ticks=step,
        dt_fp32=np.float32(step), history_ticks=interval, restart_ticks=None,
        radt_ticks=None, stepra=None, cudt_ticks=None, stepcu=None,
        bldt_ticks=None, stepbl=None, start_ticks=start, history_begin_ticks=begin,
        history_birth_frame=birth, history_interval2_ticks=interval2,
        history_interval_change_ticks=change, history_round_ticks=unit)


def _windows(spec, run):
    """[(window start, window end)] the maxima cover, in the domain's own seconds, and the frames written."""
    clock = clocks.DomainClock(spec=spec, tick_den=1, run_ticks=run)
    clock.ticks = spec.start_ticks
    state = SimpleNamespace(_scratch={"nwp_rho": object()})
    opened, windows, frames = None, [], []
    while clock.ticks < run:
        refresh_model_time(state, clock, kernel_launch=True)
        own = clock.ticks - spec.start_ticks
        weight = nwp.window_weight(own, float(spec.step_ticks), float(spec.history_ticks),
                                   since_frame=state._history_window[0])
        if weight >= 1.0:
            opened = own
        # The running mean is the time mean since the window opened.
        assert weight == pytest.approx(spec.step_ticks / (own + spec.step_ticks - opened))
        if clock.history_rings_within_step():
            assert state._history_window[1]
            frames.append(own + spec.step_ticks)
            windows.append((opened, own + spec.step_ticks))
        clock.ticks += spec.step_ticks
    return windows, frames


@pytest.mark.parametrize("name,spec,run,expected", [
    ("a step that divides the hour", _spec(60, 3600), 10800,
     [(0, 3600), (3600, 7200), (7200, 10800)]),
    ("hourly frames at a 54 s step", _spec(54, 3600), 10800,
     [(0, 3618), (3618, 7236), (7236, 10800)]),
    ("a nest born at 660 s, frames on the root's hours",
     _spec(20, 3600, start=660, begin=2940, birth=True), 10800,
     [(0, 2940), (2940, 6540), (6540, 10140)]),
    ("a first frame at 30 min, then hourly", _spec(60, 3600, begin=1800), 9000,
     [(0, 1800), (1800, 5400), (5400, 9000)]),
    ("hourly, then every three hours", _spec(60, 3600, interval2=10800, change=7200), 28800,
     [(0, 3600), (3600, 7200), (7200, 18000), (18000, 28800)]),
])
def test_each_window_runs_from_the_last_frame_to_the_next(name, spec, run, expected):
    windows, frames = _windows(spec, run)
    assert windows == expected, name
    assert frames == [end for _, end in expected]


def test_a_domain_that_writes_no_history_has_one_window():
    clock = clocks.DomainClock(spec=_spec(60, 0), tick_den=1, run_ticks=7200)
    clock.ticks = 5400
    assert clock.history_window() == (5400.0, False)


def test_the_latest_frame_is_the_one_the_forward_walk_passed():
    rng = np.random.default_rng(7)
    for _ in range(200):
        step = int(rng.integers(1, 90))
        interval = int(rng.integers(step, 4000))
        begin = -(-int(rng.integers(0, 3000)) // step) * step if rng.random() < .5 else 0
        spec = _spec(step, interval, begin=begin)
        if rng.random() < .4:
            spec = replace(spec, history_interval2_ticks=interval * 2,
                           history_interval_change_ticks=begin + interval * 3 // step * step)
        rings = [at for at in range(0, step * 400, step) if spec.history_offset_due(at)]
        for own in range(0, step * 400, step):
            before = [at for at in rings if at <= own]
            assert spec.last_history_offset(own) == (before[-1] if before else 0)


def test_without_a_clock_a_fixed_step_restarts_after_each_written_frame():
    """The direct step interface: elapsed time, the step and the interval only."""
    for dt in (54.0, 60.0, 7.0, 45.0, 100.0 / 3.0):
        resets, mean_span = [], None
        for step in range(int(4 * 3600 / dt)):
            weight = nwp.window_weight(step * dt, dt, 3600.0, fixed_step=True)
            if weight >= 1.0:
                resets.append(step)
            assert weight == pytest.approx(1.0 / (step - resets[-1] + 1), rel=1e-6)
        assert resets == [int(np.ceil(hour * 3600.0 / dt - 1e-6)) for hour in range(len(resets))]


def test_the_single_domain_loop_finds_the_latest_frame():
    from fractions import Fraction

    from gpuwm.runtime import history_window_step

    hourly_54 = Fraction(3600, 54)
    assert [history_window_step(n, hourly_54) for n in (0, 1, 66, 67, 133, 134, 199, 200)] == [
        0, 0, 0, 67, 67, 134, 134, 200]
    assert history_window_step(100, 60, history_begin_outer_step=30) == 90
    assert history_window_step(200, 60, history_interval2_steps=180,
                               history_interval_change_step=120) == 120


@pytest.mark.parametrize("since,rings", [(0.0, 0), (60.0, 0), (3540.0, 1)])
def test_afwa_reads_the_same_frames(since, rings):
    from gpuwm.core.afwa_diagnostics import output_due

    cfg = SimpleNamespace(output_interval_s=3600.0, dt=60.0)
    state = SimpleNamespace(elapsed_seconds=3600.0 + since, domain_start_offset=660.0,
                            _history_window=(since, bool(rings)))
    assert output_due(state, cfg) == rings


def test_a_quick_look_leaves_the_maxima_running_until_the_full_frame(tmp_path):
    """``gpuwm domain --quicklook-interval 300`` between hourly frames, with ``nwp_diagnostics = 1``.

    Every quick-look alarm opened a new window: the hourly UP_HELI_MAX, WSPD10MAX and
    HAIL_MAX2D held the last five minutes of the hour, beside severe weather maxima of the
    whole hour in the same file.
    """
    from gpuwm.io.wrfout import quicklook_selection
    from test_quicklook_disk_projection import _experiment

    exp = _experiment(tmp_path, "quicklook = { every_s = 300.0 }")
    fine = next(domain for domain in exp.domains if domain.quicklook_output is not None)
    full = int(fine.full_history_interval_s)
    clock = clocks.resolve_clock(exp).domain_clock(fine.grid_id)
    clock.ticks = clock.spec.start_ticks
    node = SimpleNamespace(cfg=fine, clock=clock)
    state = SimpleNamespace(_scratch={"nwp_rho": object()})
    opened, windows, quick = None, [], 0
    while clock.elapsed_seconds < 2 * full:
        refresh_model_time(state, clock, kernel_launch=True)
        if nwp.window_weight(clock.elapsed_seconds, float(fine.run.dt), float(fine.run.output_interval_s),
                             since_frame=state._history_window[0]) >= 1.0:
            opened = clock.elapsed_seconds
        rings = state._history_window[1]
        clock.advance()
        if rings and quicklook_selection(node, clock.ticks) is None:
            windows.append((opened, clock.elapsed_seconds))
        quick += bool(rings) and quicklook_selection(node, clock.ticks) is not None
    assert windows == [(0, full), (full, 2 * full)]
    assert quick == 2 * (full // 300 - 1)


def test_the_maxima_open_only_at_whole_frames_that_were_written():
    """Every begin, rounding and second interval: the window opens at the last frame the writer calls a whole one.

    With quick looks, hourly frames and ``history_interval2_s = 7200`` after two hours, a window opened at 3 h, where
    no file is written: the frame of 4 h missed the storm of the third hour.
    """
    from gpuwm.io.wrfout import quicklook_selection

    def whole(spec, at):
        cfg = SimpleNamespace(full_history_interval_s=float(spec.history_full_ticks), quicklook_output=object())
        clock = SimpleNamespace(spec=spec, tick_den=1, dfi_start_ticks=0)
        return quicklook_selection(SimpleNamespace(cfg=cfg, clock=clock), spec.start_ticks + at) is None

    late = replace(_spec(60, 300, interval2=7200, change=7200), history_full_ticks=3600)
    assert [late.last_window_offset(at) for at in (300, 3600, 7140, 7200, 10800, 14340, 14400)] == [
        0, 3600, 3600, 7200, 7200, 7200, 14400]
    rng = np.random.default_rng(11)
    for _ in range(60):
        step = int(rng.integers(1, 60))
        quick = int(rng.integers(step, 700))
        begin = -(-int(rng.integers(0, 3000)) // step) * step if rng.random() < .5 else 0
        spec = replace(_spec(step, quick, begin=begin), history_full_ticks=quick * int(rng.integers(2, 13)))
        if rng.random() < .4:
            spec = replace(spec, history_interval2_ticks=quick * int(rng.integers(2, 20)),
                           history_interval_change_ticks=(begin + quick * 3) // step * step)
        closed = [at for at in range(0, step * 200, step) if spec.history_offset_due(at) and whole(spec, at)]
        for own in range(0, step * 200, step):
            before = [at for at in closed if at <= own]
            assert spec.last_window_offset(own) == (before[-1] if before else 0)


@pytest.mark.parametrize("den,step", [(1, 60), (3, 20)])
def test_the_model_clock_runs_on_past_194_days(den, step):
    """A climate run stopped with an AssertionError at 2**24 s: the clock refused its own REAL image."""
    run = 400 * 86400 * den
    clock = clocks.DomainClock(spec=_spec(step, 3600 * den), tick_den=den, run_ticks=run)
    state = SimpleNamespace(_scratch={})
    clock.ticks = first = (2**24 * den) // step * step - 2 * step
    seen = []
    for _ in range(6):
        refresh_model_time(state, clock, kernel_launch=True)
        seen.append(state.elapsed_seconds)
        clock.advance()
    assert seen == pytest.approx([(first + k * step) / den for k in range(6)], abs=0.51)
    assert seen[-1] == (first + 5 * step) / den

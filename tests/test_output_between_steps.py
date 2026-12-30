"""Output on a step that does not divide the interval, as WRF writes it.

3.0.19 and earlier refused hourly output at 54 s (WRF's 6 x dx at 9 km) and
5 minute output at 18 s; wrf.exe writes on the first step at or after each.
"""
from __future__ import annotations

import dataclasses
from datetime import datetime, timedelta
from fractions import Fraction

import pytest

from gpuwm.core.clock import DomainClock, resolve_clock
from test_clock import _chain_experiment


def _tree(ratios, *, step, history, run_seconds, restart=0.0):
    """A chain of domains on a whole-second root step with one output interval."""
    exp = _chain_experiment(ratios, run_seconds=run_seconds)
    domains, dt = [], None
    for dc in exp.domains:
        import numpy as np
        dt = np.float32(step) if dc.parent_id == 0 else dt / np.float32(dc.parent_time_step_ratio)
        run = dataclasses.replace(dc.run, dt=float(dt), output_interval_s=history,
                                  radt=0.0, radt_minutes=0.0, cudt_minutes=0.0)
        extra = {"time_step": step} if dc.parent_id == 0 else {}
        domains.append(dataclasses.replace(dc, history_interval_s=history, run=run, **extra))
    return dataclasses.replace(exp, domains=tuple(domains), restart_interval_s=restart)


def _seconds(clock, index):
    spec = clock.domains[index]
    return [float(Fraction(at, clock.tick_den)) for at in
            spec.history_offsets(clock.run_ticks)]


def test_hourly_output_at_54_seconds_is_written_on_the_next_step():
    clock = resolve_clock(_tree((1, 3), step=54, history=3600.0, run_seconds=10800.0))
    assert _seconds(clock, 0) == [0.0, 3618.0, 7236.0, 10800.0]
    # The nest's 18 s step reaches the hour itself.
    assert _seconds(clock, 1) == [0.0, 3600.0, 7200.0, 10800.0]


def test_a_walk_of_the_clock_writes_the_same_frames():
    exp = _tree((1,), step=18, history=300.0, run_seconds=1800.0, restart=600.0)
    clock = resolve_clock(exp)
    spec = clock.domains[0]
    walked, held, restarts = [], [], []
    dom = DomainClock(spec, clock.tick_den, clock.run_ticks)
    for _ in range(clock.run_ticks // spec.step_ticks + 1):
        if dom.history_due():
            walked.append(dom.ticks)
        if dom.history_rings_within_step():
            held.append(dom.ticks + dom.step_ticks)
        if dom.restart_due():
            restarts.append(dom.ticks)
        dom.ticks += dom.step_ticks
    assert walked == [0, 306, 612, 900, 1206, 1512, 1800]
    # The step before each frame holds its reflectivity.
    assert held == [306, 612, 900, 1206, 1512, 1800]
    assert restarts == [612, 1206, 1800]

    # The single-domain loop rings on the same steps.
    from gpuwm.runtime import alarm_steps, history_output_due
    every = alarm_steps(300.0, 18.0, "output_interval_s")
    assert [step + 1 for step in range(100) if history_output_due(step, every)] == [
        at // 18 for at in walked[1:]]
    assert alarm_steps(3600.0, 18.0, "output_interval_s") == 200

    # And the prepared run's own inventory names those files.
    from gpuwm.prepared_single_domain_forecast import _history_output_schedule
    rows = _history_output_schedule(
        start_time=datetime(2026, 7, 28, 12), run_seconds=1800.0,
        cadence_seconds=300.0, step_seconds=Fraction(18))
    assert [row[0] for row in rows] == [float(at) for at in walked]
    assert rows[1][2] == "wrfout_d01_2026-07-28_12_05_06"


def test_a_nest_step_that_is_not_whole_seconds_writes_on_a_whole_second():
    clock = resolve_clock(_tree((1, 3), step=13, history=600.0, run_seconds=1300.0))
    root, nest = _seconds(clock, 0), _seconds(clock, 1)
    assert root == [0.0, 611.0, 1209.0]
    assert nest == [0.0, 611.0, 1209.0]
    assert all(value == int(value) for value in nest)


@pytest.mark.parametrize("ratios,every", [((1, 3), 10.0), ((1, 3), 15.0),
                                          ((1, 3, 3), 5.0), ((1, 3, 3), 15.0)])
def test_a_nest_with_frames_a_few_seconds_apart_writes_every_one(ratios, every):
    """A 20 s root and ``history_interval_s = 10`` on its 1 km nest: the nest
    wrote one frame every 20 s, half of those asked for, and said nothing."""
    exp = _tree(ratios, step=20, history=60.0, run_seconds=120.0)
    exp = dataclasses.replace(exp, domains=exp.domains[:-1] + (
        dataclasses.replace(exp.domains[-1], history_interval_s=every),))
    clock = resolve_clock(exp)
    spec, frames = clock.domains[-1], _seconds(clock, -1)
    step = spec.step_ticks / clock.tick_den
    assert len(frames) == 1 + int(120 / every)
    assert all(0.0 <= at - k * every < step for k, at in enumerate(frames))
    # Files are named by whole seconds: no two frames share a name.
    assert len({int(at) for at in frames}) == len(frames)


@pytest.mark.parametrize("ratios,step,begin", [((1, 3, 3), 8, 60.0), ((1, 5), 4, 5.0), ((1, 7), 6, 7.0)])
def test_a_frame_every_second_from_a_begin_between_two_seconds_has_its_own_name(ratios, step, begin):
    """``history_interval_s = 1`` with ``history_begin_s = 60`` on an 8/9 s nest begins at 60.44 s: the
    frames at 64.0 and 64.89 s took one file name, and the run stopped on the second of them."""
    exp = _tree(ratios, step=step, history=3600.0, run_seconds=20.0 * step)
    exp = dataclasses.replace(exp, domains=exp.domains[:-1] + (dataclasses.replace(
        exp.domains[-1], history_interval_s=1.0, history_begin_s=begin),))
    frames = _seconds(resolve_clock(exp), -1)
    assert len(frames) > 5 and len({int(at) for at in frames}) == len(frames)


def test_a_short_nest_interval_keeps_its_frames_with_a_second_interval():
    """10 s for the first minute, then 30 s: the second interval's
    whole-second steps, 20 s apart, took half of the first one's frames."""
    exp = _tree((1, 3), step=20, history=60.0, run_seconds=120.0)
    nest = exp.domains[-1]
    exp = dataclasses.replace(exp, domains=exp.domains[:-1] + (
        dataclasses.replace(nest, history_interval_s=10.0, run=dataclasses.replace(
            nest.run, history_interval2_s=30.0, history_interval_change_s=60.0)),))
    assert [int(at) for at in _seconds(resolve_clock(exp), -1)] == [
        0, 13, 20, 33, 40, 53, 60, 93, 120]


def test_an_interval_the_steps_divide_is_the_calendar_it_was():
    clock = resolve_clock(_tree((1, 3), step=60, history=900.0, run_seconds=3600.0,
                                restart=1800.0))
    assert all(spec.history_round_ticks == spec.restart_round_ticks == 1
               for spec in clock.domains)
    assert _seconds(clock, 1) == [0.0, 900.0, 1800.0, 2700.0, 3600.0]


def test_a_full_lead_rounded_to_a_step_is_a_full_frame():
    from gpuwm.io.history_selection import HistorySelection
    chosen = HistorySelection.from_mapping(
        {"full_history_interval_s": 3600, "between_preset": "minimal"}, source="t")
    assert chosen.for_lead(3618.0, 54.0) is chosen
    assert chosen.for_lead(3672.0, 54.0) is not chosen
    assert chosen.for_lead(3600.0) is chosen


def test_checkpoint_at_accepts_the_interval_and_the_step_it_lands_on():
    from gpuwm.checkpoint_schedule import resolve
    start = datetime(2026, 7, 28, 12)
    def at(item):
        return resolve((item,), start_time=start, run_ticks=10800, restart_ticks=3600,
                       tick_den=1, restart_round_ticks=54).ticks
    assert at("2026-07-28_13:00:00") == at("2026-07-28_13:00:18") == frozenset({3618})
    with pytest.raises(ValueError, match="no checkpoint is ever written"):
        at("2026-07-28_13:00:54")


def test_the_case_data_loop_writes_the_frame_between_two_seconds(
        tmp_path, monkeypatch):
    """60 s output at a 4.5 s step stopped this route at 121.5 s."""

    from types import SimpleNamespace

    import numpy as np
    netCDF4 = pytest.importorskip("netCDF4")
    from gpuwm import runtime

    start = datetime(2026, 7, 28)
    every = runtime.alarm_steps(60.0, 4.5, "output_interval_s")
    due = [step + 1 for step in range(40)
           if runtime.history_output_due(step, every)]
    assert due == [14, 27, 40]
    monkeypatch.setattr(runtime, "_metadata_frame", lambda *_args: {})
    monkeypatch.setattr(runtime, "_global_wrf_attrs", lambda *_args, **_kw: {
        "START_DATE": "2026-07-28_00:00:00", "DT": np.float32(4.5)})
    cfg = SimpleNamespace(mp_physics=0, nx=3, ny=3, nz=2, dx=3000.0, dy=3000.0,
                          dt=4.5, sf_surface_physics=2, num_soil_layers=4)
    state = SimpleNamespace(qv=None, _streamed_domain=SimpleNamespace(
        history_fields=lambda: {"T2": np.full((3, 3), 280.0, np.float32)}))
    prepared = SimpleNamespace(cfg=cfg, grid=None, static_fields={},
                               initial_result=SimpleNamespace(state=state, coord=None))
    rows = []
    for step in due:
        path = runtime.write_case_output(
            prepared, tmp_path, start + timedelta(seconds=step * 4.5),
            start_time=start, title="t", expect_refl_10cm=False)
        with netCDF4.Dataset(path) as ds:
            rows.append((path.name[-8:], float(ds["XTIME"][0]), int(ds["ITIMESTEP"][0])))
    assert rows == [("00_01_03", float(np.float32(1.05)), 14),
                    ("00_02_01", float(np.float32(2.025)), 27),
                    ("00_03_00", 3.0, 40)]


@pytest.mark.parametrize("step,every,end,written", [
    (54, 3600.0, 7200.0, [0.0, 3618.0]),
    (18, 300.0, 1200.0, [0.0, 306.0, 612.0, 900.0]),
    (18, 300.0, 1206.0, [0.0, 306.0, 612.0, 900.0, 1206.0]),
    (60, 3600.0, 7200.0, [0.0, 3600.0, 7200.0]),
])
def test_the_end_of_the_output_window_is_the_same_for_clock_and_inventory(
        step, every, end, written):
    """``history_end_s`` = 7200 with hourly output at 54 s: the clock writes no
    frame at 7236 s, the inventory of a finished ``gpuwm go`` run waited for
    one, "history handoff published 2 frames, expected 3"."""
    from gpuwm.prepared_single_domain_forecast import (
        _root_history_window, _root_output_schedule)
    exp = _tree((1,), step=step, history=every, run_seconds=10800.0)
    exp = dataclasses.replace(exp, domains=(dataclasses.replace(
        exp.domains[0], history_end_s=end),))
    clock = resolve_clock(exp)
    assert _seconds(clock, 0) == written
    begin_s, end_s = _root_history_window(exp)
    rows = _root_output_schedule(
        exp, every, clock=DomainClock(clock.domains[0], clock.tick_den, clock.run_ticks),
        restored_seconds=None, begin_seconds=begin_s, end_seconds=end_s)
    assert [row[0] for row in rows] == written


@pytest.mark.parametrize("every", [300.0, 900.0, 1800.0, 3600.0])
@pytest.mark.parametrize("begin", [300.0, 600.0, 900.0, 1200.0])
@pytest.mark.parametrize("whole,division", [(40, 3), (20, 3), (18, 5), (72, 5), (18, 1)])
def test_a_window_that_begins_between_two_steps_is_the_same_for_clock_and_inventory(
        whole, division, begin, every):
    """``history_begin_s`` = 300 at 40 s, cut to 40/3 s on steep ground: the
    clock's first frame is at 306.67 s, named 00:05:06.  The inventory of
    ``gpuwm go`` refused it as a sub-second time, or put a frame one step late."""
    from gpuwm.prepared_single_domain_forecast import (
        _root_history_window, _root_output_schedule, _validate_hash_bound_history_cadence)
    from gpuwm.terrain_clock import retime_experiment
    exp = _tree((1,), step=whole, history=every, run_seconds=7200.0)
    exp = dataclasses.replace(exp, domains=(dataclasses.replace(
        exp.domains[0], history_begin_s=begin),))
    if division > 1:
        exp, _ = retime_experiment(exp, {1: division}, {})
    clock = resolve_clock(exp)
    begin_s, end_s = _root_history_window(exp)
    rows = _root_output_schedule(
        exp, every, clock=DomainClock(clock.domains[0], clock.tick_den, clock.run_ticks),
        restored_seconds=None, begin_seconds=begin_s, end_seconds=end_s)
    assert [row[0] for row in rows] == _seconds(clock, 0)
    assert _validate_hash_bound_history_cadence(
        exp, every)["expected_frame_count"] == len(rows)


def test_the_case_data_loop_writes_light_frames_between_full_history_leads(
        tmp_path, monkeypatch):
    """`gpuwm run` of one domain wrote every frame whole and dropped
    [output] full_history_interval_s without a word."""

    from types import SimpleNamespace

    import numpy as np
    netCDF4 = pytest.importorskip("netCDF4")
    from gpuwm import runtime
    from gpuwm.io.history_selection import HistorySelection

    start = datetime(2026, 7, 28)
    monkeypatch.setattr(runtime, "_metadata_frame", lambda *_args: {})
    monkeypatch.setattr(runtime, "_global_wrf_attrs", lambda *_args, **_kw: {
        "START_DATE": "2026-07-28_00:00:00", "DT": np.float32(54.0)})
    cfg = SimpleNamespace(mp_physics=0, nx=3, ny=3, nz=2, dx=3000.0, dy=3000.0,
                          dt=54.0, sf_surface_physics=2, num_soil_layers=4)
    state = SimpleNamespace(qv=None, _streamed_domain=SimpleNamespace(
        history_fields=lambda: {"T2": np.full((3, 3), 280.0, np.float32),
                                "QVAPOR": np.zeros((2, 3, 3), np.float32)}))
    prepared = SimpleNamespace(cfg=cfg, grid=None, static_fields={},
                               initial_result=SimpleNamespace(state=state, coord=None))
    chosen = HistorySelection.from_mapping({"full_history_interval_s": 3600}, source="t")
    whole = {}
    # 1800 s and 3600 s land on the 54 s steps at 1836 s and 3618 s.
    for lead in (0.0, 1836.0, 3618.0):
        path = runtime.write_case_output(
            prepared, tmp_path, start + timedelta(seconds=lead), start_time=start,
            title="t", expect_refl_10cm=False, history_selection=chosen)
        with netCDF4.Dataset(path) as ds:
            assert "T2" in ds.variables
            whole[lead] = "QVAPOR" in ds.variables
    assert whole == {0.0: True, 1836.0: False, 3618.0: True}


def test_a_second_interval_of_a_half_second_is_the_same_for_clock_and_inventory():
    """``history_interval2_s = 1800.5`` at a 15 s step: the clock writes at 5415 s, the first step after
    5400.5 s, and the inventory of ``gpuwm go`` waited for a frame at 5400 s."""
    from gpuwm.prepared_single_domain_forecast import _root_output_schedule
    exp = _tree((1, 2), step=15, history=1800.0, run_seconds=7200.0)
    root = exp.domains[0]
    exp = dataclasses.replace(exp, domains=(dataclasses.replace(root, run=dataclasses.replace(
        root.run, history_interval2_s=1800.5, history_interval_change_s=3600.0)),) + exp.domains[1:])
    clock = resolve_clock(exp)
    rows = _root_output_schedule(
        exp, 1800.0, clock=DomainClock(clock.domains[0], clock.tick_den, clock.run_ticks),
        restored_seconds=None, begin_seconds=0.0, end_seconds=None)
    assert [row[0] for row in rows] == _seconds(clock, 0) == [0.0, 1800.0, 3600.0, 5415.0]

"""A downscaled child of a parent whose history frames lie at uneven times."""
from dataclasses import replace
from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_netcdf_bridge
import gpuwm.offline_child as oc
from gpuwm.offline_child_run import _child_boundary_clock
from test_offline_child import _history, _mp28_child_config, _mp28_placement, _physics_binding

START = datetime(1974, 4, 3, 12)


def _seams(clock, steps):
    """What the runner's own step loop does with the clock: the time into the record each step ends on."""
    into, resets = [], []
    for _ in range(steps):
        if clock.lbc_reset_due():
            resets.append(clock.ticks / clock.tick_den)
            clock.mark_force()
        clock.prepare_step()
        into.append(float(clock.dtbc_launch_fp32))
        clock.advance()
    return into, resets


@pytest.mark.parametrize("dt, seams, resets", [
    (10.0, (0.0, 60.0, 180.0, 210.0), [0.0, 60.0, 180.0, 210.0]),
    # Between two steps: the first step after it begins that far into the record.
    (10.0, (0.0, 64.0, 181.0), [0.0, 70.0, 190.0]),
    (4 / 3, (0.0, 61.5, 180.0), [0.0, 62 + 2 / 3, 180.0])])
def test_the_edge_clock_enters_each_record_at_its_own_time(monkeypatch, dt, seams, resets):
    # Strict numerics refuses a record between two steps, as it does for even ones.
    monkeypatch.setattr("gpuwm.numerics.strict_promised", lambda: False)
    steps = round(240 / dt)
    clock = _child_boundary_clock(SimpleNamespace(dt=dt, grid_id=2), lbc_interval_seconds=120.0, steps=steps,
                                  output_steps=6, seam_seconds=seams)
    into, met = _seams(clock, steps)
    assert met == pytest.approx(resets)
    ends = dt * np.arange(1, steps + 1)
    begins = np.array(seams)[np.searchsorted(seams, ends - dt + 1e-9, side="right") - 1]
    np.testing.assert_allclose(into, ends - begins, atol=2e-4)


def test_even_seams_drive_the_clock_as_the_interval_does():
    """Every word of the boundary time, so that a list of even seams would change nothing."""
    cfg = SimpleNamespace(dt=10 / 3, grid_id=2)
    clocks = [_child_boundary_clock(cfg, lbc_interval_seconds=60.0, steps=90, output_steps=18, **more)
              for more in ({}, {"seam_seconds": tuple(60.0 * k for k in range(6))})]
    assert _seams(clocks[0], 90) == _seams(clocks[1], 90)


def test_strict_numerics_asks_for_a_step_on_every_frame(monkeypatch):
    monkeypatch.setattr("gpuwm.numerics.strict_promised", lambda: True)
    cfg = SimpleNamespace(dt=10.0, grid_id=2)
    _child_boundary_clock(cfg, lbc_interval_seconds=120.0, steps=24, output_steps=6, seam_seconds=(0.0, 60.0, 180.0))
    with pytest.raises(oc.OfflineChildContractError, match="frame at 64 s"):
        _child_boundary_clock(cfg, lbc_interval_seconds=120.0, steps=24, output_steps=6,
                              seam_seconds=(0.0, 64.0, 180.0))


def _uneven_parent(tmp_path, seconds):
    paths = []
    for k, second in enumerate(seconds):
        paths.append(tmp_path / f"{k}.nc")
        _history(paths[-1], START + timedelta(seconds=second), ny=18, nx=20, signal=0.5 + 0.004 * second)
    binding = _physics_binding(tmp_path, mp=8)
    return paths, oc.validate_parent_history(paths, max_boundary_interval_seconds=900, physics_binding=binding)


@requires_netcdf_bridge
def test_every_record_runs_from_its_frame_to_the_next(tmp_path, capsys):
    oc._UNEVEN_TOLD.clear()
    seconds = (0, 60, 180, 210)
    _, contract = _uneven_parent(tmp_path, seconds)
    said = capsys.readouterr()
    assert (said.out + said.err).count("the parent's frames lie 30 to 120 s apart") == 1
    assert contract.interval_seconds == 120.0
    assert oc.uneven_starts(contract) == seconds
    built = oc.build_offline_lateral_boundaries(contract, _mp28_placement(), child_cfg=_mp28_child_config(mp=8))
    intervals = built.boundaries.intervals
    assert [(iv.start_seconds, iv.end_seconds) for iv in intervals] == [(0, 60), (60, 180), (180, 210)]
    assert oc.uneven_seams(built.boundaries, contract.interval_seconds) == (0.0, 60.0, 180.0)
    # A record ends on the frame the next one starts with, whatever its length.
    for before, after in zip(intervals, intervals[1:]):
        for name in ("u", "theta", "mu", "qv"):
            a, b = before.fields[name].west, after.fields[name].west
            reached = a.value.astype("f8") + (before.end_seconds - before.start_seconds) * a.tendency
            np.testing.assert_allclose(reached, b.value, rtol=2e-6, atol=1e-4)
    moved = intervals[1].fields["u"].west
    assert np.abs(moved.tendency).max() > 0


@requires_netcdf_bridge
def test_even_frames_are_read_as_before(tmp_path, capsys):
    oc._UNEVEN_TOLD.clear()
    paths, contract = _uneven_parent(tmp_path, (0, 60, 120))
    said = capsys.readouterr()
    assert "apart" not in said.out + said.err
    assert contract.interval_seconds == 60.0 and oc.uneven_starts(contract) is None
    built = oc.build_offline_lateral_boundaries(contract, _mp28_placement(), child_cfg=_mp28_child_config(mp=8))
    assert oc.uneven_seams(built.boundaries, 60.0) is None
    # One part of a chain whose longest interval lies in another part counts as uneven.
    assert oc.uneven_starts(replace(contract, interval_seconds=120.0)) == (0.0, 60.0, 120.0)
    assert oc.uneven_seams(built.boundaries, 120.0) == (0.0, 60.0)
    with pytest.raises(oc.OfflineChildContractError, match="exceeds"):
        oc.validate_parent_history(paths, max_boundary_interval_seconds=59, source_mp_physics=8)


@requires_netcdf_bridge
@pytest.mark.parametrize("policy", ["steering", "auto"])
def test_the_experimental_transports_take_each_interval_at_its_length(tmp_path, policy):
    from gpuwm.offline_edge import EdgePlan

    _, contract = _uneven_parent(tmp_path, (0, 60, 180, 210))
    cfg = replace(_mp28_child_config(mp=8), lbc_hydrometeor_envelope_km=0.0, run_seconds=210.0)
    plan = EdgePlan(policy, 120.0, float(cfg.dx), float(cfg.dy), 0.0, 4)
    built = oc.build_offline_lateral_boundaries(contract, _mp28_placement(), child_cfg=cfg, edge_plan=plan)
    linear = oc.build_offline_lateral_boundaries(contract, _mp28_placement(), child_cfg=cfg)
    intervals = built.boundaries.intervals
    bounds = [(iv.start_seconds, iv.end_seconds) for iv in intervals]
    assert bounds[0][0] == 0 and bounds[-1][1] == 210
    assert all(end == start for (_, end), (start, _) in zip(bounds, bounds[1:]))
    if policy == "steering":
        assert [end for _, end in bounds] == [15, 30, 45, 60, 90, 120, 150, 180, 187.5, 195, 202.5, 210]
    for want in linear.boundaries.intervals:
        got = next(iv for iv in intervals if iv.start_seconds == want.start_seconds)
        np.testing.assert_allclose(got.fields["u"].west.value, want.fields["u"].west.value, rtol=1e-6)
        np.testing.assert_allclose(got.fields["u"].west.tendency, want.fields["u"].west.tendency, rtol=2e-3, atol=1e-4)


@pytest.mark.parametrize("gaps, strict, step", [
    ((300.0, 600.0), False, 300.0), ((3604.0, 3599.0), False, 0.0), ((3604.0, 3599.0), True, 1.0)])
def test_what_the_childs_step_has_to_divide(monkeypatch, gaps, strict, step):
    from gpuwm.downscale import uneven_output_seconds, uneven_seam_seconds

    monkeypatch.setattr("gpuwm.numerics.strict_promised", lambda: strict)
    assert uneven_seam_seconds(gaps) == step
    assert uneven_output_seconds(gaps, {"output_interval_s": 900.0}) == 900.0
    assert uneven_output_seconds(gaps, {}) == min(gaps)


def test_a_following_child_moves_where_both_have_a_frame():
    from gpuwm.moving_downscale import MovingDownscaleRefusal, uneven_cuts

    times = [0.0, 300.0, 600.0, 1200.0, 1260.0, 1500.0, 1800.0]
    assert uneven_cuts(times, seconds=1800.0, every=600.0, output_interval=300.0) == [0.0, 600.0, 1200.0, 1800.0]
    assert uneven_cuts(times, seconds=1800.0, every=900.0, output_interval=300.0) == [0.0, 1200.0, 1800.0]
    assert uneven_cuts(times, seconds=1500.0, every=300.0, output_interval=300.0) == [
        0.0, 300.0, 600.0, 1200.0, 1500.0]
    with pytest.raises(MovingDownscaleRefusal, match="last common one is at 1800 s: give --hours 0.5"):
        uneven_cuts([*times, 2000.0], seconds=2000.0, every=600.0, output_interval=300.0)

"""A step that is no binary fraction keeps an exact model time.

``dycore.step`` adds ``cfg.dt`` in floating point: 45 steps of 1.2 s make
54.00000000000004 s.  The offline child wrote that sum into its checkpoint and
then refused its own file, "not a whole number of this child's 1.2 s steps".
NumPy fixtures replace the CUDA step; the loops, the writer and the admission
are the engine's own.
"""

from datetime import datetime
from fractions import Fraction
import inspect
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm import offline_child_run, runtime
from gpuwm.core import health, streaming, uh_diag
from gpuwm.offline_child import OfflineChildContractError
from gpuwm.offline_child_resume import admit_child_checkpoint, checkpoint_step

STEPS = [(1.2, Fraction(6, 5)), (3.6, Fraction(18, 5)), (0.9, Fraction(9, 10)),
         (10.0 / 3.0, Fraction(10, 3)), (15.0, Fraction(15))]


def _summed(steps, dt):
    """The time as ``dycore.step`` makes it."""
    total = 0.0
    for _ in range(steps):
        total += dt
    return total


# -- a checkpoint of an older version, which carries the sum -----------------

@pytest.mark.parametrize("dt,exact", STEPS)
@pytest.mark.parametrize("steps", [1, 45, 375, 750, 3000, 72000])
def test_the_sum_of_the_steps_is_the_step_it_was_written_at(dt, exact, steps):
    assert checkpoint_step(_summed(steps, dt), dt) == steps
    assert checkpoint_step(_summed(steps, dt), exact) == steps
    assert checkpoint_step(float(steps * exact), dt) == steps


@pytest.mark.parametrize("elapsed", [
    54.6, 54.012, 54.0012, 53.9988, 54.5, 54.0001, 53.999999, 54.0000000001,
    float("inf"), float("nan")])
def test_a_time_between_two_steps_is_still_refused(elapsed):
    assert checkpoint_step(elapsed, 1.2) is None


def test_the_start_is_step_zero_and_nothing_near_it_is():
    assert checkpoint_step(0.0, 1.2) == 0
    assert checkpoint_step(1e-9, 1.2) is None


def _admit(monkeypatch, tmp_path, elapsed):
    from gpuwm.io import restart

    path = tmp_path / "gpuwmrst_d02_2011-05-24_21_45_54.npz"
    path.write_bytes(b"checkpoint")
    monkeypatch.setattr(restart, "read_restart_header",
                        lambda p: {"config": {}, "elapsed_seconds": elapsed})
    monkeypatch.setattr(restart, "_require_config_match", lambda *a, **_: None)
    return admit_child_checkpoint(path, SimpleNamespace(dt=1.2, grid_id=2),
                                  steps=1500, requested="latest")


def test_the_child_takes_its_own_checkpoint(monkeypatch, tmp_path):
    assert _admit(monkeypatch, tmp_path, 54.00000000000004).step == 45
    assert _admit(monkeypatch, tmp_path, 900.0000000000113).step == 750
    with pytest.raises(OfflineChildContractError, match="not a whole number"):
        _admit(monkeypatch, tmp_path, 54.6)


def test_a_day_of_1_2_second_steps_goes_on_from_its_checkpoint():
    """``gpuwm run`` with one domain refused its own file after 72,000 steps."""
    elapsed = _summed(72000, 1.2)
    assert elapsed != 86400.0
    assert runtime._resumed_start_step(
        elapsed_seconds=elapsed, dt=1.2, outer_steps=80000,
        run_seconds=96000.0) == 72000
    with pytest.raises(ValueError, match="integer multiple"):
        runtime._resumed_start_step(
            elapsed_seconds=86400.6, dt=1.2, outer_steps=80000,
            run_seconds=96000.0)


# -- the time a new checkpoint carries ---------------------------------------

def _integrate(monkeypatch, tmp_path, *, dt, steps, tiled=False, start=0.0,
               restart_interval_s=0.0, restart_path=None, exact_step=None,
               **window):
    """The model times at which ``integrate_prepared_case`` enters its steps,
    over a stub step that adds ``dt`` as ``dycore.step`` does."""
    from test_restart import _fill_setup, _shim_driver_state
    from gpuwm.config import RunConfig

    cfg = RunConfig(
        nx=12, ny=12, nz=4, dx=3000.0, dy=3000.0, dt=dt, ztop=9000.0,
        run_seconds=float(Fraction(dt).limit_denominator(1000) * steps),
        output_interval_s=window.pop("history_s", None) or float(
            Fraction(dt).limit_denominator(1000) * steps),
        mp_physics=0, moist=True)
    state, driver = _shim_driver_state(cfg, monkeypatch)
    _fill_setup(state)
    state.elapsed_seconds = start
    driver.fields["swdown"] = np.zeros((cfg.ny, cfg.nx), dtype=np.float32)
    entered = []

    def step(current, configuration, **_):
        entered.append(current.elapsed_seconds)
        current.elapsed_seconds += configuration.dt

    stepper = step
    if tiled:
        class Stepper:
            scalars = {"elapsed_seconds": 0.0}

            def __call__(self, current, configuration, **_):
                entered.append(self.scalars["elapsed_seconds"])
                self.scalars["elapsed_seconds"] += configuration.dt

            def impose_clock(self, seconds):
                self.scalars["elapsed_seconds"] = float(seconds)
        stepper = Stepper()

    # This stand-in has no card, stream or event, so nothing is staged.
    monkeypatch.setenv("GPUWM_CHECKPOINT_PINNED", "0")
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(
        ndarray=np.ndarray, asnumpy=np.asarray, asarray=np.asarray, max=np.max,
        cuda=SimpleNamespace(runtime=SimpleNamespace(
            deviceSynchronize=lambda: None))))
    monkeypatch.setitem(sys.modules, "gpuwm.core.dycore", SimpleNamespace(step=step))
    monkeypatch.setattr(health, "StateHealthValidator", lambda _: SimpleNamespace(
        require_healthy=lambda **_: None))
    monkeypatch.setattr(streaming, "stability_observer", lambda _: lambda *a, **k: {
        "nan": False, "w_max": 0.0, "w_argmax": 0, "boundary_w_max": 0.0,
        "interior_w_max": 0.0, "cfl": 0.0})
    monkeypatch.setattr(runtime, "apply_single_domain_pbl_cadence", lambda *a: None)
    monkeypatch.setattr(runtime, "trajectory_digest_enabled", lambda: False)
    monkeypatch.setattr(uh_diag, "reset_up_heli_max", lambda *a: None)

    def frame(prepared, output_dir, valid_time, **_):
        path = output_dir / f"wrfout_d01_{valid_time:%Y-%m-%d_%H_%M_%S}"
        path.write_bytes(b"frame")
        return path
    monkeypatch.setattr(runtime, "write_case_output", frame)

    runtime.integrate_prepared_case(
        tmp_path, SimpleNamespace(cfg=cfg, grid=None, initial_result=SimpleNamespace(
            state=state, initial_perturbation=None)),
        start_time=datetime(2011, 5, 24, 21), output_title="fixture", domain_id=1,
        restart_interval_s=restart_interval_s, restart_path=restart_path,
        stepper=stepper, exact_step=exact_step, **window)
    return entered


@pytest.mark.parametrize("tiled", [False, True])
@pytest.mark.parametrize("dt,exact", STEPS)
def test_the_one_domain_loop_enters_every_step_at_the_exact_time(
        monkeypatch, tmp_path, dt, exact, tiled):
    entered = _integrate(monkeypatch, tmp_path, dt=dt, steps=60, tiled=tiled)
    assert entered == [float(n * exact) for n in range(60)]


def test_a_state_handed_over_at_another_time_keeps_its_own(monkeypatch, tmp_path):
    entered = _integrate(monkeypatch, tmp_path, dt=1.2, steps=3, start=600.0)
    assert entered == [600.0, 601.2, 602.4000000000001]


def test_the_one_domain_loop_writes_the_exact_time_and_goes_on_from_it(
        monkeypatch, tmp_path):
    """The engine's own writer and restore, 45 steps of 1.2 s."""
    from gpuwm.io.restart import read_restart_header

    whole, again = tmp_path / "whole", tmp_path / "again"
    whole.mkdir()
    again.mkdir()
    _integrate(monkeypatch, whole, dt=1.2, steps=60, restart_interval_s=54.0)
    checkpoint, = whole.glob("gpuwmrst_d01_*_21_00_54.npz")
    assert read_restart_header(checkpoint)["elapsed_seconds"] == 54.0
    entered = _integrate(monkeypatch, again, dt=1.2, steps=60,
                         restart_path=checkpoint)
    assert entered == [float(n * Fraction(6, 5)) for n in range(45, 60)]


@pytest.mark.parametrize("tiled", [False, True])
@pytest.mark.parametrize("exact", [
    Fraction(1, 3), Fraction(6, 5), Fraction(5, 3), Fraction(20, 3),
    Fraction(15, 2), Fraction(12)])
def test_the_loaders_single_precision_step_runs_and_goes_on(
        monkeypatch, tmp_path, exact, tiled):
    """The loader's step is WRF's REAL, 6.6666665 s for ``time_step = 6`` and
    2/3: the one-domain loop refused every such run after its preparation, and
    its history window began one step off.  WRF adds the whole seconds and the
    fraction in single precision, which leaves 5/3 s one last place off."""
    rest = exact - int(exact)
    step = float(np.float32(int(exact)) + np.float32(rest.numerator)
                 / np.float32(rest.denominator))
    steps = int(240 / exact)
    whole, again = tmp_path / "whole", tmp_path / "again"
    whole.mkdir()
    again.mkdir()
    entered = _integrate(
        monkeypatch, whole, dt=step, steps=steps, exact_step=exact, tiled=tiled,
        history_s=60.0, history_begin_s=60.0, history_end_s=180.0,
        restart_interval_s=0.0 if tiled else 120.0)
    assert entered == [float(n * exact) for n in range(steps)]
    assert sorted(p.name[-8:] for p in whole.glob("wrfout_d01_*")) == [
        "21_01_00", "21_02_00", "21_03_00"]
    if tiled:
        return
    checkpoint, = whole.glob("gpuwmrst_d01_*_21_02_00.npz")
    entered = _integrate(
        monkeypatch, again, dt=step, steps=steps, exact_step=exact,
        history_s=60.0, history_begin_s=60.0, history_end_s=180.0,
        restart_path=checkpoint)
    assert entered == [float(n * exact) for n in range(steps // 2, steps)]
    assert [p.name[-8:] for p in again.glob("wrfout_d01_*")] == ["21_03_00"]


def test_a_step_the_terrain_clock_divides_by_three_has_a_schedule():
    """Steep ground cuts a one-domain run's step to a third, 20 s to 20/3 s:
    the run then stopped with 'must be an integer multiple of dt'."""
    from gpuwm.experiment import load_experiment
    from gpuwm.terrain_clock import retime_experiment

    exp = load_experiment(Path(__file__).parents[1] / "configs/era5_demo.toml")
    for division, exact in ((9, Fraction(20, 3)), (25, Fraction(12, 5))):
        cut, _plan = retime_experiment(exp, {1: division}, {})
        run = cut.root.run
        assert cut.dt_exact(1) == exact and Fraction(run.dt) != exact
        assert runtime.configured_run_schedule(
            run, run_seconds=cut.run_seconds,
            output_interval_s=cut.root.history_interval_s,
            exact_step=cut.dt_exact(1)) == (7200 / exact, 3600 / exact)


def test_the_child_loop_takes_its_time_from_its_clock():
    """The child's loop needs a card, so its wiring is read, as in
    test_child_nonfinite_capsule: the exact time follows the clock's step and
    comes before anything that writes it."""
    source = inspect.getsource(offline_child_run._run)
    loop = source[source.index("for step_index in range(first_step, steps + 1) if live is None"):]
    exact = loop.index("set_model_seconds(child, clock.elapsed_seconds, stepper)")
    assert loop.index("clock.advance()") < exact
    assert exact < loop.index("strips.capture(step_index")
    assert exact < loop.index("emit_output()") < loop.index("emit_checkpoint()")


def test_set_model_seconds_reaches_a_tiled_domain_too():
    from gpuwm.core.state import set_model_seconds

    imposed = []
    state = SimpleNamespace(elapsed_seconds=54.00000000000004, physics=None)
    set_model_seconds(state, Fraction(54), SimpleNamespace(impose_clock=imposed.append))
    assert state.elapsed_seconds == 54.0 and imposed == [54.0]
    set_model_seconds(state, 55.2, lambda *a: None)     # a plain step function
    assert state.elapsed_seconds == 55.2

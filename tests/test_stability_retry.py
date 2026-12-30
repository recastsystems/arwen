"""A forecast that loses stability goes back, takes shorter steps and goes on, on every prepared route."""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field, replace
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_cupy
from gpuwm import prepared_domain_tree_forecast as tree
from gpuwm import prepared_single_domain_forecast as single
from gpuwm import stability_retry
from gpuwm.core.health import StabilityGateError
from gpuwm.core.health_ledger import NotTheState
from gpuwm.experiment import load_experiment
from gpuwm.stability_retry import ShorterStepsServed, StepRetry


@pytest.fixture(autouse=True)
def _fast_numerics(monkeypatch):
    """The battery runs strict, where this is off by design (:func:`test_what_ends_the_run`)."""
    monkeypatch.setattr("gpuwm.numerics.is_strict", lambda: False)


def _experiment(adaptive=False, nest=True):
    exp = load_experiment("configs/real74_4dom_mynn_norad_nocu.toml")
    domains = exp.domains if nest else exp.domains[:1]
    if adaptive:
        domains = tuple(replace(d, run=replace(d.run, use_adaptive_time_step=True)) for d in domains)
    return replace(exp, domains=domains, run_seconds=6 * 3600.0)


def _gate(steps=None, cadence=None):
    error = StabilityGateError("stability threshold failed")
    setattr(error, stability_retry.STEPS_ATTRIBUTE, steps or {})
    setattr(error, stability_retry.CADENCE_ATTRIBUTE, cadence or {})
    return error


def _retry(exp, tmp_path, monkeypatch, checkpoints=(), **kw):
    retry = StepRetry(exp, tmp_path, **kw)
    monkeypatch.setattr(retry, "_checkpoints", lambda: iter(checkpoints))
    monkeypatch.setattr(retry, "_seconds_of", lambda path: dict((str(p), s) for s, p in checkpoints).get(str(path), 0.0))
    return retry


def test_a_fixed_step_is_halved_exactly_down_the_tree():
    exp = _experiment()
    shorter = stability_retry.halved(exp)
    for domain in exp.domains:
        gid = domain.grid_id
        assert shorter.dt_exact(gid) == exp.dt_exact(gid) / 2
        # The chained single-precision step a child's kernels take, as the loader derives it.
        parent = shorter.domain(domain.parent_id).run.dt if domain.parent_id else None
        want = (np.float32(shorter.dt_exact(gid)) if parent is None
                else np.float32(parent) / np.float32(domain.parent_time_step_ratio))
        assert np.float32(shorter.domain(gid).run.dt) == want


def test_an_adaptive_step_is_capped_at_half_of_what_failed():
    exp = _experiment(adaptive=True, nest=False)
    run = stability_retry.halved(exp, {1: Fraction(48)}).root.run
    assert Fraction(run.max_time_step, run.max_time_step_den) == 24
    assert run.target_cfl == exp.root.run.target_cfl / 2


def test_the_first_hour_goes_back_to_the_start(tmp_path, monkeypatch, capsys):
    exp = _experiment(nest=False)
    retry = _retry(exp, tmp_path, monkeypatch)
    again = retry.after(_gate(), 1500.0)
    assert again.restart is None
    assert retry.experiment.dt_exact(1) == exp.dt_exact(1) / 2
    assert "lost stability at 25 min; it goes back to its start and on with steps of 30 s instead of 60 s" in (
        capsys.readouterr().err)
    row = json.loads((tmp_path / "evidence" / stability_retry.RECEIPT).read_text())
    assert row["status"] == "RETRYING" and row["attempts"][0]["step_seconds"] == [60.0, 30.0]


def test_a_second_failure_there_takes_the_checkpoint_before_and_a_quarter_step_then_stops(tmp_path, monkeypatch):
    exp = _experiment(nest=False)
    checkpoints = [(14400.0, tmp_path / "c4"), (10800.0, tmp_path / "c3"), (7200.0, tmp_path / "c2")]
    retry = _retry(exp, tmp_path, monkeypatch, checkpoints)
    # The checkpoint of a later hour than the failure is not one to go back to.
    assert retry.after(_gate(), 12000.0).restart == tmp_path / "c3"
    assert retry.after(_gate(), 11900.0).restart == tmp_path / "c2"
    assert retry.experiment.dt_exact(1) == exp.dt_exact(1) / 4
    assert retry.after(_gate(), 11900.0) is None
    assert json.loads((tmp_path / "evidence" / stability_retry.RECEIPT).read_text())["status"] == "STOPPED"


def test_past_the_place_the_run_takes_its_own_step_again_and_keeps_the_shorter_one_after_a_second(tmp_path, monkeypatch):
    exp = _experiment(nest=False)
    checkpoints = [(7200.0, tmp_path / "c2"), (3600.0, tmp_path / "c1")]
    retry = _retry(exp, tmp_path, monkeypatch, checkpoints)
    retry.after(_gate(), 4000.0)
    with retry.leg():
        stability_retry.checkpoint_written(5000.0, exp.run_seconds)            # not past the place yet
        with pytest.raises(ShorterStepsServed) as served:
            stability_retry.checkpoint_written(7200.0, exp.run_seconds)
        assert stability_retry.closing_status(served.value) == "RETRYING"
    again = retry.after(served.value, 7200.0)
    assert again.restart == tmp_path / "c2" and retry.experiment is exp
    at, own = stability_retry._clock_words(7200.0), f"its own step of {exp.root.run.dt:.4g} s"
    assert again.said.endswith(f"; from {at} it takes {own} again") and again.anew == f"from {at} with {own}"
    with retry.leg():
        stability_retry.checkpoint_written(10800.0, exp.run_seconds)           # on its own step: nothing to end
    retry.after(_gate(), 9000.0)
    assert retry.experiment.dt_exact(1) == exp.dt_exact(1) / 2
    with retry.leg():
        stability_retry.checkpoint_written(14400.0, exp.run_seconds)           # kept to the end


def test_the_record_says_from_when_to_when_shorter_steps_made_the_forecast(tmp_path, monkeypatch, capsys):
    exp = _experiment(nest=False)
    day = f"{exp.start_time:%Y-%m-%d_%H}"
    checkpoints = [(7200.0, tmp_path / "c2"), (3600.0, tmp_path / "c1")]
    retry = _retry(exp, tmp_path, monkeypatch, checkpoints)

    def record():
        return json.loads((tmp_path / "evidence" / stability_retry.RECEIPT).read_text())
    retry.after(_gate(), 4000.0)
    (held,) = record()["shorter_steps"]
    assert held["from_seconds"] == 3600.0 and held["to_seconds"] is None and held["to_time"] is None
    assert (held["step_seconds"], held["own_step_seconds"]) == (30.0, 60.0)
    # A second failure there: what the first way back made after the start is made anew, on quarter steps.
    retry.after(_gate(), 3900.0)
    assert [row["step_seconds"] for row in record()["shorter_steps"]][-1] == 15.0
    assert record()["shorter_steps"][-1]["own_step_seconds"] == 60.0
    retry.after(ShorterStepsServed("past"), 7200.0)
    retry.finished()
    assert record()["shorter_steps"][-1]["to_seconds"] == 7200.0 and record()["attempts"][-1]["from_seconds"] == 7200.0
    said = capsys.readouterr().err.splitlines()[-1]
    assert said == "gpuwm: " + record()["in_words"]
    assert "was made with shorter steps from 1 h (" in said and "to 2 h (" in said and "(15 s instead of 60 s)" in said
    assert record()["shorter_steps"][-1]["from_time"] is not None and day[:10] in said


def test_a_run_that_held_shorter_steps_to_its_end_says_so_and_a_sound_one_says_nothing(tmp_path, monkeypatch, capsys):
    exp = _experiment(nest=False)
    sound = _retry(exp, tmp_path, monkeypatch)
    sound.finished()
    assert capsys.readouterr().err == "" and not (tmp_path / "evidence").exists()
    retry = _retry(exp, tmp_path, monkeypatch)
    retry.after(_gate(), 1500.0)
    retry.finished()
    assert "shorter steps from 0 min (" in (said := capsys.readouterr().err) and "to its end (30 s instead of 60 s)" in said


def _checkpoint(folder, seconds):
    from datetime import datetime, timedelta
    at = datetime(2026, 12, 28) + timedelta(seconds=seconds)
    path = folder / f"gpuwmrst_d01_{at:%Y-%m-%d_%H_%M_%S}.npz"
    header = json.dumps({"grid_id": 1, "elapsed_seconds": float(seconds)}).encode("utf-8")
    np.savez(path, __gpuwm_restart_header__=np.frombuffer(header, dtype=np.uint8))
    return path


def test_only_this_runs_checkpoints_are_gone_back_to(tmp_path, monkeypatch):
    """Breakage: past the unstable place the newest checkpoint in the folder was an earlier run's of 11 h, which the
    retention keeps beside this run's: the run went on from there and left the hours between out of the forecast."""
    monkeypatch.setattr("gpuwm.resume._check_set", lambda *a: None)
    exp = _experiment(nest=False)
    retry = StepRetry(exp, tmp_path)
    _checkpoint(tmp_path, 5400.0), _checkpoint(tmp_path, 39600.0)              # an earlier run into the same folder
    mine = _checkpoint(tmp_path, 3600.0)
    with retry.leg():
        stability_retry.checkpoint_written(3600.0, exp.run_seconds)
    assert retry.after(_gate(), 6000.0).restart == mine                        # not the one of 5,400 s
    later = _checkpoint(tmp_path, 7800.0)
    with retry.leg(), pytest.raises(ShorterStepsServed) as served:
        stability_retry.checkpoint_written(7800.0, exp.run_seconds)
    assert retry.after(served.value, 7800.0).restart == later                  # not the one of 39,600 s


def test_a_resumed_runs_first_checkpoint_may_be_gone(tmp_path, monkeypatch):
    """Breakage: a run resumed at 2 h keeps its newest checkpoint alone, so the one of 2 h goes once 3 h is whole; the way
    back read it all the same, and the run ended over a missing file."""
    monkeypatch.setattr("gpuwm.resume._check_set", lambda *a: None)
    exp = _experiment(nest=False)
    first = _checkpoint(tmp_path, 7200.0)
    retry = StepRetry(exp, tmp_path, restart=first)
    assert [seconds for seconds, _ in retry._checkpoints()] == [7200.0]
    newest = _checkpoint(tmp_path, 10800.0)
    with retry.leg():
        stability_retry.checkpoint_written(10800.0, exp.run_seconds)
    first.unlink()
    assert retry.after(_gate(), 12000.0).restart == newest


def test_the_runs_own_step_comes_back_where_one_of_its_steps_ends(tmp_path, monkeypatch):
    """Breakage: 54 s is no divisor of an hour. On steps of 27 s the checkpoint of 2 h stands at 7,209 s, between two steps
    of 54 s, and the run that had come past the unstable place was refused there."""
    exp = _experiment(nest=False)
    root = replace(exp.root, time_step=54, time_step_fract_num=0, time_step_fract_den=1,
                   run=replace(exp.root.run, dt=54.0))
    exp = replace(exp, domains=(root,))
    retry = _retry(exp, tmp_path, monkeypatch, [(7209.0, tmp_path / "c2")])
    retry.after(_gate(), 4000.0)
    assert retry.experiment.dt_exact(1) == 27
    with retry.leg():
        stability_retry.checkpoint_written(7209.0, exp.run_seconds)            # goes on with 27 s
        with pytest.raises(ShorterStepsServed):
            stability_retry.checkpoint_written(10800.0, exp.run_seconds)
    assert _retry(_experiment(adaptive=True, nest=False), tmp_path, monkeypatch).own_step_ends_at(7209.0)


def test_nothing_of_the_failed_attempt_stays_on_the_card(monkeypatch):
    """Breakage: the recorded step graphs hold card memory outside the pool, and the next attempt was priced without it."""
    freed = []
    monkeypatch.setattr("gpuwm.card_release.free_between_runs", lambda: freed.append(True))
    tree._release_attempt_memory()
    assert freed == [True]


def test_the_way_back_is_not_taken_near_the_end(tmp_path, monkeypatch):
    exp = _experiment(nest=False)
    retry = _retry(exp, tmp_path, monkeypatch)
    retry.after(_gate(), 13000.0)
    with retry.leg():
        stability_retry.checkpoint_written(18000.0, exp.run_seconds)


@pytest.mark.parametrize("why", ["off", "strict", "other", "spent", "lists", "file"])
def test_what_ends_the_run(tmp_path, monkeypatch, why):
    error = _gate()
    if why == "off":
        monkeypatch.setenv(stability_retry.ENV, "off")
    elif why == "strict":
        monkeypatch.setattr("gpuwm.numerics.is_strict", lambda: True)
    elif why == "other":
        error = FloatingPointError("some other arithmetic")
    elif why in ("lists", "file"):
        gate, error = error, {"lists": NotTheState("not in the record"), "file": FileNotFoundError("wrfbdy_d01")}[why]
        error.__cause__ = gate
    else:
        setattr(error, stability_retry.SPENT_ATTRIBUTE, True)
    retry = _retry(_experiment(nest=False), tmp_path, monkeypatch)
    assert retry.after(error, 1500.0) is None
    with retry.leg():
        assert stability_retry.closing_status(error) == "FAIL"
    assert not (tmp_path / "evidence").exists()


def test_a_shorter_leg_keeps_the_runs_identity(tmp_path, monkeypatch):
    from gpuwm.core.model import restart_identity_payload
    from gpuwm.io.restart import _configuration_fingerprint, _require_config_match, configuration_echo

    exp = _experiment()
    cadence = {d.grid_id: {"stepra": 12, "radt_seconds": 720.0} for d in exp.domains}
    asked = [configuration_echo(d.run) for d in exp.domains]
    identity = restart_identity_payload(exp)
    retry = _retry(exp, tmp_path, monkeypatch)
    retry.after(_gate(cadence=cadence), 1500.0)
    shorter = retry.experiment
    assert restart_identity_payload(shorter) != identity
    with retry.leg():
        assert restart_identity_payload(shorter) == identity
        assert [configuration_echo(d.run) for d in shorter.domains] == asked
        for stored, domain in zip(asked, shorter.domains):
            _require_config_match(json.loads(json.dumps(stored)), domain.run, "checkpoint")
        assert stability_retry.declared_cadence(shorter.root.run, "stepra", 24) == 12
        assert (_configuration_fingerprint(stability_retry.declared_run(shorter.root.run))
                == _configuration_fingerprint(exp.root.run))
    # And a run that never failed compares its own objects.
    assert stability_retry.declared_run(shorter.root.run) is shorter.root.run
    assert stability_retry.declared_experiment(shorter) is shorter


def test_a_checkpoint_of_finer_ticks_reads_on_the_runs_own_clock():
    from gpuwm.io.restart import _on_live_ticks

    header = {"elapsed_ticks": 21600, "tick_den": 2, "domain_start_ticks": 0,
              "adaptive_clock": {"step_ticks": 30, "step_count": 9}}
    moved = _on_live_ticks(header, 1, 1)
    assert (moved["elapsed_ticks"], moved["tick_den"], moved["adaptive_clock"]) == (
        10800, 1, {"step_ticks": 15, "step_count": 9})
    assert _on_live_ticks(moved, 2, 1)["elapsed_ticks"] == 21600
    assert _on_live_ticks(header, 2, 1) is header
    # Half a tick of the live clock is no time of its own: left as written, and refused by the comparisons.
    assert _on_live_ticks({**header, "elapsed_ticks": 21601}, 1, 1)["tick_den"] == 2


# ---------------------------------------------------------------------- the two runners


@dataclass(frozen=True)
class _Inputs:
    experiment: object
    physics_receipt: dict = field(default_factory=lambda: {"terrain_clock": None})
    terrain_clock: object = None
    stream_head: object = None


class _Observer:
    def __init__(self):
        self.restarts, self.warnings = [], []

    def restarting(self, reason):
        self.restarts.append(reason)

    def warn(self, code, message, **_):
        self.warnings.append((code, message))


def _drive(which, exp, tmp_path, monkeypatch, attempts):
    """``which`` runner's own ``main`` over a stubbed preflight; ``attempts`` answers each forecast it starts."""

    calls, observer, outdir = [], _Observer(), tmp_path / "out"

    def run(bound, *, restart, **_):
        assert sys.exc_info()[1] is None          # nothing of the last attempt is still held
        calls.append(SimpleNamespace(restart=restart, dt=bound.experiment.dt_exact(1)))
        answer = attempts[len(calls) - 1]
        if isinstance(answer, BaseException):
            raise answer
        if answer is not None:
            answer()
        return {"schema": "s", "status": "PASS", "source": "gfs", "run_seconds": 7200.0, "readiness": "ready",
                "history_interval_seconds": 3600.0, "gridded_output": {"frame_count": 3}, "wall_seconds": 1.0,
                "input": {"prepared_content_sha256": "c" * 64}, "output": {"frame_count": 3},
                "execution_plan": {"plan_id": "plan", "domain_count": len(exp.domains)}}

    config = tmp_path / "e.toml"
    config.write_text('[experiment]\nname = "door"\n', encoding="utf-8")
    (tmp_path / "bundle").mkdir()
    argv = ["--prepared-root", str(tmp_path / "bundle"), "--experiment-config", str(config), "--outdir", str(outdir)]
    if which == "single":
        monkeypatch.setattr(single, "preflight_prepared_forecast", lambda **_: _Inputs(exp))
        monkeypatch.setattr(single, "run_prepared_forecast", run)
        argv += ["--source", "gfs", "--prepared-head-sha256", "d" * 64, "--source-manifest-sha256", "0" * 64,
                 "--wps-namelist", str(tmp_path / "n.wps"), "--run-seconds", "7200",
                 "--history-interval-seconds", "3600", "--io-mode", "history"]
        code = lambda: single.main(argv, observer=observer)
    else:
        from gpuwm import capabilities, provenance_gate
        monkeypatch.setattr(provenance_gate, "announce_for_main", lambda *_: None)
        monkeypatch.setattr(capabilities, "require", lambda *a, **k: None)
        monkeypatch.setattr(tree, "preflight_prepared_tree", lambda **_: _Inputs(exp))
        monkeypatch.setattr(tree, "run_prepared_tree", run)
        argv += ["--preparation-receipt-sha256", "d" * 64, "--experiment-config-sha256", "b" * 64]
        code = lambda: tree.main(argv, observer=observer)
    return code, calls, observer, outdir


@requires_cupy
@pytest.mark.parametrize("which", ["single", "tree"])
def test_the_runner_goes_back_and_finishes(which, tmp_path, monkeypatch, capsys):
    exp = _experiment(nest=which == "tree")
    code, calls, observer, outdir = _drive(which, exp, tmp_path, monkeypatch, [_gate(), None])
    assert code() == 0, capsys.readouterr().err
    assert [(c.dt, c.restart) for c in calls] == [(exp.dt_exact(1), None), (exp.dt_exact(1) / 2, None)]
    assert len(observer.restarts) == 1 and observer.restarts[0].startswith("from its start with steps of ")
    assert observer.warnings[0][0] == "stability_retry"
    assert json.loads((outdir / "evidence" / stability_retry.RECEIPT).read_text())["status"] == "RECOVERED"


@requires_cupy
@pytest.mark.parametrize("which", ["single", "tree"])
def test_the_runner_ends_on_any_other_failure(which, tmp_path, monkeypatch):
    code, calls, observer, _ = _drive(which, _experiment(nest=which == "tree"), tmp_path, monkeypatch,
                                      [ValueError("not the model state"), None])
    with pytest.raises(ValueError, match="not the model state"):
        code()
    assert len(calls) == 1 and not observer.restarts


SAID = "fields/tlag was written by a step whose record says that nothing writes it"


class _ListsStepper:
    """A streamed domain's step that read a field its lists had left behind: the state breaks, and only then do they say so."""

    def __init__(self):
        from tilestream.recorded_transfers import Untouched
        self.steps, self.watch = 0, Untouched()
        self.inventory_fn = SimpleNamespace(settle=lambda wait=False: self.watch.settle(wait))

    def __call__(self, state, cfg, **_):
        from gpuwm.core.health import StepStabilityError
        self.steps += 1
        self.watch.waiting.append((SimpleNamespace(done=False, synchronize=lambda: None), np.array([1]), ["fields/tlag"]))
        raise StepStabilityError("d01 integration produced a non-finite state by model step 1")


@requires_cupy
@pytest.mark.parametrize("which", ["single", "tree"])
def test_a_stop_of_the_lists_is_not_tried_again_on_shorter_steps(which, tmp_path, monkeypatch):
    """Breakage: under an adaptive step it was read as lost stability, and the run began again twice and stopped there again."""
    from gpuwm.core.model import execute_experiment
    from test_delayed_nest_activation import _activate_in_place, _three_level_tree
    _activate_in_place(monkeypatch)
    stepper = _ListsStepper()

    def forecast():
        _, model = _three_level_tree(delay_s=54)
        execute_experiment(model, steppers={1: stepper}, validate_state=False)

    code, calls, observer, outdir = _drive(which, _experiment(adaptive=True, nest=which == "tree"), tmp_path, monkeypatch,
                                           [forecast, None])
    with pytest.raises(NotTheState, match=SAID):
        code()
    assert len(calls) == stepper.steps == 1 and not observer.restarts
    assert not (outdir / "evidence" / stability_retry.RECEIPT).exists()


@requires_cupy
def test_nor_in_the_one_domain_loop():
    from gpuwm import runtime
    stepper = _ListsStepper()

    @runtime._with_background_checkpoints
    def loop(*, stepper, checkpoints, closing):
        try:
            stepper(None, None)
        except FloatingPointError as error:
            setattr(error, stability_retry.BROKEN_ATTRIBUTE, True)
            raise

    with pytest.raises(NotTheState, match=SAID) as end:
        loop(stepper=stepper)
    assert not stability_retry.lost_stability(end.value) and stability_retry.lost_stability(end.value.__cause__)


# ---------------------------------------------------------------------- gpuwm run (ERA5, a configured case, WRF inputs)

def _runtime(monkeypatch, attempts):
    from gpuwm import runtime
    calls, reports = [], []

    def run(exp, data, outdir, *, restart, step_log, **_):
        assert sys.exc_info()[1] is None
        calls.append((exp.dt_exact(1), restart, stability_retry.declared_run(exp.root.run).dt))
        answer = attempts[len(calls) - 1]
        if isinstance(answer, BaseException):
            raise answer
        return SimpleNamespace(nan_free=True)

    monkeypatch.setattr(runtime, "_run_experiment", run)
    monkeypatch.setattr(runtime, "_write_runtime_report", lambda *a, **k: reports.append(k))
    return runtime, calls, reports


def test_a_configured_run_goes_back_and_finishes(tmp_path, monkeypatch):
    exp = _experiment(nest=False)
    where = dict(domain_id=1, elapsed_seconds=1500.0, step=exp.dt_exact(1), state=SimpleNamespace(physics=None))
    from gpuwm.runtime import _unstable
    runtime, calls, reports = _runtime(monkeypatch, [_unstable("a non-finite state", **where), None])
    observer = _Observer()
    runtime.run_experiment(exp, None, tmp_path, progress_callback=observer)
    own = exp.root.run.dt
    assert calls == [(exp.dt_exact(1), None, own), (exp.dt_exact(1) / 2, None, own)]
    assert observer.restarts == [f"from its start with steps of {own / 2:.4g} s"]        # not the retry's line again
    assert reports[0]["step_retry"]["status"] == "RECOVERED"
    states = [json.loads(line)["status"] for line in (tmp_path / "progress.jsonl").read_text().splitlines()
              if '"run_end"' in line]
    assert states[-1] == "SUCCESS" and "FAIL" not in states


def test_a_configured_run_ends_on_any_other_failure(tmp_path, monkeypatch):
    runtime, calls, reports = _runtime(monkeypatch, [RuntimeError("no such file"), None])
    with pytest.raises(RuntimeError, match="no such file"):
        runtime.run_experiment(_experiment(nest=False), None, tmp_path, progress_callback=None)
    assert len(calls) == 1 and not reports


def test_the_one_domain_gate_is_still_a_runtime_error():
    """Callers that catch the loop's RuntimeError keep doing so."""
    from gpuwm.runtime import _UnstableCase
    assert issubclass(_UnstableCase, RuntimeError) and stability_retry.lost_stability(_UnstableCase("x"))


def test_the_last_gate_of_a_run_says_when_and_on_what_step(tmp_path, monkeypatch):
    """Breakage: a run whose last state was out of bounds began again from its start, as if it had failed at 0 min."""
    from gpuwm.prepared_single_domain_forecast import _failure_clock
    exp = _experiment(nest=False)
    clock = SimpleNamespace(elapsed_seconds=21600.0, step_ticks=60, tick_den=1)
    node = SimpleNamespace(cfg=exp.root, clock=clock, state=SimpleNamespace(physics=None))
    error = stability_retry.final_gate("final health failed", node, clock)
    assert stability_retry.lost_stability(error) and _failure_clock(error, 0.0) == 21600.0
    assert getattr(error, stability_retry.STEPS_ATTRIBUTE) == {1: 60}
    retry = _retry(exp, tmp_path, monkeypatch, [(18000.0, tmp_path / "c5")])
    assert retry.after(error, _failure_clock(error, 0.0)).restart == tmp_path / "c5"


@pytest.mark.parametrize("ok, goes_on", [(False, True), (True, False)])
def test_a_scheme_that_meets_the_broken_state_first_is_answered(tmp_path, monkeypatch, ok, goes_on):
    """Breakage: a 300 s step at 12 km ended in the microphysics' own FloatingPointError, and the run never went back."""
    exp = _experiment(nest=False)
    node = SimpleNamespace(cfg=exp.root, state=SimpleNamespace(physics=None),
                           clock=SimpleNamespace(elapsed_seconds=1500.0, step_ticks=60, tick_den=1))
    monkeypatch.setattr("gpuwm.core.health.health_validator_for_domain", lambda model, at: SimpleNamespace(
        validate=lambda phase: SimpleNamespace(ok=ok)))
    retry = _retry(exp, tmp_path, monkeypatch)
    for error in (FloatingPointError("microphysics RAINNC contains a non-finite value"), ValueError("hfx must be finite")):
        stability_retry.mark(error, SimpleNamespace(walk_parent_first=lambda: [node]))
        assert stability_retry.lost_stability(error) is goes_on
    assert (retry.after(error, 1500.0) is not None) is goes_on


def test_a_state_that_cannot_be_read_changes_nothing():
    def unreadable():
        raise MemoryError
    error = FloatingPointError("x")
    stability_retry.mark_broken(error, [unreadable])
    assert not stability_retry.lost_stability(error)


@pytest.mark.parametrize("restart, same", [(None, True), ("c1", False)])
def test_an_attempt_knows_that_it_goes_on_with_its_own_run(tmp_path, monkeypatch, restart, same):
    """Breakage: the second attempt of a nested run met the evidence folder of the first and ended with File exists."""
    retry = _retry(_experiment(), tmp_path, monkeypatch, [(3600.0, tmp_path / "c1")])
    retry.first_restart = None if restart is None else tmp_path / restart
    assert not stability_retry.goes_back_within_a_fresh_run()
    with retry.leg():
        assert not stability_retry.goes_back_within_a_fresh_run()
    retry.after(_gate(), 5000.0)
    with retry.leg():
        assert stability_retry.goes_back_within_a_fresh_run() is same


def test_the_frames_of_a_nest_that_may_not_be_born_again_leave_the_folder(tmp_path, monkeypatch):
    """Breakage: a nest of its own storm was born after the checkpoint and wrote two frames; on shorter steps its storm
    was found later, and the two frames stood in the folder as hours of a nest that did not exist."""
    exp = _experiment()
    born = replace(exp.domains[-1], spawn=object())
    exp = replace(exp, domains=(*exp.domains[:-1], born))
    start = exp.start_time.replace(tzinfo=None)
    root, nest = int(exp.root.grid_id), int(born.grid_id)

    def frame(grid, minutes, folder=""):
        from datetime import timedelta
        path = tmp_path / folder / f"wrfout_d{grid:02d}_{start + timedelta(minutes=minutes):%Y-%m-%d_%H_%M_%S}"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"words")
        return path

    kept = [frame(root, 60), frame(root, 90), frame(nest, 60, f"d{nest:02d}/episode-001")]
    gone = [frame(nest, 75, f"d{nest:02d}/episode-001"), frame(nest, 90, f"d{nest:02d}/episode-002")]
    retry = _retry(exp, tmp_path, monkeypatch, [(3600.0, tmp_path / "c1")])
    assert retry.after(_gate(), 5400.0).restart == tmp_path / "c1"
    assert all(path.is_file() for path in kept) and not any(path.exists() for path in gone)
    aside = tmp_path / "evidence" / "frames-before-step-back-1"
    assert sorted(path.name for path in aside.rglob("*") if path.is_file()) == sorted(f"set-aside-{path.name}" for path in gone)
    assert not [path for path in tmp_path.rglob("wrfout_*") if "evidence" in path.parts]


def test_births_and_moves_before_the_checkpoint_stay_in_the_runs_records(tmp_path):
    """Breakage: the run went on in its own folder and began its records anew: evidence/nest-lives.json named no nest
    that was born before the checkpoint."""
    from gpuwm.core import relocation_runner, spawn_runner
    births = tmp_path / "spawn_receipts.jsonl"
    births.write_text("".join(json.dumps(row) + "\n" for row in (
        {"event": "spawned", "elapsed_seconds": 1800.0}, {"event": "held", "elapsed_seconds": 3900.0},
        {"event": "closed"})) + "{\"event\": \"he")
    assert [json.loads(row)["elapsed_seconds"] for row in spawn_runner._rows_before(births, 3900.0).splitlines()] == [1800.0]
    assert spawn_runner._rows_before(tmp_path / "none", 3900.0) == ""
    moves = tmp_path / "relocation_receipts.d02.json"
    moves.write_text(json.dumps({"receipts": [{"event": "relocated", "elapsed_seconds": s} for s in (1800.0, 3900.0)]}))
    assert [row["elapsed_seconds"] for row in relocation_runner._rows_before(moves, 3900.0)] == [1800.0]
    assert relocation_runner._rows_before(tmp_path / "none", 3900.0) == []


# ---------------------------------------------------------------------- the doors of WRF's own files


def _door(exp, tmp_path, monkeypatch, attempts, initialization=None):
    """The runner both of these doors share, over a stubbed forecast."""

    from gpuwm import wrfinput_forecast as door
    calls, armed, stopped = [], [], []

    def run(bound, *, output_directory, restart, initialization, io_mode, first_products):
        assert sys.exc_info()[1] is None          # nothing of the last attempt is still held
        calls.append(SimpleNamespace(dt=bound.experiment.dt_exact(1), restart=restart, begins=initialization,
                                     maps=first_products, inputs=bound))
        answer = attempts[len(calls) - 1]
        if answer is not None:
            raise answer

    def arm(args, *, outdir, observer, started):
        armed.append(SimpleNamespace(restart=args.restart, halt=lambda: None, wait=lambda *a, **k: True))
        return armed[-1]

    monkeypatch.setattr(tree, "run_prepared_tree", run)
    monkeypatch.setattr(tree, "_release_attempt_memory", lambda: None)
    monkeypatch.setattr(single, "_route_owned_first_products", arm)
    monkeypatch.setattr("gpuwm.first_products.halt_renders_and_wait", lambda *_a, **_k: True)
    monkeypatch.setattr(door, "stop_door_renders", lambda maps, error: stopped.append(maps))
    plan = {"render_products": "refl", "render": str(tmp_path / "maps"), "restart": None}
    begin = lambda: door.run_door_tree(
        _Inputs(exp), plan=plan, outdir=tmp_path, restart=None, started=0.0,
        initialization=initialization or (lambda bound: ("begins on", bound.experiment.dt_exact(1))), io_mode="history")
    return begin, calls, armed, stopped


@requires_cupy
def test_a_run_from_wrfs_own_files_goes_back_and_finishes(tmp_path, monkeypatch):
    """Breakage: only ``go``, ``sim`` and ``run CONFIG`` went back; from wrfinput and met_em the run ended there."""
    exp = _experiment()
    begin, calls, armed, stopped = _door(exp, tmp_path, monkeypatch, [_gate(), None])
    assert begin() is armed[-1] and len(armed) == 2 and not stopped
    own = exp.dt_exact(1)
    assert [(c.dt, c.restart, c.begins, c.maps) for c in calls] == [
        (own, None, ("begins on", own), armed[0]), (own / 2, None, ("begins on", own / 2), armed[1])]
    assert json.loads((tmp_path / "evidence" / stability_retry.RECEIPT).read_text())["status"] == "RECOVERED"


@requires_cupy
def test_a_run_from_wrfs_own_files_ends_on_what_shorter_steps_do_not_mend(tmp_path, monkeypatch):
    begin, calls, armed, stopped = _door(_experiment(), tmp_path, monkeypatch, [ValueError("not the model state"), None])
    with pytest.raises(ValueError, match="not the model state"):
        begin()
    assert len(calls) == 1 and stopped == armed


def test_a_nest_that_is_away_at_the_failure_keeps_the_counts_of_its_own_step(tmp_path):
    """A nest born after the failure, or retired before it, is not in the failure's record of cadences."""
    from gpuwm.core import physics
    run = SimpleNamespace(dt=5.0, radt=5.0, radt_minutes=0.0, cudt_minutes=1.0, bldt=0.0, use_adaptive_time_step=False)
    counts = stability_retry.cadence_of(run)
    assert counts == {"bldt_seconds": 5.0, "stepbl": 1, "radt_seconds": 300.0, "stepra": 60, "cudt_seconds": 60.0, "stepcu": 12}
    declared = SimpleNamespace(domains=[SimpleNamespace(grid_id=1, run=run), SimpleNamespace(grid_id=2, run=run),
                                        SimpleNamespace(grid_id=3, run=SimpleNamespace())])
    recorded = {1: {"stepra": 20}}
    assert stability_retry._cadences(declared, recorded) == {1: {"stepra": 20}, 2: counts}
    assert recorded == {1: {"stepra": 20}}
    # The driver's own lines, so that the two cannot drift apart unseen.
    source = Path(physics.__file__).read_text(encoding="utf-8")
    for line in ("self.bldt_seconds = _physics_interval_seconds(cfg.bldt, cfg.dt)",
                 "self.stepbl = max(int(round(self.bldt_seconds / cfg.dt)), 1)",
                 "self.stepra = _physics_interval_steps(self.radt_minutes, cfg.dt)",
                 "self.stepcu = _physics_interval_steps(self.cudt_minutes, cfg.dt)",
                 "self.radt_seconds = _physics_period_seconds(self.radt_minutes, cfg)",
                 "self.radt_seconds = self.stepra * float(cfg.dt)", "self.cudt_seconds = self.stepcu * float(cfg.dt)"):
        assert line in source


def test_the_shorter_leg_knows_the_counts_of_every_declared_nest(tmp_path, monkeypatch):
    exp = _experiment()
    retry = _retry(exp, tmp_path, monkeypatch)
    gids = [int(d.grid_id) for d in exp.domains]
    assert len(gids) > 1
    error = _gate(cadence={gids[0]: stability_retry.cadence_of(exp.root.run)})
    assert retry.after(error, 1500.0) is not None
    nest = retry.experiment.domains[-1].run
    asked = stability_retry.cadence_of(exp.domains[-1].run)
    with retry.leg():
        assert {name: stability_retry.declared_cadence(nest, name, None) for name in asked} == asked

"""A stop request is kept, wherever in Python the signal lands.

THE BREAKAGE (30 Dec 2026): a SIGTERM reached a downscaled run while Python was in the callback of a weak reference.  The run
said that it was stopping, Python dropped the exception, and the run went on for 44 s to its regular end.
"""

import ast
import os
import signal
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_posix = pytest.mark.skipif(os.name != "posix", reason="starts a process with SIGINT at its default")

#: Each sends the signal to this process from inside a place that loses what its handler raises.
_PLACES = """
import os, signal, sys, time, weakref

def send(number):
    signal.raise_signal(number)
    for _ in range(1000):           # the handler runs at one of these
        pass

class Thing:
    pass

class Finalized:
    def __del__(self): send(self.number)

def weakref_callback(number):
    thing = Thing(); keep = weakref.ref(thing, lambda _: send(number)); del thing

def finalizer(number):
    thing = Finalized(); thing.number = number; del thing

def bare_except(number):
    try: send(number)
    except BaseException: pass

def dropped_then_kept(number):      # what is delivered again is lost as well
    weakref_callback(number)
    try: time.sleep(1)
    except BaseException: pass

hit, number = globals()[sys.argv[1]], getattr(signal, sys.argv[2])

def forecast(*_a, **_k):            # the real step loop of a nested run, with a solve that only sleeps
    from datetime import datetime
    from gpuwm.config import RunConfig
    from gpuwm.core.clock import build_schedule, execute_schedule
    from gpuwm.experiment import DomainConfig, ExperimentConfig, VerticalConfig
    def domain(gid, ratio):
        run = RunConfig(nx=30, ny=30, nz=4, dx=12000.0, dy=12000.0, ztop=12000.0, dt=60.0/ratio, run_seconds=3600.0,
                        output_interval_s=600.0, restart_interval_s=0.0, specified=gid == 1, nested=gid > 1, grid_id=gid)
        return DomainConfig(grid_id=gid, parent_id=gid - 1, i_parent_start=1, j_parent_start=1, parent_grid_ratio=ratio,
                            parent_time_step_ratio=ratio, history_interval_s=600.0, run=run, time_step=60 if gid == 1 else None)
    experiment = ExperimentConfig(
        name="nested", start_time=datetime(1974, 4, 3, 12), run_seconds=3600.0, projection=None, restart_interval_s=0.0,
        vertical=VerticalConfig(eta_levels=(), p_top=0.0, hybrid_opt=0, etac=0.2), domains=(domain(1, 1), domain(2, 3)))
    done = []
    def on_step(gid, clock):
        done.append(gid)
        if len(done) == 3: hit(number)
        time.sleep(0.01)
    try: execute_schedule(build_schedule(experiment), on_step=on_step)
    finally:                        # what a run does at its end; a second signal would break it off
        print("steps", len(done), flush=True); time.sleep(0.3); print("cleaned up", flush=True)
    return 0
"""


def _run(tmp_path, body, place, name):
    (tmp_path / "stop_places.py").write_text(_PLACES)
    (tmp_path / "run.py").write_text("from stop_places import *\n" + textwrap.dedent(body))
    done = subprocess.run(
        [sys.executable, str(tmp_path / "run.py"), place, name], capture_output=True, text=True, timeout=170, cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": os.pathsep.join([str(tmp_path), str(_ROOT), os.environ.get("PYTHONPATH", "")]),
             "GPUWM_FORECAST_RUN_ID": "a" * 32, "GPUWM_FORECAST_CONFIG_DIGEST": "b" * 64,
             "GPUWM_FORECAST_STARTED_AT": "2026-12-30T00:00:00Z"},
        preexec_fn=lambda: signal.signal(signal.SIGINT, signal.default_int_handler))
    steps = [int(line.split()[1]) for line in done.stdout.splitlines() if line.startswith("steps ")]
    return done.returncode, steps, done.stdout + done.stderr


_LOST_IN = pytest.mark.parametrize("place", ["weakref_callback", "finalizer", "bare_except", "dropped_then_kept"])


@_posix
@_LOST_IN
@pytest.mark.parametrize("name, status", [("SIGTERM", 143), ("SIGINT", 130)])
def test_a_downscaled_run_ends_on_a_stop_that_was_lost(tmp_path, place, name, status):
    code, steps, said = _run(tmp_path, """
        from gpuwm.offline_child_run import stop_on_signal
        try:
            with stop_on_signal(): forecast()
        except KeyboardInterrupt: sys.exit(130)
    """, place, name)
    assert code == status, said
    assert 3 <= steps[0] < 30 and "cleaned up" in said, said            # of 240
    assert said.count("-- stopping; the run records the stop and ends.") == 1, said


@_posix
@_LOST_IN
def test_the_worker_of_a_forecast_ends_on_a_lost_ctrl_c(tmp_path, place):
    """``gpuwm go`` and ``gpuwm sim``: their worker has Python's own Ctrl-C handler."""
    code, steps, said = _run(tmp_path, """
        from gpuwm import forecast_supervisor
        try: sys.exit(forecast_supervisor.main(["worker_of_this_test", "--outdir", os.getcwd()]))
        except KeyboardInterrupt: sys.exit(130)
    """.replace("        from gpuwm", "        import types; sys.modules['worker_of_this_test'] = types.SimpleNamespace(main=forecast)\n        from gpuwm", 1),
        place, "SIGINT")
    assert code == 130, said
    assert 3 <= steps[0] < 30 and "cleaned up" in said, said


@_posix
@_LOST_IN
def test_a_command_that_is_the_forecast_itself_ends_on_a_lost_ctrl_c(tmp_path, place):
    """``gpuwm run --wrfinput`` without a supervisor."""
    code, steps, said = _run(tmp_path, """
        from gpuwm import cli
        cli._dispatch = forecast
        sys.exit(cli.main(["version"]))
    """, place, "SIGINT")
    assert code == 130, said
    assert 3 <= steps[0] < 30 and "cleaned up" in said, said


@_posix
@pytest.mark.parametrize("place", ["weakref_callback", "finalizer"])
def test_a_command_that_only_waits_ends_on_a_lost_ctrl_c(tmp_path, place):
    """The door of ``gpuwm go`` waits for its stages and has no step loop."""
    code, _steps, said = _run(tmp_path, """
        from gpuwm import cli
        def waits(args):
            hit(number); time.sleep(20); print("waited to the end"); return 0
        cli._dispatch = waits
        sys.exit(cli.main(["version"]))
    """, place, "SIGINT")
    assert code == 130 and "waited to the end" not in said, said


@_posix
@pytest.mark.parametrize("raised", ["SystemExit(128 + number)", "InterruptedError('stopped')"])
def test_what_another_handler_raised_is_delivered_again(tmp_path, raised):
    """The launchers of ensembles, the continued preparation and the wave run have handlers of their own."""
    code, _steps, said = _run(tmp_path, f"""
        from gpuwm.signal_report import no_stop_is_lost
        def stop(number, frame): raise {raised}
        signal.signal(number, stop)
        with no_stop_is_lost():
            print("open", flush=True); hit(number); time.sleep(20)
            print("waited to the end")
    """, "weakref_callback", "SIGTERM")
    assert code == (143 if "SystemExit" in raised else 1), said
    assert "open" in said and "waited to the end" not in said, said


@_posix
def test_windows_delivers_it_through_the_interpreter(tmp_path):
    """There is no ``pthread_kill`` there."""
    code, _steps, said = _run(tmp_path, """
        import types
        from gpuwm import signal_report
        signal_report.os = types.SimpleNamespace(name="nt"); del signal.pthread_kill
        with signal_report.no_stop_is_lost():
            hit(number)
            for _ in range(200): time.sleep(0.01)
            print("went on")
    """, "weakref_callback", "SIGINT")
    assert "went on" not in said and "KeyboardInterrupt" in said and code != 0, said


@_posix
def test_a_finalizer_that_fails_by_itself_is_reported_as_before(tmp_path):
    code, _steps, said = _run(tmp_path, """
        from gpuwm.signal_report import keep_stops
        keep_stops()
        class Bad:
            def __del__(self): raise ValueError("of its own")
        Bad(); time.sleep(0.2); print("went on")
    """, "finalizer", "SIGINT")
    assert code == 0 and "went on" in said and "of its own" in said, said


def test_a_run_leaves_no_mark_for_the_next_one_in_its_process():
    from gpuwm import signal_report

    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with pytest.raises(KeyboardInterrupt), signal_report.report_on_signal("gpuwm run"):
            signal.raise_signal(signal.SIGINT)
            for _ in range(1000):
                assert signal_report.ASKED is None
        assert signal_report.ASKED is None
        with signal_report.no_stop_is_lost():
            assert signal.getsignal(signal.SIGINT) is not signal.default_int_handler
        assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
    finally:
        signal.signal(signal.SIGINT, before)


@pytest.mark.parametrize("name, loops", [("core/clock.py", 1), ("runtime.py", 1), ("offline_child_run.py", 1), ("core/dfi_graph.py", 2)])
def test_every_step_loop_looks_for_the_mark(name, loops):
    """The other loops need a card; what is read here is that a new step begins with the look."""
    tree = ast.parse((_ROOT / "gpuwm" / name).read_text(encoding="utf-8"))
    looks = [node for node in ast.walk(tree) if isinstance(node, ast.If)
             and ast.unparse(node) == "if signal_report.ASKED is not None:\n    signal_report.stop_now()"]
    heads = [node.body[0] for node in ast.walk(tree) if isinstance(node, (ast.For, ast.While, ast.If))]
    assert len(looks) == loops and all(any(look is head for head in heads) for look in looks)

"""A forecast that ``gpuwm go`` stopped itself says why in one sentence, and is found again with its checkpoint.

THE BREAKAGE (30 Dec 2026): the reason stood below the traceback of a KeyboardInterrupt nobody had pressed, and the same command
typed again began at hour 0 although a checkpoint lay in the run folder.
"""

import json
import os
from pathlib import Path
import subprocess
import sys
import threading

import pytest

from gpuwm import go_cli, go_handoff, late_source, resume, supervisor

_HANGS = '''
import sys, time
from pathlib import Path
def main(argv, *, observer):
    out = Path(argv[argv.index("--outdir") + 1])
    out.mkdir()
    print("the forecast's own last line", file=sys.stderr, flush=True)
    observer(model_elapsed_seconds=60., outer_step=1, last_durable_wrfout=None, last_checkpoint=None)
    observer.finalizing("drain-history-writers")
    time.sleep(120)
'''


def test_a_stopped_forecast_says_why_in_one_sentence(tmp_path, monkeypatch, capsys):
    (tmp_path / "forecast_hangs.py").write_text(_HANGS, encoding="utf-8")
    env = go_cli._stage_env()
    env["PYTHONPATH"] = os.pathsep.join([str(tmp_path), str(Path(go_cli.__file__).resolve().parents[1])])
    monkeypatch.setattr(go_cli, "_stage_env", lambda: env)
    monkeypatch.setattr(supervisor, "finalization_stale_threshold_seconds", lambda *a: 0.3)
    with pytest.raises(go_cli.GoStageFailed) as caught:
        go_cli._run_stage("forecast", [sys.executable, "-m", "forecast_hangs", "--outdir", str(tmp_path / "run")], explain=False)
    said = capsys.readouterr().out.splitlines()
    assert [line for line in said if "forecast stalled" in line] == [said[-1]]
    assert said[-1].startswith("go: this command stopped the forecast itself: forecast stalled in finalizing:drain-history-writers")
    assert not any("Traceback" in line or "KeyboardInterrupt" in line for line in said)
    kept = (tmp_path / "run" / go_cli.STOPPED_LOG).read_text(encoding="utf-8")
    assert "the forecast's own last line" in kept and "time.sleep(120)" in kept       # the place where it stood
    assert caught.value.code == 124 and "forecast stalled" in caught.value.stopped


def test_the_stop_of_a_run_is_found_with_its_checkpoint(tmp_path, monkeypatch):
    run = tmp_path / "run-1"
    saved = run / "run" / "gpuwmrst_d01_2026-12-30_13_00_00.npz"
    saved.parent.mkdir(parents=True)
    reached = [3600.0]
    monkeypatch.setattr(resume, "_check_set", lambda *a: None)
    monkeypatch.setattr(resume, "resume_written_mode_note", lambda *a, **k: None)
    monkeypatch.setattr(go_handoff, "_checkpoint_seconds", lambda path: (reached[0], 7200.0))

    def ended(**record):
        (run / "events.jsonl").write_text(json.dumps({"event": "failed", "status": "FAILED", **record}) + "\n", encoding="utf-8")
        return late_source.watchdog_stop(run)

    assert ended(exit_code=124, message="forecast stalled") is None             # no checkpoint yet: it starts again
    saved.write_bytes(b"checkpoint")
    stop = ended(exit_code=124, message="forecast stalled")
    assert stop["checkpoint"] == saved.resolve()
    assert "stopped the forecast in" in late_source.say(stop) and "at 1 h" in late_source.say(stop)
    assert ended(exit_code=1) is None and ended(exit_code=75, error_class="SourceBehind") is None
    reached[0] = 7200.0
    assert ended(exit_code=124, message="forecast stalled") is None             # its last hour is there


def _a_forecast_that_hangs(tmp_path, monkeypatch):
    (tmp_path / "forecast_hangs.py").write_text(_HANGS, encoding="utf-8")
    env = go_cli._stage_env()
    env["PYTHONPATH"] = os.pathsep.join([str(tmp_path), str(Path(go_cli.__file__).resolve().parents[1])])
    monkeypatch.setattr(go_cli, "_stage_env", lambda: env)
    monkeypatch.setattr(supervisor, "finalization_stale_threshold_seconds", lambda *a: 0.3)
    return [sys.executable, "-m", "forecast_hangs", "--outdir", str(tmp_path / "run")]


def test_a_killed_worker_may_take_longer_to_be_gone(tmp_path, monkeypatch, capsys):
    """2 s were given to a killed worker; one that needed longer ended go in a traceback."""

    wait = subprocess.Popen.wait

    def slow(self, timeout=None):
        if timeout is not None and timeout < 30.0:              # not gone within the time the stop used to give it
            raise subprocess.TimeoutExpired(self.args, timeout)
        return wait(self, timeout)

    command = _a_forecast_that_hangs(tmp_path, monkeypatch)
    monkeypatch.setattr(subprocess.Popen, "wait", slow)
    with pytest.raises(go_cli.GoStageFailed) as caught:
        go_cli._run_stage("forecast", command, explain=False)
    said = capsys.readouterr().out
    assert caught.value.code == 124 and "go: this command stopped the forecast itself: forecast stalled" in said
    assert "was killed" not in said


def test_a_worker_that_never_goes_is_named_and_not_waited_for(tmp_path, monkeypatch, capsys):
    release, wait, poll = threading.Event(), subprocess.Popen.wait, subprocess.Popen.poll
    read = go_cli._read_stage_output

    def never(self, timeout=None):
        raise subprocess.TimeoutExpired(self.args, timeout)

    command = _a_forecast_that_hangs(tmp_path, monkeypatch)
    monkeypatch.setattr(supervisor, "GONE_LIMIT_SECONDS", 0.2)
    monkeypatch.setattr(go_cli, "_read_stage_output", lambda *a, **k: (release.wait(60.0), read(*a, **k))[1])
    monkeypatch.setattr(subprocess.Popen, "poll", lambda self: None)
    monkeypatch.setattr(subprocess.Popen, "wait", never)
    try:
        with pytest.raises(go_cli.GoStageFailed) as caught:
            go_cli._run_stage("forecast", command, explain=False)
    finally:
        monkeypatch.setattr(subprocess.Popen, "wait", wait)
        monkeypatch.setattr(subprocess.Popen, "poll", poll)
        release.set()
    said = capsys.readouterr().out.splitlines()
    assert caught.value.code == 124
    assert said[-2].startswith("go: this command stopped the forecast itself: forecast stalled")
    assert said[-1].startswith("go: its process ") and "the system has still not let go of it" in said[-1]
    assert said[-1].endswith("if it stays, restart the computer.") and f"process {caught.value.still_there} " in said[-1]


def test_the_command_to_go_on_with_is_named_for_when_the_worker_is_gone(monkeypatch, capsys):
    line = "go: this forecast can go on from its checkpoint at 2024-05-21 18:20 UTC: gpuwm resume a.toml --outdir run-1"
    monkeypatch.setattr(go_handoff, "continue_line", lambda *a: line)
    go_cli._say_how_to_continue("a.toml", "run-1", sys.stdout, again=True, still_there=41, typed=["gpuwm", "go", "a.toml"])
    assert capsys.readouterr().out == (
        "go: when process 41 is gone, this forecast can go on from its checkpoint at 2024-05-21 18:20 UTC: gpuwm resume a.toml "
        "--outdir run-1, or the same command again (--start-over starts at hour 0 instead)\n")
    monkeypatch.setattr(go_handoff, "continue_line", lambda *a: None)
    go_cli._say_how_to_continue("a.toml", "run-1", sys.stdout, again=True, still_there=41, typed=["gpuwm", "go", "a.toml"])
    assert capsys.readouterr().out == (
        "go: when process 41 is gone, start the forecast again; it had written no checkpoint yet: gpuwm go a.toml\n")


def test_gpuwm_run_starts_no_second_worker_beside_one_that_never_goes(tmp_path, monkeypatch):
    """The watch of ``gpuwm run`` waited without end for such a worker."""

    from test_supervisor import _install_scripted_supervisor, _ScriptedProcess

    checkpoint = str(tmp_path / "checkpoint.npz")
    config, _, workers = _install_scripted_supervisor(monkeypatch, tmp_path, [[
        {"status": "integrating", "step": 5, "checkpoint": checkpoint},
        {"status": "integrating", "step": 4, "checkpoint": checkpoint}]])           # it went back, so it is stopped

    def never(self, timeout=None):
        assert timeout is not None, "waited without a limit"
        raise subprocess.TimeoutExpired(self.command, timeout)

    monkeypatch.setattr(_ScriptedProcess, "terminate", lambda self: None)
    monkeypatch.setattr(_ScriptedProcess, "kill", lambda self: None)
    monkeypatch.setattr(_ScriptedProcess, "wait", never)
    with pytest.raises(supervisor.SupervisorError, match="process 41000 was killed, but after 120 s") as caught:
        supervisor.supervise_experiment(config, tmp_path / "out", poll_seconds=0.05)
    assert "heartbeat regression" in str(caught.value) and len(workers) == 1
    assert str(caught.value).endswith(f"go on from the checkpoint with: gpuwm resume {config} --outdir {tmp_path / 'out'}")

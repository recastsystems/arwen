"""Every warning and note of a run reaches the reader once, from every door, and stands once in the run's log."""
import argparse
import io
import subprocess
import sys
import textwrap
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest

from gpuwm import supervisor
from gpuwm.command_output import AdvisoriesOnce, AdvisoryLines, LogAdvisories, advisory, advisory_scope

ROOT = Path(__file__).resolve().parents[1]
HELD = ("WARNING sea temperature and ice: held as at the start for the whole run (sst_update = 1 is not followed), because "
        "d01 runs in tiles or over several cards and a part of a domain does not read the series yet")
FUSED = "note: ArWen+ on d01, 12 km: advection, mixing, slow tendencies; ordinary kernels: microphysics (mp_physics = 28)"


def test_every_form_of_a_warning_is_an_advisory():
    assert advisory("warning: a thing") == "warning: a thing"
    assert advisory("  note: a thing") == "note: a thing"
    assert advisory(HELD) == HELD
    site = "/opt/venv/lib/python3.12/site-packages/"
    assert advisory(site + "gpuwm/core/nest.py:1441: RuntimeWarning: the nest keeps its own terrain") == "warning: the nest keeps its own terrain"
    assert advisory(r"C:\venv\Lib\site-packages\tilestream\driver.py:1799: UserWarning: two windows") == "warning: two windows"
    assert advisory(site + "cupy/x.py:9: PerformanceWarning: jitify warms up") == "warning: cupy: jitify warms up"
    assert advisory("land-surface mapping on the 144x160 mass grid") is None
    assert advisory("WARNINGS follow") is None


def test_the_relays_show_the_same_forms_and_keep_the_fused_parts_in_the_log():
    assert AdvisoryLines().shown("    " + HELD) == HELD
    assert AdvisoryLines().shown(FUSED) is None
    assert AdvisoryLines().shown("note: ARWEN_PLUS_MYNN is on, and this run takes the ordinary kernel: its kernels hold others") is None
    assert AdvisoryLines().shown("note: GPUWM_DYCORE_FAST_SLOW is on, and this run takes the ordinary kernel: use_theta_m = 1") is None
    assert AdvisoryLines().shown("note: this nest takes the ordinary large-eddy steps, not the fast ones, because of: mp_physics = 28") is None
    assert AdvisoryLines().shown("note: ocean: no ocean model (sf_ocean_physics = 0)") is not None


def test_a_growing_log_is_shown_once_and_in_whole_lines(tmp_path):
    out, err = tmp_path / "worker-01.stdout.log", tmp_path / "worker-01.stderr.log"
    said = []
    with LogAdvisories(said.append) as show:
        show(out, err)                                 # neither file is there yet
        out.write_bytes(b"resolved experiment configuration\nwarning: the first th")
        err.write_bytes(b"")
        show(out, err)
        assert said == []                              # the line is not finished
        with out.open("ab") as stream:
            stream.write(b"ing\nnote: two products drew nothing.  Why:\n  REFL: no radar\nplain words\n")
        err.write_bytes((HELD + "\n" + FUSED + "\nwarning: the first thing\n").encode())
        show(out, err)
        show(out, err)
        assert said == ["warning: the first thing", "note: two products drew nothing.  Why:", "  REFL: no radar",
                        HELD]
        again = tmp_path / "worker-02.stderr.log"      # the worker is started again and says the same
        again.write_bytes(b"warning: the first thing\n")
        show(tmp_path / "worker-02.stdout.log", again)
        with again.open("ab") as stream:
            stream.write(b"warning: its last word\n")
    assert said[4:] == ["warning: its last word"]


def test_a_stream_passes_everything_but_a_repeated_advisory():
    below, said = io.StringIO(), set()
    out, err = AdvisoriesOnce(below, said), AdvisoriesOnce(below, said)
    print("step 1", file=out)
    print("note: a tile says this", file=out)
    print("note: a tile says this", file=err, flush=True)
    print("notes are plain words", file=out)
    print("warning: Why:", file=out)
    print("  a reason", file=out)
    print("warning: Why:", file=out)
    print("  a reason", file=out)
    print("  12 %", end="", file=out)
    print("\r  24 %", file=out)
    print("note: go on? ", end="", flush=True, file=out)
    print("yes", file=out)
    print(FUSED, file=out)
    assert below.getvalue() == ("step 1\nnote: a tile says this\nnotes are plain words\nwarning: Why:\n  a reason\n"
                                "  12 %\r  24 %\nnote: go on? yes\n" + FUSED + "\n")


def test_a_terminal_is_spared_the_fused_parts():
    class Terminal(io.StringIO):
        def isatty(self):
            return True
    screen = Terminal()
    print(FUSED, file=AdvisoriesOnce(screen, set()))
    print("warning: seen", file=AdvisoriesOnce(screen, set()))
    assert screen.getvalue() == "warning: seen\n"


def test_a_python_warning_is_one_line_without_its_source():
    """In a process of its own: pytest takes the warnings of a test before they are written."""
    code = textwrap.dedent("""
        import sys, warnings
        from gpuwm.command_output import advisory_scope
        warnings.simplefilter("always")
        shape, stream = warnings.formatwarning, sys.stderr
        with advisory_scope():
            for _ in range(3):
                warnings.warn("the nest keeps\\nits own terrain", RuntimeWarning)
            with advisory_scope():                     # a segment inside the run
                warnings.warn("the nest keeps its own terrain", UserWarning)
            import numpy
            numpy.log(numpy.zeros(1))
        assert warnings.formatwarning is shape and sys.stderr is stream
        """)
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, timeout=300)
    assert done.returncode == 0, done.stderr
    assert done.stderr == "warning: the nest keeps its own terrain\nwarning: divide by zero encountered in log\n"


def test_a_worker_started_again_does_not_repeat_what_the_log_of_the_run_holds(tmp_path, monkeypatch, capsys):
    (tmp_path / "worker-01.stderr.log").write_text(HELD + "\nwarning: Why:\n  a reason\n")

    def body(args):
        print(HELD, "warning: Why:", "  a reason", "warning: new after the stop", sep="\n")
        return 0
    monkeypatch.setattr(supervisor, "_worker_main", body)
    monkeypatch.setattr(supervisor, "_parser", lambda: SimpleNamespace(
        parse_args=lambda _: argparse.Namespace(command="worker", outdir=str(tmp_path))))
    monkeypatch.setenv("GPUWM_WORKER_ATTEMPT", "2")
    assert supervisor.main([]) == 0
    assert capsys.readouterr().out == "warning: new after the stop\n"
    monkeypatch.setenv("GPUWM_WORKER_ATTEMPT", "1")      # a run of its own in the same folder says everything
    assert supervisor.main([]) == 0
    assert capsys.readouterr().out.count("sea temperature and ice") == 1


@pytest.mark.parametrize("command,times", [("sim", 1), ("run", 1), ("downscale", 1), ("sources", 2)])
def test_the_front_door_shows_an_advisory_once_for_a_forecast_and_leaves_a_listing_alone(command, times, monkeypatch, capsys):
    from gpuwm import cli

    def body(tokens):
        for _ in range(2):
            print("note: the same for every tile")
        return 0
    monkeypatch.setattr(cli, "_dispatch_argv", body)
    assert cli.main([command]) == 0
    assert capsys.readouterr().out.count("note: the same for every tile") == times


def test_gpuwm_run_hands_the_workers_warnings_to_the_terminal(tmp_path, monkeypatch):
    def worker(config, outdir, *, on_output, on_progress, **_):
        out, err = tmp_path / "worker-01.stdout.log", tmp_path / "worker-01.stderr.log"
        out.write_text("forcing decode: 17 valid times\n")
        err.write_text(HELD + "\n" + FUSED + "\n")
        on_output(out, err)
        beat = SimpleNamespace(model_elapsed_seconds=60.0, outer_step=1, last_checkpoint=None, config_digest="0")
        return SimpleNamespace(run_id="r", heartbeat=beat, attempts=1, stdout_logs=(out,), stderr_logs=(err,))

    screen = io.StringIO()
    monkeypatch.setattr(sys, "stderr", screen)
    monkeypatch.setattr(supervisor, "supervise_experiment", worker)
    monkeypatch.setattr(supervisor, "_current_transition_receipt", lambda *_: (None, None))
    args = argparse.Namespace(command="run", config="c.toml", outdir=str(tmp_path), restart=None, gpu_uuid=None, supervisor_max_restarts=0,
                              prep_timeout=None, allow_shared_gpu=False, health_debug=False)
    assert supervisor.supervise_from_cli(args) == 0
    assert screen.getvalue().count("sea temperature and ice: held as at the start") == 1
    assert "forcing decode" not in screen.getvalue() and "ArWen+" not in screen.getvalue()


def test_output_beside_the_steps_still_starts_under_the_filter(tmp_path):
    """gpuwm.io.beside takes a file as standard output only when nothing stands in front of it."""
    log = tmp_path / "run.log"
    code = textwrap.dedent("""
        import sys
        from gpuwm.command_output import AdvisoriesOnce, advisory_scope
        from gpuwm.io import beside
        plain = beside._library() is not None
        with advisory_scope():
            print("note: twice")
            assert beside.standard_output() is plain
            assert isinstance(sys.stdout, AdvisoriesOnce)
            print("note: twice")
            print("step 1")
            sys.stdout.flush()
        """)
    with log.open("w") as stream:
        subprocess.run([sys.executable, "-c", code], stdout=stream, stderr=subprocess.STDOUT, cwd=ROOT, check=True, timeout=300)
    assert log.read_text() == "note: twice\nstep 1\n"

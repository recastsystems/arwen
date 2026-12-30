"""Regression coverage for forecast supervision and render ownership."""

import dataclasses
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from gpuwm import clocks, forecast_supervisor as fs, go_cli, supervisor


@pytest.fixture
def render_worker(tmp_path, monkeypatch):
    source = r'''
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timedelta
from gpuwm import first_products, go_cli, live_products, render_georef

def main(argv, *, observer):
    out = Path(argv[argv.index('--outdir') + 1])
    out.mkdir(parents=True)
    pictures = out / 'png'
    stop = '--stop-probe' in argv
    def render(command):
        time.sleep(2)
        target = Path(command[command.index('--out') + 1])
        frame = Path(command[command.index('--series') - 1])
        key = 'd01/field/20260928/' + frame.name + '.png'
        (target / key).parent.mkdir(parents=True, exist_ok=True)
        (target / key).write_bytes(b'fixture')
        (target / render_georef.GEOREF_FILENAME).write_text(json.dumps({
            'schema': render_georef.GEOREF_SCHEMA, 'generated_utc': '2026-09-28T00:00:00Z',
            'panels': {key: {'projection': 'lambert'}}, 'without_georeference': []}))
        return subprocess.CompletedProcess(command, 0, '', '')
    if stop:
        child = out / 'renderer.py'
        child.write_text("import os,sys,time\nfrom pathlib import Path\n"
                         "Path(sys.argv[1]).write_text(str(os.getpid()))\n"
                         "Path(sys.argv[2]).write_text('unfinished')\n"
                         "time.sleep(25)\nPath(sys.argv[3]).write_text('orphan')\n")
        go_cli.render_command = lambda plan, frames=None, **kw: [
            sys.executable, str(child), str(out / 'renderer.pid'),
            str(plan['render'] / 'partial.png'), str(out / 'orphan.txt')]
    renders = live_products.LandingRenders(
        {'run': out, 'render': pictures, 'render_products': 'all'},
        report=lambda *a, **k: None, report_live=lambda *a, **k: None,
        warn=lambda *a, **k: None, runner=None if stop else render)
    start = datetime(2026, 9, 28)
    # Two live waves after the exclusive early render exceed the step bound
    # at every worker width, including a host that draws three frames at once.
    frame_count = 1 if stop else 1 + 2 * getattr(renders.live, '_concurrency', 1)
    for index in range(frame_count):
        valid = start + timedelta(hours=index)
        frame = out / ('wrfout_d01_' + valid.strftime('%Y-%m-%d_%H_%M_%S'))
        frame.write_bytes(b'frame fixture')
        renders.frame_committed(domain=1, valid_time=valid, path=frame)
    if stop:
        deadline = time.monotonic() + 10
        while not (out / 'renderer.pid').exists() and time.monotonic() < deadline:
            time.sleep(.01)
        assert (out / 'renderer.pid').exists()
    observer(model_elapsed_seconds=1., outer_step=1,
             last_durable_wrfout=None, last_checkpoint=None)
    try:
        if stop:
            print('worker diagnostic before stall', file=sys.stderr, flush=True)
            observer.finalizing('stalled-output')
            time.sleep(25)
        else:
            observer.finalizing('finish-first-products')
            joined = time.monotonic()
            renders.wait()
            (out / 'drain.json').write_text(json.dumps({'seconds': time.monotonic() - joined}))
    except KeyboardInterrupt:
        renders.halt()
        (out / 'interrupted.txt').write_text('renders halted')
        raise
    return 0
'''
    (tmp_path / 'render_probe.py').write_text(source, encoding='utf-8')
    env = go_cli._stage_env()
    env['PYTHONPATH'] = os.pathsep.join([str(tmp_path), str(Path(go_cli.__file__).resolve().parents[1])])
    monkeypatch.setattr(go_cli, '_stage_env', lambda: env)
    return [sys.executable, '-m', 'render_probe', '--outdir', str(tmp_path / 'run')]


def test_real_landing_drain_outlasts_step_bound(render_worker, monkeypatch):
    # The real LandingRenders drain at a smaller scale: a finalization
    # bound of 0.5 s, a landing wait of 30 s and 2 s per stand-in frame,
    # so draining three frames outlasts the bound alone several times over.
    # The drain is timed from after the worker's two heartbeat writes, which
    # the renders run under: at 1 s a frame a loaded host's writes could
    # leave less than the 2 s asserted below.
    from gpuwm import live_products

    bound = .5
    monkeypatch.setattr(supervisor, 'finalization_stale_threshold_seconds',
                        lambda *a: bound)
    monkeypatch.setattr(live_products, 'landing_render_wait_seconds', lambda: 30.)
    ends = []
    go_cli._run_stage('forecast', render_worker, explain=False,
                      observer=SimpleNamespace(stage_end=lambda **f: ends.append(f)))
    assert [(end['exit_code'], end['ok']) for end in ends] == [(0, True)]
    out = Path(render_worker[-1])
    assert json.loads((out / 'drain.json').read_text())['seconds'] > 4 * bound
    assert supervisor.read_heartbeat(out / 'run-progress.json').status == 'complete'
    assert len(list((out / 'png').rglob('*.png'))) == len(list(out.glob('wrfout_*')))


@pytest.mark.skipif(os.name != 'posix', reason='POSIX interrupt and renderer ownership')
def test_watchdog_stop_reaps_renderer_and_sweeps_scratch(render_worker, monkeypatch):
    monkeypatch.setattr(supervisor, 'finalization_stale_threshold_seconds', lambda *a: .3)
    with pytest.raises(go_cli.GoStageFailed) as caught:
        go_cli._run_stage('forecast', [*render_worker, '--stop-probe'], explain=False)
    out = Path(render_worker[-1])
    pid = int((out / 'renderer.pid').read_text())
    try:
        assert caught.value.code == 124
        assert (out / 'interrupted.txt').exists()
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
        assert not list((out / 'png').glob('.*scratch*'))
        assert not (out / 'orphan.txt').exists()
    finally:
        # The red run must not leave its deliberately orphaned probe alive.
        import signal
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass


def test_watchdog_preserves_worker_stderr(tmp_path, monkeypatch):
    (tmp_path / 'stderr_probe.py').write_text('''
import sys,time
from pathlib import Path
def main(argv, *, observer):
    Path(argv[argv.index('--outdir')+1]).mkdir()
    print('worker diagnostic before stall', file=sys.stderr, flush=True)
    observer(model_elapsed_seconds=1., outer_step=1, last_durable_wrfout=None, last_checkpoint=None)
    observer.finalizing('stalled-output')
    try:
        time.sleep(20)
    except KeyboardInterrupt:
        return 1
''')
    env = go_cli._stage_env()
    env['PYTHONPATH'] = os.pathsep.join([str(tmp_path), str(Path(go_cli.__file__).resolve().parents[1])])
    monkeypatch.setattr(go_cli, '_stage_env', lambda: env)
    monkeypatch.setattr(supervisor, 'finalization_stale_threshold_seconds', lambda *a: .3)
    events = []
    with pytest.raises(go_cli.GoStageFailed) as caught:
        go_cli._run_stage('forecast', [sys.executable, '-m', 'stderr_probe', '--outdir', str(tmp_path/'run')],
                          explain=False, observer=SimpleNamespace(
                              stage_failed=lambda **fields: events.append(fields)))
    assert 'worker diagnostic before stall' in caught.value.diagnostic
    assert 'forecast stalled' in caught.value.diagnostic.splitlines()[-1]
    assert any('worker diagnostic before stall' in row.get('diagnostic', '') for row in events)


def _watch(tmp_path):
    return fs.ForecastWatchdog([sys.executable, '-m', 'probe', '--outdir', str(tmp_path)])


def test_a_restart_s_first_step_is_preparation_not_integration(tmp_path, monkeypatch):
    # A go --restart enters at its checkpoint's step, not step 0, and its
    # first step still compiles every kernel.
    now = [0.]
    monkeypatch.setattr(fs.time, 'monotonic', lambda: now[0])
    watch = _watch(tmp_path)
    beat = fs.ForecastHeartbeat(watch.path, run_id=watch.run_id,
                                config_sha256=watch.digest, started_at_utc=watch.started_at)
    beat(model_elapsed_seconds=300., outer_step=5, last_durable_wrfout=None, last_checkpoint=None)
    record = supervisor.read_heartbeat(watch.path)
    assert (record.status, record.outer_step) == ('preparing:first-step', 5)
    assert watch.check(os.getpid()) is None
    now[0] += 7200.
    assert watch.check(os.getpid()) is None
    beat(model_elapsed_seconds=360., outer_step=6, last_durable_wrfout=None, last_checkpoint=None)
    assert supervisor.read_heartbeat(watch.path).status == 'integrating'
    assert watch.check(os.getpid()) is None
    # No step has been timed yet: a slow parent step (a big tree, a two-card
    # seam, a late compile) is still preparation and has no deadline.
    now[0] += 7200.
    assert watch.check(os.getpid()) is None


def test_preparation_and_cold_step_have_no_default_deadline(tmp_path, monkeypatch):
    now = [0.]
    monkeypatch.setattr(fs.time, 'monotonic', lambda: now[0])
    monkeypatch.setattr(clocks, 'WATCH_GAP_SECONDS', float('inf'))     # one look stands for many here
    watch = _watch(tmp_path)
    assert watch.check(os.getpid()) is None
    now[0] = 7200.
    assert watch.check(os.getpid()) is None
    beat = fs.ForecastHeartbeat(watch.path, run_id=watch.run_id,
                                config_sha256=watch.digest, started_at_utc=watch.started_at)
    beat(model_elapsed_seconds=0., outer_step=0, last_durable_wrfout=None, last_checkpoint=None)
    assert supervisor.read_heartbeat(watch.path).status == 'preparing:first-step'
    assert watch.check(os.getpid()) is None
    now[0] += 7200.
    assert watch.check(os.getpid()) is None
    beat(model_elapsed_seconds=60., outer_step=1, last_durable_wrfout=None, last_checkpoint=None)
    assert watch.check(os.getpid()) is None
    now[0] += 121.
    assert watch.check(os.getpid()) is None
    # Once steps are timed, a long silence is a hang: max(10 x p99, 900 s).
    for seconds in (100., 110., 120.):
        watch.history.add(seconds)
    assert watch.history.integration_hang_seconds == 1200.
    now[0] += 1200.
    assert 'integrating' in watch.check(os.getpid())


def test_step_history_excludes_preparation(tmp_path, monkeypatch):
    now = [0.]
    monkeypatch.setattr(fs.time, 'monotonic', lambda: now[0])
    watch = _watch(tmp_path)
    beat = supervisor.RuntimeHeartbeat(watch.path, run_id=watch.run_id,
                                      config_sha256=watch.digest, started_at_utc=watch.started_at)
    beat.starting()
    first = supervisor.read_heartbeat(watch.path)
    first = dataclasses.replace(first, updated_at_utc='2026-09-28T00:00:00+00:00')
    supervisor.write_heartbeat(watch.path, first)
    assert watch.check(os.getpid()) is None
    second = dataclasses.replace(first, status='integrating', outer_step=1,
                                 model_elapsed_seconds=60., updated_at_utc='2026-09-28T00:10:00+00:00')
    supervisor.write_heartbeat(watch.path, second)
    now[0] += 60.
    assert watch.check(os.getpid()) is None
    assert watch.history.p99 == 0
    now[0] += 2.
    supervisor.write_heartbeat(watch.path, dataclasses.replace(second, outer_step=2,
        model_elapsed_seconds=120., updated_at_utc='2026-09-28T00:10:02+00:00'))
    assert watch.check(os.getpid()) is None
    assert watch.history.p99 == 2


def test_preprocessing_package_excludes_forecast_supervisor():
    from tools.build_rw_wps_release import _TOP_LEVEL_EXCLUDES
    assert 'forecast_supervisor.py' in _TOP_LEVEL_EXCLUDES


def test_halted_landing_queue_sweeps_leftover_live_scratch(tmp_path):
    from gpuwm.live_products import LandingRenders
    scratch = tmp_path / 'png/.live-products-scratch'
    scratch.mkdir(parents=True)
    (scratch / 'partial.png').write_bytes(b'fixture')
    retained = tmp_path / 'png/existing.png'
    retained.write_bytes(b'existing content')
    renders = LandingRenders({'run': tmp_path, 'render': tmp_path / 'png'},
        report=lambda *a: None, report_live=lambda *a: None, warn=lambda *a, **k: None)
    assert renders.halt()['ended']
    assert not scratch.exists()
    assert retained.read_bytes() == b'existing content'


@pytest.mark.parametrize('marker,route', [
    ('evidence/progress.json', 'prepared domain-tree forecast'),
    ('progress.json', 'prepared single-domain forecast')])
def test_prepared_progress_identifies_stopped_route(tmp_path, marker, route):
    from gpuwm import report_bundle
    path = tmp_path / marker
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{"status":"RUNNING"}')
    (tmp_path / 'run-progress.json').write_text('{"status":"failed"}')
    report = report_bundle.build_report(tmp_path, environ={})
    assert report.manifest['route_detected'] == route


# --- a failed tool's own message -------------------------------------------
# A tool that starts another one ended in CalledProcessError: a command and
# an exit code, after the reason, so `gpuwm go`'s last lines never held it.

REASON = "ValueError: the tool's own reason"


def _script(path, body):
    import textwrap

    path.write_text(textwrap.dedent(body), encoding="utf-8")
    return path


@pytest.fixture
def tool(tmp_path):
    return _script(tmp_path / "tool.py", """
        def main():
            raise ValueError("the tool's own reason")
        main()
        """)


def test_the_hrrr_preparer_ends_on_its_tools_reason(tool):
    from tools import prepare_hrrr_wrf as _tool_door

    with pytest.raises(RuntimeError) as stopped:
        _tool_door._run([sys.executable, str(tool)], dict(os.environ))
    assert str(stopped.value) == f"tool.py stopped (exit 1): {REASON}"


@pytest.mark.parametrize("label", [
    "authority", "fetch", "chem fetch", "manifest", "prepare", "hierarchy"])
def test_every_stage_go_starts_shows_the_failed_tools_reason(
        label, tool, tmp_path, capsys):
    from gpuwm import go_cli

    stage = _script(tmp_path / "stage.py", f"""
        import subprocess, sys
        subprocess.run([sys.executable, {str(tool)!r}, *["x" * 90] * 30], check=True)
        """)
    with pytest.raises(go_cli.GoStageFailed) as stopped:
        go_cli._run_stage(label, [sys.executable, str(stage)], explain=False)
    assert stopped.value.diagnostic == REASON
    printed = capsys.readouterr().out
    assert f"The tool that stopped said:\n    {REASON}\n" in printed


def test_only_a_launchers_exit_is_stepped_over():
    from gpuwm.prep_output import child_refusal, failure_summary

    launcher = ("Traceback (most recent call last):\n  File \"a\", line 1\n"
                "subprocess.CalledProcessError: Command '['t']' returned "
                "non-zero exit status 2.\n")
    own = "Traceback (most recent call last):\n  File \"b\", line 1\n" + REASON
    assert failure_summary("error: no such field\n" + launcher) == "error: no such field"
    assert failure_summary(own + "\n" + launcher + launcher) == REASON
    assert child_refusal(own) == ""
    assert "CalledProcessError" in failure_summary(launcher)
    # A launcher that kept its tool's text: the line before is its own.
    kept = failure_summary("warning: using the cached table\n" + launcher)
    assert kept.splitlines()[0] == "warning: using the cached table"
    assert "returned non-zero exit status 2." in kept.splitlines()[1]


def test_a_stages_reason_is_as_short_as_its_diagnostic(tmp_path, capsys):
    from gpuwm import go_cli

    stage = _script(tmp_path / "stage.py", 'raise ValueError("x" * 200000)')
    with pytest.raises(go_cli.GoStageFailed) as stopped:
        go_cli._run_stage("prepare", [sys.executable, str(stage)], explain=False)
    assert stopped.value.stage_reason.startswith("ValueError: xxx")
    assert len(stopped.value.stage_reason) <= go_cli._DIAGNOSTIC_LINE_CHARS


def test_a_failed_decoder_is_reported_with_its_reason_last():
    from tools import hrrr_pipeline

    text = hrrr_pipeline._render_failure("pipeline producer exited 1", {
        "output_tail": "reading\nerror: record 7 is cut short\n",
        "output_filesystem": {"measured_at": "/", "free_bytes": 1,
                              "total_bytes": 2}})
    assert text.splitlines()[-1].endswith("error: record 7 is cut short")
    panicked = hrrr_pipeline._render_failure("pipeline producer exited 101", {
        "output_tail": "record 7 is cut short\nnote: run with `RUST_BACKTRACE=1` "
                       "environment variable to display a backtrace\n"})
    assert panicked.splitlines()[-1].endswith("words: record 7 is cut short")


def test_a_captured_tools_reason_is_in_the_refusal(tmp_path, monkeypatch):
    """Both calls kept the tool's error text and raised only its exit code."""

    from gpuwm import bridges, fetch, hydrofabric

    # Python stands in for the tools: it runs the first file and cannot
    # open one named "prepare".
    monkeypatch.setattr(bridges, "find_bridge", lambda name: sys.executable)
    monkeypatch.setattr(hydrofabric, "_artifact", lambda *a: sys.executable)
    monkeypatch.chdir(tmp_path)
    archive = _script(tmp_path / "archive.grib2",
                      "raise SystemExit('message 3 is cut short')")
    with pytest.raises(RuntimeError, match="message 3 is cut short"):
        fetch._gfs_file_levels(archive, "gfs")
    with pytest.raises(ValueError, match="can't open file"):
        hydrofabric.prepare(tmp_path / "config.json")


# --- a tool whose text is captured ------------------------------------------
# subprocess.run(check=True) with the text captured raised a command and an
# exit code: what the tool said was held and never shown.

SAID = "record 7 is cut short"
TOOL_TEXT = ("warning: using the cached table\n"
             f"\x1b[31merror: {SAID}\x1b[0m\n"
             "usage: tool FILE\n" + "       tool --other FILE\n" * 40)


@pytest.mark.parametrize("said,reason", [
    (TOOL_TEXT, f"error: {SAID}"),
    (TOOL_TEXT.encode(), f"error: {SAID}"),
    ("tool: wrote f000\ntool: no field TMP\nusage: tool FILE\n", "tool: no field TMP"),
    ("Error: no such cycle\ntool: warning: kept a.part\n",
     "Error: no such cycle tool: warning: kept a.part"),
    ("Error: cannot read a\n\nCaused by:\n    0: no such file\n",
     "Error: cannot read a Caused by: 0: no such file"),
    ("thread 'main' panicked at src/main.rs:3:5:\nno levels\n"
     "note: run with `RUST_BACKTRACE=1` environment variable\n",
     "thread 'main' panicked at src/main.rs:3:5: no levels"),
    ("error: an old one\nTraceback (most recent call last):\n"
     "  File \"a\", line 1\nValueError: the last one\n", "ValueError: the last one"),
    ("two lines\nof its own\n", "two lines of its own"),
    ("", ""), (None, "")])
def test_a_tools_reason_is_the_line_that_says_it(said, reason):
    from gpuwm.prep_output import tool_reason

    assert tool_reason(said, "tool") == reason


def test_a_failed_tool_says_why(tmp_path):
    import pickle

    from gpuwm.prep_output import run_tool

    tool = _script(tmp_path / "tool.py", """
        import sys
        print("rows")
        sys.stderr.write(sys.argv[1])
        raise SystemExit(int(sys.argv[2]))
        """)
    name = Path(sys.executable).name.removesuffix(".exe")

    def message(said, about=None, code="3"):
        with pytest.raises(RuntimeError) as stopped:
            run_tool([sys.executable, str(tool), said, code], about=about, text=True)
        assert isinstance(stopped.value, subprocess.CalledProcessError)
        assert stopped.value.returncode == int(code)
        assert str(pickle.loads(pickle.dumps(stopped.value))) == str(stopped.value)
        return str(stopped.value).replace(".exe", "", 1)

    assert run_tool([sys.executable, str(tool), "", "0"], text=True).stdout == "rows\n"
    assert message("error: no levels", "a.grib2") == (
        f"{name} stopped on a.grib2 (exit 3): error: no levels")
    assert message("") == f"{name} stopped (exit 3): it gave no reason"
    assert message("warning: old table") == (
        f"{name} stopped (exit 3): it gave no reason; its last words: warning: old table")
    assert len(message("error: " + "x" * 5000)) < 1100


def _attach_observations(tmp_path, monkeypatch):
    from datetime import datetime

    import numpy as np

    from gpuwm import bridges
    from gpuwm.fddaobs import config, forecast

    # The tool runs before anything opens the card.
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(ndarray=()))
    monkeypatch.setattr(bridges, "find_artifact", lambda *a, **k: "tool")
    monkeypatch.setattr(config, "validate", lambda cfg: None)
    (tmp_path / "obs").write_text("x")
    names = ("map_proj obs_truelat1 obs_truelat2 obs_stand_lon dx dy max_obs fdda_start "
             "fdda_end obs_twindo dt obs_ionf obs_parent_grid_ratio obs_levelidn").split()
    cfg = SimpleNamespace(**dict.fromkeys(names, 1), obs_nudge_opt=1, use_adaptive_time_step=False,
                          obs_inputfile=str(tmp_path / "obs"), obs_domain_id=1, nx=4, ny=4)
    field = np.zeros((4, 4), np.float32)
    forecast.attach(SimpleNamespace(p=np.zeros((2, 4, 4)), elapsed_seconds=0.0), cfg, None,
                    start_time=datetime(2026, 1, 1), latitude=field, longitude=field)


def _record(tmp_path, monkeypatch):
    from gpuwm import bridges, runtime_surface_fetch

    reader = tmp_path / "grib2_inventory"
    reader.write_bytes(runtime_surface_fetch.EXTRACT_ABI)
    monkeypatch.setattr(bridges, "find_bridge", lambda name: reader)
    runtime_surface_fetch.extract_runtime_record(
        tmp_path / "a.grib2", tmp_path / "out", (("parameter", 4),))


def _lower_boundary(tmp_path, monkeypatch):
    from gpuwm import netcdf_bridge, surface_analysis

    monkeypatch.setattr(netcdf_bridge, "resolve_netcdf_bin", lambda: "rw_netcdf")
    surface_analysis.produce_wrflowinp([tmp_path / "met_em"], tmp_path / "wrflowinp_d01")


def _surface(tmp_path, monkeypatch):
    from gpuwm import netcdf_bridge, surface_analysis

    monkeypatch.setattr(netcdf_bridge, "resolve_netcdf_bin", lambda: "rw_netcdf")
    surface_analysis.prepare_analysis(tmp_path / "grid", [], tmp_path / "out")


def _noahowp(tmp_path, monkeypatch):
    from gpuwm.hydro.noahowp import initial

    monkeypatch.setattr(initial, "_artifact", lambda *a: "arwen-noahowp-init")
    initial.prepare_initial(tmp_path / "request.json", tmp_path / "out")


def _ozone(tmp_path, monkeypatch):
    from gpuwm import gfs_v17_start

    try:
        gfs_v17_start.decode_ozone(tmp_path / "pgrb", tmp_path / "work", "met_intermediate",
                                   "2026-01-01_00:00:00")
    finally:
        assert not list((tmp_path / "work").iterdir())


def _observation_count(tmp_path, monkeypatch):
    from gpuwm.fddaobs import inventory

    inventory._count(((str(tmp_path / "obs"), 1, 1),), "rw_fddaobs")


def _solar(tmp_path, monkeypatch):
    from gpuwm import solar

    solar._catalog("rw_wrfbatch")


def _composition(tmp_path, monkeypatch):
    from gpuwm import composition_source, netcdf_bridge

    monkeypatch.setattr(netcdf_bridge, "find_netcdf_bin", lambda: "rw_netcdf")
    composition_source._decoder()


def _compose(tmp_path, monkeypatch):
    from gpuwm import compose_source, netcdf_bridge

    monkeypatch.setattr(netcdf_bridge, "find_netcdf_bin", lambda: "rw_netcdf")
    compose_source.main(SimpleNamespace(jobs=1))


def _storm(tmp_path, monkeypatch):
    from gpuwm import netcdf_bridge, storm_diagnostics

    monkeypatch.setattr(netcdf_bridge, "find_netcdf_bin", lambda: "rw_netcdf")
    storm_diagnostics.main(SimpleNamespace(jobs=1))


def _rocm(tmp_path, monkeypatch):
    from gpuwm import gpu_smi

    gpu_smi.inventory()


def _hipcc(tmp_path, monkeypatch):
    from gpuwm import hip_backend

    hip_backend.toolchain_identity(str(tmp_path / "hipcc"))


def _checkpoint(tmp_path, monkeypatch):
    import numpy as np

    from gpuwm.io import restart

    monkeypatch.setenv("GPUWM_RESTART_ZIP_TOOL", "zipper")
    try:
        restart._publish_restart_payload(tmp_path / "gpuwmrst.npz", {"a": np.zeros(3)})
    finally:
        assert not list(tmp_path.iterdir())


INVENTORY = "index\tparameter\n7\t4\n"


@pytest.mark.parametrize("call,answers", [
    (_record, []), (_record, [INVENTORY]), (_lower_boundary, []),
    (_lower_boundary, ["wrflowinp_v1"]), (_noahowp, []), (_ozone, []),
    (_attach_observations, []), (_surface, []), (_observation_count, []), (_solar, []),
    (_composition, []), (_compose, []), (_storm, []), (_rocm, []), (_hipcc, []),
    (_checkpoint, [])])
def test_a_calls_tool_says_why_it_stopped(call, answers, tmp_path, monkeypatch):
    """``answers``: what the tool says in the calls that go well before."""

    left = list(answers)

    def run(command, **options):
        if left:
            return subprocess.CompletedProcess(command, 0, left.pop(0), "")
        raise subprocess.CalledProcessError(2, command, "", TOOL_TEXT)

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(Exception) as stopped:
        call(tmp_path, monkeypatch)
    assert str(stopped.value).endswith(f"(exit 2): error: {SAID}")
    assert not left


def _radar(monkeypatch):
    from gpuwm import rustwx

    monkeypatch.setattr(rustwx, "simulated_radar_binary", lambda: Path("rw_simradar"))
    rustwx.require_simulated_radar_binary()


def _radar_scene(monkeypatch):
    from gpuwm import rustwx

    monkeypatch.setattr(rustwx, "require_simulated_radar_binary", lambda: Path("rw_simradar"))
    rustwx.canonical_radar_binary()


def _radar_display(monkeypatch):
    from gpuwm import awips_export, rustwx

    monkeypatch.setattr(rustwx, "require_simulated_radar_binary", lambda: Path("rw_simradar"))
    awips_export.require_binary()


def _reducer(monkeypatch):
    from gpuwm import rustwx

    monkeypatch.setattr(rustwx, "find_ensemble_product_renderer", lambda path: Path("rw_ensbatch"))
    rustwx.require_ensemble_diagnostic_reducer()


def _ensemble_scorer(monkeypatch):
    from gpuwm.verify.ensemble import native

    native._checked.__wrapped__("rw_verify")


@pytest.mark.parametrize("probe,tool", [
    (_radar, "rw_simradar"), (_radar_scene, "rw_simradar"), (_radar_display, "rw_simradar"),
    (_reducer, "rw_ensbatch"), (_ensemble_scorer, "rw_verify")])
def test_a_tool_that_cannot_start_is_not_only_called_old(probe, tool, monkeypatch):
    said = "libm.so.6: version `GLIBC_2.38' not found"
    monkeypatch.setattr(subprocess, "run", lambda command, **options:
                        subprocess.CompletedProcess(command, 1, "", f"{tool}: {said}\n"))
    with pytest.raises(RuntimeError) as refused:
        probe(monkeypatch)
    assert f" {tool} stopped (exit 1): {tool}: {said}. " in f"{refused.value} "


@pytest.mark.skipif(os.name == "nt", reason="rocm-smi stands in as a shell script")
def test_the_card_adapter_started_by_its_path_says_why(tmp_path):
    from gpuwm import gpu_smi

    smi = tmp_path / "rocm-smi"
    smi.write_text(f"#!/bin/sh\necho 'ERROR: {SAID}' >&2\nexit 2\n")
    smi.chmod(0o755)
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    done = subprocess.run(
        [sys.executable, gpu_smi.__file__, "--query-gpu=index"], cwd=tmp_path, text=True,
        env={**env, "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}"}, capture_output=True)
    assert done.returncode == 2
    assert done.stderr == ("ROCm telemetry unavailable: rocm-smi stopped (exit 2): "
                           f"ERROR: {SAID}\n")


#: Not a user's commands: the harnesses that rebuild and pin reference
#: data, and the release and test machinery, whose files are pinned too.
_NOT_COMMANDS = re.compile(r"_oracle/|_reference/|tools/(?:ad|battery|bench|release|deng_wrf471)/"
                           r"|/(?:vendor|target|tests|golden)/|^gpuwm/ad/|/test_[^/]*$")


def test_no_command_holds_a_tools_text_and_drops_it():
    """``check=True`` on captured text: use ``prep_output.run_tool``.

    Allowed where the failure itself is handled in the same function.  In a
    script under ``tools/``, ``stdout=PIPE`` leaves the text on the terminal.
    """

    import ast

    root = Path(__file__).resolve().parents[1]
    if not (root / "tools/battery").is_dir():
        pytest.skip("needs the source tree")

    def literal(call, name):
        return next((ast.unparse(k.value) for k in call.keywords if k.arg == name), "")

    dropped = []
    for path in sorted(p for top in ("gpuwm", "tools", "tilestream")
                       for p in (root / top).rglob("*.py")):
        name = path.relative_to(root).as_posix()
        if _NOT_COMMANDS.search(name):
            continue
        source = path.read_text(encoding="utf-8")
        if "check=True" not in source:
            continue
        handled, calls = set(), []
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Try):
                caught = " ".join("" if h.type is None else ast.unparse(h.type)
                                  for h in node.handlers)
                if re.search(r"CalledProcessError|SubprocessError|\bException\b", caught):
                    handled |= {id(inner) for part in node.body for inner in ast.walk(part)}
            elif (isinstance(node, ast.Call) and ast.unparse(node.func).endswith("subprocess.run")
                    and literal(node, "check") == "True"
                    and (literal(node, "capture_output") == "True"
                         or "PIPE" in literal(node, "stderr"))):
                calls.append(node)
        dropped += [name for call in calls if id(call) not in handled]
    # Lookups in git: every caller takes the failure as an answer.
    assert dropped == [
        "gpuwm/gfs_direct.py", "tools/git_hooks/pre_commit_line_endings.py",
        "tools/registry_physics_history.py"]

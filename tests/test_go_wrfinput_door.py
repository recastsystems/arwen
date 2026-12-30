"""Stock WRF go routing preserves clocks, checkpoints and ensemble admission.

The door these pin is ``gpuwm go --wrfinput DIR`` (gpuwm.wrfinput_go.launch,
where go_cli's ``_go_wrfinput_main`` moved): what a user types reaches the
WRF-input runner unchanged, a one-trajectory directory cannot be fanned out
to members, and a native-input directory and a CONFIG cannot both own the
domains.
"""
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import requires_netcdf_bridge
from gpuwm.go_cli import GoRefusal


def _go(*argv):
    """The arguments ``gpuwm go`` parses for ``argv``: the real front door."""
    from gpuwm.cli import build_parser

    return build_parser(go_only=True).parse_args(["go", *argv])


_RUN = ("--wrfinput", "native", "--outdir", "result", "--run-stamp", "off",
        "--run-seconds", "10800", "--restart", "resume.nc", "--benchmark",
        "--allow-shared-gpu", "--products", "none",
        "--checkpoint-at", "2024-05-25_19:00:00")


@pytest.fixture
def runner(monkeypatch):
    """Stand in for the input read and the forecast; record what it gets."""
    import gpuwm.wrfinput_forecast as worker
    from gpuwm import wrfinput_go

    received = {}

    def run(source, out, **kw):
        received.update(source=source, out=out, **kw)
        return 0

    monkeypatch.setattr(worker, "run_wrf_forecast", run)
    monkeypatch.setattr(wrfinput_go, "_resolve_inputs", lambda directory, args:
                        SimpleNamespace(experiment=SimpleNamespace(start_time=None)))
    return received


def test_stock_go_preserves_run_arguments(runner):
    from gpuwm.wrfinput_go import launch

    args = _go(*_RUN)
    assert launch(args) == 0
    assert runner == dict(
        source=Path("native"), out=Path("result"), run_seconds=10800.0,
        restart=Path("resume.nc"), benchmark=True, allow_shared_gpu=True,
        exclusive_gpu=True, render_products="none",
        checkpoint_at="2024-05-25_19:00:00")


def test_native_one_trajectory_cannot_duplicate_ensemble_members(runner):
    from gpuwm.wrfinput_go import launch

    with pytest.raises(ValueError, match="members|member"):
        launch(_go(*_RUN, "--members", "2"))
    assert runner == {}


def test_native_restart_is_forwarded(runner):
    from gpuwm.wrfinput_go import launch

    launch(_go(*_RUN, "--restart-from", "wrfrst_d01"))
    assert runner["restart_from"] == Path("wrfrst_d01")


def test_native_and_config_domain_owners_cannot_mix(runner):
    from gpuwm.wrfinput_go import launch

    args = _go(*_RUN)
    args.config = Path("other.toml")
    with pytest.raises(GoRefusal, match="CONFIG"):
        launch(args)
    assert runner == {}


# ---- an input file whose copy stopped half way --------------------------------

def _half_a_netcdf_file(path):
    import numpy as np
    netCDF4 = pytest.importorskip("netCDF4")

    with netCDF4.Dataset(path, "w", format="NETCDF3_64BIT_OFFSET") as dataset:
        dataset.createDimension("west_east", 4000)
        for name in ("T", "QVAPOR"):
            dataset.createVariable(name, "f4", ("west_east",))[:] = np.ones(4000, "f4")
    whole = path.read_bytes()
    path.write_bytes(whole[:len(whole) // 2])


@requires_netcdf_bridge
def test_a_half_copied_wrfinput_is_one_sentence(tmp_path, capsys):
    from gpuwm.cli import main

    (tmp_path / "namelist.input").write_text("&domains\n/\n", encoding="utf-8")
    (tmp_path / "wrfbdy_d01").write_bytes(b"")
    _half_a_netcdf_file(tmp_path / "wrfinput_d01")
    assert main(["go", str(tmp_path), "--dry-run"]) == 2
    said = capsys.readouterr().err
    assert f"{tmp_path / 'wrfinput_d01'} cannot be read: " in said
    assert "copy it again" in said and "Traceback" not in said


@requires_netcdf_bridge
@pytest.mark.parametrize("module, door, folder", [
    ("gpuwm.wrfinput_forecast", "run_wrf_forecast", "--wrfinput"),
    ("gpuwm.metem_forecast", "run_metem_forecast", "--met-em")])
def test_a_file_the_worker_finds_broken_is_one_sentence(
        tmp_path, monkeypatch, capsys, module, door, folder):
    """The later met_em files of a series are first opened by the worker."""
    import importlib

    from gpuwm import netcdf_bridge

    path = tmp_path / "met_em.d01.2026-03-02_15_00_00.nc"
    _half_a_netcdf_file(path)
    worker = importlib.import_module(module)
    monkeypatch.setattr(worker, door, lambda *_, **__: netcdf_bridge.open_dataset(path))
    assert worker.main([folder, str(tmp_path), "--outdir", str(tmp_path / "out"), "--_worker"]) == 2
    said = capsys.readouterr().err
    assert f"{path} cannot be read: " in said and "Traceback" not in said


# ---- a real.exe folder and a namelist that do not agree -----------------------

_DOOR = Path(__file__).parent / "fixtures" / "wrf461_door"


def _door_import(tmp_path, *, edit=lambda text: text, own_eta=True, theta=None, **release):
    """The door's import of the fixture folder with an edited namelist.input."""
    import re

    from gpuwm.wrfinput_door import _import_with_synthesized_wps

    text = (_DOOR / "namelist.input").read_text(encoding="utf-8")
    line = re.compile(r"(?m)^ eta_levels\s*=(.*)\n")
    eta = [float(value) for value in line.search(text)[1].rstrip(", ").split(",")]
    if not own_eta:  # as most namelists are: real.exe made the levels
        text = line.sub("", text)
    namelist = tmp_path / "namelist.input"
    namelist.write_text(edit(text), encoding="utf-8")
    wps = (_DOOR / "namelist.wps").read_text(encoding="utf-8").replace(
        " max_dom = 1,", " max_dom = 1,\n start_date = '2024-05-21_18:00:00',")
    return namelist, lambda: _import_with_synthesized_wps(
        wps, namelist, inherited_eta=eta, rrtmg_variant=None, wrf_boundary_use_theta_m=theta, **release)


def _refused(run):
    with pytest.raises(ValueError) as refused:
        run()
    return str(refused.value)


def test_a_scheme_version_the_namelist_names_wins_over_the_files_release(tmp_path):
    import tomllib
    _, run = _door_import(tmp_path, wrf_version="4.6.1", edit=lambda text: re.sub(
        r"(?im)^\s*&physics\b", lambda found: found[0] + "\n shinhong_version = 'wrf_480',", text, count=1))
    shared = tomllib.loads(run()[0])["shared"]
    assert shared["shinhong_version"] == "wrf_480" and shared["ysu_version"] == "wrf_461"


@pytest.mark.parametrize("own_eta", [True, False])
@pytest.mark.parametrize("old, new, said", [
    ("= 18,", "= 19,", "start_date = ['2024-05-21T18:00:00']"),
    ("= 402,", "= 502,", "e_we = 402"),
    ("= 3000.0,", "= 4000.0,", "say 3000.0/3000.0")])
def test_a_layout_refusal_names_the_users_files_not_temporary_ones(tmp_path, own_eta, old, new, said):
    namelist, run = _door_import(tmp_path, own_eta=own_eta,
                                 edit=lambda text: text.replace(old, new, 1))
    message = _refused(run)
    assert "gpuwm-wrfinput-" not in message and "namelist.wps" not in message
    assert "the wrfinput files" in message and str(namelist) in message and said in message
    assert "make the files again" in message


def test_the_trajectory_points_beside_the_namelist_are_read(tmp_path):
    from test_trajectories import POINTS
    from gpuwm.core.trajectory_contract import parse_points
    import tomllib

    _, run = _door_import(tmp_path, own_eta=False, edit=lambda text: text.replace(
        "&physics", "&physics\n traj_opt = 1, dm_has_traj = .true.,", 1))
    (tmp_path / "wrfinput_traj_d01").write_text(POINTS, encoding="utf-8")
    config = tomllib.loads(run()[0])
    found = [table["trajectory_input"] for table in (config["shared"], *config["domain"])
             if "trajectory_input" in table]
    assert found and parse_points(found[0]) == parse_points(POINTS)


@pytest.mark.parametrize("line, now, theta", [
    (" use_theta_m = 1,", "use_theta_m = 1 differs", 0),
    ("", "use_theta_m = 1 (WRF 4's default, the key is not in the file) differs", 0),
    (" use_theta_m = 0,", "use_theta_m = 0 differs", 1)])
def test_a_use_theta_m_the_files_do_not_have_is_named_with_theirs(tmp_path, line, now, theta):
    import re

    namelist, run = _door_import(tmp_path, theta=theta, edit=lambda text: re.sub(
        r"(?m)^ use_theta_m.*$", line, text))
    message = _refused(run)
    assert f"{namelist}: &dynamics {now}" in message
    assert f"hold USE_THETA_M = {theta}. Set use_theta_m = {theta} in &dynamics" in message


def test_an_e_vert_the_files_do_not_have_is_named_with_theirs(tmp_path):
    import re

    namelist, run = _door_import(tmp_path, own_eta=False, edit=lambda text: re.sub(
        r"(?m)^ e_vert.*$", " e_vert = 45,", text))
    message = _refused(run)
    assert f"{namelist}: &domains e_vert = 45, but the wrfinput files hold 51 levels" in message
    assert "Set e_vert = 51" in message


def _sst_run(tmp_path, control):
    namelist = tmp_path / "namelist.input"
    namelist.write_text(f"&time_control\n{control}/\n", encoding="utf-8")
    domains = tuple(SimpleNamespace(grid_id=gid, run=SimpleNamespace(sst_update=1)) for gid in (1, 2))
    return namelist, SimpleNamespace(domains=domains)


def test_a_missing_wrflowinp_is_found_with_the_folder(tmp_path):
    from gpuwm.wrfinput_door import surface_input_streams

    namelist, experiment = _sst_run(tmp_path, (
        " auxinput4_inname = 'wrflowinp_d<domain>',\n auxinput4_interval = 360, 180,\n"
        " io_form_auxinput4 = 2,\n"))
    (tmp_path / "wrflowinp_d01").write_bytes(b"")
    message = _refused(lambda: surface_input_streams(experiment, namelist))
    assert f"{namelist}: sst_update = 1 for d02 reads {tmp_path / 'wrflowinp_d02'}" in message
    (tmp_path / "wrflowinp_d02").write_bytes(b"")
    assert surface_input_streams(experiment, namelist) == (
        {1: (tmp_path / "wrflowinp_d01",), 2: (tmp_path / "wrflowinp_d02",)}, {1: 21600, 2: 10800})


@pytest.mark.parametrize("control, asked", [
    ("", "io_form_auxinput4 = 2 and auxinput4_interval"),
    (" io_form_auxinput4 = 2,\n", "needs auxinput4_interval")])
def test_an_sst_update_without_its_stream_keys_names_them(tmp_path, control, asked):
    from gpuwm.wrfinput_door import surface_input_streams

    namelist, experiment = _sst_run(tmp_path, control)
    for name in ("wrflowinp_d01", "wrflowinp_d02"):
        (tmp_path / name).write_bytes(b"")
    message = _refused(lambda: surface_input_streams(experiment, namelist))
    assert str(namelist) in message and asked in message


@pytest.mark.parametrize("control, seconds", [
    (" auxinput4_interval = 360, 180,\n auxinput4_interval_m = 360, 0,\n", {1: 21600, 2: 10800}),
    (" auxinput4_interval_h = 6,\n", {1: 21600, 2: 21600}),
    (" auxinput4_interval_d = 1,\n auxinput4_interval_s = 30,\n", {1: 86430, 2: 86430}),
    (" auxinput4_interval_y = 1,\n auxinput4_interval = 60,\n", None)])
def test_the_two_spellings_of_the_auxinput4_minutes_are_one_interval(tmp_path, control, seconds):
    """auxinput4_interval = 360 beside auxinput4_interval_m = 360 was read as
    720 minutes, so the last sea temperature stood twice as long as asked."""
    from gpuwm.wrfinput_door import surface_input_streams

    namelist, experiment = _sst_run(tmp_path, control + " io_form_auxinput4 = 2,\n")
    for name in ("wrflowinp_d01", "wrflowinp_d02"):
        (tmp_path / name).write_bytes(b"")
    if seconds is None:
        assert "needs auxinput4_interval" in _refused(lambda: surface_input_streams(experiment, namelist))
    else:
        assert surface_input_streams(experiment, namelist)[1] == seconds


def test_the_folder_check_asks_for_the_sst_stream():
    """The dry run and the forecast ask one function, so both give one answer."""
    import inspect

    from gpuwm import wrfinput_door, wrfinput_forecast

    for caller in (wrfinput_door.resolve_wrfinput_run, wrfinput_forecast.prepare_wrf_run):
        assert "surface_input_streams(" in inspect.getsource(caller)


def test_analysis_nudging_is_refused_unless_the_wrf_file_is_read(tmp_path):
    from dataclasses import replace

    from gpuwm.spectral_nudging import NudgingConfig, NudgingOptions
    from gpuwm.wrfinput_door import refuse_unread_analysis_nudging

    grid = NudgingConfig(enabled=True, mode="grid", convention="wrf")
    root = SimpleNamespace(grid_id=1)

    def check(controls):
        refuse_unread_analysis_nudging(
            SimpleNamespace(root=root, domains=(root,), nudging=NudgingOptions(((1, controls),))),
            tmp_path / "namelist.input", surface_beside=True)

    message = _refused(lambda: check(grid))
    assert f"{tmp_path / 'namelist.input'}: grid_fdda is on for d01" in message
    assert "does not read wrffdda_d01 for it" in message
    # Beside surface nudging the run reads wrffdda_d01 itself.
    check(replace(grid, grid_sfdda=1, sgfdda_interval_m=60., sgfdda_end_h=6., guv_sfc=3e-4,
                  gt_sfc=3e-4, gq_sfc=3e-4, rinblw=250., gfdda_interval_m=180.))

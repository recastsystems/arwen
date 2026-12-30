"""The go directory route retains native ownership and never drops flags."""
from pathlib import Path
from types import SimpleNamespace
import datetime
import sys

import pytest
from gpuwm.cli import build_parser
from gpuwm.go_cli import GoRefusal, go_main


def test_go_wrfinput_delegates_the_real_runner(monkeypatch):
    from gpuwm import wrfinput_forecast as runner, wrfinput_door
    calls = []
    monkeypatch.setattr(wrfinput_door, "resolve_wrfinput_run", lambda _: SimpleNamespace(
        experiment=SimpleNamespace(start_time=datetime.datetime(2023, 3, 31))))
    monkeypatch.setattr(runner, "run_wrf_forecast",
                        lambda *a, **kw: calls.append((a, kw)) or 0)
    args = build_parser(go_only=True).parse_args([
        "go", "--wrfinput", "native", "--outdir", "forecast",
        "--allow-shared-gpu", "--products", "none", "--run-stamp", "off"])
    args.interactive = True  # CLI dispatch annotates interactive terminals.
    assert go_main(args) == 0
    assert calls == [((Path("native"), Path("forecast")),
                     dict(restart=None, allow_shared_gpu=True, render_products="none",
                          exclusive_gpu=True, benchmark=False))]


def test_public_go_wrfinput_preserves_product_controls(monkeypatch, tmp_path):
    from gpuwm import cli, capabilities, provenance_gate
    seen = []
    monkeypatch.setattr(provenance_gate, "announce", lambda *args: None)
    monkeypatch.setattr(capabilities, "require_for_command", lambda *args: None)
    monkeypatch.setattr(cli, "_dispatch", lambda args: seen.append(args) or 0)
    assert cli.main(["go", "--wrfinput", str(tmp_path), "--products", "none",
                     "--no-verify-visuals", "--allow-shared-gpu"]) == 0
    args, = seen
    assert args.command == "go" and args.wrfinput == tmp_path
    assert args.render_products == "none" and args.verify_visuals is False
    assert args.allow_shared_gpu


@pytest.mark.parametrize('mode', ['flag', 'directory', 'namelist.input'])
def test_public_native_go_applies_explain_and_history_controls(mode, monkeypatch, tmp_path, capsys):
    import os
    from gpuwm import cli, capabilities, provenance_gate, wrfinput_door, wrfinput_forecast
    from gpuwm.explain import warn
    (tmp_path / 'namelist.input').write_text('&time_control /\n')
    (tmp_path / 'wrfinput_d01').write_bytes(b'')
    monkeypatch.setattr(provenance_gate, 'announce', lambda *args: None)
    monkeypatch.setattr(capabilities, 'require_for_command', lambda *args: None)
    monkeypatch.setattr(wrfinput_door, 'resolve_wrfinput_run', lambda _: SimpleNamespace(
        experiment=SimpleNamespace(start_time=datetime.datetime(2023, 3, 31))))
    monkeypatch.setenv('GPUWM_HISTORY_COMPRESSION', 'deflate')
    seen = []
    def run(*args, **kwargs):
        warn('control scope probe', 'explain scope reached native runner')
        seen.append(('explain scope reached native runner' in capsys.readouterr().err,
                     os.environ['GPUWM_HISTORY_COMPRESSION']))
        return 0
    monkeypatch.setattr(wrfinput_forecast, 'run_wrf_forecast', run)
    source = {'flag': ['--wrfinput', str(tmp_path)], 'directory': [str(tmp_path)],
              'namelist.input': [str(tmp_path / 'namelist.input')]}[mode]
    assert cli.main(['go', *source, '--run-stamp', 'off', '--no-verify-visuals',
                     '--products', 'none', '--explain', '--history-compression', 'none']) == 0
    assert seen == [(True, 'none')]


@pytest.mark.parametrize("words", [["."], ["--wrfinput", "."]], ids=["go .", "go --wrfinput ."])
def test_native_go_started_inside_the_wrf_folder_writes_beside_it(words, monkeypatch, tmp_path):
    """``gpuwm go .`` was refused ("PosixPath('.') has an empty name"); ``--wrfinput .`` wrote into ``./-go``."""
    from gpuwm import capabilities, cli, provenance_gate, wrfinput_door, wrfinput_forecast
    source = tmp_path / "em_real.case1"
    source.mkdir()
    (source / "namelist.input").write_text("&time_control /\n")
    (source / "wrfinput_d01").write_bytes(b"")
    monkeypatch.setattr(provenance_gate, "announce", lambda *args: None)
    monkeypatch.setattr(capabilities, "require_for_command", lambda *args: None)
    monkeypatch.setattr(wrfinput_door, "resolve_wrfinput_run", lambda _: SimpleNamespace(
        experiment=SimpleNamespace(start_time=datetime.datetime(2023, 3, 31))))
    roots = []
    monkeypatch.setattr(wrfinput_forecast, "run_wrf_forecast",
                        lambda directory, outdir, **kwargs: roots.append(Path(outdir).resolve().parent) or 0)
    monkeypatch.chdir(source)
    assert cli.main(["go", *words, "--products", "none"]) == 0
    assert roots == [tmp_path / "em_real.case1-go"]


@pytest.mark.parametrize("mode", ["--wrfinput", "directory", "namelist.input", "met_em"])
def test_native_go_without_outdir_writes_the_store_it_was_asked_for(mode, monkeypatch, tmp_path):
    """The store's watcher looked in another folder than the run's: the forecast finished and the command failed."""
    from gpuwm import (capabilities, cli, metem_forecast, output_formats, provenance_gate, wrfinput_door,
                       wrfinput_forecast)
    from gpuwm.io.wrfout import record_history_written
    source = tmp_path / "em_real.case1"
    source.mkdir()
    (source / "namelist.input").write_text("&time_control /\n")
    if mode != "met_em":
        (source / "wrfinput_d01").write_bytes(b"")
    monkeypatch.setattr(provenance_gate, "announce", lambda *args: None)
    monkeypatch.setattr(capabilities, "require_for_command", lambda *args: None)
    monkeypatch.setattr(wrfinput_door, "resolve_wrfinput_run", lambda _: SimpleNamespace(
        experiment=SimpleNamespace(start_time=datetime.datetime(2023, 3, 31))))
    monkeypatch.setattr(output_formats, "require_binary", lambda row: Path("rw_icechunk"))
    written, frames = [], []
    monkeypatch.setattr(output_formats.HistoryOutputs, "_invoke",
                        lambda self, row, binary, store, inputs, mode: written.extend(inputs))

    def run(directory, outdir, **kwargs):
        frame = Path(outdir) / "wrfout" / "wrfout_d01_2023-03-31_00_00_00"
        frame.parent.mkdir(parents=True)
        frame.write_bytes(b"history")
        record_history_written(frame)
        frames.append(frame)
        return 0
    monkeypatch.setattr(wrfinput_forecast, "run_wrf_forecast", run)
    monkeypatch.setattr(metem_forecast, "run_metem_forecast", run)
    words = {"--wrfinput": ["--wrfinput", str(source)], "directory": [str(source)], "met_em": [str(source)],
             "namelist.input": [str(source / "namelist.input")]}[mode]
    assert cli.main(["go", *words, "--output-format", "netcdf,icechunk", "--products", "none"]) == 0
    assert written and written == frames


@pytest.mark.parametrize("extra", [["--prepared-root", "wrong"],
                                  ["--cycle", "2000-01-24T12"],
                                  ["--prepare-only"], ["another.toml"]])
def test_go_wrfinput_never_silently_drops_an_input_control(extra):
    args = build_parser(go_only=True).parse_args(["go", "--wrfinput", "native", *extra])
    with pytest.raises(GoRefusal):
        go_main(args)
def arguments(directory, *flags):
    return build_parser(go_only=True).parse_args(["go", str(directory), *flags])


def test_native_route_preserves_restart_products_and_output_owner(tmp_path, monkeypatch):
    from gpuwm import wrfinput_forecast,wrfinput_door
    seen=[]
    monkeypatch.setattr(wrfinput_door,"resolve_wrfinput_run",lambda _:SimpleNamespace(
        experiment=SimpleNamespace(start_time=datetime.datetime(2023,3,31))))
    monkeypatch.setattr(wrfinput_forecast,"run_wrf_forecast",
                        lambda source,target,**kw: seen.append((source,target,kw)) or 7)
    args=arguments(tmp_path,"--outdir",str(tmp_path/"out"),"--no-supervise",
                   "--products","none","--restart","checkpoint","--run-stamp","off")
    # Dispatch adds this context field after argparse. It is not a CLI setting.
    args.interactive=False
    assert go_main(args)==7
    assert seen==[(tmp_path,tmp_path/"out",dict(restart=Path("checkpoint"),
                  render_products="none",exclusive_gpu=False,allow_shared_gpu=False,
                  benchmark=False))]


def test_a_wrf_folder_takes_tiles_off(tmp_path):
    """Red before: "WRF inputs do not consume --tiles", for the option that asks for what the run does anyway."""
    from gpuwm.wrfinput_go import _tiles, validate_controls
    args = arguments(tmp_path, "--tiles", "off")
    validate_controls(args)
    assert _tiles(args) == {}


@pytest.mark.parametrize("flags",[("--prepare-only",),("--cycle","latest")])
def test_native_route_refuses_settings_it_cannot_consume(tmp_path, monkeypatch, flags):
    from gpuwm import wrfinput_forecast
    monkeypatch.setattr(wrfinput_forecast,"run_wrf_forecast",lambda *a,**kw:pytest.fail("must refuse before launch"))
    with pytest.raises(GoRefusal,match="would ignore the requested setting"):
        go_main(arguments(tmp_path,*flags))


@pytest.mark.parametrize("flags",[("--units","us"),("--scale","temperature_2m=-30:40"),
                                 ("--child-strip","2,2,30,30,3","--strip-child-dt","4/3")])
@pytest.mark.parametrize("metem",[False,True])
def test_native_route_takes_what_the_command_line_has_applied(tmp_path, flags, metem):
    """Map units, colour scales and strips are set for every door before dispatch; go DIR refused them as ignored."""
    from gpuwm.wrfinput_go import validate_controls
    validate_controls(arguments(tmp_path,*flags),metem=metem)


def test_config_route_does_not_accept_native_only_worker_control(tmp_path):
    config=tmp_path/"run.toml"
    config.write_text("")
    with pytest.raises(GoRefusal,match="configuration launches retain"):
        go_main(arguments(config,"--no-supervise"))


def test_metem_go_keeps_duration_members_and_shared_supervision(tmp_path, monkeypatch):
    from gpuwm import cli
    (tmp_path / "namelist.input").write_text("&time_control /\n")
    calls = []
    monkeypatch.setattr(cli, "main", lambda argv: calls.append(argv) or 0)
    assert go_main(arguments(tmp_path, "--run-seconds", "120", "--members", "2",
                             "--keep-member-files", "--allow-shared-gpu")) == 0
    forwarded = cli.build_parser().parse_args(calls[0])
    assert forwarded.met_em == tmp_path
    assert forwarded.run_seconds == 120
    assert forwarded.members == 2 and forwarded.keep_member_files
    assert forwarded.allow_shared_gpu and not forwarded.no_supervise


@pytest.mark.parametrize("metem", [False, True])
@pytest.mark.parametrize("flags", [("--units", "metric"), ("--scale", "2m_temperature=25:55"),
                                   ("--strip-point", "40,-95,60,60,3", "--strip-child-dt", "4")])
def test_go_takes_the_process_wide_options_of_run_on_a_wrf_folder(tmp_path, flags, metem):
    """They were refused as ignored, though the command line installs them before this door is reached."""
    from gpuwm.wrfinput_go import validate_controls
    validate_controls(arguments(tmp_path, *flags), metem=metem)


@pytest.mark.skipif(sys.platform == "win32", reason="no such file name there")
def test_a_folder_of_met_em_files_names_the_commands_that_run_it(tmp_path):
    """`gpuwm run FOLDER` said "not a complete real.exe handoff" and nothing of what runs these files."""
    from gpuwm.wrfinput_door import discover_run_directory
    folder = tmp_path / "met run"
    folder.mkdir()
    (folder / "namelist.input").write_text("&time_control /\n")
    with pytest.raises(ValueError) as refused:
        discover_run_directory(folder)
    assert "metgrid.exe" not in str(refused.value)
    (folder / "met_em.d01.2024-05-21_18:00:00.nc").write_bytes(b"CDF")
    with pytest.raises(ValueError) as refused:
        discover_run_directory(folder)
    assert f"gpuwm go '{folder}'" in str(refused.value)
    assert f"gpuwm run --met-em '{folder}'" in str(refused.value)


@pytest.mark.parametrize("card", [("--card", "16gb"), ("--vram-gib", "16")])
def test_go_takes_the_declared_card_on_a_wrf_folder_run_in_tiles(tmp_path, card):
    """The tiles are cut to it, as for gpuwm run --wrfinput; a run without tiles would drop it."""
    from gpuwm.wrfinput_go import validate_controls
    validate_controls(arguments(tmp_path, "--tiles", "auto", *card))
    with pytest.raises(GoRefusal, match="would ignore the requested setting"):
        validate_controls(arguments(tmp_path, *card))
    with pytest.raises(GoRefusal, match="would ignore the requested setting"):
        validate_controls(arguments(tmp_path, *card), metem=True)


@pytest.mark.parametrize("off", [True, False])
def test_metem_go_told_to_write_no_child_strip_writes_none(tmp_path, monkeypatch, off):
    """`gpuwm go METEM_DIR --child-strip off` still wrote a strip for every direct nest."""
    import os
    from gpuwm import cli, parent_strip as ps
    (tmp_path / "namelist.input").write_text(
        "&time_control\n start_year=2023,2023, start_month=3,3, start_day=31,31, start_hour=19,21,\n/\n"
        "&domains\n max_dom=2, parent_id=0,1, e_we=113,241, e_sn=113,241, i_parent_start=1,25,"
        " j_parent_start=1,25, parent_grid_ratio=1,3,\n/\n")
    monkeypatch.delenv(ps._ENV, raising=False)
    declared = []

    def run(argv):
        with ps.strip_scope(cli.build_parser().parse_args(argv)):
            declared.append(ps._ENV in os.environ)
        return 0

    monkeypatch.setattr(cli, "main", run)
    asked = arguments(tmp_path, *(("--child-strip", "off") if off else ()))
    with ps.strip_scope(asked):
        assert go_main(asked) == 0
    assert declared == [not off]


@pytest.mark.parametrize("named", ["folder", "namelist"])
@pytest.mark.parametrize("flags,key,value", [
    (("--strip-steps", "4"), "steps", 4), (("--strip-child-dt", "4/3"), "child_dt", "4/3")])
def test_metem_go_paces_the_strips_of_its_nests(tmp_path, monkeypatch, flags, key, value, named):
    """`gpuwm go METEM_DIR --strip-steps 4` was refused ("declare --child-strip"), though
    `gpuwm run --met-em METEM_DIR --strip-steps 4` takes the namelist's direct nests."""
    import json
    import os
    from gpuwm import cli, parent_strip as ps
    (tmp_path / "namelist.input").write_text(
        "&time_control\n start_year=2023,2023, start_month=3,3, start_day=31,31, start_hour=19,21,\n/\n"
        "&domains\n max_dom=2, parent_id=0,1, e_we=113,241, e_sn=113,241, i_parent_start=1,25,"
        " j_parent_start=1,25, parent_grid_ratio=1,3,\n/\n")
    monkeypatch.delenv(ps._ENV, raising=False)
    declared = []

    def run(argv):
        with ps.strip_scope(cli.build_parser().parse_args(argv)):
            declared.append(json.loads(os.environ[ps._ENV]))
        return 0

    monkeypatch.setattr(cli, "main", run)
    asked = arguments(tmp_path if named == "folder" else tmp_path / "namelist.input", *flags)
    with ps.strip_scope(asked):
        assert go_main(asked) == 0
    with ps.strip_scope(cli.build_parser().parse_args(
            ["run", "--met-em", str(tmp_path), "--outdir", str(tmp_path / "out"), *flags])):
        by_run = json.loads(os.environ[ps._ENV])
    assert declared == [by_run]
    assert by_run[key] == value and by_run["boxes"] == [[[25, 25, 240, 240, 3], 7200]]


@pytest.mark.parametrize("flags", [("--benchmark",), ("--dry-run",),
                                 ("--run-stamp", "off")])
def test_metem_go_refuses_controls_absent_from_its_runner(tmp_path, flags):
    (tmp_path / "namelist.input").write_text("&time_control /\n")
    with pytest.raises(GoRefusal, match="would ignore the requested setting"):
        go_main(arguments(tmp_path, *flags))


"""Native WRF go selection reaches the real runner and consumes its controls."""
from pathlib import Path
from unittest.mock import patch
import pytest
from gpuwm import cli
from gpuwm.go_cli import GoRefusal, go_main
from gpuwm.wrfinput_go import run_wrf_go, refuse_unrouted_go_controls


def args(*tail):
    return cli.build_parser(go_only=True).parse_args(['go', *tail])


def test_public_go_dispatches_native_inputs_and_checkpoint_controls(monkeypatch, tmp_path):
    monkeypatch.setattr('gpuwm.capabilities.require_for_command', lambda command: None)
    inputs = tmp_path / 'inputs'
    output = tmp_path / 'output'
    monkeypatch.setattr('gpuwm.wrfinput_door.resolve_wrfinput_run', lambda _: SimpleNamespace(
        experiment=SimpleNamespace(start_time=datetime.datetime(2023, 3, 31))))
    with patch('gpuwm.wrfinput_forecast.run_wrf_forecast', return_value=0) as run:
        result = cli.main(['go', '--wrfinput', str(inputs), '--outdir', str(output),
                           '--run-stamp', 'off', '--allow-shared-gpu', '--benchmark',
                           '--run-seconds', '10800', '--checkpoint-at', 'end',
                           '--restart', str(tmp_path / 'gpuwmrst')])
    assert result == 0
    positional, controls = run.call_args
    assert positional == (inputs, output)
    assert controls['run_seconds'] == 10800
    assert controls['checkpoint_at'] == 'end'
    assert controls['restart'] == tmp_path / 'gpuwmrst'
    assert controls['benchmark'] is True and controls['allow_shared_gpu'] is True
    assert not output.exists()  # the real runner owns output admission


@pytest.mark.parametrize('tail, name', [
    (['forecast.toml'], 'exactly one'),
    (['--prepared-root', '/bundle'], '--prepared-root'),
    (['--source', 'gfs'], '--source'),
    (['--devices', '2'], '--devices'),
    (['--prepare-only'], '--prepare-only'),
    (['--cyclone-products', '/request.json'], '--cyclone-products'),
])
def test_native_input_route_refuses_unused_controls_before_loading_inputs(tail, name):
    with pytest.raises(GoRefusal, match=name):
        go_main(args('--wrfinput', '/absent-inputs', *tail))


def test_config_route_refuses_a_native_only_control():
    with pytest.raises(ValueError, match='--benchmark.*would not consume'):
        refuse_unrouted_go_controls(args('forecast.toml', '--benchmark'))


def test_native_dry_run_checks_window_without_claiming_output(tmp_path):
    namespace = args('--wrfinput', '/inputs', '--outdir', str(tmp_path/'out'), '--dry-run', '--run-seconds', '10800')
    with patch('gpuwm.wrfinput_door.resolve_wrfinput_run', return_value=SimpleNamespace(
            experiment=SimpleNamespace(start_time=datetime.datetime(2023, 3, 31)),
            grid_ids=[1], namelist_input=Path('/inputs/namelist.input'))) as resolve:
        with patch('gpuwm.wrfinput_forecast.wrfinput_window_seconds', return_value=10800):
            with patch('gpuwm.wrfinput_forecast.run_wrf_forecast') as run:
                assert run_wrf_go(namespace) == 0
    resolve.assert_called_once()
    run.assert_not_called()
    assert not (tmp_path/'out').exists()


"""The stock namelist go route uses the ordinary runtime and flag contracts."""
from types import SimpleNamespace
from pathlib import Path

import pytest
from gpuwm import wrfinput_go
from gpuwm.go_cli import GoRefusal


@pytest.mark.parametrize('key,flag', [('source', '--source'), ('config', 'CONFIG'),
                                    ('devices', '--devices'), ('render_section', '--section')])
def test_stock_route_names_unconsumed_flags(key, flag):
    args = build_parser(go_only=True).parse_args(['go', '--wrfinput', '.', '--run-stamp', 'off'])
    setattr(args, key, 'requested')
    with pytest.raises(GoRefusal, match=flag):
        wrfinput_go.launch(args)


def test_stock_route_keeps_one_input_ensemble_admission():
    args = build_parser(go_only=True).parse_args(['go', '--wrfinput', '.', '--members', '3'])
    with pytest.raises(ValueError, match='one trajectory'):
        wrfinput_go.launch(args)


def test_stock_route_forwards_checkpoint_restart_and_shared_card(monkeypatch, tmp_path):
    import gpuwm.wrfinput_door as door
    import gpuwm.wrfinput_forecast as runtime
    monkeypatch.setattr(door, 'resolve_wrfinput_run', lambda _: SimpleNamespace(
        experiment=SimpleNamespace(start_time=datetime.datetime(2023, 3, 31))))
    seen = {}
    def run(directory, outdir, **kwargs):
        seen.update(directory=directory, outdir=outdir, **kwargs)
        return 0
    monkeypatch.setattr(runtime, 'run_wrf_forecast', run)
    args = build_parser(go_only=True).parse_args([
        'go', '--wrfinput', str(tmp_path), '--outdir', str(tmp_path/'out'),
        '--products', 'none', '--restart', str(tmp_path/'checkpoint'),
        '--run-seconds', '120', '--checkpoint-at', '2024-05-25_20:00:00',
        '--allow-shared-gpu', '--no-verify-visuals', '--no-supervise', '--run-stamp', 'off'])
    assert wrfinput_go.launch(args) == 0
    assert seen['directory'] == tmp_path
    for name in ('restart', 'run_seconds', 'checkpoint_at', 'allow_shared_gpu'):
        assert seen[name] == getattr(args, name)
    assert seen['exclusive_gpu'] is False


def test_the_dry_run_refuses_a_start_file_the_forecast_refuses(monkeypatch):
    """THE BREAKAGE THIS PREVENTS: a wrfinput without QNCCN under WDM6 passed the dry run and stopped the forecast."""
    from types import SimpleNamespace as NS

    import pytest

    from gpuwm import netcdf_bridge
    from gpuwm.config import ConfigurationRefused, RunConfig
    from gpuwm.ingest.wrfinput import missing_required_wrfinput
    from gpuwm.wrfinput_forecast import refuse_incomplete_wrfinput

    cfg = RunConfig(nx=8, ny=8, nz=8, dx=3000.0, dy=3000.0, dt=10.0, run_seconds=60.0, ztop=15000.0, moist=True,
                    mp_physics=16)
    held = set(missing_required_wrfinput({}, cfg))
    assert {"QNCCN", "QNCLOUD"} <= held

    class File:
        def __init__(self, names):
            self.variables = dict.fromkeys(names)

        def ncattrs(self):
            return []

        def __enter__(self):
            return self

        def __exit__(self, *error):
            return None

    run = NS(wrfinput_paths={1: "wrfinput_d01"}, experiment=NS(domains=[NS(grid_id=1, run=cfg)]))
    monkeypatch.setattr(netcdf_bridge, "open_dataset", lambda path: File(held - {"QNCCN"}))
    with pytest.raises(ConfigurationRefused, match="QNCCN"):
        refuse_incomplete_wrfinput(run)
    monkeypatch.setattr(netcdf_bridge, "open_dataset", lambda path: File(held))
    refuse_incomplete_wrfinput(run)


def test_metem_go_hands_the_forecast_the_options_it_takes(tmp_path, monkeypatch):
    """`gpuwm go METEM_DIR --tiles on` was refused although `gpuwm run --met-em` runs in tiles."""
    from gpuwm import cli
    (tmp_path / "namelist.input").write_text("&time_control /\n")
    started = []
    monkeypatch.setattr(cli, "main", lambda argv: started.append(argv) or 0)
    asked = ("--tiles", "auto", "--tiles-vram-gib", "9.5", "--rrtmg-variant", "rte-rrtmgp",
             "--gpu-uuid", "GPU-1", "--keep-checkpoints", "3")
    assert go_main(arguments(tmp_path, "--health-debug", *asked)) == 0
    [argv] = started
    assert argv[:3] == ["run", "--met-em", str(tmp_path)] and "--health-debug" in argv
    for flag, value in zip(asked[::2], asked[1::2]):
        assert argv[argv.index(flag) + 1] == value
    assert build_parser().parse_args(argv).tiles_vram_gib == 9.5    # run takes the line as it stands

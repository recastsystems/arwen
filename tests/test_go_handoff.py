"""`gpuwm run` and `gpuwm resume` take a configuration `gpuwm domain` wrote for a forecast source.

3.0.19: `gpuwm resume CONFIG --outdir RUN_DIR`, the line the help page gives for
continuing a forecast, refused every run `gpuwm go` had started and named
another command, and `gpuwm run CONFIG` refused the same file for a
[case_data] table the wizard never writes for its source.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from gpuwm import cli, go_cli, go_handoff

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "simulated_radar_bands.toml"


@pytest.fixture
def case(tmp_path, monkeypatch):
    config = tmp_path / "storm.toml"
    text = EXAMPLE.read_text(encoding="utf-8")
    if "[fetch]" not in text:
        text += '\n[fetch]\nsource = "hrrr"\ncycle = "2024-05-07T00"\nhours = 2\nout = "data"\n'
    config.write_text(text, encoding="utf-8")
    seen = {}

    def launched(args, *, observer=None):
        seen.update(vars(args))
        return 0

    monkeypatch.setattr(go_cli, "_go_launch", launched)
    monkeypatch.setattr("gpuwm.capabilities.require_for_command", lambda command: None)
    monkeypatch.setattr("gpuwm.bridges.check_startup_bridges", lambda *a, **k: None)
    monkeypatch.setattr("gpuwm.resume._default_validate", lambda path: None)
    monkeypatch.setattr("gpuwm.resume._default_read_header", lambda path: {})
    monkeypatch.setattr("gpuwm.resume._check_set", lambda *a, **k: None)
    monkeypatch.chdir(tmp_path)
    return config, seen


def checkpoint(run: Path, leaf: str, hour: int, when: int) -> Path:
    folder = run / leaf
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"gpuwmrst_d01_2024-05-07_{hour:02d}_00_00.npz"
    path.write_bytes(b"checkpoint")
    os.utime(path, (when, when))
    return path


def test_the_example_is_a_go_configuration(case):
    assert go_handoff.is_go_config(case[0])


@pytest.mark.parametrize("leaf", ["chain/run", "run", "forecast/chain/run"])
@pytest.mark.parametrize("named", ["run folder", "case folder", "checkpoint folder", "nothing"])
def test_resume_continues_the_newest_checkpoint_of_a_go_run(case, leaf, named):
    config, seen = case
    folder = config.parent / "storm-go"
    checkpoint(folder / "run-20261212-170000Z_i202405070000Z", leaf, 5, 1000)
    run = folder / "run-20261213-170000Z_i202405070000Z"
    checkpoint(run, leaf, 1, 2000)
    newest = checkpoint(run, leaf, 2, 2100)
    given = {"run folder": ["--outdir", str(run)], "case folder": ["--outdir", str(folder)],
             "checkpoint folder": ["--outdir", str(run / leaf)], "nothing": []}[named]
    assert cli.main(["resume", str(config), *given, "--no-memory-gate"]) == 0
    assert Path(seen["restart"]).resolve() == newest.resolve()
    assert seen["command"] == "go" and seen["no_memory_gate"] is True
    # go writes the rest beside the run it continues, in its usual case folder.
    assert seen["outdir"] is None


@pytest.mark.parametrize("leaf", ["chain/run", "run", "forecast/chain/run"])
def test_a_named_checkpoint_of_a_run_without_a_stamped_folder_goes_on_in_that_run_s_folder(case, leaf):
    """`gpuwm go --run-stamp off` writes into --outdir itself.  `resume --from CHECKPOINT` of such a run sent the
    rest into the checkpoint's own folder, and go refused it: "Output ... overlaps a ... checkpoint input"."""
    config, seen = case
    run = config.parent / "forecast-3km"
    named = checkpoint(run, leaf, 1, 2000)
    checkpoint(run, leaf, 2, 2100)
    assert cli.main(["resume", str(config), "--from", str(named), "--outdir", str(run)]) == 0
    assert Path(seen["restart"]).resolve() == named.resolve()
    assert Path(seen["outdir"]).resolve() == run.resolve()


@pytest.mark.parametrize("name, leaf", [("forecast", "chain/run"), ("forecast", "run"), ("chain", "run")])
def test_a_run_folder_with_the_name_of_a_checkpoint_folder_keeps_the_rest_of_its_run(case, name, leaf):
    """``--run-stamp off --outdir forecast``: the rest went beside the folder, where a later resume missed it."""
    config, seen = case
    run = config.parent / "monday" / name
    named = checkpoint(run, leaf, 1, 2000)
    (run / "events.jsonl").write_text("", encoding="utf-8")
    for given in (["--from", str(named)], ["--outdir", str(run / leaf)]):
        assert cli.main(["resume", str(config), *given]) == 0
        assert Path(seen["outdir"]).resolve() == run.resolve()


@pytest.mark.parametrize("leaf", ["chain/run", "run"])
@pytest.mark.parametrize("named", ["run folder", "checkpoint"])
def test_a_run_without_a_stamp_goes_on_beside_its_folder(case, leaf, named):
    """With --run-stamp off the rest was sent into <run folder>/chain/run, over its checkpoint, and refused."""
    config, seen = case
    run = config.parent / "big-disk" / "monday"
    newest = checkpoint(run, leaf, 2, 2100)
    (run / "run-manifest.json").write_text("{}", encoding="utf-8")
    given = {"run folder": ["--outdir", str(run)],
             "checkpoint": ["--outdir", str(run), "--from", str(newest)]}[named]
    assert cli.main(["resume", str(config), *given]) == 0
    assert Path(seen["restart"]).resolve() == newest.resolve()
    assert Path(seen["outdir"]).resolve() == run.parent.resolve()


@pytest.mark.parametrize("leaf", ["chain/run", "run"])
@pytest.mark.parametrize("prepared_first", [False, True], ids=["go", "prepare-only, then go"])
@pytest.mark.parametrize("place", ["storm-go", "big-disk/monday"])
def test_the_line_a_stopped_run_prints_goes_on_beside_it(case, leaf, prepared_first, place):
    """After --prepare-only the forecast's folder is <run>/forecast; the rest was sent into it and refused."""
    import shlex

    config, seen = case
    folder = config.parent / place
    run = folder / "run-20261213-170000Z_i202405070000Z"
    forecast = run / "forecast" if prepared_first else run
    newest = checkpoint(forecast, leaf, 2, 2100)
    line = go_handoff.continue_line(config, forecast)
    words = shlex.split(line.split(" UTC: ", 1)[1].replace("\\", "/"))
    assert words[:2] == ["gpuwm", "resume"]
    assert cli.main(words[1:]) == 0
    assert Path(seen["restart"]).resolve() == newest.resolve()
    assert seen["outdir"] is None if place == "storm-go" else Path(seen["outdir"]).resolve() == folder.resolve()


@pytest.mark.parametrize("leaf, frames", [("chain/run", "chain/run/wrfout"), ("run", "run")])
def test_a_run_stopped_while_it_drew_is_not_told_to_resume(case, monkeypatch, leaf, frames):
    """Ctrl-C during the maps: ``gpuwm resume``, the line printed, answered "this forecast is finished"."""
    config, _ = case
    run = config.parent / "storm-go" / "run-20261213-170000Z_i202405070000Z"
    checkpoint(run, leaf, 2, 2100)
    monkeypatch.setattr(go_cli, "_checkpoint_header",
                        lambda path: {"elapsed_seconds": 7200.0, "config": {"run_seconds": 7200.0}})
    assert go_handoff.continue_line(config, run) is None
    (run / frames).mkdir(exist_ok=True)
    (run / frames / "wrfout_d01_2024-05-07_02_00_00").write_bytes(b"frame")
    line = go_handoff.continue_line(config, run)
    assert "gpuwm resume" not in line and "finished" in line
    # Into the folder the run draws in itself: chain/png for a chain, png for a custom domain.
    drawn = (run / leaf).parent / "png"
    assert f"gpuwm render {run / frames / 'wrfout_d01_2024-05-07_02_00_00'} --series --out {drawn} " in line


@pytest.mark.parametrize("asked, hours", [("refl", 1), ("refl,xsec:QCLOUD", 6), ("none", 1)])
def test_a_run_stopped_while_it_drew_is_drawn_as_it_was_asked(case, monkeypatch, asked, hours):
    """The line that draws the maps of ``gpuwm go --products refl`` left the products out, so it drew others."""
    import json
    import shlex

    config, _ = case
    run = config.parent / "storm-go" / "run-20261213-170000Z_i202405070000Z"
    folder = checkpoint(run, "chain/run", 2, 2100).parent
    (folder / "wrfout").mkdir()
    for hour in range(hours):
        (folder / "wrfout" / f"wrfout_d01_2024-05-07_{hour:02d}_00_00").write_bytes(b"frame")
    (run / "events.jsonl").write_text(json.dumps({"event": "resolved_plan", "run_options": {
        "render_products": asked, "render_section": "-98,35,-96,36"}}) + "\n", encoding="utf-8")
    monkeypatch.setattr(go_cli, "_checkpoint_header",
                        lambda path: {"elapsed_seconds": 7200.0, "config": {"run_seconds": 7200.0}})
    line = go_handoff.continue_line(config, run)
    if asked == "none":
        assert line is None
        return
    words = shlex.split(line.partition("Draw its maps: gpuwm ")[2])
    drawn = cli.build_parser().parse_args(words)
    assert drawn.command == "render" and drawn.products == asked and drawn.series
    assert drawn.section == "-98,35,-96,36" and Path(drawn.out) == run / "chain" / "png"
    # Many frames go in a file: no shell has to spread a pattern (PowerShell spreads none).
    assert bool(drawn.inputs_from) == (hours > 3) and "*" not in line


def test_the_rest_of_a_run_draws_what_the_run_was_asked_for(case):
    """A run of ``--products refl`` that stopped drew every product once resumed."""
    import json

    config, seen = case
    run = config.parent / "storm-go" / "run-20261213-170000Z_i202405070000Z"
    checkpoint(run, "chain/run", 2, 2000)
    (run / "events.jsonl").write_text(json.dumps({"event": "resolved_plan", "run_options": {
        "render_products": "refl", "grib2": True}}) + "\n", encoding="utf-8")
    assert cli.main(["resume", str(config)]) == 0
    assert seen["render_products"] == "refl" and seen["grib2"] is True


def test_the_rest_of_a_run_keeps_its_section_its_checkpoints_and_its_web_page(case):
    """A run with an ``xsec:`` product was refused once resumed: its product was carried and its line was not."""
    import json

    config, seen = case
    run = config.parent / "storm-go" / "run-20261213-170000Z_i202405070000Z"
    checkpoint(run, "chain/run", 2, 2000)
    web = str(config.parent / "web")
    (run / "events.jsonl").write_text(json.dumps({"event": "resolved_plan", "run_options": {
        "render_products": "xsec:QCLOUD", "render_section": "-33.9,151.2,-34.1,151.3", "keep_checkpoints": 0,
        "publish_root": web, "publish_cmd": "deliver now", "verify_visuals": False}}) + "\n", encoding="utf-8")
    assert cli.main(["resume", str(config)]) == 0
    assert (seen["render_products"], seen["render_section"]) == ("xsec:QCLOUD", "-33.9,151.2,-34.1,151.3")
    assert seen["keep_checkpoints"] == 0 and seen["verify_visuals"] is False
    assert str(seen["publish_root"]) == web and seen["publish_cmd"] == "deliver now"
    seen.clear()
    assert cli.main(["resume", str(config), "--keep-checkpoints", "2"]) == 0
    assert seen["keep_checkpoints"] == 2


def test_the_rest_of_a_run_under_another_folder_stays_there(case):
    config, seen = case
    elsewhere = config.parent / "big-disk" / "monday"
    run = elsewhere / "run-20261213-170000Z_i202405070000Z"
    named = checkpoint(run, "chain/run", 1, 2000)
    checkpoint(run, "chain/run", 2, 2100)
    assert cli.main(["resume", str(config), "--outdir", str(run), "--from", str(named)]) == 0
    assert Path(seen["restart"]).resolve() == named.resolve()
    assert Path(seen["outdir"]).resolve() == elsewhere.resolve()


def icechunk_writes(monkeypatch):
    """The store writer, replaced: ``[(mode, store folder, frame names)]`` of what it was asked for."""
    from gpuwm import output_formats

    written = []
    monkeypatch.setattr(output_formats, "require_binary", lambda row: Path("rw_icechunk"))
    monkeypatch.setattr(output_formats.HistoryOutputs, "_invoke", lambda self, row, binary, store, inputs, mode:
                        written.append((mode, Path(store), [Path(p) for p in inputs])))
    return written


def published(folder: Path, hour: int) -> Path:
    from gpuwm.io.wrfout import record_history_written

    folder.mkdir(parents=True, exist_ok=True)
    frame = folder / f"wrfout_d01_2024-05-07_{hour:02d}:00:00".replace(":", "_")
    frame.write_bytes(b"history")
    record_history_written(frame)
    return frame


def test_an_output_config_does_not_move_the_run(case, monkeypatch):
    """``gpuwm go storm.toml --output-config outputs.toml`` watched outputs-go while go wrote storm-go: the forecast
    finished and the command failed, for a store that had received no frame."""
    config, _ = case
    written = icechunk_writes(monkeypatch)
    outputs = config.parent / "outputs.toml"
    outputs.write_text('[output]\nformats = ["netcdf", "icechunk"]\n', encoding="utf-8")
    now = config.parent / "storm-go" / "run-20261213-170000Z_i202405070000Z" / "run" / "wrfout"
    monkeypatch.setattr(go_cli, "_go_launch", lambda args, *, observer=None: published(now, 0) and 0)
    assert cli.main(["go", str(config), "--output-config", str(outputs)]) == 0
    assert [mode for mode, _, _ in written] == ["append", "finalize"]


@pytest.mark.parametrize("command", ["run", "resume"])
def test_a_store_asked_for_through_run_or_resume_is_written_by_go(case, monkeypatch, command):
    """``gpuwm run CONFIG --output-format icechunk`` ended with "received no published history frames; no store
    was produced" after a forecast whose store was complete: go writes beside CONFIG, run watched out/run."""
    config, _ = case
    written = icechunk_writes(monkeypatch)
    run = config.parent / "storm-go" / "run-20261213-170000Z_i202405070000Z"
    frames = []

    def launched(args, *, observer=None):
        frames.append(published(run / "run" / "wrfout", 3))
        return 0

    monkeypatch.setattr(go_cli, "_go_launch", launched)
    if command == "resume":
        checkpoint(run, "run", 2, 2000)
    assert cli.main([command, str(config), "--output-format", "netcdf,icechunk"]) == 0
    assert [(mode, inputs) for mode, _, inputs in written] == [("append", frames), ("finalize", [])]
    assert (config.parent / "storm-go" / "output-formats" / "receipt.json").is_file()
    assert not (config.parent / "out").exists()


def test_resume_of_a_run_folder_writes_the_store_its_own_configuration_names(tmp_path, monkeypatch):
    """``gpuwm resume RUN`` read the ``[output]`` table of RUN, a folder, and not of the configuration RUN recorded:
    the store the run had been writing stopped at the checkpoint, without a word."""
    from types import SimpleNamespace

    from gpuwm import capabilities, case_data, runtime

    written = icechunk_writes(monkeypatch)
    run = tmp_path / "monday"
    checkpoint(run, ".", 2, 2000)
    (run / "captured-config-0001.toml").write_text(
        '[experiment]\n\n[output]\nformats = ["netcdf", "icechunk"]\n\n[case_data]\n', encoding="utf-8")
    frames = []

    def forecast(exp, data, outdir, **kwargs):
        frames.append(published(Path(outdir) / "wrfout", 3))
        return SimpleNamespace(wrfout_paths=[], completed_seconds=0.0, nan_free=True)

    monkeypatch.setattr(capabilities, "require_for_command", lambda command: None)
    monkeypatch.setattr("gpuwm.bridges.check_startup_bridges", lambda *a, **k: None)
    for name, value in (("_default_validate", None), ("_default_read_header", {}), ("_check_set", None)):
        monkeypatch.setattr(f"gpuwm.resume.{name}", lambda *a, value=value, **k: value)
    monkeypatch.setattr(case_data, "load_experiment_case", lambda path, **k: (SimpleNamespace(name="stub", domains=()), object()))
    monkeypatch.setattr(runtime, "run_experiment", forecast)
    monkeypatch.chdir(tmp_path)
    assert cli.main(["resume", str(run), "--no-supervise"]) == 0
    assert [frame for mode, _, inputs in written for frame in inputs] == frames
    assert (run / "output-formats" / "receipt.json").is_file()


@pytest.mark.parametrize("named", [False, True], ids=["beside the checkpoint", "--icechunk-store"])
def test_the_rest_of_a_run_goes_on_in_the_store_of_that_run(case, monkeypatch, named):
    """ICECHUNK.md: ``go --restart CHECKPOINT`` reuses the store beside the checkpoint.  The new run folder's name
    went into the store path, so the later frames lay in a second store below or beside the first."""
    config, _ = case
    written = icechunk_writes(monkeypatch)
    root, base = config.parent / "storm-go", config.parent / "stores"
    old, new = root / "run-20261212-170000Z_i202405070000Z", root / "run-20261213-170000Z_i202405070000Z"
    held = checkpoint(old, "chain/run", 2, 2000)
    beside = old / "chain" / "run" / "wrfout" / "icechunk"
    (beside / "d01").mkdir(parents=True)
    monkeypatch.setattr(go_cli, "_go_launch", lambda args, *, observer=None: published(
        new / "chain" / "run" / "wrfout", 3) and 0)
    words = ["--icechunk-store", str(base)] if named else []
    assert cli.main(["go", str(config), "--restart", str(held), "--output-format", "netcdf,icechunk", *words]) == 0
    assert {store for _, store, _ in written} == {(base / old.name if named else beside) / "d01"}


def test_a_second_forecast_stores_its_own_frames_only(case, monkeypatch):
    """Every ``gpuwm go`` of one configuration writes a run folder under the same root.  The next forecast read
    all the frames of the earlier ones again, and failed if one of them had been deleted since."""
    config, _ = case
    written = icechunk_writes(monkeypatch)
    root = config.parent / "storm-go"
    published(root / "run-20261212-170000Z_i202405070000Z" / "run" / "wrfout", 0)
    published(root / "run-20261212-170000Z_i202405070000Z" / "run" / "wrfout", 1).unlink()
    now = root / "run-20261213-170000Z_i202405070000Z" / "run" / "wrfout"
    monkeypatch.setattr(go_cli, "_go_launch", lambda args, *, observer=None: published(now, 0) and 0)
    assert cli.main(["go", str(config), "--output-format", "netcdf,icechunk"]) == 0
    stores = {store for _, store, _ in written}
    assert stores == {now / "icechunk" / "d01"}
    assert [len(inputs) for mode, _, inputs in written if mode == "append"] == [1]


def test_a_run_folder_whose_first_frames_were_deleted_still_gets_its_store(tmp_path, monkeypatch):
    from argparse import Namespace

    from gpuwm import output_formats

    written = icechunk_writes(monkeypatch)
    folder = tmp_path / "run" / "wrfout"
    published(folder, 0).unlink()
    kept = published(folder, 1)
    args = Namespace(command="run", outdir=tmp_path / "run", output_format="icechunk", restart="gpuwmrst.npz")
    with output_formats.command_scope(args) as scope:
        new = published(folder, 2)
        scope.finish(0)
    assert [frame for mode, _, inputs in written for frame in inputs] == [kept, new]


def test_a_run_without_checkpoints_says_where_it_looked(case, capsys):
    config, seen = case
    (config.parent / "storm-go" / "run-20261213-170000Z_i202405070000Z" / "chain" / "run").mkdir(parents=True)
    assert cli.main(["resume", str(config)]) == 2
    said = capsys.readouterr().err
    assert "storm-go" in said and "restart_interval_s" in said and not seen


def test_run_hands_a_go_configuration_to_go_with_its_flags(case):
    config, seen = case
    assert cli.main(["run", str(config), "--products", "refc", "--no-memory-gate"]) == 0
    assert Path(seen["config"]) == config and seen["restart"] is None
    assert seen["render_products"] == "refc" and seen["no_memory_gate"] is True
    assert seen["outdir"] is None
    assert cli.main(["run", str(config), "--outdir", str(config.parent / "here")]) == 0
    assert Path(seen["outdir"]) == config.parent / "here"


def test_a_supervisor_flag_is_refused_by_name(case, capsys):
    config, seen = case
    assert cli.main(["run", str(config), "--prep-timeout", "60"]) == 2
    assert "--prep-timeout" in capsys.readouterr().err and not seen


def test_a_configuration_with_declared_inputs_keeps_its_own_route(case):
    config, _ = case
    config.write_text(config.read_text(encoding="utf-8") + '\n[case_data]\nforcing = ["x.grib"]\n',
                      encoding="utf-8")
    assert not go_handoff.is_go_config(config)


# ---------------------------------------------------------------------------
# The same forecast, run longer
# ---------------------------------------------------------------------------


def _finished(monkeypatch, hours: float, *, elapsed: float | None = None):
    monkeypatch.setattr(go_cli, "_checkpoint_header", lambda path: {
        "elapsed_seconds": (hours if elapsed is None else elapsed) * 3600.0,
        "config": {"run_seconds": hours * 3600.0}})


def _length(config: Path) -> float:
    import tomllib
    return tomllib.loads(config.read_text(encoding="utf-8"))["experiment"]["run_seconds"] / 3600.0


def test_a_finished_run_says_how_to_run_it_longer(case, monkeypatch, capsys):
    config, seen = case
    run = config.parent / "storm-go" / "run-20261213-170000Z_i202405070000Z"
    checkpoint(run, "chain/run", 2, 1000)
    _finished(monkeypatch, _length(config))
    assert cli.main(["resume", str(config)]) != 0
    said = capsys.readouterr().err
    assert "is finished" in said and "--hours N" in said and not seen


@pytest.mark.parametrize("named", ["config", "run folder"])
def test_hours_prepares_only_what_is_added_and_goes_on_from_the_checkpoint(case, monkeypatch, named):
    import json
    import tomllib

    config, _ = case
    length = _length(config)
    folder = config.parent / "storm-go"
    run = folder / "run-20261213-170000Z_i202405070000Z"
    newest = checkpoint(run, "chain/run", 2, 1000)
    downloads = folder / "downloads" / "key"
    downloads.mkdir(parents=True)
    (run / "events.jsonl").write_text(json.dumps({
        "event": "resolved_plan", "config_source": str(config),
        "run_options": {"data_dir": str(downloads), "render_products": "refl"}}) + "\n", encoding="utf-8")
    _finished(monkeypatch, length)
    launches = []

    def launched(args, *, observer=None):
        launches.append(dict(vars(args)))
        if args.prepare_only:
            made = Path(args.outdir) / "run-20261213-180000Z_i202405070000Z"
            (made / "prepared").mkdir(parents=True)
            bound = made / "experiment.toml"
            bound.write_text(Path(args.config).read_text(encoding="utf-8"), encoding="utf-8")
            go_cli._prepare_only_finished(args, config=Path(args.config), run_dir=made,
                                          prepared_root=made / "prepared", experiment_config=bound,
                                          wps_namelist=bound)
        return 0

    monkeypatch.setattr(go_cli, "_go_launch", launched)
    target = str(config) if named == "config" else str(run)
    hours = length + 4
    assert cli.main(["resume", target, "--hours", f"{hours:g}"]) == 0
    prepare, forecast = launches
    assert prepare["prepare_only"] and prepare["restart"] is None
    assert Path(prepare["data_dir"]) == downloads  # what was downloaded is not fetched again
    longer = tomllib.loads(Path(prepare["config"]).read_text(encoding="utf-8"))
    original = tomllib.loads(config.read_text(encoding="utf-8"))
    assert longer["experiment"]["run_seconds"] == hours * 3600.0 and longer["fetch"]["hours"] >= hours
    for table in (longer, original):
        table["experiment"].pop("run_seconds"), table["fetch"].pop("hours"), table["fetch"].pop("out", None)
    assert longer == original
    assert Path(forecast["restart"]).resolve() == newest.resolve()
    assert Path(forecast["prepared_root"]).name == "prepared" and forecast["wps_namelist"] is not None
    assert Path(forecast["outdir"]).resolve() == folder.resolve() and forecast["render_products"] == "refl"
    # Asked again after an interruption, the finished preparation is used as it is.
    launches.clear()
    assert cli.main(["resume", target, "--hours", f"{hours:g}"]) == 0
    assert [launch["prepare_only"] for launch in launches] == [False]


def test_an_hour_before_the_end_is_refused(case, monkeypatch, capsys):
    config, seen = case
    checkpoint(config.parent / "storm-go" / "run-20261213-170000Z_i202405070000Z", "chain/run", 2, 1000)
    _finished(monkeypatch, _length(config), elapsed=0.5)
    assert cli.main(["resume", str(config), "--hours", "0.25"]) != 0
    assert "before the end of this forecast" in capsys.readouterr().err and not seen


@pytest.mark.parametrize("asked", ["config", "config --hours"])
def test_a_longer_run_that_stopped_goes_on_to_its_own_end(case, monkeypatch, asked):
    """`gpuwm resume CONFIG --hours N` stopped past CONFIG's own end; the same line again was refused as finished."""
    import json
    import tomllib

    config, _ = case
    length, folder = _length(config), config.parent / "storm-go"
    checkpoint(folder / "run-20261213-170000Z_i202405070000Z", "chain/run", 2, 1000)
    _finished(monkeypatch, length)
    launches = []

    def launched(args, *, observer=None):
        launches.append(dict(vars(args)))
        if args.prepare_only:
            made = Path(args.outdir) / "run-20261213-180000Z_i202405070000Z"
            (made / "prepared").mkdir(parents=True)
            go_cli._prepare_only_finished(args, config=Path(args.config), run_dir=made,
                                          prepared_root=made / "prepared", experiment_config=Path(args.config),
                                          wps_namelist=Path(args.config))
        return 0

    monkeypatch.setattr(go_cli, "_go_launch", launched)
    hours = length + 4
    assert cli.main(["resume", str(config), "--hours", f"{hours:g}"]) == 0
    launches.clear()
    # That forecast stopped an hour past the first one's end.
    second = folder / "run-20261213-190000Z_i202405070000Z"
    newest = checkpoint(second, "chain/run", 3, 2000)
    (second / "events.jsonl").write_text(json.dumps({
        "event": "resolved_plan", "run_options": {},
        "config_source": str(folder / "longer" / f"{hours:g}h" / config.name)}) + "\n", encoding="utf-8")
    _finished(monkeypatch, hours, elapsed=length + 1)
    assert cli.main(["resume", str(config), *(["--hours", f"{hours:g}"] if "--hours" in asked else [])]) == 0
    (forecast,) = launches
    assert Path(forecast["restart"]).resolve() == newest.resolve() and not forecast["prepare_only"]
    ran = tomllib.loads(Path(forecast["config"]).read_text(encoding="utf-8"))
    assert ran["experiment"]["run_seconds"] == hours * 3600.0


def test_a_resumed_run_stopped_in_its_first_checkpoint_goes_on_from_the_run_before(case, monkeypatch, capsys):
    """The newest run held one torn set and nothing else; the whole checkpoint beside it was not looked at."""
    config, seen = case
    folder = config.parent / "storm-go"
    whole = checkpoint(folder / "run-20261213-170000Z_i202405070000Z", "chain/run", 1, 1000)
    torn = checkpoint(folder / "run-20261213-190000Z_i202405070000Z", "chain/run", 2, 2000)

    def check(candidate, *_a, **_k):
        if candidate.handle.resolve() == torn.resolve():
            raise ValueError("torn set")

    monkeypatch.setattr("gpuwm.resume._check_set", check)
    assert cli.main(["resume", str(config)]) == 0
    assert Path(seen["restart"]).resolve() == whole.resolve()
    assert "torn set" in capsys.readouterr().out


def test_a_torn_run_does_not_go_on_from_a_run_of_another_start(case, monkeypatch, capsys):
    """Yesterday's forecast in the same folder is not the run before: its checkpoint is not today's."""
    config, seen = case
    folder = config.parent / "storm-go"
    checkpoint(folder / "run-20261212-170000Z_i202405060000Z", "chain/run", 1, 1000)
    torn = checkpoint(folder / "run-20261213-190000Z_i202405070000Z", "chain/run", 2, 2000)

    def check(candidate, *_a, **_k):
        if candidate.handle.resolve() == torn.resolve():
            raise ValueError("torn set")

    monkeypatch.setattr("gpuwm.resume._check_set", check)
    assert cli.main(["resume", str(config)]) != 0
    assert not seen and "torn set" in capsys.readouterr().err


def test_the_line_a_finished_run_prints_works_as_typed(case, monkeypatch, capsys):
    """It left out --outdir, so a run in a folder of its own was not found, and a space cut the path in two."""
    import shlex

    config, seen = case
    spaced = config.with_name("my storm.toml")
    config.rename(spaced)
    elsewhere = config.parent / "big disk" / "monday"
    checkpoint(elsewhere / "run-20261213-170000Z_i202405070000Z", "chain/run", 2, 1000)
    _finished(monkeypatch, _length(spaced))
    assert cli.main(["resume", str(spaced), "--outdir", str(elsewhere)]) != 0
    said = capsys.readouterr().err
    line = said.split("run it longer with ", 1)[1].split(" --hours N", 1)[0].replace("\\", "/")
    words = shlex.split(line)
    assert words[:3] == ["gpuwm", "resume", str(spaced).replace("\\", "/")]
    assert Path(words[words.index("--outdir") + 1]).resolve() == elsewhere.resolve()


def test_the_line_of_a_finished_checkpoint_named_with_from_names_it_again(case, monkeypatch, capsys):
    """Its folder was named by nothing else, so the line found no checkpoint."""
    import shlex

    config, _ = case
    last = checkpoint(config.parent / "big disk" / "run-20261213-170000Z_i202405070000Z", "chain/run", 2, 1000)
    _finished(monkeypatch, _length(config))
    assert cli.main(["resume", str(config), "--from", str(last)]) != 0
    line = capsys.readouterr().err.split("run it longer with ", 1)[1].split(" --hours N", 1)[0]
    words = shlex.split(line.replace("\\", "/"))
    assert words[:3] == ["gpuwm", "resume", config.as_posix()] and words[words.index("--from") + 1] == last.as_posix()


@pytest.mark.parametrize("mode", ["off", "on"])
def test_resume_takes_the_tiles_flag_its_own_line_names(case, mode):
    config, seen = case
    checkpoint(config.parent / "storm-go" / "run-20261213-170000Z_i202405070000Z", "chain/run", 2, 1000)
    assert cli.main(["resume", str(config), "--tiles", mode]) == 0
    assert seen["tiles"] == mode

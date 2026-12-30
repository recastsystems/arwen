"""`gpuwm go --tiles` and the [tiles] a prepared bundle's forecast runs under.

The memory refusal names "[tiles] mode = 'auto' (or --tiles auto)" as its
remedy.  On the two-step form (``--prepare-only``, then
``--prepared-root``) neither half was reachable: the bundle's experiment
config is hash-bound and carries no [tiles] (the preparation binds no
execution mode), and ``gpuwm go`` had no ``--tiles``.  A full 1800x1060
HRRR grid was refused at 107 GiB on a 96 GiB card with nothing the user
could type to stream it.  These tests hold the three ways a prepared
launch now gets its mode, in order, and the one-shot re-statement.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from gpuwm import go_cli, runplan
from gpuwm.core.devices import DeviceOptions
from gpuwm.core.streaming import StreamingOptions


def _plan(**options):
    return SimpleNamespace(run_options={"forecast_tiles": None, **options})


def _bundle(tmp_path: Path, layout: str = "single") -> dict:
    root = tmp_path / "prepared"
    root.mkdir(exist_ok=True)
    document = root / "proof.json"
    document.write_text("{}", encoding="utf-8")
    return {"layout": layout, "document": document}


def _exp(mode: str | None):
    tiles = (StreamingOptions.from_mapping({"mode": mode}) if mode
             else StreamingOptions.from_mapping(None))
    return SimpleNamespace(tiles=tiles)


def test_the_go_parser_takes_tiles():
    from gpuwm.cli import build_parser

    args = build_parser().parse_args(["go", "x.toml", "--tiles", "auto"])
    assert args.tiles == "auto"
    with pytest.raises(SystemExit):
        build_parser().parse_args(["go", "x.toml", "--tiles", "sometimes"])


def test_a_prepared_launch_takes_the_flag_then_the_config_then_the_record(
        tmp_path, capsys):
    bundle = _bundle(tmp_path)
    # Nothing asked: resident, as before.
    assert runplan._prepared_launch_tiles(_plan(), _exp(None), bundle) is None
    # The bundle's --prepare-only launch recorded its config's [tiles].
    go_cli._record_launch_tiles(Path(bundle["document"]).parent,
                                _exp("auto"), tmp_path / "n1t.toml")
    assert "recorded beside the prepared bundle" in capsys.readouterr().out
    record = json.loads((Path(bundle["document"]).parent
                         / go_cli.LAUNCH_TILES_NAME).read_text("utf-8"))
    assert record["tiles"]["mode"] == "auto" and record["binds_identity"] is False
    chosen = runplan._prepared_launch_tiles(_plan(), _exp(None), bundle)
    assert chosen.mode == "auto"
    # The launch config's own [tiles] beats the record.
    assert runplan._prepared_launch_tiles(
        _plan(), _exp("on"), bundle).mode == "on"
    # The flag beats both.
    assert runplan._prepared_launch_tiles(
        _plan(forecast_tiles="off"), _exp("on"), bundle).mode == "off"


def _stopped_run(folder: Path, *, tiles=None, **options) -> Path:
    """A run folder's record and a checkpoint of it, as ``gpuwm go`` leaves them."""
    chain = folder / "chain" / "run"
    chain.mkdir(parents=True)
    (folder / "events.jsonl").write_text(json.dumps({
        "event": "resolved_plan", "run_options": options,
        "configuration": {"experiment": {"tiles": tiles}}}) + "\n", encoding="utf-8")
    checkpoint = chain / "gpuwmrst_d01_2024-05-21_18_20_00__0.npz"
    checkpoint.write_bytes(b"")
    return checkpoint


def test_a_resumed_run_keeps_the_tiles_of_the_run_it_goes_on_from(tmp_path, capsys):
    bundle = _bundle(tmp_path)
    ran = StreamingOptions.from_mapping({"mode": "on", "vram_budget_bytes": 13 * 2**30}).to_mapping()
    first = _stopped_run(tmp_path / "first", tiles=ran)
    chosen = runplan._prepared_launch_tiles(_plan(restart=str(first)), _exp(None), bundle)
    assert chosen.mode == "on" and chosen.vram_budget_bytes == 13 * 2**30
    assert "goes on from" in capsys.readouterr().out
    # Stopped and resumed once more: the second run's own config names no tiles, the first run's does.
    second = _stopped_run(tmp_path / "second", tiles=StreamingOptions.from_mapping(None).to_mapping(),
                          restart=str(first))
    assert runplan._prepared_launch_tiles(_plan(restart=str(second)), _exp(None), bundle).mode == "on"
    # The resume's own flag decides, within the same card budget.
    asked = runplan._prepared_launch_tiles(_plan(restart=str(first), forecast_tiles="auto"), _exp(None), bundle)
    assert asked.mode == "auto" and asked.vram_budget_bytes == 13 * 2**30
    assert runplan._prepared_launch_tiles(
        _plan(restart=str(first), forecast_tiles="off"), _exp(None), bundle).mode == "off"
    # A run that was whole on the card goes on whole.
    whole = _stopped_run(tmp_path / "whole")
    assert runplan._prepared_launch_tiles(_plan(restart=str(whole)), _exp(None), bundle) is None


def test_tiles_switched_off_in_the_configuration_stay_off_after_a_stop(tmp_path):
    """[tiles] may change at a restart (docs/public/RESTARTS.md): mode = "off" written since was not read."""
    bundle, off = _bundle(tmp_path), StreamingOptions.from_mapping({"mode": "off"}).to_mapping()
    first = _stopped_run(tmp_path / "first", tiles=StreamingOptions.from_mapping({"mode": "on"}).to_mapping())
    assert runplan._prepared_launch_tiles(_plan(restart=str(first)), _exp("off"), bundle).mode == "off"
    # A run whose configuration said off all along and was given --tiles on goes on in tiles.
    flagged = _stopped_run(tmp_path / "flagged", tiles=off, forecast_tiles="on")
    second = _stopped_run(tmp_path / "second", tiles=off, restart=str(flagged))
    assert runplan._prepared_launch_tiles(_plan(restart=str(second)), _exp("off"), bundle).mode == "on"
    # The table a --prepare-only launch recorded beside the bundle gives way as well.
    go_cli._record_launch_tiles(Path(bundle["document"]).parent, _exp("auto"), tmp_path / "x.toml")
    assert runplan._prepared_launch_tiles(_plan(), _exp("off"), bundle).mode == "off"


@pytest.mark.parametrize("copy", ["tiles/on", "lake-ice/analysis"])
@pytest.mark.parametrize("two_step", [False, True], ids=["go", "prepare-only, then go"])
def test_a_configuration_that_says_off_and_was_launched_with_tiles_goes_on_in_tiles(tmp_path, copy, two_step):
    """The GFS starter says [tiles] mode = "off"; launched with --tiles on, its forecast ran a copy that says on."""
    bundle, on = _bundle(tmp_path), StreamingOptions.from_mapping({"mode": "on"}).to_mapping()
    for folder in ("tiles/on", copy):
        ran = tmp_path / "starter-go" / folder / "starter.toml"
        ran.parent.mkdir(parents=True, exist_ok=True)
        ran.write_text("", encoding="utf-8")
    stopped = _stopped_run(tmp_path / "run", tiles=None if two_step else on)
    if two_step:
        go_cli._record_launch_tiles(Path(bundle["document"]).parent, _exp("on"), ran)
    else:
        events = tmp_path / "run" / "events.jsonl"
        event = {**json.loads(events.read_text(encoding="utf-8")), "config_source": str(ran)}
        events.write_text(json.dumps(event) + "\n", encoding="utf-8")
    assert runplan._prepared_launch_tiles(_plan(restart=str(stopped)), _exp("off"), bundle).mode == "on"
    assert runplan._prepared_launch_tiles(
        _plan(restart=str(stopped), forecast_tiles="off"), _exp("off"), bundle).mode == "off"


def _own(mode, tree=None):
    """A run of one domain whose ``[[domain]]`` carries ``tiles = {...}`` itself."""
    return SimpleNamespace(tiles=_exp(tree).tiles, domains=(SimpleNamespace(
        grid_id=1, tiles=StreamingOptions.from_mapping(
            {"mode": mode, **({} if mode == "off" else {"nbuffers": 2})})),))


def test_the_table_of_the_only_domain_reaches_the_forecast(tmp_path):
    """It was priced in tiles and ran whole on the card, in one step, in two and after a stop."""
    from gpuwm.core.devices import tiles_as_written

    bundle, plain = _bundle(tmp_path), SimpleNamespace(tiles=_exp(None).tiles, domains=(SimpleNamespace(tiles=None),))
    assert tiles_as_written(_own("on")).nbuffers == 2
    assert tiles_as_written(_own("off", tree="on")) is None and tiles_as_written(plain) is None
    go_cli._record_launch_tiles(Path(bundle["document"]).parent, _own("on"), tmp_path / "n1t.toml")
    assert runplan._prepared_launch_tiles(_plan(), plain, bundle).mode == "on"
    assert runplan._prepared_launch_tiles(_plan(), _own("off"), bundle).mode == "off"
    (Path(bundle["document"]).parent / go_cli.LAUNCH_TILES_NAME).unlink()
    stopped = _stopped_run(tmp_path / "run", tiles=_exp(None).tiles.to_mapping())
    events = tmp_path / "run" / "events.jsonl"
    event = json.loads(events.read_text(encoding="utf-8"))
    event["configuration"]["experiment"]["domains"] = [{"tiles": _own("on").domains[0].tiles.to_mapping()}]
    events.write_text(json.dumps(event) + "\n", encoding="utf-8")
    assert runplan._prepared_launch_tiles(_plan(restart=str(stopped)), plain, bundle).mode == "on"


def test_the_flag_stands_over_the_table_of_the_only_domain(tmp_path):
    config, _ = _own_files(tmp_path)
    config.write_text(config.read_text(encoding="utf-8") + 'tiles = { mode = "on", nbuffers = 2 }\n', encoding="utf-8")
    import tomllib
    payload = tomllib.loads(config.read_text(encoding="utf-8"))
    for mode, said in (("off", {"mode": "off"}), ("on", {"mode": "on", "nbuffers": 2})):
        args = SimpleNamespace(tiles=mode, prepared_root=None, restart=None, outdir=tmp_path / mode)
        _, stated = go_cli._at_flag_tiles(args, config, payload)
        assert "tiles" not in stated["domain"][0]
        assert {key: stated["tiles"][key] for key in said} == said


def test_a_resident_launch_records_nothing(tmp_path):
    root = tmp_path / "prepared"
    root.mkdir()
    go_cli._record_launch_tiles(root, _exp(None), tmp_path / "n1.toml")
    assert not (root / go_cli.LAUNCH_TILES_NAME).exists()


def test_a_tree_bundle_takes_only_an_explicit_flag(tmp_path):
    from gpuwm import stage_cli

    bundle = _bundle(tmp_path, layout="tree")
    assert runplan._prepared_launch_tiles(_plan(), _exp("auto"), bundle) is None
    asked = runplan._prepared_launch_tiles(_plan(forecast_tiles="auto"), _exp(None), bundle)
    flag, table = stage_cli.streaming_flags("tree", tiles=asked)
    assert flag == "--tiles" and json.loads(table)["mode"] == "auto"


def test_the_flag_reaches_the_runner_as_its_own_tiles(tmp_path):
    from gpuwm import stage_cli

    options = runplan._prepared_launch_tiles(
        _plan(forecast_tiles="auto"), _exp(None), _bundle(tmp_path))
    flags = stage_cli.streaming_flags("single", tiles=options)
    assert flags[0] == "--tiles"
    assert json.loads(flags[1])["mode"] == "auto"


def test_the_run_plan_refuses_an_unknown_mode():
    assert runplan._run_option("forecast_tiles", "auto", Path(".")) == "auto"
    with pytest.raises(runplan.PlanError, match="'off', 'auto' or 'on'"):
        runplan._run_option("forecast_tiles", "sometimes", Path("."))


def test_a_prepared_launch_leaves_the_config_alone(tmp_path):
    config = tmp_path / "experiment.toml"
    config.write_text("[experiment]\n", encoding="utf-8")
    args = SimpleNamespace(tiles="auto", prepared_root=tmp_path, restart=None)
    assert go_cli._at_flag_tiles(args, config, {"experiment": {}}) == (
        config, {"experiment": {}})


def _own_files(tmp_path):
    """A configuration that names its own input files, as the wizard writes for ERA5."""
    import tomllib

    config = tmp_path / "era5.toml"
    config.write_text(
        '[experiment]\nname = "a"\n\n[case_data]\nforcing = ["data/combined.nc"]\n'
        'vtable = "Vtable.ERA5_CDO"\nwps_namelist = "era5.namelist.wps"\n'
        'geog_root = "WPS_GEOG"\noutput_title = "a"\n\n[[domain]]\ngrid_id = 1\n',
        encoding="utf-8")
    return config, tomllib.loads(config.read_text(encoding="utf-8"))


def test_a_config_with_its_own_files_takes_tiles_too(tmp_path):
    """It was refused: the copy could not carry its input paths."""
    config, payload = _own_files(tmp_path)
    args = SimpleNamespace(tiles="on", prepared_root=None, restart=None,
                           outdir=tmp_path / "out")
    out, restated = go_cli._at_flag_tiles(args, config, payload)
    assert out == tmp_path / "out" / "tiles" / "on" / config.name
    assert restated["tiles"] == {"mode": "on"}
    here = tmp_path.resolve()
    assert restated["case_data"]["forcing"] == [str(here / "data" / "combined.nc")]
    assert restated["case_data"]["wps_namelist"] == str(here / "era5.namelist.wps")


def test_a_config_with_its_own_files_streams_when_the_card_cannot_hold_it(tmp_path, capsys):
    """The same domain from GFS streamed; from ERA5 it was refused."""
    config, payload = _own_files(tmp_path)
    args = SimpleNamespace(tiles=None, prepared_root=None, restart=None,
                           devices=None, outdir=tmp_path / "out", config=config)
    out, restated = go_cli._streams_instead(args, _resident_refusal(), config, payload)
    assert restated["tiles"] == {"mode": "auto"} and out == args.config
    assert "streams" in capsys.readouterr().out


def test_a_fetching_launch_runs_a_restated_copy(tmp_path):
    """The shipped pressure-route demo, re-stated with --tiles auto."""

    import shutil
    import tomllib

    root = Path(__file__).parents[1] / "configs"
    for path in root.glob("hrrr_prs_3km_demo.*"):
        shutil.copy(path, tmp_path / path.name)
    config = tmp_path / "hrrr_prs_3km_demo.toml"
    payload = tomllib.loads(config.read_text(encoding="utf-8"))
    args = SimpleNamespace(tiles="auto", prepared_root=None, restart=None,
                           outdir=tmp_path / "out", config=config)
    out, restated = go_cli._at_flag_tiles(args, config, payload)
    assert out == tmp_path / "out" / "tiles" / "auto" / config.name
    assert restated["tiles"] == {"mode": "auto"}
    assert args.config == out
    # Everything else is the original's; [fetch].out is made absolute,
    # keeping its meaning in the other folder, as --cycle's copy does.
    without = {key: value for key, value in restated.items() if key != "tiles"}
    original = {key: value for key, value in payload.items() if key != "tiles"}
    assert Path(without["fetch"].pop("out")).is_absolute()
    original["fetch"].pop("out")
    assert without == original
    # A station list beside the original is named in full in the copy.
    listed = tmp_path / "case" / config.name
    listed.parent.mkdir()
    (listed.parent / "stations.txt").write_text("x", encoding="utf-8")
    listed.write_text(config.read_text(encoding="utf-8").replace(
        "[shared]\n", '[shared]\ntslist = "stations.txt"\n', 1), encoding="utf-8")
    elsewhere = SimpleNamespace(tiles="auto", prepared_root=None, restart=None,
                                outdir=tmp_path / "out2", config=listed)
    _, copied = go_cli._at_flag_tiles(
        elsewhere, listed, tomllib.loads(listed.read_text(encoding="utf-8")))
    assert copied["shared"]["tslist"] == str((listed.parent / "stations.txt").resolve())
    # Asked again for the mode it already states: the same file runs.
    assert go_cli._at_flag_tiles(args, out, restated) == (out, restated)
    # A limit written without a mode is "auto" already, and keeps its limit.
    limited = {**restated, "tiles": {"max_redundancy": False}}
    assert go_cli._at_flag_tiles(args, out, limited) == (out, limited)


def _demo(tmp_path):
    import shutil
    import tomllib

    root = Path(__file__).parents[1] / "configs"
    for path in root.glob("hrrr_prs_3km_demo.*"):
        shutil.copy(path, tmp_path / path.name)
    config = tmp_path / "hrrr_prs_3km_demo.toml"
    return config, tomllib.loads(config.read_text(encoding="utf-8"))


def _resident_refusal(**extra):
    """The gate dict of X12: a resident 53.69 GiB envelope on a 30.96 GiB card."""

    phases = SimpleNamespace(streamed_forecast=False,
                             peak_envelope_bytes=int(53.69 * 2**30))
    return {"refuse": True, "card_refuse": True, "free_bytes": int(30.96 * 2**30),
            "preparation_refusal": None, "phases": phases, **extra}


def test_a_bare_config_the_card_cannot_hold_streams_instead(tmp_path, capsys):
    """X12: the 5 km CONUS run was refused although it streams in 27 GiB."""

    config, payload = _demo(tmp_path)
    args = SimpleNamespace(tiles=None, prepared_root=None, restart=None,
                           devices=None, outdir=tmp_path / "out", config=config)
    out, restated = go_cli._streams_instead(args, _resident_refusal(), config, payload)
    assert restated["tiles"] == {"mode": "auto"} and args.tiles == "auto"
    assert out == tmp_path / "out" / "tiles" / "auto" / config.name
    said = capsys.readouterr().out
    assert "53.69 GiB against 30.96 GiB free" in said and "streams" in said


@pytest.mark.parametrize("change", [
    "fits", "flag", "table", "domain-table", "streamed", "host", "no-card", "devices"])
def test_the_refusal_stands_wherever_streaming_is_not_the_answer(tmp_path, change):
    config, payload = _demo(tmp_path)
    args = SimpleNamespace(tiles=None, prepared_root=None, restart=None,
                           devices=None, outdir=tmp_path / "out", config=config)
    gate = _resident_refusal()
    if change == "fits":
        gate["refuse"] = False
    elif change == "flag":
        args.tiles = "off"
    elif change == "table":
        payload["tiles"] = {"mode": "off"}
    elif change == "domain-table":
        payload["domain"][0]["tiles"] = {"mode": "off"}
    elif change == "streamed":
        gate["phases"].streamed_forecast = True
    elif change == "host":
        gate["preparation_refusal"] = "the preparation needs more RAM"
    elif change == "no-card":
        gate["free_bytes"] = None
    elif change == "devices":
        args.devices = 2
    assert go_cli._streams_instead(args, gate, config, payload) is None
    assert args.tiles in (None, "off")


def _cards(monkeypatch, tmp_path, **options):
    """The [devices] the plan and the runner's own command get, on a configuration that names none."""
    from gpuwm import stage_cli
    text = (Path(__file__).resolve().parent / "fixtures" / "devices_hrrr_grid_admission.toml"
            ).read_text(encoding="utf-8").split("[devices]")[0]
    config = tmp_path / "experiment.toml"
    config.write_text(text, encoding="utf-8")
    bundle, told = _bundle(tmp_path), {}
    monkeypatch.setattr(runplan, "_existing_prepared_bundle", lambda plan: {**bundle, "source": "hrrr"})
    monkeypatch.setattr(runplan, "_staged_forecast", lambda command, **_: None)
    monkeypatch.setattr(runplan, "_validate_prepared_output", lambda plan, **_: None)
    monkeypatch.setattr(runplan, "_chain_render_plan", lambda *_, **__: None)
    monkeypatch.setattr(runplan, "_chain_render", lambda *_, **__: {})
    monkeypatch.setattr(stage_cli, "sim_command", lambda *_, **said: told.update(said) or ["x"] * 4)
    plan = runplan.build_plan(
        {"schema": runplan.PLAN_SCHEMA, "name": "goes-on", "route": "prepared", "config": {"path": str(config)},
         "output_root": str(tmp_path / "out"),
         "run_options": {"prepared_root": str(tmp_path / "prepared"), "wps_namelist": str(config), **options}},
        source="gpuwm go", base_dir=tmp_path, sha256="0" * 64)
    _resolution, exp, _data = runplan.resolve_plan(plan, require_inputs=False)
    runplan._existing_prepared_forecast(
        plan, config_path=config, exp=exp, run_dir=tmp_path / "out",
        observer=SimpleNamespace(arm_first_products=lambda _: None, enter_stage=lambda *_, **__: None))
    assert told.get("devices_options") == (exp.devices if exp.devices.enabled else None)
    return exp.devices


def test_a_split_run_goes_on_on_its_cards(monkeypatch, tmp_path):
    """The bundle's own configuration names no [devices]: a split run went on on one card, without a word."""
    split = DeviceOptions(count=2)
    first = _stopped_run(tmp_path / "first")
    record = first.parents[2] / "events.jsonl"
    event = json.loads(record.read_text(encoding="utf-8"))
    event["configuration"]["experiment"]["devices"] = split.to_mapping()
    record.write_text(json.dumps(event) + "\n", encoding="utf-8")
    second = _stopped_run(tmp_path / "second", restart=str(first))
    whole = _stopped_run(tmp_path / "whole")
    # Resumed once with --devices 1, it stays on one card.
    one = _stopped_run(tmp_path / "one", restart=str(first), devices=1)
    for checkpoint, cards in ((first, 2), (second, 2), (whole, 1), (one, 1)):
        assert _cards(monkeypatch, tmp_path, restart=str(checkpoint)).count == cards
        # A split launch is not masked to the freest card before its plan is read.
        assert go_cli._goes_on_over_several_cards(
            SimpleNamespace(restart=str(checkpoint)), tmp_path / "c.toml") is (cards == 2)
    assert _cards(monkeypatch, tmp_path, restart=str(first), devices=1).count == 1


def test_the_second_step_of_prepare_only_runs_on_the_cards_of_the_first(monkeypatch, tmp_path):
    root = _bundle(tmp_path)["document"].parent
    for count in (1, 2):
        go_cli._record_launch_tiles(
            root, SimpleNamespace(tiles=_exp(None).tiles, devices=DeviceOptions(count=count)), tmp_path / "c")
        assert _cards(monkeypatch, tmp_path).count == count


def test_a_composed_gfs_run_goes_on_on_its_cards(monkeypatch, tmp_path):
    """That route's events name no run options, so ``--devices`` was nowhere in its run folder."""
    run = tmp_path / "case"
    go_cli.claim_run_root({"root": run, "case_root": run, "config": tmp_path / "c.toml", "devices": {"count": 2},
                           "devices_count_override": 2})
    (run / "run").mkdir()
    checkpoint = run / "run" / "gpuwmrst_d01_2024-05-21_18_20_00__0.npz"
    checkpoint.write_bytes(b"")
    assert _cards(monkeypatch, tmp_path, restart=str(checkpoint)).count == 2
    # Stopped and resumed once more, from the record of the first resume.
    again = _stopped_run(tmp_path / "again", restart=str(checkpoint))
    assert _cards(monkeypatch, tmp_path, restart=str(again)).count == 2
    assert _cards(monkeypatch, tmp_path, restart=str(checkpoint), devices=1).count == 1

"""`gpuwm go CONFIG --restart CHECKPOINT` resumes a checkpoint `gpuwm go` wrote.

3.0.15 E2 real cases (RRFS and HRRR, 518 x 380 x 49 at 3 km): with the
configuration the run was launched with, the plain form was refused for
--prepared-root, then for --wps-namelist, and then, on HRRR, because the
user's configuration is not the experiment.toml the HRRR preparation
publishes in its bundle ("supplied experiment_config differs from the
portable source manifest"), while `go --help` said such a checkpoint
resumes from its own run folder's prepared bundle.  These tests hold the
resolution from the run's own record (`events.jsonl`), the comparison of
settings that names what differs, and the refusals it keeps.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from gpuwm import go_cli

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "simulated_radar_bands.toml"


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _settings(path: Path) -> dict:
    from gpuwm.experiment import experiment_config_document, load_experiment
    from gpuwm.runplan import _jsonable

    return json.loads(json.dumps(experiment_config_document(load_experiment(path)),
                                 default=_jsonable))


def _go_run(tmp_path: Path, monkeypatch, *, prepare_only: bool = True,
            elapsed: float = 3600.0, named: str = "prepared_root", fetch: bool = False) -> dict:
    """A go run folder as an HRRR launch leaves it, and its checkpoint."""

    case = tmp_path / "case"
    case.mkdir()
    config = case / "radar.toml"
    shutil.copyfile(EXAMPLE, config)
    folder = case / "radar-go" / "run-20261212-170000Z_i202405070000Z"
    bundle = folder / "chain" / "hrrr-root-prep"
    bundle.mkdir(parents=True)
    # The preparation's published copy: the same settings in other bytes.
    generated = bundle / "experiment.toml"
    generated.write_text("# published by the preparation\n"
                         + config.read_text(encoding="utf-8"), encoding="utf-8")
    if fetch:
        with config.open("a", encoding="utf-8") as stream:
            stream.write('\n[fetch]\nsource = "hrrr"\ncycle = "2024-05-07T00"\nhours = 2\n')
    wps = bundle / "namelist.wps"
    wps.write_text("&share\n wrf_core = 'ARW'\n/\n", encoding="utf-8")
    (bundle / "public-wrapper-result.json").write_text(json.dumps({
        "portable_bundle": {"experiment_config": str(generated),
                            "wps_namelist": str(wps),
                            "prepared_root": str(bundle)}}), encoding="utf-8")
    if prepare_only:
        (folder / "prepare-only.json").write_text(json.dumps({
            "schema": go_cli.PREPARE_ONLY_SCHEMA,
            "config": {"path": str(config), "sha256": _sha(config)},
            "prepared_root": str(bundle), "experiment_config": str(generated),
            "wps_namelist": str(wps)}), encoding="utf-8")
        forecast = folder / "forecast"
        plan_config = generated
        options = {"prepared_root": str(bundle), "wps_namelist": str(wps),
                   "restart": None}
        events = [{"event": "resolved_plan", "config_source": str(generated),
                   "config_sha256": _sha(generated), "run_options": options,
                   "configuration": {"experiment": _settings(generated)}}]
    else:
        forecast = folder
        plan_config = config
        events = [{"event": "resolved_plan", "config_source": str(config),
                   "config_sha256": _sha(config),
                   "run_options": {"prepared_root": None, "wps_namelist": None},
                   "configuration": {"experiment": _settings(config)}},
                  {"event": "stage_finished", "stage": "prepare",
                   named: str(bundle)}]
    run = forecast / "chain" / "run"
    run.mkdir(parents=True)
    (forecast / "events.jsonl").write_text(
        "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")
    checkpoint = run / "gpuwmrst_d01_2024-05-07_01_00_00__abc.npz"
    checkpoint.write_bytes(b"checkpoint")
    header = {"elapsed_seconds": elapsed, "config": {"run_seconds": 7200.0},
              "experiment_fingerprint_components": {"authority_sha256": {
                  "experiment_config": _sha(generated), "wps_namelist": _sha(wps)}}}
    monkeypatch.setattr(go_cli, "_checkpoint_header", lambda path: header,
                        raising=False)
    return {"config": config, "folder": folder, "bundle": bundle,
            "generated": generated, "wps": wps, "checkpoint": checkpoint,
            "plan_config": plan_config}


def _launch(monkeypatch, *argv) -> dict:
    """Run go's launch dispatch up to the run plan and say what it was handed."""

    from gpuwm.cli import build_parser

    seen = {}

    def registered(args, *, config, payload, plan_config=None):
        seen.update(prepared_root=args.prepared_root, wps_namelist=args.wps_namelist,
                    plan_config=plan_config, config=config,
                    bound_config=getattr(args, "bound_config", None))
        return 0

    monkeypatch.setattr(go_cli, "_registered_launch", registered)
    args = build_parser().parse_args(["go", *map(str, argv)])
    assert go_cli._go_launch(args) == 0
    return seen


@pytest.mark.parametrize("prepare_only", (True, False))
def test_the_plain_form_resumes_with_the_launched_config(tmp_path, monkeypatch,
                                                         prepare_only):
    run = _go_run(tmp_path, monkeypatch, prepare_only=prepare_only)
    seen = _launch(monkeypatch, run["config"], "--restart", run["checkpoint"])
    assert Path(seen["prepared_root"]) == run["bundle"]
    assert Path(seen["wps_namelist"]) == run["wps"]
    # The run plan binds the bundle's own published config, not the user's.
    assert Path(seen["plan_config"]) == run["generated"]


@pytest.mark.parametrize("explicit_wps", (True, False))
def test_a_start_prepared_during_a_forecast_accepts_the_case_with_fetch(tmp_path, monkeypatch,
                                                                       explicit_wps):
    run = _go_run(tmp_path, monkeypatch, prepare_only=False, fetch=True)
    args = ["--prepared-root", run["bundle"]]
    if explicit_wps:
        args += ["--wps-namelist", run["wps"]]
    seen = _launch(monkeypatch, run["config"], *args)
    assert seen["plan_config"] == run["generated"]
    assert seen["wps_namelist"] == run["wps"]
    # A different physics choice must never be silently replaced with the
    # prepared file. The bundle's own immutable inputs remain authoritative.
    case = run["config"]
    case.write_text(case.read_text(encoding="utf-8").replace("epssm = 0.5", "epssm = 0.31"),
                    encoding="utf-8")
    with pytest.raises(go_cli.GoRefusal, match="was prepared from"):
        _launch(monkeypatch, case, *args)


def test_the_same_case_does_not_bind_an_unrelated_prepared_root(tmp_path, monkeypatch):
    run = _go_run(tmp_path, monkeypatch, prepare_only=False, fetch=True)
    events = run["folder"] / "events.jsonl"
    launch, stage = map(json.loads, events.read_text(encoding="utf-8").splitlines())
    stage["prepared_root"] = str(run["folder"] / "chain" / "another")
    events.write_text(json.dumps(launch) + "\n" + json.dumps(stage) + "\n", encoding="utf-8")
    seen = _launch(monkeypatch, run["config"], "--prepared-root", run["bundle"])
    assert seen["plan_config"] is None and seen["wps_namelist"] is None


@pytest.mark.parametrize("named", ("prepared_root", "hierarchy_root"))
def test_a_nested_run_resumes_under_the_file_its_forecast_ran(tmp_path, monkeypatch, named):
    """Before: a resumed HRRR nest took its bundle's experiment.toml, written from the WRF namelists, and was
    refused for the birth of its nest ("these identity fields differ: spawn") or lost its cards.

    ``hierarchy_root`` is what the record says where the preparation was finished before the forecast began: that run
    was refused for a --prepared-root it had named (3.1.4)."""
    run = _go_run(tmp_path, monkeypatch, prepare_only=False, named=named)
    (run["bundle"] / "public-wrapper-result.json").unlink()
    (run["bundle"] / "receipt.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(go_cli, "_checkpoint_header", lambda path: {
        "elapsed_seconds": 3600.0, "config": {"run_seconds": 7200.0}})
    seen = _launch(monkeypatch, run["config"], "--restart", run["checkpoint"])
    assert Path(seen["prepared_root"]) == run["bundle"]
    assert Path(seen["plan_config"]) == run["config"]
    text = run["config"].read_text(encoding="utf-8")
    (run["folder"] / "run-config.toml").write_text(text, encoding="utf-8")
    run["config"].write_text(text.replace("epssm = 0.5", "epssm = 0.31"), encoding="utf-8")
    with pytest.raises(go_cli.GoRefusal, match=r"epssm: the run had 0\.5"):
        _launch(monkeypatch, run["config"], "--restart", run["checkpoint"])


def test_the_explicit_form_with_the_launched_config_binds_the_same(tmp_path, monkeypatch):
    run = _go_run(tmp_path, monkeypatch)
    seen = _launch(monkeypatch, run["config"], "--restart", run["checkpoint"],
                   "--prepared-root", run["bundle"], "--wps-namelist", run["wps"])
    assert Path(seen["plan_config"]) == run["generated"]
    assert Path(seen["wps_namelist"]) == run["wps"]


def test_a_comment_is_not_a_difference(tmp_path, monkeypatch):
    run = _go_run(tmp_path, monkeypatch)
    run["config"].write_text("# my run\n" + run["config"].read_text(encoding="utf-8"),
                             encoding="utf-8")
    seen = _launch(monkeypatch, run["config"], "--restart", run["checkpoint"])
    assert Path(seen["plan_config"]) == run["generated"]


@pytest.mark.parametrize("old, new", [
    ("run_seconds = 7200.0", "run_seconds = 10800.0"), ("time_step = 12", "time_step = 8")])
def test_a_setting_a_restart_may_change_runs_on(tmp_path, monkeypatch, old, new):
    """Breakage: a run its step made unstable was refused at a shorter one."""
    run = _go_run(tmp_path, monkeypatch)
    text = run["config"].read_text(encoding="utf-8")
    assert old in text
    run["config"].write_text(text.replace(old, new), encoding="utf-8")
    seen = _launch(monkeypatch, run["config"], "--restart", run["checkpoint"])
    assert Path(seen["plan_config"]) == run["config"]
    assert Path(seen["bound_config"]) == run["generated"]
    assert Path(seen["prepared_root"]) == run["bundle"]


def test_a_changed_setting_is_refused_by_name(tmp_path, monkeypatch):
    run = _go_run(tmp_path, monkeypatch)
    text = run["config"].read_text(encoding="utf-8")
    run["config"].write_text(text.replace("epssm = 0.5", "epssm = 0.31"), encoding="utf-8")
    with pytest.raises(go_cli.GoRefusal, match=r"epssm: the run had 0\.5"):
        _launch(monkeypatch, run["config"], "--restart", run["checkpoint"])


def test_an_edited_bundle_authority_is_refused_by_name(tmp_path, monkeypatch):
    run = _go_run(tmp_path, monkeypatch)
    run["wps"].write_text("&share\n wrf_core = 'NMM'\n/\n", encoding="utf-8")
    with pytest.raises(go_cli.GoRefusal, match="digests the checkpoint recorded"):
        _launch(monkeypatch, run["config"], "--restart", run["checkpoint"])


def test_the_last_checkpoint_says_how_to_keep_more(tmp_path, monkeypatch):
    run = _go_run(tmp_path, monkeypatch, elapsed=7200.0)
    with pytest.raises(go_cli.GoRefusal, match="--keep-checkpoints 0"):
        _launch(monkeypatch, run["config"], "--restart", run["checkpoint"])


def test_another_bundle_is_left_to_the_run_plan(tmp_path, monkeypatch):
    run = _go_run(tmp_path, monkeypatch)
    other = tmp_path / "other-bundle"
    other.mkdir()
    seen = _launch(monkeypatch, run["config"], "--restart", run["checkpoint"],
                   "--prepared-root", other)
    assert Path(seen["prepared_root"]) == other
    assert seen["plan_config"] is None and seen["wps_namelist"] is None


def test_the_restart_help_says_how_to_keep_more_checkpoints():
    from gpuwm.cli import build_parser

    parser = build_parser()
    go = next(action for action in parser._subparsers._group_actions[0].choices.values()
              if action.prog.endswith(" go"))
    text = " ".join(next(action.help for action in go._actions
                         if "--restart" in action.option_strings).split())
    assert "--keep-checkpoints" in text


@pytest.mark.parametrize("given, said", [("chain/run", "is a folder"), ("chain/run/gone.npz", "does not exist")])
def test_a_restart_that_is_no_file_is_said_and_answered_with_resume(tmp_path, monkeypatch, given, said):
    """Both were answered with "needs run_options.prepared_root", for a flag that would not have helped."""
    run = _go_run(tmp_path, monkeypatch, prepare_only=False)
    with pytest.raises(go_cli.GoRefusal, match=said) as refused:
        _launch(monkeypatch, run["config"], "--restart", run["folder"] / given)
    assert "gpuwm resume " in str(refused.value)

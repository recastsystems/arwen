"""`gpuwm go CONFIG --prepare-only`, then `gpuwm go CONFIG`, into one --outdir.

The 3.0.8 usability round found the documented two-step broken on its second
step: `gpuwm go run.toml --prepare-only --outdir out --run-stamp off` and then
`gpuwm go run.toml --outdir out --run-stamp off` was refused ("out/authority
already exists"), and the GFS route printed no next command after its
preparation while another route did.  These hold the fix: every
--prepare-only route ends in one place that records the preparation and names
the next command, and the next launch of the same configuration into the same
folder forecasts that preparation; another configuration there is refused by
name.

CPU-only: every stage process is doubled, as in test_go_chain_events.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import gpuwm.capabilities as capabilities
import gpuwm.go_cli as go_cli
from gpuwm import runplan
from gpuwm.cli import main
from test_go_chain import _a_card_whose_free_vram_this_file_decides  # noqa: F401  (fixture)
from test_go_chain_events import (  # noqa: F401  (fixtures)
    _a_gpu_runtime_this_file_decides, _a_renderer_catalog_this_file_decides,
    _run_a_chain, gfs_config, staged_geog)
from test_go_prepare_only import _hrrr_config


class _Launched(Exception):
    """The second step reached a launch; ``args`` is what it was handed."""

    def __init__(self, args, plan_config):
        super().__init__("launched")
        self.launch, self.plan_config = args, plan_config


def _capture_launch(monkeypatch):
    def registered(args, *, config, payload, plan_config=None):
        raise _Launched(args, plan_config)

    def chain(*_args, **_kwargs):
        raise AssertionError("the second step ran the whole chain again")

    monkeypatch.setattr(go_cli, "_registered_launch", registered)
    monkeypatch.setattr(go_cli, "_go_prepared_main", chain)
    monkeypatch.setattr(capabilities, "require_for_command", lambda *a, **k: None)
    monkeypatch.setattr(go_cli, "_require_forecast_device", lambda: None)


def _second_step(argv):
    try:
        main(["go", *argv])
    except _Launched as launched:
        return launched
    raise AssertionError("the second step launched nothing")


def _gfs_prepare_only(tmp_path, monkeypatch, gfs_config, staged_geog, *stamp):
    rc, root = _run_a_chain(tmp_path, monkeypatch, gfs_config, staged_geog,
                            early_render=False,
                            extra_argv=("--prepare-only", *stamp))
    assert rc == 0
    return tmp_path / "go", root


def test_the_gfs_route_names_the_next_command_and_the_next_go_resumes(
        tmp_path, monkeypatch, gfs_config, staged_geog, capsys):
    out, root = _gfs_prepare_only(tmp_path, monkeypatch, gfs_config,
                                  staged_geog, "--run-stamp", "off")
    said = capsys.readouterr()
    assert json.loads(said.out.strip().splitlines()[-1])["status"] == "PREPARED"
    # The next command is the same launch without --prepare-only.
    assert "next:" in said.err
    command = said.err.split("next:", 1)[1].strip().splitlines()[0]
    assert command.startswith("gpuwm go ")
    assert "--prepare-only" not in command
    assert "--run-stamp off" in command and str(out).replace("\\", "/") in command
    assert root == out and (out / go_cli.PREPARE_ONLY_RECORD).is_file()

    _capture_launch(monkeypatch)
    launched = _second_step([str(gfs_config), "--outdir", str(out),
                             "--geog-root", str(staged_geog), "--run-stamp", "off"])
    assert Path(launched.launch.prepared_root) == (out / "prepared").resolve()
    # A fresh folder beside the preparation, never the bundle's own.
    assert Path(launched.launch.outdir) == out / go_cli.RESUMED_FORECAST_DIR
    assert "resuming the --prepare-only preparation" in capsys.readouterr().out


def test_a_stamped_preparation_is_resumed_from_the_case_folder(
        tmp_path, monkeypatch, gfs_config, staged_geog, capsys):
    out, root = _gfs_prepare_only(tmp_path, monkeypatch, gfs_config, staged_geog)
    capsys.readouterr()
    assert root.parent == out and root.name.startswith("run-")
    _capture_launch(monkeypatch)
    launched = _second_step([str(gfs_config), "--outdir", str(out),
                             "--geog-root", str(staged_geog)])
    assert Path(launched.launch.prepared_root) == (root / "prepared").resolve()
    assert Path(launched.launch.outdir) == root / go_cli.RESUMED_FORECAST_DIR


def test_another_configuration_in_that_folder_is_refused_by_name(
        tmp_path, monkeypatch, gfs_config, staged_geog, capsys):
    out, _root = _gfs_prepare_only(tmp_path, monkeypatch, gfs_config,
                                   staged_geog, "--run-stamp", "off")
    capsys.readouterr()
    other = tmp_path / "other.toml"
    other.write_text(Path(gfs_config).read_text(encoding="utf-8")
                     + "\n# edited after the preparation\n", encoding="utf-8")
    _capture_launch(monkeypatch)
    rc = main(["go", str(other), "--outdir", str(out),
               "--geog-root", str(staged_geog), "--run-stamp", "off"])
    err = capsys.readouterr().err
    assert rc != 0
    assert "holds the --prepare-only preparation of" in err
    assert "is not that configuration" in err


def test_a_preparation_a_forecast_has_used_is_not_resumed_again(
        tmp_path, monkeypatch, gfs_config, staged_geog, capsys):
    out, root = _gfs_prepare_only(tmp_path, monkeypatch, gfs_config, staged_geog)
    capsys.readouterr()
    (root / go_cli.RESUMED_FORECAST_DIR).mkdir()
    _capture_launch(monkeypatch)
    monkeypatch.setattr(go_cli, "_go_prepared_main",
                        lambda args, **_k: (_ for _ in ()).throw(
                            _Launched(args, None)))
    launched = _second_step([str(gfs_config), "--outdir", str(out),
                             "--geog-root", str(staged_geog)])
    # The ordinary chain, in a new run folder of its own.
    assert getattr(launched.launch,"prepared_root", None) is None


def test_the_native_source_route_ends_in_the_same_place(tmp_path, monkeypatch, capsys):
    """The HRRR (and staged) route's --prepare-only: same record, same next step."""

    monkeypatch.setenv("GPUWM_NO_LOCAL_GPU", "1")

    def chain(plan, *, config_path, exp, observer, run_dir, prepare_only):
        prepared = run_dir / "chain" / "prep"
        prepared.mkdir(parents=True)
        return {"prepared_root": str(prepared), "experiment_config": str(config_path),
                "wps_namelist": None, "forecast_started": False}

    monkeypatch.setattr(runplan, "_hrrr_chain", chain)
    config = _hrrr_config(tmp_path)
    out = tmp_path / "out"
    assert main(["go", str(config), "--prepare-only", "--outdir", str(out),
                 "--run-stamp", "off"]) == 0
    said = capsys.readouterr()
    assert json.loads(said.out.strip().splitlines()[-1])["status"] == "PREPARED"
    assert "next:" in said.err and "--prepare-only" not in said.err.split("next:", 1)[1]

    _capture_launch(monkeypatch)
    launched = _second_step([str(config), "--outdir", str(out), "--run-stamp", "off"])
    assert Path(launched.launch.prepared_root) == (out / "chain" / "prep").resolve()
    assert Path(launched.launch.outdir) == out / go_cli.RESUMED_FORECAST_DIR
    assert launched.plan_config == config.resolve()


def test_a_native_preparation_named_by_its_folder_is_bound_as_it_was_prepared(tmp_path, monkeypatch, capsys):
    """--prepared-root of an HRRR --prepare-only run asked for the namelist the run
    names, then refused the very configuration that prepared it."""

    monkeypatch.setenv("GPUWM_NO_LOCAL_GPU", "1")
    config = _hrrr_config(tmp_path)

    def chain(plan, *, config_path, exp, observer, run_dir, prepare_only):
        prepared = run_dir / "chain" / "hrrr-root-prep"
        prepared.mkdir(parents=True)
        # The bundle binds a published copy, not the user's own bytes.
        published = prepared / "experiment.toml"
        published.write_text("# published\n" + config.read_text(encoding="utf-8"), encoding="utf-8")
        (prepared / "namelist.wps").write_text("&share\n/\n", encoding="utf-8")
        return {"prepared_root": str(prepared), "experiment_config": str(published),
                "wps_namelist": str(prepared / "namelist.wps"), "forecast_started": False}

    monkeypatch.setattr(runplan, "_hrrr_chain", chain)
    out = tmp_path / "out"
    assert main(["go", str(config), "--prepare-only", "--outdir", str(out), "--run-stamp", "off"]) == 0
    prepared = (out / "chain" / "hrrr-root-prep").resolve()
    _capture_launch(monkeypatch)
    again = [str(config), "--prepared-root", str(prepared), "--outdir", str(tmp_path / "forecast")]
    launched = _second_step(again)
    assert launched.plan_config == prepared / "experiment.toml"
    assert Path(launched.launch.wps_namelist) == prepared / "namelist.wps"

    # A setting only the forecast reads is taken; the bundle stays bound to its own copy.
    text = config.read_text(encoding="utf-8")
    monkeypatch.setattr("gpuwm.branch.is_branch_of", lambda new, bound: "# longer" in Path(new).read_text())
    config.write_text(text + "# longer\n", encoding="utf-8")
    launched = _second_step(again)
    assert launched.plan_config == config.resolve()
    assert Path(launched.launch.bound_config) == prepared / "experiment.toml"
    # Any other edit is refused by name.
    config.write_text(text + "# another\n", encoding="utf-8")
    capsys.readouterr()
    assert main(["go", *again]) != 0
    assert "is not that configuration" in " ".join(capsys.readouterr().err.split())


NEST = """
[[domain]]
grid_id = 2
parent_id = 1
parent_grid_ratio = 3
parent_time_step_ratio = 3
history_interval_s = 3600.0
i_parent_start = 800
j_parent_start = 500
nx = 150
ny = 150
"""


def _prepare_with_its_own_file(tmp_path, monkeypatch, *, namelist=True, nest=""):
    """A --prepare-only run that records the launched file itself (RRFS, RAP; an HRRR tree names no namelist)."""

    monkeypatch.setenv("GPUWM_NO_LOCAL_GPU", "1")
    config = _hrrr_config(tmp_path)
    if nest:
        config.write_text(config.read_text(encoding="utf-8") + nest, encoding="utf-8")

    def chain(plan, *, config_path, exp, observer, run_dir, prepare_only):
        prepared = run_dir / "chain" / "prep"
        prepared.mkdir(parents=True)
        wps = run_dir / "chain" / "namelist.wps"
        wps.write_text("&share\n/\n", encoding="utf-8")
        return {"prepared_root": str(prepared), "experiment_config": str(config_path),
                "wps_namelist": str(wps) if namelist else None, "forecast_started": False}

    monkeypatch.setattr(runplan, "_hrrr_chain", chain)
    out = tmp_path / "out"
    assert main(["go", str(config), "--prepare-only", "--outdir", str(out), "--run-stamp", "off"]) == 0
    _capture_launch(monkeypatch)
    prepared = (out / "chain" / "prep").resolve()
    return config, out, [str(config), "--prepared-root", str(prepared), "--outdir", str(tmp_path / "forecast")]


def test_a_preparation_that_binds_the_launched_file_is_bound_to_it_as_it_was(tmp_path, monkeypatch, capsys):
    config, out, again = _prepare_with_its_own_file(tmp_path, monkeypatch)
    launched = _second_step(again)
    assert launched.plan_config == config.resolve()
    assert Path(launched.launch.wps_namelist) == out.resolve() / "chain" / "namelist.wps"

    before = config.read_bytes()
    monkeypatch.setattr("gpuwm.branch.is_branch_of", lambda new, bound: (
        "# longer" in Path(new).read_text() and Path(bound).read_bytes() == before))
    config.write_bytes(before + b"# longer\n")
    launched = _second_step(again)
    assert launched.plan_config == config.resolve()
    assert Path(launched.launch.bound_config).read_bytes() == before
    config.write_bytes(before + b"# another\n")
    capsys.readouterr()
    assert main(["go", *again]) != 0
    assert "is not that configuration" in " ".join(capsys.readouterr().err.split())


@pytest.mark.parametrize("namelist", [True, False], ids=["staged", "hrrr"])
def test_a_prepared_tree_still_runs_the_configuration_it_is_handed(tmp_path, monkeypatch, namelist):
    """The tree runner reads any configuration its caches fit; no digest binds one to the bundle."""

    config, _out, again = _prepare_with_its_own_file(tmp_path, monkeypatch, namelist=namelist, nest=NEST)
    config.write_text(config.read_text(encoding="utf-8") + "# another\n", encoding="utf-8")
    launched = _second_step(again)
    assert launched.plan_config is None
    assert getattr(launched.launch, "bound_config", None) is None


def test_a_preparation_a_chain_hosts_names_no_second_next_step(tmp_path, monkeypatch, capsys):
    """Under `gpuwm go --prepare-only` the staged route's preparer printed its own
    `gpuwm sim` handoff beside the chain's; the chain names the one next command."""

    from types import SimpleNamespace

    from gpuwm import prep_output, stage_cli

    args = SimpleNamespace(output_root=str(tmp_path / "prepared"), explain=False)
    monkeypatch.setattr(prep_output, "forecast_command", lambda _args: "gpuwm sim PREPARED")
    monkeypatch.setattr(stage_cli, "missing_forecast_runners", lambda: [])
    assert prep_output.run_preparation(args, lambda: 0) == 0
    assert "Run the forecast" in capsys.readouterr().out
    with prep_output.hosted_by_chain():
        assert prep_output.run_preparation(args, lambda: 0) == 0
    said = capsys.readouterr().out
    assert "prep: complete" in said and "Run the forecast" not in said


@pytest.mark.parametrize("flag", ["--prepared-root", "--restart", "--wps-namelist"])
def test_an_explicit_input_flag_is_left_as_given(tmp_path, flag):
    import argparse

    args = argparse.Namespace(prepared_root=None, restart=None, wps_namelist=None,
                              outdir=str(tmp_path), run_stamp="off")
    setattr(args, flag[2:].replace("-", "_"), str(tmp_path / "given"))
    assert go_cli._resume_prepare_only(args, tmp_path / "x.toml") is None

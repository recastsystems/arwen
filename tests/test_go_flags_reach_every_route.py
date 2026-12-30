"""What `gpuwm go` is told on its command line reaches the run, whichever source route the config takes."""

from __future__ import annotations

import shlex
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

from gpuwm import go_cli, runplan
from gpuwm.cli import main

ROOT = Path(__file__).resolve().parents[1]


def _config(folder: Path) -> Path:
    head, _, _ = (ROOT / "configs/recipes/hrrr_v4_gsd41.toml").read_text(encoding="utf-8").partition("[fetch]")
    path = folder / "area.toml"
    path.write_text(head + '[fetch]\nsource = "hrrr"\ncycle = "2026-10-02T21"\nhours = 2\ncadence = 1\n',
                    encoding="utf-8")
    return path


@pytest.fixture
def plans(monkeypatch):
    """The run plans a dry run builds; no geography, card or network is asked."""

    built, real = [], runplan.build_plan

    def record(raw, **kwargs):
        built.append(real(raw, **kwargs))
        return built[-1]

    monkeypatch.setenv("GPUWM_NO_LOCAL_GPU", "1")
    monkeypatch.setattr(runplan, "build_plan", record)
    monkeypatch.setattr(go_cli, "geography_or_refuse", lambda root, *args, **kwargs: Path(root))
    monkeypatch.setattr(go_cli, "_archive_dry_readiness", lambda *args, **kwargs: None)
    return built


def test_an_hrrr_run_publishes_where_and_how_it_was_told(tmp_path, plans):
    assert main(["go", str(_config(tmp_path)), "--dry-run", "--publish-root", str(tmp_path / "web"),
                 "--publish-cmd", "deliver now"]) == 0
    assert plans[-1].run_options["publish_root"] == str((tmp_path / "web").resolve())
    assert plans[-1].run_options["publish_cmd"] == "deliver now"


def test_an_hrrr_run_told_to_wait_for_its_cycle_has_its_fetch_wait(tmp_path, plans):
    """The fetch refused the cycle and named --wait-for-cycle, the flag the command had carried."""

    assert main(["go", str(_config(tmp_path)), "--dry-run", "--wait-for-cycle"]) == 0
    hints = runplan._pinned_fetch_hints(plans[-1], {"source": "hrrr", "cycle": "2026-10-02T21", "hours": 2})
    arguments = runplan._fetch_arguments_from_hints(hints, out=tmp_path)
    assert "--wait-for-cycle" in arguments
    assert runplan._parse_fetch_arguments(arguments).wait_for_cycle is True


def test_a_plain_hrrr_run_does_not_wait_for_a_far_cycle(tmp_path, plans):
    assert main(["go", str(_config(tmp_path)), "--dry-run"]) == 0
    assert "wait_for_cycle" not in runplan._pinned_fetch_hints(plans[-1], {"source": "hrrr"})


@pytest.mark.parametrize("flags", [("--hours", "1"), ("--hours", "3"), ("--spacing-km", "1"), ("--levels", "60"),
                                   ("--extent-km", "300"), ("--history-interval", "901")])
def test_a_domain_flag_beside_a_config_that_says_otherwise_is_refused(tmp_path, plans, capsys, flags):
    """`gpuwm go CONFIG --hours 1` ran the configuration's own length without a word; --history-interval
    was refused with "This source has no generated-member launch contract"."""

    assert main(["go", str(_config(tmp_path)), "--dry-run", *flags]) == 2
    assert " ".join(flags) + " (CONFIG says it in " in capsys.readouterr().err
    assert not plans


def test_a_domain_flag_that_repeats_the_config_passes(tmp_path, plans):
    config = _config(tmp_path)
    frames = {f"{domain['history_interval_s']:g}" for domain in tomllib.loads(config.read_text())["domain"]}
    assert len(frames) == 1
    assert main(["go", str(config), "--dry-run", "--hours", "2", "--history-interval", *frames]) == 0
    assert plans


def test_a_dry_run_prints_the_run_it_previewed(tmp_path, plans, capsys):
    """The printed command lacked every flag of this one but --outdir, and named a copy of the configuration."""

    config = _config(tmp_path)
    typed = ["go", str(config), "--outdir", str(tmp_path / "runs"), "--cycle", "2026-10-03T00", "--whole-cycle",
             "--no-verify-visuals", "--keep-checkpoints", "0"]
    assert main([*typed, "--dry-run"]) == 0
    run = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("Run: "))
    assert shlex.split(run.removeprefix("Run: ")) == ["gpuwm", *typed]


@pytest.mark.parametrize("more", [(), ("--prepare-only",)])
def test_a_separate_start_analysis_an_hrrr_run_would_not_read_is_refused(tmp_path, plans, capsys, more):
    """The run started from HRRR's own analysis, and the one it was given was read by nothing."""

    analysis = tmp_path / "analysis.json"
    analysis.write_text("{}", encoding="utf-8")
    assert main(["go", str(_config(tmp_path)), "--dry-run", "--initial-inputs", str(analysis), *more]) == 2
    assert "--initial-inputs is read where a mapped source is prepared" in capsys.readouterr().err


def _members(tmp_path, monkeypatch, **flags):
    """The configuration the members of one launch are planned from."""

    planned = []
    monkeypatch.setattr(go_cli, "_hydro_cycle_applied", lambda args: None)
    monkeypatch.setattr("gpuwm.ensemble.recipe_door.run_recipe_ensemble",
                        lambda args, *a, **k: planned.append(tomllib.loads(Path(args.config).read_text())) or 0)
    args = SimpleNamespace(config=_config(tmp_path), outdir=tmp_path / "runs", **flags)
    assert go_cli._go_recipe(args, None) == 0
    return planned[0]


@pytest.mark.parametrize("flag,value,holds", [
    ("lake_ice", "wps", lambda raw: raw["ingest"]["lake_ice"] == "wps"),
    ("lake_state", "forcing", lambda raw: all(d["lake_state_source"] == "forcing" for d in raw["domain"])),
    ("nudging", "spectral", lambda raw: raw["nudging"]["mode"] == "spectral")])
def test_the_members_are_planned_from_the_settings_on_the_command_line(tmp_path, monkeypatch, flag, value, holds):
    """`gpuwm go CONFIG --members 2 --lake-ice wps` ran every member with the configuration's own lake ice."""

    assert holds(_members(tmp_path, monkeypatch, **{flag: value}))


def test_a_start_change_no_member_would_take_is_refused(tmp_path, monkeypatch):
    with pytest.raises(go_cli.GoRefusal, match="does not use --initial-inputs, --storm-merge"):
        _members(tmp_path, monkeypatch, initial_inputs=tmp_path / "a.json", storm_merge="hrrr", vortex_init="off")


def test_nudged_members_are_fetched_whole_before_they_are_prepared(tmp_path, monkeypatch):
    """The preparation of a nudged member refuses a window that is still being posted, after its first download."""

    postings = []
    monkeypatch.setattr(go_cli, "_hydro_cycle_applied", lambda args: None)
    monkeypatch.setattr("gpuwm.ensemble.recipe_door.run_recipe_ensemble",
                        lambda args, *a, options, **k: postings.append(options) or 0)
    for nudging in (None, "spectral"):
        args = SimpleNamespace(config=_config(tmp_path), outdir=tmp_path / "runs", nudging=nudging)
        assert go_cli._go_recipe(args, None) == 0
    assert postings == [{}, {"as_posted": False}]


@pytest.mark.parametrize("flags", [("--wind-amplitude", "2.0"), ("--physics-arms", "all"), ("--no-surface-fill",),
                                   ("--max-lag-hours", "6"), ("--ensemble-seed", "7")])
def test_an_ensemble_word_beside_a_config_of_one_forecast_is_refused(tmp_path, plans, capsys, flags):
    """Only go's own ensemble ladder reads these; one forecast ran as if they had not been typed."""

    assert main(["go", str(_config(tmp_path)), "--dry-run", *flags]) == 2
    said = capsys.readouterr().err
    assert " ".join(flags) in said and "--members N" in said
    assert not plans


def test_an_era5_provider_beside_a_config_is_refused_unless_the_config_names_it(tmp_path, plans, capsys):
    config = _config(tmp_path)
    assert main(["go", str(config), "--dry-run", "--era5-provider", "cds"]) == 2
    assert "--era5-provider cds" in capsys.readouterr().err
    from types import SimpleNamespace

    from gpuwm.go_cli import GoRefusal, _refuse_unread_ensemble_words
    era5 = tmp_path / "era5.toml"
    era5.write_text('[fetch]\nsource = "era5"\nera5_provider = "arco"\n', encoding="utf-8")
    args = SimpleNamespace(config=era5, _launch_config=era5, era5_provider="arco")
    _refuse_unread_ensemble_words(args, None)
    args.era5_provider = "cds"
    with pytest.raises(GoRefusal, match='era5_provider = "cds" in its'):
        _refuse_unread_ensemble_words(args, None)
    era5.write_text('[fetch]\nsource = "era5"\n', encoding="utf-8")    # reads the CDS
    _refuse_unread_ensemble_words(args, None)


def test_ensemble_words_at_their_defaults_ask_for_nothing(tmp_path, plans):
    assert main(["go", str(_config(tmp_path)), "--dry-run", "--physics-arms", "fill", "--max-lag-hours", "12"]) == 0
    assert plans


def test_a_time_lagged_recipe_keeps_its_oldest_lag_and_refuses_the_ladders_other_words(tmp_path):
    from types import SimpleNamespace

    from gpuwm.go_cli import GoRefusal, _refuse_unread_ensemble_words
    config = _config(tmp_path)
    args = SimpleNamespace(config=config, _launch_config=config, max_lag_hours=6)
    _refuse_unread_ensemble_words(args, object())
    args.ensemble_seed = 3
    with pytest.raises(GoRefusal, match="its own recipe"):
        _refuse_unread_ensemble_words(args, object())
    args._ladder_planned = True
    _refuse_unread_ensemble_words(args, object())


def test_stages_shows_an_hrrr_run_its_fetch_and_says_what_has_no_command(tmp_path, plans, capsys):
    """Only the GFS chain read --stages; every other source's preview said nothing about them."""

    config = _config(tmp_path)
    assert main(["go", str(config), "--dry-run", "--stages", "--whole-cycle"]) == 0
    said = capsys.readouterr().out
    fetch = shlex.split(said.split("1. fetch\n", 1)[1].splitlines()[0])
    assert fetch[1:4] == ["-m", "gpuwm.cli", "fetch"]
    from gpuwm.cli import build_parser
    asked = build_parser().parse_args(fetch[3:])
    assert (asked.source, asked.cycle, asked.hours, asked.as_posted) == ("hrrr", "2026-10-02T21", 2, False)
    assert str(asked.out) == plans[-1].run_options["data_dir"]
    assert "prepare, forecast, render: go runs these itself" in said and "Add --prepare-only" in said
    assert main(["go", str(config), "--dry-run"]) == 0
    assert "1. fetch" not in capsys.readouterr().out
    assert main(["go", str(config), "--dry-run", "--stages", "--prepare-only"]) == 0
    assert "fetch, prepare: go runs these itself" in capsys.readouterr().out

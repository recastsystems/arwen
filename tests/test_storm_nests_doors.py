"""``[storm_nests]`` at every door that reads a configuration, and the choices that were fixed.

Only ``gpuwm go`` wrote the nests out; ``gpuwm check``, ``run``, ``static``, ``ingest``, ``prep`` and ``sim``
refused the table as one they do not know.  How far a nest looks, how far it may jump, its shape, its time step and
its physics were numbers in the code.
"""
import hashlib
import json
from pathlib import Path

import pytest

from gpuwm import cli, storm_nests
from gpuwm.config_authority import read_config_tables
from test_storm_nests import _recipe


def _expand(extra=""):
    return storm_nests.expand(_recipe("[storm_nests]\nslots = 1\n" + extra))[0]["domain"]


def _load(domains, raw=None):
    from gpuwm.domain_wizard import experiment_from_text
    doc = {**_recipe(), "domain": domains}
    return experiment_from_text(storm_nests._emit(doc), source="doors.toml")


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "storm.toml"
    path.write_text(storm_nests._emit(_recipe("[storm_nests]\nslots = 2\n")), encoding="utf-8")
    return path


def test_the_copy_has_the_nests_and_the_file_stays_as_it_was(config, tmp_path):
    before, said = config.read_bytes(), []
    copy = storm_nests.for_door(config, tmp_path / "out", say=said.append)
    assert copy == tmp_path / "out" / "storm-nests" / "storm.toml" and config.read_bytes() == before
    tables = read_config_tables(copy)
    assert "storm_nests" not in tables and len(tables["domain"]) == 3
    assert "2 automatic" in said[0] and str(copy) in said[0]
    from gpuwm.experiment import load_experiment
    assert len(load_experiment(copy).domains) == 3


@pytest.mark.parametrize("command", ["static", "ingest"])
def test_a_command_for_one_grid_reads_the_grid_without_its_nests(config, tmp_path, monkeypatch, capsys, command):
    """Both ended with "declares 3 domains; the Task-2 runtime integrates a single domain"."""
    from types import SimpleNamespace
    from gpuwm.experiment import load_experiment
    from gpuwm.runtime import single_domain

    copy = cli._with_storm_nests(SimpleNamespace(command=command, config=config, outdir=tmp_path / "out"))
    assert single_domain(load_experiment(copy)).grid_id == 1
    assert "own grid" in capsys.readouterr().err
    # The terrain of that grid is the run's.
    run = cli._with_storm_nests(SimpleNamespace(command="run", config=config, outdir=tmp_path / "run"))
    alone, tree = read_config_tables(copy), read_config_tables(run)
    assert alone["static"] == tree["static"] and alone["domain"][0] == tree["domain"][0] and len(tree["domain"]) == 3


def test_a_configuration_without_the_table_is_read_where_it_is(tmp_path):
    path = tmp_path / "plain.toml"
    path.write_text(storm_nests._emit(_recipe()), encoding="utf-8")
    assert storm_nests.for_door(path, tmp_path / "out") == path == storm_nests.prepared_copy(path, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_check_takes_the_table(config, capsys):
    assert cli.main(["check", str(config), "--vram-gib", "192", "--free-gib", "192"]) == 0
    said = capsys.readouterr()
    assert "does not have a table" not in said.err and "(3 domains)" in said.out


def test_a_table_that_cannot_be_written_out_is_a_sentence_and_not_a_trace(tmp_path, capsys):
    path = tmp_path / "bad.toml"
    path.write_text(storm_nests._emit(_recipe("[storm_nests]\nslots = 1\ndx_km = 0.7\n")), encoding="utf-8")
    assert cli.main(["check", str(path)]) == 2
    assert "dx_km = 0.7 is not a whole fraction" in capsys.readouterr().err


def test_a_run_that_goes_on_keeps_its_number_of_automatic_slots(tmp_path, monkeypatch):
    path = tmp_path / "auto.toml"
    path.write_text(storm_nests._emit(_recipe('[storm_nests]\nslots = "auto"\n')), encoding="utf-8")
    monkeypatch.setattr(storm_nests, "slot_bytes", lambda raw, options: 2**30)
    free = {"bytes": 64 * 2**30}
    monkeypatch.setattr(storm_nests, "card_free_bytes", lambda vram_gib=None: free["bytes"])
    first = storm_nests.for_door(path, tmp_path / "out")
    count, text = len(read_config_tables(first)["domain"]), first.read_text(encoding="utf-8")
    assert count > 2
    free["bytes"] = 0                              # the card is full now
    assert storm_nests.for_door(path, tmp_path / "out", again=True).read_text(encoding="utf-8") == text
    assert len(read_config_tables(storm_nests.for_door(path, tmp_path / "new"))["domain"]) < count


def test_the_forecast_takes_the_copy_its_preparation_was_made_from(config, tmp_path):
    root = tmp_path / "prepared"
    with pytest.raises(storm_nests.StormNestsRefusal, match="was not prepared from it"):
        storm_nests.prepared_copy(config, root)
    made = storm_nests.for_door(config, storm_nests.prepared_folder(root))
    text = made.read_bytes()
    assert storm_nests.prepared_copy(config, root) == made and made.read_bytes() == text


def test_the_choices_have_the_values_they_had():
    slot = _expand()[1]
    follow = slot["follow"]
    assert (follow["search_margin_cells"], follow["min_shift_cells"], follow["max_shift_cells"],
            follow["min_overlap_fraction"], follow["cooldown_seconds"]) == (12, 2, 8, 0.7, 900.0)
    assert (slot["nx"], slot["ny"], slot["parent_time_step_ratio"], slot["cu_physics"], slot["epssm"]) == (
        240, 240, 3, 0, "auto")


def test_each_of_them_can_be_chosen():
    slot = _expand("size_y_km = 120.0\ntime_step_ratio = 4\nfollow_margin_cells = 20\nfollow_min_shift_cells = 1\n"
                   "follow_max_shift_cells = 5\nfollow_min_overlap = 0.5\nfollow_cooldown_s = 0.0\n"
                   "search_box = [40, 50, 200, 210]\n[storm_nests.domain]\nepssm = 0.5\ndiff_6th_factor = 0.1\n")[1]
    follow = slot["follow"]
    assert (follow["search_margin_cells"], follow["min_shift_cells"], follow["max_shift_cells"],
            follow["min_overlap_fraction"], follow["cooldown_seconds"]) == (20, 1, 5, 0.5, 0.0)
    assert (slot["nx"], slot["ny"], slot["parent_time_step_ratio"]) == (240, 120, 4)
    assert slot["spawn"]["search_box"] == [40, 50, 200, 210]
    assert (slot["epssm"], slot["diff_6th_factor"]) == (0.5, 0.1)
    loaded = _load([_recipe()["domain"][0], slot]).domains[1]
    assert (loaded.run.nx, loaded.run.ny, loaded.run.epssm) == (240, 120, 0.5)


def test_a_smaller_overlap_lets_a_small_nest_jump_further():
    near = _expand("size_km = 24.0\n")[1]["follow"]
    far = _expand("size_km = 24.0\nfollow_min_overlap = 0.4\n")[1]["follow"]
    assert near["max_shift_cells"] < far["max_shift_cells"] and near["min_shift_cells"] <= near["max_shift_cells"]


@pytest.mark.parametrize("extra, said", [
    ("follow_margin_cells = 0\n", "follow_margin_cells must be a whole number"),
    ("follow_min_shift_cells = 9\n", "could never move"),
    ("follow_min_overlap = 1.5\n", "fraction in"),
    ("search_box = [1, 1, 20]\n", "search_box is"),
    ("search_box = [1, 1, 100, 100]\n", "reaches past"),
    ("[storm_nests.domain]\nnx = 30\n", "cannot set \\['nx'\\]"),
])
def test_a_choice_that_cannot_be_is_named(extra, said):
    with pytest.raises(storm_nests.StormNestsRefusal, match=said):
        _expand(extra)


def test_a_birth_falls_on_a_root_step_with_a_fraction():
    raw = _recipe("[storm_nests]\nslots = 0\npoints = [{ lat = 41.25, lon = -96.0, at_s = 100.0 }]\n")
    raw["domain"][0].update(time_step=6, time_step_fract_num=2, time_step_fract_den=3)
    at = storm_nests.expand(raw)[0]["domain"][1]["spawn"]["at_s"]
    assert at >= 100.0 and abs(at / (20.0 / 3.0) - round(at / (20.0 / 3.0))) < 1e-9


def test_the_page_names_every_key_and_its_default():
    page = (Path(__file__).parents[1] / "docs" / "public" / "CONFIGURATION.md").read_text(encoding="utf-8")
    section = page.split("## Storm nests (`[storm_nests]`)\n", 1)[1].split("\n## ", 1)[0]
    assert not [key for key in sorted(storm_nests.KEYS) if f"`{key}`" not in section and f".{key}]" not in section]
    rows = [[part.strip() for part in line.strip("|").split("|")] for line in section.splitlines() if line.startswith("| `")]
    for keys, defaults, _ in rows:
        names, values = (cell.replace("`", "").replace('"', "").split(", ") for cell in (keys, defaults))
        for name, value in zip(names, values):
            if name in storm_nests.DEFAULTS and name != "slots":
                assert str(storm_nests.DEFAULTS[name]) in (value, f"{value}.0"), name


def _pinned(config, folder, **other):
    """An input manifest as ``gpuwm fetch --author-front-door-manifest`` writes it for ``config``, and its sum."""
    from gpuwm.gfs_direct import INPUT_MANIFEST_SCHEMA
    series = folder / "gfs-series.tsv"
    series.write_text("0\tf000\n", encoding="utf-8")
    files = {role: {"name": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
             for role, path in (("series", series), ("experiment_config", config))}
    path = folder / "pinned.json"
    path.write_text(json.dumps({"schema": INPUT_MANIFEST_SCHEMA, "files": {**files, **other}}), encoding="utf-8")
    return path, hashlib.sha256(path.read_bytes()).hexdigest(), series


@pytest.fixture
def prepared_with(monkeypatch):
    """What ``gpuwm prep`` hands its preparation for these options."""
    from gpuwm import source_cli
    seen = []
    monkeypatch.setattr(source_cli, "dispatch", lambda args, **_: seen.append(args) or 0)

    def call(config, root, manifest, digest):
        cli.main(["prep", "--source", "gfs", "--experiment-config", str(config), "--output-root", str(root),
                  "--source-manifest", str(manifest), "--source-manifest-sha256", digest])
        return seen.pop()
    return call


def test_a_manifest_pinned_for_the_users_file_holds_for_the_copy(config, tmp_path, prepared_with):
    from gpuwm.gfs_direct import _verify_input_manifest
    manifest, digest, series = _pinned(config, tmp_path)
    before = manifest.read_bytes()
    args = prepared_with(config, tmp_path / "prepared", manifest, digest)
    assert args.experiment_config != config and manifest.read_bytes() == before
    roles = {"series": series, "experiment_config": Path(args.experiment_config)}
    _verify_input_manifest(args.source_sha256s, args.source_sha256s_sha256, roles)
    series.write_text("another series\n", encoding="utf-8")            # every other file stays pinned
    with pytest.raises(ValueError, match="series"):
        _verify_input_manifest(args.source_sha256s, args.source_sha256s_sha256, roles)


@pytest.mark.parametrize("broken", ("file", "sum"))
def test_a_manifest_that_does_not_bind_the_users_file_stays_as_it_is(config, tmp_path, prepared_with, broken):
    manifest, digest, _ = _pinned(config, tmp_path)
    if broken == "file":
        config.write_text(config.read_text(encoding="utf-8") + "\n# changed since\n", encoding="utf-8")
    else:
        digest = "0" * 64
    args = prepared_with(config, tmp_path / "prepared", manifest, digest)
    assert (Path(args.source_sha256s), args.source_sha256s_sha256) == (manifest, digest)

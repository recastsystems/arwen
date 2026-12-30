"""``gpuwm fetch --prefetch CONFIG --only ...``, and a cut-down geography folder.

A first fine nest needs terrain, land cover and soil at once and the rest
later, or never; and a geography folder whose far tiles were deleted to save
room was set aside by the prefetch, and the whole dataset loaded again.
"""
from __future__ import annotations

import argparse
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from gpuwm import fetch, geog_area, geog_assets, prefetch
from test_fetch_geog import _INDEX_TEXT, _build_archive, _fake_transport, _pin


def _parser():
    parser = argparse.ArgumentParser()
    fetch.register_cli(parser.add_subparsers(dest="command"))
    return parser


def test_the_kinds_are_taken_in_the_order_named():
    assert prefetch.parse_only("soil, terrain,SOIL") == ("soil", "terrain")
    assert prefetch.parse_only(",".join(prefetch.KINDS)) == prefetch.KINDS
    for wrong in ("terrain,forcing", "", "terrain,,soil"):
        with pytest.raises(ValueError, match="--only takes geography, tables, aerosol, terrain, landcover, soil"):
            prefetch.parse_only(wrong)


def test_the_fetch_command_passes_the_choice_on(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(prefetch, "prefetch_main",
                        lambda config, **more: seen.append((Path(config), more)) or 0)
    config = tmp_path / "c.toml"
    parser = _parser()
    assert fetch.fetch_main(parser.parse_args(
        ["fetch", "--prefetch", str(config), "--only", "terrain,landcover,soil"])) == 0
    assert fetch.fetch_main(parser.parse_args(["fetch", "--prefetch", str(config)])) == 0
    assert seen == [(config, {"only": ("terrain", "landcover", "soil")}), (config, {})]
    with pytest.raises(SystemExit, match="not 'dirt'"):
        fetch.fetch_main(parser.parse_args(["fetch", "--prefetch", str(config), "--only", "dirt"]))
    with pytest.raises(SystemExit, match="--only goes with --prefetch"):
        fetch.fetch_main(parser.parse_args(["fetch", "--source", "gfs", "--only", "soil"]))


@pytest.fixture
def jobs(monkeypatch):
    asked = []

    def highres(path, landcover_by_window=False):
        asked.append("highres by window" if landcover_by_window else "highres")
        return [prefetch.Job("d01 terrain", lambda: (1, ""), "terrain"),
                prefetch.Job("land cover", lambda: (2, ""), "landcover"),
                prefetch.Job("d01 soil", lambda: (3, ""), "soil"),
                prefetch.Job("d02 terrain", lambda: (4, ""), "terrain")]

    def aerosol(path, exe):
        asked.append("aerosol")
        return [prefetch.Job("aerosol", lambda: (5, ""), "aerosol")]

    monkeypatch.setattr(prefetch, "_highres_jobs", highres)
    monkeypatch.setattr(prefetch, "_wif_jobs", aerosol)
    return asked


def test_the_plan_holds_the_named_kinds_in_their_order(jobs, tmp_path):
    def labels(only=None):
        return [job.label for job in prefetch.plan(tmp_path / "c.toml", gpuwm_argv0=["gpuwm"], only=only)]

    everything = ["geography (fetch-geog --config)", "lookup tables (fetch-tables)", "aerosol",
                  "d01 terrain", "land cover", "d01 soil", "d02 terrain"]
    assert labels() == everything
    jobs.clear()
    assert labels(("soil", "terrain")) == ["d01 soil", "d01 terrain", "d02 terrain"]
    assert jobs == ["highres by window"]    # nothing is worked out for what was not asked
    jobs.clear()
    assert labels(("tables", "geography")) == everything[1::-1] and jobs == []


def test_one_kind_follows_the_other_and_a_failure_stops_none(monkeypatch, tmp_path):
    events, lock = [], threading.Lock()

    def job(name, kind, fail=False):
        def run():
            with lock:
                events.append(f"+{name}")
            time.sleep(0.05)
            with lock:
                events.append(f"-{name}")
            if fail:
                raise RuntimeError("no line")
            return 1_000_000, ""
        return prefetch.Job(name, run, kind)

    monkeypatch.setattr(prefetch, "plan", lambda path, only: [
        job("t1", "terrain", fail=True), job("t2", "terrain"), job("s", "soil")])
    lines = []
    assert prefetch.prefetch_main(tmp_path / "c.toml", progress=lines.append,
                                  only="terrain,aerosol,soil") == 1
    assert set(events[:2]) == {"+t1", "+t2"} and events[-2:] == ["+s", "-s"]
    assert "one kind after the other: t1, t2, s" in lines[0]
    assert any("none    aerosol" in line for line in lines)
    assert "1 job(s) FAILED" in lines[-1]
    monkeypatch.setattr(prefetch, "plan", lambda path, only: [job("s", "soil")])
    assert prefetch.prefetch_main(tmp_path / "c.toml", progress=lines.append, only="soil") == 0
    assert "what was asked for (soil) is in place" in lines[-1]


# --------------------------------------------------------------------------
# A geography folder somebody cut down
# --------------------------------------------------------------------------

@pytest.fixture
def staged(tmp_path, monkeypatch):
    """Two datasets fetched and recorded, and a third that is not here yet."""
    parser = argparse.ArgumentParser()
    geog_assets.register_cli(parser.add_subparsers(dest="command"))
    args = parser.parse_args(["fetch-geog", "--config", str(tmp_path / "c.toml"),
                              "--root", str(tmp_path / "geog"), "--leave-standing"])
    names = ("alpha_ds", "beta_ds", "gamma_ds")
    archives = {name: _build_archive((name,)) for name in names}
    monkeypatch.setattr(geog_assets, "GEOG_ARCHIVES", tuple(_pin(name, archives[name]) for name in names))
    transport = _fake_transport({f"{name}.tar.bz2": archives[name] for name in names})
    root = tmp_path / "geog"

    def run(datasets, **more):
        lines = []
        count = geog_assets.fetch_geog(root=root, datasets=datasets, source="ncar",
                                       progress=lines.append, urlopen_fn=transport, **more)
        return count, lines

    run(names[:2])
    return SimpleNamespace(root=root, run=run, names=names, args=args)


def _set_aside(root):
    return [path.name for path in root.iterdir() if ".rejected-" in path.name]


def test_a_cut_down_dataset_stays_and_the_rest_is_loaded(staged, capsys):
    tile = next(path for path in (staged.root / "alpha_ds").iterdir() if path.name != "index")
    tile.unlink()
    count, _ = staged.run(staged.names, leave_standing=True)
    assert count == 1 and (staged.root / "gamma_ds" / "index").is_file()
    assert _set_aside(staged.root) == [] and not tile.exists()
    assert "holds 1 of the 2 files that were installed" in (said := capsys.readouterr().err)
    assert "left as it is" in said
    # Without the word, as before: set aside, and loaded whole.
    count, _ = staged.run(staged.names)
    assert count == 1 and tile.exists() and len(_set_aside(staged.root)) == 1


def test_a_damaged_dataset_is_named_and_left_after_the_rest_is_loaded(staged):
    (staged.root / "alpha_ds" / "index").write_text("")
    with pytest.raises(geog_assets.GeogFetchError, match="alpha_ds.*left where it is"):
        staged.run(staged.names, leave_standing=True)
    assert _set_aside(staged.root) == [] and (staged.root / "gamma_ds" / "index").is_file()
    # All its files and a short one: that is damage too, not a cut.
    (staged.root / "alpha_ds" / "index").write_text(_INDEX_TEXT)
    tile = next(path for path in (staged.root / "alpha_ds").iterdir() if path.name != "index")
    tile.write_bytes(b"\0")
    assert geog_assets.cut_down_detail(staged.root, "alpha_ds") is None
    with pytest.raises(geog_assets.GeogFetchError, match="truncated"):
        staged.run(staged.names, leave_standing=True)


def test_a_tile_the_cut_folder_lacks_under_the_domains_is_named(staged, monkeypatch, tmp_path):
    next(path for path in (staged.root / "alpha_ds").iterdir() if path.name != "index").unlink()
    config = tmp_path / "c.toml"
    config.write_text("")
    monkeypatch.setattr(geog_assets, "resolve_run_config", lambda path: Path(path))
    monkeypatch.setattr(geog_assets, "geography_for_run", lambda path: {
        "datasets": ["alpha_ds"], "static_sources": []})
    lacking = []
    monkeypatch.setattr(geog_area, "needs", lambda path: [
        SimpleNamespace(archive=geog_assets.archive_for(name)) for name in staged.names[:2]])
    monkeypatch.setattr(geog_area, "_absent", lambda need, root: (
        lacking if need.archive.dataset == "alpha_ds" else ["never asked"]))
    assert geog_assets.fetch_geog_main(staged.args) == 0
    lacking.append("alpha_ds/00001-00004.00001-00004")
    with pytest.raises(geog_assets.GeogFetchError, match="lacks 1 tile.*alpha_ds/00001"):
        geog_assets.fetch_geog_main(staged.args)
    assert _set_aside(staged.root) == []


def test_the_prefetch_asks_for_that_and_repeats_what_was_left(monkeypatch, tmp_path):
    calls = []

    def run(argv, **more):
        calls.append(argv)
        return SimpleNamespace(returncode=0, stdout="", stderr=(
            "fetch-geog: 9 of 9\nfetch-geog alpha_ds: /g/alpha_ds holds 1 of the 2 files; left as it is\n"))

    monkeypatch.setattr(subprocess, "run", run)
    (job,) = prefetch.plan(tmp_path / "c.toml", gpuwm_argv0=["py", "-m", "gpuwm"], only=("geography",))
    _, detail = job.run()
    assert calls[0][-3:] == ["--config", str(tmp_path / "c.toml"), "--leave-standing"]
    assert detail.endswith("; fetch-geog alpha_ds: /g/alpha_ds holds 1 of the 2 files; left as it is")

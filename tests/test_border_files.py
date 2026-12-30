"""A border folder is taken only when the files the renderer draws from are in it.

A copy of the source tree made without its largest files kept
``tools/rustwx/assets/basemap`` with the small world files alone.  The
folder was there, so it was handed to the renderer before the full one of
``gpuwm-data``, and every map of a forecast came without state lines,
county lines and coasts, and without a word (29 Dec 2026).
"""

from __future__ import annotations

from pathlib import Path
import re

import pytest

from basemap_stubs import stage_map_files
from gpuwm import render, rustwx

REPO = Path(__file__).resolve().parents[1]
#: What the packed tree still had.
SMALL = tuple(name for name in rustwx.BASEMAP_FILES if "110m" in name)
LARGE = tuple(name for name in rustwx.BASEMAP_FILES if name not in SMALL)


@pytest.fixture
def places(tmp_path, monkeypatch):
    """The checkout's, the companion's and the staged folder, all three absent, and a renderer with nothing above it."""

    for name in ("RUSTWX_BASEMAP_DIR", "RUSTWX_ASSETS_DIR", rustwx.RENDERER_ENV):
        monkeypatch.delenv(name, raising=False)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.chdir(home)
    checkout, companion = tmp_path / "checkout", tmp_path / "companion"
    monkeypatch.setattr(rustwx, "basemap_dir", lambda: checkout)
    monkeypatch.setattr(rustwx, "companion_basemap_dir",
                        lambda: companion if companion.is_dir() else None)
    monkeypatch.setattr(rustwx, "default_bridge_dir", lambda: tmp_path / "staged")
    monkeypatch.setattr(rustwx, "legacy_bridge_candidates", lambda name: ())
    renderer = tmp_path / "venv" / "bridges" / "rw_wrfbatch"
    renderer.parent.mkdir(parents=True)
    renderer.write_bytes(b"stub")
    return checkout, companion, renderer


def handed():
    return rustwx.renderer_env().get("RUSTWX_BASEMAP_DIR")


@pytest.mark.parametrize("before", ["empty", "half", "headers only", "full"])
def test_the_next_folder_is_taken_when_the_first_lacks_files(places, before):
    checkout, companion, renderer = places
    stage_map_files(companion)
    checkout.mkdir()
    if before == "half":
        stage_map_files(checkout, without=LARGE)
    if before in ("headers only", "full"):
        stage_map_files(checkout)
    if before == "headers only":
        for name in LARGE:
            (checkout / name).write_bytes(b"\0" * 100)
    chosen = checkout if before == "full" else companion
    assert handed() == str(chosen)
    assert rustwx.resolve_basemap_dir(renderer) == chosen
    assert rustwx.basemap_shortfall(renderer) == (chosen, ())
    assert render.missing_basemap_notice(renderer) is None


def test_one_line_says_what_a_half_folder_leaves_out_where_no_full_one_is(places):
    checkout, _, renderer = places
    stage_map_files(checkout, without=LARGE)
    # What is there is still drawn ...
    assert handed() == str(checkout)
    # ... and the rest is named, with the command that brings it.
    assert rustwx.resolve_basemap_dir(renderer) is None
    assert rustwx.basemap_shortfall(renderer) == (checkout, LARGE)
    notice = render.missing_basemap_notice(renderer)
    assert notice.count("\n") == 0
    assert f"{checkout} lacks 7 of its 11 files (ne_10m_coastline.shp and 6 more)" in notice
    assert ("without county lines, lakes, land and sea; coastlines, country borders, state lines come from the coarse "
            "world files;") in notice
    assert "pip install --force-reinstall gpuwm-data" in notice


@pytest.mark.parametrize("empty_folder", [False, True])
def test_no_border_files_anywhere_is_said_as_before(places, empty_folder):
    checkout, _, renderer = places
    if empty_folder:
        checkout.mkdir()
    assert handed() is None
    notice = render.missing_basemap_notice(renderer)
    assert "no coastlines, borders or state lines" in notice
    assert "pip install --force-reinstall gpuwm-data" in notice


def test_a_folder_that_lacks_one_layer_names_that_layer(places):
    checkout, _, renderer = places
    county = "us_counties_5m/cb_2023_us_county_5m.shp"
    stage_map_files(checkout, without=(county,))
    notice = render.missing_basemap_notice(renderer)
    assert "lacks 1 of its 11 files (cb_2023_us_county_5m.shp), so pictures are drawn without county lines;" in notice


def test_without_a_whole_coarse_set_nothing_stands_in_for_the_fine_one(places):
    checkout, _, renderer = places
    stage_map_files(checkout, without=(LARGE[0], SMALL[0]))
    assert "without coastlines; the gpuwm-data" in render.missing_basemap_notice(renderer)


def test_a_set_that_another_folder_holds_is_not_named(places):
    """The renderer looks for each set on its own, so counties beside the program are drawn with the other folder's coasts."""
    checkout, _, renderer = places
    county = "us_counties_5m/cb_2023_us_county_5m.shp"
    stage_map_files(checkout, without=(county,))
    stage_map_files(renderer.parent / "assets" / "basemap", without=tuple(n for n in rustwx.BASEMAP_FILES if n != county))
    assert render.missing_basemap_notice(renderer) is None


def test_the_fullest_folder_is_handed_over_where_none_is_full(places):
    checkout, companion, _ = places
    stage_map_files(checkout, without=LARGE)
    stage_map_files(companion, without=LARGE[:1])
    assert handed() == str(companion)


def test_a_half_folder_does_not_hide_the_full_one_beside_a_named_renderer(places, tmp_path, monkeypatch):
    checkout, _, _ = places
    stage_map_files(checkout, without=LARGE)
    own = tmp_path / "clone" / "target" / "release" / "rw_wrfbatch"
    own.parent.mkdir(parents=True)
    own.write_bytes(b"stub")
    full = stage_map_files(tmp_path / "clone" / "assets" / "basemap")
    monkeypatch.setenv(rustwx.RENDERER_ENV, str(own))
    assert handed() == str(full)
    assert render.missing_basemap_notice(own) is None


def test_a_folder_the_user_names_is_kept_and_its_gaps_are_said(places, tmp_path, monkeypatch):
    _, companion, renderer = places
    stage_map_files(companion)
    mine = stage_map_files(tmp_path / "mine", without=LARGE)
    (mine / "natural_earth_10m").mkdir()
    (mine / "us_counties_5m").mkdir()
    monkeypatch.setenv("RUSTWX_BASEMAP_DIR", str(mine))
    assert handed() == str(mine)
    assert f"{mine} lacks 7 of its 11 files" in render.missing_basemap_notice(renderer)


def test_doctor_names_the_missing_files(places, monkeypatch):
    from gpuwm import doctor

    checkout, _, renderer = places
    stage_map_files(checkout, without=LARGE)
    monkeypatch.setattr(rustwx, "find_renderer", lambda: renderer)
    monkeypatch.setattr(rustwx, "probe_renderer", lambda path: (True, "probe ok"))
    check = doctor._rust_renderer_check()
    assert check.status == "missing" and not check.blocking
    assert "lacks 7 of its 11 files" in check.detail
    assert "pip install --force-reinstall gpuwm-data" in check.remedy


def test_the_list_is_what_the_renderer_opens_and_what_the_source_folder_holds():
    """A layer the renderer starts to read, or one that is added to the folder, belongs in the list."""

    source = (REPO / "tools/rustwx/crates/rustwx-render/src/features.rs").read_text(encoding="utf-8")
    source = source.split("#[cfg(test)]")[0]
    # The cartopy cache of a workstation is another folder, with its own names.
    opened = set()
    for name in re.findall(r'"(ne_(?:\{tag\}|10m|110m)_\w+\.shp|cb_\w+\.shp)"', source):
        opened |= {name.replace("{tag}", tag) for tag in ("10m", "110m")} if "{tag}" in name else {name}
    listed = {name.split("/")[1] for name in rustwx.BASEMAP_FILES}
    assert listed <= opened, listed - opened
    # ne_110m_lakes, _land and _ocean are asked for by the same line as the 10m ones and were never part of the folder.
    assert opened - listed <= {"ne_110m_lakes.shp", "ne_110m_land.shp", "ne_110m_ocean.shp"}
    held = {path.name for path in (REPO / "tools/rustwx/assets/basemap").glob("*/*.shp")}
    assert held <= listed, held - listed

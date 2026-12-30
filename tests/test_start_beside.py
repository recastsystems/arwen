"""The observed files of a start are asked for beside its forcing (gpuwm.start_beside), and only those it reads."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm import prefetch, start_beside, start_files
from gpuwm.ingest import lake_ice


class _File:
    def __init__(self, kind, here=False, broken=False):
        self.kind, self.what, self.here, self.broken = kind, f"the {kind}", here, broken

    def cached(self):
        return self.here


def _experiment(start=datetime(2026, 1, 10, 18), soil_levels=9):
    return SimpleNamespace(start_time=start, root=SimpleNamespace(run=SimpleNamespace(
        sf_surface_physics=3, num_soil_layers=soil_levels)))


def _grid(north=45.0):
    lat, lon = np.meshgrid(np.linspace(north - 5.0, north, 6), np.linspace(-90.0, -84.0, 7), indexing="ij")
    return SimpleNamespace(latlon_mass=lambda: (lat, lon))


@pytest.fixture
def shelf(monkeypatch, tmp_path):
    """What a start would ask for, and the order it was asked in."""
    files = {kind: [_File(kind)] for kind in start_files.KINDS}
    files["snow-hours"] = [_File("snow-hours") for _ in range(3)]
    asked = []

    def fetch(file, *, older=False):
        asked.append((file.kind, older))
        if file.broken:
            raise start_files.StartFileUnavailable("the archive did not answer")
        file.here = True
        return tmp_path / file.kind

    monkeypatch.setattr(start_files, "wanted", lambda *_, kinds, **__: tuple(f for k in kinds for f in files[k]))
    monkeypatch.setattr(start_files, "fetch", fetch)
    monkeypatch.delenv(start_beside.ASKED_ENV, raising=False)
    monkeypatch.delenv("GPUWM_OFFLINE", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.delenv("GPUWM_LAND_STATE_CACHE", raising=False)
    return SimpleNamespace(files=files, asked=asked)


def _begin(said, **more):
    beside = start_beside.begin(_experiment(**more), source="gfs", grid=_grid(), say=said.append)
    if beside is not None:
        beside.join(30.0)
    return beside


def test_the_snow_comes_before_its_hours_and_the_soil_beside_them(shelf):
    said = []
    assert _begin(said).failed == {}
    snow = [kind for kind, _ in shelf.asked if kind != "soil"]
    assert snow == ["snow", "snow-hours", "snow-hours", "snow-hours"] and ("snow", True) in shelf.asked
    assert ("soil", False) in shelf.asked and "ice" not in snow
    assert said == ["loading beside the forcing: the snow with the hours that carry it to the start; the soil"]


def test_what_is_here_is_not_asked_and_a_second_stage_asks_nothing(shelf, monkeypatch):
    said = []
    _begin(said)
    asked = len(shelf.asked)
    assert _begin(said) is None and len(shelf.asked) == asked       # a stage of the same run
    monkeypatch.delenv(start_beside.ASKED_ENV)
    assert _begin(said) is None and len(shelf.asked) == asked and len(said) == 1


def test_only_the_missing_hours_are_asked_for(shelf):
    shelf.files["snow"][0].here = shelf.files["soil"][0].here = shelf.files["snow-hours"][1].here = True
    _begin([])
    assert sorted(shelf.asked) == [("snow", True), ("snow-hours", False), ("snow-hours", False)]


def test_a_file_that_cannot_be_had_ends_nothing_and_its_hours_are_not_asked(shelf):
    shelf.files["snow"][0].broken = True
    said = []
    beside = _begin(said)
    assert list(beside.failed) == ["the snow with the hours that carry it to the start"]
    assert [kind for kind, _ in shelf.asked if kind == "snow-hours"] == []
    assert said[-1] == ("the snow with the hours that carry it to the start: not here ahead (the archive did not answer); "
                        "the start asks again")


def test_a_start_that_cannot_be_told_ahead_goes_on(shelf, monkeypatch):
    def broken(*_, **__):
        raise ValueError("no such grid")
    monkeypatch.setattr(start_files, "wanted", broken)
    said = []
    assert _begin(said) is None
    assert said == ["its observed files could not be told ahead (ValueError: no such grid); it asks for them itself"]


@pytest.mark.parametrize("more", [{"GPUWM_OFFLINE": "1"}, {}])
def test_offline_and_a_start_without_a_source_ask_nothing(shelf, monkeypatch, more):
    for name, value in more.items():
        monkeypatch.setenv(name, value)
    assert start_beside.begin(_experiment(), source="gfs" if more else None, grid=_grid(), say=None) is None
    assert shelf.asked == []


def test_a_run_whose_soil_levels_are_not_the_donors_asks_for_no_soil(shelf):
    _begin([], soil_levels=6)
    assert "soil" not in {kind for kind, _ in shelf.asked}


@pytest.mark.parametrize("source, north, month, asks", [
    ("hrrr", 46.0, 1, True), ("hrrr", 46.0, 8, False), ("hrrr", 38.0, 1, False), ("hrrr", 66.0, 8, True),
    ("gfs", 46.0, 1, False), ("rrfs", 46.0, 1, False)])
def test_the_ice_share_is_asked_for_where_hrrr_can_hold_sea_ice(shelf, source, north, month, asks):
    task = start_beside._ice_share(source, _grid(north), datetime(2026, month, 10, 18))
    assert (task is not None) == asks


def test_the_start_finds_the_ice_share_where_it_was_put(shelf, monkeypatch, tmp_path):
    """One place in the cache for the early fetch and for the start."""
    from gpuwm.ingest import ice_share, start_air
    seen = []
    monkeypatch.setattr(start_air, "fetch_records", lambda *given: seen.append(given) or tmp_path / "x")
    monkeypatch.setattr("gpuwm.grib2_stack.stack_grib2", lambda *_: [])
    when = datetime(2026, 1, 10, 18)
    start_beside._ice_share("hrrr", _grid(), when)[1]()
    row = ice_share.row_for(ice_share.HRRR_NATIVE)
    with pytest.raises(KeyError):
        ice_share.read(row, ice_share.analysis_times(row, when)[0], start_air._cache_root(None))
    assert seen[0] == seen[1]


def test_a_source_with_a_deep_donor_asks_for_it(shelf, monkeypatch, tmp_path):
    from gpuwm.ingest import deep_soil_donor
    asked = []
    monkeypatch.setattr(deep_soil_donor, "_fetch", lambda donor, cycle, lead, root: asked.append((cycle, lead)) or (
        tmp_path / "deep", {}))
    name, fetch = start_beside._deep_soil("gem-gdps", datetime(2026, 1, 10, 12))
    assert name.startswith("deep soil from ") and fetch() == [tmp_path / "deep"] and len(asked) == 1
    assert start_beside._deep_soil("gfs", datetime(2026, 1, 10, 12)) is None


@pytest.mark.parametrize("choice, lat, lakes, asks", [
    ("observed", 45.0, True, True), ("observed", 45.0, False, False), ("observed", -45.0, True, False),
    ("wps", 45.0, True, False), ("own", 45.0, True, False)])
def test_the_ice_map_is_asked_for_once_the_mask_shows_lakes(monkeypatch, choice, lat, lakes, asks):
    import threading
    asked = threading.Event()
    monkeypatch.setattr(lake_ice, "acquire_observed_lake_ice", lambda when: asked.set())
    mask = np.zeros((4, 5), dtype=bool)
    mask[1, 2] = lakes
    lake_ice.ask_ahead(choice, datetime(2026, 1, 10, 18), lat=np.full((4, 5), lat), lake_mask=mask)
    assert asked.wait(5.0 if asks else 0.2) == asks


def test_prefetch_takes_the_start_files_along(shelf, monkeypatch, tmp_path):
    config = tmp_path / "c.toml"
    config.write_text('[fetch]\nsource = "gfs"\n', encoding="utf-8")
    monkeypatch.setattr("gpuwm.experiment.load_experiment", lambda path: _experiment())
    monkeypatch.setattr("gpuwm.static.projection.grids_from_projection_config", lambda exp: [_grid()])
    for kind in start_files.KINDS:
        (tmp_path / kind).write_bytes(b"0123456789")
    jobs = prefetch.plan(config, only=("start",))
    assert [job.label for job in jobs] == [
        "start files: the snow with the hours that carry it to the start", "start files: the soil", "start files: the ice"]
    shelf.files["ice"][0].broken = True
    said = []
    assert prefetch.prefetch_main(config, only=("start",), progress=said.append) == 0
    assert any("40" not in line and line.startswith("  ok      start files: the snow") for line in said)
    assert "  not yet start files: the ice: the archive did not answer; the preparation asks for it again" in said
    assert "1 file(s) left for the preparation to ask for, the rest is in place" in said[-1]


def test_a_config_that_names_no_source_has_no_such_job(shelf, tmp_path):
    config = tmp_path / "c.toml"
    config.write_text('[case_data]\nforcing = ["x.nc"]\n', encoding="utf-8")
    assert prefetch._start_jobs(config) == []

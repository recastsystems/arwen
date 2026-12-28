"""What is absent and comes by itself is not called MISSING; what the reader has named and is not there still is.

THE BREAKAGE THIS PREVENTS (3.1.2)
----------------------------------
The first ``gpuwm doctor`` on a good new install said READY, exited 0 and printed ``MISSING WPS_GEOG`` for land data
the first forecast fetches itself.  ``--explain`` said the same of the ocean climatology and the Earth2 tools.
"""
from __future__ import annotations

import pytest

from gpuwm import doctor, earth2_env
from gpuwm.geog_assets import WRF_DEFAULT_GEOG_DIRS
from gpuwm.ocean.mixed_layer import climatology

FETCHED = "not here yet, fetched at the first run that needs it"
BUILT = "not here yet, built at the first run that needs it"


@pytest.fixture
def new_home(monkeypatch, tmp_path):
    """A computer on which nothing was fetched and no place was chosen; returns the default data folder."""
    for name in ("GPUWM_CASE_DATA_ROOT", "GPUWM_WPS_GEOG", climatology.CACHE_ENV, earth2_env.PYTHON_ENV,
                 earth2_env.ROOT_ENV, earth2_env.FETCH_ENV, "GPUWM_DETECTNODES", "GPUWM_STITCHNODES", "XDG_DATA_HOME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    data = tmp_path / "data"
    monkeypatch.setattr("gpuwm.case_data.default_case_data_root", lambda: data)
    return data


def _land():
    rows = [check for check in doctor._case_data_root_check() if check.name == "WPS_GEOG"]
    assert len(rows) == 1
    return rows[0]


def _line(check):
    lines = doctor.format_brief([doctor.Check("python", "verified", "3.12"), check]).splitlines()
    return next(line.strip() for line in lines if check.name in line)


def _exit_is(check, code):
    assert (1 if doctor.blocking_gaps([check]) else 0) == code


# --- the land data -------------------------------------------------------------------------------

def test_land_data_nobody_has_fetched_is_not_missing(new_home):
    row = _land()
    assert (row.status, row.brief, row.severity) == ("info", FETCHED, None)
    assert _line(row) == f"info    WPS_GEOG: {FETCHED}  -> gpuwm fetch-geog"
    assert "gpuwm mesh" in row.detail and row.remedy       # who does need the whole world, and how to get it
    assert "MISSING" not in doctor.format_report([row])
    _exit_is(row, 0)


@pytest.mark.parametrize("held", [("regional",), ("static_sources",), ("regional", "static_sources")])
def test_the_tiles_of_forecasts_made_here_are_not_a_gap(new_home, held):
    for name in held:
        (new_home / "WPS_GEOG" / name / "x").mkdir(parents=True)
    row = _land()
    assert row.status == "info" and "a run fetches what it lacks" in row.brief
    _exit_is(row, 0)


@pytest.mark.parametrize("variable", ["GPUWM_WPS_GEOG", "GPUWM_CASE_DATA_ROOT"])
def test_a_named_place_without_the_land_data_stays_missing(new_home, monkeypatch, tmp_path, variable):
    root = tmp_path / "mine"
    if variable == "GPUWM_CASE_DATA_ROOT":
        root.mkdir()
    monkeypatch.setenv(variable, str(root))
    row = _land()
    assert row.status == "missing" and row.severity == doctor.SEVERITY_OPT_IN and str(root) in row.detail
    assert _line(row).startswith("MISSING WPS_GEOG") and _line(row).endswith("-> gpuwm fetch-geog")
    _exit_is(row, 0)                                       # as in 3.1.2: said, and not a reason to fail


def test_a_named_case_data_root_that_does_not_exist_stays_missing_and_blocks(new_home, monkeypatch, tmp_path):
    monkeypatch.setenv("GPUWM_CASE_DATA_ROOT", str(tmp_path / "typo"))
    rows = doctor._case_data_root_check()
    assert [(row.name, row.status) for row in rows] == [("GPUWM_CASE_DATA_ROOT", "missing")]
    _exit_is(rows[0], 1)


@pytest.mark.parametrize("named", [False, True])
def test_a_download_that_stopped_stays_missing_and_blocks(new_home, monkeypatch, tmp_path, named):
    tree = tmp_path / "mine" if named else new_home / "WPS_GEOG"
    if named:
        monkeypatch.setenv("GPUWM_WPS_GEOG", str(tree))
    (tree / WRF_DEFAULT_GEOG_DIRS[0]).mkdir(parents=True)
    row = _land()
    assert row.status == "missing" and row.action == "gpuwm fetch-geog"
    _exit_is(row, 1)


def test_the_forecast_itself_still_sees_that_the_tree_is_absent(new_home):
    # gpuwm go and the window ask geography_gaps whether to fetch; the report's word must not reach them.
    assert [gap.name for gap in doctor.geography_gaps(new_home / "WPS_GEOG")] == ["WPS_GEOG"]


# --- the ocean climatology -----------------------------------------------------------------------

def test_ocean_months_nobody_has_fetched_are_not_missing(new_home):
    row = doctor._ocean_climatology_check()
    assert (row.status, row.brief) == ("info", FETCHED) and row.action == "gpuwm fetch-tables --ocean"
    assert "NCEI is down" in row.detail                    # the one case in which it does not come
    _exit_is(row, 0)


def test_a_named_ocean_folder_or_a_damaged_month_stays_missing(new_home, monkeypatch, tmp_path):
    folder = new_home / "ocean"
    folder.mkdir(parents=True)
    (folder / climatology.filename(1)).write_bytes(b"cut off")
    row = doctor._ocean_climatology_check()
    assert row.status == "missing" and "do not match their pins" in row.detail
    _exit_is(row, 0)
    monkeypatch.setenv(climatology.CACHE_ENV, str(tmp_path / "typo"))
    row = doctor._ocean_climatology_check()
    assert (row.status, row.severity) == ("missing", "degraded")
    _exit_is(row, 0)


# --- the Earth2 tools ----------------------------------------------------------------------------

@pytest.fixture
def no_earth2(new_home, monkeypatch):
    monkeypatch.setattr(earth2_env, "probe", lambda *a, **k: (False, "earth2studio is not installed"))
    monkeypatch.setattr(earth2_env.shutil, "which", lambda name: None)
    monkeypatch.setattr(earth2_env, "provision_supported", lambda: True)


def test_earth2_tools_that_the_first_use_builds_are_not_missing(no_earth2):
    rows = doctor._earth2_runtime_checks()
    assert [(row.status, row.brief) for row in rows] == [("info", BUILT)] * 2
    assert all(row.action == earth2_env.SETUP_COMMAND for row in rows)


@pytest.mark.parametrize("variable, gaps", [
    (earth2_env.PYTHON_ENV, [True, False]), (earth2_env.ROOT_ENV, [True, True]),
    ("GPUWM_DETECTNODES", [False, True]), ("GPUWM_STITCHNODES", [False, True])])
def test_a_named_earth2_tool_that_is_not_there_stays_missing(no_earth2, monkeypatch, tmp_path, variable, gaps):
    monkeypatch.setenv(variable, str(tmp_path / "typo"))
    assert [row.status == "missing" for row in doctor._earth2_runtime_checks()] == gaps


@pytest.mark.parametrize("how", ["switched off", "no recipe for this computer", "built and broken"])
def test_earth2_tools_that_no_run_would_build_stay_missing(no_earth2, monkeypatch, how):
    if how == "switched off":
        monkeypatch.setenv(earth2_env.FETCH_ENV, "0")
    elif how == "no recipe for this computer":
        monkeypatch.setattr(earth2_env, "provision_supported", lambda: False)
    else:
        earth2_env.managed_python().parent.mkdir(parents=True)
        earth2_env.managed_python().write_text("")
        earth2_env.managed_tool_dir().mkdir(parents=True)
    rows = doctor._earth2_runtime_checks()
    assert [row.status for row in rows] == ["missing"] * 2 and doctor.blocking_gaps(rows) == []


# --- the short report ----------------------------------------------------------------------------

def test_the_short_report_names_what_comes_by_itself(no_earth2):
    checks = [doctor.Check("python", "verified", "3.12"), _land(), doctor._ocean_climatology_check(),
              *doctor._earth2_runtime_checks()]
    text = doctor.format_brief(checks)
    assert "MISSING" not in text and "optional, not installed" not in text
    assert ("info    not here yet, each comes at the first run that needs it: ocean climatology, Earth2Studio "
            "interpreter, TempestExtremes DetectNodes/StitchNodes") in text

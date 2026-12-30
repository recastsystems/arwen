"""A named WRF V4 release imports with the scheme generations it runs.

Origin: the nested-domain case (2026-10-28, run B).  A WRF 4.6 namelist
imported with the line alone ("4") ran WRF 4.8's YSU entrainment cap and
solar constants, the engine's newest, so ArWen strict differed from
wrf.exe 4.6.1 strict before the first radiation call.  The release now
pins them, from ``--wrf-version 4.6.1`` or from the files' own TITLE on
the WRF-file door.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import fields
from types import SimpleNamespace
import tomllib

import pytest

from gpuwm.namelist_contract import _base_pair
from gpuwm.namelist_import import (WRF_RELEASE_GENERATIONS,
                                   import_parsed_namelists,
                                   version_key_values,
                                   wrf_release_generations,
                                   wrf_version_argument)
from gpuwm.verify_exact.replay import WRF_461_REFERENCE_GENERATIONS

WRF_461 = {"solar_generation": "wrf_461", "ysu_version": "wrf_461",
           "urban_water_balance": "wrf_471", "noahmp_snow_age": "wrf_461",
           "cu_gf_version": "wrf_461",
           # The WRF 4.8.0 ports added these generations, each pinned
           # below 4.8: Shin-Hong (b91254f8cf), NTU and UDM (a5586e689d),
           # KIM GWDO and the Fitch wind farm (af43214ceb).
           "shinhong_version": "wrf_461", "ntu_version": "wrf_471",
           "udm_version": "wrf_471", "gwdo_version": "wrf_471",
           "windfarm_fitch_version": "wrf_471",
           "nssl_snow_number": "wrf_461",
           # The same code from 4.6.1 to 4.8.0, later in 4.8.1.
           "wdm7_version": "wrf_480", "fogdes_version": "wrf_480",
           "km5_version": "wrf_480", "diff_opt1_version": "wrf_480",
           "mu_relax_version": "wrf_480"}
#: What a namelist of WRF 4.8.0 names against defaults of 4.8.1 and a sun of no release.
WRF_480 = dict.fromkeys(("solar_generation", "ntu_version", "udm_version", "wdm7_version",
                         "shinhong_version", "fogdes_version", "km5_version",
                         "diff_opt1_version", "mu_relax_version"), "wrf_480")
#: What WRF 4.8.1 changed.
WRF_481 = dict(
    ntu_version="wrf_481",
    udm_version="wrf_481",
    wdm7_version="wrf_481",
    shinhong_version="wrf_481",
    gwdo_version="wrf_481",
    fogdes_version="wrf_481",
    km5_version="wrf_481",
    diff_opt1_version="wrf_481",
    mu_relax_version="wrf_481",
    hailcast_version="wrf_481",
)


@pytest.mark.parametrize("version, expected", [
    ("4.6.1", WRF_461),
    ("4.6", WRF_461),
    ("4.7.1", {k: v for k, v in WRF_461.items() if k not in ("noahmp_snow_age", "nssl_snow_number")}),
    ("4.8", WRF_480),
    ("4.8.0", WRF_480),
    ("4.8.1", {"solar_generation": "wrf_480"} | WRF_481),
    ("4.9.1", {"solar_generation": "wrf_480"} | WRF_481),
    ("4", {}),
    ("3", {}),
    ("3.9", {}),
])
def test_a_release_names_the_generations_its_code_runs(version, expected):
    assert wrf_release_generations(version) == expected


def test_the_replay_table_and_the_release_table_agree_on_461():
    """The verify-exact replay pins these by hand; the importer derives
    the same ones from the release."""
    assert wrf_release_generations("4.6.1") == WRF_461_REFERENCE_GENERATIONS
    assert {row[0] for row in WRF_RELEASE_GENERATIONS} | set(WRF_480) == set(WRF_461)


def test_the_default_is_the_last_release_and_every_older_name_keeps_its_own():
    """Mends of WRF 4.8.1 are on where nothing names a release (29 Dec 2026)."""
    from gpuwm.config import RunConfig
    default = {field.name: field.default for field in fields(RunConfig)}
    for key in set(WRF_480) - {"solar_generation"}:
        assert default[key] == "wrf_481" == wrf_release_generations("4.8.1")[key]
        assert wrf_release_generations("4.8.0")[key] == "wrf_480"
        assert wrf_release_generations("4.7.1")[key] == WRF_461[key]


def test_the_flag_takes_a_release_and_refuses_nonsense():
    assert wrf_version_argument("4.6.1") == "4.6.1"
    assert wrf_version_argument("4") == "4"
    for bad in ("5.0", "4.x", "latest"):
        with pytest.raises(argparse.ArgumentTypeError):
            wrf_version_argument(bad)


def _shared(version):
    wps, inp = deepcopy(_base_pair())
    text, report = import_parsed_namelists(
        wps, inp, wps_path="namelist.wps", input_path="namelist.input",
        wrf_version=version, wrf_version_source=f"--wrf-version {version}")
    return tomllib.loads(text)["shared"], report


def test_importing_a_461_namelist_runs_wrf_461_ysu_and_sun():
    shared, report = _shared("4.6.1")
    for key, value in WRF_461.items():
        assert shared[key] == value
    reasons = {row.key: row.reason for row in report.defaults_applied}
    assert "WRF 4.6.1" in reasons["ysu_version"]
    assert "--wrf-version 4.6.1" in reasons["solar_generation"]


def test_a_bare_line_keeps_the_engine_defaults():
    shared, _ = _shared("4")
    for key in WRF_461:
        assert key not in shared


def _named(section="physics", version=None, **keys):
    wps, inp = deepcopy(_base_pair())
    inp.setdefault(section, {}).update({key: list(values) for key, values in keys.items()})
    text, report = import_parsed_namelists(
        wps, inp, wps_path="namelist.wps", input_path="namelist.input",
        **({} if version is None else {"wrf_version": version}))
    return tomllib.loads(text), report


def _older_values():
    from gpuwm.config import RunConfig
    default = {field.name: field.default for field in fields(RunConfig)}
    return [(key, value) for key, values in version_key_values().items()
            for value in values if value != default[key]]


@pytest.mark.parametrize("key, value", _older_values())
def test_a_namelist_names_the_version_of_a_scheme(key, value):
    """A run from met_em files has no other place to name one."""
    plain, _ = _named()
    for section in ("physics", "dynamics"):
        document, report = _named(section, **{key: [value]})
        assert document["shared"].pop(key) == value
        assert document == plain     # and nothing else moves with it
        assert [row.reason for row in report.defaults_applied if row.key == key] == [
            "scheme version the namelist names"]


def test_the_named_version_wins_over_the_release():
    document, _ = _named(version="4.6.1", shinhong_version=["wrf_480", "wrf_480"])
    assert document["shared"]["shinhong_version"] == "wrf_480"
    assert document["shared"]["ysu_version"] == "wrf_461"


@pytest.mark.parametrize("release, runs", [("4", "wrf_480"), ("4.8.0", "wrf_480"), ("4.8.1", "wrf_481"),
                                           ("4.7.1", "wrf_471")])
def test_the_drag_of_a_named_release_is_that_releases(release, runs):
    """--wrf-version 4.8.1 with gwd_opt = 1 ran WRF 4.8.0's drag."""
    document, _ = _named("dynamics", version=release, gwd_opt=[1])
    assert document["shared"]["gwdo_version"] == runs
    document, _ = _named("dynamics", version=release, gwd_opt=[1], gwdo_version=["wrf_471"])
    assert document["shared"]["gwdo_version"] == "wrf_471"


def test_a_version_the_scheme_does_not_have_is_refused_by_name():
    with pytest.raises(ValueError, match=r"shinhong_version = \['wrf_490'\]: must be one of 'wrf_481', 'wrf_480', 'wrf_461'"):
        _named(shinhong_version=["wrf_490"])
    with pytest.raises(ValueError, match="one value for every domain"):
        _named(ntu_version=["wrf_480", "wrf_481"])
    with pytest.raises(ValueError, match="shinhong_version is ArWen's own key: write it in &physics"):
        _named("domains", shinhong_version=["wrf_480"])
    with pytest.raises(ValueError, match="shinhong_versoin is not a WRF"):
        _named(shinhong_versoin=["wrf_480"])


def test_the_door_reads_the_release_from_the_files_title():
    from gpuwm.wrfinput_door import producing_wrf_release

    def meta(title):
        return SimpleNamespace(global_attributes={"TITLE": title})

    real = " OUTPUT FROM REAL_EM V4.6.1 PREPROCESSOR"
    export = " OUTPUT FROM GPUWM NATIVE WRF V4.6.1-COMPAT DIRECT EXPORTER"
    assert producing_wrf_release({1: meta(real), 2: meta(real)}) == "4.6.1"
    # The engine's own export names V4.6.1 for WRF's input gate only.
    assert producing_wrf_release({1: meta(export)}) is None
    stated = lambda value: SimpleNamespace(global_attributes={
        "TITLE": export, "GPUWM_PHYSICS_VERSIONS": value})
    assert producing_wrf_release({1: stated("engine")}) is None
    assert producing_wrf_release({1: stated("4.6.1")}) == "4.6.1"
    assert producing_wrf_release({1: meta(real), 2: meta(export)}) is None
    assert producing_wrf_release({1: meta(" OUTPUT FROM REAL_EM V4.7 X")}) == "4.7"
    assert producing_wrf_release({1: meta(real),
                                  2: meta(" OUTPUT FROM REAL_EM V4.7.1 X")}) is None
    assert producing_wrf_release({1: meta(" OUTPUT FROM REAL_EM V3.9pre#2 X")}) is None


def test_the_exporter_says_whose_scheme_versions_its_files_run():
    from gpuwm.wrf_direct import (PHYSICS_VERSIONS_ATTRIBUTE,
                                  PHYSICS_VERSIONS_ENGINE, _global_updates)
    from gpuwm.wrfinput_door import written_by_this_engine

    from datetime import datetime
    geometry = {key: 30.0 for key in (
        "center_lat", "center_lon", "truelat1", "truelat2", "ref_lat",
        "ref_lon", "stand_lon")}
    header = _global_updates(valid_time=datetime(2011, 5, 24, 18), nx=10,
                             ny=10, nz=5, dx=9000.0, dy=9000.0, dt=45.0,
                             geometry=geometry)
    assert header[PHYSICS_VERSIONS_ATTRIBUTE] == PHYSICS_VERSIONS_ENGINE
    assert " V4." in header["TITLE"]      # WRF's input gate reads this
    assert written_by_this_engine(header)
    assert not written_by_this_engine(
        {"TITLE": " OUTPUT FROM REAL_EM V4.6.1 PREPROCESSOR"})


def test_the_run_door_names_a_scheme_version_for_wrfinput_and_says_where_the_others_take_it(monkeypatch, capsys):
    from gpuwm import capabilities, cli, provenance_gate, wrfinput_forecast
    monkeypatch.setattr(capabilities, "require_for_command", lambda *a: None)
    monkeypatch.setattr(provenance_gate, "announce", lambda *a: None)
    seen = []
    monkeypatch.setattr(wrfinput_forecast, "run_wrf_forecast", lambda *a, **opts: seen.append(opts) or 0)
    run = ["run", "--wrfinput", "inputs", "--outdir", "output"]
    assert cli.main([*run, "--scheme", "cu_gf_version=wrf_461", "--scheme", "hailcast_version=wrf_481",
                     "--qv-relaxation-mass", "step_start"]) == 0
    assert seen.pop()["scheme_selectors"] == {"cu_gf_version": "wrf_461", "hailcast_version": "wrf_481",
                                              "qv_relaxation_mass": "step_start"}
    for wrong in ("mp_physics=8", "cu_gf_version"):
        try:
            assert cli.main([*run, "--scheme", wrong]) not in (0, None)
        except SystemExit as stop:
            assert stop.code not in (0, None)
    assert not seen
    capsys.readouterr()
    for other, place in ((["run", "--met-em", "inputs"], "&physics"), (["run", "forecast.toml"], "CONFIG")):
        with pytest.raises(SystemExit):
            cli.main([*other, "--scheme", "cu_gf_version=wrf_461"])
        assert place in capsys.readouterr().err

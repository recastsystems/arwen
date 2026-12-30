"""``gpuwm setup --with-geog`` says so, and exits non-zero, when the land data did not arrive.

THE BREAKAGE THIS PREVENTS (3.0.20 to 3.1.2)
--------------------------------------------
Setup recognised a tree that was never fetched by the last words of a doctor line.  The line was reworded; from then on
a download that failed ended with "the estate is already complete ... nothing was missing" and exit 0.
"""
from __future__ import annotations

import argparse
import dataclasses

import pytest

from gpuwm import doctor, geog_assets, setup_cli

DEFAULT = geog_assets.parse_datasets("default")
INDEX = """type=continuous
projection=regular_ll
dx=0.00833333
dy=0.00833333
known_x=1.0
known_y=1.0
known_lat=-89.99583
known_lon=-179.99583
wordsize=2
tile_x=1200
tile_y=1200
tile_z=1
units="category"
description="stand-in"
"""
COMPLETE = ("setup: a step above refused, but the estate is already complete (no blocking gaps); nothing was missing.")
REFUSED = "setup: a step above refused; its own output is quoted under it.  The remaining steps still ran."


def _stage(root, names):
    for name in names:
        for child in geog_assets.archive_for(name).index_subdirs or ("",):
            (root / name / child).mkdir(parents=True, exist_ok=True)
            (root / name / child / "index").write_text(INDEX, encoding="ascii")


@pytest.fixture
def run(monkeypatch, tmp_path, capsys):
    """``run(arrive, fail)``: setup with the real geog step, whose engine stages ``arrive`` and then fails or not."""
    monkeypatch.delenv("GPUWM_CASE_DATA_ROOT", raising=False)
    monkeypatch.delenv("GPUWM_WPS_GEOG", raising=False)
    monkeypatch.setattr("gpuwm.case_data.default_case_data_root", lambda: tmp_path / "data")
    # A stand-in tree holds index files and no tiles: its size is not what is asked here.
    monkeypatch.setattr(doctor, "_short_geog_datasets", lambda geog: [])
    monkeypatch.setattr(setup_cli, "_STEPS", ())
    monkeypatch.setattr(doctor, "collect_checks", lambda: [doctor.Check("python", "verified", "3.12"),
                                                           *doctor._case_data_root_check()])
    root = tmp_path / "data" / "WPS_GEOG"

    def once(arrive=(), fail=False, here=(), with_geog=True):
        _stage(root, here)

        def engine(*, root, datasets, **_):
            assert tuple(datasets) == DEFAULT
            _stage(root, arrive)
            if fail:
                raise geog_assets.GeogFetchError("lake_depth: no route to host")
            return len(arrive)

        monkeypatch.setattr(geog_assets, "fetch_geog", engine)
        code = setup_cli.setup_main(argparse.Namespace(with_geog=with_geog, with_earth2=False, from_dir=None,
                                                       explain=False))
        return code, capsys.readouterr().out

    return once


def test_a_download_that_failed_is_said_with_its_repeat_and_exits_nonzero(run):
    code, out = run(fail=True)
    assert code == 2
    assert "FAILED  geog (exit 2)" in out and "no route to host" in out
    assert "the land data download failed (exit 2" in out and "14 of 14 datasets are not here" in out
    assert out.splitlines()[-2:] == ["  gpuwm fetch-geog", REFUSED]
    assert "already complete" not in out and "nothing was missing" not in out


@pytest.mark.parametrize("lacking", [
    ("topo_gmted2010_30s",), ("soilgrids", "lake_depth"), ("orogwd3_10m",), ("landuse_30s",),
    # What no line of the doctor's report names.
    ("lake_depth",), ("orogwd_10m",), ("varsso_10m",)])
def test_a_partly_fetched_tree_names_what_is_not_here(run, lacking):
    code, out = run(arrive=[name for name in DEFAULT if name not in lacking], fail=True)
    assert code == 2 and "already complete" not in out
    assert f"{len(lacking)} of 14 datasets are not here: {', '.join(n for n in DEFAULT if n in lacking)}." in out
    assert "What has arrived is kept.  Repeat it with:\n  gpuwm fetch-geog\n" in out


def test_a_container_that_lacks_one_folder_is_not_whole(run, tmp_path):
    child = geog_assets.archive_for("soilgrids").index_subdirs[-1]
    _stage(tmp_path / "data" / "WPS_GEOG", DEFAULT)
    (tmp_path / "data" / "WPS_GEOG" / "soilgrids" / child / "index").unlink()
    code, out = run(fail=True)
    assert code == 2 and "1 of 14 datasets are not here: soilgrids." in out


def test_a_tree_that_is_already_complete_stays_a_note_and_exit_0(run):
    code, out = run(here=DEFAULT, fail=True)
    assert code == 0 and out.splitlines()[-1] == COMPLETE
    assert "download failed" not in out
    code, out = run()                                      # and a step that finds everything here
    assert code == 0 and "  ok      geog" in out and "setup: the land" not in out and "refused" not in out


def test_a_tree_fetched_now_is_a_success(run):
    code, out = run(arrive=DEFAULT)
    assert code == 0 and "  ok      geog" in out and "refused" not in out and "download failed" not in out


def test_without_the_flag_an_absent_tree_is_no_failure(run):
    code, out = run(with_geog=False)
    assert code == 0 and "not staged -- WPS_GEOG" in out and "download failed" not in out


# --- no state is read out of a sentence ----------------------------------------------------------

def _reworded(check):
    return dataclasses.replace(check, detail="other words", brief="other words", remedy=None)


def test_rewording_the_report_changes_neither_the_verdict_nor_the_exit_code(run, monkeypatch):
    rows = doctor.collect_checks
    monkeypatch.setattr(doctor, "collect_checks", lambda: [_reworded(check) for check in rows()])
    code, out = run(fail=True)
    assert code == 2 and "14 of 14 datasets are not here" in out
    assert run(here=DEFAULT, fail=True)[0] == 0


@pytest.mark.parametrize("named", [False, True])
def test_the_tree_nobody_fetched_is_told_from_a_partial_and_a_whole_one(run, monkeypatch, tmp_path, named):
    root = tmp_path / "mine" if named else tmp_path / "data" / "WPS_GEOG"
    if named:
        monkeypatch.setenv("GPUWM_WPS_GEOG", str(root))

    def told():
        return [doctor.unfetched_geography(_reworded(check)) for check in doctor._case_data_root_check()
                if check.name == "WPS_GEOG"]

    assert told() == [True]
    _stage(root, DEFAULT[:1])
    assert told() == [False]
    _stage(root, DEFAULT)
    assert told() == [False]


def test_the_short_report_knows_what_comes_later_by_its_group(run):
    gap = doctor.Check("ocean climatology (12 months)", "missing", "d", action="a", blocking=False)
    row = _reworded(doctor._comes_by_itself(gap, "b"))
    text = doctor.format_brief([doctor.Check("python", "verified", "3.12"), row, dataclasses.replace(row, name="other")])
    assert "each comes at the first run that needs it: ocean climatology, other" in text


def test_the_probe_answers_have_one_name_for_writer_and_reader(monkeypatch):
    from gpuwm import go_cli

    assert doctor._import_probe("no_such_module_here") == (False, doctor._NOT_INSTALLED)
    for name in ("COMPILE_TIMED_OUT", "CUDA_PROBE_UNAVAILABLE"):
        monkeypatch.setattr(doctor, name, f"reworded {name}")
    monkeypatch.setattr(doctor, "no_local_gpu", lambda: False)
    monkeypatch.setattr("gpuwm.local_gpu.no_local_gpu", lambda: False)
    for answer in ({"slow": "no answer within 180 s"}, {"probe": "did not start"}):
        monkeypatch.setattr(doctor, "_nvrtc_header_probe", lambda answer=answer, **_: answer)
        go_cli._require_forecast_device()                  # not judged is not a refusal, whatever it is called

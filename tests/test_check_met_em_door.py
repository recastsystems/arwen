"""`gpuwm check --met-em DIR` prices card memory from the met_em files alone
(door item 3, second half).

An outside runner sized its met_em forecast by importing the namelist pair
to a TOML and running ``gpuwm check`` on that.  The TOML route asks the
WPS_GEOG tree for the geography a preparation would read, so on a machine
with none staged the check exited 6 and the runner printed "does NOT fit"
for a run that fits.  ``gpuwm run --met-em`` reads no WPS_GEOG: the static
fields are in the met_em files.  The new door resolves the directory with the
run's own resolver and prices it through the same memory check.

CPU only: the card probe is replaced, no device is opened.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import requires_netcdf_bridge

import gpuwm.core.mynn_pbl_scratch as scratch
from gpuwm.core import preflight as pf

CONFIG = (Path(__file__).resolve().parent / "data" / "check_mynn_width"
          / "metem_470x370x49_mynn.toml")
DECLARED = ("--free-gib", "15.25", "--vram-gib", "15.92")


def _args(*tokens):
    from gpuwm.ingest.preflight import register_cli as ingest_register
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    pf.register_cli(sub)
    ingest_register(sub)
    return parser.parse_args(["check", *tokens])


@pytest.fixture
def no_card_no_geography(monkeypatch):
    monkeypatch.setattr(scratch, "probe_mynn_card", lambda device=None: None)
    monkeypatch.setattr(scratch, "_RESOLVED", {})
    # This machine has no WPS_GEOG tree: the CONFIG route's geography leg
    # refuses.
    monkeypatch.setattr("gpuwm.go_cli.geography_refusal",
                        lambda geog_root, *, config=None: "missing x/index")


def _stub_metem(monkeypatch, directory, interval=10800):
    """The runner's 470 x 370 x 49 pair, as the met_em resolver returns it."""
    seen = []

    def resolve(path, **kw):
        seen.append(Path(path))
        return SimpleNamespace(directory=Path(path), toml_text=CONFIG.read_text(encoding="utf-8"),
                               interval_seconds=interval)

    monkeypatch.setattr("gpuwm.metem_door.resolve_metem_run", resolve)
    # The stand-in holds no files to ask the run's plan-review questions of.
    monkeypatch.setattr("gpuwm.metem_forecast.review_metem_start", lambda run: None)
    monkeypatch.setattr("gpuwm.metem_forecast.unread_map_lines", lambda run: [])
    return seen


def test_a_met_em_check_needs_no_geography_and_prices_as_the_config_route(
        monkeypatch, capsys, tmp_path, no_card_no_geography):
    from gpuwm import cli

    metgrid = tmp_path / "metgrid"
    seen = _stub_metem(monkeypatch, metgrid)
    code = cli.combined_check_main(_args("--met-em", str(metgrid), "--json", *DECLARED))
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert seen == [metgrid]
    # The geography leg is not asked: the met_em files carry the statics.
    assert code == 0, captured.err
    assert report["geography_blocker"] is None
    assert "WPS_GEOG is not read" in captured.err
    assert "fits the 14.75 GiB budget" in report["phase_verdict"]
    assert report["met_em"] == str(metgrid) == report["config"]

    # The same pricing as `gpuwm check CONFIG --vram-gib` on the imported
    # pair at the directory's interval_seconds.  Since 99637fb89c the CONFIG
    # route is not blocked by an absent geography tree either: gpuwm go
    # fetches the tiles under its domains, and check says so in a line.
    config_code = cli.combined_check_main(
        _args(str(CONFIG), "--json", "--forcing-interval-s", "10800", *DECLARED))
    config_captured = capsys.readouterr()
    config_report = json.loads(config_captured.out)
    assert config_code == 0, config_captured.err
    assert config_report["geography_blocker"] is None
    for key in ("peak_envelope_bytes", "scratch_arena_request_bytes",
                "envelope_budget_bytes", "memory_verdict", "phase_verdict"):
        assert report[key] == config_report[key], key


def test_a_disagreeing_forcing_interval_is_refused(monkeypatch, capsys, tmp_path,
                                                   no_card_no_geography):
    from gpuwm import cli

    _stub_metem(monkeypatch, tmp_path)
    code = cli.combined_check_main(_args("--met-em", str(tmp_path), "--json",
                                         "--forcing-interval-s", "3600", *DECLARED))
    assert code == 2
    assert "interval_seconds = 10800" in capsys.readouterr().err


def test_config_and_met_em_together_are_refused(monkeypatch, capsys, tmp_path):
    from gpuwm import cli

    _stub_metem(monkeypatch, tmp_path)
    code = cli.combined_check_main(_args(str(CONFIG), "--met-em", str(tmp_path), *DECLARED))
    assert code == 2
    assert "not both" in capsys.readouterr().err


def test_a_directory_the_run_would_refuse_is_refused_by_the_check(capsys, tmp_path):
    from gpuwm import cli

    code = cli.combined_check_main(_args("--met-em", str(tmp_path), *DECLARED))
    assert code == 2
    assert "namelist.input" in capsys.readouterr().err


@requires_netcdf_bridge
def test_a_real_metgrid_directory_is_priced_from_its_files(
        monkeypatch, capsys, tmp_path, no_card_no_geography):
    from gpuwm import cli
    from test_lake_state_door import _NAMELIST
    from test_metem_ingest import write_case

    # Two real met_em files (00 and 03 UTC) and the namelist that made them.
    directory = tmp_path / "met"
    directory.mkdir()
    for stamp in ("2021-06-01_00:00:00", "2021-06-01_03:00:00"):
        write_case(directory / f"met_em.d01.{stamp.replace(':', '_')}.nc", time=stamp,
                   global_override={"FLAG_PSFC": 1, "FLAG_SOILHGT": 1, "GRID_ID": 1,
                                    "PARENT_ID": 1, "I_PARENT_START": 1,
                                    "J_PARENT_START": 1, "PARENT_GRID_RATIO": 1})
    (directory / "namelist.input").write_text(_NAMELIST)
    code = cli.combined_check_main(_args("--met-em", str(directory), "--json", *DECLARED))
    captured = capsys.readouterr()
    # A stale static-fields bridge prints its workaround line first.
    report = json.JSONDecoder().raw_decode(captured.out, captured.out.find("{"))[0]
    assert code == 0, captured.err
    assert report["geography_blocker"] is None
    assert report["met_em"] == str(directory)
    assert report["memory_verdict"] != "fail"


@requires_netcdf_bridge
def test_the_check_says_that_an_urban_run_leaves_the_files_building_shapes(
        monkeypatch, capsys, tmp_path, no_card_no_geography):
    """URB_PARAM was left out without a word at the check and in the run, where
    the wrfinput door refuses the same fields by name."""
    import numpy as np
    from gpuwm import cli
    from test_lake_state_door import _NAMELIST
    from test_metem_ingest import write_case

    def city(ds):
        ds.createDimension("z-dimension0132", 132)
        ds.createVariable("LU_INDEX", "f4", ("Time", "south_north", "west_east"))[0] = 10.
        ds["LU_INDEX"][0, 2, 1:4] = [13., 53., 13.]
        shape = np.zeros((132, 5, 5), np.float32)
        shape[93, 2, 1:3] = 14.
        shape[93, 0, 0] = 9.
        ds.createVariable("URB_PARAM", "f4", ("Time", "z-dimension0132", "south_north", "west_east"))[0] = shape

    def check(name, urban):
        directory = tmp_path / name
        directory.mkdir()
        for stamp in ("2021-06-01_00:00:00", "2021-06-01_03:00:00"):
            write_case(directory / f"met_em.d01.{stamp.replace(':', '_')}.nc", time=stamp, mutate=city,
                       global_override={"FLAG_PSFC": 1, "FLAG_SOILHGT": 1, "GRID_ID": 1, "NUM_LAND_CAT": 61,
                                        "PARENT_ID": 1, "I_PARENT_START": 1, "J_PARENT_START": 1,
                                        "PARENT_GRID_RATIO": 1})
        assert "&physics\n" in _NAMELIST
        (directory / "namelist.input").write_text(
            _NAMELIST.replace("&physics\n", f"&physics\n sf_urban_physics = {urban},\n num_land_cat = 61,\n"))
        cli.combined_check_main(_args("--met-em", str(directory), "--json", *DECLARED))
        return capsys.readouterr().err

    from gpuwm.netcdf_bridge import Variable, open_dataset
    real = Variable._load
    monkeypatch.setattr(Variable, "_load", lambda self: real(self) if self.name != "URB_PARAM" else pytest.fail(
        "all 132 layers were read for the one that is used"))
    said = check("city", 1)
    with open_dataset(tmp_path / "city" / "met_em.d01.2021-06-01_00_00_00.nc") as ds:
        layer = ds.variables["URB_PARAM"].read_layer(93)
        assert layer.shape == (1, 1, 5, 5) and layer[0, 0, 2].tolist() == [0., 14., 14., 0., 0.]
        with pytest.raises(ValueError, match="no layer 132"):
            ds.variables["URB_PARAM"].read_layer(132)
    assert "URB_PARAM holds building heights and densities for 2 city cells" in said, said
    assert "URB_PARAM" not in check("plain", 0)

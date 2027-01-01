"""Hand edits in a 3 km configuration should not require editing four more files."""
from __future__ import annotations

import json
import tomllib
from datetime import datetime

import pytest

from gpuwm.cli import main
from gpuwm import domain_wizard as wizard
from gpuwm.experiment import load_experiment
from gpuwm.fortran_namelist import parse_namelist
from gpuwm.hrrr_route_inputs import (ROUTE_DEFAULT_PHYSICS_PROFILE, candidate_companions,
                                     route_input_paths, run_route_inputs, verify_round_trip)
from gpuwm.native_wrf_contract import validate_wps_geometry
from gpuwm.toml_document import emit_experiment_toml


def _edit_grid(tmp_path, capsys, *, nested=False, source="hrrr"):
    config = tmp_path / "storm.toml"
    dims, ratios = ([(500, 400), (300, 240)], (3,)) if nested else ([(500, 400)], ())
    projection = wizard._projection_entries(38.0, -98.0)
    hints = dict(source=source, cycle="2026-07-29T18", hours=1, cadence=1)
    if wizard.source_fetch_takes_a_crop_box(source):
        hints["area"] = wizard.fetch_area_hint(projection, *dims[0], source=source, root_dx_m=3000)
    config.write_text(wizard.render_config(
        name="storm", start_time=datetime(2026, 7, 29, 18), hours=1,
        projection=projection, dims=dims, ratios=ratios, root_dx_m=3000.0,
        fetch_hints=hints, case_data=None, profile=ROUTE_DEFAULT_PHYSICS_PROFILE), encoding="utf-8")
    wps = wizard.render_wps_namelist(projection, dims, ratios, root_dx_m=3000.0, source=source)
    for path, content in candidate_companions(config, load_experiment(config),
                                               wps_text=wps, source=source):
        path.write_text(content, encoding="utf-8")
    raw = tomllib.loads(config.read_text(encoding="utf-8"))
    root = raw["domain"][0]
    root.update(nx=root["nx"] + 32, ny=root["ny"] + 16)
    if nested:
        child = raw["domain"][1]
        child.update(nx=child["nx"] - 6, ny=child["ny"] - 3)
    config.write_text(emit_experiment_toml(raw), encoding="utf-8")
    capsys.readouterr()
    return config, raw


@pytest.mark.parametrize("source,missing", [("hrrr", True), ("hrrr", False), ("hrrr-prs", False)])
def test_go_points_to_the_one_command_after_a_hand_edit(tmp_path, capsys, source, missing):
    config, _ = _edit_grid(tmp_path, capsys, source=source)
    if missing:
        config.with_suffix(".namelist.input").unlink()
    rc = main(["go", str(config), "--dry-run"])
    message = capsys.readouterr().err
    assert rc == 2 and f"gpuwm domain-sync {config}" in message, message
    assert "nest layout mismatch" not in message


@pytest.mark.parametrize("nested", [False, True])
def test_sync_regenerates_every_grid_and_download_area(tmp_path, capsys, nested):
    config, edited = _edit_grid(tmp_path, capsys, nested=nested)
    originals = {p: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
    assert main(["domain-sync", str(config)]) == 0, capsys.readouterr()
    out = tmp_path / "storm-synced.toml"
    screen = capsys.readouterr().out.splitlines()
    assert len(screen) <= 2 and f"gpuwm go {out}" in screen[-1]
    assert {p: p.read_bytes() for p in originals} == originals
    raw = tomllib.loads(out.read_text(encoding="utf-8"))
    root = edited["domain"][0]
    area = wizard.fetch_area_hint(edited["projection"], root["nx"], root["ny"],
                                  source="hrrr", root_dx_m=3000)
    assert area != edited["fetch"]["area"]
    edited["fetch"]["area"] = area
    assert raw == edited
    exp = load_experiment(out)
    paths = route_input_paths(out)
    assert run_route_inputs(out, exp, raw=raw) == paths
    validate_wps_geometry(exp, paths["wps_namelist"], source_name="hrrr")
    verify_round_trip(exp, paths["wps_namelist"], paths["namelist_input"])
    target = json.loads(paths["target_domain"].read_text(encoding="utf-8"))
    assert (target["nx"], target["ny"]) == (root["nx"], root["ny"])
    for key in ("namelist_input", "stock_namelist_input"):
        columns = parse_namelist(paths[key])["domains"]
        assert columns["e_we"] == [row["nx"] + 1 for row in raw["domain"]]
        assert columns["e_sn"] == [row["ny"] + 1 for row in raw["domain"]]
    assert main(["go", str(out), "--dry-run"]) == 0, capsys.readouterr()


def test_sync_preserves_geography_and_never_overwrites_existing_files(tmp_path, capsys):
    config, _ = _edit_grid(tmp_path, capsys, source="hrrr-prs")
    wps = config.with_suffix(".namelist.wps")
    wps.write_text(wps.read_text(encoding="utf-8").replace("'default'", "'custom'"), encoding="utf-8")
    out = tmp_path / "larger.toml"
    command = ["domain-sync", str(config), "--out", str(out)]
    assert main(command) == 0, capsys.readouterr()
    new_wps = out.with_suffix(".namelist.wps")
    validate_wps_geometry(load_experiment(out), new_wps, source_name="hrrr-prs")
    assert parse_namelist(new_wps)["geogrid"]["geog_data_res"] == ["custom"]
    original = out.read_bytes(), new_wps.read_bytes()
    assert main(command) == 2
    assert "--out" in capsys.readouterr().err
    assert (out.read_bytes(), new_wps.read_bytes()) == original

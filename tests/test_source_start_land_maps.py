"""Land options whose maps no model's files hold, said before the download.

gpuwm go and gpuwm check accepted opt_soil 2 to 4, opt_crop, opt_run = 5 and sf_surf_irr_scheme with GFS, HRRR and
the other sources; the run downloaded and prepared its window and stopped at the physics start.
"""
import argparse
import re
import tomllib
from types import SimpleNamespace

import pytest

from gpuwm.cli import main
from gpuwm.ingest import start_maps
from conftest import requires_cupy


def _experiment(*domains):
    return SimpleNamespace(domains=[SimpleNamespace(grid_id=i + 1, run=SimpleNamespace(
        **{"sf_surface_physics": 4, **options})) for i, options in enumerate(domains)])


@pytest.mark.parametrize("options, words", [
    ({"opt_soil": 2}, ("SOILCL1", "opt_soil = 1")),
    ({"opt_soil": 3}, ("SOILCOMP", "opt_soil = 1")),
    ({"opt_soil": 4}, ("BEXP_3D", "those need a wrfinput")),
    ({"opt_crop": 2}, ("CROPTYPE", "SEASON_GDD", "opt_crop = 0")),
    ({"opt_run": 5}, ("RECHCLIM", "opt_run = 3")),
    ({"opt_run": 3, "opt_runsub": 5}, ("RECHCLIM", "opt_run = 3")),
    ({"sf_surface_physics": 2, "sf_surf_irr_scheme": 1}, ("IRRIGATION", "sf_surf_irr_scheme = 0")),
    ({"sf_surf_irr_scheme": 2, "irr_ph": 2}, ("IRR_PH_FIELD", "irr_ph = 0 or 1")),
])
def test_the_refusal_names_the_maps_and_the_choices(options, words):
    said = start_maps.source_maps_refusal(_experiment(options))
    assert all(word in said for word in words), said
    assert "gpuwm run --met-em" in said and "gpuwm run --wrfinput" in said and "\n" not in said


def test_each_setting_is_named_once_with_its_domains():
    said = start_maps.source_maps_refusal(_experiment({"opt_crop": 1}, {"opt_crop": 1, "sf_surf_irr_scheme": 3}))
    assert said.startswith("d01, d02: opt_crop = 1 needs CROPTYPE") and said.count("CROPTYPE") == 1
    assert "d02: sf_surf_irr_scheme = 3 needs IRRIGATION" in said
    assert "Next: set opt_crop = 0 and sf_surf_irr_scheme = 0." in said


def test_options_without_effect_are_told_and_others_are_silent():
    lines = start_maps.source_idle_lines(_experiment({"opt_irr": 1}, {"opt_irr": 1, "opt_tdrn": 2}))
    assert [line.split(" does")[0] for line in lines] == ["d01, d02: opt_irr = 1", "d02: opt_tdrn = 2"]
    for plain in ({}, {"sf_surface_physics": 2, "opt_soil": 3, "opt_crop": 1, "opt_run": 5, "opt_irr": 1}):
        assert start_maps.source_maps_refusal(_experiment(plain)) is None
        assert start_maps.source_idle_lines(_experiment(plain)) == []


def _config(folder, source, **options):
    folder.mkdir()
    path = folder / "area.toml"
    assert main(["domain", "--point=39,-98", "--card", "16gb", "--ladder", "12", "--source", source, "--cycle",
                 "2026-08-18T06", "--hours", "3", "--out", str(path)]) == 0
    text = path.read_text(encoding="utf-8")
    text = re.sub(r"(?m)^(sf_surface_physics|num_soil_layers|sf_surface_mosaic|mosaic_\w+|usemonalb|rdlai2d|ruc_\w+|opt_\w+) = .*\n",
                  "", text)
    keys = {"sf_surface_physics": 4, "num_soil_layers": 4, **options}
    path.write_text(text.replace("[shared]\n", "[shared]\n" + "".join(f"{k} = {v}\n" for k, v in keys.items()), 1),
                    encoding="utf-8")
    return path


@pytest.mark.usefixtures("_posted_gfs_cycle")
@pytest.mark.parametrize("source", ["gfs", "hrrr", "rrfs"])
def test_go_and_check_stop_before_the_download(tmp_path, capsys, source):
    from _staged_geog import staged_geog_tree

    geog = staged_geog_tree(tmp_path / "geog" / "WPS_GEOG")
    config = _config(tmp_path / "crop", source, opt_crop=1)

    def said(*words):
        capsys.readouterr()
        rc = main([*words])
        captured = capsys.readouterr()
        return rc, captured.out + captured.err

    go = ("--dry-run", "--geog-root", str(geog), "--outdir", str(tmp_path / "out"))
    commands = [("go", str(config), *go), ("check", str(config), "--vram-gib", "24", "--free-gib", "23")]
    if source != "gfs":
        commands.append(("go", str(config), "--prepare-only", *go))
    for command in commands:
        rc, text = said(*command)
        assert rc == 2 and "CROPTYPE" in text and "opt_crop = 0" in text, (command, rc, text)
    assert not (tmp_path / "out").exists()
    idle = _config(tmp_path / "idle", source, opt_irr=1)
    for command in (("go", str(idle), *go), ("check", str(idle), "--vram-gib", "24", "--free-gib", "23")):
        rc, text = said(*command)
        assert rc != 2 and "opt_irr = 1 does nothing" in text and "IRFRACT" in text, (command, rc, text)


def test_a_configuration_without_a_source_is_told_by_check(tmp_path, capsys):
    from gpuwm.cli import _check_source_start

    config = _config(tmp_path / "crop", "gfs", opt_soil=3)
    text = re.sub(r"(?ms)^\[fetch\]\n.*?(?=^\[|\Z)", "", config.read_text(encoding="utf-8"))
    config.write_text(text, encoding="utf-8")
    capsys.readouterr()
    args = argparse.Namespace(config=config, prepared_root=None)
    assert _check_source_start(args, tomllib.loads(config.read_text(encoding="utf-8"))) == 0
    assert "note: d01: opt_soil = 3 needs SOILCOMP" in capsys.readouterr().err


def test_prep_tells_and_goes_on(tmp_path):
    from gpuwm import source_cli

    config = _config(tmp_path / "crop", "gfs", opt_run=5)
    (line,) = source_cli._start_map_lines(argparse.Namespace(experiment_config=config))
    assert "forecast will not start" in line and "FDEPTH" in line
    assert source_cli._start_map_lines(argparse.Namespace(experiment_config=None)) == []


def test_domain_stops_on_a_file_its_source_cannot_start(tmp_path, capsys):
    from gpuwm.domain_wizard import _check_emitted_config, resolve_sizing_budget

    config = _config(tmp_path / "crop", "gfs", opt_crop=1)
    capsys.readouterr()
    assert _check_emitted_config(config, resolve_sizing_budget(None, 24.0)) == 2
    assert "CROPTYPE" in capsys.readouterr().err


@requires_cupy
def test_run_of_named_input_files_stops_before_anything_is_staged(tmp_path, capsys, monkeypatch):
    """[case_data]: opt_soil = 2 went into the forecast with soil fields that nothing had filled."""
    from gpuwm import case_data, config as run_config
    from gpuwm.experiment import load_experiment

    config = _config(tmp_path / "soil", "gfs", opt_soil=2)
    monkeypatch.setattr(case_data, "load_experiment_case", lambda path, **_: (load_experiment(path), None))
    monkeypatch.setattr(run_config, "acquire_run_preparation_assets",
                        lambda cfg: pytest.fail("the aerosol climatology was staged first"))
    capsys.readouterr()
    assert main(["run", str(config), "--outdir", str(tmp_path / "out")]) == 2
    assert "SOILCL1" in capsys.readouterr().err

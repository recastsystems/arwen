"""The native HRRR root's 1 km child fetches its own static recipe."""

import json
from pathlib import Path

import pytest

from gpuwm.cli import main
from gpuwm.geog_assets import archive_for, geography_for_run
from gpuwm.go_cli import geography_refusal


RECIPE_DATASETS = {"lai_modis_30s"}
#: The soil texture HRRR's own map was made from: no one states its licence,
#: so no plan names it.  HRRR's soil types come from NCEP's file.
HELD_DATASETS = {"bnu_soiltype_top", "bnu_soiltype_bot"}


@pytest.fixture
def native_root_and_child(tmp_path):
    recipe = (Path(__file__).resolve().parents[1] / "gpuwm/data/recipes/"
              "hrrr_v4_gsd41.toml")
    config = tmp_path / "nested.toml"
    config.write_text(recipe.read_text(encoding="utf-8") + """

[[domain]]
grid_id = 2
parent_id = 1
i_parent_start = 850
j_parent_start = 500
parent_grid_ratio = 3
parent_time_step_ratio = 3
nx = 150
ny = 150
specified = false
nested = true
history_interval_s = 900.0
# Child terrain drag is a separate unsupported route on this base.
gwd_opt = 0
""", encoding="utf-8")
    return config


def test_fetch_config_includes_native_sources_off_grid_child_datasets(
        native_root_and_child, capsys):
    assert main(["fetch-geog", "--config", str(native_root_and_child),
                 "--list"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert RECIPE_DATASETS <= set(plan["datasets"])
    assert "lai_modis_10m" not in plan["datasets"]
    assert "soilgrids" in plan["datasets"]
    assert not HELD_DATASETS & set(plan["datasets"])
    assert plan["static_sources"] == ["hrrr-conus-v4"]


def test_a_wps_namelist_with_more_domains_than_the_run_is_read(tmp_path):
    """``gpuwm check`` stopped with ``KeyError: 3`` on a two-domain run of a four-domain namelist."""
    from gpuwm.experiment import load_experiment
    text = (Path(__file__).resolve().parents[1] / "configs/gfs_12km_quickstart.toml").read_text(encoding="utf-8")
    config = tmp_path / "one.toml"
    config.write_text(text, encoding="utf-8")
    root = load_experiment(config).domains[0].run
    (tmp_path / "one.namelist.wps").write_text(f"""&share
 wrf_core = 'ARW', max_dom = 2,
/
&geogrid
 parent_id = 1, 1,
 parent_grid_ratio = 1, 3,
 i_parent_start = 1, 10,
 j_parent_start = 1, 10,
 e_we = {root.nx + 1}, 61,
 e_sn = {root.ny + 1}, 61,
 geog_data_res = 'default', 'default',
 dx = {root.dx}, dy = {root.dy},
 map_proj = 'lambert', ref_lat = 40.0, ref_lon = -100.0, truelat1 = 30.0, truelat2 = 60.0, stand_lon = -100.0,
/
""", encoding="utf-8")
    plan = geography_for_run(config, footprints=True)
    assert plan["datasets"] and {number for reading in plan["domains_reading"].values() for number in reading} == {1}


def test_a_run_stages_every_index_the_nested_catalog_binds(native_root_and_child):
    """The catalog check of a nested run binds each domain's selected indexes,
    the HRRR-served root's default leaf area included; the run's own fetch
    stages that index, and no tile of it."""
    from gpuwm import geog_area
    plan = geography_for_run(native_root_and_child, footprints=True)
    assert 1 in plan["domains_binding_index"]["lai_modis_10m"]
    assert "lai_modis_10m" not in plan["domains_reading"]
    names = {name for need in geog_area.needs(native_root_and_child) for name in need.names}
    assert "lai_modis_10m/index" in names
    assert [n for n in names if n.startswith("lai_modis_10m/")] == ["lai_modis_10m/index"]
    assert "lai_modis_30s/index" in names


def test_go_names_missing_off_grid_child_datasets(
        native_root_and_child, tmp_path, capsys, monkeypatch):
    from gpuwm import runplan

    def no_acquisition(*args, **kwargs):
        pytest.fail("go started acquisition before refusing missing geography")

    monkeypatch.setattr(runplan, "_staged_chain", no_acquisition)
    monkeypatch.setattr(runplan, "_hrrr_chain", no_acquisition)
    geog = tmp_path / "WPS_GEOG"
    # Stage everything else so only the reported run's missing recipe remains.
    for name in geography_for_run(native_root_and_child)["datasets"]:
        if name in RECIPE_DATASETS:
            continue
        for child in archive_for(name).index_subdirs or ("",):
            index = geog / name / child / "index"
            index.parent.mkdir(parents=True, exist_ok=True)
            index.write_text("", encoding="utf-8")
    refusal = geography_refusal(geog, config=native_root_and_child)
    assert refusal is not None
    for name in RECIPE_DATASETS:
        assert f"{name}/index" in refusal
    assert "before the fetch stage downloads" in refusal
    assert f"gpuwm fetch-geog --config {native_root_and_child}" in refusal
    outdir = tmp_path / "run"
    # The run fetches the recipe's tiles under the child itself: the dry run says so ...
    command = ["go", str(native_root_and_child), "--geog-root", str(geog), "--outdir", str(outdir)]
    assert main([*command, "--dry-run"]) == 0
    assert "fetches this run's own tiles first" in capsys.readouterr().out
    # ... and a launch that cannot get them names the sets before anything else is downloaded.
    from gpuwm import geog_area
    from gpuwm.geog_assets import GeogFetchError

    def offline(*args, **kwargs):
        raise GeogFetchError("no network")
    monkeypatch.setattr(geog_area, "stage_for_run", offline)
    assert main([*command, "--prepare-only"]) == 2
    err = capsys.readouterr().err
    for name in RECIPE_DATASETS:
        assert f"{name}/index" in err
    assert "no network" in err and not outdir.exists()
    for name in RECIPE_DATASETS:
        index = geog / name / "index"
        index.parent.mkdir(parents=True, exist_ok=True)
        index.write_text("", encoding="utf-8")
    assert geography_refusal(geog, config=native_root_and_child) is None

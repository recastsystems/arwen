"""A configuration made from WRF namelists runs once a source is named: go --source and import-namelist --source."""

from __future__ import annotations

import shlex
import tomllib
from argparse import Namespace

import pytest

from test_go_dry_run_geography import REAL_GEOGRAPHY_REFUSAL   # before conftest.py's pin replaces it

from gpuwm import cli, config_source
from gpuwm.domain_wizard import experiment_from_text
from gpuwm.ensemble import wofs_recipe

WPS = """&share
 wrf_core = 'ARW', max_dom = 2,
 start_date = '2026-07-28_{hour}:00:00','2026-07-28_{hour}:00:00',
 end_date = '2026-07-29_00:00:00','2026-07-29_00:00:00',
 interval_seconds = 3600,
/
&geogrid
 parent_id = 1, 1, parent_grid_ratio = 1, 3, i_parent_start = 1, 40, j_parent_start = 1, 38,
 e_we = 121, 121, e_sn = 113, 112, dx = 6000, dy = 6000, map_proj = 'lambert',
 ref_lat = {lat}, ref_lon = {lon}, truelat1 = 30.0, truelat2 = 50.0, stand_lon = {lon},
/
"""
INPUT = """&time_control
 run_hours = {hours},
 start_year = 2026, 2026, start_month = 07, 07, start_day = 28, 28, start_hour = {hour}, {hour},
 interval_seconds = 3600, input_from_file = .true., .true., history_interval = 60, 60,
/
&domains
 time_step = 30, max_dom = 2, e_we = 121, 121, e_sn = 113, 112, e_vert = 9, 9,
 eta_levels = 1.0, 0.9, 0.8, 0.7, 0.6, 0.45, 0.3, 0.15, 0.0,
 p_top_requested = 5000, dx = 6000, dy = 6000, grid_id = 1, 2, parent_id = 0, 1,
 i_parent_start = 1, 40, j_parent_start = 1, 38, parent_grid_ratio = 1, 3, parent_time_step_ratio = 1, 3,
 feedback = 0,
/
&physics
 mp_physics = 8, 8, cu_physics = 0, 0, ra_lw_physics = 4, 4, ra_sw_physics = 4, 4, radt = 10, 10,
 bl_pbl_physics = 1, 1, sf_sfclay_physics = 1, 1, sf_surface_physics = 2, 2, num_soil_layers = 4,
/
&dynamics
 diff_opt = 1, 1, km_opt = 4, 4,
/
&bdy_control
 spec_bdy_width = 5, specified = .true.,
/
"""


def _pair(folder, *, lat=40.0, lon=-97.0, hour="06", hours=6):
    wps, inp = folder / "namelist.wps", folder / "namelist.input"
    wps.write_text(WPS.format(lat=lat, lon=lon, hour=hour))
    inp.write_text(INPUT.format(hour=hour, hours=hours))
    return str(wps), str(inp)


def _import(folder, capsys, *extra, name="storm.toml", **where):
    code = cli.main(["import-namelist", *_pair(folder, **where), "--output", str(folder / name), *extra])
    return code, folder / name, capsys.readouterr()


def _next_command(line):
    # Backslashes separate directories in a Windows path. Keep shlex from
    # treating them as escapes while checking that each path is one word.
    assert line.startswith("Next: ")
    return shlex.split(line.removeprefix("Next: ").replace("\\", "/"))


def test_the_import_ends_with_the_command_that_runs_it(tmp_path, capsys):
    tmp_path = tmp_path / "forecast area"
    tmp_path.mkdir()
    code, config, said = _import(tmp_path, capsys)
    assert code == 0 and "fetch" not in tomllib.loads(config.read_text())
    line = next(line for line in said.out.splitlines() if line.startswith("Next: gpuwm go "))
    assert _next_command(line) == ["gpuwm", "go", config.as_posix(), "--source", "hrrr"]
    # Outside HRRR's area the command names a model that reaches it.
    _, config, said = _import(tmp_path, capsys, name="italy.toml", lat=45.0, lon=10.0)
    line = next(line for line in said.out.splitlines() if line.startswith("Next: gpuwm go "))
    assert _next_command(line) == ["gpuwm", "go", config.as_posix(), "--source", "gfs"]


def test_the_import_writes_the_source_it_is_given(tmp_path, capsys):
    code, config, said = _import(tmp_path, capsys, "--source", "hrrr")
    fetch = tomllib.loads(config.read_text())["fetch"]
    assert code == 0
    assert _next_command(said.out.splitlines()[-1]) == ["gpuwm", "go", config.as_posix()]
    assert (fetch["source"], fetch["cycle"], fetch["hours"]) == ("hrrr", "2026-07-28T06", 6)
    south, west, north, east = (float(v) for v in fetch["area"].split(","))
    assert south < 37.0 and north > 43.0 and west < -101.0 and east > -93.0
    code, config, said = _import(tmp_path, capsys, "--source", "hrrr", name="po.toml", lat=45.0, lon=10.0)
    assert code == 2 and not config.exists() and "does not cover this domain" in said.err


def test_go_takes_the_source_and_leaves_the_users_file_alone(tmp_path, capsys):
    _, config, _ = _import(tmp_path, capsys)
    before = config.read_bytes()
    for _ in range(2):          # the same command twice
        args = Namespace(config=config, source="gfs")
        wofs_recipe.prepare_launch(args)
        assert args.config == tmp_path / "storm-gfs.toml" and args.source is None
    assert config.read_bytes() == before
    written = args.config.read_text()
    assert written.startswith(before.decode().rstrip("\n"))
    assert tomllib.loads(written)["fetch"]["cycle"] == "2026-07-28T06"
    # The file that names gfs takes --source gfs as said already, and no other source.
    args = Namespace(config=tmp_path / "storm-gfs.toml", source="gfs")
    wofs_recipe.prepare_launch(args)
    assert args.config == tmp_path / "storm-gfs.toml"
    with pytest.raises(wofs_recipe.LadderRefusal, match="already owns its source"):
        wofs_recipe.prepare_launch(Namespace(config=tmp_path / "storm-gfs.toml", source="hrrr"))


@pytest.mark.parametrize("during_import", [False, True])
def test_era5_import_declares_the_files_that_go_reads(tmp_path, capsys, monkeypatch, during_import):
    from gpuwm.case_data import build_case_data
    from gpuwm.domain_wizard import _PACKAGED_VTABLE
    from gpuwm.fetch import era5_combined_name
    from gpuwm.fortran_namelist import parse_namelist
    from gpuwm.runplan import declared_forcing_fetch

    monkeypatch.setenv("GPUWM_CASE_DATA_ROOT", str(tmp_path))
    options = ("--source", "era5") if during_import else ()
    code, config, said = _import(tmp_path, capsys, *options, hour="08", hours=7)
    assert code == 0, said.err
    if not during_import:
        before = config.read_bytes()
        args = Namespace(config=config, source="era5")
        wofs_recipe.prepare_launch(args)
        assert config.read_bytes() == before
        assert args.config.name == "storm-era5.toml"
        config = args.config
    raw = tomllib.loads(config.read_text())
    hints = raw["fetch"]
    data = build_case_data(raw["case_data"], source=str(config), base_dir=config.parent,
                           require_inputs=False, require_met_inputs=False)
    assert hints["cycle"] == "2026-07-28T08" and hints["hours"] >= 7
    assert hints["era5_provider"] == "arco"
    assert data.forcing == (tmp_path / hints["out"] / era5_combined_name("arco"),)
    assert data.vtable.read_bytes() == _PACKAGED_VTABLE.read_bytes()
    assert data.wps_namelist == config.with_suffix(".namelist.wps")
    share = parse_namelist(data.wps_namelist)["share"]
    assert share["interval_seconds"] == [hints["cadence"] * 3600]
    assert data.forcing_interval_s == hints["cadence"] * 3600
    request = declared_forcing_fetch(raw, data, base_dir=config.parent)
    assert "arco" in request and "--retrieve" in request

    # A repeat should never replace a local mapping or namelist.
    data.wps_namelist.write_text("! user's own WPS input\n")
    data.vtable.write_text("custom mapping\n")
    if during_import:
        assert _import(tmp_path, capsys, *options, hour="08", hours=7)[0] == 0
    else:
        wofs_recipe.prepare_launch(Namespace(config=tmp_path / "storm.toml", source="era5"))
    assert data.wps_namelist.read_text() == "! user's own WPS input\n"
    assert data.vtable.read_text() == "custom mapping\n"


def test_a_start_between_runs_and_a_long_forecast_take_an_earlier_run(tmp_path, capsys):
    """GFS runs every six hours; HRRR's runs of most hours end after 18."""
    _, config, _ = _import(tmp_path, capsys, hour="08", hours=30)
    experiment = experiment_from_text(config.read_text(), source=str(config))
    gfs = config_source.fetch_table_for(experiment, "gfs")
    assert (gfs["cycle"], gfs["forecast_start_hour"], gfs["hours"]) == ("2026-07-28T06", 2, 30)
    hrrr = config_source.fetch_table_for(experiment, "hrrr")
    assert (hrrr["cycle"], hrrr["forecast_start_hour"], hrrr["hours"]) == ("2026-07-28T06", 2, 30)


def test_a_config_without_a_source_is_told_the_command(tmp_path, capsys):
    from gpuwm.go_cli import NO_SOURCE
    assert "gpuwm go storm.toml --source" in NO_SOURCE.format(config="storm.toml")


@pytest.mark.parametrize("option", [(), ("--source", "gfs")])
def test_the_geography_the_namelist_names_reaches_the_run(tmp_path, capsys, option):
    """`geog_data_res = '30s'` imported, and the printed next command then
    built the default soil: no file told `gpuwm go` what the pair named."""
    from gpuwm.companion_domains import configuration_wps_namelist
    from gpuwm.fortran_namelist import parse_namelist

    wps = WPS.replace("dx = 6000,", "geog_data_res = 'modis_lai+30s', '30s', dx = 6000,", 1)
    config = tmp_path / "storm.toml"
    (tmp_path / "namelist.wps").write_text(wps.format(lat=40.0, lon=-97.0, hour="06"))
    (tmp_path / "namelist.input").write_text(INPUT.format(hour="06", hours=6))
    command = ["import-namelist", str(tmp_path / "namelist.wps"),
               str(tmp_path / "namelist.input"), "--output", str(config), *option]
    assert cli.main(command) == 0
    assert "storm.namelist.wps (geog_data_res = 'modis_lai+30s', '30s'" in capsys.readouterr().out
    if not option:
        config = config_source.go_config_with_source(Namespace(source="gfs"), config)
    payload = tomllib.loads(config.read_text())
    used = configuration_wps_namelist(
        config, experiment_from_text(config.read_text(), source="t"), raw=payload,
        into=tmp_path / "run")
    tables = parse_namelist(used)
    assert tables["geogrid"]["geog_data_res"] == ["modis_lai+30s", "30s"]
    assert tables["share"]["interval_seconds"] == [payload["fetch"]["cadence"] * 3600]

    # The same pair on WPS's default datasets takes the file away again.
    (tmp_path / "namelist.wps").write_text(WPS.format(lat=40.0, lon=-97.0, hour="06"))
    assert cli.main(command) == 0
    assert not (tmp_path / "storm.namelist.wps").exists()
    if not option:
        config = config_source.go_config_with_source(Namespace(source="gfs"), tmp_path / "storm.toml")
        assert not config.with_name(f"{config.stem}.namelist.wps").exists()


def test_an_import_leaves_a_users_own_companion_namelist_alone(tmp_path, capsys):
    own = tmp_path / "storm.namelist.wps"
    text = "! Sud-Tirol, M\u00fcller\n&share\n/\n".encode("cp1252")    # an editor's own encoding
    own.write_bytes(text)
    code, config, said = _import(tmp_path, capsys)
    assert code == 0 and own.read_bytes() == text
    assert "was there already" in said.out
    copied = config_source.go_config_with_source(Namespace(source="gfs"), config)
    assert copied.with_name(f"{copied.stem}.namelist.wps").read_bytes() == text


@pytest.mark.parametrize("source", ["gfs", "hrrr"])
def test_an_imported_configuration_may_be_edited_afterwards(tmp_path, source):
    """The namelist the import wrote kept the first grid: `gpuwm go` on the
    edited file stopped, on HRRR for two files its user had never seen."""
    from gpuwm.companion_domains import configuration_wps_namelist
    from gpuwm.fortran_namelist import parse_namelist
    from gpuwm.hrrr_route_inputs import run_route_inputs
    from gpuwm.native_wrf_contract import validate_wps_geometry
    config = _imported_with(tmp_path, "'modis_lai+30s', '30s'", source)
    beside = tmp_path / "storm.namelist.wps"
    first = beside.read_bytes()
    text = config.read_text()

    def ask():
        exp = experiment_from_text(config.read_text(), source="t")
        if source == "hrrr":
            assert run_route_inputs(config, exp, raw=tomllib.loads(config.read_text())) is None
        else:
            assert configuration_wps_namelist(config, exp, raw=tomllib.loads(config.read_text())) == beside
        validate_wps_geometry(exp, beside, source_name=source)
        return parse_namelist(beside)["geogrid"]
    ask()
    assert beside.read_bytes() == first             # nothing changed, nothing written
    config.write_text(text.replace("nx = 120\n", "nx = 111\n", 1))
    grid = ask()
    assert grid["e_we"] == [112, 121] and grid["geog_data_res"] == ["modis_lai+30s", "30s"]


def _imported_with(tmp_path, tokens, source="gfs"):
    wps = WPS.replace("dx = 6000,", f"geog_data_res = {tokens}, dx = 6000,", 1)
    (tmp_path / "namelist.wps").write_text(wps.format(lat=40.0, lon=-97.0, hour="06"))
    (tmp_path / "namelist.input").write_text(INPUT.format(hour="06", hours=6))
    config = tmp_path / "storm.toml"
    assert cli.main(["import-namelist", str(tmp_path / "namelist.wps"), str(tmp_path / "namelist.input"),
                     "--output", str(config), "--source", source]) == 0
    return config


@pytest.mark.parametrize("token", ["5m", "lowres"])
def test_a_run_on_the_low_resolution_sets_reads_them_or_says_where_they_are(tmp_path, capsys, token):
    """No archive of them is fetched here: `gpuwm go` ended in a traceback,
    over a tree that holds them too."""
    from gpuwm.geog_area import run_tree
    from gpuwm.geog_assets import geography_for_run
    config, root = _imported_with(tmp_path, f"'{token}', 'default'"), tmp_path / "geog"
    root.mkdir()
    told = REAL_GEOGRAPHY_REFUSAL(root, config=config)
    assert all(word in told for word in ("topo_gmted2010_5m", str(root), "NCAR", "storm.namelist.wps"))
    capsys.readouterr()
    assert cli.main(["fetch-geog", "--config", str(config), "--root", str(root)]) == 2
    assert "not among the datasets gpuwm fetch-geog downloads" in capsys.readouterr().err
    for path in geography_for_run(config)["paths"]:
        (root / path).mkdir(parents=True)
        (root / path / "index").write_text("type=continuous\n")
    assert REAL_GEOGRAPHY_REFUSAL(root, config=config) is None
    assert run_tree(root, config) == root


def test_soil_data_fetched_by_name_only_comes_with_its_command(tmp_path):
    """`geog_data_res = '30s'`: the refusal named only the command that
    stages the whole world, and stayed when the two sets were there."""
    from gpuwm.geog_area import fetch_note
    from gpuwm.geog_assets import GeogFetchError
    config, root = _imported_with(tmp_path, "'30s', '30s'"), tmp_path / "geog"
    root.mkdir()
    with pytest.raises(GeogFetchError) as told:
        fetch_note(root, config)
    assert (f"gpuwm fetch-geog --datasets soiltype_bot_30s,soiltype_top_30s --root {root / 'regional'}"
            in str(told.value))
    for name in ("soiltype_top_30s", "soiltype_bot_30s"):
        (root / "regional" / name).mkdir(parents=True)
        (root / "regional" / name / "index").write_text(
            "type=categorical\nprojection=regular_ll\ndx=1.0\ndy=1.0\nknown_x=1.0\nknown_y=1.0\n"
            "known_lat=-89.5\nknown_lon=-179.5\nwordsize=1\ntile_x=60\ntile_y=60\ntile_z=16\n")
    assert "fetches this run's own tiles first" in fetch_note(root, config)

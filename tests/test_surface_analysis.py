from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from conftest import requires_gpu
from gpuwm.surface_analysis import selected_records, SurfaceAnalysis, SOURCE_TABLE

def row(time="2024-01-01T00:00:00Z", **kw):
    return dict(target="SST", mask="ocean", valid_time=time,
                interval_seconds=86400, filename="0.f32", **kw)

def test_source_clock_never_looks_ahead_and_refuses_stale():
    records = [row(), {**row("2024-01-02T00:00:00Z"), "filename": "1.f32"}]
    t = datetime(2024, 1, 1, tzinfo=timezone.utc).timestamp()
    assert selected_records(records, t+86399)[0]["filename"] == "0.f32"
    assert selected_records(records, t+86400)[0]["filename"] == "1.f32"
    with pytest.raises(ValueError, match="future data"):
        selected_records(records, t-1)
    with pytest.raises(ValueError, match="stale SST"):
        selected_records(records, t+172800)
    with pytest.raises(ValueError, match="duplicate"):
        selected_records([row(), row()], t)

def test_new_source_is_a_table_row():
    table = json.loads(SOURCE_TABLE.read_text())
    assert set(table["sources"]) == {"oisst", "ghrsst-l4", "glsea", "osi-saf", "wrf-lower-boundary"}
    for source in table["sources"].values():
        assert source["interval_seconds"] > 0
        assert all(f["target"] in ("SST", "SEAICE", "VEGFRA", "ALBBCK") for f in source["fields"])

def test_glsea_matches_published_erddap_metadata():
    # NOAA GLSEA_ACSPO_GCS and GLSEA_GCS both declare these CF names.
    # A fixture generated from a mistaken row cannot detect this drift.
    source = json.loads(SOURCE_TABLE.read_text())["sources"]["glsea"]
    assert (source["latitude"], source["longitude"], source["time"]) == (
        "latitude", "longitude", "time")
    assert source["fields"][0]["variable"] == "sst"
    assert "degree_C" in source["fields"][0]["units"]

def fixture_manifest(tmp_path):
    def plane(name, values):
        data = np.asarray(values, dtype="<f4").tobytes()
        (tmp_path/name).write_bytes(data)
        return {"filename": name, "sha256": hashlib.sha256(data).hexdigest()}
    record = {**row(), **plane("0.f32", [280, 281])}
    manifest = dict(schema="gpuwm-surface-analysis-v1", time_policy="hold-latest-no-lookahead",
                    coordinates_sha256=hashlib.sha256(np.asarray([42,42,0,1],dtype="<f4").tobytes()).hexdigest(),
                    shape=[1,2], records=[record], water=plane("water.f32", [1,1]), lake=plane("lake.f32", [0,0]))
    path = tmp_path/"manifest.json"
    path.write_text(json.dumps(manifest))
    return path

@pytest.mark.gpu
@requires_gpu
def test_runtime_binds_shape_time_masks_and_content(tmp_path):
    path = fixture_manifest(tmp_path)
    cfg = SimpleNamespace()
    coords = dict(latitude=np.asarray([[42,42]]), longitude=np.asarray([[0,1]]))
    bound = SurfaceAnalysis(path, shape=(1,2), start_time="2024-01-01T00:00:00Z", cfg=cfg, **coords)
    assert bound.water.tolist() == [[1,1]]
    with pytest.raises(ValueError, match="grid shape"):
        SurfaceAnalysis(path, shape=(2,1), start_time="2024-01-01", cfg=cfg, **coords)
    with pytest.raises(ValueError, match="absolute"):
        SurfaceAnalysis(path, shape=(1,2), start_time=None, cfg=cfg, **coords)
    with pytest.raises(ValueError, match="same location"):
        SurfaceAnalysis(path, shape=(1,2), start_time="2024-01-01", cfg=cfg, latitude=[[42,42]], longitude=[[1,2]])
    (tmp_path/"water.f32").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="changed"):
        SurfaceAnalysis(path, shape=(1,2), start_time="2024-01-01", cfg=cfg, **coords)

@pytest.mark.gpu
@requires_gpu
def test_the_stream_of_a_nest_that_starts_later_holds_from_its_own_start(tmp_path):
    """Its stream begins at the nest's start; the run's start, from which its clock counts, lies before it."""
    path = fixture_manifest(tmp_path)
    cfg, coords = SimpleNamespace(), dict(latitude=np.asarray([[42,42]]), longitude=np.asarray([[0,1]]))
    early = "2023-12-31T23:00:00Z"
    with pytest.raises(ValueError, match="starts after the model time"):
        SurfaceAnalysis(path, shape=(1,2), start_time=early, cfg=cfg, **coords)
    document = json.loads(path.read_text())
    path.write_text(json.dumps({**document, "domain_start": "2024-01-01T00:00:00"}))
    bound = SurfaceAnalysis(path, shape=(1,2), start_time=early, cfg=cfg, **coords)
    assert bound.start == bound.next_update
    path.write_text(json.dumps({**document, "domain_start": "2023-12-31T23:30:00"}))
    with pytest.raises(ValueError, match="starts after the model time"):
        SurfaceAnalysis(path, shape=(1,2), start_time=early, cfg=cfg, **coords)

def _three_times(tmp_path, first):
    """A sea of 280 K at 0 h, 283 K at 6 h and 286 K at 12 h, from ``first`` on, for a nest that starts at 6.5 h."""
    path = fixture_manifest(tmp_path)
    document, records = json.loads(path.read_text()), []
    for index in range(first, 3):
        data = np.full((1, 2), 280 + 3*index, dtype="<f4").tobytes()
        (tmp_path/f"{index}.f32").write_bytes(data)
        records.append({**row(f"2024-01-01T{6*index:02d}:00:00Z"), "interval_seconds": 21600, "filename": f"{index}.f32",
                        "sha256": hashlib.sha256(data).hexdigest()})
    path.write_text(json.dumps({**document, "records": records, "domain_start": "2024-01-01T06:30:00"}))
    return path

@pytest.mark.parametrize("first", [0, 1])
@pytest.mark.parametrize("parts", [False, True])
def test_a_nest_that_starts_later_starts_with_the_sea_of_its_own_start(tmp_path, first, parts):
    """Its clock counts from the run's start: the first step loads the record that holds at 6.5 h, not the run's first."""
    from gpuwm.core.sea_windows import DomainSea
    sea = SurfaceAnalysis(_three_times(tmp_path, first), shape=(1,2), start_time="2024-01-01", cfg=SimpleNamespace(),
                          latitude=np.asarray([[42,42]]), longitude=np.asarray([[0,1]]), whole=False)
    def loads(hour):
        if parts:
            return [float(planes[0][0, 0]) for _row, planes in domain.due(3600*hour)]
        return [float(sea.plane(one)[0, 0]) for one in sea.due(3600*hour)]
    domain = DomainSea(sea)
    assert loads(6.5) == [283.0]
    assert loads(6.75) == loads(11.75) == []        # it holds until the next one
    assert loads(12) == [286.0]

def test_the_manifest_names_the_start_of_a_later_nest(tmp_path, monkeypatch):
    import subprocess
    from datetime import datetime
    from gpuwm import netcdf_bridge, prep_output, surface_analysis
    monkeypatch.setattr(netcdf_bridge, "resolve_netcdf_bin", lambda: "rw_netcdf")
    monkeypatch.setattr(prep_output, "run_tool", lambda *_a, **_k: SimpleNamespace(stdout="surface_analysis_v4"))
    def rust(command, check):
        output = Path(command[-1]); output.mkdir(); (output/"manifest.json").write_text('{"shape": [1, 2]}')
    monkeypatch.setattr(subprocess, "run", rust)
    def prepared(name, **late):
        return json.loads(surface_analysis.prepare_analysis(tmp_path/"grid", [], tmp_path/name, **late).read_text())
    assert prepared("a") == {"shape": [1, 2]}
    assert prepared("b", domain_start=datetime(2024, 1, 1, 6)) == {"shape": [1, 2], "domain_start": "2024-01-01T06:00:00"}

def test_inactive_arm_does_not_bind_or_read():
    from gpuwm.surface_analysis import bind_surface_analysis
    driver = SimpleNamespace()
    bind_surface_analysis(driver, SimpleNamespace(sst_update=0), None)
    assert not hasattr(driver, "surface_analysis")

def test_sst_update_is_admitted_and_carried():
    from gpuwm.namelist_import import PHYSICS_PINS
    from gpuwm.config import RunConfig, validate_run_config
    from dataclasses import replace
    cfg = RunConfig(nx=8, ny=8, nz=8, dx=1000, dy=1000, ztop=8000, dt=1, run_seconds=10)
    assert not any(r[0] == "sst_update" for r in PHYSICS_PINS)
    assert validate_run_config(replace(cfg, sst_update=1)).sst_update == 1
    with pytest.raises(ValueError, match="integer"):
        validate_run_config(replace(cfg, sst_update=True))


def test_disabled_surface_source_roundtrips_its_omitted_restart_keys():
    from dataclasses import replace
    from gpuwm.config import RunConfig
    from gpuwm.io.restart import configuration_echo, _require_config_match, RestartMismatchError
    cfg = RunConfig(nx=8, ny=8, nz=8, dx=1000., dy=1000., ztop=8000., dt=30., run_seconds=120.)
    header = configuration_echo(cfg)
    assert "sst_update" not in header and "surface_analysis" not in header
    _require_config_match(header, cfg, "checkpoint")
    _require_config_match(header, replace(cfg, surface_analysis="inactive-source.json"), "checkpoint")
    with pytest.raises(RestartMismatchError, match="sst_update"):
        _require_config_match(header, replace(cfg, sst_update=1, surface_analysis="active-source.json"), "checkpoint")


def test_enabled_surface_source_keeps_binding_its_restart_identity():
    from dataclasses import replace
    from gpuwm.config import RunConfig
    from gpuwm.io.restart import configuration_echo, _require_config_match, RestartMismatchError
    cfg = RunConfig(nx=8, ny=8, nz=8, dx=1000., dy=1000., ztop=8000., dt=30., run_seconds=120., sst_update=1, surface_analysis="source.json")
    header = configuration_echo(cfg)
    _require_config_match(header, cfg, "checkpoint")
    with pytest.raises(RestartMismatchError, match="surface_analysis"):
        _require_config_match(header, replace(cfg, surface_analysis="different-source.json"), "checkpoint")
    with pytest.raises(RestartMismatchError, match="sst_update"):
        _require_config_match(header, replace(cfg, sst_update=0), "checkpoint")


def test_rw_wps_wrflowinp_runs_as_the_page_writes_it(tmp_path, monkeypatch, capsys):
    # docs/surface-analysis.md: the installed rw-wps refused its own
    # documented command ("unrecognized arguments: wrflowinp ...").
    from gpuwm import source_cli, surface_analysis
    inputs = [tmp_path/"met_em.d01.TIME1.nc", tmp_path/"met_em.d01.TIME2.nc"]
    output = tmp_path/"wrflowinp_d01"
    argv = ["wrflowinp", "--input", str(inputs[0]), "--input", str(inputs[1]),
            "--sf-surface-physics", "3", "--output", str(output)]
    with pytest.raises(SystemExit) as stop:
        source_cli.main(argv)
    assert stop.value.code == 2
    assert f"no such file: {inputs[0]}" in capsys.readouterr().err
    for path in inputs:
        path.write_bytes(b"met_em")
    asked = []
    monkeypatch.setattr(surface_analysis, "produce_wrflowinp",
                        lambda files, out, *, surface_physics: asked.append(
                            (files, out, surface_physics)) or {"status": "written"})
    assert source_cli.main(argv) == 0
    assert asked == [(inputs, output, 3)]
    assert json.loads(capsys.readouterr().out) == {"status": "written"}

"""A preparation is not reused once an input it reads by name alone has changed."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from gpuwm import stage_reuse
from gpuwm.preparation_inputs import geography_stamps
from gpuwm.runplan import _prepare_stage

ENGINE = {"identity_source": "git", "git_commit": "1" * 40}


@pytest.fixture
def stage(tmp_path, monkeypatch):
    """One preparation stage run again and again in one folder; answers what each pass decided."""
    monkeypatch.setattr(stage_reuse, "engine_source_identity", lambda: dict(ENGINE))
    root = tmp_path / "run" / "prepared"

    def prepare():
        cache = root / "native" / "prepared-cache"
        cache.mkdir(parents=True)
        (cache / "header.json").write_text(json.dumps(
            {"status": "READY", "identity": {"namelist_sha256": "b" * 64}}))

    return lambda *arguments: _prepare_stage(
        root, arguments=["-m", "gpuwm.source_cli", *map(str, arguments)], stated={}, run=prepare)


def _geography(root: Path) -> Path:
    for name in ("topo_gmted2010_30s", "orogwd_10m/con"):
        (root / name).mkdir(parents=True)
        (root / name / "index").write_text("type=continuous\n")
        (root / name / "00001-01200.00001-01200").write_bytes(b"tile")
    return root


def _fields(decision) -> str:
    return " ".join(row["field"] for row in decision["differences"])


def test_a_replaced_geography_is_prepared_again(stage, tmp_path):
    root = _geography(tmp_path / "WPS_GEOG")
    assert stage("--geog-root", root)["decision"] == stage_reuse.BUILD
    assert stage("--geog-root", root)["decision"] == stage_reuse.REUSE

    tile = root / "topo_gmted2010_30s" / "00001-01200.00001-01200"
    before = tile.stat()
    tile.write_bytes(b"TILE")       # a repaired tile keeps its name and size
    os.utime(tile, ns=(before.st_atime_ns, before.st_mtime_ns + 10**9))
    answer = stage("--geog-root", root)
    assert answer["decision"] == stage_reuse.REBUILD
    assert "geography data set topo_gmted2010_30s" in answer["reason"]
    assert stage("--geog-root", root)["decision"] == stage_reuse.REUSE


def test_another_geography_of_the_same_folder_name_is_prepared_again(stage, tmp_path):
    first = _geography(tmp_path / "one" / "WPS_GEOG")
    second = _geography(tmp_path / "two" / "WPS_GEOG")
    (second / "orogwd_10m" / "con" / "00001-01200.00001-01200").write_bytes(b"longer tile")
    stage("--geog-root", first)
    answer = stage("--geog-root", second)
    assert answer["decision"] == stage_reuse.REBUILD
    assert "geography data set orogwd_10m/con" in _fields(answer)


def test_a_moved_geography_and_files_beside_the_data_sets_keep_the_preparation(stage, tmp_path):
    root = _geography(tmp_path / "WPS_GEOG")
    stage("--geog-root", root)
    (root / "geog-fetch-manifest.json").write_text("{}")
    (root / ".fetch-geog").mkdir()
    (tmp_path / "elsewhere").mkdir()
    moved = root.rename(tmp_path / "elsewhere" / "WPS_GEOG")
    assert stage("--geog-root", moved)["decision"] == stage_reuse.REUSE


def test_the_geography_of_the_configuration_counts_too(stage, tmp_path):
    """The ERA5 archive route names its geography in [case_data] and gives no --geog-root."""
    root = _geography(tmp_path / "WPS_GEOG")
    config = tmp_path / "experiment.toml"
    config.write_text(f'[case_data]\ngeog_root = "{root.as_posix()}"\n')
    stage("--experiment-config", config)
    assert stage("--experiment-config", config)["decision"] == stage_reuse.REUSE
    (root / "topo_gmted2010_30s" / "index").write_text("type=continuous\nrow_order=top_bottom\n")
    assert stage("--experiment-config", config)["decision"] == stage_reuse.REBUILD


def test_linked_data_sets_end_and_are_told_apart(tmp_path):
    root = _geography(tmp_path / "WPS_GEOG")
    other = _geography(tmp_path / "other")
    try:
        (root / "topo_gmted2010_30s" / "topo_gmted2010_30s").symlink_to(root / "topo_gmted2010_30s")
        (root / "linked").symlink_to(root / "topo_gmted2010_30s")
        first = geography_stamps(root)
        (root / "linked").unlink()
        (root / "linked").symlink_to(root / "orogwd_10m" / "con")
        second = geography_stamps(root)
        (root / "linked").unlink()
        (root / "linked").symlink_to(other / "topo_gmted2010_30s")
        third = geography_stamps(root)
    except OSError:
        pytest.skip("no links here")
    changed = {name for name in {*first, *second} if first.get(name) != second.get(name)}
    assert changed
    assert third != second


def test_a_folder_that_cannot_be_read_stops_no_repeated_run(stage, tmp_path):
    """The lost+found of a geography on a disk of its own, and a link into itself."""
    root = _geography(tmp_path / "WPS_GEOG")
    closed = root / "lost+found"
    closed.mkdir()
    try:
        (root / "loop").symlink_to(root / "loop")
    except OSError:
        pytest.skip("no links here")
    closed.chmod(0)
    try:
        assert "topo_gmted2010_30s" in geography_stamps(root)
        stage("--geog-root", root)
        assert stage("--geog-root", root)["decision"] == stage_reuse.REUSE
    finally:
        closed.chmod(0o755)


def _aerosol_file(path: Path, value: float) -> Path:
    """One small, whole record of WRF's monthly aerosol file, which is what the search asks of it."""
    import struct
    records = (struct.pack(">i", 5), b" " * 140 + struct.pack(">fiii", 1.0, 2, 2, 0), b"\0" * 28, b"\0" * 4,
               struct.pack(">4f", *[value] * 4))
    path.write_bytes(b"".join(struct.pack(">i", len(r)) + r + struct.pack(">i", len(r)) for r in records))
    return path


def _aerosol_config(tmp_path: Path, extra: str) -> Path:
    text = (Path(__file__).parents[1] / "configs" / "hrrr_v4_vertical_order5.toml").read_text(encoding="utf-8")
    config = tmp_path / "experiment.toml"
    config.write_text(text.replace("[shared]\n", "[shared]\n" + extra), encoding="utf-8")
    return config


@pytest.mark.parametrize("named", ["configuration", "environment"])
def test_another_aerosol_climatology_at_the_same_path_is_prepared_again(stage, tmp_path, monkeypatch, named):
    data = _aerosol_file(tmp_path / "QNWFA_QNIFA_SIGMA_MONTHLY.dat", 1.0)
    if named == "environment":
        monkeypatch.setenv("GPUWM_WIF_CLIMATOLOGY", str(data))
        config = _aerosol_config(tmp_path, "")
    else:
        monkeypatch.delenv("GPUWM_WIF_CLIMATOLOGY", raising=False)
        config = _aerosol_config(tmp_path, f'wif_climatology_path = "{data.as_posix()}"\n')
    stage("--experiment-config", config)
    assert stage("--experiment-config", config)["decision"] == stage_reuse.REUSE
    _aerosol_file(data, 2.0)
    answer = stage("--experiment-config", config)
    assert answer["decision"] == stage_reuse.REBUILD
    assert "aerosol climatology of d01" in answer["reason"]
    data.unlink()       # gone is not changed: the prepared input still holds the file it was made from
    assert stage("--experiment-config", config)["decision"] == stage_reuse.REUSE


def test_a_supplement_written_anew_or_exchanged_is_prepared_again(stage, tmp_path):
    first, second, other = (tmp_path / name for name in ("a.grib2", "b.grib2", "c.grib2"))
    for path in (first, second, other):
        path.write_bytes(path.name.encode())
    given = ("--supplement", f"soil={first}", "--supplement", f"snow={second}")
    stage(*given)
    assert stage(*given)["decision"] == stage_reuse.REUSE
    first.write_bytes(b"another analysis")
    answer = stage(*given)
    assert answer["decision"] == stage_reuse.REBUILD
    assert "file of --supplement soil a.grib2" in answer["reason"]
    # Only the last of a repeated option was compared.
    other.write_bytes(first.read_bytes())
    answer = stage("--supplement", f"soil={other}", "--supplement", f"snow={second}")
    assert answer["decision"] == stage_reuse.REBUILD
    assert "arguments --supplement" in _fields(answer)


def test_a_start_analysis_written_anew_is_prepared_again(stage, tmp_path):
    (tmp_path / "analysis.grib2").write_bytes(b"00Z")
    inventory = tmp_path / "initial.json"
    inventory.write_text(json.dumps({"schema": "s", "source": "rrfs", "input_files": ["analysis.grib2"],
                                     "supplements": {}}))
    stage("--initial-inputs", inventory)
    assert stage("--initial-inputs", inventory)["decision"] == stage_reuse.REUSE
    (tmp_path / "analysis.grib2").write_bytes(b"06Z")
    assert stage("--initial-inputs", inventory)["decision"] == stage_reuse.REBUILD


def test_a_water_temperature_file_written_anew_is_prepared_again(stage, tmp_path):
    """A tree took yesterday's sea; one domain was refused at every retry for the file's other digest."""
    config = tmp_path / "experiment.toml"
    config.write_text('[case_data]\nwater_temperature_overlay = "sst.nc"\n')
    (tmp_path / "sst.nc").write_bytes(b"Monday")
    stage("--experiment-config", config)
    assert stage("--experiment-config", config)["decision"] == stage_reuse.REUSE
    (tmp_path / "sst.nc").write_bytes(b"Tuesday")
    answer = stage("--experiment-config", config)
    assert answer["decision"] == stage_reuse.REBUILD
    assert "water_temperature_overlay sst.nc" in answer["reason"]

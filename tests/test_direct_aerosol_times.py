"""Several GFS forcing times with an aerosol scheme, side by side, through prepare_gfs_wrf.

The decode, the geography and the soil use small fixtures. The projection,
the mapping, the initialization, the climatology and the boundary tables
are the preparation's own.
"""
from __future__ import annotations

from datetime import timedelta
import json
import struct
from threading import current_thread

import numpy as np
import pytest

from gpuwm import gfs_direct
from gpuwm.experiment import load_experiment
from gpuwm.ingest import boundary_real, preparation_workers, prepared_cache
from gpuwm.ingest.grib import Era5Snapshot

from test_boundary_real import _projection_case, _same
from test_gfs_chained_tree import _RecordingCacheStream
from test_gfs_initial_perturbation import _cpu_preparation, _fetched_ladder, _sha
from wif_intermediate_stub import _record

HOURS = (0, 1, 2, 3, 4)
MONTHS = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split()


def _climatology(path):
    """Twelve months of a coarse global climatology in WRF's file form."""
    nx, ny = 36, 19
    lat, lon = np.meshgrid(np.linspace(-1., 1., ny), np.linspace(0., 6., nx), indexing="ij")
    projection = bytes(8) + struct.pack(">fffff", -90., -180., 10., 10., 6370.)
    with open(path, "wb") as out:
        for month, label in enumerate(MONTHS):
            for name, top in (("QNWFA", 3.e9), ("QNIFA", 4.e5), ("P_WIF", 1.e5)):
                for level in range(6):
                    fall = 1. - level * .196
                    field = (top * fall * np.ones((ny, nx)) if name == "P_WIF" else
                             top * fall * (1.2 + .3 * np.sin(lon + month) * lat))
                    header = bytearray(192)
                    header[60:69] = f"{name}_{label}".ljust(9).encode("ascii")
                    header[140:156] = struct.pack(">fiii", level + 1., nx, ny, 0)
                    for payload in (struct.pack(">i", 5), bytes(header), projection,
                                    struct.pack(">i", 0), field.astype(">f4").tobytes()):
                        out.write(_record(payload))


@pytest.fixture
def door(monkeypatch, tmp_path):
    from gpuwm.cli import main

    climatology = tmp_path / "QNWFA_QNIFA_SIGMA_MONTHLY.dat"
    _climatology(climatology)
    monkeypatch.setenv("GPUWM_WIF_CLIMATOLOGY", str(climatology))
    config = tmp_path / "experiment.toml"
    assert main(["domain", "--point=35.3,-97.5", "--root-dx", "12", "--vram-gib", "4.5",
                 "--source", "gfs", "--hours", str(HOURS[-1]),
                 "--cycle", "2026-09-05T00", "--out", str(config)]) == 0
    exp = load_experiment(config)
    run = exp.root.run
    real = {name: getattr(gfs_direct, name) for name in (
        "resolve_preprocess_backend", "validate_native_lambert_contracts",
        "_validate_grid_and_vertical_contract", "orient_global_source_longitudes",
        "interpolate_era5_to_lambert", "initialize_real", "StateBoundaryFrames",
        "attach_lateral_boundaries")}
    _cpu_preparation(monkeypatch, exp)
    for name, function in real.items():
        monkeypatch.setattr(gfs_direct, name, function)

    source = _projection_case(True, ny=run.ny, nx=run.nx, nsrc=12, top=20.)[0]
    static = _projection_case(True, ny=run.ny, nx=run.nx)[3]
    static.update(LU_INDEX=np.ones_like(static["HGT_M"]), SCT_DOM=np.ones_like(static["HGT_M"]),
                  TMN=np.full_like(static["HGT_M"], 285.))
    monkeypatch.setattr(gfs_direct, "_static_from_geog", lambda *_a, **_k: (static, {}, None))

    def at(hour):
        fields = dict(source.fields)
        fields["T"] = fields["T"] + hour / 8.
        fields["U"] = fields["U"] - hour / 16.
        return Era5Snapshot(exp.start_time + timedelta(hours=hour), source.levels_hpa,
                            source.latitude, source.longitude, fields,
                            analyzed_species=source.analyzed_species)

    monkeypatch.setattr(gfs_direct, "_load_bridge_snapshots",
                        lambda *_a, **_k: tuple(map(at, HOURS)))
    intervals = {}

    class Stream(_RecordingCacheStream):
        def write_segment(self, index, interval):
            intervals[index] = interval
            return super().write_segment(index, interval)

    monkeypatch.setattr(prepared_cache, "PreparedCacheStream", Stream)
    monkeypatch.setattr(gfs_direct, "_canonical_surface", lambda _: {})

    roles = {"experiment_config": config, "wps_namelist": tmp_path / "experiment.namelist.wps",
             "bridge": tmp_path / "bridge"}
    for hour in HOURS:
        roles[f"grib-f{hour:03d}"] = tmp_path / f"grib-f{hour:03d}"
    for role, path in roles.items():
        if role not in ("experiment_config", "wps_namelist"):
            path.write_text(role, encoding="utf-8")
    roles["bridge"].chmod(0o700)
    roles["series"] = tmp_path / "series.tsv"
    roles["series"].write_text("".join(f"{hour}\tgrib-f{hour:03d}\t{96 if hour else 81}\n" for hour in HOURS))
    manifest = tmp_path / "input-manifest.json"
    manifest.write_text(json.dumps({
        "schema": gfs_direct.INPUT_MANIFEST_SCHEMA,
        "source": {"model": "GFS", "product": "pgrb2.0p25",
                   "cycle": "2026-09-05T00:00:00Z", **_fetched_ladder(config)},
        "files": {role: {"name": path.name, "sha256": _sha(path)}
                  for role, path in roles.items()}}))

    def prepare(name):
        intervals.clear()
        gfs_direct.prepare_gfs_wrf(
            series=roles["series"], cycle="2026-09-05_00:00:00", bridge=roles["bridge"],
            wps_namelist=roles["wps_namelist"], experiment_config=config,
            input_manifest=manifest, input_manifest_sha256=_sha(manifest),
            output_root=tmp_path / name, static_input=None, static_receipt=None,
            geog_root=tmp_path / "geog", preprocess_backend="cpu", stock_wrf_export=False)
        return dict(intervals)

    return prepare, run


def test_aerosol_forcing_times_side_by_side_through_the_door(door, monkeypatch):
    prepare, run = door
    assert run.mp_physics == 28
    monkeypatch.setenv(preparation_workers.FORCING_TIME_WORKERS_ENV, "3")
    packed = []
    threads = set()
    can_pack, initialize = boundary_real._can_pack, gfs_direct.initialize_real

    def on_thread(*args, **kwargs):
        threads.add(current_thread().name)
        return initialize(*args, **kwargs)

    monkeypatch.setattr(gfs_direct, "initialize_real", on_thread)
    monkeypatch.setattr(boundary_real, "_can_pack",
                        lambda *a: packed.append(can_pack(*a)) or packed[-1])
    strips = prepare("strips")
    assert any(packed) and len(threads) >= 3
    monkeypatch.setattr(boundary_real, "_can_pack", lambda *_: False)
    whole = prepare("whole")
    assert strips.keys() == whole.keys() == set(range(len(HOURS) - 1))
    for index, interval in whole.items():
        assert {"nwfa", "nifa"} <= interval.fields.keys() == strips[index].fields.keys()
        for name, sides in interval.fields.items():
            for side in ("west", "east", "south", "north"):
                a, b = getattr(sides, side), getattr(strips[index].fields[name], side)
                _same(np.asarray(a.value), np.asarray(b.value))
                _same(np.asarray(a.tendency), np.asarray(b.tendency))

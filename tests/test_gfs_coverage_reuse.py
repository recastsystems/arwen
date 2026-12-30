"""Ordinary GFS leads need two surface planes for their shared lake search."""
from datetime import datetime
from types import SimpleNamespace

import numpy as np

from gpuwm import gfs_direct as gfs


def test_coverage_reads_pressure_fields_only_on_changed_support(tmp_path, monkeypatch):
    def target():
        return np.array([[2.1]]), np.array([[3.2]])

    grid = SimpleNamespace(latlon_mass=target, latlon_u=target, latlon_v=target)
    lakes = np.array([[True]])
    hours = (6, 7, 8, 9)
    fields = {}
    for hour in hours:
        skin = np.full((8, 9), 270.0 + hour)
        land = np.ones_like(skin)
        land[2, 3] = 0.0
        if hour >= 8:
            skin[2, 3] = np.nan
        if hour == 9:
            land[2, 4] = 0.0
        fields[hour] = {"SKINTEMP": skin, "LANDSEA": land}

    def read(path, shape):
        hour = int(path.parent.name[1:])
        return fields[hour].get(path.stem, np.zeros(shape))

    monkeypatch.setattr(gfs, "_read_f32", read)
    snapshots = gfs._BridgeSnapshots(
        root=tmp_path, cycle=datetime(2020, 1, 1), hours=hours,
        levels_hpa=np.array([500.0]), latitude=np.arange(8.0),
        longitude=np.arange(9.0), ny=8, nx=9)
    expected = {f"f{hour:03d}": gfs._source_coverage_receipt(snapshot, grid, lakes)
                for hour, snapshot in zip(hours, snapshots)}
    loaded = []
    original = gfs._bridge_snapshot

    def load(*args, **kwargs):
        loaded.append(args[2])
        return original(*args, **kwargs)

    monkeypatch.setattr(gfs, "_bridge_snapshot", load)
    actual = gfs._decoded_source_coverage(snapshots[:], grid, lakes)
    assert actual == expected
    assert actual["f006"]["staggerings"] is not actual["f007"]["staggerings"]
    assert loaded == [6, 8, 9]
    assert actual["f008"]["lake_cells_without_source_water"] == 1
    assert "lake_cells_without_source_water" not in actual["f009"]

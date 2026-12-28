"""The runner rechecks the archived fields before accepting a reviewed slope."""

import numpy as np
import pytest

from conftest import requires_netcdf_bridge
from gpuwm import child_inputs, offline_child as oc
from test_child_acoustic_adaptation import _config, _parent, _placement


@requires_netcdf_bridge
@pytest.mark.parametrize("changed", [None, "HGT", "MAPFAC_U", "MAPFAC_V", "placement"])
def test_review_requires_bitwise_equal_fields(tmp_path, monkeypatch, changed):
    _, cfg = _config(tmp_path)
    parent, _ = _parent(tmp_path)
    original = oc._read_record
    calls, reads = [], []
    interpolate = oc.sint

    def read(dataset, name):
        reads.append(name)
        value = original(dataset, name)
        if name == changed and len(reads) > 3:
            value = value.copy()
            value.flat[0] = np.nextafter(value.flat[0], np.float32(np.inf))
        return value

    def count(*args, **kw):
        calls.append(True)
        return interpolate(*args, **kw)

    monkeypatch.setattr(oc, "_read_record", read)
    monkeypatch.setattr(oc, "sint", count)
    with child_inputs.input_reads():
        first = oc.child_terrain_reading(parent, _placement(22), child_cfg=cfg)
        start = 6 if changed == "placement" else 22
        second = oc.child_terrain_reading(parent, _placement(start), child_cfg=cfg)
    assert reads == ["HGT", "MAPFAC_U", "MAPFAC_V"] * 2
    assert len(calls) == (3 if changed is None else 6)
    if changed is None:
        assert first == second
    if changed == "placement":
        assert first != second
    assert child_inputs.terrain_readings() is None

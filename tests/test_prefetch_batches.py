# SPDX-License-Identifier: Apache-2.0
"""Dataset.prefetch unpacks a file in batches of bounded size and gives every variable the values it had."""
import numpy as np
import pytest

from gpuwm import netcdf_bridge

netCDF4 = pytest.importorskip("netCDF4")


def _file(path):
    with netCDF4.Dataset(path, "w") as data:
        for name, n in (("Time", None), ("z", 5), ("y", 40), ("x", 30)):
            data.createDimension(name, n)
        rng = np.random.default_rng(3)
        for k in range(9):
            data.createVariable(f"F{k}", "f4", ("Time", "z", "y", "x"))[0] = rng.normal(size=(5, 40, 30))
        data.createVariable("S", "f4", ("Time", "y", "x"))[0] = 7.0
    return path


def test_batches_are_bounded_and_the_values_stay(tmp_path, monkeypatch):
    path = _file(tmp_path / "f.nc")
    names = [f"F{k}" for k in range(9)] + ["S"]
    with netcdf_bridge.Dataset(path) as whole:
        assert whole.prefetch(names) == 1
        before = {name: np.asarray(whole.variables[name][:]).copy() for name in names}
    monkeypatch.setattr(netcdf_bridge, "PREFETCH_BYTES", 2 * 5 * 40 * 30 * 8)      # two fields
    asked = []
    with netcdf_bridge.Dataset(path) as parts:
        real = parts._decode
        monkeypatch.setattr(parts, "_decode", lambda group, **kw: asked.append(list(group)) or real(group, **kw))
        assert parts.prefetch(names) == 5
        assert [name for group in asked for name in group] == names
        assert max(len(group) for group in asked) == 2
        for name in names:
            assert np.array_equal(np.asarray(parts.variables[name][:]), before[name])


def test_a_variable_larger_than_a_batch_goes_alone(tmp_path, monkeypatch):
    path = _file(tmp_path / "f.nc")
    monkeypatch.setattr(netcdf_bridge, "PREFETCH_BYTES", 100)
    with netcdf_bridge.Dataset(path) as parts:
        assert parts._batches(["F0", "F1", "S"]) == [["F0"], ["F1"], ["S"]]
        assert parts._batches([]) == []

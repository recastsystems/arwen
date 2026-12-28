"""Soil below a source's mesh and the sea-ice analysis in Rust equal the NumPy statements they replaced, bit for bit."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.ingest import host_arrays, ice_share, soil_downscale
from tests import numpy_references as ref


@pytest.mark.parametrize("width", [(5.5, 9.1), (1.0, 3.0), (0.4, 2.2), (80.0, 7.0), (11.0, 200.3)])
def test_the_mean_of_a_fractional_window(width):
    rng = np.random.default_rng(1)
    values, valid = rng.uniform(-1, 1, (97, 61)), rng.random((97, 61)) < 0.7
    valid[20:60, 10:40] = False
    for workers in (1, 5):
        got = host_arrays.box_mean(values, valid, *width, workers=workers)
        assert np.array_equal(got, ref._frac_box_mean(values, valid, *width), equal_nan=True)


def test_soil_water_and_temperature_below_the_sources_mesh(monkeypatch):
    from gpuwm.core.noah import load_tables, pack_params

    rng = np.random.default_rng(2)
    shape = (140, 170)
    params = pack_params(load_tables())
    plan = SimpleNamespace(enabled=True, moisture_on_target_texture=False, footprint_cells=(5.5, 9.1))
    for module in (soil_downscale, ref):
        monkeypatch.setattr(module, "source_mesh_receipt", lambda plan, announce: {"mesh": 1})
    land = rng.random(shape) < 0.8
    water = rng.uniform(0.01, 0.55, (4, *shape)).astype(np.float32)
    given = dict(soil_type=rng.integers(1, 17, shape).astype(np.float32), terrestrial=land, params=params, plan=plan,
                 announce=False)
    for thickness in (None, np.array([0.1, 0.2])):
        got, want = (module.downscale_soil_moisture(water, layer_thickness_m=thickness, **given)
                     for module in (soil_downscale, ref))
        assert got[0].dtype == want[0].dtype and np.array_equal(got[0], want[0]) and got[1] == want[1]
    deep = rng.uniform(270, 290, shape)
    got, want = (module.downscale_deep_soil_temperature(water + 280, deep_soil_temperature=deep, terrestrial=land,
                                                        plan=plan, announce=False) for module in (soil_downscale, ref))
    assert np.array_equal(got[0], want[0]) and got[1] == want[1]


def test_a_sea_ice_analysis_onto_a_grid():
    rng = np.random.default_rng(3)
    share, thickness = rng.uniform(-0.1, 1.05, (180, 360)), rng.uniform(0, 4, (180, 360))
    share[60:90, 100:200], thickness[rng.random((180, 360)) < 0.1] = np.nan, np.nan
    latitude, longitude = np.meshgrid(np.linspace(-89.9, 89.9, 130), np.linspace(-180, 180, 140), indexing="ij")
    for got, want in zip(ice_share.onto(share, thickness, latitude, longitude),
                         ref.onto(share, thickness, latitude, longitude)):
        assert got.dtype == want.dtype and np.array_equal(got, want)

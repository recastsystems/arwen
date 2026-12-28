"""The start's soil in Rust equals the NumPy statements it replaced, bit for bit."""
from __future__ import annotations

import numpy as np
import pytest

from gpuwm.ingest import host_arrays, land_state, ruc_soil, snow_analysis, soil, wif_climatology
from tests import numpy_references as ref
from tests.test_start_reads_native import _same


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("radius", [0, 3])
def test_a_donors_land_under_a_grid(dtype, radius):
    rng = np.random.default_rng(1)
    values = rng.uniform(0.02, 0.5, (5, 60, 70)).astype(dtype)
    land = rng.random((60, 70)) < 0.35
    land[20:40, 20:45] = False
    values[2][~land] = np.nan
    x, y = rng.uniform(-3, 73, (90, 80)), rng.uniform(-3, 63, (90, 80))
    x[:10], y[:20] = np.round(x[:10]), np.round(y[:20])
    x[0, 0], y[0, 1], x[1, 0] = np.nan, 1e30, 69.0
    with np.errstate(invalid="ignore"):
        got, want = land_state._sample_land(values, land, x, y, radius), ref._sample_land(values, land, x, y, radius)
    _same(got[1], want[1])
    _same(np.isnan(got[0]), np.isnan(want[0]))
    _same(np.nan_to_num(got[0]), np.nan_to_num(want[0]))


@pytest.mark.parametrize("saturated", [False, True])
def test_soil_water_on_another_models_hydraulics(saturated):
    rng = np.random.default_rng(2)
    shape = (70, 90)
    theta = rng.uniform(0.0, 0.6, (4, *shape))
    cells = rng.random(shape) < 0.8
    wp, fc = rng.uniform(0.02, 0.15, shape), rng.uniform(0.2, 0.4, shape)
    source = (wp, fc, np.where(rng.random(shape) < 0.9, rng.uniform(0.3, 0.6, shape), np.nan) if saturated else None)
    target = tuple(rng.uniform(*band, shape) for band in ((0.02, 0.15), (0.2, 0.35), (0.01, 0.05), (0.36, 0.5)))
    for part in (theta[1], source[0], target[0]):
        part[~cells] = np.nan
    with np.errstate(invalid="ignore"):
        got, want = land_state._index_remap(theta, cells, source, target), ref._index_remap(theta, cells, source, target)
    _same(got[0], want[0])
    assert got[1] == want[1] > 0
    small = theta.astype(np.float32)
    small[3, 5, 5] = np.nan
    whole = cells & np.isfinite(small.astype(np.float64)).all(axis=0)
    moved, chosen, _ = host_arrays.soil_water_remap(small, cells, source, target, whole=True)
    _same(chosen, whole)
    with np.errstate(invalid="ignore"):
        _same(moved, ref._index_remap(small.astype(np.float64), whole, source, target)[0].astype(np.float32))


def test_levels_between_the_source_depths():
    rng = np.random.default_rng(3)
    nodes = rng.uniform(250, 300, (9, 40, 50))
    source, target = soil.HRRR_SOIL_NODE_DEPTHS_M, soil.NOAH_LAYER_MIDPOINTS_M
    _same(soil._interp_nodes(nodes, source, target), ref._interp_nodes(nodes, source, target))
    zs, _ = ruc_soil.ruc_soil_depths(9)
    depths = np.array([0.0, 0.03, 0.17, 0.64, 1.94, 3.0], dtype=np.float32)
    samples = nodes[:6].astype(np.float32)
    _same(ruc_soil._interpolate(samples, depths, zs, "t"), ref._interpolate(samples, depths, zs, "t"))
    with pytest.raises(ValueError, match="outside the source depths"):
        ruc_soil._interpolate(samples[:5], depths[:5], zs, "t")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("given", [False, True])
def test_the_column_under_sea_ice(dtype, given):
    rng = np.random.default_rng(4)
    shape = (30, 40)
    ice = rng.random(shape) < 0.3
    sst = rng.uniform(268, 285, shape)
    sst[0], sst[1] = np.nan, 40.0
    fields = dict(xice=np.where(ice, rng.random(shape), 0.0), tsk=rng.uniform(240, 280, shape), sst=sst if given else None,
                  deep_soil_temperature=rng.uniform(265, 275, shape),
                  soil_temperature=rng.uniform(250, 290, (9, *shape)).astype(dtype),
                  soil_moisture=rng.random((9, *shape)).astype(dtype), liquid_moisture=rng.random((9, *shape)).astype(dtype),
                  ice=rng.random(shape) < 0.3 if given else None)
    for got, want in zip(ruc_soil.fractional_sea_ice_post(**fields), ref.fractional_sea_ice_post(**fields)):
        _same(got, want)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_a_rasters_mean_under_each_cell(dtype):
    rng = np.random.default_rng(5)
    raster = rng.uniform(0, 300, (400, 500)).astype(dtype)
    raster[rng.random(raster.shape) < 0.2] = np.nan
    raster[100:140, 100:180] = np.nan
    head = {"Benchmark x-axis coordinate": -100.0, "Benchmark y-axis coordinate": 45.0, "X-axis resolution": 1 / 120,
            "Y-axis resolution": 1 / 120}
    lat, lon = np.meshgrid(np.linspace(41.0, 45.3, 60), np.linspace(-100.2, -95.0, 70), indexing="ij")
    for spacing in (300.0, 3000.0, 9000.0):
        for got, want in zip(snow_analysis.sample_footprint(raster, head, lat, lon, spacing),
                             ref.sample_footprint(raster, head, lat, lon, spacing)):
            assert got.dtype == want.dtype and np.array_equal(got, want, equal_nan=got.dtype != bool)


@pytest.mark.parametrize("date", ["2024-05-21", "2024-01-03", "2023-12-31", "2024-02-15"])
def test_a_months_field_on_a_date(date):
    monthly = np.random.default_rng(6).uniform(0, 9, (12, 30, 40))
    _same(wif_climatology.monthly_interp_to_date(monthly, date), ref.monthly_interp_to_date(monthly, date))

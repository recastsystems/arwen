"""The per-cell rules of a start's surface in Rust equal the NumPy statements they replaced, bit for bit."""
from __future__ import annotations

import math

import numpy as np
import pytest

from gpuwm.ingest import host_arrays
from tests import numpy_references as ref


def _same(got, want):
    if want is None:
        return got is None
    got, want = np.asarray(got), np.asarray(want)
    return got.dtype == want.dtype and got.shape == want.shape and got.tobytes() == want.tobytes()


@pytest.mark.parametrize("shape", [(173, 211), (2, 2), (1, 9), (9, 1), (1, 1), (3, 2)])
@pytest.mark.parametrize("workers", [1, 5])
def test_the_slope_at_every_face(shape, workers):
    rng = np.random.default_rng(1)
    height = rng.uniform(0, 3000, shape).astype(np.float32)
    maps = rng.uniform(0.9, 1.1, (shape[0], shape[1] + 1)), rng.uniform(0.9, 1.1, (shape[0] + 1, shape[1]))
    for given in ((None, None), maps):
        got = host_arrays.face_slopes(height, 3000.0, 1000.0, *given, workers=workers)
        assert all(map(_same, got, ref.face_slopes(height, 3000.0, 1000.0, *given)))
    with pytest.raises(ValueError, match="does not lie on faces"):
        host_arrays.face_slopes(height, 1.0, 1.0, maps[1].T[:1, :1], None)


def test_the_lapse_of_a_soil_column():
    rng = np.random.default_rng(2)
    height, source = rng.uniform(-50, 4200, (140, 199)), rng.uniform(-1500, 11000, (140, 199))
    source[:70] = height[:70] + rng.uniform(-3100, 3100, (70, 199))
    source[0, 0], height[0, 1] = np.nan, np.nan
    source[0, 2], height[0, 2] = -1000.0, 2000.0
    land = rng.random((140, 199)) < 0.7
    land[0, 2] = True
    got = host_arrays.height_lapse(height, source, land, -1000.0, 10000.0, 3000.0, -0.0065)
    assert _same(got, ref.height_lapse(height, source, land)) and got[0, 2] == -19.5


@pytest.mark.parametrize("workers", [1, 6])
def test_moisture_on_its_range(workers):
    rng = np.random.default_rng(3)
    values = rng.uniform(-0.4, 1.4, (4, 90, 130))
    values[0, 0, :4] = np.nan, np.inf, -np.inf, -0.0
    kept = values.copy()
    land = rng.random((90, 130)) < 0.5
    for flag in (None, land, np.zeros_like(land)):
        got = host_arrays.put_on_unit_range(values, flag, -0.2813, 1.2813, workers=workers)
        want = ref.put_on_unit_range(values, flag, -0.2813, 1.2813)
        assert _same(got[0], want[0]) and got[1:] == want[1:] and _same(values, kept)
    inside = np.clip(kept[1:], 0, 1)
    assert host_arrays.put_on_unit_range(inside, land, 0, 1)[0] is inside


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_moisture_on_its_categorys_floor(dtype):
    rng = np.random.default_rng(4)
    before = rng.uniform(-0.02, 0.3, (5, 70, 91))
    soil = np.maximum(before, 0).astype(dtype)
    soil[2] = 0.4
    soil[1, 0, 0] = np.nan
    category = rng.integers(0, 22, (70, 91)).astype(np.float64)
    category[0, 1:4] = np.nan, 2.5, 14.0
    land, table = rng.random((70, 91)) < 0.6, rng.uniform(0.01, 0.14, 19)
    land[0, :4], table[13] = True, 0.0
    kept = soil.copy()
    got, told = host_arrays.moisture_floor(soil, before, category, land, table, 0.005)
    want, rows = ref.moisture_floor(soil, before, category, land, table, 0.005)
    assert _same(got, want) and _same(soil, kept)
    assert [tuple(row[:len(expected)]) for row, expected in zip(told.tolist(), rows)] == rows and rows[2] == (0, 0)
    high = np.full_like(soil, 0.5)
    assert host_arrays.moisture_floor(high, before, category, land, table, 0.005)[0] is high


def test_an_analysis_laid_over_the_sources_snow():
    rng = np.random.default_rng(5)
    shape = (150, 223)
    water, depth = rng.uniform(-3, 90, shape), rng.uniform(-0.1, 0.5, shape)
    water[rng.random(shape) < 0.1], depth[rng.random(shape) < 0.1] = np.nan, np.nan
    snow, snow_depth, covered = rng.uniform(0, 80, shape), rng.uniform(0, 0.3, shape), rng.random(shape) < 0.4
    got = host_arrays.analysed_snow(water, depth, covered, snow, snow_depth, 1000.0, 5.0)
    want = ref.analysed_snow(water, depth, covered, snow, snow_depth, 1000.0, 5.0)
    assert all(map(_same, got[:4], want[:4])) and got[4:] == want[4:]
    bare = host_arrays.analysed_snow(water * 0, depth, covered, snow, snow_depth, 1000.0, 5.0)
    assert bare[7] == 0 and math.isnan(bare[8])


def test_a_stored_geometry_against_its_replay():
    rng = np.random.default_rng(6)
    stored = rng.uniform(-1.2, 1.2, (80, 90))
    near = np.nextafter(stored, 9.0)
    far = stored.copy()
    far[3, 3] += 1e-13
    gone = stored.copy()
    gone[1, 1] = np.nan
    zero = np.zeros((4, 4))
    for a, b in ((stored, stored), (stored, near), (stored, far), (stored, -near), (zero, zero), (stored, gone)):
        for unit in (False, True):
            got, want = host_arrays.replay_within(a, b, 16.0, at_one=unit), ref.replay_within(a, b, unit)
            assert got[:2] == want[:2] and got[3] == want[3] and (got[2] == want[2] or math.isnan(got[2]) and math.isnan(want[2]))


def test_the_order_of_levels_and_longitudes():
    rng = np.random.default_rng(7)
    falling = np.sort(rng.random((40, 77, 83)).astype(np.float32), axis=0)[::-1]
    for volume in (falling, falling[::-1], np.zeros((3, 5, 5), np.float32), falling[:1]):
        assert host_arrays.level_order(volume) == (bool(np.all(volume[:-1] > volume[1:])),
                                                   bool(np.all(volume[:-1] < volume[1:])))
    broken = falling.copy()
    broken[38, 76, 82] = np.nan
    assert host_arrays.level_order(broken) == (False, False)
    longitude = rng.uniform(-700, 700, (90, 110))
    longitude[0, :4] = 180.0, -180.0, 540.0, 0.0
    assert _same(host_arrays.wrap_longitude(longitude), ((longitude + 180.0) % 360.0) - 180.0)

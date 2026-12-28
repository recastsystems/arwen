"""What a start is read for in Rust equals the NumPy and SciPy statements it replaced, bit for bit."""
from __future__ import annotations

import numpy as np
import pytest

from gpuwm import terrain_clock, terrain_clock_local
from gpuwm.ingest import host_arrays, snow_analysis, snow_placement
from tests import numpy_references as ref


def _same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    assert a.dtype == b.dtype and a.shape == b.shape
    assert a.tobytes() == b.tobytes(), f"{int((a != b).sum())} of {a.size} differ"


@pytest.mark.parametrize("shape", [(61, 83), (5, 90), (1, 1)])
@pytest.mark.parametrize("radius", [0, 1, 4, 23])
def test_the_highest_ground_around_a_cell(shape, radius):
    pytest.importorskip("scipy")
    rng = np.random.default_rng(1)
    for field in (rng.normal(900, 500, shape), np.where(rng.random(shape) < 0.5, 0.0, 300.0),
                  np.where(rng.random(shape) < 0.9, -np.inf, 12.0)):
        _same(terrain_clock_local._window_max(field, radius), ref._window_max(field, radius))


def _winds(rng, *, profile=False, nz=17, ny=33, nx=41):
    z = np.linspace(0, 16000, nz + 1) ** 1.0
    phb = (z[:, None, None] + rng.uniform(0, 2500, (ny, nx)) * np.linspace(1, 0, nz + 1)[:, None, None]) * terrain_clock._G
    phb = (z * terrain_clock._G if profile else phb).astype(np.float32)
    php = rng.normal(0, 60, (nz + 1, ny, nx)).astype(np.float32)
    u = rng.normal(0, 25, (nz, ny, nx + 1)).astype(np.float32)
    v = rng.normal(0, 25, (nz, ny + 1, nx)).astype(np.float32)
    u[3, 4, 5], v[0, 7, 9] = np.nan, np.inf
    return terrain_clock.StartWinds.from_fields("d01", u, v, php, phb)


@pytest.mark.parametrize("profile", [False, True])
def test_the_winds_below_the_crests(profile):
    rng = np.random.default_rng(2)
    start = _winds(rng, profile=profile)
    tops = rng.uniform(0, 4000, (33, 41))
    _same(terrain_clock_local.start_column_band(start, tops), ref.start_column_band(start, tops))
    for crest in (0.0, 800.0, 3000.0, 1e6):
        levels = ref._band_heights(start.fields("php"), start.fields("phb"), crest)
        want = ref._strongest_over_levels(start.fields("u"), start.fields("v"), levels)
        assert start.strongest(crest) == (*want, "start")
    assert start.jet() == ref.jet(start)


@pytest.mark.parametrize("width, k, reach", [(3, 1, np.inf), (3, 16, 0.3), (2, 5, 0.2), (2, 7, np.inf)])
def test_nearest_points(width, k, reach):
    tree = pytest.importorskip("scipy.spatial").cKDTree
    rng = np.random.default_rng(3)
    for count in (1, 3, 40, 5000):
        points, queries = rng.random((count, width)), rng.random((700, width)) * 1.4 - 0.2
        away, which = host_arrays.nearest_points(points, queries, k, reach=reach)
        want, numbers = tree(points).query(queries, k=[*range(1, k + 1)], distance_upper_bound=reach)
        _same(away, want)
        assert np.array_equal(which, numbers)
    twice = np.repeat(points[:50], 3, axis=0)
    assert np.array_equal(host_arrays.nearest_points(twice, points[:50])[1][:, 0], np.arange(50) * 3)


@pytest.mark.parametrize("edge", [16, 5, 0])
@pytest.mark.parametrize("given", [False, True])
def test_snow_beyond_the_edge_of_an_analysis(edge, given):
    pytest.importorskip("scipy")
    rng = np.random.default_rng(4)
    ny, nx = 90, 110
    lat = 47.0 + np.arange(ny)[:, None] * 0.04 + rng.normal(0, 1e-3, (ny, nx))
    lon = -101.0 + np.arange(nx) * 0.05 + rng.normal(0, 1e-3, (ny, nx))
    covered = lat < (49.0 if edge else 46.0)
    if edge == 5:
        covered = np.zeros((ny, nx), bool)
        covered[40, 50:55] = True
    old = tuple(np.where(rng.random((ny, nx)) < 0.7, rng.uniform(0, scale, (ny, nx)), 0.0) for scale in (80, 0.4))
    new = tuple(np.where(covered, rng.uniform(0, scale, (ny, nx)), field) for scale, field in zip((140, 0.6), old))
    row = {"carry": {"edge_km": 60.0, "edge_most": 2.0, "density_kg_m3": [50.0, 500.0]}}
    rim = covered & (rng.random((ny, nx)) < 0.3) if given else None
    open_land = ~covered & (rng.random((ny, nx)) < 0.9)
    got = snow_analysis._ease_edge(row, lat, lon, covered, open_land, old, new, rim=rim)
    want = ref._ease_edge(row, lat, lon, covered, open_land, old, new, rim=rim)
    _same(got[0], want[0])
    _same(got[1], want[1])
    assert got[2] == want[2] and bool(got[2]) == bool(edge)


def test_points_clear_of_a_glacier():
    pytest.importorskip("scipy")
    rng = np.random.default_rng(5)
    shape = (60, 90)
    positions = snow_placement.source_positions(60 - 0.25 * np.arange(60) + rng.normal(0, 1e-4, 60),
                                                -150 + 0.25 * np.arange(90) + rng.normal(0, 1e-4, 90), projected=False)
    clear = rng.random(shape).ravel() < 0.4
    index = rng.integers(0, clear.size, (4, 800))
    beside = ~clear[index]
    _same(snow_placement._clear_of_glaciers(index, beside, clear, shape, positions),
          ref._clear_of_glaciers(index, beside, clear, shape, positions))


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int16])
def test_columns_in_a_new_order(dtype):
    rng = np.random.default_rng(6)
    field = rng.integers(-900, 900, (3, 70, 90)).astype(dtype)
    for order in (np.roll(np.arange(90), 37), np.arange(20, 60), rng.integers(0, 90, 140), np.arange(90)[::-1]):
        _same(host_arrays.take_columns(field, order), field[..., order])
        _same(host_arrays.take_columns(field[0], order), field[0][..., order])
    with pytest.raises(RuntimeError):
        host_arrays.take_columns(field, [90])


def test_a_snapshot_keeps_what_was_handed_over_and_copies_the_rest():
    from datetime import datetime

    from gpuwm.ingest.grib import Era5Snapshot, own

    given, lent = np.ones((2, 3)), np.ones((2, 3))
    lent.setflags(write=False)
    first = Era5Snapshot(datetime(2020, 1, 1), np.array([1.0]), np.arange(2.0), np.arange(3.0),
                         {"A": own(given), "B": lent})
    assert first.fields["A"] is given and not given.flags.writeable
    assert not np.shares_memory(first.fields["B"], lent)
    second = Era5Snapshot(datetime(2020, 1, 1), np.array([1.0]), np.arange(2.0), np.arange(3.0), first.fields)
    assert all(second.fields[name] is first.fields[name] for name in "AB")

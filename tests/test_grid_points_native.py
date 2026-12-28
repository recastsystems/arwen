"""Where a target's points lie in a source's window, moves of blocks and the carried snow, in Rust: each entry equals
the NumPy statements it replaced, bit for bit."""
from __future__ import annotations

import math

import numpy as np
import pytest

from gpuwm.ingest import host_arrays
from tests import numpy_references as ref


def _same(got, want):
    got, want = np.asarray(got), np.asarray(want)
    return got.dtype == want.dtype and got.shape == want.shape and got.tobytes() == want.tobytes()


@pytest.mark.parametrize("whole", [False, True])
@pytest.mark.parametrize("workers", [1, 5])
def test_the_cells_and_fractions_of_a_window(whole, workers):
    rng = np.random.default_rng(3)
    x, y = rng.uniform(101.0, 399.0, (230, 310)), rng.uniform(51.0, 249.0, (230, 310))
    x[:3], y[:, :3] = np.round(x[:3]), np.round(y[:, :3] * 2) / 2
    x[-1, :2], y[-1, -2:], x[0, 0] = 399.0, 249.0, np.nextafter(200.0, 0.0)
    kept = x.copy(), y.copy()
    (gx, gy), cells, reach = host_arrays.window_cells(x, y, (100, 50), (300, 200), whole=whole, workers=workers)
    assert _same(x, kept[0]) and _same(y, kept[1])
    want = ref.window_cells(x, y, 100, 50, 300, 200, whole)
    fractions = [host_arrays.cell_fraction(*given, workers=workers) for given in ((gx, cells[0], 100), (gy, cells[1], 50))]
    for got, value in zip((gx, gy, *cells, *fractions), want):
        assert _same(got, value)
    floors = np.floor(x) - 100, np.floor(y) - 50
    assert reach == tuple(int(v) for part in floors for v in (part.min(), part.max()))
    leaves = host_arrays.stencil_leaves(cells[0], cells[1], 300, 200, workers=workers)
    assert want[-1].any() and _same(leaves, want[-1])
    assert host_arrays.stencil_leaves(np.full(4, 5), np.full(4, 5), 300, 200) is None
    assert _same(host_arrays.narrow_cells(cells[0]), cells[0].astype(np.int32))
    x[7, 7] = np.nan
    with pytest.raises(ValueError, match="no finite position"):
        host_arrays.window_cells(x, y, (100, 50), (300, 200))
    with pytest.raises(ValueError, match="32 bits"):
        host_arrays.narrow_cells(np.array([1, 2**40]))


def test_points_on_their_own_lattice():
    rng = np.random.default_rng(4)
    rows, cols = np.indices((90, 121), dtype=np.float64)
    for shift, origin in (((-0.5, 0.0), (0, 0)), ((0.0, 0.0), (30, 7)), ((0.0, -0.5), (3, 0))):
        x = cols + shift[0] + origin[0] + rng.uniform(-0.3, 0.3, cols.shape)
        y = rows + shift[1] + origin[1] + rng.uniform(-0.4, 0.4, cols.shape)
        got, want = (call(x, y, shift, origin, (119, 88)) for call in (host_arrays.snap_lattice, ref.snap_lattice))
        assert _same(got[0], want[0]) and _same(got[1], want[1]) and got[2] == want[2]
    y[4, 4] = np.nan
    assert math.isnan(host_arrays.snap_lattice(x, y, shift, origin, (119, 88))[2])


def test_the_angle_of_a_grids_north():
    longitude = np.random.default_rng(5).uniform(-360, 360, (300, 401))
    longitude[0, :3] = 82.5, -277.5, -97.5
    factor = 1.0 * 0.6225146366376195 * np.pi / 180.0
    got = host_arrays.wind_angle(longitude, -97.5, factor)
    assert all(map(_same, got, ref.wind_angle(longitude, -97.5, factor)))
    x, y = host_arrays.mesh(12, 5, 60, 70)
    wx, wy = np.meshgrid(np.arange(12, 82, dtype=np.float64), np.arange(5, 65, dtype=np.float64))
    assert _same(x, wx) and _same(y, wy)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.uint8])
def test_blocks_are_stacked_taken_and_chosen(dtype):
    rng = np.random.default_rng(6)
    parts = [(rng.random((61, 83)) * 200).astype(dtype) for _ in range(7)]
    volume = host_arrays.stack(parts)
    assert _same(volume, np.stack(parts)) and _same(host_arrays.stack([p[::-1] for p in parts]), np.stack(parts)[:, ::-1])
    with pytest.raises(ValueError, match="one shape"):
        host_arrays.stack([parts[0], parts[1][:3]])
    y, x = rng.integers(0, 61, (40, 50)).astype(np.int32), rng.integers(0, 83, (40, 50)).astype(np.int32)
    assert _same(host_arrays.take_points(volume, y, x), volume[:, y, x])
    assert _same(host_arrays.take_points(parts[0], y, x), parts[0][y, x])
    for bad in (-1, 61):
        off = y.copy()
        off[3, 3] = bad
        with pytest.raises(RuntimeError, match="gpuwm_take_points"):
            host_arrays.take_points(volume, off, x)
    flag = rng.random((61, 83)) < 0.4
    for first, second in ((parts[0], volume), (volume, volume[::-1]), (dtype(3), volume), (volume, dtype(1)),
                          (parts[0], parts[1])):
        assert _same(host_arrays.choose(flag, first, second), np.where(flag, first, second))
    with pytest.raises(ValueError, match="does not lie"):
        host_arrays.choose(flag, parts[0][:5], volume)


def test_packed_flags_and_their_padding():
    flags = np.random.default_rng(7).random(99_997) < 0.5
    packed = np.packbits(flags, bitorder="little")
    assert _same(host_arrays.unpack_bits(packed, flags.size), flags)
    packed[-1] |= 0x80
    assert host_arrays.unpack_bits(packed, flags.size) is None
    with pytest.raises(ValueError, match="do not hold"):
        host_arrays.unpack_bits(packed, 12)


def test_a_range_is_taken_in_the_fields_precision():
    field = np.full((3, 4), 0.1, np.float32)
    assert host_arrays.outside(field, 0.0, 0.1) == 0 and host_arrays.outside(field.astype(np.float64), 0.0, 0.1) == 12
    field[0, 0] = np.inf
    assert not host_arrays.all_finite(field) and host_arrays.all_finite(field[1:])
    assert host_arrays.outside(np.array([-0.0, 0.0]), 0.0, np.finfo(np.float64).max) == 0


@pytest.mark.parametrize("columns", [180, 181])
def test_a_grids_spacing_and_the_pixels_under_its_cells(columns):
    lat, lon = np.meshgrid(np.linspace(-80, 80, 90), np.linspace(-200, 190, columns), indexing="ij")
    lat = lat + 0.01 * np.random.default_rng(8).random(lat.shape)
    assert host_arrays.cell_spacing(lat, lon) == ref.cell_spacing(lat, lon)
    raster = (-124.7337, 52.8712, 0.00833333333, 0.00833333333)
    assert all(map(_same, host_arrays.footprint_cells(lat, lon, raster, 9017.3),
                   ref.footprint_cells(lat, lon, raster, 9017.3)))


def test_snow_is_carried_to_the_start():
    rng = np.random.default_rng(9)
    shape = (170, 233)
    water, depth = rng.uniform(0, 60, shape) * (rng.random(shape) < 0.6), rng.uniform(0, 0.4, shape)
    water[rng.random(shape) < 0.05] = np.nan
    depth[0, :4], water[1, 0] = np.nan, np.inf
    melt, fresh = rng.uniform(0, 30, shape) * (rng.random(shape) < 0.5), rng.uniform(0, 9, shape) * (rng.random(shape) < 0.3)
    fresh_depth, found = fresh / 90, rng.random(shape) < 0.9
    fresh[~found] = np.nan
    given = (water, depth, melt, fresh, fresh_depth, found, (50.0, 550.0, 1000.0, 5.0))
    for workers in (1, 6):
        got, want = host_arrays.snow_carry(*given, workers=workers), ref.snow_carry(*given)
        assert np.array_equal(got[0], want[0], equal_nan=True) and np.array_equal(got[1], want[1], equal_nan=True)
        assert got[2:] == want[2:]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_a_column_added_to_a_volume_and_the_band_of_its_values(dtype):
    rng = np.random.default_rng(10)
    volume, column = rng.uniform(150, 320, (9, 70, 110)).astype(dtype), rng.normal(0, 3, (70, 110))
    assert _same(host_arrays.add_column(volume, column), volume + column)
    volume[2, 5, 5], volume[3, 6, 6] = np.nan, np.inf
    missing, outside = host_arrays.column_band(volume, 170.0, 310.0)
    finite = np.isfinite(volume)
    assert _same(missing, ~finite.all(axis=0))
    assert _same(outside, (finite & ((volume < 170.0) | (volume > 310.0))).any(axis=0))
    places = rng.uniform(-3, 900, 5000)
    places[:20] = np.arange(20) + 0.5000005
    assert _same(host_arrays.rounded(places, 1.0, 1e6), np.round(places - 1.0, 6))


def test_fields_of_points_go_through_the_static_library(monkeypatch):
    """The transforms of a field and the Python statements of a few points give the same bits, nests and moves too."""
    from gpuwm.static import projection
    from gpuwm.static.lambert import LambertGrid
    from gpuwm.static.projection import MercatorGrid, PolarStereoGrid

    rng = np.random.default_rng(11)
    kinds = [(LambertGrid, (41.5, -94, 38.5, 38.5, -97.5)), (LambertGrid, (-35, 140, -30, -60, 150)),
             (PolarStereoGrid, (70, -150, 60, 60, -150)), (PolarStereoGrid, (-70, 10, -71, -71, 0)),
             (MercatorGrid, (5, 179, 10, 10, 100))]
    for kind, anchor in kinds:
        root = kind(*anchor, dx=9000.0, dy=9000.0, e_we=300, e_sn=260)
        child = root.nest(90, 80, 3, 201, 171)
        for grid in (root, child, child.translated(5, -3)):
            x, y = rng.uniform(-20, 320, (30, 40)), rng.uniform(-20, 280, (30, 40))
            x[0], y[0] = np.round(x[0]), np.round(y[0])
            monkeypatch.setattr(projection, "FIELD_POINTS", 10**9)
            place = grid.ij_to_latlon(x, y)
            back = grid.latlon_to_ij(*place)
            monkeypatch.setattr(projection, "FIELD_POINTS", 256)
            monkeypatch.setattr(projection.host_libm, "power", None)    # the Python statements cannot run
            monkeypatch.setattr(projection.host_libm, "exp", None)
            assert all(map(_same, grid.ij_to_latlon(x, y), place)) and all(map(_same, grid.latlon_to_ij(*place), back))
            monkeypatch.undo()

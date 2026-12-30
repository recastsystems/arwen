"""The field statements a start meets outside its own passes, in Rust, against the NumPy they replaced."""
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

import numpy_references as old
from gpuwm.ingest import horiz, host_arrays, snow_analysis
from gpuwm.ingest.grib import Era5DecodeResult
from gpuwm.ingest.interpolation_support import regular_source_support
from gpuwm.io import ncdata


def _same(new, theirs):
    assert new.dtype == theirs.dtype and new.shape == theirs.shape and new.tobytes() == theirs.tobytes()


@pytest.mark.parametrize("dtype", ("i1", "i2", "f4", "f8", "S3"))
@pytest.mark.parametrize("shape, turn", (((70, 90), (0, 1)), ((70, 90), (1, 0)), ((3, 40, 1, 50), (0, 1, 2, 3)), ((9, 20, 40), (2, 0, 1)),
                                         ((3_000_001,), (0,)), ((2, 1200, 700), (1, 0, 2))))
def test_arrays_are_laid_into_one_another(dtype, shape, turn):
    rng = np.random.default_rng(3)
    source = np.frombuffer(rng.bytes(int(np.prod(shape)) * np.dtype(dtype).itemsize), dtype).reshape(shape).transpose(turn)
    for made in (source, source[::-1], source[..., ::3], np.broadcast_to(source[..., :1], source.shape)):
        for room in (np.zeros(made.shape, dtype), np.zeros(made.shape[::-1], dtype).T, np.zeros((*made.shape[:-1], 2 * made.shape[-1] + 1), dtype)[..., 1::2]):
            assert ncdata._lay(room, made) is room
            assert room.tobytes() == made.tobytes()


def test_values_set_and_read_back_in_memory(tmp_path):
    rng = np.random.default_rng(5)
    whole, slab, row = rng.normal(size=(4, 60, 70)).astype("f4"), rng.normal(size=(60, 70)).astype("f4"), rng.normal(size=70)
    with ncdata.Dataset(tmp_path / "a.nc", "w") as out:
        for name, size in (("t", 4), ("y", 60), ("x", 70)):
            out.createDimension(name, size)
        var = out.createVariable("v", "f4", ("t", "y", "x"))
        var[:] = whole
        var[2] = slab
        var[1, :, ::-1] = slab
        var[3, 5] = row
        var[0, [4, 8]] = slab[:2]
        whole[2], whole[1, :, ::-1], whole[3, 5], whole[0, [4, 8]] = slab, slab, row, slab[:2]
        _same(np.asarray(var[:]), whole)
        slab[:] = 0
        _same(np.asarray(var[2, 10:50, 3:]), whole[2, 10:50, 3:])
    with ncdata.Dataset(tmp_path / "a.nc") as kept:
        _same(np.asarray(kept["v"][:]), whole)


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_where_a_target_lies_in_a_regular_grid(dtype):
    rng = np.random.default_rng(7)
    latitude, longitude = 60.0 - 0.25 * np.arange(200), 230.0 + 0.25 * np.arange(260)
    lat, lon = rng.uniform(10.3, 60, (80, 90)).astype(dtype), (rng.uniform(230, 294.5, (80, 90)) - rng.choice((0.0, 360.0), (80, 90))).astype(dtype)
    lat[0, 0], lon[0, 0] = 60.0, 230.0
    for new, theirs in zip(horiz._regular_coordinates(latitude, longitude, lat, lon),
                           old.regular_coordinates(latitude, longitude, lat.astype("f8"), lon.astype("f8"))):
        _same(new, theirs)
    lat[3, 4] = 61.0
    assert old.regular_coordinates(latitude, longitude, lat, lon) is None
    with pytest.raises(horiz.SourceCoverageRefusal):
        horiz._regular_coordinates(latitude, longitude, lat, lon)
    lat[3, 4] = np.nan
    with pytest.raises(ValueError, match="must be finite"):
        horiz._regular_coordinates(latitude, longitude, lat, lon)


@pytest.mark.parametrize("box", ((40, 90, 30, 200), (0, 199, 0, 259), (0, 20, 200, 259)))
def test_the_part_of_a_source_a_target_needs(box):
    rng = np.random.default_rng(9)
    y, x = rng.uniform(box[0], box[1], (50, 60)), rng.uniform(box[2], box[3], (50, 60))
    if box == (0, 199, 0, 259):
        y[0, 0], y[0, 1], x[0, 0], x[0, 1] = 0, 199, 0, 259
    new, theirs = regular_source_support((200, 260), y, x), old.regular_source_support((200, 260), y, x)
    assert (new is None) == (theirs is None)
    if theirs:
        assert (new.rows, new.columns) == theirs[:2]
        _same(new.y, theirs[2]), _same(new.x, theirs[3])
    for wrong in (np.nan, -0.5, 199.5):
        y[7, 7] = wrong
        assert regular_source_support((200, 260), y, x) is None and old.regular_source_support((200, 260), y, x) is None


def test_cells_of_many_sizes_take_their_own_footprints(monkeypatch):
    rng = np.random.default_rng(11)
    lat, lon, spacing = rng.uniform(30, 50, 7001), rng.uniform(-110, -80, 7001), rng.uniform(0.4, 60000.0, 7001)
    def sample(lat, lon, middle):
        return lat * middle + lon, lat * 7 % 1 < 0.5
    monkeypatch.setattr(snow_analysis, "sample_footprint", lambda values, head, *more: sample(*more))
    for new, theirs in zip(snow_analysis._sample(None, None, lat, lon, spacing), old.sample_by_size(sample, lat, lon, spacing)):
        _same(new, theirs)
    size, classes = host_arrays.size_classes(spacing, 1.1)
    assert [one for one, _ in classes] == list(np.unique(size))


def test_the_missing_values_a_decode_names():
    values = np.arange(12_000.0).reshape(100, 120)
    values[3, 4:9] = np.nan
    when = datetime(2024, 9, 15)
    snapshot = SimpleNamespace(valid_time=when, fields={"T": values})
    missing = np.isnan(values)
    held = Era5DecodeResult(snapshots=(snapshot,), field_sources={}, bitmap_missing={(when, "T"): missing}).bitmap_missing[(when, "T")]
    assert held is not missing and not held.flags.writeable and held.tobytes() == missing.tobytes()
    missing[0, 0] = True
    with pytest.raises(ValueError, match="does not match its decoded missing values"):
        Era5DecodeResult(snapshots=(snapshot,), field_sources={}, bitmap_missing={(when, "T"): missing})


def test_the_axes_windows_and_box_of_a_source():
    """What a start asks of its source's axes and window, against the NumPy it replaced."""
    from gpuwm import mapped_engine_bridge, source_coverage, source_intermediate
    from gpuwm.ingest import horiz

    rng = np.random.default_rng(28)
    for start, step, n in ((21.138, 0.03, 1059), (-134.1, 0.03, 1799), (90.0, -0.25, 721), (0.0, 1e-3, 5000)):
        axis = start + step * np.arange(n)
        for bend in (0.0, 1e-13, 3e-12, 1e-9):
            bent = axis + bend * rng.standard_normal(n)
            steps = np.diff(bent)
            assert (horiz._steps_apart(bent, float(steps[0])) == 0) == np.allclose(steps, steps[0], rtol=1e-11, atol=1e-12)
        document = mapped_engine_bridge._axis_document(axis)
        assert mapped_engine_bridge._axis_bytes(axis) == axis.astype("<f8").tobytes() == mapped_engine_bridge._axis_bytes(list(axis))
        assert mapped_engine_bridge._axis_values(document, "test").tobytes() == axis.tobytes()
    box = source_intermediate._LatLonBox(24.3, -131.7, 0.05, 0.05, 1311, 723)
    lat, lon = 24.3 + 0.05 * np.arange(723, dtype=np.float64), -131.7 + 0.05 * np.arange(1311, dtype=np.float64)
    assert box.latlon_mass()[0].tobytes() == np.repeat(lat[:, None], 1311, axis=1).tobytes()
    assert box.latlon_mass()[1].tobytes() == np.repeat(lon[None, :], 723, axis=0).tobytes()
    lat, lon = rng.uniform(-90, 90, 9000), rng.uniform(-400, 400, 9000)
    lat[5], lon[6] = np.nan, np.nan
    plain = source_coverage.RegularLatLonWindow(29.5, -23.5, 70.5, 45.0)
    shifted = plain.centre()[1] + ((lon - plain.centre()[1] + 180.0) % 360.0) - 180.0
    assert plain._shift(lon).tobytes() == shifted.tobytes()
    assert np.array_equal(plain.outside(lat, lon), (lat < 29.5) | (lat > 70.5) | (shifted < -23.5) | (shifted > 45.0))
    grid = source_coverage.LambertGridWindow(1799, 1059, 21.138123, -122.719528, 3000.0, 38.5, 38.5, -97.5)
    x, y = grid._ij(lat, lon)
    inside = np.isfinite(x) & np.isfinite(y) & (x >= 1.0) & (x <= 1799.0) & (y >= 1.0) & (y <= 1059.0)
    assert np.array_equal(grid.outside(lat, lon), ~inside) and inside.any()
    assert not bool(grid.outside(40.0, -100.0)) and bool(grid.outside(40.0, 0.0))

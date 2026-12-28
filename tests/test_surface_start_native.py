"""The surface of a start decided in Rust (tools/grib1_bridge/src/surface_start.rs): every answer equals the NumPy
statement it replaced, bit for bit."""
import numpy as np
import pytest

import numpy_references as ref
from gpuwm.ingest import host_arrays


def _same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def _field(rng, shape, dtype=np.float64):
    field = rng.choice([0.0, 1.0, -0.0, 0.5, 170.0, 400.0, 273.15, np.nan, np.inf, -np.inf], shape)
    return np.where(rng.random(shape) < 0.5, field, rng.uniform(150, 420, shape)).astype(dtype)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_tests_of_a_field(dtype):
    rng = np.random.default_rng(1)
    for shape in ((0, 4), (1, 1), (37, 91), (4, 300, 211)):
        field = _field(rng, shape, dtype)
        for name, want in {
                "at least": field >= 170.0, "above": field > 170.0, "below": field < 170.0, "at most": field <= 170.0,
                "within": (field >= 170.0) & (field <= 400.0), "zero or one": (field == 0.0) | (field == 1.0),
                "finite": np.isfinite(field)}.items():
            assert _same(host_arrays.compare(field, name, 170.0, 400.0), want), name
            assert host_arrays.how_many(field, name, 170.0, 400.0) == np.count_nonzero(want)
        assert _same(host_arrays.compare(field[..., ::2], "finite"), np.isfinite(field[..., ::2]))


def test_masks_and_choices():
    rng = np.random.default_rng(2)
    a, b, c = rng.random((3, 120, 77)) < 0.5
    assert _same(host_arrays.every(a, b, c), a & b & c)
    assert _same(host_arrays.either(a, b), a | b)
    assert _same(host_arrays.without(a, b), a & ~b)
    assert _same(host_arrays.neither(a), ~a)
    assert host_arrays.flagged(a) == np.count_nonzero(a)
    assert _same(host_arrays.choose(a, 1.0, 0.0), np.where(a, 1.0, 0.0))
    assert _same(host_arrays.choose(a, 1.0, 2.0), np.where(a, 1.0, 2.0))
    rows, columns = np.nonzero(a & b & c)
    assert host_arrays.flag_box(a & b & c) == (rows.min(), rows.max(), columns.min(), columns.max())
    assert host_arrays.flag_box(np.zeros((3, 4), bool)) is None


def test_numbers_of_flagged_columns():
    rng = np.random.default_rng(3)
    for shape in ((120, 77), (4, 120, 77)):
        field, flag = _field(rng, shape), rng.random(shape[-2:]) < 0.3
        held = field[..., flag]
        count, missing, outside, least, most, _ = host_arrays.flagged_range(field, flag, 170.0, 400.0)
        assert (count, missing) == (held.size, np.count_nonzero(~np.isfinite(held)))
        assert outside == np.count_nonzero((held < 170.0) | (held > 400.0))
        assert (least, most) == (held[np.isfinite(held)].min(), held[np.isfinite(held)].max())
        clean = rng.normal(270.0, 9.0, shape)
        assert host_arrays.flagged_range(clean, flag)[5] == clean.reshape(-1, *shape[-2:])[0][flag].mean()
    assert host_arrays.flagged_range(field, np.zeros(shape[-2:], bool)) == (0, 0, 0, None, None, None)
    values = rng.choice([0.0, 3.0, 5.5, np.nan, 9.0, -1.0], (50, 60))
    flag = rng.random((50, 60)) < 0.5
    finite = np.unique(values[flag & np.isfinite(values)])
    for limit in (1, 3, 9):
        assert host_arrays.flagged_distinct(values, flag, limit) == list(finite[:limit])


def test_columns_and_scales():
    rng = np.random.default_rng(4)
    top, bottom, depths = rng.uniform(230, 310, (2, 90, 41)).tolist() + [np.array([0.05, 0.25, 0.7, 1.5])]
    top, bottom, z = np.array(top), np.array(bottom), depths[:, None, None]
    assert _same(host_arrays.depth_line(depths, top, bottom, reach=3.0), (top[None] * (3.0 - z) + bottom[None] * z) / 3.0)
    for dtype in (np.float32, np.float64):
        field = rng.uniform(0, 80, (90, 41)).astype(dtype)
        wide = field.astype(np.float64)
        assert _same(host_arrays.scaled(field, 1000.0), 1000.0 * wide)
        assert _same(host_arrays.scaled(field, 5.0, divisor=1000.0), wide / 1000.0 * 5.0)
    months = rng.random((12, 90, 41))
    months[3, 4, 5] = np.nan
    low, high = host_arrays.column_extremes(months)
    assert _same(low, months.min(axis=0)) and _same(high, months.max(axis=0))
    months = rng.random((12, 90, 41))
    assert _same(host_arrays.blend_fields(months.astype(np.float32), [3], [2], ([11], [20], [31]))[0],
                 ref.month_blend(months, 2, 3, 11, 20, 31))


def test_the_edge_of_a_cover():
    rng = np.random.default_rng(5)
    for shape in ((1, 1), (1, 40), (40, 1), (57, 83)):
        for share in (0.0, 0.5, 0.97, 0.999, 1.0):
            covered = rng.random(shape) < share
            weight = host_arrays.coverage_weight(covered, 5)
            assert _same(weight, ref.coverage_weight(covered, 5))
            first, second = rng.normal(500, 300, (2, 3, *shape))
            assert _same(host_arrays.mix(weight, first, second), weight * first + (1.0 - weight) * second)


def test_a_boundary_table_under_its_rational_law():
    rng = np.random.default_rng(6)
    value, rate, q, d = (rng.normal(0, scale, (5, 40, 301)) for scale in (300, 1e-2, 1e-6, 1e-5))
    for t in (0.0, 18.0, 3600.0):
        now, slope = host_arrays.time_law(value, rate, q, d, t)
        want = ref.rational_side(value, rate, q, d, t)
        assert _same(now, want[0]) and _same(slope, want[1])
    d[3, 2, 1] = -1.0
    assert host_arrays.time_law(value, rate, q, d, 3600.0) is None and ref.rational_side(value, rate, q, d, 3600.0) is None


def test_longitudes_across_the_date_line():
    rng = np.random.default_rng(7)
    latitude, longitude = rng.uniform(-90, 90, (300, 211)), rng.uniform(-180, 180, (300, 211))
    ours, numpys = host_arrays.parallel_plane(latitude, longitude), ref.parallel_plane(latitude, longitude)
    assert all(_same(a, b) for a, b in zip(ours, numpys))
    assert _same(host_arrays.plane_longitude(*ours), ref.plane_longitude(*numpys))


def test_half_levels_of_a_base_state():
    from gpuwm.core import constants as c
    phi = np.sort(np.random.default_rng(8).uniform(0, 2e5, (51, 90, 41)), axis=0)
    assert _same(host_arrays.half_heights(phi, c.G), 0.5 * (phi[:-1] + phi[1:]) / c.G)

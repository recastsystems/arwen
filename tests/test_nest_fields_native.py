"""The Rust field entries of nests, winds and snow give the NumPy statements they replaced, bit for bit."""
from __future__ import annotations

import gzip

import numpy as np
import pytest

from gpuwm.core import constants as c
from gpuwm.core.nest_interp import adjust_tempqv, blend_terrain, register_nest, sint
from gpuwm.ingest import host_arrays
from tests import numpy_references as ref


def _same(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    assert a.tobytes() == b.tobytes(), f"{int((a != b).sum())} of {a.size} differ"


@pytest.mark.parametrize("kind", ["random", "zeros", "steps", "huge"])
@pytest.mark.parametrize("stagger", ["", "x", "y"])
@pytest.mark.parametrize("ratio", [3, 5, 4])
def test_sint_equals_the_statements(ratio, stagger, kind):
    rng = np.random.default_rng(ratio)
    reg = register_nest(nri=ratio, nrj=ratio, i_parent_start=7, j_parent_start=8, child_nx=20 * ratio,
                        child_ny=17 * ratio, parent_nx=61, parent_ny=53, stagger=stagger)
    shape = (6, reg.nyp, reg.nxp)
    field = {"random": lambda: rng.normal(280, 30, shape), "zeros": lambda: rng.choice([0.0, -0.0, 1e-12, 3e-5], shape),
             "steps": lambda: rng.choice([0.0, -1.0, 1.0, 1e5], shape),
             "huge": lambda: rng.normal(0, 1, shape) * 10.0 ** rng.integers(-30, 30, shape)}[kind]().astype(np.float32)
    want = np.ascontiguousarray(ref._numpy_sint(field, reg), dtype=np.float32)
    _same(sint(field, reg), want)
    _same(sint(field[2], reg), want[2])
    _same(host_arrays.sint(field, reg.ci, np.asarray(reg.xig)[reg.ip], reg.cj, np.asarray(reg.xjg)[reg.jp], workers=1),
          want)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape, options", [
    ((40, 50), {}), ((23, 40, 50), {}), ((4, 30, 31), dict(spec_bdy_width=5, blend_width=0)),
    ((3, 22, 23), dict(spec_bdy_width=2, blend_width=12)), ((9, 30, 20), dict(domain_shape=(90, 80), origin=(55, 3)))])
def test_the_terrain_blend_equals_the_statements(shape, options, dtype):
    rng = np.random.default_rng(1)
    for coarse_dtype in (np.float32, np.float64):
        coarse, fine = rng.normal(900, 400, shape).astype(coarse_dtype), rng.normal(900, 400, shape).astype(dtype)
        a, b = fine.copy(), fine.copy()
        assert blend_terrain(coarse, a, **options) is a
        ref.blend_terrain(coarse, b, **options)
        _same(a, b)
        view = np.zeros(shape[:-1] + (2 * shape[-1],), dtype)     # a target that is not one block
        view[..., ::2] = fine
        blend_terrain(coarse, view[..., ::2], **options)
        _same(np.ascontiguousarray(view[..., ::2]), b)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("mode", [0, 1])
def test_the_vapour_correction_equals_the_statements(mode, dtype, monkeypatch):
    rng = np.random.default_rng(5)
    nz, ny, nx = 11, 37, 41
    mub = rng.uniform(8e4, 9e4, (ny, nx)).astype(dtype)
    save = (mub + rng.uniform(-300, 300, (ny, nx))).astype(dtype)
    c3, c4 = np.linspace(1.0, 0.0, nz).astype(np.float32), np.linspace(0.0, 4000.0, nz).astype(np.float32)
    th = rng.uniform(-10, 160, (nz, ny, nx)).astype(np.float32)
    pp = rng.uniform(-50, 50, (nz, ny, nx)).astype(dtype)
    qv = np.where(rng.random((nz, ny, nx)) < 0.05, 0.0, rng.uniform(1e-9, 1.8e-2, (nz, ny, nx))).astype(np.float32)
    for strict in (False, True):
        monkeypatch.setattr("gpuwm.core.nest_interp._strict_reference", lambda: strict)
        a, b = (th.copy(), qv.copy()), (th.copy(), qv.copy())
        adjust_tempqv(mub, save, c3, c4, 5e3, a[0], pp, a[1], use_theta_m=mode)
        ref.adjust_tempqv(mub, save, c3, c4, 5e3, b[0], pp, b[1], use_theta_m=2 if mode and not strict else mode)
        _same(a[0], b[0])
        _same(a[1], b[1])


def test_the_blended_base_state_equals_the_statements():
    rng = np.random.default_rng(6)
    mub = rng.uniform(6e4, 9.6e4, (31, 45))
    c3, c4 = np.linspace(0.99, 0.0, 49), np.linspace(0.0, 3000.0, 49) * np.linspace(1.0, 0.1, 49)
    want = ref.nest_base(mub, c3, c4, 5000.0, 290.0)
    got = host_arrays.nest_base(mub, c3, c4, 5000.0, 290.0, c.P0, c.RD, c.RCP)
    for a, b in zip(got, want):
        _same(a, b)
    for bad in (np.full((3, 4), np.nan), np.full((3, 4), -7e4)):
        assert ref.nest_base(bad, c3, c4, 5000.0, 290.0) is None or np.isnan(bad).all()
        assert host_arrays.nest_base(bad, c3, c4, 5000.0, 290.0, c.P0, c.RD, c.RCP) is None


def test_winds_turn_as_the_statements_do():
    rng = np.random.default_rng(7)
    u, v = rng.normal(0, 20, (2, 9, 61, 77)).astype(np.float32)
    s, k = rng.uniform(-1, 1, (2, 61, 77)).astype(np.float32)
    for a, b in ((u, v), (u[0], v[0])):
        east, north = host_arrays.wind_to_earth(a, b, s, k)
        _same(east, a * k - b * s)
        _same(north, b * k + a * s)


def test_a_rotation_of_one_number_row_or_column_is_spread_over_the_winds():
    """Breakage this prevents (3.1.2): the card spreads such a rotation, and the processor refused it."""
    rng = np.random.default_rng(7)
    u, v = rng.normal(0, 20, (2, 9, 61, 77)).astype(np.float32)
    s, k = rng.uniform(-1, 1, (2, 61, 77)).astype(np.float32)
    levels = rng.uniform(-1, 1, (2, 9, 61, 77)).astype(np.float32)
    for sine, cosine in ((s[3, 4], k[3, 4]), (s[:1], k[:1]), (s[:, :1], k[:, :1]), (s[0], k[0]),
                         (s[None, :, :1], k[None, :, :1]), tuple(levels), (s[:1], k)):
        for back in (False, True):
            east, north = host_arrays.wind_to_earth(u, v, sine, cosine, back=back)
            turn = np.negative(sine) if back else sine
            _same(east, u * cosine - v * turn)
            _same(north, v * cosine + u * turn)
    east, north = host_arrays.wind_to_earth(u[:2, :1], v[:2, :1], s, k)      # one row of winds, a whole plane of angles
    _same(east, u[:2, :1] * k - v[:2, :1] * s)
    _same(north, v[:2, :1] * k + u[:2, :1] * s)
    for a, b, sine, cosine in ((u, v, s[:5], k[:5]), (u, v, s[:, :9], k[:, :9]), (u, v[:1], s, k)):
        with pytest.raises(ValueError, match="do not share one grid"):
            host_arrays.wind_to_earth(a, b, sine, cosine)


def test_the_snow_raster_and_its_refusals():
    rng = np.random.default_rng(8)
    raw = rng.integers(-9999, 9999, (211, 307)).astype(">i2")
    raw[3, :40] = -9999
    packed = gzip.compress(raw.tobytes(), 6)
    options = dict(slope=1.0, intercept=0.0, divisor=1000.0)
    got = host_arrays.snow_raster(packed, raw.shape, missing=-9999.0, name="swe", **options)
    _same(got, ref.snow_raster(raw.tobytes(), raw.shape, 1.0, 0.0, 1000.0, -9999.0))
    _same(host_arrays.snow_raster(gzip.compress(raw[:100].tobytes()) + gzip.compress(raw[100:].tobytes()), raw.shape,
                                  missing=-9999.0, name="swe", **options), got)
    for bad in (packed[:-9], packed[:len(packed) // 2], packed[:2000] + b"\x55" + packed[2001:], b"no gzip at all" * 9):
        with pytest.raises(ValueError, match="swe: its gzip stream is damaged or cut off"):
            host_arrays.snow_raster(bad, raw.shape, missing=-9999.0, name="swe", **options)
    with pytest.raises(ValueError, match="swe: 64777 pixels, header says 211 x 306"):
        host_arrays.snow_raster(packed, (211, 306), missing=-9999.0, name="swe", **options)


@pytest.mark.parametrize("rest", [0.05, 0.3])
def test_the_snow_carry_equals_the_statements(rest):
    rng = np.random.default_rng(9)
    series = [rng.normal(273.5, 6, (120, 133)) for _ in range(4)]
    spans, rate, span = [10800.0, 10800.0, 7200.0], 4.1, 28800.0
    a = rng.uniform(0, 1, (120, 133))
    b = a.copy()
    warm = [np.maximum(f - 273.15, 0.0) for f in series]
    for seconds, w0, w1 in zip(spans, warm, warm[1:]):
        b += float(rate) * seconds / 86400.0 * 0.5 * (w0 + w1)
    b += float(rate) * min(rest, 0.125) * warm[-1]
    if rest > 0.125:
        way = sum(seconds * 0.5 * (w0 + w1) for seconds, w0, w1 in zip(spans, warm, warm[1:]))
        b += float(rate) * (rest - 0.125) * way / span
    host_arrays.snow_melt(a, series, 273.15, [rate * s / 86400.0 * 0.5 for s in spans], rate * min(rest, 0.125),
                          [s * 0.5 for s in spans], rate * (rest - 0.125) if rest > 0.125 else 0.0, span)
    _same(a, b)
    w1, w0, d1, d0 = rng.choice([0.0, 1.0, 2.5, 7.0], (4, 60, 71))
    w1[3, 3] = np.nan
    gained, deeper = host_arrays.snow_gain(w1, w0, d1, d0)
    want = np.maximum(w1 - w0, 0.0)
    _same(gained, want)
    _same(deeper, np.where(want > 0.0, np.maximum(d1 - d0, 0.0), 0.0))


def test_cells_outside_a_range_are_counted():
    field = np.array([169.9, 170.0, 300.0, 400.0, 400.1, np.nan, np.inf], np.float32)
    assert host_arrays.outside(field, 170.0, 400.0) == 4
    assert host_arrays.outside(field[1:4], 170.0, 400.0) == 0



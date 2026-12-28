"""The start state's arithmetic runs in the CPU preparation library, value for value what the NumPy bodies give."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.core import constants as c
from gpuwm.core import noahmp_libm
from gpuwm.core.grid import finalize_vertical_coord, make_vertical_coord
from gpuwm.ingest import host_arrays, real

RNG = np.random.default_rng(20261227)


class _NotNumpy:
    """NumPy under another name: the near-ground functions then run their reference bodies."""
    def __getattr__(self, name):
        return getattr(np, name)


REFERENCE = _NotNumpy()


def same(native, reference):
    native, reference = np.asarray(native), np.asarray(reference)
    assert native.dtype == reference.dtype and native.shape == reference.shape
    kind = {4: np.uint32, 8: np.uint64}[native.itemsize]
    both_nan = np.isnan(native) & np.isnan(reference)
    differ = (native.view(kind) != reference.view(kind)) & ~both_nan if native.ndim else native != reference
    # +0 and -0 are one value
    differ = differ & ~((native == 0.0) & (reference == 0.0))
    assert not differ.any(), (int(differ.sum()), np.argwhere(differ)[:3])


@pytest.fixture(scope="module")
def column():
    nz, ny, nx = 41, 57, 63
    coord = make_vertical_coord(nz, stretch=1.4, hybrid_opt=2)
    finalize_vertical_coord(coord, 5000.0)
    terrain = 900.0 + 1500.0 * RNG.random((ny, nx))
    base = real._make_real_base_serial(coord, terrain, 5000.0, 290.0, 2)
    pressure = base.pb * (1.0 + 0.002 * RNG.standard_normal((nz, ny, nx)))
    temperature = 220.0 + 85.0 * (pressure / 1.0e5) + RNG.standard_normal((nz, ny, nx))
    return SimpleNamespace(coord=coord, terrain=terrain, base=base, p=pressure, t=temperature,
                           q=np.abs(0.012 * (pressure / 1.0e5) ** 3 * RNG.random((nz, ny, nx))),
                           rh=RNG.uniform(-5.0, 130.0, (nz, ny, nx)), nz=nz, ny=ny, nx=nx)


@pytest.mark.parametrize("workers", [1, 3, 8])
def test_conversions(column, workers):
    x, more = column, {"column_workers": workers}
    odd = x.t.copy()
    odd[3, 4, 5], odd[4, 4, 5], odd[5, 4, 5] = 0.0, c.SVP3, np.nan
    pressure = x.p.copy()
    pressure[1, 2, 3], pressure[-1] = 0.0, 40.0
    same(real._saturation_mixing_ratio(odd, pressure, x.rh, **more),
         real._saturation_mixing_ratio_serial(odd, pressure, x.rh))
    same(real._saturation_mixing_ratio(x.t, x.p, **more), real._saturation_mixing_ratio_serial(x.t, x.p, 100.0))
    same(real._cap_stratospheric_qv(x.q, x.p, **more), real._cap_stratospheric_qv_serial(x.q, x.p))
    same(real._specific_humidity_to_mixing_ratio(x.q, **more), real._specific_humidity_to_mixing_ratio_serial(x.q))
    same(real._mixing_ratio_to_relative_humidity(x.t, x.p, x.q, **more),
         real._mixing_ratio_to_relative_humidity_serial(x.t, x.p, x.q))
    theta = real._potential_temperature_from_temperature(x.t, x.p, **more)
    same(theta, real._potential_temperature_from_temperature_serial(x.t, x.p))
    same(real._temperature_from_potential_temperature(theta, x.p, **more),
         real._temperature_from_potential_temperature_serial(theta, x.p))
    same(real._moist_specific_volume(theta, x.q, x.p, **more), real._moist_specific_volume_serial(theta, x.q, x.p))


def test_a_view_and_a_narrow_field_give_the_same_values(column):
    x = column
    t, p = np.asfortranarray(x.t), x.p[:, ::-1]
    same(real._potential_temperature_from_temperature(t, p),
         real._potential_temperature_from_temperature_serial(x.t, x.p[:, ::-1]))
    narrow = x.t.astype(np.float32)
    same(real._potential_temperature_from_temperature(narrow, x.p),
         real._potential_temperature_from_temperature_serial(narrow.astype(np.float64), x.p))
    same(host_arrays.owned(narrow[1:, ::2, 3:]), narrow[1:, ::2, 3:].astype(np.float64))
    same(host_arrays.contiguous(x.t.transpose(2, 0, 1), np.float32), x.t.transpose(2, 0, 1).astype(np.float32))


def test_refusals_keep_their_words(column):
    x = column
    wet = x.q.copy()
    wet[2, 3, 4] = 1.5
    with pytest.raises(ValueError, match=r"specific humidity must be finite in .* outside_cells=1 of"):
        real._specific_humidity_to_mixing_ratio(wet, column_workers=4)
    with pytest.raises(ValueError, match="mixing ratio non-negative"):
        real._mixing_ratio_to_relative_humidity(x.t, x.p, -wet, column_workers=4)
    with pytest.raises(ValueError, match="surface virtual temperature"):
        real.surface_pressure_from_surface(x.p[0], x.terrain, x.terrain, -x.t[0], x.q[0])
    with pytest.raises(ValueError, match="adjusted surface pressure"):
        real.surface_pressure_from_surface(-x.p[0], x.terrain, x.terrain, x.t[0], x.q[0])
    with pytest.raises(ValueError, match="analytic base-state range"):
        real._make_real_base_uncached(x.coord, x.terrain + 60000.0, 5000.0, 290.0, 2, column_workers=2)


@pytest.mark.parametrize("option", [1, 2])
def test_base_state_and_geopotential(column, option):
    x = column
    native = real._make_real_base_uncached(x.coord, x.terrain, 5000.0, 290.0, option, column_workers=5)
    reference = real._make_real_base_serial(x.coord, x.terrain, 5000.0, 290.0, option)
    for name in ("mub", "pb", "alb", "thb", "phb", "terrain_z"):
        same(getattr(native, name), getattr(reference, name))
    dry = reference.mub * (1.0 + 0.01 * RNG.standard_normal(x.terrain.shape))
    alpha = reference.alb * (1.0 + 0.02 * RNG.standard_normal(x.p.shape))
    split = real._fp32_geopotential_split(reference, x.coord, dry, alpha, option, column_workers=5)
    same(split, real._fp32_geopotential_split_serial(reference, x.coord, dry, alpha, option))
    # the plain f64 column, as the bubble placement reads it
    k = x.coord
    if option == 2:
        full = k.c3f[:, None, None] * dry + k.c4f[:, None, None] + 5000.0
        half = k.c3h[:, None, None] * dry + k.c4h[:, None, None] + 5000.0
        from gpuwm.core import portable_math as pm
        layer = alpha * half * pm.log(full[:-1] / full[1:])
    else:
        layer = -k.dnw[:, None, None] * (k.c1h[:, None, None] * dry + k.c2h[:, None, None]) * alpha
    phi = np.zeros((x.nz + 1, *dry.shape))
    np.cumsum(layer, axis=0, out=phi[1:])
    same(real._half_level_height_agl(reference, k, dry, alpha, hypsometric_opt=option),
         0.5 * (phi[:-1] + phi[1:]) / c.G)


def test_moisture_integral(column):
    x = column
    height = np.cumsum(np.full(x.p.shape, 350.0), axis=0) + 0.1 * x.terrain
    height[5, 7] = height[4, 7]                 # a layer without depth
    surface = x.p[0] * 1.01
    surface[3:9] = x.p[6, 3:9]                  # columns whose ground lies among the levels
    fields = (x.q, x.p, x.t, height, surface, x.t[0] + 1.0, x.q[0], 0.1 * x.terrain)
    for flip in (False, True):
        given = [value[::-1] if flip and value.ndim == 3 else value for value in fields]
        dry, weight, order = real._integrate_moisture(*given, column_workers=6)
        out, total = np.empty_like(dry), np.empty_like(weight)
        real._integrate_moisture_vectorized_slab(*given, order=order, out_pd=out, out_intq=total)
        same(dry, out)
        same(weight, total)
    buried = surface.copy()
    buried[11, 13] = 10.0
    with pytest.raises(ValueError, match=r"column \(31, 13\)"):
        real._integrate_moisture(*fields[:4], buried, *fields[5:], column_workers=4, row_offset=20)


def test_near_ground_steps(column):
    x = column
    source_p = np.sort(RNG.uniform(3.0e4, 1.02e5, (12, x.ny, x.nx)), axis=0)[::-1].copy()
    source_t = 230.0 + 70.0 * source_p / 1.0e5 + RNG.standard_normal(source_p.shape)
    ps = RNG.uniform(8.0e4, 1.01e5, x.terrain.shape)
    t2, skin = 296.0 + 3.0 * RNG.standard_normal(ps.shape), 294.0 + 4.0 * RNG.standard_normal(ps.shape)
    q2 = 0.01 * RNG.random(ps.shape)
    target = ps * (1.0 - np.linspace(0.001, 0.3, 20)[:, None, None])
    both = lambda function, *values: (function(*values), function(*values, xp=REFERENCE))
    same(*both(real.two_metre_temperature_on_our_ground, t2, source_t, source_p, ps, ps * 0.97))
    first = real.lowest_level_above_ground(source_t, source_p, ps)
    same(first, real.lowest_level_above_ground(source_t, source_p, ps, xp=REFERENCE))
    p1 = real.lowest_level_above_ground(source_p, source_p, ps)
    same(real.lowest_level_above_ground(source_t.astype(np.float32), source_p.astype(np.float32), ps),
         real.lowest_level_above_ground(source_t.astype(np.float32), source_p.astype(np.float32), ps, xp=REFERENCE))
    native, reference = both(real.ground_values_under_mixed_air, t2, q2, ps, first, q2 * 0.8, p1)
    for one, other in zip(native, reference):
        same(one, other)
    inversion, expected = both(real.inversion_above_the_ground, t2, first, ps, p1)
    same(inversion, expected)
    wind = RNG.standard_normal(target.shape).astype(np.float32)
    same(*(real.wind_above_ten_metres(wind.copy(), wind[0], wind[3], p1, ps, target, inversion, xp=xp)
           for xp in (np, REFERENCE)))
    warm = source_t[:1] + np.linspace(0.0, 5.0, 20)[:, None, None]
    same(*both(real.temperature_under_an_inversion, warm, t2, skin, first, p1, ps, target, inversion))


def test_vertical_velocity(column):
    x = column
    omega = RNG.standard_normal(x.p.shape)
    native = real.vertical_velocity_from_omega(omega, x.t, x.q, x.p)
    same(native, real.vertical_velocity_from_omega(omega, x.t, x.q, x.p, xp=REFERENCE))
    w = native.astype(np.float32)
    faces = real.interface_vertical_velocity(w)
    same(faces, real.interface_vertical_velocity(w, xp=REFERENCE))
    assert (real.vertical_velocity_receipt("OMEGA", w, faces)
            == real.vertical_velocity_receipt("OMEGA", w, faces, xp=REFERENCE))


def test_scan_counts_and_places():
    field = RNG.standard_normal((40, 60, 70)).astype(np.float32)
    field[3, 4, 5], field[30, 1, 1], field[2, 2, 2] = np.nan, np.inf, 0.0
    field[7, 7, 7] = field[9, 9, 9] = -30.0
    for workers in (1, 4):
        found = host_arrays.scan(field, above=1.0, under=-1.0, workers=workers)
        finite = field[np.isfinite(field)]
        assert found.non_finite == 2 and found.zero == 1
        assert found.negative == int((field < 0).sum()) and found.not_positive == int((field <= 0).sum())
        assert found.above == int((field > 1).sum()) and found.under == int((field < -1).sum())
        assert found.least == finite.min() and found.greatest == finite.max()
        assert found.first_non_finite == np.ravel_multi_index((3, 4, 5), field.shape)
        assert found.first_least == np.ravel_multi_index((7, 7, 7), field.shape)


def test_lowest_level_gap_is_the_median(column):
    x = column
    for width in (x.nx, x.nx - 1):
        p, surface = x.p[:, :, :width], x.p[0, :, :width] * 1.004
        assert host_arrays.lowest_level_gap(p, surface) == np.median((surface - p[0]) / p[0])
    p = x.p.copy()
    p[0, 1, 1] = np.nan
    assert np.isnan(host_arrays.lowest_level_gap(p, x.p[0]))


def test_glibc_log1pf():
    bits = RNG.integers(0, 2**32, 3_000_000, dtype=np.uint32)
    near = RNG.uniform(-0.4, 1.5, 1_000_000).astype(np.float32)
    values = np.concatenate([bits.view(np.float32), near,
                             np.array([0.0, -0.0, -1.0, -2.0, np.inf, -np.inf, np.nan, 1.0, 3.0], np.float32)])
    same(host_arrays.log1pf(values), noahmp_libm.log1pf_array(values))


def test_a_library_without_an_entry_is_named(monkeypatch):
    monkeypatch.setitem(host_arrays._ENTRIES, "gpuwm_not_there", [])
    with pytest.raises(RuntimeError, match="older than this gpuwm: it has no gpuwm_not_there"):
        host_arrays._call("gpuwm_not_there")

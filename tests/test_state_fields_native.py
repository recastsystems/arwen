"""The Rust entries of a host state give the NumPy statements they replaced, bit for bit."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.core import diagnostics
from gpuwm.core.noahmp_libm import expf, expf_array, logf, logf_array
from gpuwm.ingest import handover_numbers, host_arrays, lateral_bc, preprocess_backend, quantization
from gpuwm.ingest.hrrr import _record_soil_field_stats
from tests import numpy_references as ref


def _same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    assert a.dtype == b.dtype and a.shape == b.shape
    assert a.tobytes() == b.tobytes(), f"{int((a != b).sum())} of {a.size} differ"


def _state(rng, *, profiles, moist, nz=13, ny=37, nx=41):
    f = np.float32
    def column(low, high, layers=nz):
        return rng.uniform(low, high, layers if profiles else (layers, ny, nx)).astype(f)
    phb = np.sort(column(0, 2e5, nz + 1), axis=0)
    zero = np.zeros((nz, ny, nx), f)
    return SimpleNamespace(
        p=zero.copy(), al=zero.copy(), alt=zero.copy(), mub2d=rng.uniform(8e4, 9e4, (ny, nx)).astype(f),
        mup=rng.uniform(-400, 400, (ny, nx)).astype(f), thb=column(290, 450),
        thp=rng.uniform(-9, 9, (nz, ny, nx)).astype(f), phb=phb, dphb_resid=column(-1e-3, 1e-3),
        php=rng.uniform(-40, 40, (nz + 1, ny, nx)).astype(f), alb=column(0.7, 6),
        qv=rng.uniform(0, 0.02, (nz, ny, nx)).astype(f) if moist else None, p_top=5000.0,
        **{name: np.linspace(0.02, 0.9, nz + (name in ("c3f", "c4f"))).astype(f) * scale for name, scale in dict(
            c3f=1, c4f=900, c3h=1, c4h=900, dc3f=1, dc4f=200, c1h=1, c2h=900, rdnw=-50).items()})


@pytest.mark.parametrize("option", [1, 2])
@pytest.mark.parametrize("moist", [False, True])
@pytest.mark.parametrize("profiles", [False, True])
@pytest.mark.parametrize("window", [None, (3, 5, 20, 11)])
def test_the_equation_of_state(option, moist, profiles, window):
    a = _state(np.random.default_rng(1), profiles=profiles, moist=moist)
    b = _state(np.random.default_rng(1), profiles=profiles, moist=moist)
    with np.errstate(all="ignore"):
        ref._update_diagnostics_numpy(b, option, window)
    diagnostics._update_host_diagnostics(a, option, window)
    for name in ("p", "al", "alt"):
        _same(getattr(a, name), getattr(b, name))
    assert np.isfinite(a.p).mean() > 0.5 and a.p.any()


def test_logf_and_expf_of_any_word():
    rng = np.random.default_rng(2)
    words = np.concatenate([rng.integers(0, 2**32, 60_000, dtype=np.uint64).astype(np.uint32).view(np.float32),
                            rng.uniform(-110, 95, 30_000).astype(np.float32), rng.uniform(0.5, 2, 9_000).astype(np.float32),
                            np.array([0, -0.0, 1, np.inf, -np.inf, np.nan, 1e-45, 88.72283, -103.97208], np.float32)])
    with np.errstate(all="ignore"):
        for array, scalar in ((logf_array, logf), (expf_array, expf)):
            got, want = array(words), np.array([scalar(value) for value in words], np.float32)
            nan = np.isnan(want)
            assert np.array_equal(np.isnan(got), nan)
            _same(got[~nan], want[~nan])


@pytest.mark.parametrize("seeded", [False, True])
def test_numbers_lost_beside_their_mass(seeded):
    rng = np.random.default_rng(3)
    mass = (rng.uniform(0, 1e-3, (5, 40, 50)) * (rng.random((5, 40, 50)) < 0.6)).astype(np.float32)
    number = (mass * rng.uniform(0, 3e5, mass.shape)).astype(np.float32)
    least, want, found = handover_numbers._thompson_least_number("rain"), number.copy(), 0
    for level in range(5):
        q, n = mass[level], want[level]
        lost = (n > 0) & (n < np.float32(0.5 * least) * q)
        found += int(lost.sum())
        n[lost] = 0.0 if seeded else (np.float32(least) * q[lost]).astype(n.dtype)
    assert host_arrays.drop_lost_numbers(mass, number, least, seeded=seeded) == found > 0
    _same(number, want)


def test_boundary_sides_and_their_tendency():
    rng = np.random.default_rng(4)
    field = rng.normal(0, 30, (7, 31, 43)).astype(np.float32)
    west = lateral_bc.extract_lateral_side({"t": field, "mu": field[0]}, side="east", width=5)
    _same(west["t"], np.ascontiguousarray(field[..., -5:][..., ::-1], dtype=np.float64))
    for dtype in (np.float32, np.float64):
        a, b = rng.normal(0, 30, (2, 7, 31, 5)).astype(dtype)
        _same(host_arrays.boundary_tendency(a, b, 3600.0), (b - a) / 3600.0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_values_on_a_bound(dtype):
    rng = np.random.default_rng(5)
    values = rng.uniform(0.02, 1.0, (4, 60, 70)).astype(dtype)
    values[0, :9] = np.nextafter(dtype(0.02), dtype(0))
    values[1, :9] = 1.0 + 3e-7
    values[2, 0, 0], values[3, 0, 0], values[3, 0, 1] = 1.7, np.nan, -0.5
    for low, high in ((0.02, 1.0), (0.0, None), (None, 1.0), (0.0, 2.0)):
        got, report = quantization.clamp_bound_kissing(values, minimum=low, maximum=high)
        want, wanted = ref.clamp_bound_kissing(values, minimum=low, maximum=high)
        _same(got, want)
        assert (report.clamps, report.max_excursion) == tuple(wanted)
        assert (got is values) == (want is values)


@pytest.mark.parametrize("land", [0.0, 0.6, 1.0])
@pytest.mark.parametrize("rebuilt", [False, True])
def test_the_soil_report(land, rebuilt):
    rng = np.random.default_rng(6)
    source, candidate = rng.uniform(250, 310, (4, 33, 35)), rng.uniform(245, 312, (4, 60, 70)).astype(np.float32)
    source_land, target_land = rng.random((33, 35)) < 0.7, rng.random((60, 70)) < land
    for changed in (None, (0, 0, 0, 90.0), (1, 2, 3, np.nan), (2, 5, 5, 170.0 - 1e-6)):
        field = candidate.astype(np.float64)
        if changed:
            field[changed[:3]] = changed[3]
        answers = []
        for stats in (_record_soil_field_stats, ref._record_soil_field_stats):
            report = {}
            try:
                stats(report, "SOILT", source, field, source_land, target_land, (170.0, 400.0),
                      land_columns_rebuilt=rebuilt)
            except ValueError as refusal:
                report = str(refusal)
            answers.append(report)
        assert repr(answers[0]) == repr(answers[1])


def test_winds_turn_back_onto_the_grid():
    rng = np.random.default_rng(7)
    u, v = rng.normal(0, 20, (2, 9, 61, 77)).astype(np.float32)
    s, k = rng.uniform(-1, 1, (2, 61, 77)).astype(np.float32)
    a, b = preprocess_backend._rotate_earth_to_grid_cpu(u, v, s, k)
    _same(a, u * k + v * s)
    _same(b, v * k - u * s)

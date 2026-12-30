"""The first diagnostic needs admissible particle sizes without advancing the state."""

from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu

pytestmark = [requires_gpu, pytest.mark.gpu]


@pytest.mark.parametrize(
    "mass, number, volume, density, diameter, alpha, dielectric",
    [
        ("qr", "qnr", None, 1000, 0.006, 0, 1.0),
        ("qg", "qng", "qvolg", 400, 0.020, 0, 0.224),
        ("qh", "qnh", "qvolh", 700, 0.040, 1, 0.224),
    ],
)
def test_first_echo_uses_wrf_particle_size_without_changing_state(
        monkeypatch, mass, number, volume, density, diameter, alpha, dielectric):
    import cupy as cp

    from gpuwm.core import state_reflectivity as radar
    from gpuwm.core.nssl2_contract import DEFAULT_MODE, DEFAULT_RESTART_FIELDS
    from gpuwm.core.nssl2_diagnostics import diagnose_radardd02_if_due

    # The nest interpolates each moment independently. A nonzero number
    # can describe a particle larger than allowed for this category.
    # Use two densities, a partial last slab and an in-range control.
    shape = (3, 1, 2)
    monkeypatch.setattr(radar, "_NSSL_FIRST_FRAME_CELLS", 4)
    state = SimpleNamespace(**{name: cp.zeros(shape, cp.float32) for name in DEFAULT_RESTART_FIELDS})
    rho = cp.full(shape, 0.75, cp.float32)
    rho[1] = 1.125
    temperature = cp.full(shape, 270.0, cp.float32)
    q = 1.0e-4
    getattr(state, mass).fill(q)
    if volume:
        getattr(state, volume).fill(q / density)
    factor = (4 + alpha)**3 / ((3 + alpha) * (2 + alpha) * (1 + alpha))
    minimum_count = q * factor / (density * 0.523599 * diameter**3)
    getattr(state, number)[..., 0] = minimum_count / 4
    getattr(state, number)[..., 1] = minimum_count * 10
    original = {name: value.copy() for name, value in vars(state).items()}
    normal = cp.empty_like(rho)
    diagnose_radardd02_if_due(state, rho, temperature, normal, output_due=True)
    first = radar._nssl_first_frame(state, SimpleNamespace(), DEFAULT_MODE, rho,
                                    temperature, cp.empty_like(rho), (0.0, 1.0))

    # WRF v4.6.1 module_mp_nssl_2mom.F, two-moment limiter and radardd02.
    g1 = (6 + alpha) * (5 + alpha) * (4 + alpha) / ((3 + alpha) * (2 + alpha) * (1 + alpha))
    ze = 1.e18 * (6 / (np.pi * 1000))**2 * g1 * dielectric * rho[..., 0].get() * q**2 / minimum_count
    np.testing.assert_allclose(first[..., 0].get(), 10 * np.log10(ze), rtol=0, atol=3.e-5)
    cp.testing.assert_array_equal(first[..., 1], normal[..., 1])
    for name, saved in original.items():
        cp.testing.assert_array_equal(getattr(state, name).view(cp.uint32), saved.view(cp.uint32))


def test_cold_start_matches_wrf_ice_snow_and_graupel_intercept():
    import cupy as cp

    from gpuwm.core.nssl2_contract import DEFAULT_MODE, DEFAULT_RESTART_FIELDS
    from gpuwm.core.state_reflectivity import _nssl_first_frame

    # Columns contain only ice, snow and exponential graupel, respectively.
    # WRF v4.6.1 nssl_2mom_driver, ipconc=5, first step, dt=1e-7 s,
    # T=253 K, p=80000 Pa, qv=.001, W=0. Independent rows vary air density.
    rho = cp.asarray([0.75, 1.125], dtype=cp.float32)[:, None, None]
    rho = cp.repeat(rho, 3, axis=2)
    state = SimpleNamespace(**{name: cp.zeros_like(rho) for name in DEFAULT_RESTART_FIELDS})
    state.qv.fill(0.001)
    state.qi[..., 0] = 1.e-3
    state.qni[..., 0] = 10.
    state.qs[..., 1] = 1.e-6
    state.qns[..., 1] = 2.e-5
    state.qg[..., 2] = 6.72e-9
    state.qng[..., 2] = 4.7e-6
    state.qvolg[..., 2] = 6.72e-9 / 500.
    first = _nssl_first_frame(state, SimpleNamespace(), DEFAULT_MODE, rho,
                              cp.full_like(rho, 253.), cp.empty_like(rho), (0., 1.))
    expected = [[10.826417, 8.459954, 9.915642], [12.587330, 10.220867, 12.997238]]
    np.testing.assert_allclose(first[:, 0].get(), expected, rtol=0, atol=3.e-5)


def test_initial_graupel_density_and_number_are_consistent():
    import cupy as cp

    from gpuwm.core.nssl2_contract import DEFAULT_MODE, DEFAULT_RESTART_FIELDS
    from gpuwm.core.state_reflectivity import _nssl_first_frame

    # With a narrow distribution, using the old bulk volume at radar
    # would undo the particle size correction at the 170 kg/m3 bound.
    rho = cp.ones((1, 1, 2), cp.float32)
    state = SimpleNamespace(**{name: cp.zeros_like(rho) for name in DEFAULT_RESTART_FIELDS})
    state.qg.fill(1.e-4)
    state.qng.fill(0.05)
    state.qvolg[..., 0] = 1.e-4 / 100.
    state.qvolg[..., 1] = 1.e-4 / 170.
    volumes = state.qvolg.copy()
    result = _nssl_first_frame(state, SimpleNamespace(), DEFAULT_MODE, rho,
                               cp.full_like(rho, 260.), cp.empty_like(rho), (10., 1.))
    assert float(result[0, 0, 1]) > 0.
    cp.testing.assert_allclose(result[..., 0], result[..., 1], rtol=0., atol=2.e-5)
    cp.testing.assert_array_equal(state.qvolg, volumes)

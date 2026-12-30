"""Check the physics destinations without changing any kernel implementation."""
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.core import regional_speed, step_scratch as ss
from test_shin_noah_child_price import fast_child, suite  # noqa: F401
from test_child_workspace import door, measured_mode, plan  # noqa: F401


def _state(z, y, x):
    from gpuwm.core.state import DomainState
    s = object.__new__(DomainState)
    def array(*shape):
        return np.ones(shape, np.float32)
    for k in ("p", "alt", "thp", "qv", "qc", "qi", "qs"):
        setattr(s, k, array(z, y, x))
    for k in ("c1h", "c2h", "dnw", "thb"):
        setattr(s, k, array(z))
    s.u, s.v = array(z, y, x + 1), array(z, y + 1, x)
    s.php, s.phb = array(z + 1, y, x), array(z + 1)
    s.total_mu = lambda: array(y, x)
    s.p_top = 6000.
    s.use_theta_m = 1
    s._scratch = {}
    def scratch(shape, name):
        if name not in s._scratch:
            s._scratch[name] = np.zeros(shape, dtype=np.float32)
        assert s._scratch[name].shape == shape
        return s._scratch[name]
    s.scratch = scratch
    return s


@pytest.mark.parametrize("y,x", [(17, 36), (36, 17)])
def test_initial_fused_preparation_has_disjoint_destinations(monkeypatch, y, x):
    from gpuwm.core import physics
    z = 13
    state = _state(z, y, x)
    views = ss.bind_shin_air(state)
    assert len(views) == 10
    assert ss.take_shin_air(state) is None
    # Stand in only for launches. Poison each destination to catch aliasing,
    # including a wrong order or a second preparation reusing the first.
    def fill(*args, size):
        for i, a in enumerate(args[-7:]):
            a.fill(i + 1)
    def pair(*args, size):
        args[-2].fill(8)
        args[-1].fill(9)
    monkeypatch.setattr(physics, "WRF_EXACT", False)
    monkeypatch.setattr(physics, "cp", SimpleNamespace(
        ndarray=np.ndarray, ElementwiseKernel=True, empty=np.empty, empty_like=np.empty_like))
    monkeypatch.setattr(regional_speed, "phy_prep_reuse_enabled", lambda: True)
    monkeypatch.setattr(physics, "_phy_prep_destagger_uv_kernel", lambda: pair)
    monkeypatch.setattr(physics, "_phy_prep_heights_kernel", lambda *_: pair)
    monkeypatch.setattr(physics, "_moist_prep_kernel", lambda *_: fill)
    with ss.shin_step(state, air=views):
        assert ss.take_shin_air(object()) is None
        result = physics._prepare_atmosphere_fused(state)
        second = physics._prepare_atmosphere_fused(state)
    for k, view in views.items():
        assert result[k] is view
        assert view.flags.c_contiguous
        assert view.shape == (z + int(k.endswith("_interface")), y, x)
        assert np.shares_memory(view, state._scratch[ss._SHIN_AIR[k]])
        assert not np.shares_memory(view, second[k])
        assert all(not np.shares_memory(view, a) for n, a in result.items() if n != k)
        assert np.array_equal(view, second[k])
    with pytest.raises(RuntimeError, match="early"):
        with ss.shin_step(state, air=views):
            raise RuntimeError("early")
    assert ss.take_shin_air(state) is None


@pytest.mark.parametrize("nx,ny", [(699, 630), (603, 540), (900, 300)])
def test_exact_overlap_for_both_physics_phases(fast_child, monkeypatch, nx, ny):
    c = suite(nx=nx, ny=ny, nwp_diagnostics=1, uh_layers=1, sf_surface_mosaic=1)
    actual = plan(c).estimate
    size = (10 * c.nz + 2) * nx * ny * 4
    assert actual.shin_air_bytes == size
    items = {i.name: i for i in actual.domains[0].items}
    assert not ss.shin_air_bytes(c, items, {"acoustic_cqw"})
    monkeypatch.setattr(ss, "shin_air_bytes", lambda *_: 0)
    separate = plan(c).estimate
    for phase in ("ordinary", "radiation"):
        assert getattr(separate, phase) - getattr(actual, phase) == size
    for phase in ("initialization", "history", "checkpoint", "reserve", "non_pool_device_bytes"):
        assert getattr(separate, phase) == getattr(actual, phase)


def test_declined_preparation_never_allocates_the_priced_fields_again(monkeypatch):
    from gpuwm.core import physics
    state = _state(6, 7, 8)
    views = ss.bind_shin_air(state)
    with ss.shin_step(state, air=views):
        monkeypatch.setattr(physics, "WRF_EXACT", True)
        with pytest.raises(ValueError, match="priced fused preparation"):
            physics._prepare_atmosphere_fused(state)
        assert ss.take_shin_air(state) is None
    assert physics._prepare_atmosphere_fused(state) is None
    state._scratch["rk_ru_m"] = state._scratch["rk_ru"]
    with pytest.raises(ValueError, match="overlap"):
        ss.bind_shin_air(state)

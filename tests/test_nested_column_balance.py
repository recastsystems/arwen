"""A level-by-level limiter must not make the storm's layer thickness oscillate."""
from datetime import datetime, timedelta
from types import SimpleNamespace

import netCDF4
import numpy as np
import pytest

from gpuwm import moving_window, offline_child as child
from gpuwm.core import constants as c
from gpuwm.core.grid import compute_hybrid_coeffs
from test_offline_child_vertical import _cfg, _deep_history, _ladder, _physics_binding, P_TOP


def _storm(path, index):
    """A moving warm updraft over a finite pressure deficit on the parent ladder."""
    when = datetime(2001, 1, 1) + timedelta(minutes=5 * index)
    _deep_history(path, when, nz=49, stretch=1.75, nx=35, ny=33)
    with netCDF4.Dataset(path, "a") as d:
        d.set_auto_mask(False)
        znw = np.asarray(d["ZNW"][0], dtype=np.float64)
        znu = (znw[:-1] + znw[1:])[:, None, None] / 2
        y, x = np.indices((33, 35))
        storm = np.exp(-((x-8-2*index)**2 + (y-15)**2)/40.)
        h = compute_hybrid_coeffs(znw, 2, 0.2, c.P0, P_TOP)
        mass = d["MUB"][0]
        half = h["c3h"][:, None, None]*mass + h["c4h"][:, None, None] + P_TOP
        full = h["c3f"][:, None, None]*mass + h["c4f"][:, None, None] + P_TOP
        p = half - 350.0 * storm * znu
        # A sloping updraft shifts the horizontal extrema with height.
        plume = np.exp(-((x-8-2*index-12*(1-znu))**2+(y-15)**2)/4.)
        d["T"][0] += 12.0 * plume * np.sin(np.pi * znu)
        d["QCLOUD"][0] = 0.003 * plume * np.sin(np.pi * znu)
        tv = (d["T"][0].astype("f8") + c.T0) * (1 + c.RVOVRD*d["QVAPOR"][0])
        alpha = c.RD / c.P0 * tv * (p / c.P0)**(-c.CV/c.CP)
        phi = d["PHB"][0].astype("f8")
        d["P"][0] = p - d["PB"][0]
        d["PH"][0, 1:] = phi[0] + np.cumsum(
            alpha * half * np.log(full[:-1] / full[1:]), axis=0) - phi[1:]
        d["W"][0] = (12 * np.sin(np.pi * znw))[:, None, None] * storm


def _zigzag(p, z, theta, qv, condensate):
    """Largest alternate-level change in the hydrostatic residual, hPa."""
    mid = 0.5 * (z[:-1] + z[1:])
    b = (theta + 300.) * (p/1.e5)**(2/7) * (1 + 1.608*qv) / (1 + qv + condensate)
    r = np.log(p[:-1] / p[1:]) - np.diff(mid, axis=0) / 287. * 0.5 * (1/b[1:] + 1/b[:-1])
    return (0.5 * np.abs(np.diff(r, axis=0)) * p[1:-1] / 100).max(axis=0)


def _pressure(f, qv, h):
    mass = f["MUB"] + f["MU"]
    def dry(where):
        return h["c3"+where][:, None, None]*mass + h["c4"+where][:, None, None] + P_TOP
    face = dry("f")
    dz = np.diff(f["PHB"] + f["PH"], axis=0)
    assert np.all(dz > 0)
    alpha = dz / dry("h") / np.log(face[:-1]/face[1:])
    theta = f["T"].astype("f8") + c.T0
    return c.P0 * (c.RD * theta * (1 + c.RVOVRD * qv) / (c.P0 * alpha))**(c.CP/c.CV)


@pytest.mark.parametrize("nz", [49, 64, 80])
def test_initial_and_boundary_columns_keep_the_storm_in_balance(tmp_path, nz):
    paths = [tmp_path/f"parent{i}.nc" for i in range(3)]
    for i, path in enumerate(paths):
        _storm(path, i)
    binding = _physics_binding(tmp_path)
    contract = child.validate_parent_history(paths, max_boundary_interval_seconds=300,
                                              physics_binding=binding)
    place = child.OfflineChildPlacement(35, 33, 63, 54, 3, 6, 6)
    eta = _ladder(nz, 1.75)
    cfg = _cfg(nz, nx=63, ny=54, eta_levels=eta, spec_zone=1, relax_zone=4,
               spec_bdy_width=5, hypsometric_opt=2)
    geo = SimpleNamespace(terrain=np.linspace(300., 900., 54*63).reshape(54, 63),
                          keeps_parent_pressure=True, receipt={})
    opts = dict(backend="cpu", target_mp_physics=8, child_cfg=cfg,
                child_eta_levels=eta, geography=geo)
    h = compute_hybrid_coeffs(eta.astype("f4").astype("f8"), 2, 0.2, c.P0, P_TOP)
    states = [child.interpolate_parent_initial_state(
        path, place, physics_binding=binding, **opts) for path in paths]
    for state, path in zip(states, paths):
        with netCDF4.Dataset(path) as d:
            d.set_auto_mask(False)
            def parent(key):
                return d[key][0, :, 5:23, 5:26].astype("f8")
            ref = _zigzag(parent("P")+parent("PB"), parent("PH")+parent("PHB"),
                          parent("T"), parent("QVAPOR"), parent("QCLOUD"))
        f = state.fields
        p = _pressure(state.fields, state.microphysics["qv"], h)
        zig = _zigzag(p, f["PHB"] + f["PH"], f["T"], state.microphysics["qv"],
                      state.microphysics["qc"])
        # A parent cell spans nine child cells. Count a column only once.
        assert np.count_nonzero(zig > 1) <= 2 * 3**2 * np.count_nonzero(ref > 1)
        assert zig.max() < 3
        assert np.all(np.diff(p, axis=0) < 0)
        assert np.max(np.abs(p - state.fields["P"] - state.fields["PB"])) < 0.5
    with moving_window.window_scope(True):
        tables = child.build_offline_lateral_boundaries(
            contract, place, initial_state=states[0], **opts)
    for n, interval in enumerate(tables.boundaries.intervals):
        for side in ("west", "east", "south", "north"):
            for step in (0, 1):
                def sample(name):
                    pair = getattr(interval.fields[name], side)
                    return pair.value.astype("f8") + step * 300 * pair.tendency
                def strip(name):
                    return child._slice_side(states[n+step].fields[name], side, 5)
                mu = sample("mu")[0]
                mass = mu + strip("MUB")
                def coupled(where):
                    return h["c1"+where][:, None, None]*mass + h["c2"+where][:, None, None]
                f = dict(MUB=strip("MUB"), MU=mu, T=sample("theta") / coupled("h"),
                         PHB=strip("PHB"), PH=sample("phi") / coupled("f"))
                qv = sample("qv") / coupled("h")
                pressure = _pressure(f, qv, h)
                zig = _zigzag(pressure, f["PHB"] + f["PH"], f["T"], qv,
                              sample("qc") / coupled("h"))
                assert np.all(zig < 1.)
                assert np.all(np.diff(pressure, axis=0) < 0)
                assert np.max(np.abs(pressure-strip("PB")-strip("P"))) < 0.5


@pytest.mark.parametrize("declared", [False, True])
def test_same_levels_keep_pressure_with_the_new_thickness(tmp_path, declared):
    # This checks the non-hydrostatic signal independently of the noise test.
    # The ordinary dry + vapour rebalance would discard this perturbation.
    path = tmp_path / "parent.nc"
    _storm(path, 0)
    eta = _ladder(49, 1.75) if declared else None
    cfg = _cfg(49, nx=63, ny=54, eta_levels=eta, spec_bdy_width=5, hypsometric_opt=2)
    geo = SimpleNamespace(terrain=np.full((54, 63), 350.0),
                          keeps_parent_pressure=True, receipt={})
    place = child.OfflineChildPlacement(35, 33, 63, 54, 3, 6, 6)
    binding = _physics_binding(tmp_path)

    def prepared():
        return child.interpolate_parent_initial_state(
            path, place, physics_binding=binding, backend="cpu",
            target_mp_physics=8, child_cfg=cfg, child_eta_levels=eta,
            geography=geo)

    first = prepared()
    with netCDF4.Dataset(path, "a") as d:
        d.set_auto_mask(False)
        znw = d["ZNW"][0].astype("f8")
        storm = -100. * (znw[:-1] + znw[1:]) / 2.
        d["P"][0] += storm[:, None, None]
    second = prepared()
    h = compute_hybrid_coeffs(znw, 2, 0.2, c.P0, P_TOP)
    p1, p2 = (_pressure(s.fields, s.microphysics["qv"], h) for s in (first, second))
    assert np.max(np.abs((p2 - p1) - storm[:, None, None])) < 0.5
    np.testing.assert_allclose(second.fields["PSFC"] - first.fields["PSFC"],
                               storm[0], atol=0.02)


def _weight(water, h, mass):
    """Pa: water per unit dry mass over the dry layers above each column's ground."""
    edge = h["c3f"][:, None, None] * mass + h["c4f"][:, None, None]
    return (water * -np.diff(edge, axis=0)).sum(axis=0)


@pytest.mark.parametrize("nz", [49, 64])
def test_all_water_weighs_at_the_start_and_at_the_edge(tmp_path, nz):
    """The cloud's weight is in the start and in every edge frame; mass, theta and water stay as without it."""
    paths = [tmp_path/f"parent{i}.nc" for i in range(3)]
    for i, path in enumerate(paths):
        _storm(path, i)
    binding = _physics_binding(tmp_path)
    contract = child.validate_parent_history(paths, max_boundary_interval_seconds=300, physics_binding=binding)
    place = child.OfflineChildPlacement(35, 33, 63, 54, 3, 6, 6)
    eta = _ladder(nz, 1.75)
    cfg = _cfg(nz, nx=63, ny=54, eta_levels=eta, spec_zone=1, relax_zone=4, spec_bdy_width=5, hypsometric_opt=2)
    h = compute_hybrid_coeffs(eta.astype("f4").astype("f8"), 2, 0.2, c.P0, P_TOP)

    def made(water):
        geo = SimpleNamespace(terrain=np.linspace(300., 900., 54*63).reshape(54, 63), receipt={},
                              keeps_parent_pressure=False, weighs_all_water=water)
        opts = dict(backend="cpu", target_mp_physics=8, child_cfg=cfg, child_eta_levels=eta, geography=geo)
        states = [child.interpolate_parent_initial_state(path, place, physics_binding=binding, **opts) for path in paths]
        with moving_window.window_scope(True):
            return states, child.build_offline_lateral_boundaries(contract, place, initial_state=states[0], **opts)

    (plain, plain_edge), (wet, wet_edge) = made(False), made(True)
    for a, b in zip(plain, wet):
        for name in a.fields:
            if name not in ("P", "PH", "PSFC"):
                np.testing.assert_array_equal(a.fields[name], b.fields[name], err_msg=name)
        for name in a.microphysics:
            np.testing.assert_array_equal(a.microphysics[name], b.microphysics[name], err_msg=name)
        mass = a.fields["MUB"] + a.fields["MU"]
        weight = _weight(a.microphysics["qc"].astype("f8"), h, mass)
        gain = b.fields["PSFC"].astype("f8") - a.fields["PSFC"]
        assert weight.max() > 50
        np.testing.assert_allclose(gain, weight, rtol=0.03, atol=1.0)
        p = _pressure(b.fields, b.microphysics["qv"], h)
        assert np.max(np.abs(p - b.fields["P"] - b.fields["PB"])) < 0.5
        zig = _zigzag(p, b.fields["PHB"] + b.fields["PH"], b.fields["T"], b.microphysics["qv"], b.microphysics["qc"])
        assert zig.max() < 1
        assert "vapour and qc" in b.receipt["terrain"]["pressure"] and "pressure" not in a.receipt["terrain"]
    for n, (a, b) in enumerate(zip(plain_edge.boundaries.intervals, wet_edge.boundaries.intervals)):
        for name in a.fields:
            for side in ("west", "east", "south", "north"):
                one, two = getattr(a.fields[name], side), getattr(b.fields[name], side)
                if name != "phi":
                    np.testing.assert_array_equal(one.value, two.value, err_msg=name)
                    continue
                strip = {key: child._slice_side(wet[n].fields[key], side, 5) for key in ("MUB", "MU", "PH")}
                full = h["c1f"][:, None, None] * (strip["MUB"] + strip["MU"]) + h["c2f"][:, None, None]
                np.testing.assert_allclose(two.value, strip["PH"] * full, rtol=2e-6, atol=1.0)

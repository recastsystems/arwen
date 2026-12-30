"""Moist potential temperature carried through WRF coordinate diffusion.

The native fixture starts at horizontal_diffusion_3dmp's input boundary.
Its field is already in theta-minus-300 coordinates and its seed is nonzero.
The exact driver can take those values directly. The default driver starts
with prognostic perturbations, so we also validate the independent face
fluxes below against the same native archive before using them on that path.
"""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from conftest import requires_gpu
import _numerics_child


DATA = Path(__file__).parent / "data" / "wrf471_diff_opt1"
T0 = np.float32(300.0)


def _native_cases():
    cases = json.loads((DATA / "wrf471.json").read_text())["cases"]
    with np.load(DATA / "wrf471.npz") as data:
        for row in cases:
            if row["family"] == "horizontal" and row["perturb"] and row["stag"] == 0:
                yield row, {key: data[row["name"] + "_" + key] for key in (
                    "field", "base", "mu", "c1", "c2", "km", "mt", "mfu", "mfv", "seed", "expected")}


def _coordinate_fluxes(field, base, mu, c1, c2, kh, mt, mfv, seed, *, dx, dy, bx, by):
    """Mass-point 3dmp operator, retaining the REAL order of each face."""
    nz, ny, _ = field.shape
    mass = c1[:nz, None, None] * mu + c2[:nz, None, None]
    rate = []
    half = np.float32(0.5)
    for axis, pitch in ((2, dx), (1, dy)):
        inv = np.float32(1.0 / pitch)
        # One upper face per cell. The opposite face is its neighbor's upper
        # face. Physical outer rows below never consume a wrapped flux.
        ksum = kh + np.roll(kh, -1, axis)
        msum = mass + np.roll(mass, -1, axis)
        if axis == 1:
            north = mfv[1:ny + 1]
            factor = north * (np.float32(1.0) / north) * half
        else:
            factor = half
        conductance = factor * ksum * half * msum * inv
        change = np.roll(field, -1, axis) - field - np.roll(base, -1, axis) + base
        flux = conductance * change
        rate.append(mt * mt * inv * (flux - np.roll(flux, 1, axis)))
    result = seed + (rate[0] + rate[1])
    if bx:
        result[:, :, (0, -1)] = seed[:, :, (0, -1)]
    if by:
        result[:, (0, -1), :] = seed[:, (0, -1), :]
    return result


def _same(actual, expected, label):
    assert actual.dtype == expected.dtype == np.float32
    np.testing.assert_array_equal(actual.view("u4"), expected.view("u4"), err_msg=label)


def test_thermal_flux_reference_matches_all_native_words():
    checked = set()
    for row, a in _native_cases():
        got = _coordinate_fluxes(
            a["field"], a["base"], a["mu"], a["c1"], a["c2"], a["km"],
            a["mt"], a["mfv"], a["seed"], dx=row["dx"], dy=row["dy"], bx=row["bx"], by=row["by"])
        _same(got, a["expected"], row["name"])
        checked.add(row["name"])
    assert checked == {f"h{i}_0_1" for i in range(8)}


def _driver_row(state, cfg, physics=None):
    """Run the production time-t driver up to its thermal tendency, before map division."""
    from gpuwm.core import dycore

    assert cfg.diff_opt == 1 and cfg.use_theta_m == state.use_theta_m == 1
    km = state.scratch(state.p.shape, "smag_km")
    kh = state.scratch(state.p.shape, "smag_kh")
    specs = dycore._smag2d_specs(state, km, kh, time_t=True)
    thermal = [row for row in specs if row[5] == "smag_rth"]
    assert len(thermal) == 1 and thermal[0][0] is state.thp0
    out = state.scratch(state.p.shape, "smag_rth")
    out.fill(np.nan)
    dycore._compute_wrf_smag_tendencies(
        state, cfg, km, kh, thermal, time_t=True, physics_tendencies=physics)
    return out.get(), kh.get()


def _exact_driver(monkeypatch):
    """Supply WRF's recorded inputs at the coefficient and physics boundaries."""
    from types import SimpleNamespace
    from gpuwm.core import dycore
    from gpuwm.core.state import DomainState
    from tools.wrf_diffopt1_oracle.model_case import configuration

    assert dycore.WRF_EXACT
    for row, a in _native_cases():
        cfg = replace(configuration(moist=True), use_theta_m=1, mp_physics=8,
                      dx=row["dx"], dy=row["dy"], open_x=bool(row["bx"]), open_y=bool(row["by"]))
        state = DomainState(cfg)
        state.set_map_coriolis(msft=a["mt"], msfu=a["mfu"], msfv=a["mfv"])
        state.thb.fill(T0)
        state.thp0.set(a["field"])
        state.thp.fill(np.nan)
        state.qv0.fill(np.float32(0.008))
        state.mub2d.set(a["mu"])
        state.c1h.set(a["c1"][:cfg.nz])
        state.c2h.set(a["c2"][:cfg.nz])
        state.scratch(state.p.shape, "diff1_theta_initial").set(a["base"])
        state.rth_t.set(a["seed"])
        held = SimpleNamespace(ru=None, rv=None, rw=None, rtheta=state.rth_t)

        # The native horizontal fixtures pin Kh directly. Its generation
        # has separate WRF comparisons. Poison Km to catch a momentum read.
        def supply_kh(state, cfg, km, kh, *, time_t):
            assert time_t
            km.fill(np.nan)
            kh.set(a["km"])

        monkeypatch.setattr(dycore, "launch_wrf_smag2d_km", supply_kh)
        actual, _ = _driver_row(state, cfg, held)
        _same(actual, a["expected"], row["name"])


def _mapped_driver(monkeypatch):
    """Require both optimized launches, including the borrowed temperature workspace."""
    from gpuwm.config import RunConfig
    from gpuwm.core import arwen_plus_rk3_slow as slow, constants, dycore, rk_increments
    from gpuwm.core.grid import make_base_state, make_vertical_coord
    from gpuwm.core.state import init_at_rest
    from gpuwm.core.terrain import bell_hill

    assert not dycore.WRF_EXACT
    bounded = slow.bounded_coordinate_kernel
    convert = rk_increments.mixing_temperature
    launches = []

    def record_bounded(device, unit="diff_opt1"):
        kernel = bounded(device, unit)

        def run(grid, block, args):
            launches.append("bounded")
            return kernel(grid, block, args)
        return run

    def record_convert(*args, coordinate):
        ran = convert(*args, coordinate=coordinate)
        if ran and coordinate:
            launches.append("thermal")
        return ran

    monkeypatch.setattr(slow, "bounded_coordinate_kernel", record_bounded)
    monkeypatch.setattr(rk_increments, "mixing_temperature", record_convert)
    for mp, dx, dt in ((8, 3000., 15.), (18, 300., 1.2)):
        cfg = RunConfig(nx=35, ny=17, nz=8, dx=dx, dy=dx, dt=dt, ztop=8000.,
                        run_seconds=0., terrain_opt=1, hill_height=500., hill_halfwidth=3*dx,
                        hybrid_opt=2, moist=True, use_theta_m=1, mp_physics=mp, bl_pbl_physics=5,
                        diff_opt=1, km_opt=4, diff_6th_opt=2, diff_6th_slopeopt=0,
                        specified=True, spec_zone=1, h_sca_adv_order=5, moist_adv_opt=1)
        vc = make_vertical_coord(cfg.nz, hybrid_opt=cfg.hybrid_opt, etac=cfg.etac)
        base = make_base_state(vc, lambda z: 300. + .003 * np.asarray(z),
                               p_surf=cfg.p_surf, ztop=cfg.ztop, terrain_z=bell_hill(cfg))
        state = init_at_rest(cfg, vc, base)
        rng = np.random.default_rng(1831 + mp)
        state.set_map_coriolis(**{name: rng.uniform(.85, 1.15, getattr(state, name).shape)
                                  for name in ("msft", "msfu", "msfv")})
        for name in ("u0", "v0", "w0", "mup0", "php0"):
            array = getattr(state, name)
            array.set(rng.standard_normal(array.shape).astype("f4"))
        thb = state.thb.get()
        qv = rng.uniform(.002, .018, thb.shape).astype("f4")
        dry = thb + rng.standard_normal(thb.shape).astype("f4")
        # Give the time-t moist perturbation extra low bits so that using
        # the sixth-order filter's subtraction order would be visible.
        thp = dry * (np.float32(1) + np.float32(constants.RVOVRD)*qv) - thb + np.float32(1.1e-5)
        state.qv0.set(qv)
        state.thp0.set(thp)
        state.thp.fill(np.nan)
        theta = (thp + thb) - T0
        initial = thb - T0
        assert np.any(theta != thp + initial)
        launches.clear()
        actual, kh = _driver_row(state, cfg)
        assert launches == ["thermal", "bounded"]
        _same(state._scratch["pd_scale"].get(), theta, "thermal workspace")
        _same(state._scratch["diff1_theta_initial"].get(), initial, "t_init")
        expected = _coordinate_fluxes(
            theta, initial, state.mub2d.get() + state.mup0.get(), state.c1h.get(), state.c2h.get(),
            kh, state.msft.get(), state.msfv.get(), np.zeros_like(theta),
            dx=cfg.dx, dy=cfg.dy, bx=True, by=True)
        assert np.isfinite(expected).all() and np.any(expected != 0)
        _same(actual, expected, f"mp_physics={mp}")


@pytest.mark.gpu
@requires_gpu
def test_moist_coordinate_thermal_seed_matches_native():
    _numerics_child.run(__file__, ["_exact_driver"], "strict", "1",
                        env={"GPUWM_NUMERICS": "strict", "ARWEN_PLUS": "0"})


@pytest.mark.gpu
@requires_gpu
def test_moist_coordinate_forecast_rows():
    test_thermal_flux_reference_matches_all_native_words()
    _numerics_child.run(__file__, ["_mapped_driver"], "fast", "0",
                        env={"GPUWM_NUMERICS": "fast", "ARWEN_PLUS": "1", "GPUWM_FAST_DEFAULTS": "1"})

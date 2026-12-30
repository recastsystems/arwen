"""Check the resident storm adapter including radar on every MP call."""
from dataclasses import replace

import numpy as np
import pytest
from conftest import requires_gpu

pytestmark = [pytest.mark.gpu, requires_gpu]


def _seed(state, seed):
    import cupy as cp
    from gpuwm.core import constants as c
    rng = np.random.default_rng(seed)
    nz, ny, nx = shape = state.p.shape
    z = np.arange(nz + 1, dtype=np.float32)[:, None, None]
    h = 260. * z + 1.85 * z * z
    ridge = rng.uniform(5., 350., (ny, nx))
    state.phb[...] = cp.asarray((h + ridge) * c.G, dtype="f")
    state.php[...] = cp.asarray(rng.uniform(-5., 5., state.php.shape), dtype="f")
    state.w[...] = cp.asarray(rng.uniform(-8., 22., state.w.shape), dtype="f")
    state.w[0] = state.w[-1] = 0
    height = .5 * (h[1:] + h[:-1]) + ridge
    p = 99000. * np.exp(-height / 7840.)
    temperature = 297. - .0067 * np.minimum(height, 13000.) + rng.uniform(-6., 6., shape)
    rho = p / (287. * temperature)
    qv = np.exp(-height / 2350.) * rng.uniform(.008, .025, shape)
    qv[:, :, 1:10] = 0  # Contiguous clear lanes, including both signs of zero.
    qv[:, :, 1::nx] = -0.
    state.p[...] = cp.asarray(p, dtype="f")
    state.alt[...] = cp.asarray(1. / rho, dtype="f")
    state.thb.fill(np.float32(300.))
    thermal = temperature / (p / c.P0)**c.RCP * (1. + c.RVOVRD * qv)
    state.thp[...] = cp.asarray(thermal - 300., dtype="f")
    state.qv[...] = cp.asarray(qv, dtype="f")
    ccn = np.full(shape, np.float32(408163264.), dtype=np.float32)
    ccn[:, :, 10:] *= rng.uniform(.1, 1.3, ccn[:, :, 10:].shape).astype("f")
    state.qnn[...] = cp.asarray(ccn)
    for i, (mass, number, mag, num) in enumerate((
            ("qc", "qndrop", .0018, 1.e8), ("qr", "qnr", .0029, 1.e4),
            ("qi", "qni", .0008, 3.e6), ("qs", "qns", .0016, 6.e4),
            ("qg", "qng", .0012, 1.e3), ("qh", "qnh", .001, 2.e2))):
        fraction = rng.random(shape, dtype=np.float32)
        fraction[fraction < .45] = 0
        fraction[:, :, 1:10] = 0
        fraction[:, :, 3] = np.float32(-0.)
        fraction[:, :, 12+i] = np.float32(1.e-11)
        value = fraction * np.float32(mag)
        getattr(state, mass)[...] = cp.asarray(value)
        getattr(state, number)[...] = cp.asarray(fraction * np.float32(num))
        if mass in ("qg", "qh"):
            density = rng.uniform(170. if mass == "qg" else 300., 900., shape)
            getattr(state, "qvol" + mass[-1])[...] = cp.asarray(value / density, dtype="f")


def test_resident_storm_mp18_words(monkeypatch):
    import cupy as cp
    from gpuwm import numerics, wrf_exact
    from gpuwm.config import RunConfig
    from gpuwm.core import microphysics, nssl2_fast, nssl2_runtime, nssl2_storm, refl
    from gpuwm.core import nssl2_production_coordinator as coordinator
    from gpuwm.core.nssl2_contract import DEFAULT_MODE
    from gpuwm.core.physics import initialize_physics
    from gpuwm.core.state import DomainState

    if wrf_exact.ENABLED or numerics.is_strict():
        pytest.skip("Requires fast numerics")
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.delenv("GPUWM_STORM_NSSL", raising=False)
    calls = []
    radar = coordinator.launch_radardd02
    dispatch = nssl2_fast.kernel

    def record_radar(*args, **kwargs):
        calls.append("ordinary_radar")
        return radar(*args, **kwargs)

    def record(unit, name, *height):
        kernel = dispatch(unit, name, *height)

        def invoke(*args):
            result = kernel(*args)
            calls.append(unit)
            return result
        return invoke

    monkeypatch.setattr(coordinator, "launch_radardd02", record_radar)
    monkeypatch.setattr(nssl2_fast, "kernel", record)
    reference = {}
    total = 0
    for take in (False, True):
        # Initialize an MP-only driver. PBL/land do no work in this isolated test.
        base = RunConfig(nx=79, ny=43, nz=49, dx=300., dy=300., ztop=18000.,
                         dt=1.2, run_seconds=60., moist=True, mp_physics=18,
                         terrain_opt=1, use_theta_m=1)
        state = DomainState(base)
        _seed(state, 1201)
        driver = initialize_physics(state, base)
        cfg = replace(base, specified=True, spec_zone=1, spec_bdy_width=7,
                      nwp_diagnostics=1, bl_pbl_physics=11, sf_surface_physics=2,
                      h_mom_adv_order=5, h_sca_adv_order=5,
                      v_mom_adv_order=3, v_sca_adv_order=3)
        if not nssl2_storm.eligible(state, cfg, DEFAULT_MODE):
            pytest.skip("Requires the qualified storm compiler")
        with monkeypatch.context() as mp:
            if not take:
                mp.setenv("GPUWM_STORM_NSSL", "0")
            for step in range(3):
                if step == 1:
                    _seed(state, 1202)
                calls.clear()
                result = microphysics.apply(state, cfg, cfg.dt, refl_10cm_due=True)
                driver.accept_microphysics(result, dt=cfg.dt)
                assert driver.microphysics_updates == step + 1
                expected = bool(take and step)
                assert calls.count("nssl2_storm") == int(expected), calls
                assert calls.count("ordinary_radar") == int(not expected), calls
                assert calls.count("nssl2_prepare_ice") == int(expected), calls
                assert calls.count("nssl2_gs_supersaturation") == int(expected), calls
                assert calls.count("nssl2_scatter_radii") == int(not expected), calls
                names = (*nssl2_runtime._REGISTRY_NAMES, "thp", "h_diabatic", "effc", "effi", "effs")
                arrays = {key: getattr(state, key) for key in names}
                arrays.update((key, getattr(result, key)) for key, _ in nssl2_runtime._PRECIPITATION_SLOTS)
                arrays["refl"] = refl.consume_refl_10cm(state)
                assert not refl.refl_10cm_is_stashed(state)
                assert len(arrays) == 31
                for key, arr in arrays.items():
                    host = cp.asnumpy(arr)
                    assert np.isfinite(host).all(), (step, key)
                    if key == "refl":
                        assert host.max() > 0.
                    if not take:
                        reference[step, key] = host.view("u4")
                        continue
                    np.testing.assert_array_equal(reference[step, key], host.view("u4"),
                                                  err_msg=f"step {step} {key}")
                    total += host.size
        del driver, state
    print("MP18 matched", total, "words in 31 arrays at each of 3 steps")

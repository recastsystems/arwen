"""RUC land melt. Check energy independently from the returned temperatures."""
import numpy as np
import pytest

from conftest import requires_gpu
from gpuwm.core import ruc, ruc_tier


def _column(temp=273.45, mass=1., density=150., cover=1., levels=9):
    q = float(ruc.ruc_qsn(np.float32(temp))) / 1000.
    x = dict.fromkeys(ruc.RUC_SNOW_TEMPERATURE_COLUMN_INPUTS, 0.)
    x.update(snwe=mass/1000., snwepr=mass/1000., snhei=mass/density,
             snowfrac=cover, beta=1., deltsn=50./density, snth=10./density,
             rhosn=density, rhonewsn=density, meltfactor=1., patm=1., tabs=temp,
             qvatm=q, emiss=.96, rnet=100., rho=1., drycan=1., soilt=temp, soilt1=temp, qvg=q)
    x = {k: np.array([v], np.float32) for k, v in x.items()}
    x.update({k: np.full((levels, 1), v, np.float32) for k, v in
              dict(tso=temp, tranf=0., thdif=5e-7, cap=2.e6).items()})
    x["_hail_columns"] = np.array([mass], np.float32)
    return x


@pytest.mark.parametrize("step,old", [(5/9, .0448), (5, .4032), (15, 1.2096), (60, 4.8384)])
def test_winter_rate(step, old):
    # The 1 K floor is active, and neither retention nor the supply limits melt.
    for on, tagged, expected in [(False, True, old), (True, True, 4.8384),
                                 (False, False, old), (True, False, old)]:
        x = _column()
        if not tagged:
            del x["_hail_columns"]
        with ruc_tier.ruc_hail_melt_scope(on):
            y = ruc.ruc_snow_temperature_step(x, delt=step, conflx=20.)
        assert float(y.smelt[0]) * 86400000 == pytest.approx(expected, rel=5e-7)


@pytest.mark.parametrize("levels", [6, 9])
@pytest.mark.parametrize("step", [5/9, 5., 60.])
@pytest.mark.parametrize("fresh,cover,mass", [(True, .25, 8.), (False, .04, 1.266),
                                             (False, 1., .01), (True, 1., 8.)])
def test_fusion_debits_skin_and_soil(fresh, cover, mass, step, levels):
    x = _column(290., mass, 500., cover, levels)
    x["rnet"][:] = 0.
    if fresh:
        x["newsnow"][:] = x["snhei"]
    with ruc_tier.ruc_hail_melt_scope(True):
        y = ruc.ruc_snow_temperature_step(x, delt=step, conflx=20.)
    melted = 1.e3 * float(y.smelt[0]) * step
    assert 0 < melted <= mass + 1.e-6
    assert 1.e3 * float(y.snwe[0]) + melted == pytest.approx(mass, abs=1.e-6)
    assert float(y.snoh[0]) * step == pytest.approx(335000. * melted, rel=2.e-7)
    assert y.soilt[0] < 290 and y.tso[0, 0] < 290
    # Constant capacity, fixed bottom, no evaporation or sensible exchange.
    z = ruc.ruc_soil_geometry(levels)[0].astype(float)
    dz = np.diff(z)
    t = y.tso[:, 0].astype(float)
    soil = 1.e6 * np.dot(dz, t[1:] + t[:-1] - 580.)
    bottom = (t[-2] - t[-1]) / dz[-1]
    skin = 10. * (1004.5 * (float(y.soilt[0])-290.) + 2.835e6 * float(y.qvg[0]-x["qvg"][0]))
    residual = -bottom * step - skin - soil - 335000. * melted
    # Binary32 kelvin output loses at most half an ULP at each level.
    rounded = 0.5 * np.spacing(np.float32(290.)) * (2.e6*z[-1] + 10045.)
    assert abs(residual) < rounded + .1


def test_switch_keeps_closure_and_compiled_units_separate():
    with ruc_tier.ruc_hail_melt_scope(False):
        old = ruc_tier.ruc_fused_source(9, fast_libm=False)
        with ruc_tier.ruc_hail_melt_scope(True):
            assert not ruc_tier.ruc_snow_closure_active()
            assert ("GPUWM_RUC_HAIL_MELT", 1) in ruc_tier.ruc_module_defines(9)
            new = ruc_tier.ruc_fused_source(9, fast_libm=False)
        assert "ruc_dense_ice" in new and "ruc_dense_ice" not in old
        assert ruc_tier.ruc_fused_source(9, fast_libm=False) == old


@pytest.mark.gpu
@requires_gpu
def test_melt_on_device():
    import cupy as cp
    from gpuwm.core.ruc_gpu import ruc_snow_temperature_step_cuda

    x = _column(290., 8., 500., .25)
    x["newsnow"][:] = x["snhei"]
    x_gpu = {k: cp.asarray(v) for k, v in x.items()}
    with ruc_tier.ruc_hail_melt_scope(True):
        host = ruc.ruc_snow_temperature_step(x, delt=5/9, conflx=20.)
        gpu = ruc_snow_temperature_step_cuda(x_gpu, delt=5/9, conflx=20.)
        assert 0 < float(gpu.smelt[0]) < .008 / (5/9)
        for name in ("tso", "soilt", "snwe", "smelt", "snoh"):
            np.testing.assert_allclose(getattr(gpu, name).get(), getattr(host, name), rtol=4.e-6)


def test_trace_melt_is_liquid_once_and_fresh_hail_survives_dilution():
    x = dict.fromkeys(ruc.RUC_SNOW_PREP_COLUMN_INPUTS, 0.)
    x.update(_hail_columns=np.array([.01], np.float32),
             ts1d=np.full((9, 1), 295., np.float32), tabs=295., soilt=295.,
             sat=.45, alb=.2, alb_snow=.8, emiss=.97, rhosn=125., znt=.1,
             prcpms=1.e-5, newsnms=1.e-8, grauprat=1.)
    with ruc_tier.ruc_hail_melt_scope(True):
        trace = ruc.ruc_snow_preparation(x, delt=1., ivgtyp=[10], iland=[10])
        assert trace.snwe[0] == 0.
        assert trace.smelt[0] == pytest.approx(1.e-8, rel=1.e-6)
        assert trace.infwater[0] == pytest.approx(1.001e-5, rel=1.e-6)
        x.update(snwe=.001, snhei=.008, newsnms=.00001)
        mixed = ruc.ruc_snow_preparation(x, delt=1., ivgtyp=[10], iland=[10])
        assert mixed.rhosnfall[0] == 500. and mixed.rhosn[0] < 350.
        assert mixed.snow_mosaic[0] == 0.
        assert mixed.snwe[0] == pytest.approx(.00101)


def test_inherited_light_ice_on_warm_ground_has_to_pay_for_fusion():
    # Carried hail can be diluted by light ice with no new fall.
    x = _column(293.39, .245, 125.42, .00694)
    x["tabs"][:] = 297.35
    with ruc_tier.ruc_hail_melt_scope(True):
        y = ruc.ruc_snow_temperature_step(x, delt=5/9, conflx=20.)
    assert 0. < y.smelt[0] * 5/9 < .000245
    assert y.snwe[0] + y.smelt[0] * 5/9 == pytest.approx(.000245, rel=5e-7)
    assert y.snoh[0] == pytest.approx(y.smelt[0]*3.35e8, rel=2e-7)


@pytest.mark.parametrize("cover", [.05, .2, .8, 1.])
def test_ice_tiles_exchange_with_air_and_melt(cover):
    """Air can deposit frost on ice while exposed ground evaporates."""
    x = _column(295.9, 8., 500., cover)
    x["tabs"][:] = 298.
    x["qvatm"][:] = .012
    x["qkms"][:] = x["tkms"][:] = .066
    x["rho"][:] = 1.116
    dt = 5/9
    with ruc_tier.ruc_hail_melt_scope(True):
        y = ruc.ruc_snow_temperature_step(x, delt=dt, conflx=20.)
    tf = np.float32(273.15)
    assert y.snwe[0] > 0.
    assert y.soilt1[0] == tf
    assert float(y.soilt[0]) == pytest.approx(
        (1.-cover) * float(y.tso[0, 0]) + cover * float(tf), abs=4.e-5)
    # Vapour and fusion are independent mass terms in the ice budget.
    ice = float(x["rho"][0] * x["qkms"][0] * (y.qvg[0] - y.qsg[0]))
    assert ice < 0.
    assert 1000. * float(y.snwe[0]) + dt * (1000. * float(y.smelt[0]) + ice) == pytest.approx(8., abs=1.e-6)
    upward = float(x["rho"][0] * x["qkms"][0] * (y.qsg[0] - x["qvatm"][0]))
    heat = float(x["rho"][0] * x["tkms"][0]) * 1004.5 * (
        cover * (298. - float(tf)) + (1.-cover) * (298. - float(y.tso[0, 0])))
    net = 100. + heat - 2.835e6 * ice - 2.5e6 * upward
    assert net == pytest.approx(float(y.snoh[0] + y.snflx[0] + y.storage[0]), abs=.12)


def test_trace_hail_keeps_exposed_soil_resistance(monkeypatch, tmp_path):
    """First dense call over dry ground, including ice exhausted within the call."""
    import ruc_on_processor
    from gpuwm.core import regional_speed
    from test_ruc_heat_books import Run

    monkeypatch.setattr(regional_speed, "_mode_now", lambda: "fast")
    monkeypatch.setattr(regional_speed, "wrf_exact_requested", lambda: False)
    for key in (ruc_tier.CANOPY_DRIP_ENV, ruc_tier.SOIL_BOOKS_ENV,
                ruc_tier.SNOW_BOOKS_ENV, ruc_tier.GROUND_COVER_ENV,
                ruc_tier.LEVEL_HEAT_ENV, ruc_tier.GROUND_VAPOUR_ENV):
        monkeypatch.setenv(key, "1")
    monkeypatch.setenv(ruc_tier.HEAT_BOOKS_ENV, "0")
    with ruc_tier.ruc_hail_melt_scope(True):
        text = ruc_tier.ruc_fused_source(9, snow="wrf_461", fast_libm=False)
    lib = ruc_on_processor.library(tmp_path, text, ("-O1",))
    if lib is None:
        pytest.skip("host C++ compiler unavailable")
    hail = np.array([0., .002, .0025, .005, .01], np.float32)
    run = Run(lib, 9, {i: (25.85, 25.2, 28., .08246, 0., 4., 432.58)
                       for i in range(len(hail))}, green=42.)
    c = run.c
    c.hail_columns[:] = hail
    f = c.field
    qa = .01429
    for k, val in dict(qv3d=qa, qsg=.022, qvg=.01524, psfc=92387.,
                       p8w=92290., rho3d=1.069, z3d=18.39, canwat=.0074,
                       chs=.04738, flhc=51.47, flqc=.00625,
                       gsw=3.38, rainbl=.07+hail, rainncv=.07+hail,
                       frzfrac=hail/(.07+hail), graupelncv=hail).items():
        f[k][:] = val
    f["tso"][1] = 301.325
    c.step(15., 43)
    assert f["snow"][1] == 0. and f["snow"][-1] > 0.
    assert np.all(f["snowc"] < .0002)
    # The canopy can transpire. Exposed soil cannot suddenly evaporate
    # as a saturated surface. Cover enters the returned availability once.
    # Use the solver output before the separate irrigation floor.
    h = c.out["soilm1d"][0] / (.314 - .05)
    np.testing.assert_allclose(f["mavail"], h + f["snowc"] * (1.-h), atol=3.e-7)
    assert np.max((f["qvg"]-qa)/(f["qsg"]-qa)) < .15
    assert np.ptp(f["soilt"]) < .2
    assert np.ptp(f["lh"]) < 5.
    assert np.max(abs(c.out["fltot"])) < .2


def test_hail_is_retired_before_unlabelled_swe():
    from types import SimpleNamespace
    from gpuwm.core.ruc_runtime import _hail_columns, _store_hail

    v = lambda *x: np.array(x, np.float32)
    state = dict(snow=v(4, 2, 0, 4, 4, 4), xland=v(1, 1, 1, 2, 1, 1),
                 xice=v(0, 0, 0, 0, .02, 0), lakemask=v(0, 0, 0, 0, 0, 1),
                 ruc_hail_pack=v(1, 3, .5, 0, 0, 0))
    fall = SimpleNamespace(hail_nonconvective=v(.25, 0, .5, 1, 1, 1))
    incoming = _hail_columns(state, fall, arrays=np, xice_threshold=.02, lakemodel=True)
    np.testing.assert_array_equal(incoming, [1.25, 2, .5, 0, 0, 0])
    state["ruc_smelt"] = v(.25, 0, .5, 0, 0, 0) / 1000
    state["snow"][:] = v(4, 1, 2, 4, 4, 4)
    _store_hail(state, incoming, 1., arrays=np)
    np.testing.assert_array_equal(state["ruc_hail_pack"], [1, 1, 0, 0, 0, 0])
    fall.hail_nonconvective.fill(0)
    np.testing.assert_array_equal(_hail_columns(state, fall, arrays=np), [1, 1, 0, 0, 0, 0])
    np.testing.assert_array_equal(state["snow"], [4, 1, 2, 4, 4, 4])


def test_ordinary_snow_next_to_hail_matches_every_driver_word(monkeypatch, tmp_path):
    import ruc_on_processor
    from gpuwm.core import regional_speed
    from test_ruc_heat_books import Run

    monkeypatch.setattr(regional_speed, "_mode_now", lambda: "fast")
    monkeypatch.setattr(regional_speed, "wrf_exact_requested", lambda: False)
    monkeypatch.setenv(ruc_tier.HEAT_BOOKS_ENV, "0")
    table = {0: (5., 2., 2., .25, 5., 500., 300.),
             1: (-5., -1., -2., .25, 20., 30., 250.),
             2: (2., .5, 3., .25, 2., 350., 320.),
             3: (22., 20., 18., .25, 2., 200., 400.),
             4: (22., 20., 18., .25, 2., 200., 400.)}
    runs = []
    for on in (False, True):
        with ruc_tier.ruc_hail_melt_scope(on):
            source = ruc_tier.ruc_fused_source(9, snow="wrf_461", fast_libm=False)
        folder = tmp_path / str(on)
        folder.mkdir()
        lib = ruc_on_processor.library(folder, source, ("-O1",))
        if lib is None:
            pytest.skip("host C++ compiler unavailable")
        run = Run(lib, 9, table)
        run.dt = 15.
        f = run.c.field
        f["snowh"][1:] = f["snow"][1:] / 450.
        f["graupelncv"][2] = .09
        f["snowncv"][2] = .01
        f["rainncv"][2] = f["rainbl"][2] = .1
        f["frzfrac"][2] = 1.
        run.c.hail_columns[-1] = 2.
        runs.append(run)
    a, b = runs
    for _ in range(4):
        for run in runs:
            run.step()
        for key in a.c.layout.DRIVER_TARGET_NAMES:
            x, y = (run.c.field[key].view(np.uint32) for run in runs)
            np.testing.assert_array_equal(x[..., :-1], y[..., :-1], err_msg=key)
    assert a.c.field["snom"][-1] != b.c.field["snom"][-1]

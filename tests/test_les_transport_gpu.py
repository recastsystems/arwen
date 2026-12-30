"""The packed LES energy row has its own source, bounds, limiter and inflow."""
import os

import numpy as np
import pytest

from conftest import requires_gpu

pytestmark = [requires_gpu, pytest.mark.gpu]


@pytest.mark.parametrize("nx,ny,rows", [(39, 23, 6), (59, 43, 20)])
@pytest.mark.parametrize("hostile", [False, True, "subnormal"])
def test_les_tke_matches_all_three_ordinary_updates(monkeypatch, hostile, nx, ny, rows):
    import cupy as cp
    from gpuwm import numerics
    from gpuwm.config import RunConfig
    from gpuwm.core import arwen_plus as ap, moist, scalar_pack as pack
    from gpuwm.core.state import DomainState

    if moist.WRF_EXACT:
        pytest.skip("the ordered pack is a fast-only route")
    for key in (ap.ENV, *ap.PARTS, *ap.CONFLICTS, "GPUWM_FWD_SPEED_ALL",
                "GPUWM_DYCORE_FAST_ADVECTION", "GPUWM_DYCORE_FAST_SLOW",
                "GPUWM_DYCORE_FAST_ACOUSTIC"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GPUWM_LES_ROUTES", "1")
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(numerics, "_mode", "fast")
    cfg = RunConfig(nx=nx, ny=ny, nz=9, dx=100., dy=100., ztop=20000., dt=.4,
                    run_seconds=60., specified=True, nested=False, time_step_sound=4,
                    mp_physics=18, use_theta_m=1, moist=True, moist_cq=True,
                    h_sca_adv_order=5, diff_opt=2, km_opt=2, mix_isotropic=1,
                    mix_full_fields=False, bl_pbl_physics=0, sf_sfclay_physics=5,
                    sf_surface_physics=3, num_soil_layers=9, spec_bdy_width=rows + 1, relax_zone=rows,
                    ra_physics=4, ra_rrtmg_variant="rte-rrtmgp")

    # Exercise the algorithm in isolation after checking the release refusal.
    from gpuwm.core import les_fast
    assert not les_fast.selected("ROUTES", cfg)
    monkeypatch.setattr(les_fast, "_qualified", lambda _: {"ROUTES"})

    def run(fast):
        rng = np.random.default_rng(6752)
        s = DomainState(cfg)
        s.set_map_coriolis(msft=rng.uniform(.91, 1.09, s.mup.shape))
        s.mub2d.fill(90123.)
        s.mup0.fill(1.125)
        s.mup.fill(-47.5)
        s.fnm.fill(.4375)
        s.fnp.fill(.5625)
        s.rdnw.fill(-9.)
        s.c1h[...] = cp.asarray(np.linspace(1., -.0625, cfg.nz), dtype=cp.float32)
        s.c2h.fill(10000.)
        rate = s.scratch(s.p.shape, "smag_rtke")
        for dst, scale in ((s.u, 1.e5), (s.v, 1.e5), (s.w, 50.), (s.tke, 2.), (rate, 1.e4)):
            dst[...] = cp.asarray(rng.uniform(-scale, scale, dst.shape).astype("f4"))
        if hostile == "subnormal":
            from test_les_subnormal_gpu import fill_tiny
            for n, dst in enumerate((s.tke, rate, s.u)):
                fill_tiny(dst, n)
        elif hostile:
            edge = np.array([0, 0x80000000, 1, 0x80000001, 0x007fffff,
                             0x7fc00000, 0x7f800000, 0xff800000], dtype="u4")
            for dst in (s.tke, rate, s.u):
                dst.view(cp.uint32)[2, 5, 2:10] = cp.asarray(edge)
        s.tke0[...] = s.tke
        original = s.tke
        held = {name: cp.zeros_like(rate) for name in moist.moist_species(s)}
        plan = pack.rolling_sources(s, cfg, held, cfg.dt)
        assert (plan is not None) == fast
        if fast:
            assert plan.tke is not None
        stages = []
        for i, dt in enumerate((cfg.dt / 3, cfg.dt / 2, cfg.dt)):
            if fast:
                pack.advance(s, cfg, s.u, s.v, s.w, s.mub2d + s.mup0, s.mub2d + s.mup, dt,
                             final=i == 2, first=i == 0, physics_tendencies=None,
                             fixed_tendencies=plan, export=False, ordered=True)
            moist.advance_tke_stage(s, cfg, s.u, s.v, s.w, dt, final=i == 2,
                                    fixed_tendency=rate, packed=fast)
            stages.append(s.tke.get().view(np.uint32))
        assert s.tke is original
        return stages

    with ap.offline_child_scope():
        monkeypatch.setenv(ap.ENV, "0")
        ap.settle_child(cfg)
        reference = run(False)
    assert ap.ENV not in os.environ  # the ordinary scope restored the absent option
    with ap.offline_child_scope():
        ap.settle_child(cfg)
        actual = run(True)
    for old, new in zip(reference, actual):
        np.testing.assert_array_equal(old, new)

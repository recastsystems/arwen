"""The packed LES energy row has its own source, bounds, limiter and inflow."""
import os

import numpy as np
import pytest

from conftest import requires_gpu

pytestmark = [requires_gpu, pytest.mark.gpu]


def _bring_all_scalars(monkeypatch):
    from gpuwm.core import moist
    from gpuwm.ingest import lateral_bc

    snapshot = lateral_bc.domain_boundary_snapshot

    def parent_tables(state):
        state._external_scalar_boundary_fields = moist.moist_species(state)
        return snapshot(state)

    monkeypatch.setattr(lateral_bc, "domain_boundary_snapshot", parent_tables)


@pytest.mark.parametrize("mp,ccn,nx,ny", [(18, -1, 135, 135), (18, 0, 144, 144), (8, -1, 198, 117)])
@pytest.mark.parametrize("spacing,dt", [(401., .75), (2000 / 3, 1.), (1000., 1.5)])
@pytest.mark.parametrize("complete", [True, False])
def test_downscale_child_at_coarser_spacing(monkeypatch, mp, ccn, nx, ny, spacing, dt, complete):
    """Settle the whole child twice. The old 400 m limit leaves the scalar filter running in both."""
    import gc

    import cupy as cp
    from gpuwm import numerics
    from gpuwm.core import arwen_plus as ap, dycore, les_fast, moist, scalar_pack
    from test_arwen_plus_line_gpu import _on_a_map
    from test_les_diagnostic_ccn import _storm
    from tilestream import step_record

    if dycore.WRF_EXACT:
        pytest.skip("strict runs keep the ordinary updates")
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(numerics, "_mode", "fast")
    with ap.offline_child_scope():
        if not les_fast.selected("ROUTES", _storm(mp_physics=mp, nssl_ccn_on=ccn)):
            pytest.skip("no ordered transport on this platform")
    if complete:
        _bring_all_scalars(monkeypatch)
    stages, advance = [], scalar_pack.advance

    def observed(*args, **kw):
        stages.append(kw["ordered"])
        return advance(*args, **kw)

    monkeypatch.setattr(scalar_pack, "advance", observed)

    def run(old_limit):
        cfg = _storm(nx=nx, ny=ny, grid_id=2, dx=spacing, dy=spacing, dt=dt,
                     mp_physics=mp, nssl_ccn_on=ccn)
        with monkeypatch.context() as change, ap.offline_child_scope():
            if old_limit:
                change.setattr(les_fast, "COARSEST_INNER", 400.)
            ap.settle_child(cfg)
            assert ap.les_child(cfg) == (not old_limit)
            state = step_record.mixed_state(cfg)
            _on_a_map(state)
            fields = ("u", "v", "w", "thp", "mup", "php", "tke") + moist.moist_species(state)
            snapshots = []
            for _ in range(2):
                dycore.step(state, cfg)
                snapshots.append({key: cp.asnumpy(getattr(state, key)) for key in fields})
            return snapshots

    old = run(True)
    assert not stages
    gc.collect()
    new = run(False)
    assert stages == [True] * 6
    for a, b in zip(old, new):
        assert np.isfinite(b["qv"]).all() and np.max(b["qv"]) > 0
        assert not [key for key, array in a.items() if array.tobytes() != b[key].tobytes()]


@pytest.mark.parametrize("mp,nx,ny", [(18, 135, 135), (8, 198, 117)])
@pytest.mark.parametrize("adaptive, complete", [(True, True), (True, False), (False, False)])
def test_running_nest_keeps_the_same_words_when_its_clock_changes(monkeypatch, mp, nx, ny, adaptive, complete):
    """Two step lengths on one child, including the live clock that interpolates its parent's edges."""
    import gc
    from dataclasses import replace

    import cupy as cp
    from gpuwm import numerics
    from gpuwm.core import dycore, les_fast, moist, scalar_pack
    from test_arwen_plus_line_gpu import _on_a_map
    from test_les_inner_nest import _inner
    from tilestream import step_record

    if dycore.WRF_EXACT:
        pytest.skip("strict runs keep the ordinary scalar updates")
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(numerics, "_mode", "fast")
    cfg = _inner(nx=nx, ny=ny, grid_id=2, dx=1000 / 3, dy=1000 / 3, dt=.5, mp_physics=mp,
                 nssl_ccn_on=-1, use_adaptive_time_step=adaptive)
    if not les_fast.selected("ROUTES", cfg):
        pytest.skip("no ordered transport on this platform")
    # The fixture builds a vapor-only edge by default. A live nest receives every species
    # in nest_fields.edge_field_kinds, including each mass's companion number.
    if complete:
        _bring_all_scalars(monkeypatch)
    stages, advance = [], scalar_pack.advance

    def observed(*args, **kw):
        stages.append((args[1].dt, kw["ordered"]))
        return advance(*args, **kw)

    monkeypatch.setattr(scalar_pack, "advance", observed)

    def run(enabled):
        monkeypatch.setenv("ARWEN_PLUS_SCALARS", str(int(enabled)))
        state = step_record.mixed_state(cfg)
        _on_a_map(state)
        assert set(moist.moist_species(state)).issubset(scalar_pack._table(state)) == complete
        clock = state._lateral_boundary_device.clock
        fields = ("u", "v", "w", "thp", "mup", "php", "tke") + moist.moist_species(state)
        snapshots = []
        for current in (cfg, replace(cfg, dt=.75, time_step_sound=6) if adaptive else cfg):
            clock.dtbc_launch_fp32 = np.float32(state.elapsed_seconds)
            clock.dt_fp32 = np.float32(current.dt)
            dycore.step(state, current)
            snapshots.append({key: cp.asnumpy(getattr(state, key)) for key in fields})
        return snapshots

    ordinary = run(False)
    assert not stages
    gc.collect()
    ordered = run(True)
    assert stages == ([(.5, True)] * 3 + [(.75, True)] * 3 if complete else [])
    for old, new in zip(ordinary, ordered):
        assert np.isfinite(new["qv"]).all() and np.max(new["qv"]) > 0
        assert not [key for key, array in old.items() if array.tobytes() != new[key].tobytes()]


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

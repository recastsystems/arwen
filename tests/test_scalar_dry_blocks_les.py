"""A large-eddy nest with NSSL and TKE skips dry blocks. Its first stage notes them itself, anew in every step."""
import os
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu

pytestmark = [requires_gpu, pytest.mark.gpu]

CASES = ("dry", "cloud", "moved", "edge", "words", "held", "new_wind", "tke_floor", "boundary")


@pytest.mark.parametrize("nx,ny,nz", [(163, 75, 49), (139, 83, 64), (99, 67, 9), (131, 75, 70)])
@pytest.mark.parametrize("case", CASES)
def test_the_stages_that_skip_dry_blocks_give_the_words_of_the_dense_ones(monkeypatch, case, nx, ny, nz):
    import cupy as cp
    from gpuwm import numerics
    from gpuwm.config import RunConfig
    from gpuwm.core import arwen_plus as ap, les_fast, moist, scalar_pack as pack
    from gpuwm.core.state import DomainState

    if moist.WRF_EXACT or cp.cuda.runtime.is_hip:
        pytest.skip("CUDA ordered fast transport")
    for key in (ap.ENV, *ap.PARTS, *ap.CONFLICTS, "GPUWM_FWD_SPEED_ALL", "GPUWM_SCALAR_ACTIVITY",
                "GPUWM_DYCORE_FAST_ADVECTION", "GPUWM_DYCORE_FAST_SLOW", "GPUWM_DYCORE_FAST_ACOUSTIC"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GPUWM_LES_ROUTES", "1")
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(numerics, "_mode", "fast")
    cfg = RunConfig(nx=nx, ny=ny, nz=nz, dx=111., dy=111., ztop=20000., dt=.4, run_seconds=60., specified=True,
                    nested=False, time_step_sound=4, mp_physics=18, use_theta_m=1, moist=True, moist_cq=True,
                    h_sca_adv_order=5, diff_opt=2, km_opt=2, mix_isotropic=1, mix_full_fields=False, bl_pbl_physics=0,
                    sf_sfclay_physics=5, sf_surface_physics=3, num_soil_layers=9, spec_bdy_width=5, relax_zone=4,
                    moist_adv_opt=1, scalar_adv_opt=1, ra_physics=4, ra_rrtmg_variant="rte-rrtmgp")
    monkeypatch.setattr(les_fast, "_qualified", lambda _: {"ROUTES"})
    built = []
    original = pack._kernel

    def record(name, *args, **kw):
        built.append(name)
        return original(name, *args, **kw)

    monkeypatch.setattr(pack, "_kernel", record)

    def run(sparse):
        monkeypatch.setenv("GPUWM_SCALAR_ACTIVITY", "1" if sparse else "0")
        built.clear()
        rng = np.random.default_rng(1207)
        s = DomainState(cfg)
        s.set_map_coriolis(msft=rng.uniform(.96, 1.04, s.mup.shape))
        s.mub2d.fill(65536.)
        s.mup0.fill(1.125)
        s.mup.fill(-4.5)
        s.fnm.fill(.4375)
        s.fnp.fill(.5625)
        s.rdnw.fill(-9.)
        s.c1h[...] = cp.asarray(np.linspace(1., .0625, nz), dtype=cp.float32)
        s.c2h.fill(10000.)
        s.u[...] = cp.asarray(rng.uniform(-3e5, 3e5, s.u.shape).astype("f4"))
        s.v[...] = cp.asarray(rng.uniform(-3e5, 3e5, s.v.shape).astype("f4"))
        w = rng.uniform(-300, 300, s.w.shape).astype("f4")
        w[0] = w[-1] = 0
        s.w[...] = cp.asarray(w)
        names = tuple(moist.moist_species(s))
        held = {n: cp.zeros_like(s.p) for n in names}
        rate = s.scratch(s.p.shape, "smag_rtke")
        source = cp.asarray(rng.uniform(-1e4, 1e4, rate.shape).astype("f4"))
        # TKE stands almost only below: whole blocks of it are +0, and its boundary and floor come after RK1.
        s.tke[:nz // 3] = cp.asarray(rng.uniform(-1, 2, s.tke[:nz // 3].shape).astype("f4"))
        if case == "tke_floor":
            source.fill(0)
            source[nz // 2, 30:40, 40:60] = -3.e4
        for m, n in enumerate(names):
            if n == "qv":
                getattr(s, n)[...] = cp.asarray(rng.uniform(0, 2e-2, s.p.shape).astype("f4"))
            elif case == "words" and n == "qh":
                s.qh[nz // 2, 40, 60:64] = cp.asarray(np.array([-0., 1e-41, np.inf, np.nan], "f4"))
            elif case not in ("dry", "words", "tke_floor"):
                k, j, i = (nz // 3 + m) % (nz - 2), 12 + 3 * m, 20 + 4 * m
                getattr(s, n)[k:k+2, j:j+5, i:i+9] = cp.asarray(rng.uniform(0, 1e-3, (2, 5, 9)).astype("f4"))
        rate_of = None
        if case == "boundary":
            # The table of a nest brings rain over a side, and a physics rate of its own reaches a block without a value.
            from gpuwm.ingest import lateral_bc
            now = lateral_bc.domain_boundary_snapshot(s)
            then = {key: a + (np.float32(4.e-3) if key in ("qr", "qg") else 0) for key, a in now.items()}
            lateral_bc.attach_lateral_boundaries(s, lateral_bc.build_lateral_boundaries(
                [now, then], [0., 60.], spec_bdy_width=5, spec_zone=cfg.spec_zone, relax_zone=cfg.relax_zone))
            snow = cp.zeros_like(s.p)
            snow[nz // 2, 50:56, 88:97] = np.float32(.25)
            rate_of = SimpleNamespace(scalar_for={"qs": snow}.get)
        result = []
        for step in range(3):
            # RK2 folds the sources into this storage, so a step begins with new ones.
            rate[...] = source
            for a in held.values():
                a.fill(0)
            if step and case == "moved":
                # The nest follows its storm: every field moves by whole cells, and new ground comes in at one side.
                for n in (*names, "tke"):
                    a = getattr(s, n)
                    a[:, :, :-15] = a[:, :, 15:].copy()
                    a[:, :, -15:] = 0
                s.qr[nz // 2, 20:50, -12:-4] = np.float32(1.e-4)
            if step and case == "edge":
                # Rain enters over the outer rows of a side that was dry.
                s.qr[1:nz // 2, 10:30, :5] = np.float32(3.e-4)
                s.qnr[1:nz // 2, 10:30, :5] = np.float32(900.)
            if step and case == "held":
                # A physics rate appears in a block without a value.
                held["qs"][nz // 2 + step, 55, 90:97] = np.float32(.5)
            for n in (*names, "tke"):
                getattr(s, n + "0")[...] = getattr(s, n)
            live = {n: getattr(s, n) for n in (*names, "tke")}
            plan = pack.rolling_sources(s, cfg, held, cfg.dt)
            assert plan is not None and plan.tke is not None and plan.noted == sparse
            for i, dt in enumerate((cfg.dt / 3, cfg.dt / 2, cfg.dt)):
                if case == "new_wind" and i == 2:
                    s.v[3, 38, 74] = np.float32(np.inf)
                pack.advance(s, cfg, s.u, s.v, s.w, s.mub2d + s.mup0, s.mub2d + s.mup, dt, final=i == 2, first=i == 0,
                             physics_tendencies=rate_of, fixed_tendencies=plan, export=False, ordered=True)
                moist.advance_tke_stage(s, cfg, s.u, s.v, s.w, dt, final=i == 2, fixed_tendency=rate, packed=True)
                result += [getattr(s, n).get().view("u4") for n in (*names, "tke")]
            assert all(getattr(s, n) is a for n, a in live.items())
        assert ("scalar_pack_banded_noted" in built) == sparse
        assert ("scalar_pack_banded_middle" in built) == sparse
        assert ("scalar_pack_rolling_sweep" in built) == (sparse and nz <= 64)
        assert "scalar_pack_banded_first" not in built
        return result

    with ap.offline_child_scope():
        ap.settle_child(cfg)
        dense, sparse = run(False), run(True)
    assert ap.ENV not in os.environ
    for n, (old, new) in enumerate(zip(dense, sparse, strict=True)):
        np.testing.assert_array_equal(old, new, err_msg=f"array {n}")

"""Mean flux pairing and the known zero seed on complete mapped stages."""

from dataclasses import replace

import numpy as np
import pytest
from conftest import requires_gpu

pytestmark = [pytest.mark.gpu, requires_gpu]


@pytest.mark.parametrize("stage,count", [(0, 1), (1, 1), (1, 2), (2, 4), (2, 6), (2, 3)])
@pytest.mark.parametrize("mp", [8, 18])
def test_stage_flux_pairs_match_separate_means(monkeypatch, stage, count, mp):
    import cupy as cp
    from gpuwm import numerics
    from gpuwm.core import acoustic, acoustic_columns, arwen_plus_acoustic, dycore
    from gpuwm.verify.npref import random_acoustic_state

    if acoustic.WRF_EXACT:
        pytest.skip("Exact acoustic launches are separate")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setenv("ARWEN_PLUS", "1")
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setattr(numerics, "_mode", "fast")
    cases = []
    for pair in (False, True):
        s, cfg = random_acoustic_state(seed=42, nz=19, ny=17, nx=35, hybrid_opt=2,
                                       hill_height=250., msf_amp=.1, moist=True, mp_physics=mp)
        cfg = replace(cfg, specified=True, spec_zone=1, relax_zone=4, spec_bdy_width=5,
                      emdiv=.01, smdiv=.1, epssm=.2, use_theta_m=1, diff_opt=1, km_opt=4,
                      h_mom_adv_order=5, v_mom_adv_order=3, h_sca_adv_order=5, v_sca_adv_order=3,
                      damp_opt=3, dampcoef=.2, zdamp=5000., relax_w=mp == 18)
        rng = np.random.default_rng(19)
        def random(shape):
            return cp.asarray(rng.standard_normal(shape).astype(np.float32))

        for name in "qv qc qi qr qs qg qh".split():
            a = getattr(s, name, None)
            if a is not None:
                a[...] = abs(random(a.shape)) * np.float32(.0001)
        for name in "ru_t rv_t rw_t rth_t rph_t rmu_t ww_pp".split():
            a = getattr(s, name)
            a[...] = random(a.shape)
        for name in "u_pp v_pp w_pp ph_pp th_pp p_pp mu_pp al_pp".split():
            a = getattr(s, name)
            if not stage:
                a.fill(-0. if name == "al_pp" else 0.)
            else:
                a[...] = random(a.shape) * np.float32(.0001)
        s.p_pp_old[...] = s.p_pp
        mudf = random(s.mup.shape)
        if not stage:
            mudf.fill(0)
            # Include signed zero and subnormal frame/interior tendencies.
            for array in (s.ru_t, s.rv_t):
                for index, word in enumerate((0, 0x80000000, 1, 0x80000001)):
                    array.view(cp.uint32)[index, :, :] = np.uint32(word)
        sources = (s.u_pp, s.v_pp, s.ww_pp)
        targets = tuple(cp.full_like(a, cp.nan) for a in sources)
        refs = tuple(random(a.shape) for a in sources)
        dtau = .3
        cq = acoustic.prepare_moist_cq(s, cfg)
        coef = acoustic_columns.prepare_acoustic_coefficients(s, cfg, dtau, cq=cq)
        em = dycore._prepare_emdiv_filter_launch(s, cfg, mudf)
        theta = s.thb + s.thp
        launch = acoustic_columns.prepare_acoustic_substep_launch(
            s, cfg, dtau, coef, mudf=mudf, emdiv_args=em.args, sumflux=targets, stage_substeps=count,
            stage_fields=(stage, theta, refs) if pair else None)
        assert launch.__module__ == acoustic_columns.__name__
        fused = "uv_sumflux" in launch.absorbs
        assert fused == (pair and (count in (2, 4, 6) or (count == 1 and stage == 0)))
        accumulate = arwen_plus_acoustic.prepare_fused_sumflux_stage(targets, sources, refs, count, vertical_only=fused)
        for i in range(count):
            launch(first=i == 0)
            accumulate()
        outputs = (*sources, s.w_pp, s.th_pp, s.ph_pp, s.al_pp, s.mu_pp, s.p_pp, s.p_pp_old, mudf, *targets)
        cases.append([cp.asnumpy(x) for x in outputs])
    for before, after in zip(*cases):
        assert np.isfinite(before).all()
        np.testing.assert_array_equal(before.view("u4"), after.view("u4"))

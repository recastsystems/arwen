"""Word comparison of mapped RK tendencies, sound steps and finish.

Use the real WRF crops from the vertical oracle. The held rates and the
second boundary time are deterministic test inputs, not WRF outputs.
Compare separate launches with safe/wide, including every staggered face.
"""
from dataclasses import replace
import hashlib
import numpy as np
import pytest

from conftest import requires_gpu

pytestmark = [pytest.mark.gpu, requires_gpu]


def _setup(case, mp, relax, damping, orders=(3, 3)):
    import cupy as cp
    from gpuwm.core import physics
    from gpuwm.core.state import DomainState
    from gpuwm.ingest import lateral_bc
    from gpuwm.verify.smallstep_oracle import load_cases
    from gpuwm.verify.smallstep_vertical_oracle import make_vertical_state

    raw, metadata = next((r, m) for n, r, m in load_cases() if n == case)
    # Extend the horizontal crop by endpoint repetition so the six-cell
    # relaxation frame, an interior and a partial last warp all coexist.
    raw = {k: np.pad(v, [(0, 0)] * (v.ndim-2) + [(5, 5), (13, 14)], mode="edge")
           if v.ndim >= 2 else v for k, v in raw.items()}
    src, cfg = make_vertical_state(raw, metadata)
    cfg = replace(cfg, moist=True, mp_physics=mp, use_theta_m=1, diff_opt=1, km_opt=4,
                  emdiv=0.01, smdiv=0.1, epssm=0.1, damp_opt=3, w_damping=damping,
                  relax_w=relax, relax_zone=6, spec_bdy_width=7, time_step_sound=4,
                  dt=15.0 if mp == 8 else 1.2, h_sca_adv_order=5, h_mom_adv_order=5,
                  v_sca_adv_order=orders[0], v_mom_adv_order=orders[1])
    s = DomainState(cfg)
    for name in ("u v w php phb pb p alt mup mub2d ht thb msft msfu msfv "
                 "cf1 cf2 cf3").split():
        setattr(s, name, getattr(src, name))
    for name in "rdn rdnw dnw c1h c2h fnm fnp c1f c2f".split():
        setattr(s, name, cp.asarray(raw[name.upper()]))
    s.cfn = np.float32(1.0 + raw['FNP'][-1])
    s.cfn1 = np.float32(-raw['FNP'][-1])
    s.al, s.f, s.e = (cp.asarray(raw[n]) for n in ("AL", "F", "E"))
    s.has_msf = s.rotational = True
    for key, name in zip(("QVAPOR", "QCLOUD", "QRAIN", "QICE", "QSNOW", "QGRAUP"),
                         ("qv", "qc", "qr", "qi", "qs", "qg")):
        getattr(s, name)[...] = cp.asarray(raw[key])
    if mp == 18:
        s.qh[...] = s.qg * np.float32(0.125) + np.float32(1.e-7)
    s.thp[...] = (src.thp + s.thb) * (1 + np.float32(1.608) * s.qv) - s.thb
    for name in ("u", "v", "w", "mup", "php", "thp"):
        getattr(s, name+"0")[...] = getattr(s, name)
    first = dict(lateral_bc.domain_boundary_snapshot(s))
    if relax:
        # The default snapshot omits W. Supply the parent-table branch
        # in coupled full-level units, including the map factor.
        mf = s.c1f[:, None, None] * s.total_mu()[None] + s.c2f[:, None, None]
        first["w"] = cp.asnumpy(mf * s.w / s.msft[None]).astype(np.float64)
    later = {k: a * np.float32(1.0001) for k, a in first.items()}
    bnd = lateral_bc.build_lateral_boundaries(
        [first, later], [0.0, 3600.0], spec_bdy_width=cfg.spec_bdy_width,
        spec_zone=cfg.spec_zone, relax_zone=cfg.relax_zone)
    lateral_bc.attach_lateral_boundaries(s, bnd)
    phys = physics.PhysicsTendencies.zeros(s)
    for arr, field in [(phys.ru, s.u), (phys.rv, s.v), (phys.rtheta, s.thp)]:
        arr[...] = field * np.float32(0.001)
    s.h_diabatic[...] = s.qv * np.float32(1.e-3)
    for name, field in zip(("smag_ru", "smag_rv", "smag_rw", "smag_rth"), (s.u, s.v, s.w, s.thp)):
        s.scratch(field.shape, name)[...] = field * np.float32(-0.0001)
    return s, cfg, phys


def _words(state, names, **extra):
    import cupy as cp
    arrays = {n: getattr(state, n) for n in names.split()}
    arrays.update(extra)
    return {n: cp.asnumpy(a).view(np.uint32).copy() for n, a in arrays.items()}


def _stage(s, cfg, phys, mode, stage, nsub, dtau):
    import cupy as cp
    from gpuwm.core import acoustic, acoustic_columns, acoustic_fusion, arwen_plus_acoustic
    from gpuwm.core import dycore as dy, dycore_fast, arwen_plus_rk3_slow as slow
    from gpuwm.core import rk_stage_fused, rk_increments

    fused = mode != "off"
    rhs = rk_stage_fused.prepare(s, cfg, phys)
    assert (rhs is not None) == fused, mode
    if not fused:
        dy._prepare_tendency_zero(s, fresh_phi=True)()
    fluxes = dy.stage_fluxes(s, cfg, first_stage=(stage == 0))
    cq = dy.prepare_moist_cq(s, cfg)
    if fused:
        rhs(*fluxes, cq, stage)
    else:
        dy._add_slow_tendencies(s, cfg, *fluxes, cq=cq, defer_momentum=True, fresh_phi=True)
        rk_increments.launch_mapped(s, cfg, phys, *fluxes[:2], cq)
        dy.apply_w_damping(s, cfg, fluxes[2])
        dy.record_wrf_vertical_cfl(s, cfg, fluxes[2])
        dy.apply_state_lateral_boundaries(s, cfg, rk_stage=stage)
        dycore_fast.prepare_small_step_init(
            s, cfg, ordered_init=slow.ordered_stage_init(int(cp.cuda.Device().id)))()
    seeds = "u_pp v_pp w_pp th_pp ph_pp mu_pp al_pp p_pp p_pp_old"
    yield "seed", _words(s, seeds + " ru_t rv_t rw_t rth_t rph_t rmu_t")
    mudf = s.scratch(s.mup.shape, "acoustic_mudf")
    if not stage:
        mudf.fill(0)
    em = dy._prepare_emdiv_filter_launch(s, cfg, mudf)
    module = acoustic_columns if fused else acoustic
    coef = module.prepare_acoustic_coefficients(s, cfg, dtau, cq=cq)
    yield "operator", _words(s, "", c2a=coef[0], a=coef[1][1:], alpha=coef[2][1:], gam=coef[3])
    sources = (s.u_pp, s.v_pp, s.ww_pp)
    targets = tuple(cp.zeros_like(x) for x in sources)
    if fused:
        launch = dy.prepare_acoustic_substep_launch(
            s, cfg, dtau, coef, mudf=mudf, emdiv_args=em.args,
            sumflux=targets, stage_substeps=nsub)
        assert launch.__module__ == acoustic_columns.__name__
        assert launch.joined == (True, False) and 'emdiv' in launch.absorbs
        assert launch.graph_operands[0].__module__ == acoustic_fusion.__name__
    else:
        launch = acoustic.prepare_acoustic_substep_launch(s, cfg, dtau, coef, mudf=mudf)
        assert not any(launch.joined) and not launch.absorbs
    add = arwen_plus_acoustic.prepare_fused_sumflux_stage(targets, sources, fluxes, nsub)
    for i in range(nsub):
        if not fused:
            em()
        launch(first=i == 0)
        add()
        words = _words(s, seeds + " ww_pp", mudf=mudf, ru_m=targets[0], rv_m=targets[1], ww_m=targets[2])
        # Only the physical pressure names alternate. At stage exit the
        # mapped kernel must leave both pointers in canonical order.
        if fused and (nsub-i) % 2 == 0:
            words["p_pp"], words["p_pp_old"] = words["p_pp_old"], words["p_pp"]
        yield f"sound-{i}", words
    finish = slow.prepare_small_step_finish_fused if fused else dy._prepare_small_step_finish_launch
    finish(s, cfg, dtau*nsub if stage == 2 else 0.)()
    yield "finish", _words(s, "u v w thp php mup")


@pytest.mark.parametrize("case,mp,relax,damping", [
    ("real_initial", 8, False, 0),
    ("real_evolved", 18, True, 1),
])
@pytest.mark.parametrize("mode, orders", [
    ("safe", (3, 3)), ("wide", (3, 3)),
    # A downscaled child on the HRRR-like suite under a parent with moist theta; one order alone, to tell them apart.
    ("wide", (5, 5)), ("wide", (5, 3)), ("wide", (3, 5)),
])
def test_mapped_rk_stage_matches_plain(monkeypatch, case, mp, relax, damping, mode, orders):
    import cupy as cp
    from gpuwm import numerics
    from gpuwm.core import dycore, rk_stage_fused
    if cp.cuda.Device().compute_capability != "120":
        pytest.skip("stage.prewarm supports sm_120 only")
    if dycore.WRF_EXACT:
        pytest.skip("WRF-exact excludes the mapped fast stage")
    monkeypatch.setattr(numerics, "_mode", "fast")
    for key, val in {"GPUWM_FAST_DEFAULTS":"1", "GPUWM_NUMERICS":"fast",
                     "GPUWM_RK3_GRAPH":"0", "GPUWM_DYCORE_FAST_SLOW":"1",
                     "ARWEN_PLUS":"1"}.items():
        monkeypatch.setenv(key, val)
    assert rk_stage_fused._allowed()
    results = {}
    for form in ("off", mode):
        monkeypatch.setenv("GPUWM_RK_STAGE_FUSED", form)
        s, cfg, phys = _setup(case, mp, relax, damping, orders)
        assert dycore._can_join_dry_increments(s, cfg, phys)
        assert dycore._can_defer_momentum(s, cfg)
        for stage, (nsub, dtau) in enumerate(dycore._rk_acoustic_stages(cfg)):
            for part, fields in _stage(s, cfg, phys, form, stage, nsub, dtau):
                for field, words in fields.items():
                    key = stage, part, field
                    if form == "off":
                        assert np.isfinite(words.view(np.float32)).all(), key
                        results[key] = words
                    else:
                        before = results[key]
                        assert words.shape == before.shape
                        if not np.array_equal(words, before):
                            bad = tuple(np.argwhere(words != before)[0])
                            pytest.fail(f"{case} mp={mp} {mode} {orders} {key} {bad}: "
                                        f"{before[bad]:08x} -> {words[bad]:08x}, "
                                        f"{np.count_nonzero(words != before)} differing words")
    digest = hashlib.sha256(b"".join(a.tobytes() for a in results.values())).hexdigest()
    print(case, mp, mode, orders, len(results), sum(a.size for a in results.values()), digest)


def test_vertical_damping_changes_the_tendency(monkeypatch):
    """Force exactly one large vertical Courant number before each stage's first launch."""
    import cupy as cp
    from gpuwm import numerics
    from gpuwm.core import dycore, rk_stage_fused

    if cp.cuda.Device().compute_capability != "120" or dycore.WRF_EXACT:
        pytest.skip("the mapped fast stage requires sm_120 without WRF-exact")
    monkeypatch.setattr(numerics, "_mode", "fast")
    for key, val in {"GPUWM_FAST_DEFAULTS": "1", "GPUWM_NUMERICS": "fast",
                     "GPUWM_RK3_GRAPH": "0", "GPUWM_DYCORE_FAST_SLOW": "1",
                     "ARWEN_PLUS": "1"}.items():
        monkeypatch.setenv(key, val)
    assert rk_stage_fused._allowed()
    fluxes = dycore.stage_fluxes

    def strong_updraft(s, cfg, **kwargs):
        # Only the stage input is changed. Keep the actual work buffer:
        # the joined launch holds its pointer across the stage.
        ru, rv, ww = fluxes(s, cfg, **kwargs)
        k, j, i = (n // 2 for n in s.p.shape)
        mass = s.c1f[k] * (s.mub2d[j, i] + s.mup[j, i]) + s.c2f[k]
        ww[k, j, i] = np.float32(2.) * mass / (s.rdnw[k] * np.float32(cfg.dt))
        return ru, rv, ww

    monkeypatch.setattr(dycore, "stage_fluxes", strong_updraft)
    fields = {}
    for form, damp in (("off", 0), ("off", 1), ("safe", 1), ("wide", 1)):
        monkeypatch.setenv("GPUWM_RK_STAGE_FUSED", form)
        s, cfg, phys = _setup("real_evolved", 18, True, damp)
        nsub, dtau = dycore._rk_acoustic_stages(cfg)[0]
        # A high-CFL input tests the tendency only. Do not integrate it.
        part, observed = next(_stage(s, cfg, phys, form, 0, nsub, dtau))
        assert part == "seed"
        if form == "off":
            fields[damp] = observed
            if damp:
                at = tuple(n // 2 for n in s.p.shape)
                assert fields[1]["rw_t"][at] != fields[0]["rw_t"][at]
            continue
        for name, words in fields[1].items():
            assert np.isfinite(words.view(np.float32)).all(), name
            np.testing.assert_array_equal(observed[name], words, err_msg=name)
        print("CFL=2", form, sum(a.size for a in observed.values()), "equal words")


def test_the_safe_stage_keeps_order_3(monkeypatch):
    """It launches the mapped transport, whose kernels hold order 3 alone."""
    from gpuwm import numerics
    from gpuwm.core import dycore, rk_stage_fused
    if dycore.WRF_EXACT:
        pytest.skip("WRF-exact excludes the mapped fast stage")
    monkeypatch.setattr(numerics, "_mode", "fast")
    for key, val in {"GPUWM_FAST_DEFAULTS": "1", "GPUWM_NUMERICS": "fast", "ARWEN_PLUS": "1",
                     "GPUWM_RK_STAGE_FUSED": "safe"}.items():
        monkeypatch.setenv(key, val)
    s, cfg, phys = _setup("real_initial", 8, False, 0, (5, 5))
    assert rk_stage_fused.prepare(s, cfg, phys) is None

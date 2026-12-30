"""All held words, including levels either side of a block and the specified rim."""
from dataclasses import replace
import numpy as np
import pytest
from conftest import requires_gpu

pytestmark = [requires_gpu, pytest.mark.gpu]


@pytest.mark.parametrize("nx,ny,nz,hill", [(48, 47, 3, 0.), (67, 59, 49, 270.)])
def test_ordered_stage(monkeypatch, nx, ny, nz, hill):
    km, theta, mp = 4, 0, 28
    import cupy as cp
    from gpuwm.core import arwen_plus as ap, dycore as d, mixing_ordered as order, moist
    from gpuwm.verify.npref import random_acoustic_state

    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setattr(ap, "_RUN_OFF", frozenset())
    # Settle the downscale row. A plain forecast keeps its own fast kernels.
    monkeypatch.setattr(ap, "_CHILD_PARTS", ap._CHILD_SETS[0][0])
    for key in ap.PARTS:
        monkeypatch.setenv(key, "1" if key == "ARWEN_PLUS_MIXING" else "0")
    s, cfg = random_acoustic_state(seed=521, nx=nx, ny=ny, nz=nz, hybrid_opt=2,
                                   hill_height=hill, msf_amp=.13, stretch=1.2, moist=True,
                                   mp_physics=mp)
    cfg = replace(cfg, specified=True, spec_zone=1, relax_zone=20, spec_bdy_width=21,
                  dx=300., dy=300., dt=1.5, km_opt=km, use_theta_m=theta,
                  bl_pbl_physics=5, bl_mynn_version="gsd_41",
                  sf_sfclay_physics=5, sf_surface_physics=3, ra_rrtmg_variant="rrtmg_legacy",
                  diff_opt=2, mix_isotropic=0, diff_6th_opt=2, diff_6th_factor=.12,
                  diff_6th_factor2=.04, diff_6th_thresh=.1, diff_6th_form="noaa_wrf39", diff_6th_slopeopt=1,
                  damp_opt=3, h_sca_adv_order=5, h_mom_adv_order=5, v_sca_adv_order=5,
                  v_mom_adv_order=5, zadvect_implicit=1)
    if not order.qualified(s, cfg):
        pytest.skip("Requires the qualified fast CUDA compiler")
    s.use_theta_m = theta
    rng = np.random.default_rng(17)
    for name in moist.moist_species(s):
        a = getattr(s, name)
        a[:] = cp.asarray(rng.random(a.shape, dtype=np.float32) * np.float32(.002))
        a[1, 3, 3:8].view(cp.uint32)[:] = cp.asarray([0, 1, 0x80000000, 0x80400000, 0], cp.uint32)
    if s.thb.ndim == 3:
        s.thb[:, 2::3, 1::4] += np.float32(.013)
    d._save_time_t(s)
    d.update_diagnostics(s, cfg.hypsometric_opt)
    seen = []
    kernel = order._kernel

    def record(name):
        seen.append(name)
        return kernel(name)

    monkeypatch.setattr(order, "_kernel", record)
    for on in (False, True):
        monkeypatch.setenv(ap.ENV, str(int(on)))
        d.prepare_fixed_tendencies(s, cfg)
        if not on:
            assert not seen
            gold = {k: cp.asnumpy(a).view("u4") for k, a in s._scratch.items()
                    if k.startswith(("smag_r", "smag_k"))}
            for k in gold:
                s._scratch[k].fill(np.float32(np.nan))
    assert set(seen) == {"mix_w", "mix_uv", "mix_scalars"}
    assert "smag_rth" in gold and "smag_rqv" in gold
    for k, a in gold.items():
        np.testing.assert_array_equal(a, cp.asnumpy(s._scratch[k]).view("u4"), err_msg=k)

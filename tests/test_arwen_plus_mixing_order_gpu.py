"""Exercise the ordinary and fused full metric operators on the same input."""
from dataclasses import replace

import numpy as np
import pytest

from conftest import requires_gpu

pytestmark = [requires_gpu, pytest.mark.gpu]


def test_child_held_mixing_words(monkeypatch):
    import cupy as cp
    from gpuwm import numerics
    from gpuwm.core import arwen_plus, arwen_plus_mixing, dycore
    from gpuwm.verify.npref import random_acoustic_state

    if dycore.WRF_EXACT or numerics.mode() == "strict":
        pytest.skip("ArWen+ requires fast numerics")
    state, base = random_acoustic_state(seed=144, nz=49, ny=63, nx=66, hybrid_opt=2,
                                        hill_height=250., msf_amp=.13, moist=True, mp_physics=28)
    cfg = replace(base, dx=300., dy=300., dt=1.5, use_theta_m=0, specified=True, spec_zone=1,
                  relax_zone=20, spec_bdy_width=21, km_opt=4, diff_opt=2, damp_opt=3,
                  h_mom_adv_order=5, h_sca_adv_order=5, v_mom_adv_order=5, v_sca_adv_order=5,
                  zadvect_implicit=1, bl_pbl_physics=5, bl_mynn_version="gsd_41",
                  sf_sfclay_physics=5, sf_surface_physics=3, ra_rrtmg_variant="rrtmg_legacy",
                  diff_6th_opt=2, diff_6th_form="noaa_wrf39", diff_6th_factor=0.12,
                  diff_6th_factor2=0.04, diff_6th_slopeopt=1, diff_6th_thresh=0.1)
    assert not arwen_plus_mixing._ordered_child(cfg)      # a forecast of its own keeps its quicker kernels
    monkeypatch.setattr(arwen_plus, "_CHILD_PARTS", arwen_plus._CHILD_SETS[0][0])   # as settle_child leaves it
    assert arwen_plus_mixing._ordered_child(cfg)
    rng = np.random.default_rng(63)
    names = dycore.SPECIES + dycore.extra_moist_species(state)
    assert len(names) == 11
    for n in names:
        getattr(state, n)[...] = cp.asarray(rng.random(state.p.shape, dtype=np.float32) * np.float32(.01))
    dycore._save_time_t(state)
    observed = []
    original = arwen_plus_mixing.compute_smag_hd_fast

    def record(*args, **kwargs):
        result = original(*args, **kwargs)
        observed.append(result)
        return result

    monkeypatch.setattr(arwen_plus_mixing, "compute_smag_hd_fast", record)
    slots = ("smag_km", "smag_kh", "smag_ru", "smag_rv", "smag_rw", "smag_rth",
             *("smag_r" + n for n in names))
    out = []
    for enabled in (False, True):
        monkeypatch.setattr(arwen_plus, "on", lambda part, cfg=None: enabled and part == arwen_plus_mixing.PART)
        dycore.prepare_fixed_tendencies(state, cfg)
        out.append({slot: cp.asnumpy(state._scratch[slot]).view(np.uint32) for slot in slots})
    assert observed == [{"smag_r" + n for n in names}]
    for slot in slots:
        np.testing.assert_array_equal(out[0][slot], out[1][slot], err_msg=slot)

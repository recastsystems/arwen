"""Host regressions for the child scalar dispatch and V5 multi-cell correction."""
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm import numerics
from gpuwm.config import RunConfig
from gpuwm.core import arwen_plus, moist, scalar_pack


@pytest.mark.parametrize("mp,pbl,theta,vertical,implicit,child,ordered", [
    (28, 5, 0, 5, 1, True, True),
    (28, 5, 0, 5, 1, False, False),     # a forecast of its own with the default suite
    (28, 5, 0, 5, 0, True, False),
    (28, 5, 0, 3, 1, True, False),
    (8, 5, 1, 3, 0, False, True),
    (18, 5, 1, 3, 0, False, True),
    (18, 11, 1, 3, 0, False, True),
])
def test_stage_dispatch(monkeypatch, mp, pbl, theta, vertical, implicit, child, ordered):
    class State:
        has_msf = True
        p = SimpleNamespace(shape=(49, 630, 700))
        mub2d = mup0 = mup = 0
        qv = qc = qr = object()

    if moist.WRF_EXACT:
        pytest.skip("Strict mode excludes all packed transport")
    monkeypatch.setattr(numerics, "_mode", "fast")
    monkeypatch.setattr(arwen_plus, "_RUN_OFF", frozenset())
    monkeypatch.setattr(arwen_plus, "_CHILD_PARTS", arwen_plus._CHILD_SETS[0][0] if child else None)
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_DYCORE_FAST_ADVECTION", "1")
    monkeypatch.setenv(arwen_plus.ENV, "1")
    monkeypatch.setenv(scalar_pack.PART, "1")
    cfg = RunConfig(nx=700, ny=630, nz=49, dx=300., dy=300., ztop=20000.,
                    dt=1.5, run_seconds=60., use_theta_m=theta, moist=True, mp_physics=mp,
                    specified=True, nested=False, spec_zone=1, relax_zone=20, spec_bdy_width=21,
                    km_opt=4, diff_opt=1 if theta else 2, h_sca_adv_order=5, h_mom_adv_order=5,
                    v_sca_adv_order=vertical, v_mom_adv_order=vertical, zadvect_implicit=implicit,
                    bl_pbl_physics=pbl, bl_mynn_version="gsd_41" if mp == 28 else "wrf_461",
                    sf_surface_physics=2 if pbl == 11 else 3, moist_adv_opt=1, scalar_adv_opt=1,
                    ra_rrtmg_variant="rrtmg_legacy" if mp == 28 else "rte-rrtmgp")
    state = State()
    launches = []
    monkeypatch.setattr(scalar_pack, "advance", lambda *a, **kw: launches.append(kw["ordered"]))
    monkeypatch.setattr(moist, "_apply_specified_scalar_flow_boundaries", lambda *a: None)
    for stage in range(3):
        split = (object(), object()) if implicit and stage == 2 else None
        moist.advance_scalars_stage(state, cfg, None, None, None, cfg.dt / (3-stage),
                                    final=stage == 2, apply_relax=stage == 0, implicit=split)
    assert launches == [ordered] * 3
    monkeypatch.setenv(scalar_pack.PART, "0")
    assert not scalar_pack.holds(state, cfg)


def test_fifth_order_split_face_does_not_reuse_the_upwind_courant_number():
    # A single 1.5 s split face. The two test expressions choose different donors.
    f = np.float32
    v, spacing, mass = f(-1186.853394), f(-.02), f(89014.)
    assert (v * f(1.5) / spacing) / mass == f(1)
    assert (v * f(1.5)) / (spacing * mass) > f(1)
    sweep = scalar_pack._fifth_order_sweep()
    assert "__fdiv_rn(__fdiv_rn(v*dt, spacing), layer)" in sweep
    assert "__double2float_rn(__ddiv_rn((double)(v*sum)" in sweep
    assert "for (int level = first; level <= last; ++level)" in sweep
    assert "sl_pd_flux5v(" in sweep and "sl_pd_flux3(" in sweep
    assert "__ddiv_rn" not in scalar_pack._ORDERED_SWEEP

"""The tile exception is restricted to severe MYNN with diagnostic CCN."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from gpuwm.config import RunConfig
from gpuwm.core import nssl2_storm
from gpuwm.core.nssl2_contract import resolve_nssl2_mode_for_config


def test_severe_window_radar(monkeypatch):
    from gpuwm import numerics, wrf_exact, fp32
    from gpuwm.core import preflight, launch_observer, regional_speed
    if wrf_exact.ENABLED:
        pytest.skip("Exact runs use ordinary radar")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    for flag in ("GPUWM_STORM_NSSL", "GPUWM_BINARY32", "GPUWM_NSSL2_DIAGNOSTIC_CCN"):
        monkeypatch.delenv(flag, raising=False)
    monkeypatch.setattr(numerics, "_mode", "fast")
    monkeypatch.setattr(fp32, "_HELD", [])
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: False)
    profile = SimpleNamespace(backend="cuda", compile_platform=("120", "13.4.92"))
    monkeypatch.setattr(preflight, "live_device_local_memory_profile", lambda: profile)
    cfg = RunConfig(nx=97, ny=83, nz=49, ztop=20000., dx=450., dy=450., dt=1.5,
                    grid_id=2, specified=True, run_seconds=900., moist=True,
                    use_theta_m=1, mp_physics=18, nssl_ccn_on=0, nwp_diagnostics=1,
                    enable_severe_diagnostics=True, uh_layers=1, sf_surface_physics=3,
                    h_sca_adv_order=5,
                    num_soil_layers=9, isfflx=1, bl_pbl_physics=5, bl_mynn_version="wrf_461",
                    bl_mynn_closure=2.6, bl_mynn_mixlength=1, bl_mynn_cloudpdf=2,
                    bl_mynn_tkeadvect=False, sf_sfclay_physics=5, mynn_sfclay_variant="wrf_461",
                    bldt=0., km_opt=4, diff_opt=1, cu_physics=0, physics_order="wrf",
                    ra_physics=4, ra_lw_physics=-1, ra_sw_physics=-1,
                    ra_rrtmg_variant="rte-rrtmgp", radt=3., ra_call_offset=-1)
    state = SimpleNamespace(_tile_buffer=True)
    mode = resolve_nssl2_mode_for_config(cfg)
    assert nssl2_storm.eligible(state, cfg, mode)
    for kw in (dict(uh_layers=0), dict(enable_severe_diagnostics=False), dict(nssl_ccn_on=1),
               dict(nested=True), dict(sf_surface_physics=2), dict(nwp_diagnostics=0),
               dict(h_sca_adv_order=2)):
        assert not nssl2_storm.eligible(state, replace(cfg, **kw), mode)
    for flag in ("GPUWM_STORM_NSSL", "GPUWM_BINARY32", "GPUWM_FAST_DEFAULTS",
                 "GPUWM_NSSL2_DIAGNOSTIC_CCN"):
        with monkeypatch.context() as mp:
            mp.setenv(flag, "0")
            assert not nssl2_storm.eligible(state, cfg, mode)
    for obj, key, value in ((numerics, "_mode", "strict"),
                            (regional_speed, "wrf_exact_requested", lambda: True),
                            (regional_speed, "_adjoint_attached", lambda: True),
                            (launch_observer, "OBSERVER", object())):
        with monkeypatch.context() as mp:
            mp.setattr(obj, key, value)
            assert not nssl2_storm.eligible(state, cfg, mode)

"""Regression checks for ordered full-metric mixing."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from gpuwm.config import RunConfig


def _config():
    return RunConfig(nx=132, ny=126, nz=49, dx=300., dy=300., ztop=20000., dt=1.5,
                     run_seconds=60., specified=True, spec_zone=1, relax_zone=20,
                     spec_bdy_width=21, mp_physics=28, moist=True, use_theta_m=0,
                     diff_opt=2, km_opt=4, bl_pbl_physics=5, bl_mynn_version="gsd_41",
                     sf_sfclay_physics=5, sf_surface_physics=3, ra_rrtmg_variant="rrtmg_legacy",
                     h_mom_adv_order=5, h_sca_adv_order=5, v_sca_adv_order=5, v_mom_adv_order=5,
                     zadvect_implicit=1, damp_opt=3, diff_6th_opt=2, diff_6th_form="noaa_wrf39",
                     diff_6th_factor=.12, diff_6th_factor2=.04, diff_6th_slopeopt=1)


def test_compiler_contract(monkeypatch):
    from gpuwm import numerics
    from gpuwm.core import mixing_ordered as order
    monkeypatch.setattr(numerics, "_mode", "fast")
    flags = numerics.effective_options(order._OPTIONS)
    assert {"--fmad=false", "--ftz=false", "--prec-div=true",
            "-DGPUWM_WRF_EXACT_C_DIFFUSION=1"} <= set(flags)
    source = order.source()
    for name in ("mix_uv", "mix_w", "mix_scalars"):
        assert source.count("void " + name + "(") == 1
    assert "real wrf_rdzw(" in source
    assert "void wrf_smag_hd_s(" not in source


def test_known_device_and_geometry_only(monkeypatch):
    from gpuwm.core import mixing_ordered as order, preflight, regional_speed as rs, state
    from gpuwm.core import ad_seams, launch_observer
    s = object.__new__(state.DomainState)
    s.has_msf = True
    s.p = SimpleNamespace(shape=(49, 126, 132))
    cfg = _config()
    device = SimpleNamespace(backend="cuda", compile_platform=("120", "13.4.92"))
    monkeypatch.setattr(preflight, "live_device_local_memory_profile", lambda: device)
    monkeypatch.setattr(rs, "_mode_now", lambda: "fast")
    monkeypatch.setattr(rs, "_adjoint_attached", lambda: False)
    monkeypatch.setattr(rs, "wrf_exact_requested", lambda: False)
    monkeypatch.setattr(rs, "fast_defaults_active", lambda: True)
    monkeypatch.setattr(ad_seams, "HANDLER", None)
    monkeypatch.setattr(launch_observer, "OBSERVER", None)
    assert order.qualified(s, cfg)
    for alt in (replace(cfg, specified=False), replace(cfg, diff_opt=1), replace(cfg, dfi_opt=1)):
        assert not order.qualified(s, alt)
    with monkeypatch.context() as patch:
        patch.setattr(ad_seams, "HANDLER", object())
        assert not order.qualified(s, cfg)
    with monkeypatch.context() as patch:
        patch.setattr(rs, "_mode_now", lambda: "strict")
        assert not order.qualified(s, cfg)
    with monkeypatch.context() as patch:
        patch.setattr(rs, "fast_defaults_active", lambda: False)
        assert not order.qualified(s, cfg)
    s.p.shape = (100, 8192, 8192)
    assert not order.qualified(s, cfg)
    s.p.shape = (49, 126, 132)
    device.compile_platform = ("120", "other")
    assert not order.qualified(s, cfg)

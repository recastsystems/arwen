"""Every option that enters the storm transport is checked, the others are not."""
from dataclasses import replace

import pytest

from gpuwm.core import arwen_plus, les_fast, les_mixing
from test_downscale_arwen_plus import les_config


@pytest.mark.parametrize("direct", (False, True))
def test_fine45_opt_in(monkeypatch, direct):
    cfg = les_config(km_opt=2, nz=64, nx=405, ny=405,
                     dx=111.11111450195312, dy=111.11111450195312,
                     dt=5/9, radt=9., diff_6th_factor=.12,
                     nwp_diagnostics=1, uh_layers=1, enable_severe_diagnostics=True,
                     severe_diagnostics_start_minutes=0.)
    keys = ("ROUTES", "MOMENTUM", "SCALAR_TILE", "THERMAL")
    monkeypatch.delenv("GPUWM_LES_FAST", raising=False)
    for k in keys:
        monkeypatch.delenv("GPUWM_LES_" + k, raising=False)
    with arwen_plus.offline_child_scope():
        assert not any(les_fast.selected(k, cfg) for k in keys)
    if direct:
        for k in keys:
            monkeypatch.setenv("GPUWM_LES_" + k, "1")
    else:
        monkeypatch.setenv("GPUWM_LES_FAST", "1")
    assert not any(les_fast.selected(k, cfg) for k in keys)
    with arwen_plus.offline_child_scope():
        assert all(les_fast.selected(k, cfg) for k in keys[:-1])
        assert not les_fast.selected("THERMAL", cfg)
        assert not les_mixing.mix_thermal(None, cfg, None, None, None)
        for delta in (dict(nx=243), dict(nz=49), dict(dt=.4), dict(dx=111.),
                      dict(radt=.2), dict(uh_layers=0), dict(nwp_diagnostics=0),
                      dict(enable_severe_diagnostics=False), dict(nssl_ccn_on=0),
                      dict(severe_diagnostics_start_minutes=15.)):
            assert all(les_fast.selected(k, replace(cfg, **delta, whole_nest=None)) for k in keys[:-1]), delta
        for delta in (dict(nx=47), dict(nz=48), dict(km_opt=3), dict(dx=9.), dict(gsd_diagnostics=1),
                      dict(tke_adv_opt=4),
                      dict(hailcast_opt=1), dict(nssl_ccn_on=1),
                      dict(use_adaptive_time_step=True)):
            assert not any(les_fast.selected(k, replace(cfg, **delta, whole_nest=None)) for k in keys)
        # Only the sixth-order filter reads the slope taper. No card is known here, so its packed form stays off.
        tapered = replace(cfg, diff_6th_slopeopt=1)
        assert all(les_fast.selected(k, tapered) for k in keys[:-1])
        assert not les_fast.selected("DIFF6_PACK", tapered)
        for k in keys:
            monkeypatch.setenv("GPUWM_LES_" + k, "0")
            assert not les_fast.selected(k, cfg)

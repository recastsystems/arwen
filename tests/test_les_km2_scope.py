"""The selected child must still compute the original TKE diffusion."""
from dataclasses import replace
import pytest

from gpuwm.core import arwen_plus, les_fast, les_mixing
from test_downscale_arwen_plus import les_config


@pytest.mark.parametrize("direct", (False, True))
def test_fixed_les_energy_dispatch(monkeypatch, direct):
    cfg = les_config(km_opt=2, nz=49, radt=.2, diff_6th_factor=.12)
    monkeypatch.setenv("GPUWM_LES_FAST", "0" if direct else "1")
    for key in ("ROUTES", "SCALAR_TILE", "MOMENTUM", "THERMAL"):
        flag = "GPUWM_LES_" + key
        if direct:
            monkeypatch.setenv(flag, "1")
        else:
            monkeypatch.delenv(flag, raising=False)
        assert not les_fast.selected(key, cfg)
        with arwen_plus.offline_child_scope():
            assert les_fast.selected(key, cfg) == (key != "THERMAL")
            for delta in (dict(radt=1.), dict(nz=64), dict(nx=243), dict(dx=1000/27, dy=1000/27, dt=5/27),
                          dict(enable_severe_diagnostics=True), dict(nwp_diagnostics=1)):
                assert les_fast.selected(key, replace(cfg, **delta, whole_nest=None)) == (key != "THERMAL"), delta
            for delta in (dict(h_sca_adv_order=3), dict(nssl_ccn_on=1),
                          dict(use_adaptive_time_step=True), dict(tke_budget=1)):
                assert not les_fast.selected(key, replace(cfg, **delta, whole_nest=None))
            monkeypatch.setenv(flag, "0")
            assert not les_fast.selected(key, cfg)
    assert not les_mixing.mix_thermal(None, cfg, None, None, None)

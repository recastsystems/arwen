"""The line reports the selected storm operators, not the unrelated 2-D gate."""
from dataclasses import replace

import pytest

from gpuwm.core import arwen_plus as ap, les_fast, nssl2_fast, preflight
from test_les_child_memory import DEVICE
from test_les_diagnostic_ccn import _storm, automatic


@pytest.fixture
def storm(monkeypatch, automatic):
    monkeypatch.setattr(preflight, "_LIVE_DEVICE_PROFILE", [DEVICE])
    monkeypatch.setattr(preflight, "live_device_local_memory_profile", lambda: DEVICE)
    monkeypatch.delenv("GPUWM_LES_FAST", raising=False)
    for part in ("TKE_DIFFUSION", "DIFF6_PACK", "BRICK", "STREAM_COLUMNS"):
        monkeypatch.delenv("GPUWM_LES_" + part, raising=False)
    monkeypatch.setattr(nssl2_fast, "diagnostic_ccn_enabled", lambda: True, raising=False)
    return _storm(nx=360, ny=360, dx=1000/3, dy=1000/3, dt=5/3)


@pytest.mark.parametrize("mp", (8, 18))
def test_storm_line(storm, mp, monkeypatch):
    monkeypatch.setattr(preflight, "_LIVE_DEVICE_PROFILE", [])
    cfg = replace(storm, mp_physics=mp, nssl_ccn_on=0 if mp == 18 else -1)
    with ap.offline_child_scope():
        ap.settle_child(cfg)
        text = ap.domain_line(cfg)
        assert "LES mixing (momentum, scalar stress" in text
        assert ("packed diff6" in text) == les_fast.selected("DIFF6_PACK", cfg)
        assert "mixing (km_opt" not in text
        assert text in ap.default_record()["domains"]
        if mp == 18:
            assert all(t in text for t in ("packed diff6", "NSSL field preparation", "prepared GS",
                                           "NUCOND/scatter", "direct fallout", "theta and TKE diffusion"))
            assert "microphysics (mp_physics = 18)" not in text
        else:
            assert "NSSL" not in text and "theta and TKE diffusion" in text


def test_vetoes_and_ineligible_steps(storm, monkeypatch):
    with ap.offline_child_scope():
        ap.settle_child(storm)
        for opt, label in (("MOMENTUM", "momentum"), ("SCALAR_STRESS", "scalar stress"),
                           ("DIFF6_PACK", "packed diff6"), ("TKE_DIFFUSION", "theta and TKE")):
            with monkeypatch.context() as m:
                m.setenv("GPUWM_LES_" + opt, "0")
                assert label not in ap.domain_line(storm)
        for nz in (81, 96, 97, 128):
            text = ap.domain_line(replace(storm, nz=nz))
            assert "prepared GS" in text and "direct fallout" in text
        for cfg in (replace(storm, nz=129), replace(storm, nssl_cccn=1.e9)):
            assert "prepared GS" not in ap.domain_line(cfg)
        monkeypatch.setattr(nssl2_fast, "diagnostic_ccn_enabled", lambda: False)
        assert "prepared GS" not in ap.domain_line(storm)
        monkeypatch.setattr(nssl2_fast, "enabled", lambda: False)
        assert "NSSL" not in ap.domain_line(storm)


def test_3km_line(storm, monkeypatch):
    cfg = replace(storm, nx=450, ny=369, whole_nest=None, dx=3000., dy=3000., dt=15., nz=49,
                  km_opt=4, diff_opt=1, bl_pbl_physics=5)
    for mp in (8, 18):
        text = ap.domain_line(replace(cfg, mp_physics=mp))
        assert "3 km" in text and "LES" not in text
        assert ("NSSL" in text) == (mp == 18)
    monkeypatch.setattr(preflight, "_LIVE_DEVICE_PROFILE", [])
    monkeypatch.setattr(preflight, "live_device_local_memory_profile",
                        lambda: pytest.fail("reporting cannot start a device probe"))
    assert "NSSL" not in ap.domain_line(cfg)

def test_disable_all_and_legacy_mixing(storm, monkeypatch):
    monkeypatch.setenv("GPUWM_LES_FAST", "0")
    with ap.offline_child_scope():
        ap.settle_child(storm)
        assert "LES mixing" not in ap.domain_line(storm)

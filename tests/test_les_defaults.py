"""Automatic LES selection is confined to the measured offline children."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from gpuwm.core import arwen_plus, les_fast, preflight, regional_speed
from test_downscale_arwen_plus import les_config


@pytest.mark.parametrize("row,part", [("fixed", "ROUTES"), ("moving", "SCALAR_TILE"),
                                      ("filter", "DIFF6_PACK")])
def test_automatic_les_requires_proven_child_and_compiler(monkeypatch, row, part):
    cfg = les_config(km_opt=2, nz=49, radt=.2, diff_6th_factor=.12)
    if row == "moving":
        cfg = replace(cfg, whole_nest=None, nz=64, nx=405, ny=405, dx=111.11111450195312,
                      dy=111.11111450195312, dt=5/9, radt=9., nwp_diagnostics=1,
                      uh_layers=1, enable_severe_diagnostics=True, severe_diagnostics_start_minutes=0.)
    if row == "filter":
        cfg = replace(cfg, km_opt=3, nz=64)
    for key in ("GPUWM_LES_FAST", "GPUWM_LES_" + part):
        monkeypatch.delenv(key, raising=False)
    device = SimpleNamespace(backend="cuda", compile_platform=("120", "13.4.92"))
    monkeypatch.setattr(preflight, "live_device_local_memory_profile", lambda: device)
    monkeypatch.setattr(regional_speed, "_mode_now", lambda: "fast")
    monkeypatch.setattr(regional_speed, "wrf_exact_requested", lambda: False)
    monkeypatch.setattr(regional_speed, "fast_defaults_active", lambda: True)
    assert not les_fast.selected(part, cfg)
    with arwen_plus.offline_child_scope():
        assert les_fast.selected(part, cfg)
        report = les_fast.selection_report(cfg)
        assert report["form"] == "fast" and part in report["parts"]
        with monkeypatch.context() as m:
            m.setenv("GPUWM_LES_FAST", "0")
            assert les_fast.selection_report(cfg)["form"] == "ordinary"
        if row == "moving":
            assert les_fast.selected("DIFF6_PACK", cfg)
            # Spacing, step, radiation interval and size are operands here.
            other = replace(cfg, whole_nest=None, nx=404, dx=1000/27, dy=1000/27, dt=5/27, radt=5.)
            assert les_fast.selected("DIFF6_PACK", other) and les_fast.selected(part, other)
        assert not les_fast.selected(part, replace(cfg, whole_nest=None, nx=les_fast.MOST_SIDE + 1))
        assert not les_fast.selected("THERMAL", cfg)
        device.compile_platform = ("89", "13.4.92")
        # Check the real row and the refusal independently, even when this
        # generation gains approval for one part before the others.
        from gpuwm.core import settled, storm_platform
        audit = "LES_MIXING" if part == "SCALAR_TILE" else "LES_" + part
        assert les_fast.selected(part, cfg) is storm_platform.checked(device.compile_platform, audit)
        with monkeypatch.context() as unverified:
            unverified.delitem(storm_platform.AUDITED_PLATFORMS, device.compile_platform, raising=False)
            settled.forget()          # the table changes under a run only here
            assert not les_fast.selected(part, cfg)
        device.compile_platform = ("120", "13.4.92")
        for switch in ("GPUWM_LES_FAST", "GPUWM_LES_" + part):
            with monkeypatch.context() as m:
                m.setenv(switch, "0")
                assert not les_fast.selected(part, cfg)
        for gate, value in (("_mode_now", "strict"), ("wrf_exact_requested", True),
                            ("fast_defaults_active", False)):
            with monkeypatch.context() as m:
                m.setattr(regional_speed, gate, lambda: value)
                assert not les_fast.selected(part, cfg)

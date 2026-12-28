from dataclasses import replace

import pytest

from gpuwm import downscale_pricing as dp, wrf_exact
from gpuwm.core import preflight, regional_speed, rrtmg_fast, streaming
from gpuwm.core.mynn_pbl_scratch import mynn_pricing_memory
from tilestream.autoplan import Machine
from test_downscale_pricing import _fine_child


def _nssl():
    return _fine_child(
        nx=699, ny=630, nz=49, dx=300., dy=300., dt=1.2,
        bl_pbl_physics=5, bl_mynn_version="wrf_461", sf_surface_physics=3,
        sf_sfclay_physics=5, sf_surface_mosaic=0, num_soil_layers=9,
        use_theta_m=1, icloud=1, icloud_bl=1, nssl_2moment_on=-1)


def _price(cfg, *, cap=None, free=16_369_909_760, mode="auto", sm=70):
    profile = preflight.DeviceLocalMemoryProfile(
        "RTX 5070 Ti", sm, 1536, compile_platform=("120", "13.4.92"))
    m = Machine(free, 62 * 2**30, device_profile=profile)
    with mynn_pricing_memory(total_bytes=16_611_278_848, free_bytes=free):
        return dp.price_child(
            cfg, streaming.StreamingOptions(mode=mode, vram_budget_bytes=cap),
            machine=m, basis=dp.MEASURED_BASIS, profile=profile)


@pytest.fixture
def measured_mode(monkeypatch):
    monkeypatch.setattr(regional_speed, "_mode_now", lambda: "fast")
    monkeypatch.setattr(wrf_exact, "ENABLED", False)
    monkeypatch.setattr(regional_speed, "fast_defaults_active", lambda: True)
    monkeypatch.setattr(rrtmg_fast, "enabled", lambda **kw: True)
    monkeypatch.setattr(preflight, "envelope_platform", lambda *a, **k: "linux")
    for name in ("GPUWM_WRF_EXACT", "GPUWM_NUMERICS", "GPUWM_MYNN_COLUMN_CHUNK"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("GPUWM_RRTMGP_COLUMN_CHUNK", raising=False)


def test_whole_nssl_includes_the_largest_phase_and_preserves_headroom(measured_mode):
    cfg = _nssl()
    plan = _price(cfg)
    assert plan.mode == "resident", plan.pricing_error
    e = plan.estimate
    ceiling = plan.peak_envelope_bytes
    assert ceiling == max(e.initialization, e.ordinary, e.radiation, e.history,
                          e.checkpoint) + e.reserve + e.non_pool_device_bytes
    # 60 steps from the storm restart, including two radiation calls,
    # three history frames and the final checkpoint on the measured card.
    mib = 1 << 20
    assert e.initialization >= 12_414_704_640  # restore
    assert min(e.ordinary, e.radiation, e.history, e.checkpoint) >= 14_051_514_368
    assert e.reserve >= 4 * cfg.nx * cfg.ny * (cfg.nz + 1)
    assert e.non_pool_device_bytes >= 567 * mib
    assert ceiling == 14_068 * mib
    assert _price(cfg, free=(15_611 - 1_024) * mib).mode == "resident"
    assert _price(cfg, free=(15_611 - 1_300) * mib).mode == "streamed"
    assert _price(cfg, cap=ceiling).mode == "resident"
    assert _price(cfg, cap=ceiling-1).mode == "streamed"
    assert _price(cfg, free=ceiling+preflight.EXTERNAL_MARGIN_BYTES).mode == "resident"
    assert _price(cfg, free=ceiling+preflight.EXTERNAL_MARGIN_BYTES-1).mode == "streamed"
    assert _price(cfg, mode="on").mode == "streamed"


def test_refuse_unmeasured_child_on_other_cards_or_modes(measured_mode, monkeypatch):
    cfg = _nssl()
    assert _price(cfg, sm=72).mode == "streamed"
    assert _price(replace(cfg, nx=698)).mode == "streamed"
    with monkeypatch.context() as m:
        m.setenv("GPUWM_RRTMGP_COLUMN_CHUNK", "50000")
        assert _price(cfg).mode == "streamed"
    with monkeypatch.context() as m:
        m.setattr(regional_speed, "_mode_now", lambda: "strict")
        assert _price(cfg).mode == "streamed"
    with monkeypatch.context() as m:
        m.setattr(regional_speed, "_adjoint_attached", lambda: True)
        assert _price(cfg).mode == "streamed"
    monkeypatch.setattr(regional_speed, "fast_defaults_active", lambda: False)
    assert _price(cfg).mode == "streamed"


@pytest.mark.parametrize("changes", [
    {"ny": 629}, {"nz": 50}, {"mp_physics": 8}, {"bl_pbl_physics": 1},
    {"sf_surface_physics": 2, "num_soil_layers": 4}, {"bldt": 1.},
    {"moist_adv_opt": 3}, {"scalar_adv_opt": 3}, {"momentum_adv_opt": 3},
])
def test_whole_nssl_does_not_price_other_allocation_plans(measured_mode, changes):
    plan = _price(replace(_nssl(), **changes))
    assert plan.mode == "streamed"
    assert plan.estimate is not None, plan.pricing_error
    assert not isinstance(plan.estimate, dp._WholeNsslEstimate)


@pytest.mark.parametrize("key, value", [
    ("GPUWM_WRF_EXACT", "1"), ("GPUWM_NUMERICS", "strict"),
    ("GPUWM_FAST_DEFAULTS", "0"), ("GPUWM_FWD_SPEED", "0"),
    ("GPUWM_REGIONAL_FAST_LIBM", "0"), ("GPUWM_REGIONAL_PHY_PREP_REUSE", "0"),
])
def test_whole_nssl_requires_the_measured_fast_path(monkeypatch, key, value):
    # Exercise the real mode checks, including the switches that gate
    # the RUC and atmosphere preparation workspace loans.
    monkeypatch.setattr(preflight, "envelope_platform", lambda *a, **k: "linux")
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv(key, value)
    plan = _price(_nssl())
    assert plan.mode == "streamed"
    assert plan.estimate is not None, plan.pricing_error
    assert not isinstance(plan.estimate, dp._WholeNsslEstimate)

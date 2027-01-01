"""Offline dry-pricing checks. These require neither CuPy nor a CUDA context."""
from dataclasses import replace

import pytest

from gpuwm import downscale_pricing as dp
from gpuwm.core import preflight as pf, streaming, regional_speed
from gpuwm.core.child_memory import ChildWorkspaceEstimate, child_forcing_words
from gpuwm.core.mynn_pbl_scratch import mynn_pricing_memory
from tilestream.autoplan import Machine
from test_whole_nssl_pricing import _nssl, measured_mode  # noqa: F401

MIB = 1 << 20
DEVICE = pf.DeviceLocalMemoryProfile(
    "RTX 5070 Ti", 70, 1536, compile_platform=("120", "13.4.92"))
FREE = 16_369_909_760


def mapped(**kw):
    cfg = replace(_nssl(), h_sca_adv_order=5, _legacy_h_sca=False, h_mom_adv_order=5,
                  hybrid_opt=2, hypsometric_opt=2, terrain_clock="pinned",
                  emdiv=0.01, mix_full_fields=False, relax_timescale_s=15.)
    return replace(cfg, **kw)


@pytest.fixture(autouse=True)
def door(measured_mode, monkeypatch):
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: False)


def plan(cfg, *, profile=DEVICE, top=6000., free=FREE):
    machine = Machine(free, 62 * 2**30, device_profile=profile)
    with mynn_pricing_memory(total_bytes=16_611_278_848, free_bytes=free):
        answer = dp.price_child(cfg, streaming.StreamingOptions(mode="auto"),
                                machine=machine, basis=dp.MEASURED_BASIS, profile=profile,
                                parent_top_pa=top, forcing_intervals=1)
    assert answer.pricing_error is None
    return answer


@pytest.mark.parametrize("nx, ny", [(699, 630), (690, 620), (600, 600), (621, 591),
                                     (300, 300), (900, 300), (300, 900)])
def test_mapped_grid_inventory(nx, ny):
    p = plan(mapped(nx=nx, ny=ny))
    assert isinstance(p.estimate, ChildWorkspaceEstimate)
    assert p.mode == "resident"
    assert p.estimate.history_snapshot_bytes == 0
    assert p.estimate.ordinary > p.estimate.checkpoint
    assert p.estimate.reserve >= 4 * nx * ny * 50
    assert p.peak_envelope_bytes == (p.estimate.alloc_estimate_bytes + p.estimate.non_pool_device_bytes
                                     + p.estimate.whole_beside_bytes)


def test_measured_cold_high_water_and_exact_auto_threshold():
    e = plan(mapped()).estimate
    assert e.shared_block_bytes == 894 * MIB
    assert e.forcing_bytes == (153_622_112 + 511) // 512 * 512
    assert e.ordinary >= 13260 * MIB
    assert e.initialization >= 11740 * MIB
    assert 13883 * MIB <= e.peak_envelope_bytes <= 13883 * MIB * 1.05
    free = e.peak_envelope_bytes + pf.EXTERNAL_MARGIN_BYTES
    assert plan(mapped(), free=free).mode == "resident"
    assert plan(mapped(), free=free-1).mode == "streamed"
    assert plan(mapped(nx=750, ny=660)).mode == "streamed"


def test_diagnostic_carriers_and_forcing_are_not_discarded():
    base = mapped()
    nwp = replace(base, nwp_diagnostics=1)
    uh = replace(nwp, uh_layers=1)
    a, b, d = (plan(c).estimate for c in (base, nwp, uh))
    assert isinstance(d, ChildWorkspaceEstimate)
    assert a.backing_bytes < b.backing_bytes < d.backing_bytes
    assert a.initialization < b.initialization < d.initialization
    assert plan(uh).mode == "resident"
    wider = replace(base, spec_bdy_width=10, relax_zone=9)
    assert child_forcing_words(wider) * 7 == child_forcing_words(base) * 10
    assert plan(wider).estimate.forcing_bytes > a.forcing_bytes
    assert plan(replace(base, relax_timescale_s=0.)).estimate.forcing_bytes >= 2*a.forcing_bytes


def test_actual_depth_and_shader_reservation():
    a, b, c = (plan(mapped(nx=510, ny=528, nz=z)).estimate for z in (49, 64, 65))
    assert all(isinstance(e, ChildWorkspaceEstimate) for e in (a, b, c))
    assert a.backing_bytes < b.backing_bytes < c.backing_bytes
    # Above 64 levels the fallout runs in registers from the first step on, so the radiation solver's stack is the
    # largest one launched, not the 15,504 bytes of the fallout that keeps 256 levels there.
    solver = DEVICE.cuda_context_bytes + DEVICE.reservation_bytes(28 * 66 + 24)
    assert solver <= c.non_pool_device_bytes < DEVICE.cuda_context_bytes + DEVICE.reservation_bytes(15504)
    assert b.non_pool_device_bytes <= c.non_pool_device_bytes
    # A compiler whose parallel fallout nobody has checked keeps the deep one.
    unread = replace(DEVICE, compile_platform=("120", "13.5"))
    e = plan(mapped(nx=510, ny=528, nz=65), profile=unread, free=23*2**30).estimate
    assert e.non_pool_device_bytes >= unread.cuda_context_bytes + unread.reservation_bytes(15392)
    assert plan(mapped(nx=510, ny=528, nz=65)).mode == "resident"
    assert plan(mapped(nz=65)).mode == "streamed"
    assert plan(mapped(), top=16000.).estimate.solver_bytes > a.solver_bytes


@pytest.mark.parametrize("sm, platform", [(128, ("89", "13.2.51")), (170, ("120", "13.5")), (70, None)])
def test_unmeasured_compiler_keeps_physical_inventory_and_allowance(sm, platform):
    profile = replace(DEVICE, multiprocessor_count=sm, compile_platform=platform)
    e = plan(mapped(), profile=profile, free=23*2**30).estimate
    assert isinstance(e, ChildWorkspaceEstimate)
    assert e.toolchain_margin > 0
    assert e.non_pool_device_bytes >= profile.cuda_context_bytes + e.toolchain_margin
    assert e.backing_bytes == plan(mapped()).estimate.backing_bytes


@pytest.mark.parametrize("kw", [dict(bldt=1.), dict(mix_full_fields=True), dict(moist_adv_opt=3)])
def test_other_allocation_models_stay_conservative(kw):
    assert not isinstance(plan(mapped(nx=690, ny=620, **kw)).estimate, ChildWorkspaceEstimate)

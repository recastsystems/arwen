"""Host admission and the actual transfer allocation policy, without a device."""

import ctypes
from dataclasses import replace
from datetime import datetime
import gc
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.core import preflight, streaming
from tilestream import autoplan, gather, hoststore
from tilestream.hostroom import host_room

GIB = 1 << 30


@pytest.mark.parametrize("total,available,reserve,budget", [
    (32, 26, 4, 22), (64, 54, 8, 46), (91, 78, 8, 70), (91, 1, 8, 0)])
def test_phase_overlap_and_reserve(total, available, reserve, budget):
    room = host_room(total_bytes=total * GIB, available_bytes=available * GIB)
    assert room.reserve_bytes == reserve * GIB
    assert room.budget_bytes == budget * GIB
    assert room.pin_budget_bytes == min(budget * GIB, int(.47 * total * GIB))
    shared = min(1, budget) * GIB
    peak = budget * GIB - shared
    assert room.refusal(preparation_bytes=peak, forecast_bytes=peak,
                        persistent_bytes=shared) is None
    reason = room.refusal(preparation_bytes=peak + 1, forecast_bytes=peak,
                          persistent_bytes=shared)
    assert "preparation" in reason and f"{available}.00 GiB available" in reason
    assert f"{reserve}.00 GiB is reserved" in reason


def test_measured_host_matches_machine_and_replacement(monkeypatch):
    monkeypatch.setattr(streaming, "_host_total_bytes", lambda: 91 * GIB)
    monkeypatch.setattr(preflight, "host_available_bytes", lambda: 78 * GIB)
    monkeypatch.setenv(hoststore.PINNED_CEILING_ENV, str(31 * GIB))
    card = streaming.planner_machine(vram_bytes=16 * GIB, name="plan")
    assert card.host_budget_bytes == 70 * GIB
    assert card.pinned_budget_bytes == 31 * GIB
    assert replace(card, host_limit_bytes=25 * GIB).host_budget_bytes == 25 * GIB
    assert replace(card, host_limit_bytes=80 * GIB).host_budget_bytes == 70 * GIB
    # This declares a different computer without measuring its availability.
    other = replace(card, host_bytes=32 * GIB)
    assert other.host_room is None
    assert other.host_budget_bytes == int(.47 * 32 * GIB)


def test_producer_reservation_reduces_available_once(monkeypatch):
    from gpuwm.prepared_single_domain_forecast import _stream_reserved_machine

    monkeypatch.setattr(preflight, "host_available_bytes", lambda: 76 * GIB)
    card = autoplan.Machine(16 * GIB, 91 * GIB, host_available_bytes=78 * GIB)
    head = {"decision": {"host": {"producer_host_bytes": 5 * GIB}}}
    reserved = _stream_reserved_machine(card, head)
    assert reserved.host_bytes == 91 * GIB
    assert reserved.host_available_bytes == 71 * GIB
    assert reserved.host_budget_bytes == 63 * GIB
    assert reserved.pinned_budget_bytes == card.pinned_budget_bytes


def test_mapped_build_alone_must_fit_pin_limit():
    machine = autoplan.Machine(16 * GIB, 91 * GIB, host_available_bytes=78 * GIB,
                                pin_ceiling_bytes=32 * GIB)
    child = SimpleNamespace(build_host_bytes=lambda: 31 * GIB)
    fp = SimpleNamespace(released_child=child)
    assert autoplan.check_build_host(fp, 39 * GIB, 70 * GIB, machine) == 31 * GIB
    child.build_host_bytes = lambda: 33 * GIB
    with pytest.raises(autoplan.CannotPlan, match="page-locking budget"):
        autoplan.check_build_host(fp, 37 * GIB, 70 * GIB, machine)


@pytest.fixture
def transfer_runtime(monkeypatch):
    # Real NumPy owner/view lifetimes, with a CPU buffer in place of a lock.
    blocks = {}

    def allocate(size, flags):
        block = ctypes.create_string_buffer(size)
        ptr = ctypes.addressof(block)
        blocks[ptr] = block
        return ptr

    runtime = SimpleNamespace(hostAlloc=allocate, freeHost=blocks.pop)
    cuda = SimpleNamespace(runtime=runtime, alloc_pinned_memory=bytearray)
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(cuda=cuda))
    monkeypatch.setitem(sys.modules, "cupy.cuda", cuda)
    monkeypatch.setenv(hoststore.PINNED_CEILING_ENV, "128")
    monkeypatch.setattr(hoststore, "_PINNED_LEDGER", [0, 0, 0])
    monkeypatch.setattr(hoststore, "_pool_bins", {})
    monkeypatch.setattr(hoststore, "host_memory",
                        lambda: dict(total=91 * GIB, available=78 * GIB))
    monkeypatch.setattr(gather, "_has_pageable_fallback", False)
    return blocks


def test_fit_is_aggregate_including_prefetch_and_cached_pool(transfer_runtime, monkeypatch):
    monkeypatch.setattr(gather, "is_pinned", lambda array: True)
    pooled = gather.pinned_empty((40,), np.uint8)
    held = gather.transfer_empty((16,), np.float32)[1:]
    assert hoststore.pinned_ledger()["total_bytes"] == 128
    del pooled
    gc.collect()
    # The 64-byte bin remains cached. The slice still owns the other block.
    assert hoststore.pinned_ledger()["total_bytes"] == 128
    overflow = gather.transfer_empty((1,), np.uint8)
    assert gather.pageable_fallback(overflow) and not overflow[0]
    assert len(transfer_runtime) == 1
    with pytest.raises(hoststore.HostMemoryExhausted, match="pinned bytes"):
        gather.transfer_empty((1,), np.uint8, require_pinned=True)
    del held
    gc.collect()
    assert not transfer_runtime
    assert hoststore.pinned_ledger()["total_bytes"] == 64


def test_mixed_allocation_still_refuses_physical_or_user_budget(transfer_runtime, monkeypatch):
    assert hoststore.check_allocatable(70 * GIB, allow_pageable=True)
    with pytest.raises(hoststore.BudgetExceeded):
        hoststore.check_allocatable(70 * GIB, budget_bytes=69 * GIB, allow_pageable=True)
    with pytest.raises(hoststore.HostMemoryExhausted, match="reserved"):
        hoststore.check_allocatable(71 * GIB, allow_pageable=True)
    monkeypatch.setattr(hoststore, "host_memory",
                        lambda: dict(total=91 * GIB, available=8 * GIB))
    with pytest.raises(hoststore.HostMemoryExhausted, match="system"):
        gather.transfer_empty((256,), np.uint8)
    assert not transfer_runtime


@pytest.mark.parametrize("fixed_tile", [False, True])
def test_odd_prepared_grid_prices_even_when_the_host_is_short(fixed_tile):
    from gpuwm.config import RunConfig
    from gpuwm.experiment import experiment_from_run_config

    cfg = RunConfig(nx=1201, ny=1003, nz=49, dx=3000., dy=3000.,
                    dt=15., ztop=20000., run_seconds=600., specified=True,
                    moist=True, mp_physics=8, bl_pbl_physics=5,
                    sf_sfclay_physics=5, sf_surface_physics=3, num_soil_layers=9)
    tiling = dict(tile_nx=300, tile_ny=250) if fixed_tile else {}
    exp = replace(experiment_from_run_config(cfg, datetime(2025, 1, 1)),
                  tiles=streaming.StreamingOptions(mode="on", **tiling))
    card = autoplan.Machine(16 * GIB, 32 * GIB, host_available_bytes=30 * GIB)

    def measure(machine):
        env = preflight.streamed_forecast_envelope(exp, machine=machine, source="hrrr")
        assert env is not None
        assert env.host_bytes == env.store_bytes + env.arena_bytes + env.boundary_table_bytes
        assert env.pinned_bytes + env.pageable_bytes == env.host_bytes
        assert env.pinned_bytes <= machine.pinned_budget_bytes
        assert env.pageable_bytes > env.boundary_table_bytes > 0
        assert "pageable" in env.summary()
        phases = preflight.PhaseMemoryEstimate(
            forecast=None, ingest=None, forecast_envelope_bytes=env.peak_vram_bytes,
            ingest_envelope_bytes=None, streamed=env)
        return env.host_bytes, phases.streamed_host_refusal()

    price, reason = measure(card)
    assert card.pinned_budget_bytes < price <= card.host_budget_bytes
    assert reason is None
    # A rejected automatic tile plan must preserve the physical reason for
    # refusal. Falling back to the resident VRAM price would hide it.
    rejected, reason = measure(replace(card, host_available_bytes=9 * GIB))
    assert rejected == price
    assert "9.00 GiB available" in reason and "4.00 GiB is reserved" in reason
    assert "5.00 GiB host budget" in reason


def test_detached_child_does_not_share_a_pin_only_tree_limit():
    card = autoplan.Machine(16 * GIB, 91 * GIB, host_available_bytes=78 * GIB)
    child = streaming.StreamingOptions(mode="on", snapshot_released=True)
    assert streaming._store_machine(card, child).host_budget_bytes == 70 * GIB
    shadow = replace(child, write_mode="shadow")
    assert streaming._store_machine(card, shadow).host_budget_bytes == card.pinned_budget_bytes


def test_large_nssl_child_splits_the_store_beside_the_mapped_build(monkeypatch):
    """The 924 by 840 child used to require about 17.6 GiB of page locks."""
    from gpuwm import downscale_pricing
    from gpuwm.core import regional_speed
    from gpuwm.core.mynn_pbl_scratch import mynn_pricing_memory

    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setattr(regional_speed, "fast_defaults_active", lambda: True)
    # Same NSSL, MYNN and RUC inventory as the large-window planner test.
    cfg = autoplan._config_for_rung(
        924, 840, 49, "full+mynn+noahmp", dx=300., dy=300., dt=1.2,
        mp_physics=18, sf_surface_physics=3, num_soil_layers=9,
        ra_physics=4, ra_lw_physics=-1, ra_sw_physics=-1,
        ra_rrtmg_variant="rte-rrtmgp", bl_mynn_version="wrf_461",
        periodic=False, specified=True, cu_physics=0, time_step_sound=4,
        hybrid_opt=2, terrain_opt=1, map_proj=1, use_theta_m=1, run_seconds=60.)
    assert cfg.bl_pbl_physics == cfg.sf_sfclay_physics == 5
    profile = preflight.DeviceLocalMemoryProfile(
        "fixture", 70, 1536, compile_platform=("120", "13.4.92"))
    target = autoplan.Machine(16_369_909_760, 32 * GIB, device_profile=profile,
                              host_available_bytes=29 * GIB)
    options = streaming.StreamingOptions(mode="auto", store="host")

    def price(machine):
        return downscale_pricing.price_child(
            cfg, options, machine=machine, profile=profile,
            basis=downscale_pricing.MEASURED_BASIS, forcing_intervals=1,
            _search_smaller=False)

    with mynn_pricing_memory(total_bytes=16_611_278_848, free_bytes=target.vram_bytes):
        pricing = price(target)
        assert pricing.mode == "streamed" and pricing.options.snapshot_released
        env = streaming.streamed_envelope(
            cfg, pricing.options, machine=target, decision=pricing.decision,
            resident_estimate=pricing.estimate, forcing_intervals=1)
        assert env.host_reserve_bytes == 4 * GIB
        assert env.host_budget_bytes == target.host_budget_bytes == 25 * GIB
        assert env.arena_bytes < env.build_host_bytes < target.pinned_budget_bytes
        transfers = env.store_bytes + env.build_host_bytes
        assert transfers == pricing.decision.detail["host_claim_bytes"]
        assert env.host_bytes == transfers + env.boundary_table_bytes <= env.host_budget_bytes
        assert env.pinned_bytes == target.pinned_budget_bytes == int(.47 * 32 * GIB)
        spill = transfers - env.pinned_bytes
        assert 0 < spill < env.store_bytes
        assert env.pageable_bytes == spill + env.boundary_table_bytes

        # A total-only target cannot inherit spare RAM from the pricing host.
        declared = replace(target, host_available_bytes=None)
        assert declared.host_budget_bytes == target.pinned_budget_bytes
        with pytest.raises(autoplan.CannotPlan) as refusal:
            price(declared)
        assert refusal.value.resource == "host"
        assert refusal.value.detail["host_need_bytes"] == pytest.approx(transfers, abs=1)


def test_optional_batch_probe_accepts_an_exhausted_pin_budget(monkeypatch):
    """The CUDA capability check must not force a mixed store to pin more."""
    runtime = SimpleNamespace(is_hip=False, driverGetVersion=lambda: 13000, getDevice=lambda: 0)
    monkeypatch.setattr(gather, "_runtime", lambda: runtime)
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(cuda=SimpleNamespace(runtime=runtime)))
    monkeypatch.setattr(gather, "_BATCH_MEMCPY3D", {})
    monkeypatch.setenv("GPUWM_BATCH_MEMCPY", "1")
    monkeypatch.delenv("GPUWM_BACKEND", raising=False)
    monkeypatch.setattr(ctypes, "CDLL", lambda name: SimpleNamespace(
        cuMemcpy3DBatchAsync_v2=SimpleNamespace()))
    requests = []

    def exhausted(shape, dtype, *, require_pinned):
        requests.append(require_pinned)
        raise hoststore.HostMemoryExhausted("no pin allowance remaining")

    monkeypatch.setattr(gather, "pinned_empty", exhausted)
    assert gather._batch_memcpy3d_fn() is None
    assert requests == [True]


def test_phase_and_pin_limits_share_one_availability_sample(monkeypatch):
    from tilestream import host_limit

    monkeypatch.delenv(hoststore.PINNED_CEILING_ENV, raising=False)
    monkeypatch.setattr(host_limit, "_own_bytes", lambda: 0)
    monkeypatch.setattr(host_limit, "half_wall_system", lambda: False)
    monkeypatch.setattr(streaming, "_host_total_bytes", lambda: 64 * GIB)
    monkeypatch.setattr(preflight, "host_available_bytes", lambda: 58 * GIB)
    monkeypatch.setattr(hoststore, "host_memory",
                        lambda: pytest.fail("planning used a second physical memory sample"))
    target = streaming.planner_machine(vram_bytes=16 * GIB, name="test")
    assert target.host_budget_bytes == 50 * GIB
    assert target.pinned_budget_bytes == 40 * GIB
    monkeypatch.setattr(host_limit, "half_wall_system", lambda: True)
    target = streaming.planner_machine(vram_bytes=16 * GIB, name="test")
    assert target.pinned_budget_bytes == int(64 * GIB * .47)

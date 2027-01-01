"""CPU pricing checks for the optional severe planes and their two filters."""
from dataclasses import replace

import pytest

from gpuwm import downscale_pricing as dp
from gpuwm.core import devices_memory, preflight as pf, severe_diagnostics as severe
from gpuwm.core import streaming
from gpuwm.core.mynn_pbl_scratch import mynn_pricing_memory
from gpuwm.experiment import experiment_from_run_config
from tilestream import autoplan

from test_whole_nssl_pricing import _nssl, _price, measured_mode  # noqa: F401

pytestmark = pytest.mark.usefixtures("measured_mode")


def _planes(nx, ny):
    return 17 * 4 * nx * ny


@pytest.mark.parametrize("mp", [8, 18])
def test_severe_planes_are_private_persistent_output_carriers(mp):
    cfg = replace(_nssl(), mp_physics=mp)
    active = replace(cfg, enable_severe_diagnostics=True)
    names = set(severe.PERSISTENT)
    assert len(names) == 17
    assert names == set(severe.HISTORY) | set(severe.FILTER_SLOTS)
    assert not cfg.enable_severe_diagnostics
    old = experiment_from_run_config(cfg, dp.PRICING_EPOCH)
    new = experiment_from_run_config(active, dp.PRICING_EPOCH)
    assert "severe_diagnostics" not in pf.physics_kernel_modules(old)
    assert "severe_diagnostics" in pf.physics_kernel_modules(new)
    assert pf.KERNEL_MAX_LOCAL_SIZE_BYTES["severe_diagnostics"] == 0
    assert not names.intersection(pf.scratch_slot_registry(cfg))
    assert not any(pf.scratch_slot_uses_arena(slot) for slot in names)
    expected = {slot: (cfg.ny, cfg.nx) for slot in names}
    before, after = map(pf.scratch_slot_registry, (cfg, active))
    assert after == before | expected
    carriers = {f"scratch/{k}": v for k, v in expected.items()}
    stored = devices_memory.inventory_shapes(cfg)
    assert not stored.keys() & carriers.keys()
    assert devices_memory.inventory_shapes(active) == stored | carriers
    # The itemized store omits output carriers. Their separate contribution
    # must appear once, including when the measured rung sets a higher floor.
    assert autoplan.itemized_store_bytes(active) == autoplan.itemized_store_bytes(cfg)
    a, b = map(autoplan.footprint_for, (cfg, active))
    size = _planes(cfg.nx, cfg.ny)
    cells = cfg.nx * cfg.ny * cfg.nz
    assert (b.bytes_per_cell - a.bytes_per_cell) * cells == pytest.approx(size, abs=1e-4)
    assert b.store_bytes(cells) - a.store_bytes(cells) == pytest.approx(
        size * autoplan.STORE_SAFETY, abs=1e-4)


def test_severe_calibrated_whole_domain_keeps_its_byte_boundary():
    cfg = _nssl()
    active = replace(cfg, enable_severe_diagnostics=True)
    base, on = _price(cfg), _price(active)
    assert (base.mode, on.mode) == ("resident", "resident")
    size = _planes(cfg.nx, cfg.ny)
    assert base.peak_envelope_bytes == 14_068 * (1 << 20)
    assert on.peak_envelope_bytes - base.peak_envelope_bytes == size
    assert (on.estimate.domains[0].category_bytes("scratch")
            - base.estimate.domains[0].category_bytes("scratch")) == size
    for phase in ("initialization", "ordinary", "radiation", "history", "checkpoint"):
        assert getattr(on.estimate, phase) - getattr(base.estimate, phase) == size
    assert on.estimate.history_snapshot_bytes == 0  # direct to host
    assert _price(active, cap=on.peak_envelope_bytes).mode == "resident"
    assert _price(active, cap=on.peak_envelope_bytes - 1).mode == "streamed"
    assert _price(active, sm=72).mode == "streamed"


def test_severe_whole_guard_does_not_discount_unrelated_allocations():
    cfg = replace(_nssl(), enable_severe_diagnostics=True)
    exp = experiment_from_run_config(cfg, dp.PRICING_EPOCH)
    profile = pf.DeviceLocalMemoryProfile(
        "RTX 5070 Ti", 70, 1536, compile_platform=("120", "13.4.92"))
    with mynn_pricing_memory(total_bytes=16_611_278_848, free_bytes=16_369_909_760):
        base = pf.estimate_experiment(exp, profile=profile)
    assert isinstance(dp._whole_nssl_estimate(cfg, base, profile), dp._WholeNsslEstimate)
    oversized = replace(base, k_tables_bytes=base.k_tables_bytes + (1 << 30))
    assert dp._whole_nssl_estimate(cfg, oversized, profile) is oversized


@pytest.mark.parametrize("store", ["host", "device"])
def test_severe_snapshot_store_and_haloed_buffers(store, monkeypatch):
    monkeypatch.delenv("GPUWM_SHARE_TILE_WORKSPACE", raising=False)
    cfg = _nssl()
    profile = pf.DeviceLocalMemoryProfile(
        "RTX 5070 Ti", 70, 1536, compile_platform=("120", "13.4.92"))
    machine = autoplan.Machine(16_369_909_760, 62 * 2**30, device_profile=profile)

    def price(run):
        options = streaming.StreamingOptions(
            mode="on", store=store, tile_nx=233, tile_ny=315,
            nbuffers=2 if store == "host" else 1)
        plan = dp.price_child(run, options, machine=machine,
                              basis=dp.MEASURED_BASIS, profile=profile)
        assert plan.mode == "streamed", plan.pricing_error
        fp = streaming.radiation_footprint(
            run, plan.options, resident_estimate=plan.estimate, machine=machine)
        return fp.prepared_memory

    with mynn_pricing_memory(total_bytes=16_611_278_848, free_bytes=machine.vram_bytes):
        before = price(cfg)
        after = price(replace(cfg, enable_severe_diagnostics=True))
        size = _planes(cfg.nx, cfg.ny)

        def snapshot(model):
            return model.fixed_terms()["resident_snapshot_bytes"]

        assert snapshot(after) - snapshot(before) == pytest.approx(
            size * dp.SNAPSHOT_RESIDUAL, abs=1)
        delta = after.device_store_bytes() - before.device_store_bytes()
        assert delta == pytest.approx(
            size * autoplan.STORE_SAFETY if store == "device" else 0, abs=1)
        # Test both sides of the threshold for shared step-local scratch.
        for shape in ((265, 347), (340, 452)):
            nx, ny = shape
            cells = nx * ny * cfg.nz
            assert (after.buffer_terms(cells, shape)["resident_bytes"]
                    - before.buffer_terms(cells, shape)["resident_bytes"]) == _planes(nx, ny)
            saved = before.shared_buffer_savings_bytes(cells, 2, shape)
            assert (saved > 0) == (store == "host" and nx == 340)
            assert after.shared_buffer_savings_bytes(cells, 2, shape) == saved
            assert (after.buffers_bytes(cells, 2, shape)
                    - before.buffers_bytes(cells, 2, shape)) == 2 * _planes(nx, ny)

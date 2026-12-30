"""Dry review for selected Shin-Hong / MM5 / Noah offline children."""
from dataclasses import replace

import pytest

from gpuwm import downscale_pricing as dp
from gpuwm.core import arwen_plus, child_memory as cm, preflight as pf, streaming as st
from gpuwm.core import step_scratch
from gpuwm.core.mynn_pbl_scratch import mynn_pricing_memory
from tilestream import autoplan as ap
from tilestream.physics_inventory import _standalone_mynn
from test_child_workspace import DEVICE, FREE, MIB, door, mapped, plan  # noqa: F401
from test_whole_nssl_pricing import measured_mode  # noqa: F401


def suite(**changes):
    return replace(mapped(mp_physics=18, bl_pbl_physics=11,
                          sf_sfclay_physics=1, sf_surface_physics=2,
                          num_soil_layers=4, sf_surface_mosaic=0, mosaic_cat=3),
                   **changes)


@pytest.fixture(autouse=True)
def fast_child(door, monkeypatch):
    monkeypatch.delenv("ARWEN_PLUS", raising=False)
    with arwen_plus.offline_child_scope():
        arwen_plus.settle_child(suite())
        yield


@pytest.mark.parametrize("mosaic", [0, 1])
def test_only_the_selected_backend_gets_its_inventory(mosaic):
    c = suite(sf_surface_mosaic=mosaic)
    p = plan(c)
    e = p.estimate
    assert cm._shin_noah(c)
    assert not _standalone_mynn(c)
    if not arwen_plus._automatic_child(c):
        # A build without this execution path must retain general admission.
        assert not isinstance(e, cm.ChildWorkspaceEstimate)
        assert p.mode == "streamed"
        return
    assert isinstance(e, cm.ChildWorkspaceEstimate)
    assert e.shared_block_bytes == 0
    # 50 scratch values per layer, including both extra levels,
    # for at most 16 blocks of 32 columns on each of the 70 SMs.
    assert e.pbl_workspace_bytes == 4 * 50 * (c.nz + 2) * 16 * 32 * 70
    assert e.column_workspace_bytes == 0
    assert p.peak_envelope_bytes == max(e.initialization, e.ordinary,
        e.radiation, e.history, e.checkpoint) + e.reserve + e.non_pool_device_bytes
    items = e.domains[0].items
    assert not any(i.name.startswith(("mynn_pbl_", "ruc/")) for i in items)
    # Backing includes the old rates. At the coupling high water the
    # entire raw bundle is still live beside its replacement rates.
    mass = cm._up(4 * c.nx * c.ny * c.nz)
    plane = cm._up(4 * c.nx * c.ny)
    def total(prefix):
        return sum(cm._up(i.nbytes) for i in items if i.name.startswith(prefix))
    assert total("shinhong_output/") == 10 * mass + 6 * plane
    assert e.pbl_workspace_bytes <= 5 * c.nx * c.ny * c.nz * 4
    peak = (e.backing_bytes + total("atmosphere/") + mass + plane
            + total("shinhong_output/") - 8 * mass
            + total("pbl_tendencies/") + 2 * mass)
    assert e.ordinary == peak
    assert e.ordinary > e.radiation
    assert plan(c, free=e.peak_envelope_bytes + pf.EXTERNAL_MARGIN_BYTES).mode == "resident"
    assert plan(c, free=e.peak_envelope_bytes + pf.EXTERNAL_MARGIN_BYTES - 1).mode == "streamed"


def test_no_mynn_or_land_aliases_and_mosaic_inventory():
    c = suite()
    e = plan(c).estimate
    m = plan(replace(c, sf_surface_mosaic=1)).estimate
    items = {i.name: i for i in e.domains[0].items}
    aliases, bound = cm._loans(c, items, 0, 4 * c.nx * c.ny * (c.nz + 1))
    assert not bound
    assert not aliases.intersection(step_scratch._AFTER_PHYSICS)
    assert not aliases.intersection({"hail_zero", "pd_scale", "pd_divlow",
                                     "nssl2_fused_temperature", "hail_height"})
    assert set(step_scratch._NSSL_TENDENCIES).issubset(aliases)
    if arwen_plus._automatic_child(c):
        # Mosaic fields are physical allocations on both sides of launch.
        from gpuwm.core.noah_mosaic import mosaic_array_shapes
        from math import prod
        import numpy as np
        arrays = mosaic_array_shapes(c.mosaic_cat, c.ny, c.nx, urban=False)
        added = sum(cm._up(prod(shape) * np.dtype(dtype).itemsize)
                    for shape, dtype in arrays.values())
        assert m.backing_bytes - e.backing_bytes == added
        assert m.initialization - e.initialization == added


@pytest.mark.parametrize("mosaic,diag", [(0, 0), (1, 0), (0, 1), (1, 1)])
def test_two_buffer_ranking_and_diagnostic_reach(mosaic, diag):
    cfg = suite(nx=750, ny=660, sf_surface_mosaic=mosaic,
                nwp_diagnostics=diag, uh_layers=diag)
    p = plan(cfg)
    free = FREE
    if arwen_plus._automatic_child(cfg):
        # The former six-window example can now run whole at this
        # budget. Test both sides of admission and still exercise the
        # same grid, species, transfers and halo one byte below it.
        assert p.mode == "resident"
        threshold = p.peak_envelope_bytes + pf.EXTERNAL_MARGIN_BYTES
        assert plan(cfg, free=threshold).mode == "resident"
        free = threshold - 1
        p = plan(cfg, free=free)
    d = p.decision
    assert d.stream
    # 4 substeps; then the limiter's cell, or the two of the updraft helicity, which cover it.
    assert d.halo == 10 + 6 + (2 if diag else 1)
    if not arwen_plus._automatic_child(cfg):
        assert not isinstance(p.estimate, cm.ChildWorkspaceEstimate)
        return
    assert d.store == "host" and (d.nbuffers == 2 or d.detail["card_home_bytes"] > 0)
    assert d.detail["predicted_ms"] > 0
    machine = ap.Machine(free, 62 * 2**30, device_profile=DEVICE)
    with mynn_pricing_memory(total_bytes=16_611_278_848, free_bytes=free):
        env = st.streamed_envelope(cfg, p.options, machine=machine, decision=d,
                                   resident_estimate=p.estimate)
    assert env.peak_vram_bytes == d.resident_bytes <= d.budget_bytes
    assert env.pinned_bytes <= machine.host_budget_bytes
    # The forcing bank is in the price exactly where the plan keeps the domain's edge data on the card.  Which way it
    # takes follows the size of its windows, so one cell of halo more may turn it (the mosaic without diagnostics).
    terms = dict(env.terms)
    assert (terms["fixed/forcing_bank_bytes"] > 0) == (d.detail["edge_data"] == "domain")
    assert "buffers/shared_saved_bytes" not in terms


@pytest.mark.parametrize("changes", [
    dict(shinhong_scu_mixing=True), dict(kim_tofd=True),
    dict(ua_phys=True), dict(fractional_seaice=1)])
def test_unsupported_shin_scratch_never_gets_resident_credits(changes):
    assert not cm._shin_noah(suite(**changes))


def test_explicit_opt_out_keeps_general_price(monkeypatch):
    monkeypatch.setenv("ARWEN_PLUS", "0")
    assert not isinstance(plan(suite()).estimate, cm.ChildWorkspaceEstimate)


def test_only_restore_pays_private_structural_zeros():
    c = suite()
    machine = ap.Machine(FREE, 62 * 2**30, device_profile=DEVICE)
    with mynn_pricing_memory(total_bytes=16_611_278_848, free_bytes=FREE):
        restored = dp.price_child(c, st.StreamingOptions(mode="auto"), restoring=True,
                                  machine=machine, basis=dp.MEASURED_BASIS, profile=DEVICE,
                                  parent_top_pa=6000., forcing_intervals=1).estimate
    cold = plan(c).estimate
    if not arwen_plus._automatic_child(c):
        assert cold.peak_envelope_bytes == restored.peak_envelope_bytes
        return
    cells = c.nx * c.ny
    zeros = (2 * cm._up(4 * c.nz * (cells + min(c.nx, c.ny)))
             + 5 * cm._up(4 * c.nz * cells))
    assert restored.backing_bytes - cold.backing_bytes == zeros
    assert restored.ordinary - cold.ordinary == zeros
    assert cold.reserve >= 12 * (c.nz + 1) * cells
    assert cold.non_pool_device_bytes >= 693 * MIB
    assert cold.peak_envelope_bytes < FREE - pf.EXTERNAL_MARGIN_BYTES
    small = plan(suite(nx=300, ny=300)).estimate
    assert small.pbl_workspace_bytes > 5 * 300 * 300 * c.nz * 4
    assert small.reserve >= small.pbl_workspace_bytes + 8 * (c.nz + 1) * 300 * 300

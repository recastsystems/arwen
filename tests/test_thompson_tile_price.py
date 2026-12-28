"""Prepared host buffers, independent streams and explicit solver selection."""
from dataclasses import replace

import pytest

from gpuwm.core import preflight as pf, prepared_tile_memory as pt, regional_speed
from test_prepared_tile_memory import experiment

GIB = 1 << 30
WINDOW = (336, 370)
CELLS = 336 * 370 * 49


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    import os
    for name in [k for k in os.environ if k.startswith("GPUWM_") and k != "GPUWM_NO_LOCAL_GPU"]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr("gpuwm.numerics._mode", None)  # a mode an earlier test of this process read
    monkeypatch.setattr(pf, "host_platform", lambda: "linux")
    monkeypatch.setattr(regional_speed, "_mode_now", lambda: "fast")
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: False)


def model(**changes):
    exp = experiment(nx=1200, ny=1000, root_dx_m=3000., store="host")
    cfg = replace(exp.root.run, mp_physics=8, thompson_version="wrf_461",
                  nz=49, specified=True, nested=False, grid_id=1, moist=True,
                  use_theta_m=0, diff_opt=2, km_opt=4, ra_physics=0,
                  ra_lw_physics=4, ra_sw_physics=4, ra_rrtmg_variant="rte-rrtmgp",
                  bl_pbl_physics=5, bl_mynn_version="gsd_41", bldt=0.,
                  sf_surface_physics=3, sf_sfclay_physics=5, num_soil_layers=9,
                  cu_physics=0, shcu_physics=0, nwp_diagnostics=1, icloud=1,
                  h_sca_adv_order=5, h_mom_adv_order=5, v_sca_adv_order=5,
                  v_mom_adv_order=5, moist_adv_opt=1, scalar_adv_opt=1, moist_cq=True,
                  momentum_adv_opt=1, spec_bdy_width=5, spec_zone=1, relax_zone=4)
    dc = replace(exp.root, run=replace(cfg, **changes))
    exp = replace(exp, domains=(dc,))
    profile = pf.DeviceLocalMemoryProfile("target", 70, 1536)
    return pt.PreparedTileMemory(exp, profile, 1, options=exp.tiles,
                                 loader_budget_bytes=15*GIB)


def test_two_independent_paired_radiation_allocations():
    from gpuwm.core.child_memory import _radiation
    m = model()
    row = m.buffer_terms(CELLS, WINDOW)
    raw = m._domain(*WINDOW, tile_buffer=True)
    col = sum(i.nbytes for i in raw.items if i.name.startswith("columns/"))
    cfg = replace(m.cfg, nx=WINDOW[0], ny=WINDOW[1])
    assert row["radiation_named_storage_bytes"] + col == _radiation(cfg, m.experiment.vertical.p_top)
    assert m.fixed_terms()["k_tables_bytes"] == 2 * pf.k_distribution_bytes()
    assert m.buffers_bytes(CELLS, 2, WINDOW) == 2 * m.buffer_bytes(CELLS, WINDOW)
    receipt = m.terms(CELLS, 2, WINDOW)
    assert "fused paired" in receipt["basis"]
    assert receipt["radiation_chunk_columns"] == 50000
    assert receipt["vram_bytes"] == m.vram_bytes(CELLS, 2, WINDOW)


@pytest.mark.parametrize("mode", ["strict", "exact", "off", "chunk", "adjoint",
                                  "chem", "child", "device", "other", "single"])
def test_other_routes_keep_original_inventory(monkeypatch, mode):
    m = model()
    if mode == "strict":
        monkeypatch.setattr(regional_speed, "_mode_now", lambda: "strict")
    elif mode == "exact":
        monkeypatch.setenv("GPUWM_WRF_EXACT", "1")
    elif mode == "off":
        monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "0")
    elif mode == "chunk":
        monkeypatch.setenv("GPUWM_RRTMGP_COLUMN_CHUNK", "2048")
    elif mode == "adjoint":
        monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: True)
    elif mode == "chem":
        m = model(aer_ra_feedback=1)
    elif mode == "child":
        m = replace(m, options=replace(m.options, resident_snapshot_bytes=1024))
    elif mode == "device":
        m = replace(m, options=replace(m.options, store="device"))
    elif mode == "other":
        m = model(mp_physics=10)
    else:
        m = model(ra_lw_physics=0)
    row = m.buffer_terms(CELLS, WINDOW)
    raw = m._domain(*WINDOW, tile_buffer=True)
    assert row["resident_bytes"] == raw.resident_bytes
    assert row["step_transient_bytes"] == raw.transient_bytes
    assert row["radiation_named_storage_bytes"] == m.radiation_storage_bytes(CELLS // 49)
    assert m.fixed_terms()["k_tables_bytes"] == pf.k_distribution_bytes()


def test_land_and_boundary_layer_lease_the_same_block():
    from gpuwm.core import mynn_pbl_scratch as mynn, ruc_memory, transient_block
    m = model()
    row = m.buffer_terms(CELLS, WINDOW)
    table = {i.name: i for i in m._domain(*WINDOW, tile_buffer=True).items}
    width = table[mynn.SLOT_ZERO_FACE].shape[0] // 50
    declared, held = mynn.mynn_pbl_borrowed_bytes(width, 49, bl_mynn_version="gsd_41")
    zeros = mynn.mynn_pbl_shared_zero_saving(width, 49, bl_mynn_version="gsd_41")
    _, words = ruc_memory.sfctmp_scratch_layout(336 * 370, 9)
    land = (4 * words + 511) // 512 * 512 + table["ruc/sfctmp_outputs"].nbytes
    credit = -row["lease_adjustment_bytes"]
    assert 0 < credit <= declared + zeros + land - max(held, land)
    assert declared + zeros + land - credit >= max(held, land)
    assert declared + zeros + land - credit <= max(held, land) + 2 * transient_block.GROW_QUANTUM
    assert m.terms(CELLS, 2, WINDOW)["buffer/lease_adjustment_bytes"] == -credit


def test_fixed_owners_and_advection_only_slots():
    m = model()
    raw = m._domain(*WINDOW, tile_buffer=True)
    slots = {i.name: i for i in raw.items if i.category == "scratch"}
    row = m.buffer_terms(CELLS, WINDOW)
    # Exercise both staggered faces, without assuming the remaining
    # order-sensitive pressure or analysis buffers are reusable.
    expected = ("pd_fxl", "pd_fyl", "pd_fzl", "pd_fzc", "pd_fxc", "pd_fyc",
                "smag_rqv", "smag_rqc", "smag_rqi", "smag_rqr", "smag_rqs", "smag_rqg",
                "mp_th", "mp_pii", "mp_dz8w", "mp_z8w", "mp_thompson_temperature",
                "mp_thompson_frozen_reference_density", "mp_thompson_rain_reference_density",
                "mp_thompson_snow_melt_marker", "mp_thompson_graupel_melt_marker",
                "mp_thompson_snow_velocity_boost")
    assert -row["view_adjustment_bytes"] == sum(slots[key].nbytes for key in expected)
    assert -row["advection_adjustment_bytes"] == sum(
        slots["adv_r" + k].nbytes for k in "uvw")


def test_reuse_only_existing_post_physics_offsets():
    from gpuwm.core import thompson_tile_price as ledger
    m = model()
    row = m.buffer_terms(CELLS, WINDOW)
    slots = {i.name: i for i in m._domain(*WINDOW, tile_buffer=True).items}
    pitch = (4 * 50 * 336 * 370 + 511) // 512 * 512
    run = replace(m.cfg, nx=336, ny=370)
    assert ledger._offset_views(run, slots, 0) == 0
    assert ledger._offset_views(run, slots, slots["acoustic_cqu"].nbytes - 1) == 0
    assert ledger._offset_views(run, slots, pitch) == slots["acoustic_cqu"].nbytes
    assert 0 < -row["block_adjustment_bytes"] <= 10 * pitch
    assert -row["block_adjustment_bytes"] <= ledger._lease(run, slots)[1]
    assert m.buffer_terms(CELLS)["block_adjustment_bytes"] == 0


def test_bound_monotone_and_covers_either_orientation():
    m = model()
    last = 0
    for x, y in [(37, 41), (37, 49), (48, 130), (49, 130), (50, 130),
                 (186, 236), (200, 250), (336, 370), (436, 370)]:
        count = x * y * m.nz
        bound = m.vram_bytes(count, 2)
        assert bound >= max(last, m.vram_bytes(count, 2, (x, y)), m.vram_bytes(count, 2, (y, x)))
        last = bound

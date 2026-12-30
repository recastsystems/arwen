"""The device backing is the offline child's inventory, including at restart."""
import numpy as np
import pytest

from tilestream import spec, rings


@pytest.fixture(autouse=True)
def _switches_are_asked_anew(monkeypatch):
    """The process keeps the numerics mode of the first question: three tests of another file failed after one here."""
    from gpuwm import numerics
    from gpuwm.core import settled
    monkeypatch.setattr(numerics, "_mode", numerics._mode)
    settled.forget()
    yield
    settled.forget()


@pytest.mark.parametrize("nx,ny,px,py,h", [(699,630,1,5,16),(699,630,2,2,16),
                                          (180,148,1,3,16),(177,173,3,2,13)])
def test_balanced_clamped_axes(nx, ny, px, py, h):
    windows = spec.plan_tiles(nx, ny, -(-nx // px), -(-ny // py), h,
                              False, balance_edges=True)
    spec.validate_plan(windows, ny, nx)
    assert len(windows) == px * py
    for w in windows:
        assert w.cnx == spec.balanced_window(nx, px, h)
        assert w.cny == spec.balanced_window(ny, py, h)
        assert w.ci0 == 0 or w.halo_left >= h
        assert w.cj0 == 0 or w.halo_south >= h
        assert w.ci0 + w.cnx == nx or w.halo_right >= h
        assert w.cj0 + w.cny == ny or w.halo_north >= h
    rings.assert_ring_covers_reads(rings.build_ring_plan(windows))
    for variant in spec.VARIANTS:
        shape = spec.full_shape(ny, nx, variant)
        a = np.arange(np.prod(shape)).reshape(shape)
        b = np.empty_like(a)
        for window in windows:
            c = np.empty(window.shape(variant), dtype=a.dtype)
            window.apply_gather(a, c, variant)
            window.apply_scatter(c, b, variant)
        np.testing.assert_array_equal(a, b)


def test_auto_device_price_covers_build_and_execution(monkeypatch):
    from gpuwm import downscale_pricing as dp
    from gpuwm.core import preflight as pf, streaming as st
    from gpuwm.core.mynn_pbl_scratch import mynn_pricing_memory
    from tilestream import autoplan as ap
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    from gpuwm.core import regional_speed
    monkeypatch.setattr(regional_speed, "fast_defaults_active", lambda: True)
    run = ap._config_for_rung(
        699, 630, 49, "full+mynn+noahmp", dx=300., dy=300., dt=1.2,
        mp_physics=18, sf_surface_physics=3, num_soil_layers=9,
        periodic=False, specified=True, cu_physics=0, time_step_sound=4,
        hybrid_opt=2, terrain_opt=1, map_proj=1, use_theta_m=1, run_seconds=60.)
    card = pf.DeviceLocalMemoryProfile("NVIDIA GeForce RTX 5070 Ti", 70, 1536,
                                       compile_platform=("120","13.4.92"))
    machine = ap.Machine(16131424256, 62*ap.GIB, device_profile=card)
    with mynn_pricing_memory(total_bytes=16611278848, free_bytes=machine.vram_bytes):
        p = dp.price_child(run, st.StreamingOptions(mode="auto"), machine=machine,
                           basis="test", profile=card, forcing_intervals=1)
        d = p.decision
        assert d.store == "device" and d.nbuffers == 1 and d.stream
        terms = d.detail["device_terms"]
        assert max(terms["build_bytes"], terms["sweep_bytes"]) == d.resident_bytes
        assert terms["store_bytes"] < p.options.resident_snapshot_bytes
        assert d.resident_bytes <= d.budget_bytes
        assert st.pinned_host_claim_bytes(run, d) == 0
        env = st.streamed_envelope(run, p.options, machine=machine,
                                   decision=d, resident_estimate=p.estimate)
        assert env.peak_vram_bytes == d.resident_bytes
        windows = st.tile_specs(run, d)
        assert (env.window_nx, env.window_ny) == (windows[0].cnx, windows[0].cny)
        assert len(windows) == d.ntiles


@pytest.mark.parametrize("levels", (64, 128, 129, 179, 300, 384))
def test_the_stack_of_a_deep_column_is_in_the_price(monkeypatch, levels):
    """260 x 260 x 178 was planned at 9.06 GiB with 10.9 free and died: the kernels' stack was in no row.  200 x 200 x 300
    out of main memory was planned at 7.07 GiB with 7.7 free and died the same way."""
    from gpuwm import downscale_pricing as dp
    from gpuwm.core import preflight as pf, prepared_tile_memory as pt, regional_speed, streaming as st
    from gpuwm.core.mynn_pbl_scratch import mynn_pricing_memory
    from tilestream import autoplan as ap, device_window
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.delenv("GPUWM_NO_LOCAL_GPU", raising=False)
    monkeypatch.setattr(regional_speed, "fast_defaults_active", lambda: True)
    side = 500 if levels == 64 else 342
    run = ap._config_for_rung(
        side, side, levels, "full+mynn+noahmp", dx=100., dy=100., dt=.5,
        mp_physics=18, sf_surface_physics=3, num_soil_layers=9,
        periodic=False, specified=True, cu_physics=0, time_step_sound=4,
        hybrid_opt=2, terrain_opt=1, map_proj=1, use_theta_m=1, run_seconds=60.)
    card = pf.DeviceLocalMemoryProfile("84 processors", 84, 1536, compile_platform=("120", "13.4.92"))
    machine = ap.Machine(14 * ap.GIB, 128 * ap.GIB, device_profile=card)
    asked, price = [], device_window.price

    def kept(fp, specs):
        terms = price(fp, specs)
        asked.append((fp.prepared_memory, dict(terms)))
        return terms
    monkeypatch.setattr(device_window, "price", kept)
    with mynn_pricing_memory(total_bytes=16 * ap.GIB, free_bytes=machine.vram_bytes):
        dp.price_child(run, st.StreamingOptions(mode="auto"), machine=machine, basis="test", profile=card, forcing_intervals=1)
    assert asked
    for model, terms in asked:
        fixed = model.fixed_terms()
        context, allowance, stack = (fixed[k] for k in ("cuda_context_bytes", "unmodelled_bytes", "local_memory_bytes"))
        assert not model.offline_non_pool_bytes
        assert (stack > 3 * allowance) == (levels > 128)
        # The pool of the run may take what is left of the card beside this row, so the stack must be in it too.
        assert terms["outside_pool_bytes"] == context + max(allowance, stack)
        assert terms["fixed_bytes"] == terms["outside_pool_bytes"] + fixed["k_tables_bytes"] + fixed["physics_tables_bytes"]
        assert terms["sweep_bytes"] == sum(terms[k] for k in ("store_bytes", "ring_bytes", "window_bytes", "fixed_bytes"))
    # The same row where the fields lie in main memory, in the sum and by name.
    window = (levels * 200 * 200, 2, (200, 200))
    whole, named = model.vram_bytes(*window), model.terms(*window)
    monkeypatch.setattr(pt.PreparedTileMemory, "snapshot_local_bytes", 0)
    assert whole - model.vram_bytes(*window) == max(0, stack - allowance)
    assert named.get("fixed/local_memory_bytes", 0) == max(0, stack - allowance)


@pytest.mark.parametrize("scheme,levels,beyond", (
    (18, 64, False), (18, 128, False), (8, 49, False), (8, 100, True), (8, 128, True), (6, 100, True)))
def test_a_large_stack_is_in_the_price_at_any_depth(monkeypatch, scheme, levels, beyond):
    """260 x 260 x 128 with Thompson was planned at 2.39 GiB with 3.1 free and died: only deeper columns had the row."""
    from datetime import datetime
    from gpuwm.core import preflight as pf, prepared_tile_memory as pt
    from gpuwm.experiment import experiment_from_run_config
    from tilestream import autoplan as ap
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    run = ap._config_for_rung(
        342, 342, levels, "full+mynn+noahmp", dx=100., dy=100., dt=.5,
        mp_physics=scheme, sf_surface_physics=3, num_soil_layers=9,
        periodic=False, specified=True, cu_physics=0, time_step_sound=4,
        hybrid_opt=2, terrain_opt=1, map_proj=1, use_theta_m=1, run_seconds=60.)
    card = pf.DeviceLocalMemoryProfile("84 processors", 84, 1536, compile_platform=("120", "13.4.92"))
    model = pt.PreparedTileMemory(experiment_from_run_config(run, datetime(2026, 1, 1)), card)
    fixed = model.fixed_terms()
    beside = fixed["local_memory_bytes"] - fixed["unmodelled_bytes"]
    assert (beside > 0) == beyond and model.snapshot_local_bytes == max(0, beside)


@pytest.mark.parametrize("gib,store", ((8.4, "device"), (6.2, "host")))
def test_a_deep_nest_with_a_boundary_layer_keeps_its_windows_on_the_card(monkeypatch, gib, store):
    """Above 128 levels a nest with MYNN has had card windows from the start; the search for host windows must not take them."""
    from gpuwm import downscale_pricing as dp
    from gpuwm.core import arwen_plus, preflight as pf, regional_speed, streaming as st
    from gpuwm.core.mynn_pbl_scratch import mynn_pricing_memory
    from tilestream import autoplan as ap
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.delenv("GPUWM_NO_LOCAL_GPU", raising=False)
    monkeypatch.setattr(regional_speed, "fast_defaults_active", lambda: True)
    run = ap._config_for_rung(
        200, 200, 129, "full+mynn+noahmp", dx=200., dy=200., dt=1., mp_physics=18, sf_surface_physics=3,
        num_soil_layers=9, periodic=False, specified=True, cu_physics=0, time_step_sound=4, hybrid_opt=2,
        terrain_opt=1, map_proj=1, use_theta_m=1, run_seconds=60.)
    card = pf.DeviceLocalMemoryProfile("84 processors", 84, 1536, compile_platform=("120", "13.4.92"))
    machine = ap.Machine(int(gib * ap.GIB), 128 * ap.GIB, device_profile=card)
    with arwen_plus.offline_child_scope(), mynn_pricing_memory(total_bytes=16 * ap.GIB, free_bytes=machine.vram_bytes):
        found = dp.price_child(run, st.StreamingOptions(mode="auto"), machine=machine, basis="test", profile=card,
                               forcing_intervals=1).decision
    assert (found.stream, found.store) == (True, store) and found.detail["balanced_window"]


@pytest.mark.parametrize("levels,variant,held", ((107, "rrtmg_legacy", False), (108, "rrtmg_legacy", True),
                                                 (300, "rrtmg_legacy", True), (300, "rte-rrtmgp", False)))
def test_a_deep_window_holds_a_legacy_radiation_call(monkeypatch, levels, variant, held):
    """Above 107 levels the ordinary RRTMG solver runs, and a window's price had no room for its call."""
    from datetime import datetime
    from gpuwm.core import preflight as pf, prepared_tile_memory as pt
    from gpuwm.core.rrtmg_legacy import legacy_least_call_bytes
    from gpuwm.experiment import experiment_from_run_config
    from tilestream import autoplan as ap
    run = ap._config_for_rung(
        200, 200, levels, "full+mynn+noahmp", dx=100., dy=100., dt=.5, mp_physics=8, periodic=False, specified=True,
        cu_physics=0, hybrid_opt=2, terrain_opt=1, map_proj=1, ra_lw_physics=4, ra_sw_physics=4,
        ra_rrtmg_variant=variant, run_seconds=60.)
    card = pf.DeviceLocalMemoryProfile("84 processors", 84, 1536, compile_platform=("120", "13.4.92"))
    model = pt.PreparedTileMemory(experiment_from_run_config(run, datetime(2026, 1, 1)), card)
    monkeypatch.setattr(pt.PreparedTileMemory, "snapshot_road", True)
    terms = model.buffer_terms(110 * 100 * levels, (110, 100))
    call = model.least_radiation_call_bytes(110 * 100)
    assert (call > 0) == held == ("radiation_call_bytes" in terms)
    if held:
        assert call == legacy_least_call_bytes(ncol=11000, nz=levels, p_top=model.experiment.vertical.p_top,
                                               resident_threads=card.resident_thread_capacity, fast=None)
        assert terms["step_transient_bytes"] + terms["column_workspace_bytes"] + terms["radiation_call_bytes"] == call


@pytest.mark.gpu
def test_one_device_buffer_preserves_the_host_carriers_and_restart():
    import hashlib
    import cupy as cp
    from gpuwm.core import streaming as st
    from gpuwm.io import restart
    from tilestream import autoplan, harness

    cfg = autoplan._config_for_rung(
        180, 148, 49, "full+mynn+noahmp", dx=300., dy=300., dt=1.2,
        mp_physics=18, sf_surface_physics=3, num_soil_layers=9,
        periodic=False, open_x=True, open_y=True, cu_physics=0, time_step_sound=4,
        hybrid_opt=2, terrain_opt=1, use_theta_m=1, ra_lw_physics=0, ra_sw_physics=0)

    def integrate(store):
        state, _ = harness.make_physics_state(
            cfg, 1, geography=harness.neutral_geography(cfg),
            poison="constant", lsm_cold_start=False)
        st.prime_lazy_carriers(state, cfg)
        phase = cp.arange(state.p.size, dtype=cp.float32).reshape(state.p.shape)
        state.thp += cp.float32(0.01) * cp.sin(phase / cp.float32(100))
        state.qv += cp.float32(1e-6) * cp.sin(phase / cp.float32(100))
        device = store == "device"
        d = st.StreamingDecision(
            True, "test", cfg.nx if device else 90, 50 if device else 74,
            1 if device else 2, 16, store, "ring",
            detail=dict(compact_device=True, balanced_window=(180, 71)) if device else {})
        run = st.make_stepper(state, cfg, decision=d,
                              build=st.standalone_domain_builder(grid_id=cfg.grid_id))
        try:
            if device:
                assert state.physics.nssl2_binding is None
                assert run.store["state/thp"].data.ptr == state.thp.data.ptr
                assert state.thp0 is not None
            for j in range(3):
                run(state, cfg, refl_10cm_due=(j == 2))
                run.tiled_run.drain()
            st.refresh_streamed_state(run, state)
            assert bool(cp.isfinite(state.thp).all())
            return ({k: hashlib.sha256(cp.asnumpy(a)).digest()
                     for k, a in run.store.items() if a is not None},
                    sorted(restart.state_manifest(state)), sorted(restart._scratch_manifest(state)))
        finally:
            run.tiled_run.close()

    assert integrate("host") == integrate("device")

"""The device backing is the offline child's inventory, including at restart."""
import numpy as np
import pytest

from tilestream import spec, rings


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

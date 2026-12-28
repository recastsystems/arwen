"""Actual dycore, acoustic-window, CFL and graph transport differentials."""
from dataclasses import replace

import numpy as np
import pytest
from types import SimpleNamespace as NS

cp = pytest.importorskip("cupy")


@pytest.mark.parametrize("graphs", [False, "require"])
@pytest.mark.parametrize("varying", [False, True])
@pytest.mark.parametrize("recording", [False, True])
def test_live_step_and_domain_cfl_match_resident_across_tiles(graphs, varying, recording):
    from gpuwm.core import dycore
    from tilestream import driver, gather, harness, physics_inventory

    cfg = harness.make_config(96, 80, 12, dt=1., dx=1000., dy=1000., grid_id=21)
    tiled_cfg = replace(cfg, grid_id=22)
    resident = harness.make_state(cfg)
    initial = harness.make_state(tiled_cfg)
    # Localized feature away from the last tile; its CFL cannot be represented
    # by reading that last tile's three RK stages.
    for state in (resident, initial):
        state.w[2:8, 25:35, 25:35] = 30.
    store = {k: gather.pinned_copy(v) for k, v in gather.inventory(initial).items()}
    run = driver.TiledRun(
        store, tiled_cfg, 24, 20, 22, 2,
        scalars=physics_inventory.carrier_scalars(initial), use_graph=graphs)
    dycore.reset_wrf_cfl_recording()
    if recording:
        dycore.enable_wrf_cfl_recording()
    try:
        sequence = ((1., 4), (2., 6), (3., 8)) if varying else ((1., 4),) * 3
        for index, (dt, sounds) in enumerate(sequence):
            live = replace(cfg, dt=dt, time_step_sound=sounds)
            dycore.step(resident, live)
            run.sweep(1, live_config=replace(live, grid_id=22))
            run.drain()
            for name, value in gather.inventory(resident).items():
                np.testing.assert_array_equal(cp.asnumpy(value), store[name], err_msg=name)
            if recording:
                assert dycore.take_wrf_cfl(22) == dycore.take_wrf_cfl(21)
                # One row per domain step, all three stages, no duplicated halos.
                assert dycore._WRF_CFL_CALLS[22] == 3 * (index + 1)
                left = cp.asnumpy(dycore._WRF_CFL_STAT[21][index])
                right = cp.asnumpy(dycore._WRF_CFL_STAT[22][index])
                np.testing.assert_array_equal(left, right)
                assert int(right[2]) == 3 * (cfg.nz - 1) * cfg.ny * cfg.nx
            assert all(tile.elapsed_seconds == resident.elapsed_seconds for tile in run.tiles)
        assert run.cfg.dt == sequence[-1][0]
        assert run.tile_cfg.time_step_sound == sequence[-1][1]
        if graphs:
            assert run.graph_steppers is not None
            assert all(g.captures == 3 for g in run.graph_steppers)
    finally:
        dycore.reset_wrf_cfl_recording()


def test_cancelled_fold_is_not_a_step_and_halo_values_are_excluded():
    from gpuwm.core import dycore
    from tilestream import harness
    cfg = harness.make_config(8, 4, 4, dt=1., dx=1., dy=1., grid_id=29)
    state = NS(mup=cp.zeros((4, 8), dtype=cp.float32),
               mub2d=cp.ones((4, 8), dtype=cp.float32),
               c1f=cp.ones(5, dtype=cp.float32), c2f=cp.zeros(5, dtype=cp.float32),
               rdnw=cp.ones(4, dtype=cp.float32),
               u=cp.full((4, 4, 9), 2., dtype=cp.float32),
               v=cp.full((4, 5, 8), 3., dtype=cp.float32),
               msfu=cp.ones((4, 9), dtype=cp.float32),
               msfv=cp.ones((5, 8), dtype=cp.float32))
    window = NS(i0=2, i1=6, ci0=0, j0=1, j1=3, cj0=0)
    ww = cp.full((5, 4, 8), 99., dtype=cp.float32)
    dycore.reset_wrf_cfl_recording()
    dycore.enable_wrf_cfl_recording()
    try:
        dycore.begin_wrf_cfl_domain_step(cfg)
        dycore.set_wrf_cfl_tile_window(cfg.grid_id, window)
        dycore.record_wrf_vertical_cfl(state, cfg, ww)
        dycore.finish_wrf_cfl_tile(cfg.grid_id)
        dycore.finish_wrf_cfl_domain_step(cfg.grid_id, commit=False)
        assert dycore.take_wrf_cfl(cfg.grid_id) == (0., 0.)
        ww[1:4, 1:3, 2:6] = .25
        dycore.begin_wrf_cfl_domain_step(cfg)
        dycore.set_wrf_cfl_tile_window(cfg.grid_id, window)
        for _ in range(3):
            dycore.record_wrf_vertical_cfl(state, cfg, ww)
        dycore.finish_wrf_cfl_tile(cfg.grid_id)
        dycore.finish_wrf_cfl_domain_step(cfg.grid_id)
        assert dycore.take_wrf_cfl(cfg.grid_id) == (.25, 3.)
        words = cp.asnumpy(dycore._WRF_CFL_STAT[cfg.grid_id][0])
        assert int(words[2]) == 3 * 3 * 8
        assert int(words[4:].sum()) == 3 * 3 * 8
    finally:
        dycore.reset_wrf_cfl_recording()


def test_graph_cadence_uses_the_actual_domain_epoch():
    from tilestream import harness
    from tilestream.graphcap import cadence_key
    cfg = harness.make_config(16, 16, 8, dt=3., ra_lw_physics=1,
                              ra_sw_physics=1, cu_physics=1)
    driver = NS(radt_minutes=1., cudt_minutes=1., stepbl=20,
                surface_enabled=False, radiation_due_override=None,
                cumulus_due_override=None)
    key = cadence_key(NS(physics=driver, elapsed_seconds=12.,
                         domain_start_offset=12.), cfg)
    assert key[1] is True and key[2] is True and key[4] is True


@pytest.mark.parametrize("graphs", [False, True])
def test_a_domain_that_must_renew_its_radiation_does_so_in_tiles(graphs):
    """A WRF restart on the adaptive clock marks radiation older than its last
    due call for one renewal at the first step.  Tiles never heard of it and
    stepped on with the old fluxes; under a captured step the renewal would
    also have run again on every later step."""
    from gpuwm.config import RunConfig, validate_run_config
    from tilestream import driver, gather, harness, physics_inventory

    cfg = validate_run_config(RunConfig(
        nx=48, ny=40, nz=24, dx=12000., dy=12000., ztop=18000., dt=20., time_step_sound=4,
        run_seconds=0., moist=True, mp_physics=6, bl_pbl_physics=1, sf_sfclay_physics=1,
        sf_surface_physics=2, ra_lw_physics=1, ra_sw_physics=1, radt=10.))
    state, physics = physics_inventory.default_builder(cfg)
    harness.run_steps(state, cfg, 2)
    assert physics.call_counts["radiation"] == 1
    # The fluxes a restart file brings, not the ones a call here would make.
    physics.fields["glw"][...] *= cp.float32(.5)
    physics.fields["swdown"][...] *= cp.float32(.5)
    physics.carriers_need_producer_refresh = True
    store = {key: gather.pinned_copy(value)
             for key, value in physics_inventory.carrier_inventory(state).items()}
    old = store["fields/glw"].copy()
    kwargs = driver.physics_run_kwargs(cfg, state)
    assert kwargs["scalars"]["carriers_need_producer_refresh"] is True

    harness.run_steps(state, cfg, 3)
    assert physics.call_counts["radiation"] == 2, "one renewal, then the cadence"
    whole = {key: cp.asnumpy(value)
             for key, value in physics_inventory.carrier_inventory(state).items()}
    assert not np.array_equal(whole["fields/glw"], old)

    report = {}
    driver.run_tiled(store, cfg, 16, 20, halo=harness.halo_radius(cfg), nsteps=3, nbuffers=2,
                     use_graph=graphs, report=report, **kwargs)
    cp.cuda.runtime.deviceSynchronize()
    wrong = [key for key in whole if not np.array_equal(whole[key], store[key])]
    assert not wrong, wrong

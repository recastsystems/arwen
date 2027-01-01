"""Twenty-row moist RK relaxation on a whole domain, after a stop and in tiles.

The ordinary tiled boundary tests use dry theta. The joined moist stage used
to fall back above seven rows, so two equal forecasts alone would pass even
if neither one launched the overlapping strips.
"""
import pytest

from conftest import requires_gpu

pytestmark = [pytest.mark.gpu, requires_gpu]

_STEPS = 4
_WIDTH = 20


def _forcing(cfg):
    """Two different coupled parent snapshots, including vertical velocity."""
    from gpuwm.ingest import lateral_bc
    from tilestream import test_join as join

    snapshots = []
    for seed in (join.SEED + 1, join.SEED + 2):
        state, _ = join.build_domain(cfg, seed=seed, warmup=0)
        fields = dict(lateral_bc.domain_boundary_snapshot(state))
        mass = state.c1f[:, None, None] * state.total_mu()[None] + state.c2f[:, None, None]
        fields["w"] = lateral_bc._host(mass * state.w / state.msft[None])
        snapshots.append(fields)
    return lateral_bc.build_lateral_boundaries(
        snapshots, [0.0, 3600.0], spec_bdy_width=cfg.spec_bdy_width,
        spec_zone=cfg.spec_zone, relax_zone=cfg.relax_zone)


def _start(cfg, forcing):
    from gpuwm.core import streaming
    from gpuwm.ingest.lateral_bc import bind_lateral_boundary_clock
    from tilestream import test_join as join

    state, _ = join.build_domain(cfg, boundaries=forcing, warmup=0)
    streaming.prime_lazy_carriers(state, cfg)
    clock = join.bound_lbc_clock(cfg, nsteps=_STEPS, lbc_interval_seconds=3600.0)
    bind_lateral_boundary_clock(state, clock)
    return state, clock


def _integrate(cfg, forcing, *, stop=None, tiles=False):
    import cupy as cp
    from gpuwm.core import dycore, streaming
    from gpuwm.io import restart
    from gpuwm.offline_child_resume import checkpoint_step, seek_child_clock
    from tilestream import test_join as join

    state, clock = _start(cfg, forcing)
    if stop is not None:
        join._drive(dycore.step, state, cfg, clock, _STEPS // 2)
        path = restart.write_restart(stop, state, cfg)
        del state, clock
        state, clock = _start(cfg, forcing)
        restored = restart.restore_restart(path, state, cfg, keep_ring_totals=True)
        count = checkpoint_step(restored.elapsed_seconds, cfg.dt)
        assert count == _STEPS // 2
        seek_child_clock(clock, count)

    step = dycore.step
    if tiles:
        options = streaming.StreamingOptions(mode="on", tile_nx=80, tile_ny=64, nbuffers=2,
                                             store="host", max_redundancy=False)
        step = streaming.make_stepper(state, cfg, options,
                                      build=streaming.standalone_domain_builder(grid_id=cfg.grid_id))
        assert streaming.is_streaming(step)
        assert len(step.tiled_run.specs) > len(step.tiled_run.tiles) == 2
    try:
        join._drive(step, state, cfg, clock, _STEPS - clock.step_count)
        cp.cuda.runtime.deviceSynchronize()
        assert clock.elapsed_seconds == _STEPS * cfg.dt
        arrays = step.read_store() if tiles else streaming.streamed_store_inventory()(state)
        return {name: join._as_numpy(value).copy() for name, value in arrays.items()}
    finally:
        if tiles:
            step.tiled_run.close()


@pytest.mark.parametrize("spacing,dt,mp", [(3000.0, 3.0, 10), (300.0, 0.5, 18)], ids=["regional", "child"])
def test_joined_moist_strips_match_the_ordinary_steps_after_restart_and_in_tiles(
        spacing, dt, mp, tmp_path, monkeypatch):
    import cupy as cp
    from gpuwm import numerics
    from gpuwm.core import dycore, rk_stage_fused
    from tilestream import test_join as join

    if cp.cuda.Device().compute_capability != "120" or dycore.WRF_EXACT:
        pytest.skip("the joined moist stage requires sm_120 and fast numerics")
    monkeypatch.setattr(numerics, "_mode", "fast")
    for key, value in {"GPUWM_FAST_DEFAULTS": "1", "GPUWM_NUMERICS": "fast", "ARWEN_PLUS": "1",
                       "GPUWM_RK3_GRAPH": "0", "GPUWM_DYCORE_FAST_SLOW": "1"}.items():
        monkeypatch.setenv(key, value)
    cfg = join.join_cfg(nx=150, ny=120, nz=49, rung="+YSU PBL", dx=spacing, dy=spacing, dt=dt,
                        run_seconds=_STEPS * dt, mp_physics=mp, use_theta_m=1, diff_opt=1,
                        spec_bdy_width=_WIDTH + 1, relax_zone=_WIDTH, relax_w=True,
                        relax_timescale_s=150.0, h_mom_adv_order=5, h_sca_adv_order=5,
                        v_mom_adv_order=5, v_sca_adv_order=5)

    launches = []
    tail = rk_stage_fused._tail

    def checked_tail(state, config, stage, strip):
        def checked_strip(grid, block, args):
            _, selected, threads = strip.choose(grid, block, args)
            # Four groups of eight overlapping rows per edge. The fallback
            # walker has a one-dimensional grid and a 128-thread block.
            assert len(selected) == 3 and selected[1] == 16 and threads == (256,)
            launches.append((stage, int(args[-1])))
            strip(grid, block, args)
        tail(state, config, stage, checked_strip)

    monkeypatch.setattr(rk_stage_fused, "_tail", checked_tail)
    monkeypatch.setenv("GPUWM_RK_STAGE_FUSED", "off")
    forcing = _forcing(cfg)
    expected = _integrate(cfg, forcing)
    assert not launches
    monkeypatch.setenv("GPUWM_RK_STAGE_FUSED", "wide")
    for arm in ("whole", "restart", "tiles"):
        launches.clear()
        result = _integrate(cfg, forcing, tiles=arm == "tiles",
                            stop=tmp_path / "half.npz" if arm == "restart" else None)
        masks = {mask for _, mask in launches}
        if arm == "tiles":
            assert len(masks - {15}) >= 2, "no joined strips at tile seams"
        else:
            assert masks == {15} and len(launches) == _STEPS * 3 * 5
        comparison = join.compare(expected, result)
        assert not comparison["nonfinite"] and comparison["bitexact"], (arm, comparison)

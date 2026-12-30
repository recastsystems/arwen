"""A nudged domain in tiles against the same domain whole: the same words, over three analyses."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from tilestream import test_same_words as words

pytestmark = pytest.mark.gpu

STEPS = 8
SEED = 700


def _controls(**given):
    from gpuwm.spectral_nudging.config import NudgingConfig

    return NudgingConfig(**{**dict(enabled=True, mode="grid", convention="wrf", guv=3e-4, gt=3e-4, gq=1e-4,
                                   boundary_cells=5), **given})


def _raw(state):
    """What the preparation writes of one analysis time."""
    return {name: words._numpy(value) for name, value in dict(
        u=state.u, v=state.v, thp=state.thp, thb=state.thb, pressure=state.p, php=state.php, phb=state.phb,
        qv=state.qv).items()}


def _prepared(state, cfg, controls, frames, offsets, streamed=None):
    """:class:`PreparedNudging` on analyses in memory."""
    from gpuwm.spectral_nudging import prepared
    from gpuwm.spectral_nudging.forecast import attach

    class InMemory(prepared.PreparedNudging):
        def __init__(self):
            self.state, self.cfg, self.controls, self.offsets = state, cfg, controls, offsets
            self.loads, self.refresh_seconds, self.frame_digests, self.streamed = 0, 0., {}, streamed
            if streamed is not None:
                from tilestream.nudging_windows import attach_windows
                attach_windows(self, streamed)
                return
            interval = self.analysis_interval(float(state.elapsed_seconds))
            self.active_interval = interval.start_seconds, interval.end_seconds
            self.plan = attach(state, cfg, controls, self.endpoints(interval), interval_start=interval.start_seconds,
                               interval_end=interval.end_seconds)

        def host_frame(self, index):
            return {name: value.copy() for name, value in frames[index].items()}

    return InMemory()


LONG = dict(mode="spectral", cutoff_x=5, cutoff_y=4)

CASES = {
    "every step": (words.NOAH, dict()),
    "moist theta, MYNN": (dict(words.NOAH, use_theta_m=1, sf_sfclay_physics=5, bl_pbl_physics=5), dict(gph=3e-4)),
    "held for four steps": (words.NOAH, dict(fgdt=1.0)),
    "cleared after a call": (words.NOAH, dict(fgdt=1.0, fgdtzero=1)),
    "above the boundary layer, by levels": (
        words.NOAH, dict(if_no_pbl_nudging_uv=0, if_zfac_uv=1, k_zfac_uv=6, if_zfac_t=1, k_zfac_t=9)),
    "an end with a ramp": (words.NOAH, dict(gfdda_end_h=60.0 / 3600.0, if_ramping=1, dtramp_min=0.5)),
    "long waves": (words.NOAH, dict(LONG, convention="regional", minimum_height_m=500.0, ramp_depth_m=1000.0)),
    "long waves as WRF takes them, held for four steps": (words.NOAH, dict(LONG, gph=3e-4, fgdt=1.0, fgdtzero=1)),
    "long waves, moist theta, MYNN": (
        dict(words.NOAH, use_theta_m=1, sf_sfclay_physics=5, bl_pbl_physics=5), dict(LONG, gph=3e-4)),
    "long waves up to an end": (words.NOAH, dict(LONG, gfdda_end_h=60.0 / 3600.0)),
    "long waves, Grell with cloud averages": (
        words.CASES["Grell-Freitas, cloud averages"][0], dict(LONG)),
    "long waves beside the shadows of clouds": (dict(words.NOAH, cloud_shadow_3d=1), dict(LONG)),
    "long waves beside flashes": (dict(words.NOAH, lightning_option=1, do_radar_ref=1, iccg_method=2, lightning_dt=30.0,
                                       lightning_start_seconds=30.0), dict(LONG)),
}


@pytest.mark.parametrize("cut", ["tiles", "cards", "tiles over cards"])
@pytest.mark.parametrize("case", CASES)
def test_nudging_gives_the_words_of_the_whole_domain(case, cut, monkeypatch):
    import cupy as cp

    from gpuwm.core import streaming
    from gpuwm.core.dycore import step
    from gpuwm.ingest.lateral_bc import (
        attach_lateral_boundaries, bind_lateral_boundary_clock, build_state_lateral_boundaries)
    from gpuwm.spectral_nudging.prepared import allocate_held_tendencies
    from tilestream import test_join as join

    options, given = CASES[case]
    if cut != "tiles" and "lightning_option" in options or cut == "tiles over cards" and "cloud_shadow_3d" in options:
        pytest.skip("its value over the whole domain is put together on one card")
    words._switches(monkeypatch, {})
    cfg = join.join_cfg(**{"nx": words.NX, "ny": words.NY, **options})
    controls = _controls(**given)
    interval = STEPS / 2 * cfg.dt
    offsets = [k * interval for k in range(3)]
    ends = [words._build(cfg, None, None, seed=join.SEED + k) for k in range(3)]
    edges = build_state_lateral_boundaries(ends, offsets, spec_bdy_width=cfg.spec_bdy_width, spec_zone=cfg.spec_zone,
                                           relax_zone=cfg.relax_zone)
    frames = [_raw(state) for state in ends]
    # Analyses that no part of the domain shares with another.
    rng = np.random.default_rng(SEED)
    for frame in frames:
        frame["u"] += rng.normal(0.0, 5.0, frame["u"].shape).astype(np.float32)
        frame["thp"] += rng.normal(0.0, 3.0, frame["thp"].shape).astype(np.float32)
    del ends

    def domain():
        cp.get_default_memory_pool().free_all_blocks()
        state = words._build(cfg, None, None, seed=join.SEED)
        attach_lateral_boundaries(state, edges)
        clock = join.bound_lbc_clock(cfg, nsteps=STEPS, lbc_interval_seconds=interval)
        bind_lateral_boundary_clock(state, clock)
        allocate_held_tendencies(state, cfg, controls)
        return state, clock

    def carriers(source):
        return {name: words._numpy(value) for name, value in source.items()}

    whole, clock = domain()
    streaming.prime_lazy_carriers(whole, cfg)
    plain = None
    for nudged in (False, True):
        if nudged:
            whole, clock = domain()
            streaming.prime_lazy_carriers(whole, cfg)
            owner = _prepared(whole, cfg, controls, frames, offsets)

            def nudged_step(state, live, **given):
                owner.replace(SimpleNamespace(start_seconds=float(state.elapsed_seconds)))
                return step(state, live, **given)
        join._drive(nudged_step if nudged else step, whole, cfg, clock, STEPS)
        want = carriers(streaming.streamed_store_inventory()(whole))
        plain = want if plain is None else plain
        whole = None
    owner.plan.check_at_seam()
    assert owner.loads == (0 if controls.gfdda_end_h else 1)
    del owner
    assert {"state/u", "state/thp"} <= set(words.differing(plain, want)), "the analyses moved nothing"

    state, clock = domain()
    if cut == "cards":
        cut_up, store = words._in_halves(state, cfg, edges, clock)
        run = cut_up.tiled_run
    elif cut == "tiles over cards":
        cut_up = words._over_streaming_cards(state, cfg)
        run, store = cut_up._run, cut_up.store
    else:
        cut_up = streaming.make_stepper(state, cfg, streaming.StreamingOptions(
            mode="on", tile_nx=words.TILE[0], tile_ny=words.TILE[1], nbuffers=2, halo=None, store="host"),
            build=streaming.standalone_domain_builder(grid_id=cfg.grid_id))
        run, store = cut_up._run, cut_up.store
        assert len(run.specs) > len(run.tiles)
        behind = words._work_ahead_of_every_step(monkeypatch, lambda: run)
    owner = _prepared(state, cfg, controls, frames, offsets, streamed=cut_up)
    try:
        join._drive(cut_up, state, cfg, clock, STEPS)
        run.drain()
        assert cut != "tiles" or len(behind) == 2, "no work stood ahead of the steps"
        assert owner.receipt()["operator_steps"] == STEPS
        assert words.differing(want, carriers(store)) == []
        owner.detach()
    finally:
        run.close()

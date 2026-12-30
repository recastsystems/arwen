"""Radar latent heating of a domain in tiles, against the same domain whole.

A window that read another window's part of the slot, a clock that moved on once a window, or a slot built from too few
rows around it change the words.  Beside spectral nudging and beside flashes a step goes over the windows twice, and the
clock must still move on once.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tilestream import test_same_words as words

pytestmark = pytest.mark.gpu

STEPS = 8
MOIST = dict(words.NOAH, use_theta_m=1, sf_sfclay_physics=5, bl_pbl_physics=5)
FLASHES = dict(lightning_option=1, do_radar_ref=1, iccg_method=2)
WINDOWS, INPUT = "reflectivity windows", "the slots of a WRF input"
#: name: (settings, where the heating comes from, whether spectral nudging stands beside it, keys of [radar_heating])
CASES = {
    "reflectivity windows": (words.NOAH, WINDOWS, False, {}),
    "reflectivity windows, moist theta, clear air left cold": (
        MOIST, WINDOWS, False, dict(strict_suppression=True, pbl_extension=True)),
    "reflectivity windows beside spectral nudging": (MOIST, WINDOWS, True, {}),
    "the slots of a WRF input": (words.NOAH, INPUT, False, {}),
    "the slots of a WRF input beside flashes": (dict(MOIST, **FLASHES), INPUT, False, {}),
    "the slots of a WRF input beside spectral nudging": (words.NOAH, INPUT, True, {}),
}


def _reflectivity(cfg, window):
    """A storm that moves east with clear air around it; elsewhere no radar sees anything."""
    rng = np.random.default_rng(700 + window)
    field = np.full((cfg.nz, cfg.ny, cfg.nx), -99999.0, np.float32)
    field[:, 6:cfg.ny - 5, 5:cfg.nx - 9] = -99.0
    west = 20 + 12 * window
    field[:cfg.nz // 2, 22:58, west:west + 34] = rng.uniform(5.0, 55.0, (cfg.nz // 2, 36, 34))
    return field


def _hook(source, cfg, keys):
    if source == INPUT:
        from gpuwm.ingest.wrfinput_radar import RadarTendency
        from gpuwm.wrfinput_radar_forcing import WrfinputRadarTendency

        slots = []
        for window in range(3):
            ref = _reflectivity(cfg, window)
            rate = np.where(ref < -100.0, np.float32(-20.0), np.maximum(ref, 0.0) * np.float32(5e-4)).astype(np.float32)
            rate[-1] = np.where((ref > 0.0).any(axis=0), 1.0, -10.0)
            slots.append(rate)
        ends = tuple(float(np.float32(k * 2 * cfg.dt / 60.0)) for k in (1, 2, 3))
        return WrfinputRadarTendency({1: RadarTendency(Path("wrfinput_d01"), tuple(slots), ends)})
    from gpuwm.config import RadarHeatingConfig
    from gpuwm.da import forecast_heating

    minutes = 2 * cfg.dt / 60.0
    heating = RadarHeatingConfig(windows="none", window_minutes=minutes, active_minutes=3 * minutes, **keys)
    hook = forecast_heating.ForecastHeating(heating, start_time=datetime(2024, 5, 1), prepared_root=".")
    hook.identity, hook.windows = "synthetic", [dict(path=str(k)) for k in range(heating.window_count)]
    hook._ref = lambda row: _reflectivity(cfg, int(row["path"]))
    return hook


def _said(hook):
    """What the hook records of the heating, without the road it took and what the build cost."""
    if hasattr(hook, "_rows"):
        rows = [receipt for _, _, receipt in hook._rows()]
    else:
        rows = hook._forcings()
    assert len(rows) == 1
    said = dict(rows[0])
    said["provenance"] = {name: value for name, value in said["provenance"].items() if name != "road"}
    return said


@pytest.mark.parametrize("cut", ["tiles", "tiles over cards"])
@pytest.mark.parametrize("case", CASES)
def test_the_heating_gives_the_words_of_the_whole_domain(case, cut, monkeypatch):
    import cupy as cp

    from gpuwm.core import streaming
    from gpuwm.core.dycore import step
    from gpuwm.da import forecast_heating
    from gpuwm.ingest.lateral_bc import (
        attach_lateral_boundaries, bind_lateral_boundary_clock, build_state_lateral_boundaries)
    from gpuwm.spectral_nudging.prepared import allocate_held_tendencies
    from tilestream import test_join as join
    from tilestream import test_nudging_tiles as air

    options, source, nudge, keys = CASES[case]
    if cut == "tiles over cards" and "lightning_option" in options:
        pytest.skip("flashes are counted on one card")
    words._switches(monkeypatch, {})
    cfg = join.join_cfg(**{"nx": words.NX, "ny": words.NY, **options})
    seconds = STEPS * cfg.dt
    ends = [words._build(cfg, None, None, seed=join.SEED + k) for k in range(2)]
    edges = build_state_lateral_boundaries(ends, [0.0, seconds], spec_bdy_width=cfg.spec_bdy_width,
                                           spec_zone=cfg.spec_zone, relax_zone=cfg.relax_zone)
    waves = air._controls(**air.LONG) if nudge else None
    frames = [air._raw(state) for state in ends] if nudge else None
    del ends

    def domain():
        cp.get_default_memory_pool().free_all_blocks()
        state = words._build(cfg, None, None, seed=join.SEED)
        attach_lateral_boundaries(state, edges)
        clock = join.bound_lbc_clock(cfg, nsteps=STEPS, lbc_interval_seconds=seconds)
        bind_lateral_boundary_clock(state, clock)
        if waves:
            allocate_held_tendencies(state, cfg, waves)
        return state, clock

    def heated(state, clock, stepper):
        node = SimpleNamespace(state=state, clock=clock, cfg=SimpleNamespace(grid_id=1, run=cfg))
        hook = _hook(source, cfg, keys)
        if source == INPUT:
            hook.attach({1: node}, {1: stepper})
        else:
            hook.attach(SimpleNamespace(), node, {1: stepper})
        return hook

    def carriers(store):
        return {name: words._numpy(value) for name, value in store.items()}

    plain = None
    for heats in (False, True):
        whole, clock = domain()
        streaming.prime_lazy_carriers(whole, cfg)
        if waves:
            nudged = air._prepared(whole, cfg, waves, frames, [0.0, seconds])
        hook = heated(whole, clock, step) if heats else None
        join._drive(step, whole, cfg, clock, STEPS)
        want = carriers(streaming.streamed_store_inventory()(whole))
        plain = want if plain is None else plain
        if heats:
            said = _said(hook)
            hook.detach()
        whole = hook = nudged = None
    assert "state/thp" in words.differing(plain, want), "the radar heated nothing"
    assert sum(said["calls_by_slot"]) + said["calls_after_active"] == STEPS

    state, clock = domain()
    cut_up = words._over_streaming_cards(state, cfg) if cut == "tiles over cards" else streaming.make_stepper(
        state, cfg, streaming.StreamingOptions(mode="on", tile_nx=words.TILE[0], tile_ny=words.TILE[1], nbuffers=2,
                                               halo=None, store="host"),
        build=streaming.standalone_domain_builder(grid_id=cfg.grid_id))
    if waves:
        nudged = air._prepared(state, cfg, waves, frames, [0.0, seconds], streamed=cut_up)
    monkeypatch.setattr(forecast_heating.ForecastHeating, "_rows_at_once", lambda *_: 13)
    hook = heated(state, clock, cut_up)
    try:
        join._drive(cut_up, state, cfg, clock, STEPS)
        cut_up._run.drain()
        assert words.differing(want, carriers(cut_up.store)) == []
        assert _said(hook) == said
        hook.detach()
        assert _said(hook) == said
        assert getattr(cut_up._run, "_radar_lease", None) is None
    finally:
        cut_up._run.close()

"""A domain nudged toward reports (obs_nudge_opt = 1), in tiles and split over cards, against the same domain whole: the
same words.

The reports lie at random places and right where two windows meet, and their radius of influence reaches over several
windows.  More of them come into use, and the first go out of it, while the domain runs.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta

import numpy as np
import pytest

from tilestream import test_same_words as words

pytestmark = pytest.mark.gpu

START = datetime(2024, 2, 3, 18)
STEPS = 8
STATIONS, SOUNDINGS, LEVELS = 60, 12, 9
LENGTHS = (15.0, 12.0, 10.0, 10.0, 13.0, 15.0, 15.0, 12.0)
MYNN = dict(words.NOAH, sf_sfclay_physics=5, bl_pbl_physics=5)

#: name: (settings, those of the nudging, lengths of the steps)
CASES = {
    "errors taken on every step": (words.NOAH, {}, None),
    "errors held for three steps": (words.NOAH, dict(obs_ionf=3), None),
    "weights of the ground, none in the boundary layer": (
        words.NOAH, dict(obs_sfc_scheme_horiz=1, obs_sfc_scheme_vert=1, obs_no_pbl_nudge_uv=1, obs_no_pbl_nudge_t=1,
                         obs_no_pbl_nudge_q=1), None),
    "moist theta, a boundary layer of two steps": (dict(MYNN, use_theta_m=1, bldt=0.5), dict(obs_ionf=2), None),
    "an end with a ramp, moisture not nudged": (
        words.NOAH, dict(fdda_end=1.0, obs_idynin=1, obs_dtramp=0.5, obs_scl_neg_qv_innov=1, obs_nudge_mois=0), None),
    "steps of many lengths": (dict(words.NOAH, use_adaptive_time_step=True), dict(obs_ionf=2), LENGTHS),
    "beside the shadows of clouds": (dict(words.NOAH, cloud_shadow_3d=1), {}, None),
}


def _reports(cfg, path):
    """An OBS_DOMAIN file with stations and soundings, in the order of their times."""
    from tilestream import harness

    place, rng = harness.make_geography(cfg), np.random.default_rng(11)
    count = STATIONS + SOUNDINGS
    column, row = rng.integers(0, cfg.nx, count), rng.integers(0, cfg.ny, count)
    # On either side of the seams, and in the domain's corners.
    column[:12:2], column[1:12:2] = words.TILE[0] - 1, words.TILE[0]
    row[12:24:2], row[13:24:2] = words.TILE[1] - 1, words.TILE[1]
    column[24:28], row[24:28] = (0, 0, cfg.nx - 1, cfg.nx - 1), (0, cfg.ny - 1, 0, cfg.ny - 1)
    sounding = rng.permutation(count) < SOUNDINGS
    pair = lambda value: f"{value:11.3f} {0.0:11.3f} "
    out = []
    for n, seconds in enumerate(np.sort(rng.uniform(-60.0, 180.0, count))):
        at = (row[n], column[n])
        lines = LEVELS if sounding[n] else 1
        ground = float(place.terrain[at]) if place.terrain is not None else 0.0
        out.append(f" {START + timedelta(seconds=int(seconds)):%Y%m%d%H%M%S}\n"
                   f"  {place.lat[at]:9.4f} {place.lon[at]:9.4f} \n  {n:<40d}   {'made up':<40s}\n"
                   f"  {'FM-35 TEMP' if sounding[n] else 'FM-12 SYNOP':<16s}  {'test':<16s}  {ground:8.0f}  "
                   f"{'T' if sounding[n] else 'F':>4s}  {'F':>4s}  {lines:5d}\n")
        wind, warmth, damp = rng.uniform(-8.0, 8.0, 2), rng.uniform(-3.0, 3.0), rng.uniform(20.0, 95.0)
        if sounding[n]:
            for pressure in np.linspace(88000.0, 30000.0, LEVELS):
                height = 44330.0 * (1.0 - (pressure / 101325.0) ** 0.19)
                values = (pressure, height, 288.0 - 6.5e-3 * height + warmth, 10.0 + wind[0], wind[1], damp)
                out.append(" " + "".join(map(pair, values)) + "\n")
        else:
            surface = 101325.0 * (1.0 - ground / 44330.0) ** 5.26
            values = (101325.0, surface, ground, 288.0 - 6.5e-3 * ground + warmth, *wind, damp, surface, 0.0)
            out.append(" " + "".join(map(pair, values)) + "\n")
    path.write_text("".join(out))


def _settings(options, given, path):
    from tilestream import harness

    projection = harness.REAL74_PROJECTION
    return {**options, **dict(
        obs_nudge_opt=1, max_obs=1000, fdda_end=60.0, obs_nudge_wind=1, obs_nudge_temp=1, obs_nudge_mois=1,
        obs_coef_wind=6e-4, obs_coef_temp=6e-4, obs_coef_mois=6e-4, obs_rinxy=240.0, obs_twindo=0.02,
        obs_inputfile=str(path), obs_truelat1=projection["truelat1"], obs_truelat2=projection["truelat2"],
        obs_stand_lon=projection["stand_lon"]), **given}


def _carriers(source):
    return {name: words._numpy(value) for name, value in source.items()}


class _Domain:
    """One start, as often as it is asked for, and its steps."""

    def __init__(self, cfg, lengths):
        from gpuwm.ingest.lateral_bc import build_state_lateral_boundaries
        from tilestream import test_join as join

        self.cfg, self.lengths = cfg, lengths
        self.plain = replace(cfg, obs_nudge_opt=0)
        self.interval = STEPS / 2 * cfg.dt
        ends = [words._build(self.plain, None, START, seed=join.SEED + k) for k in range(3)]
        self.edges = build_state_lateral_boundaries(
            ends, [k * self.interval for k in range(3)], spec_bdy_width=cfg.spec_bdy_width, spec_zone=cfg.spec_zone,
            relax_zone=cfg.relax_zone)

    def start(self, nudged=True):
        import cupy as cp

        from gpuwm.ingest.lateral_bc import attach_lateral_boundaries, bind_lateral_boundary_clock
        from tilestream import test_join as join

        cp.get_default_memory_pool().free_all_blocks()
        cfg = self.cfg if nudged else self.plain
        state = words._build(cfg, None, START, seed=join.SEED)
        attach_lateral_boundaries(state, self.edges)
        clock = (join.bound_lbc_clock(cfg, nsteps=STEPS, lbc_interval_seconds=self.interval)
                 if self.lengths is None else None)
        if clock is not None:
            bind_lateral_boundary_clock(state, clock)
        return state, clock

    def drive(self, stepper, state, clock, first=0, last=STEPS, nudged=True):
        from tilestream import test_join as join

        cfg = self.cfg if nudged else self.plain
        for n in range(first, last):
            live = cfg if self.lengths is None else replace(cfg, dt=self.lengths[n])
            join._drive(stepper, state, live, clock, 1)

    def whole(self, nudged=True):
        from gpuwm.core import streaming
        from gpuwm.core.dycore import step

        state, clock = self.start(nudged)
        streaming.prime_lazy_carriers(state, self.cfg if nudged else self.plain)
        self.drive(step, state, clock, nudged=nudged)
        return _carriers(streaming.streamed_store_inventory()(state)), state


def _domain(case, monkeypatch, tmp_path, mode="fast"):
    from tilestream import test_join as join

    options, given, lengths = CASES[case]
    words._switches(monkeypatch, {}, mode)
    path = tmp_path / "OBS_DOMAIN101"
    cfg = join.join_cfg(**{"nx": words.NX, "ny": words.NY, **_settings(options, given, path)})
    _reports(cfg, path)
    return _Domain(cfg, lengths)


def _cut(domain, state, clock, cut):
    """``(what steps, its run, its store)``"""
    from gpuwm.core import streaming

    cfg = domain.cfg
    if cut == "cards":
        halves, store = words._in_halves(state, cfg, domain.edges, clock)
        return halves, halves.tiled_run, store
    tiled = streaming.make_stepper(state, cfg, streaming.StreamingOptions(
        mode="on", tile_nx=words.TILE[0], tile_ny=words.TILE[1], nbuffers=2, halo=None, store="host"),
        build=streaming.standalone_domain_builder(grid_id=cfg.grid_id))
    assert len(tiled._run.specs) > len(tiled._run.tiles)
    return tiled, tiled._run, tiled.store


@pytest.mark.parametrize("cut", ["tiles", "cards"])
@pytest.mark.parametrize("case", CASES)
def test_observation_nudging_gives_the_words_of_the_whole_domain(case, cut, monkeypatch, tmp_path):
    from gpuwm.fddaobs.forecast import receipt

    domain = _domain(case, monkeypatch, tmp_path)
    want, whole = domain.whole()
    said = receipt(whole)
    del whole
    plain, _ = domain.whole(nudged=False)
    moved = {name for name in plain if want[name].tobytes() != plain[name].tobytes()}
    assert {"state/u", "state/v", "state/thp"} <= moved, "the reports moved nothing"

    state, clock = domain.start()
    stepper, run, store = _cut(domain, state, clock, cut)
    behind = words._work_ahead_of_every_step(monkeypatch, lambda: run) if cut == "tiles" else None
    try:
        domain.drive(stepper, state, clock)
        run.drain()
        assert behind is None or len(behind) == 2, "no work stood ahead of the steps"
        assert words.differing(want, _carriers(store)) == []
        got = receipt(state)
        assert {**got, "stages": []} == {**said, "stages": []} and got["completed_steps"] == STEPS
    finally:
        run.close()


@pytest.mark.parametrize("cut", ["tiles", "cards"])
def test_it_goes_on_from_a_store_between_two_calls(cut, monkeypatch, tmp_path):
    """Errors, weights, ratios and the clock are read back, not taken anew: the errors here are three steps old."""
    from gpuwm.core import streaming
    from tilestream import physics_inventory

    domain = _domain("errors held for three steps", monkeypatch, tmp_path)
    want, _ = domain.whole()
    halfway = 5
    state, clock = domain.start()
    stepper, run, store = _cut(domain, state, clock, cut)
    domain.drive(stepper, state, clock, last=halfway)
    run.drain()
    held, scalars = _carriers(store), dict(stepper.scalars)
    run.close()
    del stepper, run, store, state

    state, clock = domain.start()
    domain.drive(lambda *_, **__: None, state, clock, last=halfway)   # the boundaries' clock goes on too
    streaming.prime_lazy_carriers(state, domain.cfg)
    carriers = streaming.streamed_store_inventory()(state)
    assert set(carriers) == set(held)
    for name, value in carriers.items():
        if isinstance(value, np.ndarray):
            value[...] = held[name]
        else:
            value.set(held[name])
    physics_inventory.set_carrier_scalars(state, scalars)
    stepper, run, store = _cut(domain, state, clock, cut)
    try:
        domain.drive(stepper, state, clock, first=halfway)
        run.drain()
        assert words.differing(want, _carriers(store)) == []
    finally:
        run.close()


def test_a_correction_along_the_whole_row_is_refused_in_parts():
    from gpuwm.core.devices import whole_domain_physics
    from tilestream import harness

    options = _settings(words.NOAH, dict(obs_scl_neg_qv_innov=1), "none")
    said = whole_domain_physics(harness.make_config(words.NX, words.NY, words.NZ, **options), windows=True)
    assert "obs_scl_neg_qv_innov = 1" in said and "whole row" in said

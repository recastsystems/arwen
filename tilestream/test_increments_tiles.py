"""The increment of an analysis and a stochastic member on a domain in tiles or over several cards, against the same
domain whole.

Both have one owner for the whole domain: an increment that a card's part did not get, or got twice, or patterns that
moved on once a card and not once a step, change the words.  With one card the copies between cards are made all the
same, by taking every array of the owner for one on another card (``through host memory``).

Beside spectral nudging or reports a step in tiles goes over the windows twice, and what the domain does once a step it
must still do once.
"""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from tilestream import test_same_words as words

pytestmark = pytest.mark.gpu

STEPS = 8
SEED = 4100
MOIST = dict(words.NOAH, use_theta_m=1, sf_sfclay_physics=5, bl_pbl_physics=5)
WAVES, REPORTS = "waves of the whole domain", "reports"
#: name: (settings, an increment inside the steps, a dry-mass share after them, a stochastic member, nudging beside it)
CASES = {
    "a stochastic member": (words.NOAH, False, False, True, ()),
    "an increment in the steps": (words.NOAH, True, False, False, ()),
    "an increment in the steps and of dry mass after them, moist theta": (MOIST, True, True, False, ()),
    "all of them": (MOIST, True, True, True, ()),
    "a stochastic member beside spectral nudging": (words.NOAH, False, False, True, (WAVES,)),
    "all of them beside spectral nudging": (MOIST, True, True, True, (WAVES,)),
    "all of them beside reports": (MOIST, True, True, True, (REPORTS,)),
    "all of them beside spectral nudging and reports": (MOIST, True, True, True, (WAVES, REPORTS)),
}


def _member(cfg):
    from gpuwm.ensemble.stochastic import StochasticConfig, StochasticTimestepHook
    from gpuwm.ensemble.stochastic_execution import StochasticPhysicsBinding

    rows = {name: StochasticConfig.wrf_reference(name) for name in ("sppt", "skebs_psi", "skebs_theta")}
    hook = StochasticTimestepHook((cfg.ny + 1, cfg.nx + 1), dx=cfg.dx, dy=cfg.dy, dt=cfg.dt, member_seed=97531, **rows)
    return StochasticPhysicsBinding(hook, member_id=19, recipe_sha256="several-cards")


def _forcing(state, cfg):
    """Two analyses inside the run, noise in every cell, as the analysis door attaches them."""
    from gpuwm.da import iau

    rng, seconds = np.random.default_rng(SEED), STEPS * cfg.dt
    size = dict(thp=0.5, u=1.0, v=1.0, w=0.05, php=5.0, qv=2e-4, qr=1e-5)
    noise = lambda: {name: rng.normal(0.0, scale, getattr(state, name).shape).astype(np.float32)
                     for name, scale in size.items()}
    window = 0.75 * seconds
    nodes = [iau.IauNode(noise(), knots, label) for knots, label in zip(
        iau.interpolation_densities([0.0, window], 0.0, window), ("first", "second"))]
    return iau.IauForcing(state, nodes, boundary_rows=cfg.spec_bdy_width, dry_theta=bool(cfg.use_theta_m))


def _door(state, cfg, clock):
    """The acts of the analysis door after each step: its share of the dry mass, and the series of the balance."""
    from gpuwm.da import analysis_door, iau, maspt

    rng = np.random.default_rng(SEED + 1)
    door = object.__new__(analysis_door.AnalysisInitialization)
    door._base = None                    # who wraps no other initialization
    door._mass = iau.IncrementalUpdate(
        dict(mup=rng.normal(0.0, 20.0, state.mup.shape).astype(np.float32),
             qr=rng.normal(0.0, 1e-5, state.qr.shape).astype(np.float32)), 0.0, 0.5 * STEPS * cfg.dt)
    door._mass_state, door._mass_last, door._root_grid, door._nests = state, 0.0, 1, None
    door._balance = maspt.MasptRecorder.for_config(cfg, start_seconds=0.0)
    door._balance.prime(state)
    door._observe = door._balance.observer(state, start_seconds=0.0)
    door._streamed = analysis_door._StreamedDoorSteps(door, clock=clock, state=state)
    setattr(state, iau.IAU_AFTER_STEP_ATTRIBUTE, door._streamed)
    door._observe_streamed = door._balance.observer(
        analysis_door._PlaneSurface(door._streamed, state.thb[:1].copy()), start_seconds=0.0)
    return door


@pytest.mark.parametrize("way", ["beside the windows", "through host memory"])
@pytest.mark.parametrize("cut", ["cards", "tiles over cards", "tiles"])
@pytest.mark.parametrize("case", CASES)
def test_what_the_domain_owns_gives_the_words_of_the_whole_domain(case, cut, way, monkeypatch, tmp_path):
    import cupy as cp

    from gpuwm.core import streaming
    from gpuwm.core.dycore import step
    from gpuwm.da import iau
    from gpuwm.ingest.lateral_bc import (
        attach_lateral_boundaries, bind_lateral_boundary_clock, build_state_lateral_boundaries)
    from gpuwm.spectral_nudging.prepared import allocate_held_tendencies
    from tilestream import test_join as join
    from tilestream import test_nudging_tiles as air
    from tilestream import test_observation_nudging_tiles as ground

    options, in_steps, after, stochastic, beside = CASES[case]
    if REPORTS in beside and cut == "tiles over cards":
        pytest.skip("reports are put together on one card")
    if way != "beside the windows" and (cut == "tiles" or not (in_steps or after)):
        pytest.skip("nothing of it lies on another card")
    words._switches(monkeypatch, {})
    if REPORTS in beside:
        options = ground._settings(options, dict(obs_ionf=2), tmp_path / "OBS_DOMAIN101")
    cfg = join.join_cfg(**{"nx": words.NX, "ny": words.NY, **options})
    if REPORTS in beside:
        ground._reports(cfg, tmp_path / "OBS_DOMAIN101")
    seconds = STEPS * cfg.dt
    ends = [words._build(replace(cfg, obs_nudge_opt=0), None, None, seed=join.SEED + k) for k in range(2)]
    edges = build_state_lateral_boundaries(ends, [0.0, seconds], spec_bdy_width=cfg.spec_bdy_width,
                                           spec_zone=cfg.spec_zone, relax_zone=cfg.relax_zone)
    waves = air._controls(**air.LONG) if WAVES in beside else None
    frames = [air._raw(state) for state in ends] if waves else None
    del ends

    def domain(owners=True):
        cp.get_default_memory_pool().free_all_blocks()
        state = words._build(cfg, None, ground.START, seed=join.SEED)
        attach_lateral_boundaries(state, edges)
        clock = join.bound_lbc_clock(cfg, nsteps=STEPS, lbc_interval_seconds=seconds)
        bind_lateral_boundary_clock(state, clock)
        if waves:
            allocate_held_tendencies(state, cfg, waves)
        given = SimpleNamespace(member=None, forcing=None, door=None)
        if owners and stochastic:
            given.member = state._ensemble_stochastic = _member(cfg)
        if owners and in_steps:
            given.forcing = _forcing(state, cfg)
            iau.attach(state, given.forcing)
        if owners and after:
            given.door = _door(state, cfg, clock)
        return state, clock, given

    def drive(stepper, state, clock, given):
        for _ in range(STEPS):
            join._drive(stepper, state, cfg, clock, 1)
            if given.door is not None:
                given.door.step_observer(grid_id=1, model_seconds=clock.ticks / clock.tick_den)

    def carriers(source):
        return {name: words._numpy(value) for name, value in source.items()}

    def books(given):
        """What the owners say of the run."""
        said = {}
        if given.member is not None:
            hook = given.member.snapshot()["hook"]
            said["patterns"] = [words._numpy(part["spectrum"]).tobytes()
                                for part in (hook["sppt"], hook["skebs"]["psi"], hook["skebs"]["theta"])]
            said["patterns moved on"] = given.member.applied_steps
        if given.forcing is not None:
            said["forced"] = given.forcing.steps_forced, [node.applied for node in given.forcing.nodes]
        if given.door is not None:
            mass = given.door._mass
            said["dry mass"] = mass.applied_fraction, mass.steps, dict(mass.clipped)
            said["balance"] = [np.asarray(row).tobytes() for row in given.door._balance.series()]
        return said

    plain = None
    for owners in (False, True):
        whole, clock, given = domain(owners)
        streaming.prime_lazy_carriers(whole, cfg)
        if waves:
            nudged = air._prepared(whole, cfg, waves, frames, [0.0, seconds])
        drive(step, whole, clock, given)
        want, said = carriers(streaming.streamed_store_inventory()(whole)), books(given)
        plain = want if plain is None else plain
        whole = given = nudged = None
    assert {"state/u", "state/thp"} <= set(words.differing(plain, want)), "the owners moved nothing"

    state, clock, given = domain()
    if way != "beside the windows":
        monkeypatch.setattr(iau, "lies_elsewhere", lambda xp, array: xp is not np)
    if cut == "cards":
        cut_up, store = words._in_halves(state, cfg, edges, clock)
        run = cut_up.tiled_run
    else:
        cut_up = words._over_streaming_cards(state, cfg) if cut == "tiles over cards" else streaming.make_stepper(
            state, cfg, streaming.StreamingOptions(mode="on", tile_nx=words.TILE[0], tile_ny=words.TILE[1], nbuffers=2,
                                                   halo=None, store="host"),
            build=streaming.standalone_domain_builder(grid_id=cfg.grid_id))
        run, store = cut_up._run, cut_up.store
    if waves:
        nudged = air._prepared(state, cfg, waves, frames, [0.0, seconds], streamed=cut_up)
    try:
        drive(cut_up, state, clock, given)
        run.drain()
        assert words.differing(want, carriers(store)) == []
        assert books(given) == said
    finally:
        run.close()

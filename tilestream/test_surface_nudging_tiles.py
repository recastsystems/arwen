"""A domain drawn to surface analyses, in tiles and split over cards, against the same domain whole: the same words.

The analyses are noise, so that no two columns share a value, and a record ends within every run.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from tilestream import test_same_words as words

pytestmark = pytest.mark.gpu

START = datetime(2024, 2, 3)
STEPS = 8
#: Two records of a minute each: the second begins with the fifth step of 15 s.
RECORDS = 2
PLEIM_XIU = dict(words.NOAH, bl_pbl_physics=7, sf_sfclay_physics=7, sf_surface_physics=7, num_soil_layers=2,
                 pxlsm_soil_nudge=1, sgfdda_interval_m=1)
ADAPTIVE = dict(use_adaptive_time_step=True)
LENGTHS = (15.0, 12.0, 10.0, 10.0, 13.0, 15.0, 15.0, 12.0)

#: name: (settings, grid_sfdda and its own, volumes of the file route, spectral nudging beside it, lengths of the steps)
CASES = {
    "surface analyses": (words.NOAH, dict(grid_sfdda=1), False, False, None),
    "with the fluxes corrected": (words.NOAH, dict(grid_sfdda=2), False, False, None),
    "held for four steps": (words.NOAH, dict(grid_sfdda=1, fgdt=1.0), False, False, None),
    "held for four steps and cleared, fluxes corrected": (
        words.NOAH, dict(grid_sfdda=2, fgdt=1.0, fgdtzero=1), False, False, None),
    "volumes of the same file route": (words.NOAH, dict(grid_sfdda=1, guv=3e-4, gt=3e-4, gq=1e-4), True, False, None),
    "moist theta, MYNN, an end with a ramp": (
        dict(words.NOAH, use_theta_m=1, sf_sfclay_physics=5, bl_pbl_physics=5),
        dict(grid_sfdda=1, sgfdda_end_h=60.0 / 3600.0, if_ramping=1, dtramp_min=0.5), False, False, None),
    "steps of many lengths": (dict(words.NOAH, **ADAPTIVE), dict(grid_sfdda=1, guv=3e-4, gt=3e-4, gq=1e-4), True, False, LENGTHS),
    "beside spectral nudging": (words.NOAH, dict(grid_sfdda=1, guv=3e-4, gt=3e-4, gq=1e-4), False, True, None),
    "soil of Pleim-Xiu": (PLEIM_XIU, None, False, False, None),
    "soil of Pleim-Xiu, steps of many lengths": (dict(PLEIM_XIU, **ADAPTIVE), None, False, False, LENGTHS),
    "soil and surface": (PLEIM_XIU, dict(grid_sfdda=1), False, False, None),
}


def _land(cfg):
    """Pleim-Xiu weighs its parameters by how much of a cell each land use and each soil covers."""
    if int(cfg.sf_surface_physics) != 7:
        return {}
    rng = np.random.default_rng(7)
    use, top, bottom = (rng.random((count, cfg.ny, cfg.nx)) for count in (21, 16, 16))
    use[16] = top[13] = bottom[13] = 0.0    # no water: the ground is land
    whole = lambda parts: (parts / parts.sum(axis=0)).astype(np.float32)
    return {"physics": {"landusef": whole(use), "soilctop": whole(top), "soilcbot": whole(bottom)}}


def _controls(given):
    from gpuwm.spectral_nudging.config import NudgingConfig

    return None if given is None else NudgingConfig(**{**dict(
        enabled=True, mode="grid", convention="wrf", rinblw=60.0, sgfdda_interval_m=1.0, sgfdda_end_h=1.0,
        gfdda_interval_m=1.0, gfdda_end_h=1.0, guv_sfc=3e-3, gt_sfc=3e-3, gq_sfc=3e-3, guv=0.0, gt=0.0, gq=0.0,
        boundary_cells=5), **given})


def _files(monkeypatch, cfg, folder):
    """The native files of auxinput9 and auxinput10, in memory."""
    import gpuwm.netcdf_bridge as bridge
    import gpuwm.spectral_nudging.surface_inputs as inputs

    nz, ny, nx = cfg.nz, cfg.ny, cfg.nx
    middle = dict(U10=5.0, V10=-3.0, TH2=290.0, Q2=6e-3, T2=290.0, SN=0.0, U=8.0, V=-4.0, T=5.0, Q=4e-3)
    spread = dict(U10=5.0, V10=5.0, TH2=6.0, Q2=2e-3, T2=6.0, SN=0.0, U=5.0, V=5.0, T=4.0, Q=1e-3)

    def shape(name, *ahead):
        return (*ahead, ny + name.startswith("V"), nx + name.startswith("U"))

    def values(name, record, end, *ahead):
        rng = np.random.default_rng([record, end, *name.encode()])
        if name == "ODIS":
            return rng.uniform(0.0, 80.0, shape(name)).astype(np.float32)
        out = middle[name] + spread[name] * rng.uniform(-1.0, 1.0, shape(name, *ahead))
        return (1000.0 * out if name == "Q2" and int(cfg.sf_surface_physics) == 7 else out).astype(np.float32)

    def surface(path, *, record, surface=True, px=False):
        names = ("U10", "V10", "TH2", "Q2", "ODIS") if surface else ("T2", "Q2", "SN")
        return SimpleNamespace(fields={f"{name}_NDG_{end}": values(name, record, k) for name in names
                                       for k, end in enumerate(("OLD", "NEW"))})

    class InMemory:
        def __enter__(self):
            return self

        def __exit__(self, *raised):
            pass

        def stored_words(self, names, record=None):
            if names == ("Times",):
                times = [(START + timedelta(minutes=k)).strftime("%Y-%m-%d_%H:%M:%S") for k in range(RECORDS)]
                return {"Times": np.array([list(time) for time in times], dtype="S1")}
            return {name: values(name.split("_")[0], record, int(name.endswith("NEW")), nz)[None] for name in names}

    path, on_disk = folder / "analyses", bridge.Dataset
    monkeypatch.setattr(bridge, "Dataset", lambda name, **more: InMemory() if name == path else on_disk(name, **more))
    monkeypatch.setattr(inputs, "read_native_surface", surface)
    path.write_bytes(b"in memory")
    return path


@pytest.mark.parametrize("cut", ["tiles", "cards", "tiles over cards"])
@pytest.mark.parametrize("case", CASES)
def test_surface_nudging_gives_the_words_of_the_whole_domain(case, cut, monkeypatch, tmp_path):
    import cupy as cp

    from gpuwm.core import streaming
    from gpuwm.core.dycore import step
    from gpuwm.ingest.lateral_bc import (
        attach_lateral_boundaries, bind_lateral_boundary_clock, build_state_lateral_boundaries)
    from gpuwm.spectral_nudging.prepared import allocate_held_tendencies
    from gpuwm.spectral_nudging.px_inputs import PxInputs
    from gpuwm.spectral_nudging.surface_forecast import SurfaceForecast
    from tilestream import test_join as join
    from tilestream import test_nudging_tiles as air
    from tilestream.surface_windows import attach_soil, attach_surface

    options, given, volumes, waves, lengths = CASES[case]
    words._switches(monkeypatch, {})
    cfg = join.join_cfg(**{"nx": words.NX, "ny": words.NY, **options})
    controls, path = _controls(given), _files(monkeypatch, cfg, tmp_path)
    seconds, interval = 60.0 * RECORDS, STEPS / 2 * cfg.dt
    soil = int(cfg.sf_surface_physics) == 7
    offsets = [k * interval for k in range(3)]
    ends = [words._build(cfg, _land, None, seed=join.SEED + k) for k in range(3)]
    edges = build_state_lateral_boundaries(ends, offsets, spec_bdy_width=cfg.spec_bdy_width, spec_zone=cfg.spec_zone,
                                           relax_zone=cfg.relax_zone)
    frames = [air._raw(state) for state in ends] if waves else None
    long_waves = air._controls(**air.LONG) if waves else None
    del ends
    steps = [cfg] * STEPS if lengths is None else [replace(cfg, dt=length) for length in lengths]

    def domain():
        cp.get_default_memory_pool().free_all_blocks()
        state = words._build(cfg, _land, None, seed=join.SEED)
        attach_lateral_boundaries(state, edges)
        clock = join.bound_lbc_clock(cfg, nsteps=STEPS, lbc_interval_seconds=interval) if lengths is None else None
        if clock is not None:
            bind_lateral_boundary_clock(state, clock)
        for these in (controls, long_waves):
            allocate_held_tendencies(state, cfg, these)
        return state, clock

    def drive(stepper, state, clock):
        for live in steps:
            join._drive(stepper, state, live, clock, 1)

    def carriers(source):
        return {name: words._numpy(value) for name, value in source.items()}

    plain = None
    for drawn in (False, True):
        whole, clock = domain()
        streaming.prime_lazy_carriers(whole, cfg)
        owner = None
        if drawn:
            if soil:
                PxInputs(whole, cfg, path, START, seconds)
            if controls is not None:
                SurfaceForecast(whole, cfg, controls, path, START, seconds, upper_path=path if volumes else None)
            if waves:
                owner = air._prepared(whole, cfg, long_waves, frames, offsets)

        def one(state, live, **more):
            if owner is not None:
                owner.replace(SimpleNamespace(start_seconds=float(state.elapsed_seconds)))
            return step(state, live, **more)
        drive(one, whole, clock)
        want = carriers(streaming.streamed_store_inventory()(whole))
        plain = want if plain is None else plain
        whole = owner = None
    moved = {"driver_field/tslb"} if soil and controls is None else {"state/u", "state/thp"}
    names = {name.replace("fields/", "driver_field/") for name in words.differing(plain, want)}
    assert moved & names or moved <= names, "the analyses moved nothing"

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
    owners = []
    if soil:
        owners.append(attach_soil(cut_up, state, cfg, path, START, seconds))
    if controls is not None:
        owners.append(attach_surface(cut_up, state, cfg, controls, path, START, seconds,
                                     upper_path=path if volumes else None))
    if waves:
        owners.append(air._prepared(state, cfg, long_waves, frames, offsets, streamed=cut_up))
    try:
        drive(cut_up, state, clock)
        run.drain()
        assert cut != "tiles" or len(behind) == 2, "no work stood ahead of the steps"
        for owner in owners:
            assert owner.receipt().get("steps", STEPS) == STEPS
            owner.check_at_seam() if hasattr(owner, "check_at_seam") else None
        assert words.differing(want, carriers(store)) == []
        for owner in owners:
            owner.detach()
        assert getattr(run, "_surface_nudging_lease", None) is None
    finally:
        run.close()

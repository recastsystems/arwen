"""One domain in tiles against the same domain whole: the same words, setting by setting.

Four windows share two buffers, so whatever a buffer keeps from one window reaches another.
The domain carries a real projection and terrain; a buffer is built on a placeholder place
(35 N, 97.5 W, flat), so an input that the gather leaves out shows in the first step.  Work
stands in each buffer's queue ahead of every step, so a host array that is written for the
next window before the last one's upload has read it shows as well.
"""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

pytestmark = pytest.mark.gpu

NX, NY, NZ = 96, 80, 40
TILE = (48, 40)
STEPS = 6

NOAH = dict(moist=True, ztop=20000.0, dt=15.0, km_opt=4, mp_physics=8, sf_sfclay_physics=1,
            bl_pbl_physics=1, bldt=0.0, sf_surface_physics=2, num_soil_layers=4,
            ra_sw_physics=4, ra_lw_physics=4, radt_minutes=1.0)
NOAHMP = dict(NOAH, sf_surface_physics=4)
LEGACY = dict(ra_rrtmg_variant="rrtmg_legacy", wrf_rrtmg_compatibility="wrf-rrtmg-4-4-legacy-v1")
#: A severe-storm nest as ``gpuwm downscale`` steps it: a specified root with every severe field.
SEVERE = dict(nz=49, ztop=20000.0, dx=1000.0, dy=1000.0, dt=3.0, moist=True, use_theta_m=1, mp_physics=18,
              nssl_ccn_on=0, nwp_diagnostics=1, enable_severe_diagnostics=True, uh_layers=1,
              sf_surface_physics=3, num_soil_layers=9, isfflx=1, bl_pbl_physics=5, bl_mynn_version="wrf_461",
              bl_mynn_closure=2.6, bl_mynn_mixlength=1, bl_mynn_cloudpdf=2, bl_mynn_tkeadvect=False,
              sf_sfclay_physics=5, mynn_sfclay_variant="wrf_461", bldt=0.0, km_opt=4, diff_opt=1, cu_physics=0,
              physics_order="wrf", ra_physics=4, ra_lw_physics=-1, ra_sw_physics=-1, ra_rrtmg_variant="rte-rrtmgp",
              radt=0.1, ra_call_offset=-1)
SHIN = dict(SEVERE, bl_pbl_physics=11, sf_sfclay_physics=1, sf_surface_physics=2, num_soil_layers=4)
PROFILE = {"GPUWM_STORM_SCALE_FAST": "1"}
#: Averages over four steps of 15 s, so that a period ends within the test.
AVERAGES = dict(cu_rad_feedback=True, convtrans_avglen_m=1.0, cudt_minutes=0.0)
LIGHTNING = dict(lightning_dt=30.0, lightning_start_seconds=30.0, cudt_minutes=0.0)
MELT = dict(seaice_initial_thickness=0.05, seaice_ocean_heat_flux=2.0e6)

ECLIPSE = datetime(2024, 4, 8, 18, 30, tzinfo=timezone.utc)
#: The sun is up at 25 N and down at 60 N, 97.5 W.
WINTER_AFTERNOON = datetime(2024, 12, 21, 22, 45, tzinfo=timezone.utc)


def _high_east(cfg):
    """Flat ground under the first windows of a wide domain, 3500 m under the last."""
    along = np.clip((np.arange(cfg.nx) - 0.5 * cfg.nx) / (0.15 * cfg.nx), 0.0, 1.0)
    return dict(terrain=np.broadcast_to(3500.0 * np.sin(0.5 * np.pi * along) ** 2, (cfg.ny, cfg.nx)).copy())


def _equator(cfg):
    """The first row of windows south of the equator, the second north of it."""
    lat = np.broadcast_to(np.linspace(-4.0, 4.0, NY)[:, None], (NY, NX)).copy()
    lon = np.broadcast_to(np.linspace(-65.0, -55.0, NX)[None], (NY, NX)).copy()
    return dict(lat=lat, lon=lon)


def _to_the_north(cfg):
    """25 N to 60 N: every row of windows has its own latitudes."""
    lat = np.broadcast_to(np.linspace(25.0, 60.0, cfg.ny)[:, None], (cfg.ny, cfg.nx)).copy()
    lon = np.broadcast_to(np.linspace(-102.5, -92.5, cfg.nx)[None], (cfg.ny, cfg.nx)).copy()
    return dict(lat=lat, lon=lon)


def _wave(state):
    """Zero to one, by each cell's own place."""
    lat, lon = (_numpy(state.physics.fields[name]).astype(np.float64) for name in ("xlat", "xlong"))
    return 0.5 + 0.5 * np.sin(np.radians(37.0 * lat)) * np.cos(np.radians(23.0 * lon))


def _dry_and_windy(cfg):
    """Ground that gives dust, by a pattern."""
    def start(state):
        from gpuwm.core.chem_statics import attach_dust_static_fields

        wave = _wave(state)
        attach_dust_static_fields(state, {
            "EROD": np.stack([0.1 + 0.4 * wave, 0.05 + 0.2 * wave, 0.02 + 0.1 * (1.0 - wave)]),
            "CLAYFRAC": 0.1 + 0.2 * (1.0 - wave), "SANDFRAC": 0.4 + 0.4 * wave})
        state.physics.fields["smois"][...] = 0.05
        state.u += np.float32(20.0)
    return dict(start=start)


def _smoky(cfg):
    """Smoke in the air and in the inflow; the fires are :func:`_fires`."""
    def start(state):
        import cupy as cp

        from gpuwm.chem_source_init import chem_boundary_fields

        state._external_scalar_boundary_fields = chem_boundary_fields(state.chem.table, cfg)
        wave = cp.asarray(_wave(state), cp.float32)
        for row in state.chem.transported:
            getattr(state, row.state_attr)[:12] = 5.0 + 40.0 * wave
    return dict(start=start)


def _fires(monkeypatch):
    """Fires at places of the domain for every hour of a day, by its latitudes; an amount depends on how many cells
    the domain that asks for it has."""
    from datetime import timedelta
    from functools import partial

    from gpuwm import chem_emission_frames

    def posted(row, month, cache):
        first = month.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        return "test", {first + timedelta(hours=k): "test" for k in range(31 * 24)}

    def read(row, path, wanted, *, latitude, longitude, valid_hour, **_):
        burns = np.sin(np.radians(997.0 * latitude + 15.0 * valid_hour.hour)) * np.cos(np.radians(613.0 * longitude))
        burns = np.where(burns > 0.6, burns, 0.0) * latitude.size / (NX * NY)
        power = {(row.variables[name].get("fire") or {}).get("frp") for name in row.variables}
        return {name: burns * (400.0 if name in power else 60.0) for name in wanted}, {name: {} for name in wanted}

    monkeypatch.setattr(chem_emission_frames, "EmissionFrames", partial(
        chem_emission_frames.EmissionFrames, fetch=lambda row, hour, cache: ("test", {}), ingest=read,
        listing=posted, prefetch=False))


def _calm_but_for_a_strip(cfg):
    """A cycled start: turbulence stands in eight columns that only the later windows read, the rest is calm."""
    def start(state):
        qke = state.physics.fields["qke"]
        qke[...] = 1.0e-5
        qke[:, :, 68:76] = 0.5
    return dict(start=start)


def _overcast(cfg):
    """Water cloud and snow over every column, so every column of radiation has sizes to ask for."""
    def start(state):
        state.qc[8:14] = 4.0e-4
        state.qs[18:24] = 2.0e-4
    return dict(start=start)


def _thin_ice(cfg):
    """Water under 5 cm of ice in the east; the sea melts it within a few steps."""
    ice = np.zeros((cfg.ny, cfg.nx), np.float32)
    ice[:, 60:90] = 0.9
    return dict(physics=dict(landmask=1.0 - (ice > 0), xice=ice, sst=np.full_like(ice, 274.0),
                             tsk=np.where(ice > 0, 271.0, 290.0).astype(np.float32)))


def _flat_and_not_turning(cfg):
    """No map, no terrain, no turning earth: what a moving domain asks for."""
    return dict(geography=None)


def _fluxes_that_rise(cfg):
    """The prescribed fluxes and the ground's temperature, and how fast they change."""
    def start(state):
        fields = state.physics.fields
        for name, value in dict(hfx_force=80.0, lh_force=40.0, tsk_force=295.0, hfx_force_tend=0.5,
                                lh_force_tend=0.25, tsk_force_tend=0.01).items():
            fields[name][...] = value
    return dict(start=start)


def _the_ice_is_gone(want):
    return not want["fields/xice"].any() and (want["fields/xland"][:, 60:90] == 2.0).all()


#: name: (settings, place, start time, switches of fast numerics).  None: no switch, and strict numerics too.
CASES = {
    "plain": (NOAH, None, None, None),
    "legacy radiation": (dict(NOAH, **LEGACY), None, None, None),
    "solar_diagnostics": (dict(NOAHMP, solar_diagnostics=1), None, None, None),
    "eclipse, legacy radiation": (dict(NOAH, **LEGACY), None, ECLIPSE, None),
    "eclipse, RRTMGP": (NOAH, None, ECLIPSE, None),
    "Noah-MP across the equator": (NOAHMP, _equator, None, None),
    "Noah-MP at a low sun": (NOAHMP, _to_the_north, WINTER_AFTERNOON, None),
    "storm-scale profile": (NOAH, None, None, PROFILE),
    "MYNN, a cycled start": (dict(NOAH, sf_sfclay_physics=5, bl_pbl_physics=5, cycling=True),
                             _calm_but_for_a_strip, None, None),
    "MYNN, turbulence in three dimensions": (
        dict(NOAH, sf_sfclay_physics=5, bl_pbl_physics=5, pbl3d_opt=1), None, None, None),
    "the older Kain-Fritsch": (dict(NOAH, cu_physics=99, cudt_minutes=1.0), None, None, None),
    "Goddard radiation": (dict(NOAH, ra_lw_physics=5, ra_sw_physics=5), None, None, None),
    "Fu-Liou-Gu radiation": (dict(NOAH, ra_lw_physics=7, ra_sw_physics=7), None, None, None),
    # Values of the whole domain that a step moves on once: the clock of the cloud averages, the next lightning
    # call, a surface series, the mark that the winds are already the moving domain's.
    "Grell-Freitas, cloud averages": (dict(NOAH, cu_physics=3, **AVERAGES), None, None, None),
    "Grell-Devenyi, cloud averages": (dict(NOAH, cu_physics=93, **AVERAGES), None, None, None),
    "lightning potential": (dict(NOAH, lightning_option=3, **LIGHTNING), None, None, None),
    "lightning under Grell-Freitas": (dict(NOAH, cu_physics=3, lightning_option=11, **LIGHTNING), None, None, None),
    "SSiB": (dict(NOAH, sf_surface_physics=8, num_soil_layers=3, ra_lw_physics=1, ra_sw_physics=1,
                  fractional_seaice=1), None, None, None),
    "prescribed surface fluxes": (dict(moist=True, ztop=20000.0, dt=15.0, km_opt=4, mp_physics=8,
                                       sf_sfclay_physics=89), _fluxes_that_rise, None, None),
    "a moving domain": (dict(moist=True, ztop=20000.0, dt=15.0, km_opt=4, mp_physics=8, umove=12.0, vmove=-5.0,
                             map_proj=0, terrain_opt=0), _flat_and_not_turning, None, None),
    "Grell 3D across the domain's edge": (
        dict(NOAH, cu_physics=5, cu_diag=1, convtrans_avglen_m=1.0, cudt_minutes=0.0), None, None, None),
    "Grell 3D across the domain's edge, spread over nine cells": (
        dict(NOAH, cu_physics=5, cugd_avedx=3, gf_closed_column=True, cudt_minutes=0.0), None, None, None),
    "Fu-Liou-Gu long waves, Dudhia short waves": (dict(NOAH, ra_lw_physics=7, ra_sw_physics=1), None, None, None),
}
#: Windows of another size: four rows of them.
TILES = {"Noah-MP at a low sun": (48, 20)}
#: Step lengths of a case, as an adaptive clock gives them (seconds).
LENGTHS = {"storm-scale profile": (15.0, 12.0, 10.0, 10.0, 12.0, 15.0)}
CHEMISTRY = dict(NOAH, nz=NZ, mp_physics=28, sf_sfclay_physics=5, bl_pbl_physics=5, chem_adv_opt=2, chem_mix6_off=True,
                 wetscav_onoff=-1, vertmix_onoff=1)
DUST = dict(CHEMISTRY, chem_sets="dust", chem_sources="", dust_opt=1, aer_ra_feedback=1)
USERS = dict(aer_opt=2, aer_type=3, aer_aod550_opt=1, aer_aod550_val=0.4)
#: name: (settings, place, switches of fast numerics).  These carry a lateral forcing; {} names the nests with
#: transfer lists of their own.
FORCED_CASES = {
    "Grell 3D, cloud averages": (
        dict(NOAH, cu_physics=5, cu_diag=1, convtrans_avglen_m=1.0, cudt_minutes=0.0), None, None),
    "uh_layers, high ground in later windows": (
        dict(nx=2 * NX, nz=NZ, ztop=20000.0, dt=30.0, moist=True, mp_physics=10, nwp_diagnostics=1, uh_layers=1),
        _high_east, None),
    "severe nest, MYNN and RUC": (SEVERE, None, {}),
    "severe nest, MYNN and RUC, storm-scale profile": (SEVERE, None, PROFILE),
    # Morrison tells radiation the sizes it made, and those on a window's rim are nobody's.
    "severe nest, MYNN over Morrison": (
        {**{k: v for k, v in SEVERE.items() if k != "nssl_ccn_on"}, "mp_physics": 10}, _overcast, None),
    # The terms read one column either way, so MYNN on a window's rim starts from a turbulence that is nobody's.
    "dust": (DUST, _dry_and_windy, None),
    # Dust in some layers of a column, the aerosol of aer_opt in the others.
    "dust over the user's aerosol": (dict(DUST, **USERS), _dry_and_windy, None),
    "dust over the clouds' aerosol": (dict(DUST, aer_opt=3), _dry_and_windy, None),
    "dust beside the climatology": (dict(DUST, aer_opt=1), _dry_and_windy, None),
    "dust over the user's aerosol, older RRTMG": (dict(DUST, **USERS, **LEGACY), _dry_and_windy, None),
    "dust over the clouds' aerosol, older RRTMG": (dict(DUST, aer_opt=3, **LEGACY), _dry_and_windy, None),
    "dust beside the climatology, older RRTMG": (dict(DUST, aer_opt=1, **LEGACY), _dry_and_windy, None),
    "smoke of fires": (
        dict(CHEMISTRY, chem_sets="smoke", chem_sources="rave-3km,rap-native-smoke,hrrr-native-smoke", aer_opt=3,
             simple_dir_fdb=1, biomass_burn_opt=4, enh_vermix=True, flam_part=0.75, aer_drydep_opt=111),
        _smoky, None),
    "given edges, MYNN, turbulence in three dimensions": (
        dict(NOAH, nz=NZ, sf_sfclay_physics=5, bl_pbl_physics=5, pbl3d_opt=1), None, None),
    "severe nest, MYNN and RUC, melting ice": (dict(SEVERE, **MELT), _thin_ice, {}),
    "severe nest, Shin-Hong and Noah": (SHIN, None, {}),
    "severe nest, Shin-Hong and Noah, melting ice": (dict(SHIN, **MELT), _thin_ice, {}),
    "severe nest, Shin-Hong and Noah, storm-scale profile": (SHIN, None, PROFILE),
}


@pytest.fixture(autouse=True)
def _the_card_is_empty_between_cases():
    yield
    import gc

    import cupy as cp

    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()


def _numpy(value):
    import cupy as cp

    return cp.asnumpy(value) if isinstance(value, cp.ndarray) else np.array(value)


def _passes(cases, names=None):
    """``case, mode``: every case as a user runs it, then those without a switch in strict numerics."""
    rows = [(name, "fast") for name in names or cases]
    rows += [(name, "strict") for name in names or cases if not cases[name][-1]]
    return pytest.mark.parametrize("case, mode", rows, ids=[f"{mode}: {name}" for name, mode in rows])


def _switches(monkeypatch, environment, mode="fast"):
    """The numerics of a case and its switches.  Windows hand results on to each other in fast numerics only."""
    from gpuwm import numerics
    from gpuwm.core import storm_scale_fast

    for name in (storm_scale_fast.PROFILE_ENV, *storm_scale_fast.ALL_SWITCH_ENVS):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(numerics, "_mode", mode)
    monkeypatch.setenv("GPUWM_NUMERICS", mode)
    if mode == "fast":
        monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
        for name, value in (environment or {}).items():
            monkeypatch.setenv(name, value)


def _work_ahead_of_every_step(monkeypatch, run_of):
    """Keep each buffer's queue behind the processor: a few ms of work before every step."""
    import cupy as cp

    from tilestream import physics_inventory

    work, out = cp.ones((3000, 3000), cp.float32), {}
    arrived = physics_inventory.set_carrier_scalars

    def slow(state, values):
        run = run_of()
        for tile, stream in zip(run.tiles, run._streams):
            if tile is state:
                with stream:
                    for _ in range(10):
                        cp.matmul(work, work, out=out.setdefault(id(tile), cp.empty_like(work)))
        return arrived(state, values)

    monkeypatch.setattr(physics_inventory, "set_carrier_scalars", slow)
    return out


def _build(cfg, place, start, **seed):
    from dataclasses import replace

    from tilestream import harness

    given = {} if place is None else place(cfg)
    physics, prepare = given.pop("physics", {}), given.pop("start", None)
    geography = given["geography"] if "geography" in given else replace(harness.make_geography(cfg), **given)
    state, _ = harness.make_physics_state(cfg, geography=geography, start_time=start, **physics, **seed)
    if prepare is not None:
        prepare(state)
    return state


def _config(options):
    from tilestream import harness

    return harness.make_config(NX, NY, NZ, run_seconds=3600.0, **{**harness.GEOGRAPHY_OVERRIDES, **options})


def _in_tiles(state, cfg, tile=TILE):
    from gpuwm.core import streaming
    from tilestream import harness, spec

    halo = harness.halo_radius(cfg)
    windows = len(spec.plan_tiles(NX, NY, *tile, halo, True))
    decision = streaming.StreamingDecision(
        stream=True, reason="same words", tile_nx=tile[0], tile_ny=tile[1], nbuffers=2,
        halo=halo, store="host", write_mode="ring", ntiles=windows, detail={})
    tiled = streaming.standalone_domain_builder(grid_id=1)(state, cfg, decision)
    assert windows > len(tiled._run.tiles)
    return tiled


def _written(state, cfg, tiled=None):
    """The frame a run would write now, name by name."""
    from gpuwm.io import wrfout
    from tilestream import checkpoint, output

    if tiled is None:
        return {name: _numpy(value) for name, value in wrfout._device_state_frame(state).items()}
    frame = output.StoreFrame(output.frame_plan(state), tiled.store, checkpoint.DomainSetup.capture(state, cfg), cfg)
    return {name: _numpy(value) for name, value in frame.fields().items()}


def _taken_up_again(cfg, place, start, tiled, tile):
    """A new domain in tiles that goes on from what ``tiled`` holds, as a run does after a restart."""
    from gpuwm.core import streaming
    from tilestream import physics_inventory

    state = _build(cfg, place, start)
    streaming.prime_lazy_carriers(state, cfg)
    held = streaming.streamed_store_inventory()(state)
    assert set(held) == set(tiled.store)
    for name, value in held.items():
        if isinstance(value, np.ndarray):
            value[...] = _numpy(tiled.store[name])
        else:
            value.set(_numpy(tiled.store[name]))
    physics_inventory.set_carrier_scalars(state, dict(tiled.scalars))
    return state, _in_tiles(state, cfg, tile)


def both_ways(monkeypatch, options, place=None, start=None, lengths=None, tile=TILE, stop=None, frames=None):
    """``(whole, tiled)`` carriers after :data:`STEPS` steps from one start.

    ``stop``: the run in tiles ends after so many steps and a new one goes on.  ``frames``: a list that takes
    the frame of each at the end.
    """
    from dataclasses import replace

    import cupy as cp

    from gpuwm.core import streaming
    from gpuwm.core.dycore import step

    cfg = _config(options)
    steps = [cfg] * STEPS if lengths is None else [replace(cfg, dt=length) for length in lengths]
    take = streaming.streamed_store_inventory()
    whole = _build(cfg, place, start)
    streaming.prime_lazy_carriers(whole, cfg)
    for live in steps:
        step(whole, live)
    want = {name: _numpy(value) for name, value in take(whole).items()}
    if frames is not None:
        frames.append(_written(whole, cfg))
    del whole
    cp.get_default_memory_pool().free_all_blocks()

    state = _build(cfg, place, start)
    tiled = _in_tiles(state, cfg, tile)
    behind = _work_ahead_of_every_step(monkeypatch, lambda: tiled._run)
    for count, live in enumerate(steps):
        if count == stop:
            tiled._run.drain()
            state, tiled = _taken_up_again(cfg, place, start, tiled, tile)
            behind.clear()
        tiled(state, live)
    tiled._run.drain()
    assert len(behind) == 2, "no work stood ahead of the steps"
    assert stop or tiled._run._tables_arrive.done, "the later steps still wait for the card after every window"
    if frames is not None:
        frames.append(_written(state, cfg, tiled))
    return want, {name: _numpy(value) for name, value in tiled.store.items()}


def differing(want, got):
    """The carriers whose words differ.  The chemistry's mass ledger sums cells in another order: twelve digits."""
    assert set(want) == set(got)
    ledger = "state/chemdiag_ledger_"
    scale = 2e-12 * max([1.0, *(np.abs(want[name]).max() for name in want if name.startswith(ledger))])
    return sorted(name for name in want if want[name].tobytes() != got[name].tobytes()
                  and not (name.startswith(ledger) and np.allclose(got[name], want[name], rtol=2e-12, atol=scale)))


@_passes(CASES)
def test_tiles_give_the_words_of_the_whole_domain(case, mode, monkeypatch):
    options, place, start, environment = CASES[case]
    _switches(monkeypatch, environment, mode)
    assert differing(*both_ways(monkeypatch, options, place, start, LENGTHS.get(case), TILES.get(case, TILE))) == []


@_passes(CASES, [
    "Grell-Devenyi, cloud averages", "lightning under Grell-Freitas", "prescribed surface fluxes", "a moving domain"])
def test_a_run_in_tiles_goes_on_where_another_one_stopped(case, mode, monkeypatch):
    """The domain's clocks and marks are in what a stopped run leaves; its frame is the whole domain's."""
    options, place, start, environment = CASES[case]
    _switches(monkeypatch, environment, mode)
    frames = []
    assert differing(*both_ways(monkeypatch, options, place, start, stop=3, frames=frames)) == []
    whole, tiled = frames
    assert differing(whole, tiled) == []


def _two_cards():
    """The first card named twice, or the two that GPUWM_TEST_SPLIT_CARDS names."""
    import os

    return tuple(int(card) for card in os.environ.get("GPUWM_TEST_SPLIT_CARDS", "0,0").split(","))


def _over_streaming_cards(state, cfg, tile=TILE):
    """The domain in tiles in host memory, half of them stepped by each of two cards."""
    from dataclasses import replace

    from gpuwm.core import streaming

    options = streaming.StreamingOptions(mode="on", tile_nx=tile[0], tile_ny=tile[1], nbuffers=2, halo=None,
                                         store="host", write_mode="shadow")
    decision = replace(streaming.decide(cfg, options), cards=_two_cards())
    streamed = streaming.make_stepper(state, cfg, options, decision=decision,
                                      build=streaming.standalone_domain_builder(grid_id=cfg.grid_id))
    assert [len(run.specs) for run in streamed._run.runs] == [2, 2]
    return streamed


def _in_halves(state, cfg, boundaries=None, clock=None):
    """The domain split over two cards.  One card holds both halves here, or GPUWM_TEST_SPLIT_CARDS names two."""
    from types import SimpleNamespace

    from gpuwm.core import streaming
    from gpuwm.core.devices import DeviceOptions
    from tilestream import driver, gather, physics_inventory

    streaming.prime_lazy_carriers(state, cfg)
    bundle = SimpleNamespace(
        store={name: gather.pinned_copy(value) for name, value in streaming.streamed_store_inventory()(state).items()},
        geography=driver.geography_store(state, host=True), scalars=physics_inventory.carrier_scalars(state),
        boundaries=boundaries, template=state)
    options = DeviceOptions(count=2, ids=_two_cards())
    split = streaming.ranked_domain_builder(bundle, clock=clock, options=options)(
        None, cfg, streaming.ranked_decision(cfg, options))
    assert len(split.tiled_run.tiles) == 2
    return split, bundle.store


@_passes(CASES, [
    "Grell-Freitas, cloud averages", "Grell-Devenyi, cloud averages", "lightning potential",
    "lightning under Grell-Freitas", "SSiB", "prescribed surface fluxes", "a moving domain",
    "Grell 3D across the domain's edge", "Grell 3D across the domain's edge, spread over nine cells"])
def test_two_halves_give_the_words_of_the_whole_domain(case, mode, monkeypatch):
    """The clocks, series and marks of the domain on every card of a split."""
    import cupy as cp

    from gpuwm.core import streaming
    from gpuwm.core.dycore import step

    options, place, start, environment = CASES[case]
    _switches(monkeypatch, environment, mode)
    cfg = _config(options)
    whole = _build(cfg, place, start)
    streaming.prime_lazy_carriers(whole, cfg)
    for _ in range(STEPS):
        step(whole, cfg)
    want = {name: _numpy(value) for name, value in streaming.streamed_store_inventory()(whole).items()}
    del whole
    cp.get_default_memory_pool().free_all_blocks()
    state = _build(cfg, place, start)
    split, store = _in_halves(state, cfg)
    try:
        for _ in range(STEPS):
            split(None, cfg)
        split.tiled_run.drain()
        assert differing(want, {name: _numpy(value) for name, value in store.items()}) == []
    finally:
        split.tiled_run.close()


def _counts_calls(scheme):
    scheme.calls = getattr(scheme, "calls", 0) + 1


def _keeps_its_latitude(scheme):
    import cupy as cp

    if not hasattr(scheme, "season"):
        scheme.season = cp.asarray(np.deg2rad(_numpy(scheme.latitude_deg)).astype(np.float32))


def _advances_a_word(scheme):
    import cupy as cp

    if not hasattr(scheme, "forcing"):
        scheme.forcing = cp.zeros(3, cp.float32)
    scheme.forcing += 1


@pytest.mark.parametrize("scheme, name", [
    (_counts_calls, "calls"), (_keeps_its_latitude, "season"), (_advances_a_word, "forcing")])
def test_a_scheme_that_keeps_something_on_a_tile_stops_by_its_name(scheme, name, monkeypatch, capsys):
    """A count, a latitude plane or a word on the card that nothing carries for the domain.

    A user's run stops for the plane, which a later window reads in place of its own.  For the count and the word it
    says so and goes on.
    """
    from gpuwm.core.physics import PhysicsDriver
    from gpuwm.core.streaming import StreamingRefused

    compute = PhysicsDriver.compute

    def with_the_scheme(self, *args, **kwargs):
        scheme(self.radiation_callable)
        return compute(self, *args, **kwargs)

    cfg = _config(NOAH)
    def two_steps():
        state = _build(cfg, None, None)
        tiled = _in_tiles(state, cfg)
        with monkeypatch.context() as on_the_tiles:
            on_the_tiles.setattr(PhysicsDriver, "compute", with_the_scheme)
            # An array of a scheme must stand on the restart's list; this one does.
            on_the_tiles.setattr("gpuwm.io.restart._callable_state_check", lambda *args, **kwargs: None)
            for _ in range(2):
                tiled(state, cfg)
        tiled._run.drain()
        return capsys.readouterr().out

    name = f"{type(_build(cfg, None, None).physics.radiation_callable).__name__}.{name}"
    stops = pytest.raises(StreamingRefused, match=f"keeps {name} from one part of the domain to the next")
    monkeypatch.setenv("GPUWM_TILES_KEPT", "stop")
    with stops:
        two_steps()
    monkeypatch.setenv("GPUWM_TILES_KEPT", "allow")
    assert f"keeps {name} from" in two_steps()
    monkeypatch.delenv("GPUWM_TILES_KEPT")
    if scheme is _keeps_its_latitude:
        with stops:
            two_steps()
    else:
        assert two_steps().count(f"note: [tiles] a step changes {name} on a tile") == 1


@_passes(FORCED_CASES)
def test_tiles_give_the_words_of_the_whole_domain_with_its_forcing(case, mode, monkeypatch):
    """Over two intervals of the forcing."""
    import cupy as cp

    from gpuwm.core import streaming
    from gpuwm.core.dycore import step
    from gpuwm.ingest.lateral_bc import (
        attach_lateral_boundaries, bind_lateral_boundary_clock, build_state_lateral_boundaries)
    from tilestream import physics_inventory
    from tilestream import test_join as join

    options, place, environment = FORCED_CASES[case]
    _switches(monkeypatch, environment, mode)
    if place is _smoky:
        _fires(monkeypatch)
    cfg = join.join_cfg(**{"nx": NX, "ny": NY, **options})
    if environment == {} and mode == "fast":
        assert physics_inventory._standalone_transfers(cfg, severe=True), "not the nest's own transfer list"
    interval = STEPS / 2 * cfg.dt
    # Three states that differ, one per edge of the two intervals.
    ends = [_build(cfg, place, None, seed=join.SEED + k) for k in range(3)]
    edges = build_state_lateral_boundaries(
        ends, [k * interval for k in range(3)], spec_bdy_width=cfg.spec_bdy_width, spec_zone=cfg.spec_zone,
        relax_zone=cfg.relax_zone)
    del ends

    def domain():
        cp.get_default_memory_pool().free_all_blocks()
        state = _build(cfg, place, None, seed=join.SEED)
        attach_lateral_boundaries(state, edges)
        clock = join.bound_lbc_clock(cfg, nsteps=STEPS, lbc_interval_seconds=interval)
        bind_lateral_boundary_clock(state, clock)
        return state, clock

    whole, clock = domain()
    streaming.prime_lazy_carriers(whole, cfg)
    join._drive(step, whole, cfg, clock, STEPS)
    want = {name: _numpy(value) for name, value in streaming.streamed_store_inventory()(whole).items()}
    if place is _dry_and_windy and cfg.aer_opt in (2, 3):
        depth = _numpy(whole.chem.gocart_optics_tauaer)
        dusty = (depth[0] > 1.0e-9) & (depth[3] > 1.0e-9)
        assert (dusty.any(0) & ~dusty.all(0)).any(), "no column has dust in some layers and not in others"
    del whole
    assert place is not _thin_ice or _the_ice_is_gone(want), "the case melted no ice"
    for given_off in {_dry_and_windy: ("edust",), _smoky: ("fire_emitted_mass", "plume_top")}.get(place, ()):
        cells = want[f"state/chemdiag_{given_off}"].reshape(-1, NY, NX).max(0) > 0
        assert all(part.any() for half in np.array_split(cells, 2) for part in np.array_split(half, 2, axis=1)), given_off

    state, clock = domain()
    tiled = streaming.make_stepper(state, cfg, streaming.StreamingOptions(
        mode="on", tile_nx=TILE[0], tile_ny=TILE[1], nbuffers=2, halo=None, store="host"),
        build=streaming.standalone_domain_builder(grid_id=cfg.grid_id))
    assert len(tiled._run.specs) > len(tiled._run.tiles)
    behind = _work_ahead_of_every_step(monkeypatch, lambda: tiled._run)
    join._drive(tiled, state, cfg, clock, STEPS)
    tiled._run.drain()
    assert len(behind) == 2, "no work stood ahead of the steps"
    assert tiled._run._tables_arrive.done, "the later steps still wait for the card after every window"
    assert differing(want, {name: _numpy(value) for name, value in tiled.store.items()}) == []
    if getattr(cfg, "chem_sets", ""):
        from tilestream import chem_windows as places
        placed = {*places.OF_THE_WINDOW, *places.OF_THE_STEP, *places.EVERYWHERE_THE_SAME}
        assert sorted(set(vars(tiled._run.tiles[0].chem)) - placed) == []


ONCE = {
    "legacy": dict(NOAH, **LEGACY),
    "RRTMGP, Thompson": NOAH,
    "RRTMGP, Morrison": dict(NOAH, mp_physics=10),
    "RRTMGP, WSM6": dict(NOAH, mp_physics=6),
    "RRTM and Dudhia": dict(NOAH, ra_lw_physics=1, ra_sw_physics=1),
    "RRTM and RRTMGP": dict(NOAH, ra_lw_physics=1),
}


@pytest.fixture
def parts(monkeypatch):
    """``(window, columns computed, columns held)`` of every radiation call that asked for its part."""
    from tilestream import window_bands

    seen, part_of = [], window_bands.Group.part

    def part(self, key=None):
        answer = part_of(self, key)
        seen.append((self.bands.window_index(), answer.width * answer.height, answer.need[2] * answer.need[3]))
        return answer

    monkeypatch.setattr(window_bands.Group, "part", part)
    # Whatever a window has not computed is NaN until it arrives.
    monkeypatch.setattr(window_bands, "PROOF", True)
    return seen


@pytest.mark.parametrize("mode", ["fast", "strict"])
@pytest.mark.parametrize("scheme", ONCE)
def test_a_radiation_column_is_computed_once(scheme, mode, monkeypatch, parts):
    _switches(monkeypatch, None, mode)
    assert differing(*both_ways(monkeypatch, ONCE[scheme])) == []
    assert [window for window, *_ in parts] == [0, 1, 2, 3] * (len(parts) // 4) and parts
    computed, held = (sum(row[i] for row in parts) for i in (1, 2))
    assert computed < 0.8 * held
    assert all((one == all_) == (window == 0) for window, one, all_ in parts)

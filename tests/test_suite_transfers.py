"""What a main domain in tiles sends each step (tilestream.suite_transfers), on the processor.

A numpy domain is stepped in two windows with ONE buffer, so every window finds the other's words in it.  Its step does
to each class of carrier what the row says the suite does; the store a reader sees must be the one that sends
everything gives.
"""
from dataclasses import MISSING, fields
from types import SimpleNamespace as NS

import numpy as np
import pytest

from gpuwm.config import RunConfig
from gpuwm.core import regional_speed as speed
from gpuwm.core import streaming
from tilestream import physics_inventory as pi
from tilestream import suite_transfers as suites


@pytest.fixture
def cfg(monkeypatch):
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.delenv("GPUWM_WRF_EXACT", raising=False)
    monkeypatch.setattr(speed, "_mode_now", lambda: "fast")
    monkeypatch.setattr(speed, "_adjoint_attached", lambda: False)
    return RunConfig(
        nx=700, ny=630, nz=49, ztop=20000., dx=3000., dy=3000., dt=15., run_seconds=3600., moist=True, specified=True,
        use_theta_m=0, km_opt=4, mp_physics=28, thompson_version="wrf_39_noaa", thompson_fork_snow_fall="wrf_39_noaa",
        mp_zero_out=2, mp_zero_out_all=1, sf_sfclay_physics=5, mynn_sfclay_variant="gsl_wrf39", bl_pbl_physics=5,
        bl_mynn_version="gsd_41", bl_mynn_mixlength=2, scalar_pblmix=1, sf_surface_physics=3, num_soil_layers=9,
        mosaic_lu=1, mosaic_soil=1, fractional_seaice=1, sf_lake_physics=1, ra_lw_physics=4, ra_sw_physics=4,
        ra_rrtmg_variant="rrtmg_legacy", wrf_rrtmg_compatibility="wrf-rrtmg-4-4-legacy-v1", radt=1., swint_opt=1,
        aer_opt=3, alb_sol=1, gwd_opt=3, nwp_diagnostics=1, uh_layers=1, ra_call_offset=-1)


def classes(row):
    return {name: getattr(row, name) for name in
            ("written", "radii", "ringed", "reflectivity", "radiation", "held", "fixed", "idle", "zero")}


@pytest.mark.parametrize("row", suites.SUITES, ids=lambda row: row.name)
def test_a_carrier_is_in_one_class_only(row):
    seen = {}
    for name, members in classes(row).items():
        for member in members:
            assert member not in seen, (member, name, seen[member])
            seen[member] = name


def test_the_hrrr_suite_has_its_row(cfg):
    assert suites.suite_for(cfg) is suites.HRRR_V4


def test_a_setting_nobody_read_for_the_row_sends_everything(cfg):
    row, asked = suites.HRRR_V4, 0
    for f in fields(RunConfig):
        if f.name in suites.FREE or row.settings.get(f.name, ()) is None:
            continue
        # Only the lookup is asked: the value need not be one a run may have.
        odd = object.__new__(RunConfig)
        for other in fields(RunConfig):
            object.__setattr__(odd, other.name, getattr(cfg, other.name))
        object.__setattr__(odd, f.name, "another value")
        assert suites.not_for(row, odd) == [f.name]
        asked += 1
    assert asked > 700


@pytest.mark.parametrize("change", [dict(cu_physics=3), dict(mp_physics=8, thompson_version="wrf_461"),
                                    dict(sf_surface_physics=2, num_soil_layers=4), dict(bl_mynn_version="wrf_461"),
                                    dict(bldt=5.0), dict(swint_opt=0), dict(nested=True)])
def test_another_suite_has_no_row(cfg, change):
    values = {f.name: getattr(cfg, f.name) for f in fields(RunConfig)}
    values.update(change)
    other = object.__new__(RunConfig)
    for name, value in values.items():
        object.__setattr__(other, name, value)
    assert suites.suite_for(other) is None


def test_the_sea_update_keeps_the_row_and_adds_what_it_touches(cfg):
    """sst_update = 1 sent every field in every step, and before that was held in tiles."""
    from dataclasses import replace

    from gpuwm.core import sea_windows
    assert sea_windows.moved_by(cfg) == frozenset()
    given = replace(cfg, sst_update=1, surface_analysis="manifest.json")
    touched = sea_windows.moved_by(given)
    assert {"fields/sst", "fields/xice", "fields/tsk", "fields/tslb"} <= touched
    row = suites.suite_for(given)
    assert row.name == suites.HRRR_V4.name
    for name, members in classes(row).items():
        assert members == classes(suites.HRRR_V4)[name] - touched, name


@pytest.mark.parametrize("mode", ["strict", "exact", "3.0.12", "adjoint"])
def test_the_proof_modes_send_everything(cfg, monkeypatch, mode):
    if mode == "strict":
        monkeypatch.setattr(speed, "_mode_now", lambda: "strict")
    if mode == "exact":
        monkeypatch.setenv("GPUWM_WRF_EXACT", "1")
    if mode == "3.0.12":
        monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "0")
    if mode == "adjoint":
        monkeypatch.setattr(speed, "_adjoint_attached", lambda: True)
    assert suites.suite_for(cfg) is None


class Domain:
    """Two windows of four cells over a store of eight, one buffer."""

    OTHER = ("state/thp", "fields/tsk")

    def __init__(self, cfg, take, seed=3):
        rng = np.random.default_rng(seed)
        row = suites.HRRR_V4
        self.row, self.cfg, self.take = row, cfg, take
        names = sorted(set().union(*classes(row).values()) | set(self.OTHER))
        self.store = {n: (np.zeros(8, "f4") if n in row.zero else rng.random(8, dtype="f4")) for n in names}
        self.buffer = {n: np.full(4, np.nan, "f4") for n in names}
        driver = NS(eclipse=None, surface_pbl_due_override=None, call_counts={"radiation": 0}, radt_minutes=cfg.radt,
                    swint=object(), mynn_sfclay_sea_result=object())
        self.tile = NS(physics=driver, domain_start_offset=0.0)
        self.run = NS(tiles=[self.tile], store=self.store, pre_step_hook=None)
        self.n = 0
        self.moved = []

    def scalars(self):
        return {"elapsed_seconds": self.n * self.cfg.dt, "domain_start_offset": 0.0,
                "call_counts": {"radiation": self.calls},
                "carriers": {name: {"source": "radiation"} for name in ("glw", "swdown", "gsw")}}

    calls = 0

    def step(self, reader):
        radiation = suites.radiation_due(self.run, self.cfg, {}, self.scalars())[0]
        old = {n: v.copy() for n, v in self.store.items()}
        sweep = (self.take.sweep(self.run, self.cfg, None, self.scalars(), publish_ephemeral=reader)
                 if self.take is not None else None)
        if sweep is not None:
            sweep.__enter__()
        up = down = 0
        for lo in (0, 4):
            window = slice(lo, lo + 4)
            src, dst = dict(old), dict(self.buffer)
            self.tile.physics.call_counts["radiation"] = self.calls
            if self.take is not None:
                self.take.select_transfers("gather", self.tile, src, dst, None)
            edge = self.take.edge_only if self.take is not None else frozenset()
            for n in dst:
                if n in edge:
                    ring = 0 if lo == 0 else 3
                    dst[n][ring] = src[n][window][ring]
                else:
                    dst[n][...] = src[n][window]
            up += len(set(dst) - edge)
            if self.take is not None:
                for n in self.take.zeros or ():
                    if self.take.inputs:
                        self.buffer[n][...] = 0.0
            self.physics(self.buffer, radiation, lo)
            src, dst = dict(self.buffer), dict(self.store)
            if self.take is not None:
                self.take.select_transfers("scatter", self.tile, src, dst, None)
            for n in src:
                dst[n][window] = src[n]
            down += len(src)
        if sweep is not None:
            sweep.__exit__(None, None, None)
        self.calls += int(radiation)
        self.n += 1
        self.moved.append((up, down))

    def physics(self, b, radiation, lo):
        row, t = self.row, b["state/thp"]
        if radiation:
            self.tile.physics.call_counts["radiation"] += 1
            size = sum(b[n] for n in sorted(row.radii))
            for n in sorted(row.radiation | row.held):
                b[n][...] = t * 0.5 + size
        warm = sum(b[n] for n in sorted(row.held | row.fixed | row.zero))
        for i, n in enumerate(sorted(row.written)):
            b[n][...] = np.sin(t * (i + 1)) + warm
        t[...] = np.cos(t) + 1e-3 * warm + 1e-3 * sum(b[n] for n in sorted(row.written))
        # Made anew but for the ring, whose words the step reads.
        for i, n in enumerate(sorted(row.ringed | row.reflectivity)):
            b[n][slice(1, 4) if lo == 0 else slice(0, 3)] = np.tanh(t[slice(1, 4) if lo == 0 else slice(0, 3)] + i)
            t[...] += 1e-3 * b[n]
        b["fields/tsk"][...] = 0.9 * b["fields/tsk"] + 0.1 * t
        # The specified ring (cells 0 and 7 of the domain) keeps its particle sizes.
        inner = slice(1, 4) if lo == 0 else slice(0, 3)
        for i, n in enumerate(sorted(row.radii)):
            b[n][inner] = 1.0 + i + np.abs(t[inner])


@pytest.fixture(params=["0", "1"], ids=["whole", "edge"])
def pair(cfg, monkeypatch, request):
    monkeypatch.setenv("GPUWM_WINDOW_EDGE_FIELDS", request.param)
    # The zero fill of a real buffer is a card's memset; the numpy domain does it itself.
    def prune(self, direction, tile, src, dst, stream):
        skip = self.inputs if direction == "gather" else self.outputs
        if skip and direction == "scatter" and tile.physics.call_counts["radiation"] == self.radiation_count:
            skip = skip | self.rad_held_out
        for key in skip:
            src.pop(key, None), dst.pop(key, None)
    monkeypatch.setattr(pi.StepInventory, "select_transfers", prune)
    return Domain(cfg, None), Domain(cfg, suites.SuiteInventory(dict))


READERS = {"every step": lambda n: True, "every third": lambda n: n % 3 == 0, "the last": lambda n: n == 23}


@pytest.mark.parametrize("name", READERS)
def test_a_reader_finds_the_store_of_the_run_that_sends_everything(pair, name):
    whole, short = pair
    for n in range(24):
        whole.step(True)
        short.step(READERS[name](n))
        behind = short.take.behind
        assert bool(behind) == (n > 0 and not READERS[name](n))
        for key in whole.store:
            if key not in behind:
                np.testing.assert_array_equal(short.store[key].view("u4"), whole.store[key].view("u4"), key)
    assert whole.calls == short.calls >= 6
    # The first step sends everything, an ordinary one a fraction of it.
    assert short.moved[0] == whole.moved[0]
    up, down = min(m[0] for m in short.moved), min(m[1] for m in short.moved)
    assert up < 0.35 * whole.moved[0][0]
    assert name == "every step" or down < 0.1 * whole.moved[0][1]


@pytest.mark.parametrize("frame", [False, True])
def test_a_step_that_makes_no_reflectivity_leaves_the_last_frame_s_alone(pair, frame, monkeypatch):
    monkeypatch.setenv("GPUWM_WINDOW_EDGE_FIELDS", "1")
    _, short = pair
    short.cfg = short.cfg.__class__(**{f.name: getattr(short.cfg, f.name) for f in fields(RunConfig)
                                       if f.init and f.name != "nwp_diagnostics"}, nwp_diagnostics=0)
    assert suites.suite_for(short.cfg) is suites.HRRR_V4
    take, name = short.take, pi.REFL_KEY
    take.whole_step_made, take.zeros = True, frozenset()
    short.n = 5
    with take.sweep(short.run, short.cfg, None, short.scalars(), refl_due=frame, publish_ephemeral=True):
        assert (name in take.inputs) == (name in take.outputs) == (not frame)
        assert (name in take.edge_only) == frame
        assert "acoustic/ww_pp" in take.edge_only - take.inputs - take.outputs


def test_a_resume_sends_everything_once(pair):
    _, short = pair
    for n in range(3):
        short.step(False)
    assert short.take.behind
    short.take.invalidate()
    assert not short.take.behind
    short.step(True)
    assert short.moved[-1] == short.moved[0] != short.moved[1]


def test_a_radiation_call_nobody_expected_stops_the_run(pair):
    _, short = pair
    short.step(False), short.step(False)
    assert suites.radiation_due(short.run, short.cfg, {}, short.scalars()) == (False, True)
    short.n -= 1
    kept = short.physics
    short.physics = lambda b, radiation, lo: kept(b, True, lo)
    short.take.behind = short.row.radii
    with pytest.raises(RuntimeError, match="radiation call came at a step"):
        short.step(False)


def test_a_zero_that_is_not_zero_is_sent(pair):
    _, short = pair
    short.store[sorted(short.row.zero)[0]][5] = -0.0
    short.step(False)
    assert short.take.zeros == frozenset()


def test_a_store_that_is_behind_hands_out_no_old_field():
    store = {"state/thp": np.ones(2), "state/p": np.zeros(2)}
    view = streaming.StoreBehind(store, frozenset({"state/p"}))
    assert view["state/thp"] is store["state/thp"] and "state/p" in view and view.get("state/p") is None
    for read in (lambda: view["state/p"], lambda: dict(view), lambda: view.items(), lambda: view.values(),
                 lambda: {**view}, view.copy):
        with pytest.raises(streaming.StreamingRefused, match="state/p"):
            read()


def test_a_frame_a_checkpoint_and_the_end_are_readers():
    def clock(**rings):
        ask = dict(history_rings_within_step=False, restart_rings_within_step=False, stops_within_step=False)
        ask.update(rings)
        return NS(**{name: (lambda value=value: value) for name, value in ask.items()})
    assert not streaming.store_reader_follows(clock(), others=False)
    assert streaming.store_reader_follows(clock(), others=True)
    for name in ("history_rings_within_step", "restart_rings_within_step", "stops_within_step"):
        assert streaming.store_reader_follows(clock(**{name: True}), others=False)


def test_the_clock_says_before_the_step_what_it_says_behind_it():
    from gpuwm.core.clock import DomainClock
    spec = NS(step_ticks=15, start_ticks=0, dfi_start_ticks=0, restart_ticks=70, restart_round_ticks=15)
    at = NS(spec=spec, step_ticks=15, dfi_start_ticks=0, ticks=0, run_ticks=300)
    rung = 0
    while at.ticks < 300:
        said = DomainClock.restart_rings_within_step(at), DomainClock.stops_within_step(at)
        at.ticks += 15
        assert said == (DomainClock.restart_due(at), at.ticks >= at.run_ticks)
        rung += said[0]
    assert rung == 4


def test_a_check_that_did_not_see_the_kept_fields_is_made_again():
    stepper = NS(inventory_fn=NS(behind=frozenset({"state/p"})))
    seen = NS(coverage={"road": "each window was scanned on the card"})
    assert not streaming.check_again(stepper, seen)
    assert streaming.check_again(stepper, NS(coverage={"seconds": 1.0}))
    assert not streaming.check_again(NS(inventory_fn=NS(behind=frozenset())), NS(coverage={}))
    assert not streaming.check_again(None, NS())


def test_the_defaults_are_read_from_the_class():
    required = [f.name for f in fields(RunConfig) if f.default is MISSING and f.default_factory is MISSING]
    assert set(required) <= suites.FREE
    unknown = suites.FREE - {f.name for f in fields(RunConfig)}
    assert not unknown, unknown

def test_without_the_edge_switch_the_two_full_volumes_still_travel(pair, monkeypatch):
    monkeypatch.delenv("GPUWM_WINDOW_EDGE_FIELDS", raising=False)
    _, short = pair
    take = short.take
    take.whole_step_made, take.zeros = True, frozenset()
    short.n = 5
    with take.sweep(short.run, short.cfg, None, short.scalars(), publish_ephemeral=False):
        assert not take.edge_only
        assert not ({"acoustic/ww_pp", pi.REFL_KEY} & (take.inputs | take.outputs))


@pytest.mark.parametrize("owner", ["_outer_domain_step", "_card", "ranked"])
def test_a_separate_ring_owner_keeps_the_full_gather(pair, owner, monkeypatch):
    monkeypatch.setenv("GPUWM_WINDOW_EDGE_FIELDS", "1")
    _, short = pair
    setattr(short.run, owner, True)
    take = short.take
    take.whole_step_made, take.zeros = True, frozenset()
    short.n = 5
    with take.sweep(short.run, short.cfg, None, short.scalars(), publish_ephemeral=False):
        assert not take.edge_only
        assert not ({"acoustic/ww_pp", pi.REFL_KEY} & (take.inputs | take.outputs))

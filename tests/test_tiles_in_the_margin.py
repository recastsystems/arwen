"""A main domain that has no other road may run in tiles on all of the card's free memory, and says so."""
from __future__ import annotations

import sys
from contextlib import nullcontext
from dataclasses import replace
from datetime import datetime
from types import SimpleNamespace

import pytest

from gpuwm.config import RunConfig
from gpuwm.core import preflight, regional_speed, streaming
from gpuwm.core.mynn_pbl_scratch import mynn_pricing_memory
from gpuwm.experiment import experiment_from_run_config
from gpuwm.physics_compat import single_domain_runtime_switches

PROFILE = replace(preflight.MEASURED_LOCAL_MEMORY_PROFILE, multiprocessor_count=84, compile_platform=("120", "13.4.92"))
NEW, OLD = "thompson-mp8-mynn-mynn-ruc-rte-rrtmgp-v1", "thompson-mp8-ysu-mm5-noah-rrtmg-legacy-v1"


@pytest.fixture(autouse=True)
def as_a_run_door(monkeypatch):
    monkeypatch.setattr(streaming, "_host_total_bytes", lambda: 128 << 30)
    monkeypatch.setattr(preflight, "host_available_bytes", lambda *a, **k: 120 << 30)
    for name in ("GPUWM_NUMERICS", "GPUWM_WRF_EXACT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(regional_speed.FAST_DEFAULTS_ENV, "1")


def asked(profile, nx, ny, nz, free_mib, price=False, card=PROFILE, total_mib=16303, run={}, **tiles):
    switches = {k: v for k, v in single_domain_runtime_switches(profile).items() if k not in ("nx", "ny", "nz")}
    size = dict(nx=nx, ny=ny, nz=nz, dx=3000.0, dy=3000.0, ztop=20000.0, dt=15.0, run_seconds=3600.0, moist=True,
                specified=True)
    exp = experiment_from_run_config(RunConfig(**{**size, **{k: v for k, v in switches.items() if k not in size}, **run}),
                                     datetime(2023, 3, 31, 18))
    exp = replace(exp, vertical=replace(exp.vertical, p_top=5000.0),
                  tiles=streaming.StreamingOptions(**{"mode": "auto", **tiles}))
    machine = streaming.planner_machine(vram_bytes=free_mib << 20, name="test", device_profile=card)
    options = streaming.options_for_domain(exp.root, exp.tiles)
    with mynn_pricing_memory(total_bytes=total_mib << 20, free_bytes=free_mib << 20):
        estimate = streaming.cold_single_domain_admission(exp, machine=machine, options=options)
        found = streaming.cold_single_domain_decision(exp, machine=machine, options=options, estimate=estimate)
        if price == "door":                 # what the run asks for before it builds them
            return found, streaming.lone_tiles_price(
                exp.root.run, options, found, machine=machine, resident_estimate=estimate)
        return found if not price else streaming.streamed_envelope(
            exp.root.run, options, machine=machine, decision=found, resident_estimate=estimate)


@pytest.mark.parametrize("profile, nx, ny, nz", [(NEW, 200, 160, 300), (OLD, 300, 300, 300)])
def test_auto_uses_all_of_the_free_card_where_nothing_else_fits(profile, nx, ny, nz):
    """Both were refused with 8,000 MiB free, and ``--tiles on`` planned them."""
    found = asked(profile, nx, ny, nz, 8000)
    assert found.stream and found.detail["margin_budget_bytes"] == 8000 << 20
    assert found.resident_bytes <= 8000 << 20 and found.redundancy <= 4.0
    assert "kept back for other programs" in found.explain() and "can stop it. Steps in many tiles are slow" in found.explain()
    priced = asked(profile, nx, ny, nz, 8000, price=True)       # what gpuwm check prints
    assert "kept back for other programs" in priced.summary() and priced.tile_nx == found.tile_nx
    # What the terminal shows at the start; the plan's own sentence stays in the records.
    for told in (found, replace(found, detail={**found.detail, "buffer_shortfall_bytes": 1 << 30})):
        line = streaming.tiles_in_plain_words({1: told})
        assert "kept back for other programs. A program that takes memory of this card can stop it" in line
    on = asked(profile, nx, ny, nz, 8000, mode="on", store="host")
    assert (found.tile_nx, found.tile_ny, found.nbuffers) == (on.tile_nx, on.tile_ny, on.nbuffers)


@pytest.mark.parametrize("profile, nx, ny, nz, free", [(OLD, 200, 160, 49, 8000), (OLD, 200, 160, 200, 8000),
                                                       (NEW, 200, 160, 200, 12000), (NEW, 200, 160, 300, 12000)])
def test_a_domain_with_a_road_is_never_asked(monkeypatch, profile, nx, ny, nz, free):
    monkeypatch.setattr(streaming, "_tiles_in_the_margin", lambda *a: pytest.fail("asked although a road was there"))
    found = asked(profile, nx, ny, nz, free)
    assert "margin_budget_bytes" not in found.detail
    assert "kept back" not in (streaming.tiles_in_plain_words({1: found}) or "")


RRTM = "wsm6-ysu-mm5-ssib-rrtm-dudhia-v1"


def as_it_was(monkeypatch):
    """The search by time ends at 32 windows, and tiles of the usual share are never weighed against all of the card."""
    from tilestream import autoplan
    monkeypatch.setattr(autoplan, "MANY_WINDOWS", (33, 32))
    monkeypatch.setattr(streaming, "CLEARLY_LESS_WORK", 0.0)


def test_more_free_memory_never_means_much_more_work(monkeypatch):
    """The usual share is asked first. With 8,700 MiB free it was given 144 very small tiles, and with 8,500 none at all,
    where all of the card held 48. It holds 40 windows."""
    work, taken = [], []
    for free in range(8500, 9300, 200):
        found = asked(RRTM, 500, 500, 129, free)
        work.append(found.redundancy)
        taken.append("margin_budget_bytes" in found.detail)
    assert taken[0] and not taken[-1] and taken == sorted(taken, reverse=True)     # one change of road, no way back
    assert all(later <= 1.1 * earlier for earlier, later in zip(work, work[1:])), work
    told = streaming.tiles_in_plain_words({1: asked(RRTM, 500, 500, 129, 8700)})
    assert "30 tiles" in told and "kept back for other programs. A program that takes memory of this card can stop it" in told
    said = asked(RRTM, 500, 500, 129, 8700).explain()
    assert "has room for 40 small tiles" in said and "9% less time a step" in said
    as_it_was(monkeypatch)
    before = [asked(RRTM, 500, 500, 129, free).redundancy for free in range(8500, 9300, 200)]
    assert max(later / earlier for earlier, later in zip(before, before[1:])) > 1.3 and max(before) > 1.4 * max(work[1:])


MYNN = "thompson-mp28-mynn-gsd41-mynn-ruc-rrtmg-legacy-v1"
FIXED = dict(zadvect_implicit=1, nwp_diagnostics=1)
ADAPTIVE = dict(FIXED, use_adaptive_time_step=True, target_cfl=2.5, target_hcfl=1.1, max_time_step=36)
EIGHT_GB = dict(card=replace(PROFILE, multiprocessor_count=36), total_mib=8188)


@pytest.mark.parametrize("run, halo, frees, small", [(ADAPTIVE, 24, (5200, 5400, 5600, 5800), 5400), (FIXED, 18, (4900, 5100, 5300, 5500), 5100)])
def test_an_8_gb_card_keeps_large_tiles_with_a_little_more_memory(monkeypatch, run, halo, frees, small):
    """``gpuwm domain --card 8gb --nz 129``, 500 x 500: the adaptive step takes up to 8 sound steps and with them a wider
    halo, so its band of very small tiles lies higher than with a fixed step.  88 and 144 tiles."""
    work = []
    for free in frees:
        found = asked(MYNN, 500, 500, 129, free, run=run, **EIGHT_GB)
        assert found.halo == halo and found.resident_bytes <= free << 20
        work.append(found.redundancy)
    assert all(later <= 1.1 * earlier for earlier, later in zip(work, work[1:])), work
    as_it_was(monkeypatch)
    assert asked(MYNN, 500, 500, 129, small, run=run, **EIGHT_GB).redundancy > 1.4 * work[0]


@pytest.mark.parametrize("run, free", [(ADAPTIVE, 5200), (FIXED, 4900)])
def test_the_door_finds_room_for_the_tiles_it_is_given(run, free):
    """With just the plan's own price free. ``gpuwm run`` beside another program left out what the fast step holds, chose
    other rows for the preparation, came out 11 to 21 MiB higher and refused the run."""
    roomy = asked(MYNN, 500, 500, 129, free, run=run, **EIGHT_GB)
    tight = -(-roomy.resident_bytes >> 20) + 1
    found, price = asked(MYNN, 500, 500, 129, tight, price="door", run=run, **EIGHT_GB)
    assert found.ntiles == roomy.ntiles and "margin_budget_bytes" in found.detail
    assert price.peak_vram_bytes == found.resident_bytes <= tight << 20


def test_a_door_without_a_tiles_table_is_answered_as_before():
    assert not streaming._margin_open(SimpleNamespace(), None, SimpleNamespace(), {})
    assert streaming.lone_tiles_price(SimpleNamespace(), None, streaming.StreamingDecision(False, "whole")) is None


@pytest.mark.slow
@pytest.mark.parametrize("profile, nx, ny, nz, run", [
    (MYNN, 500, 500, 129, ADAPTIVE), (MYNN, 500, 500, 129, FIXED), (RRTM, 500, 500, 129, {}), (OLD, 1156, 924, 79, {}),
    ("wsm6-mynn-mynn-noah-rte-rrtmgp-v1", 400, 400, 200, {})])
def test_no_amount_of_free_memory_brings_clearly_more_work(profile, nx, ny, nz, run):
    """From 12 GiB down to the first refusal in steps of 100 MiB.  Where the plan has an expected time, that is what may
    not grow: with room for two tiles at once a step does more work in less time.  Two tiles at once are taken only where
    they are expected to win by TWO_BUFFER_LEAD, so their time counts with it, as in the plan."""
    from tilestream import autoplan
    plans = []
    for free in range(12288, 3071, -100):
        try:
            found = asked(profile, nx, ny, nz, free, run=run, card=EIGHT_GB["card"], total_mib=12282)
        except autoplan.CannotPlan:
            break
        assert found.stream or all(not more.stream for _, more in plans)           # whole stays whole with more memory
        plans.append((free, found))
    least_work = least_ms = None
    tiled = [(free, found) for free, found in reversed(plans) if found.stream]
    for free, found in tiled:
        ms = found.detail.get("predicted_ms")
        ms = ms and ms * (autoplan.TWO_BUFFER_LEAD if found.nbuffers == 2 else 1.0)
        if ms is not None and least_ms is not None:
            assert ms <= 1.1 * least_ms, (free, ms, least_ms)
        else:
            assert least_work is None or found.redundancy <= 1.1 * least_work, (free, found.redundancy, least_work)
        least_work = min(least_work or found.redundancy, found.redundancy)
        least_ms = min(least_ms or ms, ms) if ms is not None else least_ms
    assert len(tiled) > 10 and least_ms is not None


def test_a_declared_budget_and_a_search_over_sizes_keep_their_refusal():
    from tilestream import autoplan
    with pytest.raises(autoplan.CannotPlan):
        asked(NEW, 200, 160, 300, 8000, vram_budget_bytes=7000 << 20)
    with autoplan.any_fitting_windows():
        try:
            found = asked(NEW, 200, 160, 300, 8000)
        except autoplan.CannotPlan:
            return
        assert "margin_budget_bytes" not in found.detail


def test_a_caller_may_ask_for_a_road_that_leaves_the_margin():
    from tilestream import autoplan
    token = streaming._margin_asked.set(False)
    try:
        with pytest.raises(autoplan.CannotPlan):
            asked(NEW, 200, 160, 300, 8000)
    finally:
        streaming._margin_asked.reset(token)


class Pool:
    def __init__(self, held, limit=0):
        self.held, self.limit = held, limit

    def get_limit(self):
        return self.limit

    def set_limit(self, *, size):
        self.limit = size

    def total_bytes(self):
        return self.held

    def used_bytes(self):
        return self.held

    def free_all_blocks(self):
        pass


class OutOfMemoryError(MemoryError):
    """The name CuPy gives it."""


@pytest.fixture
def card(monkeypatch):
    """A card with 8,000 MiB free at the plan; the plan puts 2,000 MiB beside the pool."""
    state = SimpleNamespace(free=6500 << 20, pool=Pool(0))
    cupy = SimpleNamespace(
        get_default_memory_pool=lambda: state.pool,
        cuda=SimpleNamespace(Device=lambda _card: nullcontext(),
                             get_allocator=lambda: None, set_allocator=lambda _ask: None,
                             runtime=SimpleNamespace(memGetInfo=lambda: (state.free, 16 << 30))))
    monkeypatch.setitem(sys.modules, "cupy", cupy)
    monkeypatch.setattr(streaming, "place_kernel_stack", lambda *a, **k: 0)
    return state


def start():
    decision = streaming.StreamingDecision(True, "test", detail={"margin_budget_bytes": 8000 << 20})
    streaming.limit_tile_pool(streaming.StreamingOptions(mode="auto"), decision, outside_bytes=2000 << 20)
    return streaming.settle_tile_pool()


def test_the_pool_is_held_to_the_plan(card):
    with streaming.tile_pool_scope():
        assert start() == 6000 << 20 == card.pool.limit
    assert card.pool.limit == 0


def test_a_program_that_came_before_the_first_tile_is_named(card):
    card.free = 5000 << 20                  # 1,000 MiB less than the plan leaves the pool
    with pytest.raises(streaming.StreamingRefused, match="another program took at least 0.98 GiB of the graphics card"):
        with streaming.tile_pool_scope():
            start()


def test_a_program_that_comes_later_is_named(card):
    with pytest.raises(streaming.StreamingRefused, match="another program took at least 0.49 GiB.*Close the other program"):
        with streaming.tile_pool_scope():
            start()
            card.pool.held, card.free = 5500 << 20, 0
            raise OutOfMemoryError("Out of memory allocating 700 bytes")


def test_our_own_errors_stay_what_they_are(card):
    with pytest.raises(OutOfMemoryError):   # the pool is at its limit: nobody took anything, the plan was too small
        with streaming.tile_pool_scope():
            start()
            card.pool.held, card.free = 6000 << 20, 0
            raise OutOfMemoryError("Out of memory allocating 700 bytes")
    with pytest.raises(ValueError, match="another thing"):
        with streaming.tile_pool_scope():
            start()
            card.free = 0
            raise ValueError("another thing")


def test_a_run_with_room_to_spare_keeps_its_error(card):
    card.free = 0
    with pytest.raises(OutOfMemoryError):
        with streaming.tile_pool_scope():
            decision = streaming.StreamingDecision(True, "test", detail={})
            streaming.limit_tile_pool(streaming.StreamingOptions(mode="auto"), decision, outside_bytes=2000 << 20)
            raise OutOfMemoryError("Out of memory allocating 700 bytes")

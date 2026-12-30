"""What the card holds after the first step of a domain in tiles, held against the plan's price.

One suite of each kind takes its first step, and three readings are taken:

* what the card's memory pool holds, against the price the plan gives the run, with the pool held to
  that price as a run holds it: a step that needs more stops there;
* the same on the road that keeps its whole domain beside the windows, which holds a copy more;
* the device arrays that span the whole domain, of which there must be none.

A severe nest on a card with room to spare keeps one image of its unchanging setup there on
purpose (``streaming._tile_geography_source``); it is counted apart.

The suites, the domain and the price are those of ``test_tiles_hold_windows.py``.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from test_tiles_hold_windows import (
    BETWEEN_ROADS, MIB, SUITES, config, plan_price, tiles, whole_copy)

pytestmark = pytest.mark.gpu


#: Addresses and sizes of the setup image of the domain that steps, when it has one.
_IMAGE = {}


def on_the_card(cfg):
    """``{shape: bytes}`` of the device arrays that span the whole domain, whoever holds them,
    without the setup image."""
    import gc

    import cupy as cp

    found, seen = {}, set(_IMAGE)
    for value in gc.get_objects():
        if (type(value) is cp.ndarray and value.ndim >= 2 and value.shape[-2] in (cfg.ny, cfg.ny + 1)
                and value.shape[-1] in (cfg.nx, cfg.nx + 1) and value.data.mem.ptr not in seen):
            seen.add(value.data.mem.ptr)
            found[value.shape] = found.get(value.shape, 0) + int(value.data.mem.size)
    return found


@pytest.fixture
def card(monkeypatch):
    import gc

    import cupy as cp

    from gpuwm import numerics
    from gpuwm.core import streaming

    source = streaming._tile_geography_source

    def noted(geography, decision):
        kept = source(geography, decision)
        _IMAGE.update({a.data.mem.ptr: int(a.data.mem.size) for a in (kept or {}).values()
                       if isinstance(a, cp.ndarray)})
        return kept

    _IMAGE.clear()
    monkeypatch.setattr(streaming, "_tile_geography_source", noted)
    monkeypatch.setattr(numerics, "_mode", "fast")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    pool = cp.get_default_memory_pool()
    gc.collect()
    pool.free_all_blocks()
    yield pool
    gc.collect()
    pool.free_all_blocks()


def _domain(cfg):
    """A domain whole on the card with its lateral forcing, on a node as a run holds it."""
    from gpuwm.ingest.lateral_bc import (
        attach_lateral_boundaries, bind_lateral_boundary_clock, build_state_lateral_boundaries)
    from tilestream import harness, test_join as join

    def build(seed):
        return harness.make_physics_state(cfg, seed, geography=harness.make_geography(cfg))[0]

    ends = [build(join.SEED + k) for k in range(2)]
    edges = build_state_lateral_boundaries(
        ends, [0.0, 3600.0], spec_bdy_width=cfg.spec_bdy_width, spec_zone=cfg.spec_zone,
        relax_zone=cfg.relax_zone)
    state = ends[0]
    del ends
    attach_lateral_boundaries(state, edges)
    clock = join.bound_lbc_clock(cfg, nsteps=4, lbc_interval_seconds=3600.0)
    bind_lateral_boundary_clock(state, clock)
    return SimpleNamespace(state=state, clock=clock, parent=None, coupler=None,
                           cfg=SimpleNamespace(run=cfg, grid_id=int(cfg.grid_id)))


def _run_road(node, cfg, decision):
    from gpuwm.core import streaming

    bundle, node.state = streaming.move_domain_to_host(node.state, cfg)
    return streaming.attach_from_store(node, bundle, decision)


def _downscale_road(node, cfg, decision):
    from gpuwm.core import streaming

    streaming.prepare_resident_store(node.state, cfg)
    bundle = streaming.resident_store_bundle(node.state, cfg, release_source=True)
    node.state = streaming.canonical_store_state(bundle, cfg)
    return streaming.make_stepper(node.state, cfg, tiles(), decision=decision,
                                  build=streaming.store_domain_builder(bundle, clock=node.clock))


def _split_downscale_road(node, cfg):
    """``gpuwm downscale --devices 2``, both parts on this card."""
    from gpuwm.core import streaming
    from gpuwm.core.devices import DeviceOptions

    options = DeviceOptions(count=2, ids=(0, 0))
    bundle = streaming.resident_ranked_bundle(node.state, cfg)
    node.state = streaming.canonical_store_state(bundle, cfg)
    return streaming.make_stepper(node.state, cfg, decision=streaming.ranked_decision(cfg, options),
                                  build=streaming.ranked_domain_builder(bundle, clock=node.clock, options=options))


def _keeps_its_domain(node, cfg, decision):
    from gpuwm.core import streaming

    return streaming.make_stepper(node.state, cfg, tiles(), decision=decision,
                                  build=streaming.prepared_domain_builder(node))


#: How a domain that was built whole goes to host memory and gets its windows.
ROADS = {"gpuwm run": _run_road, "gpuwm downscale": _downscale_road}


def _hold_the_pool_as_a_run(cfg, decision):
    """Hold the pool as a run does on a card that gives it just what the plan asks for.

    Without a limit the pool keeps every block it once had, and a legacy RRTMG call takes more
    columns at a time while the card has room for them: 7,114 MiB where the plan says 6,942, for a
    step that also passes in 5,120.
    """
    from dataclasses import replace

    from gpuwm.core import streaming
    from gpuwm.tiles_flags import TilesUse

    options = replace(tiles(), vram_budget_bytes=sum(plan_price(cfg, decision)))
    streaming.limit_tile_pool(options, decision,
                              outside_bytes=TilesUse.of(cfg, options, decision).outside_pool_bytes)


def _first_step(suite, road, pool, held_to_the_plan=False):
    """``(between steps, of that the domain's own, at most, whole-domain arrays, price)`` after the first step.

    The domain's own is what goes when the run does: the lookup tables of every suite this process
    has stepped stay, so readings of two suites differ by the order they came in.
    """
    import gc

    import cupy as cp

    from gpuwm.core import streaming
    from tilestream import test_join as join

    _IMAGE.clear()
    cfg = config(suite)
    decision = streaming.decide(cfg, tiles())
    node = _domain(cfg)
    if held_to_the_plan:
        pool.free_all_blocks()
        _hold_the_pool_as_a_run(cfg, decision)
    stepper = road(node, cfg, decision)
    gc.collect()
    pool.free_all_blocks()
    join._drive(stepper, node.state, cfg, node.clock, 1)
    stepper.tiled_run.drain()
    cp.cuda.runtime.deviceSynchronize()
    most = int(pool.total_bytes())
    gc.collect()
    held = int(pool.used_bytes()) - sum(_IMAGE.values())
    whole = on_the_card(cfg)
    steps, call = plan_price(cfg, decision)
    print(f"{suite}: holds {held / MIB:.0f} MiB, at most {most / MIB:.0f}; price {steps / MIB:.0f} and "
          f"{call / MIB:.0f} for a call; whole copy {whole_copy(cfg) / MIB:.0f}; whole-domain arrays {whole}; "
          f"setup image {sum(_IMAGE.values()) / MIB:.0f}")
    del stepper, node
    _IMAGE.clear()
    gc.collect()
    own = held - int(pool.used_bytes())
    print(f"    the domain's own {own / MIB:.0f} MiB")
    return held, own, most, whole, (steps, call)


_KEPT = {}


def _held_with_its_domain(suite, pool):
    """What a domain holds on the card on the road that keeps it whole beside its windows."""
    if suite not in _KEPT:
        _held, own, _most, whole, _price = _first_step(suite, _keeps_its_domain, pool)
        _KEPT[suite] = own, sum(whole.values())
    return _KEPT[suite]


def test_a_child_split_over_cards_leaves_the_card_it_was_built_on(card):
    from tilestream import test_join as join

    cfg = config(next(iter(SUITES)))
    node = _domain(cfg)
    stepper = _split_downscale_road(node, cfg)
    join._drive(stepper, node.state, cfg, node.clock, 1)
    assert on_the_card(cfg) == {}


@pytest.mark.parametrize("suite", SUITES)
@pytest.mark.parametrize("road", ROADS)
def test_the_first_step_leaves_only_the_windows_on_the_card(suite, road, card):
    from gpuwm.core.streaming import tile_pool_scope

    with tile_pool_scope():
        held, own, most, whole, (steps, call) = _first_step(suite, ROADS[road], card, held_to_the_plan=True)
    assert whole == {}
    assert held <= steps
    assert most <= steps + call
    with_its_domain, copy = _held_with_its_domain(suite, card)
    assert copy >= whole_copy(config(suite))
    assert own <= with_its_domain - whole_copy(config(suite)) + BETWEEN_ROADS

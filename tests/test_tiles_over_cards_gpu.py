"""One domain streamed over several cards, on the cards (tilestream.cards).

Named breakage: the cards' shares of one tile plan, swept from one host store
using a shared ring, must give the one-card sweep byte for byte; a card reading a
neighbour's half-written tile, or a clock stepped twice, changes a carrier.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

cp = pytest.importorskip("cupy")


def _cards():
    try:
        return cp.cuda.runtime.getDeviceCount()
    except Exception:  # noqa: BLE001 - no card on this host
        return 0


@pytest.mark.skipif(_cards() < 1, reason="needs a card")
@pytest.mark.parametrize("devices", [(0, 0), (0, 1)])
def test_several_cards_sweep_one_plan_bit_for_bit(devices):
    """Full-physics domain (radiation every step), 3 steps, 12 tiles:
    the cards' shares of the plan give the one-card sweep's every carrier and
    its clock, byte for byte."""
    if max(devices) >= _cards():
        pytest.skip("needs two cards")
    from tilestream import driver, gather, harness, test_gate
    from tilestream import physics_inventory as physinv
    from tilestream.cards import CardsTiledRun

    cp.cuda.Device(0).use()
    nx, ny, nz, tile_nx, tile_ny, nsteps = 192, 128, 49, 64, 32, 3
    cfg = test_gate.physics_cfg("full fast cadence", nx, ny, nz)
    state, _drv = physinv.default_builder(cfg, harness.DEFAULT_SEED)
    harness.run_steps(state, cfg, 1)
    start = {k: (v.get() if hasattr(v, "get") else np.asarray(v)).copy()
             for k, v in physinv.carrier_inventory(state).items()}
    clock = physinv.carrier_scalars(state)
    del state, _drv
    halo = harness.halo_radius(cfg)

    import threading
    lock = threading.Lock()

    def recorder(seen):
        def hook(_tile, _tspec, index, _stream):
            with lock:
                seen.append(int(index))
        return hook

    def build(store, clock, seen, **extra):
        kw = dict(tile_state_factory=driver.make_physics_tile_state,
                  periodic_x=True, periodic_y=True,
                  inventory_fn=physinv.carrier_inventory, nz=nz, scalars=clock,
                  post_step_hook=recorder(seen))
        if "devices" in extra:
            return CardsTiledRun(store, cfg, tile_nx, tile_ny, halo, 2, host_duplex=True, **kw, **extra)
        return driver.TiledRun(store, cfg, tile_nx, tile_ny, halo, 2,
                               write_mode="shadow", **kw)

    runs = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for name, extra in (("one", {}), ("many", {"devices": devices})):
            store = {k: gather.pinned_copy(v) for k, v in start.items()}
            clock_now = dict(clock)
            seen, observed = [], []
            run = build(store, clock_now, seen, **extra)
            run.observer = recorder(observed)
            report = {}
            try:
                for index in range(nsteps):
                    run.sweep(1, report=report)
                    if index == 1:
                        # An outside reset must invalidate a speculative
                        # first window before the following sweep.
                        run.store["state/qv"][...] *= np.float32(0.5)
                final = {k: np.array(v) for k, v in run.store.items()}
            finally:
                run.close()
            runs[name] = (final, clock_now, sorted(seen), sorted(observed), report)
    one, one_clock, one_seen, one_observed, _ = runs["one"]
    many, many_clock, many_seen, many_observed, report = runs["many"]
    assert report["tiles"] == 12 and report["tiles_per_card"] == [6, 6]
    assert report["write_mode"] == "ring" and report["overlap"] == ["on", "on"]
    assert report["duplex"] == [True, True]
    assert report["prefetched"] == [True, True]
    assert report["copy_home_seconds"] == report["second_store_bytes"] == 0
    assert 0 < report["ring_bytes"] < sum(a.nbytes for a in one.values())
    # Every hook and observer is handed the PLAN index of the tile, whichever
    # card stepped it: tile k's tables, rows and ozone are tile k's.
    every = sorted(list(range(12)) * nsteps)
    assert one_seen == many_seen == every
    assert one_observed == many_observed == every
    assert one.keys() == many.keys()
    differ = sorted(k for k in one if one[k].dtype != many[k].dtype or one[k].shape != many[k].shape
                    or one[k].tobytes() != many[k].tobytes())
    assert differ == []
    assert many_clock == one_clock
    assert one_clock["call_counts"]["radiation"] > clock["call_counts"]["radiation"]


@pytest.mark.skipif(_cards() < 1, reason="needs a card")
def test_a_write_to_the_store_between_sweeps_is_read_by_the_next_one():
    """``write_mode = "shadow"``: every second sweep read the shadow store, so
    a reset of the maxima after a history frame, or a restored checkpoint,
    was lost.  The ring mode is the reference."""
    from tilestream import driver, gather, harness, test_gate
    from tilestream import physics_inventory as physinv

    cp.cuda.Device(0).use()
    nx, ny, nz = 96, 64, 30
    cfg = test_gate.physics_cfg("full fast cadence", nx, ny, nz)
    state, _drv = physinv.default_builder(cfg, harness.DEFAULT_SEED)
    harness.run_steps(state, cfg, 1)
    start = {k: (v.get() if hasattr(v, "get") else np.asarray(v)).copy()
             for k, v in physinv.carrier_inventory(state).items()}
    clock = physinv.carrier_scalars(state)
    del state, _drv
    final = {}
    for mode in ("ring", "shadow"):
        store = {k: gather.pinned_copy(v) for k, v in start.items()}
        run = driver.TiledRun(
            store, cfg, 48, 32, harness.halo_radius(cfg), 2, write_mode=mode,
            tile_state_factory=driver.make_physics_tile_state, periodic_x=True, periodic_y=True,
            inventory_fn=physinv.carrier_inventory, nz=nz, scalars=dict(clock))
        try:
            for _ in range(3):
                run.sweep(1)
                run.store["state/qv"][...] *= np.float32(0.5)
            final[mode] = {k: np.array(v) for k, v in run.store.items()}
        finally:
            run.close()
    assert sorted(k for k, v in final["ring"].items()
                  if not np.array_equal(v, final["shadow"][k], equal_nan=True)) == []

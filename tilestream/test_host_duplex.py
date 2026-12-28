"""Host scatter grouping and optional halo storage under memory pressure."""
from types import SimpleNamespace
import sys

import numpy as np
import pytest


def test_host_groups_respect_aliases_in_both_mappings():
    from tilestream.overlap import host_groups

    home = {k: np.empty(8) for k in ("a", "b", "fields/swdown", "c")}
    tile = {k: np.empty(8) for k in home}
    home["a"] = home["b"][1:]
    tile["b"] = tile["fields/swdown"][:-1]
    groups = host_groups(home, tile_inv=tile)
    assert groups["fields/swdown"] == groups["a"] == groups["b"] == 0
    assert groups["c"] > 0


@pytest.mark.parametrize("failure", ["room", "pool", "second", "unrelated"])
def test_ring_fallback_rebuilds_all_bands(monkeypatch, failure):
    from tilestream import physics_inventory  # load model types before replacing the allocator
    from gpuwm.io import checkpoint_staging
    from tilestream import hoststore, rings, spec

    attempts = []
    def allocate(cells, dtype):
        attempts.append(cells)
        if failure == "unrelated":
            raise RuntimeError("execution failed")
        if len(attempts) == 2:
            raise MemoryError("refused")
        return np.zeros(cells, dtype)

    def denied(*args):
        raise MemoryError("pin refused")

    runtime = SimpleNamespace(memGetInfo=lambda: (0 if failure == "room" else 4 << 30, 0))
    pool = SimpleNamespace(get_limit=lambda: 1 << 30 if failure == "pool" else 0,
                           used_bytes=lambda: 0)
    fake = SimpleNamespace(cuda=SimpleNamespace(runtime=runtime), ndarray=(),
                           get_default_memory_pool=lambda: pool, empty=allocate)
    monkeypatch.setitem(sys.modules, "cupy", fake)
    monkeypatch.setattr(hoststore, "alloc_pinned_array", denied)
    monkeypatch.setattr(rings.RingArena, "_build_lists", lambda self, ref: None)
    home = {k: np.empty((3, 48, 64), "f") for k in ("state/thp", "state/p")}
    plan = rings.build_ring_plan(spec.plan_tiles(64, 48, 32, 24, 4, False))
    def build():
        return rings.RingArena(plan, home, [home], nz=3, inventory_fn=lambda t, n: t,
                               allow_pageable=True, device_arena=True)
    if failure == "unrelated":
        with pytest.raises(RuntimeError, match="execution failed"):
            build()
        return
    arena = build()
    assert not arena.arena_on_device
    assert len(attempts) == (2 if failure == "second" else 0)
    assert set(arena.buffers) == set(home)
    assert arena.nbytes == rings.arena_bytes(plan, home, nz=3) > 0
    for name, views in arena.views.items():
        for view in views:
            if view is not None:
                assert np.shares_memory(view, arena.buffers[name])


@pytest.mark.gpu
@pytest.mark.parametrize("pageable", [False, True])
def test_host_ring_scatter_under_refusal(monkeypatch, pageable):
    import cupy as cp
    from tilestream import hoststore, rings, spec

    home = {k: hoststore.alloc_pinned_array((3, 48, 64), "f")
            for k in ("state/thp", "state/p")}
    tile = {k: cp.empty((3, 32, 40), "f") for k in home}
    plan = rings.build_ring_plan(spec.plan_tiles(64, 48, 32, 24, 4, False))

    def refused(*args, **kwargs):
        raise MemoryError("refused")

    with monkeypatch.context() as m:
        m.setattr(cp, "empty", refused)
        if pageable:
            m.setattr(hoststore, "alloc_pinned_array", refused)
        arena = rings.RingArena(plan, home, [tile], nz=3, inventory_fn=lambda t, n: t,
                                device_arena=True)
    assert not arena.arena_on_device
    with cp.cuda.Stream(non_blocking=True) as stream:
        for value in tile.values():
            value.fill(11)
        assert sum(arena.save(i, tile, stream) for i in range(plan.ntiles)) == arena.nbytes
        for value in tile.values():
            value.fill(-1)
        for i in range(plan.ntiles):
            arena.patch(i, tile, stream)
        for value in tile.values():
            assert bool(cp.any(value == 11))
    arena.free()

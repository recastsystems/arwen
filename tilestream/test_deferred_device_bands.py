"""A changed inventory must recover previously unallocated old-time bands."""

import pytest


@pytest.mark.gpu
def test_deferred_device_bands_grow_without_discarding_live_bands():
    import cupy as cp
    from tilestream import rings, spec
    from tilestream.physics_inventory import StepInventory, REFL_KEY

    take = StepInventory(lambda t, names: dict(t))
    keys = ("state/thp", "state/p", REFL_KEY)
    home = {k: cp.empty((3, 48, 64), "f") for k in keys}
    tile = {k: cp.empty((3, 32, 40), "f") for k in keys}
    plan = rings.build_ring_plan(spec.plan_tiles(64, 48, 32, 24, 4, False))
    arena = rings.RingArena(plan, home, [tile], nz=3, inventory_fn=take,
                            defer_device=True)
    assert arena.nbytes == 0
    take.inputs = frozenset({"state/p", REFL_KEY})
    arena.prepare(home, tile, None)
    size = rings.arena_bytes(plan, home, nz=3)
    assert 3 * arena.nbytes == 2 * size
    assert set(arena.buffers) == {"state/thp", REFL_KEY}
    first = arena.buffers["state/thp"]
    with cp.cuda.Stream(non_blocking=True) as stream:
        for a in tile.values():
            a.fill(11)
        assert sum(arena.save(i, tile, stream) for i in range(plan.ntiles)) == size // 3
        take.inputs = frozenset({"state/p"})
        arena.prepare(home, tile, None)
        assert 3 * arena.nbytes == 2 * size
        take.inputs = frozenset()
        arena.prepare(home, tile, None)
        assert arena.nbytes == size
        assert first is arena.buffers["state/thp"]
        assert bool(cp.all(first == 11))
        for a in tile.values():
            a.fill(17)
        assert sum(arena.save(i, tile, stream) for i in range(plan.ntiles)) == size
        for a in tile.values():
            a.fill(-1)
        for i in range(plan.ntiles):
            arena.patch(i, tile, stream)
        for a in tile.values():
            assert bool(cp.any(a == 17))
    arena.free()

"""The patch can be submitted late but must finish before its tile steps."""

from types import SimpleNamespace

import numpy as np
import pytest


@pytest.mark.parametrize("delayed", ("save", "patch"))
def test_prefetch_delayed_transfers(monkeypatch, delayed):
    import cupy as cp
    from tilestream import driver, gather, harness, rings

    delay = cp.RawKernel(r"""
    extern "C" __global__ void delay_transfer() {
        unsigned long long start = clock64();
        while (clock64() - start < 4000000ull) {}
    }""", "delay_transfer")
    original = getattr(rings.RingArena, delayed)
    calls = []

    def lag(arena, itile, arrays, stream):
        calls.append(itile)
        delay((1,), (32,), (), stream=stream)
        return original(arena, itile, arrays, stream)

    monkeypatch.setattr(rings.RingArena, delayed, lag)
    cfg = harness.make_config(144, 80, 49)
    shape = (cfg.nz, cfg.ny, cfg.nx)
    field = gather.pinned_empty(shape, np.float32)
    field[...] = np.arange(cfg.ny * cfg.nx).reshape(cfg.ny, cfg.nx)
    expect = field.copy()

    def take(obj, names=None):
        return obj if isinstance(obj, dict) else {"thp": obj.thp}

    def factory(c):
        return SimpleNamespace(thp=cp.empty((c.nz, c.ny, c.nx), cp.float32))

    def step(tile, config):
        tile.thp[...] = cp.roll(tile.thp, (1, -1), axis=(1, 2)) + 1

    run = driver.TiledRun({"thp": field}, cfg, 48, 40, halo=16, nbuffers=2,
                          tile_state_factory=factory, inventory_fn=take, nz=49)
    try:
        assert run.deferred_seam
        assert any(run.schedule.patch_waits)
        for _ in range(3):
            run.sweep(step_function=step)
            expect = np.roll(expect, (1, -1), axis=(1, 2)) + 1
        run.drain()
        assert calls
        np.testing.assert_array_equal(field, expect)
    finally:
        run.close()

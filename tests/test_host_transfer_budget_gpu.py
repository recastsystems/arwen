"""Check the actual mixed transfer path with six tiles and a one-field pin cap."""

from types import SimpleNamespace

import numpy as np
import pytest


@pytest.mark.gpu
def test_most_store_bytes_can_remain_pageable(monkeypatch):
    import cupy as cp
    from gpuwm.core.streaming import _restart_needs_pin_check
    from tilestream import driver, gather, harness, hoststore

    cfg = harness.make_config(144, 80, 49)
    shape = (cfg.nz, cfg.ny, cfg.nx)
    size = int(np.prod(shape)) * np.dtype(np.float32).itemsize
    held = hoststore.pinned_ledger()["total_bytes"]
    monkeypatch.setenv(hoststore.PINNED_CEILING_ENV, str(held + size))
    names = ("thp", "qv", "qc", "qr")
    assert hoststore.check_allocatable(len(names) * size, allow_pageable=True)
    home = {name: gather.transfer_empty(shape, np.float32) for name in names}
    assert gather.is_pinned(home["thp"])
    assert all(gather.pageable_fallback(home[name]) for name in names[1:])
    assert not _restart_needs_pin_check(True, home)
    expected = {}
    for i, (name, field) in enumerate(home.items()):
        field[...] = np.arange(field.size, dtype=np.float32).reshape(shape) + 17 * i
        expected[name] = field.copy()

    def take(obj, names=None):
        return obj if isinstance(obj, dict) else {k: getattr(obj, k) for k in home}

    def tile_state(c):
        return SimpleNamespace(**{
            k: cp.empty((c.nz, c.ny, c.nx), cp.float32) for k in home})

    def step(tile, config):
        for field in take(tile).values():
            field[...] = cp.roll(field, (1, -1), axis=(1, 2)) + 1

    run = driver.TiledRun(home, cfg, 48, 40, halo=16, nbuffers=2,
                          tile_state_factory=tile_state, inventory_fn=take,
                          nz=cfg.nz)
    try:
        for _ in range(3):
            run.sweep(step_function=step)
            for name, field in expected.items():
                expected[name] = np.roll(field, (1, -1), axis=(1, 2)) + 1
        run.drain()
        for name, field in home.items():
            np.testing.assert_array_equal(field.view(np.uint32),
                                          expected[name].view(np.uint32))
    finally:
        run.close()

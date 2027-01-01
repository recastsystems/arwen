"""GPUWM_CARD_MEMORY_MIB: a run started beside a game keeps its pool inside what the user gave it."""
from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from gpuwm.core import card_queue, card_room, device_probe, kernel_stack, preflight

MIB = 1 << 20


@pytest.fixture
def pool(monkeypatch):
    class Pool:
        limit, used = 0, 100 * MIB
        def get_limit(self): return self.limit
        def set_limit(self, size): self.limit = size
        def used_bytes(self): return self.used
        def free_all_blocks(self): pass
    pool = Pool()
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(
        cuda=SimpleNamespace(runtime=SimpleNamespace(getDevice=lambda: 0)), get_default_memory_pool=lambda: pool))
    monkeypatch.setattr(kernel_stack, "held_bytes", lambda: 50 * MIB)
    monkeypatch.setattr(preflight, "live_device_local_memory_profile", lambda: SimpleNamespace(cuda_context_bytes=300 * MIB))
    monkeypatch.setattr(card_queue, "granted_cards", lambda *_: [])
    monkeypatch.delenv(card_room.MEMORY_ENV, raising=False)
    return pool


def test_without_the_variable_nothing_is_limited(pool):
    assert card_room.keep_to_lease(lambda undo: None) is None and pool.limit == 0


def test_the_ceiling_counts_the_driver_and_the_kernels(pool, monkeypatch):
    monkeypatch.setenv(card_room.MEMORY_ENV, "3000")
    undone = []
    assert card_room.keep_to_lease(undone.append) == pool.limit == 2490 * MIB
    undone[0]()
    assert pool.limit == 0


def test_the_smaller_of_lease_and_ceiling_holds(pool, monkeypatch):
    monkeypatch.setattr(card_queue, "granted_cards", lambda *_: ["0"])
    monkeypatch.setattr(device_probe, "pool_lease_budget_bytes", lambda device=0: 2000 * MIB)
    monkeypatch.setenv(card_room.MEMORY_ENV, "3000")
    assert card_room.keep_to_lease(lambda undo: None) == 1650 * MIB
    monkeypatch.setenv(card_room.MEMORY_ENV, "1000")
    pool.limit = 0
    assert card_room.keep_to_lease(lambda undo: None) == 490 * MIB


def test_a_run_that_cannot_fit_says_whose_limit_it_is(pool, monkeypatch):
    from gpuwm.core.streaming import StreamingRefused
    monkeypatch.setenv(card_room.MEMORY_ENV, "512")
    pool.used = 400 * MIB
    with pytest.raises(StreamingRefused, match=card_room.MEMORY_ENV):
        card_room.keep_to_lease(lambda undo: None)
    for wrong in ("3 GB", "-1", "100"):
        monkeypatch.setenv(card_room.MEMORY_ENV, wrong)
        with pytest.raises(ValueError, match=card_room.MEMORY_ENV):
            card_room.ceiling_bytes()


def test_a_program_of_its_own_sets_it_by_a_call(pool, monkeypatch):
    monkeypatch.setenv(card_room.MEMORY_ENV, "0")
    monkeypatch.setattr(card_room, "_kept", None)
    assert card_room.keep_inside(1500) == pool.limit == 990 * MIB
    assert card_room.keep_inside(3000) == pool.limit == 2490 * MIB          # more, asked for later
    assert card_room.keep_inside(1200) == pool.limit == 690 * MIB
    with pytest.raises(ValueError):
        card_room.keep_inside(100)
    assert pool.limit == 690 * MIB and card_room.ceiling_bytes() == 1200 * MIB


def test_a_limit_somebody_else_set_stays(pool, monkeypatch):
    monkeypatch.setenv(card_room.MEMORY_ENV, "0")
    monkeypatch.setattr(card_room, "_kept", None)
    pool.limit = 700 * MIB
    assert card_room.keep_inside(3000) == pool.limit == 700 * MIB
    assert card_room.keep_inside(1100) == pool.limit == 590 * MIB
    assert card_room.keep_inside(3000) == pool.limit == 700 * MIB

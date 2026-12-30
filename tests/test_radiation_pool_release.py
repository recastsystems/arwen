"""The blocked radiation call empties the pool only where memory is short."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

GIB = 1024**3
NEED = 700 * 2**20


class Pool:
    def __init__(self, held, free=0, limit=0):
        self.held, self.free, self.limit = held, free, limit

    def total_bytes(self):
        return self.held

    def free_bytes(self):
        return self.free

    def get_limit(self):
        return self.limit


@pytest.fixture
def ask(monkeypatch):
    cp = pytest.importorskip("cupy")
    from gpuwm.core import resident_workspace, rrtmgp

    monkeypatch.setattr(resident_workspace, "radiation_bytes", lambda cfg, top: NEED)

    def run(*, card_free, held=5 * GIB, unused=0, limit=0, budget=None, first=False):
        monkeypatch.setattr(cp.cuda.runtime, "memGetInfo", lambda: (card_free, 16 * GIB))
        monkeypatch.setattr(cp, "get_default_memory_pool", lambda: Pool(held, unused, limit))
        engine = SimpleNamespace()
        if not first:
            engine._blocked_once = True
        with rrtmgp.card_budget(budget):
            return rrtmgp._unused_blocks_must_go(engine, None, 5000.0), engine
    return run


def test_the_first_call_empties_whatever_the_room(ask):
    tight, engine = ask(card_free=12 * GIB, first=True)
    assert tight and engine._blocked_once


def test_a_card_with_room_keeps_its_blocks(ask):
    assert not ask(card_free=9 * GIB)[0]


def test_a_card_without_room_empties(ask):
    # The usual margin of half a GiB stays free.
    assert ask(card_free=NEED + GIB // 2 - 1)[0]
    assert not ask(card_free=NEED + GIB // 2)[0]


def test_unused_blocks_of_the_pool_serve_the_call(ask):
    assert ask(card_free=GIB)[0]
    assert not ask(card_free=GIB, unused=GIB)[0]


def test_unused_blocks_do_not_hide_a_card_that_is_full(ask):
    assert ask(card_free=GIB // 4, unused=2 * GIB)[0]


def test_a_budget_below_the_card_is_the_limit(ask):
    # 7 GiB less the reserve of 1 GiB leaves 1 GiB beside the 5 held.
    assert not ask(card_free=9 * GIB, budget=7 * GIB)[0]
    assert ask(card_free=9 * GIB, budget=6 * GIB + NEED - 1)[0]
    assert ask(card_free=9 * GIB, held=6 * GIB + 1, unused=2 * GIB, budget=7 * GIB)[0]


def test_a_pool_limit_is_kept_too(ask):
    assert ask(card_free=9 * GIB, limit=5 * GIB + NEED - 1)[0]
    assert not ask(card_free=9 * GIB, limit=5 * GIB + NEED)[0]


def test_the_budget_ends_with_its_step():
    from gpuwm.core import rrtmgp

    with pytest.raises(RuntimeError):
        with rrtmgp.card_budget(7 * GIB):
            assert rrtmgp._CARD_BUDGET.get() == 7 * GIB
            raise RuntimeError
    assert rrtmgp._CARD_BUDGET.get() is None


def test_the_plan_hands_the_budget_to_the_step(monkeypatch):
    from contextlib import nullcontext
    from gpuwm.core import resident_main, resident_workspace, rrtmgp

    monkeypatch.setattr(resident_workspace, "supported", lambda cfg: True)
    monkeypatch.setattr(resident_workspace, "bind", lambda state, layout: "air")
    monkeypatch.setattr(resident_workspace, "step", lambda state, air: nullcontext())
    seen = []
    plan = SimpleNamespace(mynn_layout=None, budget_bytes=10 * GIB, peak_envelope_bytes=1)
    step = resident_main.wrap(SimpleNamespace(), lambda state, cfg: seen.append(
        rrtmgp._CARD_BUDGET.get()), plan)
    state = SimpleNamespace()
    step(state, None)
    assert seen == [10 * GIB] and rrtmgp._CARD_BUDGET.get() is None

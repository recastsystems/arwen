"""The land step hands its flag words to the ledger of the run, whatever form it has, and keeps a census for each window."""
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu

pytestmark = requires_gpu


@pytest.fixture
def land(monkeypatch):
    """``(call, reads, words)``: one land step's end over made-up flag words, and how often the host read the card there."""
    import cupy as cp
    from gpuwm.core import arwen_plus, ruc_fused

    monkeypatch.setattr(arwen_plus, "on", lambda *_: False)          # the ordinary form, as in a nest with moist theta
    reads = []

    def refusal(slab, params, key):
        if np.any(slab[:ruc_fused._DRIVER_FLAG_SLOTS].view(np.uint32)[:ruc_fused.FLAG_WORDS]):
            raise ValueError(f"word {int(slab[0])} must be finite")

    real = ruc_fused._refuse_now
    monkeypatch.setattr(ruc_fused, "_refusal", refusal)
    monkeypatch.setattr(ruc_fused, "_refuse_now", lambda *a: (reads.append(1), real(*a))[1])
    work = SimpleNamespace(deferred={}, flag_slab=cp.zeros(
        ruc_fused._DRIVER_FLAG_SLOTS + ruc_fused.ruc_gpu.RUC_SFCTMP_FLAGS_SIZE, cp.uint64))
    fields = {"tsk": cp.zeros((3, 4), cp.float32)}
    words = work.flag_slab.view(cp.uint32)

    def call(cells):
        words[36:40] = cp.asarray(cells, cp.uint32)
        return ruc_fused._finish(work, fields, None, None)

    return call, reads, words


def _window(column):
    """Four of the eight columns, all of them its own."""
    return SimpleNamespace(cj0=0, ci0=column, cny=3, cnx=4, j0=0, j1=3, i0=column, i1=column + 4, ny=3, nx=8)


def test_only_the_first_land_step_of_a_window_waits_for_the_card(land):
    """THE BREAKAGE: the ordinary form read its flag words at once: the host stood still in every window of every step."""
    from gpuwm.core import health_ledger
    call, reads, _ = land
    ledger = health_ledger.HealthLedger()
    try:
        with health_ledger.deferring(ledger):
            for _step in range(3):
                for column, cells in ((0, (5, 7, 0, 0)), (4, (12, 0, 0, 0))):          # one buffer, two windows
                    health_ledger.window_at(_window(column))
                    assert tuple(call(cells).values()) == cells
        assert len(reads) == 2
        ledger.drain()
    finally:
        health_ledger.window_at(None)


def test_a_refusal_of_the_ordinary_form_stops_the_run_with_its_words(land):
    from gpuwm.core import health_ledger
    from gpuwm.stability_recovery import HEALTH_FAILURES
    call, reads, words = land
    ledger = health_ledger.HealthLedger()
    with health_ledger.deferring(ledger):
        call((12, 0, 0, 0))
        words[0] = 9
        call((12, 0, 0, 0))
        words[0] = 0
        call((12, 0, 0, 0))                                          # a clean step behind the refusing one
        assert len(reads) == 1
        with pytest.raises(HEALTH_FAILURES, match="word 9 must be finite") as stopped:
            ledger.drain()
    assert stopped.value.site == "ruc-fused"


def test_without_a_ledger_every_land_step_is_read_at_once(land):
    call, reads, words = land
    call((12, 0, 0, 0))
    call((12, 0, 0, 0))
    assert len(reads) == 2
    words[0] = 3
    with pytest.raises(ValueError, match="word 3 must be finite"):
        call((12, 0, 0, 0))

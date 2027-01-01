"""Exercise per-device batch selection with CPU-backed copy descriptors."""
from concurrent.futures import ThreadPoolExecutor
import threading
from types import SimpleNamespace

import pytest

from tilestream import card_rows, gather
from tilestream.test_aligned_batches import east, fake, plan  # noqa: F401 (fixture)
from tilestream.test_card_rows import card, window  # noqa: F401 (fixture)


@pytest.mark.parametrize("refused", [None, 0, 1])
def test_a_probe_on_one_card_does_not_block_or_disable_another(monkeypatch, refused):
    current = threading.local()
    runtime = SimpleNamespace(getDevice=lambda: current.device)
    calls, functions = [], [object(), object()]
    together = threading.Barrier(2, timeout=5)

    def probe():
        device = runtime.getDevice()
        calls.append(device)
        together.wait()
        return None if device == refused else (object(), functions[device])

    monkeypatch.setattr(gather, "_runtime", lambda: runtime)
    monkeypatch.setattr(gather, "_probe_batch_memcpy3d", probe)
    monkeypatch.setattr(gather, "_BATCH_MEMCPY3D", {})

    def work(device):
        current.device = device
        return gather._batch_memcpy3d_fn()

    with ThreadPoolExecutor(max_workers=2) as workers:
        first = list(workers.map(work, (0, 1)))
    assert first == [None if d == refused else functions[d] for d in (0, 1)]
    assert [work(1), work(0)] == first[::-1]
    assert sorted(calls) == [0, 1]


def test_one_card_has_private_worker_descriptors(fake):  # noqa: F811
    tile, src, dst, _ = east(fake)
    at_plan = threading.Barrier(2, timeout=5)
    at_issue = threading.Barrier(2, timeout=5)

    def work(_):
        at_plan.wait()
        p = plan(tile, src, dst)
        at_issue.wait()
        assert plan(tile, src, dst) is p
        return p

    with ThreadPoolExecutor(max_workers=2) as workers:
        a, b = workers.map(work, (0, 1))
    assert a is not b and a._parms_addr != b._parms_addr
    assert a._host_batch._cache is not b._host_batch._cache


def test_a_shared_spec_selects_its_cards_own_batch(fake):  # noqa: F811
    tile, src, dst, _ = east(fake)
    first = plan(tile, src, dst)
    fake.rt.getDevice = lambda: 1
    second = plan(tile, src, dst)
    assert second is not first
    # A retained batch may only issue on the device that tested it.
    assert first._host_batch.issue({"k": src}, {"k": dst}, fake) == first.copies
    assert not fake.batches
    assert not second._host_batch.issue({"k": src}, {"k": dst}, fake)
    assert fake.batches


@pytest.mark.parametrize("direction", ["gather", "scatter"])
def test_the_second_card_uses_its_own_native_table(card, direction):  # noqa: F811
    card.rt.getDevice = lambda: 1
    parts, pair, events = window(card, direction)
    order = (events, None) if direction == "gather" else (None, events)
    assert card_rows.issue(parts, *pair, card, *order)
    assert len(parts.tables) == 1 and any(row[0] == "copies" for row in card.calls)
    card.calls.clear()
    card.rt.getDevice = lambda: 0
    assert not card_rows.issue(parts, *pair, card, *order)
    assert not card.calls

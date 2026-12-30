"""A window's copies from a prepared table reach the driver as they did group by group."""
import ctypes
import os
from types import SimpleNamespace

import numpy as np
import pytest

from tilestream import card_rows, gather, overlap
from tilestream.test_aligned_batches import Device, aligned, east, fake  # noqa: F401 (a fixture)

WAIT = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32)
RECORD = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64)
COPIES = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64)


@pytest.fixture
def card(fake, monkeypatch):  # noqa: F811
    from gpuwm.core import cu99_launch
    try:
        library = cu99_launch.load()
    except FileNotFoundError:
        if os.environ.get(cu99_launch.BRIDGE_ENV):
            raise
        pytest.skip("the launch library is not built on this host")
    assert hasattr(library, "gpuwm_card_rows_issue")
    calls, refuse = [], {}

    def note(name, *what):
        calls.append((name, *what))
        return refuse.get(name, 0)

    def copies(n, address, flags, stream):
        fake.submit(n, address, flags, stream)
        return note("copies", stream, fake.batches[-1])

    def single(address, stream):
        p = gather._Memcpy3DParms.from_address(address)
        op = {"width": p.extent.width, "height": p.extent.height, "depth": p.extent.depth}
        for side in ("src", "dst"):
            at, pos = getattr(p, side + "Ptr"), getattr(p, side + "Pos")
            op.update({side + "_ptr": at.ptr + pos.y * at.pitch + pos.x, side + "_row_len": at.pitch,
                       side + "_layer_h": at.ysize})
        fake.view(op, "dst")[...] = fake.view(op, "src")
        note("copies", stream, [op])

    fake.rt.is_hip, fake.rt.memcpy3DAsync, fake.rt.memcpy3D = False, single, single
    driver = SimpleNamespace(cuStreamWaitEvent=WAIT(lambda s, e, f: note("wait", s, e)),
                             cuEventRecord=RECORD(lambda e, s: note("record", s, e)),
                             cuMemcpy3DBatchAsync_v2=COPIES(copies))
    monkeypatch.setattr(cu99_launch, "_cuda_driver", lambda: driver)
    monkeypatch.setattr(card_rows, "_ISSUE", None)
    monkeypatch.setattr(gather, "_batch_memcpy3d_fn", lambda: copies)
    monkeypatch.setattr(gather, "_has_pageable_fallback", False)
    fake.wait_event = lambda event: note("wait", fake.ptr, event.ptr)
    fake.calls, fake.refuse = calls, refuse
    return fake


class Event:
    def __init__(self, ptr, card):
        self.ptr, self.card = ptr, card

    def record(self, stream):
        self.card.calls.append(("record", stream.ptr, self.ptr))


def window(card, direction, names=("a", "b", "c", "d", "e", "f", "fields/swdown")):
    """The groups of one window of seven fields, with an event for each."""
    tile, src, dst, _raw = east(card)
    on_card = {n: card.hold(aligned(src.shape).view(Device)) for n in names}
    host = {}
    for i, n in enumerate(names):
        on_card[n].view("u4")[...] = np.arange(src.size, dtype="u4").reshape(src.shape) + 1000 * i
        host[n] = east(card)[2]
        host[n][...] = np.arange(dst.size, dtype="u4").reshape(dst.shape) + 5000 * i
    pair = (on_card, host) if direction == "scatter" else (host, on_card)
    plan = gather.make_plan(*pair, tile, direction, nz=3, domain_shape=(74, 109))
    groups = overlap.host_groups(host, 4)
    return overlap.host_parts(plan, groups, 4), pair, tuple(Event(100 + q, card) for q in range(5))


def bytes_of(arrays):
    return {n: a.tobytes() for n, a in arrays.items()}


def in_order(card):
    """The driver's calls, a copy by the addresses it goes between: a single one and a batch of one write them alike."""
    return [c if c[0] != "copies" else (*c[:2], [(op["src_ptr"], op["dst_ptr"]) for op in c[2]]) for c in card.calls]


@pytest.mark.parametrize("direction", ["gather", "scatter"])
def test_the_table_issues_what_the_groups_issued_in_their_order(card, monkeypatch, direction):
    parts, (src, dst), events = window(card, direction)
    assert {len(p.copies) for p in parts if p is not None} == {1, 2}  # groups with a batch and groups without
    order = {"wait": events} if direction == "gather" else {"signal": events}
    before = {n: a.copy() for n, a in dst.items()}
    with monkeypatch.context() as m:
        m.setattr(card_rows, "_ISSUE", ())
        overlap.issue_parts(parts, src, dst, card, **order)
    one_by_one, words = in_order(card), bytes_of(dst)
    assert not parts.tables and {c[0] for c in one_by_one} == {"copies", "wait" if direction == "gather" else "record"}
    for n, a in dst.items():
        a[...] = before[n]
    monkeypatch.setattr(card_rows, "_ISSUE", None)
    for _ in range(3):
        card.calls.clear()
        overlap.issue_parts(parts, src, dst, card, **order)
        assert in_order(card) == one_by_one and bytes_of(dst) == words
    assert len(parts.tables) == 1


def test_copies_onto_the_same_bytes_keep_their_order(card, monkeypatch):
    tile, src, _dst, _raw = east(card)
    names = ("a", "b", "c", "d")
    host = {n: east(card)[2] for n in names}
    for i, n in enumerate(names):
        host[n][...] = 100 * (i + 1)
    on_card = {n: card.hold(aligned(src.shape).view(Device)) for n in names}
    on_card["c"] = on_card["b"]  # one buffer of the window under two names: the later copy must win
    plan = gather.make_plan(host, on_card, tile, "gather", nz=3, domain_shape=(74, 109))
    parts = overlap.host_parts(plan, dict.fromkeys(names, 0), 1)
    events = (Event(100, card), Event(101, card))
    with monkeypatch.context() as m:
        m.setattr(card_rows, "_ISSUE", ())
        overlap.issue_parts(parts, host, on_card, card, wait=events)
    one_by_one, words = in_order(card), bytes_of(on_card)
    assert len(one_by_one) == 4  # an event, the batch of a and d, then b and c
    for a in on_card.values():
        a[...] = 0
    card.calls.clear()
    monkeypatch.setattr(card_rows, "_ISSUE", None)
    overlap.issue_parts(parts, host, on_card, card, wait=events)
    assert len(parts.tables) == 1 and in_order(card) == one_by_one and bytes_of(on_card) == words


def test_a_step_with_a_table_asks_no_group_again(card, monkeypatch):
    parts, (src, dst), events = window(card, "scatter")
    overlap.issue_parts(parts, src, dst, card, signal=events)

    def refuse(*_a):
        raise AssertionError("worked out again")

    monkeypatch.setattr(gather._HostBatch, "resolve", refuse)
    src["a"].view("u4")[...] = 7
    overlap.issue_parts(parts, src, dst, card, signal=events)
    assert (dst["a"] == 7).any()


@pytest.mark.parametrize("direction", ["gather", "scatter"])
def test_arrays_made_anew_each_step_only_move_their_descriptors(card, monkeypatch, direction):
    parts, pair, events = window(card, direction)
    on_card = pair[0] if direction == "scatter" else pair[1]
    order = {"wait": events} if direction == "gather" else {"signal": events}
    dst = pair[1]
    first = dict(on_card)
    made = []
    build = card_rows._Table.__init__
    monkeypatch.setattr(card_rows._Table, "__init__", lambda self, *a: (made.append(1), build(self, *a))[1])
    for step in range(12):
        # As a step makes tendencies: new arrays with new words, and now and then the first ones again.
        for n in ("b", "e"):
            on_card[n] = first[n] if step % 5 == 0 else card.hold(aligned(first[n].shape).view(Device))
        for i, a in enumerate(pair[0].values()):
            a[...] = np.arange(a.size, dtype="u4").reshape(a.shape) * (step + 2) + i
        start = {n: a.copy() for n, a in dst.items()}
        seen = []
        for table in (False, True):
            for n, a in dst.items():
                a[...] = start[n]
            card.calls.clear()
            with monkeypatch.context() as m:
                if not table:
                    m.setattr(card_rows, "_ISSUE", ())
                overlap.issue_parts(parts, *pair, card, **order)
            seen.append((in_order(card), bytes_of(dst)))
        assert seen[0] == seen[1]
    assert len(made) == 1


@pytest.mark.parametrize("end", ["shares bytes now", "shared bytes before"])
def test_an_array_that_shares_bytes_is_not_moved(card, end):
    parts, (src, dst), events = window(card, "gather")
    alone = dst["b"]
    if end == "shared bytes before":
        dst["b"] = dst["a"]
    overlap.issue_parts(parts, src, dst, card, wait=events)
    dst["b"] = dst["a"] if end == "shares bytes now" else alone
    overlap.issue_parts(parts, src, dst, card, wait=events)
    assert sum(map(len, parts.tables.values())) == 2


@pytest.mark.parametrize("changed", ["host array", "events", "stream"])
def test_a_changed_name_gets_its_own_table(card, changed):
    parts, (src, dst), events = window(card, "scatter")
    overlap.issue_parts(parts, src, dst, card, signal=events)
    card.calls.clear()
    if changed == "host array":
        dst["b"] = east(card)[2]
        dst["b"][...] = 0
    elif changed == "events":
        events = tuple(Event(200 + q, card) for q in range(5))
    else:
        card.ptr = 18
    overlap.issue_parts(parts, src, dst, card, signal=events)
    assert len(parts.tables) == 2
    assert {c[1] for c in card.calls} == {card.ptr}
    assert [c[2] for c in card.calls if c[0] == "record"] == [e.ptr for e in events]
    expected = dst["b"].copy()
    east(card)[0].apply_scatter(src["b"], expected, "mass")
    np.testing.assert_array_equal(dst["b"], expected)


def test_pageable_memory_and_a_library_without_the_call_go_group_by_group(card, monkeypatch):
    parts, (src, dst), events = window(card, "scatter")
    monkeypatch.setattr(gather, "_has_pageable_fallback", True)
    monkeypatch.setattr(gather, "pageable_fallback", lambda a: False)
    assert not card_rows.issue(parts, src, dst, card, None, events)
    monkeypatch.setattr(gather, "_has_pageable_fallback", False)
    monkeypatch.setattr(card_rows, "_ISSUE", ())
    assert not card_rows.issue(parts, src, dst, card, None, events)
    assert not card.calls and not parts.tables


def test_a_window_no_table_can_hold_is_asked_once(card, monkeypatch):
    parts, (src, dst), events = window(card, "scatter")
    monkeypatch.setattr(gather, "is_pinned", lambda a: False)
    monkeypatch.setattr(card_rows, "MOVED", 0)
    made = []
    build = card_rows._Table.__init__
    monkeypatch.setattr(card_rows._Table, "__init__", lambda self, *a: (made.append(1), build(self, *a))[1])
    for _ in range(3):
        src["b"] = card.hold(src["b"].copy())
        assert not card_rows.issue(parts, src, dst, card, None, events)
    assert len(made) == 1 and not card.calls


@pytest.mark.parametrize("call,name", [("copies", "cuMemcpy3DBatchAsync_v2"), ("record", "cuEventRecord")])
def test_a_refusal_of_the_driver_is_raised_with_its_call_and_code(card, call, name):
    parts, (src, dst), events = window(card, "scatter")
    card.refuse[call] = 719
    with pytest.raises(RuntimeError, match=f"{name} failed: 719"):
        overlap.issue_parts(parts, src, dst, card, signal=events)

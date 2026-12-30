"""A whole main domain freezes what fits of its history frame on the card."""
import gc
import sys
from types import SimpleNamespace

import pytest

from gpuwm.core import resident_main as main
from gpuwm.io import wrfout

MIB, GIB = 1 << 20, 1 << 30


class State:
    pass


def attached(monkeypatch, peak):
    monkeypatch.setattr(main, "MainEstimate", SimpleNamespace)
    state = State()
    main.attach_history(state, SimpleNamespace(peak_envelope_bytes=peak))
    return state


def test_policy_follows_the_object(monkeypatch):
    state = attached(monkeypatch, GIB)
    assert main.direct_history(state) and not vars(state)
    assert not main.direct_history(State()) and not main.direct_history(None)
    key = id(state)
    assert key in main._direct
    del state
    gc.collect()
    assert key not in main._direct
    other = State()
    main.attach_history(other, object())
    assert not main.direct_history(other)


@pytest.mark.parametrize("free, pool, held, live, room", [
    # Far from its peak: the rest of the peak and the reserve stay free.
    (10700, 4600, 0, 0, 10700 - 1400 - 1024),
    (2424, 4600, 0, 0, 0),
    (2425, 4600, 0, 0, 1),
    # An earlier frame on its way down is no part of the run's own growth.
    (3000, 4600 + 950, 950, 950, 3000 - 1400 - 1024),
    # It is down: its blocks take the next frame.
    (3000, 4600 + 950, 950, 0, 3000 - 1400 - 1024 + 950),
    # The run already holds its peak or more.
    (3000, 7000, 0, 0, 3000 - 1024),
    (500, 7000, 0, 0, 0),
])
def test_room_beside_the_priced_peak(monkeypatch, free, pool, held, live, room):
    state = attached(monkeypatch, 6000 * MIB)
    assert main.snapshot_room(state, free=free * MIB, pool=pool * MIB, held=held * MIB,
                              live=live * MIB, reserve=GIB) == room * MIB


@pytest.mark.parametrize("cap, live, room", [
    # An empty 16 GB card and a cap just above the price: the frame gets the rest of the cap, not the card.
    (6100, 0, 100), (6000, 0, 0), (5900, 0, 0),
    # An earlier frame on its way down has taken its part of it.
    (6900, 500, 400), (6900, 950, 0),
    # A cap with room for everything changes nothing: the free memory decides.
    (15000, 0, 10700 - 1400 - 1024),
])
@pytest.mark.parametrize("own", [True, False])
def test_the_users_cap_holds_for_the_frames_too(monkeypatch, cap, live, room, own):
    monkeypatch.setattr(main, "MainEstimate", SimpleNamespace)
    state, plan = State(), SimpleNamespace(peak_envelope_bytes=6000 * MIB, budget_bytes=cap * MIB if own else None)
    main.attach_history(state, plan, budget_bytes=None if own else cap * MIB)
    assert main.snapshot_room(state, free=10700 * MIB, pool=4600 * MIB + live * MIB, held=live * MIB,
                              live=live * MIB, reserve=GIB) == room * MIB


def test_a_cap_leaves_the_pool_what_stands_outside_it(monkeypatch):
    monkeypatch.setattr(main, "MainEstimate", SimpleNamespace)
    for plan, cap in ((dict(non_pool_device_bytes=450 * MIB), 6550), (dict(), 7000)):
        state = State()
        main.attach_history(state, SimpleNamespace(peak_envelope_bytes=6000 * MIB, **plan), budget_bytes=7000 * MIB)
        assert main.cap_on_the_pool(state) == cap * MIB
        free = State()
        main.attach_history(free, SimpleNamespace(peak_envelope_bytes=6000 * MIB, **plan))
        assert main.cap_on_the_pool(free) is None and main.cap_on_the_pool(State()) is None


def test_a_cap_counts_only_where_tiles_may_run():
    from gpuwm.core.streaming import OFF, StreamingOptions
    assert main.users_cap(None) is None and main.users_cap(OFF) is None
    assert main.users_cap(StreamingOptions(mode="auto", vram_budget_bytes=6 * GIB)) == 6 * GIB
    assert main.users_cap(StreamingOptions(mode="auto")) is None


def test_domain_near_the_limit_keeps_the_direct_copy(monkeypatch):
    # 700 x 630 x 49 on 16 GB, priced at 13.5 GB: free memory alone would
    # promise the first frame 5 GB while the pool has still to grow.
    state = attached(monkeypatch, 13500 * MIB)
    for pool in (9000, 11000, 13000):
        free = (15600 - 500 - pool) * MIB
        assert main.snapshot_room(state, free=free, pool=pool * MIB, held=0, live=0,
                                  reserve=GIB) <= 600 * MIB


class Array:
    def __init__(self, nbytes):
        self.nbytes = nbytes


def shell(monkeypatch, free, pool):
    fake = SimpleNamespace(
        cuda=SimpleNamespace(runtime=SimpleNamespace(memGetInfo=lambda: (free, 16 * GIB))),
        get_default_memory_pool=lambda: SimpleNamespace(total_bytes=lambda: pool))
    monkeypatch.setitem(sys.modules, "cupy", fake)
    return object.__new__(wrfout.AsyncDomainWrfoutWriter)


def test_frames_still_on_the_card_are_counted(monkeypatch):
    state = attached(monkeypatch, 6 * GIB)
    writer = shell(monkeypatch, 5 * GIB, 4 * GIB)
    assert writer._snapshot_budget(state) == 2 * GIB
    ticket = wrfout._AsyncFrame(None, "", {}, None, (Array(GIB), Array(GIB // 2)), ())
    writer._note_snapshot(ticket)
    assert writer._live_snapshot_bytes() == writer._snapshot_held == GIB + GIB // 2
    # The pool grew by the frame and the card has that much less.
    fake = sys.modules["cupy"]
    fake.cuda.runtime.memGetInfo = lambda: (5 * GIB - 3 * GIB // 2, 0)
    fake.get_default_memory_pool = lambda: SimpleNamespace(total_bytes=lambda: 4 * GIB + 3 * GIB // 2)
    assert writer._snapshot_budget(state) == GIB // 2
    ticket.device_refs = ()
    assert writer._live_snapshot_bytes() == 0
    assert writer._snapshot_budget(state) == 2 * GIB


def test_other_domains_keep_their_budget(monkeypatch):
    writer = shell(monkeypatch, 5 * GIB, 4 * GIB)
    assert writer._snapshot_budget(State()) == 4 * GIB


def test_a_domain_priced_block_by_block_keeps_the_steps_room_too(monkeypatch):
    """Its price has a term for one frame: the peak the frames stay clear of is the price without it."""
    whole = SimpleNamespace(whole_pool_bytes=9 * GIB, whole_outside_bytes=GIB, history_snapshot_bytes=2 * GIB,
                            peak_envelope_bytes=12 * GIB)
    state = State()
    main.attach_history(state, whole)
    # The first frame, with 4 of 10 GiB taken: free memory alone would give it 10 GiB, and the steps need 6 of them.
    assert main.snapshot_room(state, free=11 * GIB, pool=4 * GIB, held=0, live=0, reserve=GIB) == 4 * GIB
    # The pool is grown: what is free above the reserve.
    assert main.snapshot_room(state, free=2 * GIB, pool=10 * GIB, held=0, live=0, reserve=GIB) == GIB


def test_the_whole_price_is_asked_with_the_walk_the_run_has(monkeypatch):
    from gpuwm.core import preflight
    asked = []
    plans = iter((SimpleNamespace(whole_pool_bytes=GIB), SimpleNamespace(peak_envelope_bytes=GIB)))
    monkeypatch.setattr(preflight, "admission_estimate", lambda exp, **given: (asked.append(given), next(plans))[1])
    machine = SimpleNamespace(device_profile=object())
    assert main.priced_whole("exp", machine, "source").whole_pool_bytes == GIB
    assert main.priced_whole("exp", machine, "source") is None              # the general envelope: free memory decides
    assert main.priced_whole("exp", None, "source") is None
    assert len(asked) == 2 and "mynn_column_chunk" not in asked[0]          # the pinned width is the default


@pytest.mark.parametrize("live, room", [(0, 1200), (900, 300), (1200, 0), (2400, 0)])
def test_a_plan_with_shared_storage_keeps_one_frame_on_the_card(monkeypatch, live, room):
    """A writer that is behind had one frame after the other there, and no number the run gave covered them."""
    monkeypatch.setattr(main, "MainEstimate", SimpleNamespace)
    state, plan = State(), SimpleNamespace(peak_envelope_bytes=6000 * MIB, frame_copy_bytes=1200 * MIB)
    main.attach_history(state, plan)
    assert main.snapshot_room(state, free=10700 * MIB, pool=4600 * MIB + live * MIB, held=live * MIB,
                              live=live * MIB, reserve=GIB) == room * MIB


@pytest.mark.parametrize("free, cap, frame", [
    (15000, None, 1200), (7624, None, 600), (7000, None, 0),    # the writer leaves 1 GiB of the card free
    (15000, 6500, 500), (15000, 6000, 0), (15000, 9000, 1200)])
def test_the_start_says_the_frame_only_where_there_is_room(monkeypatch, free, cap, frame):
    plan = SimpleNamespace(peak_envelope_bytes=6000 * MIB, frame_copy_bytes=1200 * MIB)
    assert main.frame_room(plan, free * MIB, cap and cap * MIB) == frame * MIB
    main._WEIGHED.update(ordinary=9000 * MIB, budget=8000 * MIB, free=free * MIB, cap=cap and cap * MIB)
    line = main._line(plan)
    assert ("for a copy of a history frame while that is free" in line) is bool(frame)

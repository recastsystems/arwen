"""Without a card: which field goes back first, and what the next start keeps after a run that had to give some back."""
from contextlib import nullcontext
import sys
from types import SimpleNamespace

import pytest

from gpuwm.core import card_room, streaming
from tilestream import card_home, last_layout

GIB = 1024 ** 3


def test_the_next_start_keeps_no_more_than_the_last_one_could(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setattr(last_layout, "_home_key", lambda cfg, d: f"home {d.tile_nx}")
    cfg = object()
    plan = lambda tile=84, budget=9 * 2**30: SimpleNamespace(tile_nx=tile, budget_bytes=budget, detail={"card_home_bytes": 1000})
    assert card_home.room_for(cfg, plan()) == 1000
    last_layout.keep_home_room(cfg, plan(), 700)
    assert card_home.room_for(cfg, plan()) == 700
    assert card_home.room_for(cfg, plan(budget=int(9 * 2**30 * 1.01))) == 700     # a reading of free memory differs a little
    assert card_home.room_for(cfg, plan(budget=10 * 2**30)) == 1000               # a wider limit plans anew
    assert card_home.room_for(cfg, plan(tile=90)) == 1000                         # other windows too
    last_layout.keep_home_room(cfg, plan(), 900)
    last_layout.keep("a domain", 100, (2, 84, 90))                                # the layouts beside it stay readable
    assert card_home.room_for(cfg, plan()) == 900 and last_layout.last("a domain", 100) == [(2, 84, 90)]


def test_a_broken_entry_is_no_entry(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setattr(last_layout, "_home_key", lambda cfg, d: "home x")
    plan = SimpleNamespace(budget_bytes=100, detail={"card_home_bytes": 1000})
    for entry in ([], [1], [1, 0], ["a", 2], {"a": 1}, [-5, 100]):
        last_layout._write({"home x": entry})
        assert last_layout.home_room(None, plan) is None


def test_the_receipt_names_the_fields(monkeypatch):
    from gpuwm.core import streaming
    detail = {"card_home_bytes": 1000}
    decision = SimpleNamespace(stream=True, explain=lambda: "", resident_bytes=1, budget_bytes=2, detail=detail)
    kept = []
    monkeypatch.setattr(last_layout, "home_room", lambda cfg, d: 900)
    monkeypatch.setattr(last_layout, "keep_home_room", lambda cfg, d, room: kept.append(room))
    note = streaming._fields_given_back(object(), decision)
    note({"state/qv": 200}, False)
    assert kept == []                                          # another program took the room: the next start plans as ever
    note({"state/qv": 200, "state/qc": 100}, True)
    assert kept == [600]
    entry = streaming.receipt_entry(streaming.StreamingOptions(mode="on"), {1: decision})
    assert entry["decisions"]["d01"]["given_back"] == {"fields": ["state/qc", "state/qv"], "bytes": 300}


@pytest.fixture
def card(monkeypatch):
    """A pool of 4 GiB on a card with 8 free, whose limit is all that counts."""
    state = SimpleNamespace(limits=[0], allocators=["the pool's"], used=1)

    class Full(Exception):
        pass

    def malloc(size):
        if size > (state.limits[-1] or 99 * GIB):
            raise Full
        return size

    pool = SimpleNamespace(get_limit=lambda: state.limits[-1], set_limit=lambda size: state.limits.append(size),
                           free_all_blocks=lambda: None, total_bytes=lambda: 4 * GIB, malloc=malloc,
                           used_bytes=lambda: state.used * GIB)
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(
        get_default_memory_pool=lambda: pool, cuda=SimpleNamespace(
            runtime=SimpleNamespace(memGetInfo=lambda: (8 * GIB, 16 * GIB), getDevice=lambda: 0),
            memory=SimpleNamespace(OutOfMemoryError=Full), get_allocator=lambda: state.allocators[-1],
            set_allocator=lambda malloc: state.allocators.append(malloc))))
    monkeypatch.setattr(streaming, "place_kernel_stack", lambda cfgs, cards=(): 0)
    state.Full = Full
    return state


def _planned(options=None):
    return streaming.limit_tile_pool(options or streaming.StreamingOptions(mode="auto"), streaming.StreamingDecision(True, "s"),
                                     outside_bytes=3 * GIB, planned_bytes=9 * GIB)


@pytest.mark.parametrize("used,held,limit", ((1, 0, 6), (7, 0, None), (1, 5, 5)))   # 9 planned less 3 outside the pool
def test_the_pool_keeps_to_the_plan_without_a_budget(card, used, held, limit):
    """THE BREAKAGE: 300 levels held more than their plan, all of it unused blocks of the pool."""
    card.used, card.limits[:] = used, [held * GIB]
    with streaming.tile_pool_scope():
        assert _planned() is None
        assert streaming.settle_tile_pool() == (limit and limit * GIB)
        assert card.limits[-1] == (limit or held) * GIB
    assert card.limits[-1] == held * GIB and card.allocators[-1] == "the pool's"


def test_a_plan_that_came_out_too_low_gives_way_once(card, capsys):
    with streaming.tile_pool_scope():
        _planned()
        assert streaming.settle_tile_pool() == 6 * GIB
        malloc = card.allocators[-1]
        assert malloc(5 * GIB) == 5 * GIB
        # A caller outside the steps gets its one request, and the limit stays.
        assert malloc(7 * GIB) == 7 * GIB and card.limits[-1] == 6 * GIB and not capsys.readouterr().err
        with card_room.steps():
            assert malloc(7 * GIB) == 7 * GIB and card.limits[-1] == 0
            assert "more card memory than its plan" in capsys.readouterr().err
            with pytest.raises(card.Full):
                malloc(100 * GIB)
        assert not capsys.readouterr().err


def test_a_limit_the_user_set_never_gives_way(card, capsys):
    with streaming.tile_pool_scope():
        _planned(streaming.StreamingOptions(mode="auto", vram_budget_bytes=9 * GIB))
        assert streaming.settle_tile_pool() == 6 * GIB
        for scope in (nullcontext, card_room.steps):
            with scope(), pytest.raises(card.Full):
                card.allocators[-1](7 * GIB)
        assert card.limits[-1] == 6 * GIB and not capsys.readouterr().err


def test_fields_go_back_before_the_limit_gives_way(card, monkeypatch, capsys):
    asked = []
    home = SimpleNamespace(returned={"state/qv": 2 * GIB, "state/qc": GIB}, remember=asked.append)
    left = ["state/qv", "state/qc"]

    def give(need):
        asked.append(need)
        if not left:
            return None
        card.limits.append(card.limits[-1] + GIB)       # what a freed block is to the next request
        return home, left.pop(0)
    monkeypatch.setattr(card_home, "give_back", give)
    with streaming.tile_pool_scope():
        _planned()
        streaming.settle_tile_pool()
        malloc = card.allocators[-1]
        assert malloc(8 * GIB) == 8 * GIB and not asked # a frame costs no field
        with card_room.steps():
            assert malloc(8 * GIB) == 8 * GIB           # after two fields
        assert asked == [6 * GIB, 5 * GIB, True, True]  # what is short each time; larger than the plan, so written down
        said = capsys.readouterr().err
        assert "qv, qc (3072 MiB) now stay in system memory" in said and "than its plan" not in said
        with card_room.steps():
            assert malloc(9 * GIB) == 9 * GIB and card.limits[-1] == 0      # none left: the plan's limit
        assert "now stay" not in capsys.readouterr().err


def test_a_radiation_call_that_can_be_narrower_says_so():
    """Its width gives way before the plan's limit does, and only while there is a narrower one."""
    from gpuwm.core.radiation_width import in_a_width_that_fits
    said = []

    def call(width):
        said.append((width, card_room.CALL_CAN_SHRINK.get()()))
        if width > 128:
            raise MemoryError
        return width
    assert in_a_width_that_fits(call, 512, least=128, cp=SimpleNamespace()) == (128, 128)
    assert said == [(512, True), (256, True), (128, False)]
    assert card_room.CALL_CAN_SHRINK.get() is None


def test_a_reserve_is_said_in_the_start_line():
    decision = lambda **d: streaming.StreamingDecision(True, "s", tile_nx=84, tile_ny=90, ntiles=6, nbuffers=2, detail=d)
    assert "512 MiB of the card stay free as a reserve" in streaming.tiles_in_plain_words({1: decision(card_margin_bytes=GIB // 2)})
    assert "reserve" not in streaming.tiles_in_plain_words({1: decision(card_home_bytes=GIB)})

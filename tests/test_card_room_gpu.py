"""A run in tiles whose card has no room for one more array gives kept fields back and writes the words of the whole domain.

The refusals come where a run can meet them: in its first step, in a radiation call, while a step is recorded, with a
window under way. What comes free is overwritten at once, so a copy or a recorded step that still had its address shows.
"""

import gc

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from test_card_home_gpu import MYNN, THOMPSON, _domains, _other_words, front_door  # noqa: E402,F401

pytestmark = pytest.mark.gpu


class Short:
    """The run's pool, and a card that is full at the moments ``when`` names, ``times`` requests long."""

    def __init__(self, pool):
        self._real, self.when, self.left, self.refused = pool, lambda: False, 0, []

    def __getattr__(self, name):
        return getattr(self._real, name)

    def malloc(self, size):
        if self.left and self.when():
            self.left -= 1
            self.refused.append(int(size))
            raise cp.cuda.memory.OutOfMemoryError(int(size), 0, 0)
        return self._real.malloc(size)


@pytest.fixture
def overwritten(monkeypatch):
    """Every array that goes back is NaN from then on, and what took its place is held to the end."""
    from tilestream import card_home
    give, seen = card_home.CardHome.give_back, []

    def spy(self, name):
        array = self.arrays[name]
        at, size = int(array.data.ptr), int(array.nbytes)
        del array
        pool = cp.get_default_memory_pool()
        held = pool.used_bytes()
        give(self, name)
        assert pool.used_bytes() < held, f"{name} went back and something still holds it on the card"
        with cp.cuda.Stream.null:           # the free blocks of another stream are never handed out
            now = pool.malloc(size)
        stream = cp.cuda.Stream(non_blocking=True)
        now.memset_async(0xFF, size, stream)
        stream.synchronize()
        seen.append((name, at, int(now.ptr), now))
    monkeypatch.setattr(card_home.CardHome, "give_back", spy)
    return seen


def _capturing():
    stream = cp.cuda.get_current_stream()
    return bool(stream.ptr) and stream.is_capturing()


def _moments(monkeypatch, tiles):
    """``{name: is it now}`` for the moments a refusal can fall in."""
    inside = []
    calls = {type(tile.physics.radiation_callable) for tile in tiles.tiled_run.tiles} - {type(None)}

    def spied(call):
        def spy(self, *a, **k):
            inside.append(1)
            try:
                return call(self, *a, **k)
            finally:
                inside.pop()
        return spy
    for radiation in calls:
        monkeypatch.setattr(radiation, "__call__", spied(radiation.__call__))
    from gpuwm.core.card_room import _STEPS
    return {"first step": _STEPS.get, "radiation": (lambda: bool(inside)) if calls else None, "recording": _capturing}


@pytest.mark.parametrize("settings", [MYNN, THOMPSON], ids=["mynn", "thompson"])
@pytest.mark.parametrize("buffers", [1, 2])
@pytest.mark.parametrize("moment", ["first step", "radiation", "recording"])
def test_fields_go_back_and_no_word_changes(front_door, monkeypatch, capfd, overwritten, settings, buffers, moment):
    from gpuwm.core import card_room, streaming
    from gpuwm.core.dycore import step
    with streaming.tile_pool_scope():
        cfg, whole, cut, tiles = _domains(settings, buffers, lambda names: names, monkeypatch)
        when = _moments(monkeypatch, tiles)[moment]
        if when is None:
            pytest.skip("this suite has no radiation")
        home, room = tiles.tiled_run._card, card_room._shared
        short = room._pool = Short(room._pool)
        short.when = when
        began = len(home.arrays)
        capfd.readouterr()
        for done in range(1, 11):
            step(whole, cfg, refl_10cm_due=False)
            # Three shortages: the first of one field, the later ones of two each.
            short.left = {1: 1, 4: 2, 7: 2}.get(done, short.left)
            tiles(cut, cfg, refl_10cm_due=False)
            assert _other_words(whole, tiles) == [], f"after step {done}"
        said = [line for line in capfd.readouterr().err.splitlines() if "now stay" in line]
    if moment == "recording" and not short.refused:
        pytest.skip("no step of this suite is recorded, or none asks the run's pool while it is")
    assert short.refused and len(home.returned) == len(short.refused) == began - len(home.arrays)
    assert len(said) == 1 and next(iter(home.returned)).partition("/")[2] in said[0]
    assert any(was == now for _, was, now, _ in overwritten)      # the freed place was used again, and held NaN
    print(moment, buffers, "given back", list(home.returned), "refused", short.refused)


def test_a_shortage_while_the_fields_are_copied_costs_none(front_door, monkeypatch):
    from gpuwm.core import card_room, streaming
    from gpuwm.core.dycore import step
    from tilestream import gather
    from tilestream.card_home import CardHome
    inside, load = [], CardHome.load
    # The first copy of a process tries the driver's batch call out and asks for a small buffer: here once more.
    monkeypatch.setattr(gather, "_BATCH_MEMCPY3D_PROBED", False)
    monkeypatch.setattr(gather, "_BATCH_MEMCPY3D_FN", None)

    def spy(self, stream):
        inside.append(1)
        try:
            load(self, stream)
        finally:
            inside.pop()
    monkeypatch.setattr(CardHome, "load", spy)
    with streaming.tile_pool_scope():
        cfg, whole, cut, tiles = _domains(MYNN, 1, lambda names: names, monkeypatch)
        home, room = tiles.tiled_run._card, card_room._shared
        short = room._pool = Short(room._pool)
        short.when, short.left = (lambda: bool(inside)), 10**9
        for _ in range(3):
            step(whole, cfg, refl_10cm_due=False)
            tiles(cut, cfg, refl_10cm_due=False)
        assert short.refused and not home.returned and _other_words(whole, tiles) == []


def test_no_field_left_ends_as_before(front_door, monkeypatch, overwritten):
    from gpuwm.core import card_room, streaming
    with streaming.tile_pool_scope():
        cfg, _, cut, tiles = _domains(MYNN, 2, lambda names: names[:2], monkeypatch)
        room = card_room._shared
        short = room._pool = Short(room._pool)
        short.when, short.left = (lambda: True), 10**9
        with pytest.raises(cp.cuda.memory.OutOfMemoryError):
            tiles(cut, cfg, refl_10cm_due=False)
        assert not tiles.tiled_run._card.arrays
    assert card_room._shared is None


def test_the_plans_own_limit_gives_way_last_and_a_users_never(monkeypatch, capfd):
    from gpuwm.core import card_room
    pool, size = cp.get_default_memory_pool(), 2**28
    gc.collect()                            # what earlier tests left must not come free in the middle
    pool.free_all_blocks()
    before, limit, ends = pool.get_limit(), int(pool.total_bytes()) + 2**24, []
    try:
        for after in (None, before):
            pool.set_limit(size=limit)
            card_room.hold(ends.append, plan=limit, after=after)
            with card_room.steps():
                shrinks = card_room.CALL_CAN_SHRINK.set(lambda: True)
                with pytest.raises(cp.cuda.memory.OutOfMemoryError):       # the call makes itself smaller first
                    cp.empty(size, "u1")
                card_room.CALL_CAN_SHRINK.reset(shrinks)
                if after is None:
                    with pytest.raises(cp.cuda.memory.OutOfMemoryError):
                        cp.empty(size, "u1")
                else:
                    assert cp.empty(size, "u1").size == size
            assert (pool.get_limit() == limit) == (after is None)
            ends.pop()()
        assert capfd.readouterr().err.count("than its plan gave") == 1
    finally:
        pool.set_limit(size=before)

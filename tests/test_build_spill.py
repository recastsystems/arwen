"""The host overflow a streamed child is built through (gpuwm.core.build_spill)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from gpuwm.core import build_spill
from gpuwm.core.build_spill import BuildSpill


MIB = 1 << 20


class OutOfMemory(MemoryError):
    pass


class Refused(ValueError):
    pass


class Pool:
    """A CuPy memory pool's accounting, without a card."""

    def __init__(self, backing=None):
        self.backing, self.limit, self.live = backing, 0, {}

    def malloc(self, size):
        if self.limit and self.used_bytes() + size > self.limit:
            raise OutOfMemory(size)
        if self.backing is not None:
            self.backing(size)
        block = SimpleNamespace(size=size, pool=self)
        self.live[id(block)] = block
        return block

    def free(self, block):
        del self.live[id(block)]

    def used_bytes(self):
        return sum(block.size for block in self.live.values())

    total_bytes = used_bytes

    def get_limit(self):
        return self.limit

    def set_limit(self, *, size):
        self.limit = size

    def free_all_blocks(self):
        pass


@pytest.fixture
def cupy(monkeypatch):
    card = Pool()
    state = SimpleNamespace(allocator=card.malloc)
    runtime = SimpleNamespace(
        CUDARuntimeError=RuntimeError, memGetInfo=lambda: (3 << 30, 8 << 30),
        deviceSynchronize=lambda: None)
    cuda = SimpleNamespace(
        MemoryPool=Pool, runtime=runtime,
        memory=SimpleNamespace(OutOfMemoryError=OutOfMemory),
        get_allocator=lambda: state.allocator,
        set_allocator=lambda f: setattr(state, "allocator", f),
        alloc=lambda size: state.allocator(size))
    fake = SimpleNamespace(cuda=cuda, ndarray=type("ndarray", (), {}),
                           get_default_memory_pool=lambda: card,
                           get_default_pinned_memory_pool=lambda: Pool())
    monkeypatch.setitem(__import__("sys").modules, "cupy", fake)
    monkeypatch.setattr(BuildSpill, "_pin", lambda self, size: None)
    return fake


def test_a_build_that_fits_the_card_never_leaves_it(cupy):
    card = cupy.get_default_memory_pool()
    card.set_limit(size=1024 * MIB)
    spill = BuildSpill().open()
    blocks = [cupy.cuda.alloc(256 * MIB) for _ in range(4)]
    assert card.used_bytes() == card.get_limit(), "no reserve is held back"
    assert all(block.pool is card for block in blocks) and not spill.spilled
    report = spill.settle()
    assert report["build_host_peak_bytes"] == 0
    assert card.get_limit() == 1024 * MIB
    assert cupy.cuda.get_allocator() == card.malloc


def test_only_a_refused_block_goes_to_the_host_and_small_ones_keep_a_reserve(cupy):
    card = cupy.get_default_memory_pool()
    card.set_limit(size=1024 * MIB)
    spill = BuildSpill().open()
    held = [cupy.cuda.alloc(300 * MIB) for _ in range(3)]
    big = cupy.cuda.alloc(300 * MIB)
    assert big.pool is spill.host and spill.spilled
    # 124 MiB are free: less than the reserve, so a large block may not have
    # them and a small one may.
    assert cupy.cuda.alloc(20 * MIB).pool is spill.host
    small = cupy.cuda.alloc(MIB // 2)
    assert small.pool is card
    # Room beyond the reserve is the card's again.
    card.free(held[0])
    assert cupy.cuda.alloc(100 * MIB).pool is card
    assert cupy.cuda.alloc(200 * MIB).pool is spill.host
    assert spill.host_peak == 520 * MIB


def test_a_full_card_serves_even_small_blocks_from_the_host(cupy):
    card = cupy.get_default_memory_pool()
    card.set_limit(size=64 * MIB)
    spill = BuildSpill().open()
    cupy.cuda.alloc(64 * MIB)
    assert cupy.cuda.alloc(1024).pool is spill.host


def test_an_unlimited_pool_is_limited_for_the_build_only(cupy):
    card = cupy.get_default_memory_pool()
    held = card.malloc(512 * MIB)
    spill = BuildSpill().open()
    assert card.get_limit() == held.size + (3 << 30) - build_spill.CARD_CONTEXT_BYTES
    spill.close()
    assert card.get_limit() == 0


def test_a_limit_over_the_free_card_is_lowered_for_the_build(cupy):
    """A declared [tiles] budget of 8 GiB on a card with 3 GiB free: the build fills its pool to the limit."""
    card = cupy.get_default_memory_pool()
    card.set_limit(size=7 << 30)
    spill = BuildSpill().open()
    assert card.get_limit() == (3 << 30) - build_spill.CARD_CONTEXT_BYTES
    spill.close()
    assert card.get_limit() == 7 << 30


def test_a_build_keeps_to_the_card_memory_its_plan_was_given(cupy):
    """What an automatic plan leaves free on the card is free from the first minute, not only once the tiles run."""
    card = cupy.get_default_memory_pool()
    planned = (5 << 30) // 2
    spill = BuildSpill().open(planned)
    assert card.get_limit() == planned - build_spill.CARD_CONTEXT_BYTES
    spill.close()
    assert card.get_limit() == 0
    # A plan larger than what is free does not raise the limit, and a limit somebody set is kept.
    spill = BuildSpill().open(8 << 30)
    assert card.get_limit() == (3 << 30) - build_spill.CARD_CONTEXT_BYTES
    spill.close()
    card.set_limit(size=1 << 30)
    spill = BuildSpill().open(planned)
    assert card.get_limit() == 1 << 30
    spill.close()
    assert card.get_limit() == 1 << 30


def test_a_refused_open_changes_nothing(cupy):
    def refuse(_):
        raise ValueError("Can't change the global allocator inside `using_allocator` context manager")

    cupy.cuda.set_allocator = refuse
    with pytest.raises(ValueError):
        BuildSpill().open()
    assert cupy.get_default_memory_pool().get_limit() == 0
    assert build_spill.shared_allocator() == cupy.get_default_memory_pool().malloc


def test_an_array_kept_for_the_process_takes_the_builds_allocator(cupy):
    card = cupy.get_default_memory_pool()
    assert build_spill.shared_allocator() == card.malloc
    spill = BuildSpill().open()
    assert build_spill.shared_allocator() == spill.malloc
    spill.close()
    assert build_spill.shared_allocator() == card.malloc


def test_a_store_is_refused_for_the_memory_other_programs_hold(monkeypatch, capsys):
    from gpuwm.core import streaming
    from tilestream import hoststore

    gib = 1 << 30
    monkeypatch.delenv("GPUWM_NO_MEMORY_GATE", raising=False)
    monkeypatch.setattr(hoststore, "host_memory", lambda: {"total": 64 * gib, "available": 20 * gib})
    # A quarter of the store's own 8 GiB reserve is kept.
    assert build_spill.available_host_bytes() == 18 * gib
    streaming.require_store_room(18 * gib)
    with pytest.raises(hoststore.HostStoreError, match=r"29\.00 GiB.*18\.00 GiB free for it now"):
        streaming.require_store_room(29 * gib)
    assert not capsys.readouterr().err
    # A child the card builds, and a run told to skip the gate, are warned.
    streaming.require_store_room(29 * gib, refuse=False)
    assert "18.00 GiB free for it now" in capsys.readouterr().err
    monkeypatch.setenv("GPUWM_NO_MEMORY_GATE", "1")
    streaming.require_store_room(29 * gib)
    assert "18.00 GiB free for it now" in capsys.readouterr().err


def test_closing_twice_and_a_kept_allocator_stay_on_the_card(cupy):
    card = cupy.get_default_memory_pool()
    card.set_limit(size=64 * MIB)
    spill = BuildSpill().open()
    kept = cupy.cuda.get_allocator()
    spill.close()
    card.set_limit(size=32 * MIB)
    spill.close()
    assert card.get_limit() == 32 * MIB, "the second close changes nothing"
    assert kept(MIB).pool is card
    with pytest.raises(OutOfMemory):
        kept(64 * MIB)
    assert spill.host.used_bytes() == 0


@pytest.mark.parametrize("failure", ["driver", "host"])
def test_host_memory_that_cannot_be_pinned_is_the_callers_refusal(
        cupy, monkeypatch, failure):
    from tilestream.hoststore import HostMemoryExhausted

    def pin(self, size):
        if failure == "driver":
            raise RuntimeError("cudaErrorMemoryAllocation")
        raise HostMemoryExhausted("only 1.00 GiB is available")

    card = cupy.get_default_memory_pool()
    card.set_limit(size=1024 * MIB)
    monkeypatch.setattr(BuildSpill, "_pin", pin)
    BuildSpill(refuse=Refused).open()
    cupy.cuda.alloc(1024 * MIB)
    with pytest.raises(Refused, match=r"1\.00 GiB on the card.*at least 2\.00 GiB"):
        cupy.cuda.alloc(2048 * MIB)


def test_memory_left_behind_by_something_that_is_no_array_is_refused(cupy):
    card = cupy.get_default_memory_pool()
    card.set_limit(size=64 * MIB)
    spill = BuildSpill(refuse=Refused).open()
    kept = [cupy.cuda.alloc(64 * MIB), cupy.cuda.alloc(32 * MIB)]
    with pytest.raises(Refused, match=str(32 * MIB)):
        spill.settle()
    del kept


def test_the_pool_scope_closes_a_build_that_raised(cupy):
    from gpuwm.core import streaming

    card = cupy.get_default_memory_pool()
    with pytest.raises(ZeroDivisionError):
        with streaming.tile_pool_scope():
            spill = BuildSpill()
            streaming.at_pool_scope_exit(spill.close)
            spill.open()
            1 / 0
    assert cupy.cuda.get_allocator() == card.malloc and card.get_limit() == 0

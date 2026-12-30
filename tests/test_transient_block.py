"""The transient block: leases carve from offset 0, one lease at a time, and
the block grows to the high-water mark at the next lease (CPU, numpy)."""
import numpy as np
import pytest

from gpuwm.core.transient_block import TransientBlock, borrowing, current_block


def test_two_leases_share_the_same_bytes_in_turn():
    block = TransientBlock(np)
    first = block.lease("mynn_pbl", need=4096)
    a = first.array((256,), np.float32)
    first.close()
    second = block.lease("rrtmg_sw")
    b = second.take(1024)
    second.close()
    assert a.__array_interface__["data"][0] == b.__array_interface__["data"][0]
    assert block.capacity >= 4096 and block.grows == 1


def test_a_second_scheme_cannot_lease_an_open_block():
    block = TransientBlock(np)
    held = block.lease("mynn_pbl", need=64)
    with pytest.raises(RuntimeError, match="two schemes would write the same bytes"):
        block.lease("rrtmg_sw")
    held.close()
    block.lease("rrtmg_sw").close()


def test_a_stale_lease_of_the_same_scheme_is_closed_not_refused():
    block = TransientBlock(np)
    block.lease("mynn_pbl", need=64)          # an exception path never closed it
    block.lease("mynn_pbl", need=64).close()


def test_overflow_comes_from_the_pool_and_grows_the_block_next_time():
    block = TransientBlock(np)
    lease = block.lease("rrtmg_sw")
    lease.take(3 << 20)
    lease.close()
    assert block.overflow_bytes == 3 << 20 and block.capacity == 0
    block.lease("mynn_pbl").close()
    assert block.capacity >= 3 << 20 and block.grows == 1


def test_borrowing_scope_is_per_call():
    block = TransientBlock(np)
    assert current_block() is None
    with borrowing(block):
        assert current_block() is block
    assert current_block() is None


def test_an_engine_window_is_shared_by_mcica_and_the_engine_and_closed_by_the_adapter():
    from gpuwm.core.transient_block import close_window, open_window, scratch_lease
    block = TransientBlock(np)
    with borrowing(block):
        window = open_window("rrtmg_sw_window")
        lease, owned = scratch_lease("rrtmg_sw")
        assert lease is window and not owned        # the engine never closes it
        first = window.take(1024)
        second = lease.take(1024)
        assert second.__array_interface__["data"][0] != first.__array_interface__["data"][0]
        close_window(window)
        mynn = block.lease("mynn_pbl")              # the block is free again
        mynn.close()
        lease, owned = scratch_lease("rrtmg_lw")    # no window: a lease of its own
        assert owned
        lease.close()
    assert current_block() is None


def test_a_radiation_call_without_room_gives_its_share_of_the_block_back():
    from gpuwm.core.transient_block import close_window, open_window
    block = TransientBlock(np)
    block.lease("mynn_pbl", need=3 << 20).close()
    with borrowing(block):
        window = open_window("rrtmg_sw_window")
        window.take(9 << 20)
        close_window(window)
        open_window("rrtmg_sw_window")                  # The second window has the block at its full size, and fails.
        assert block.capacity == 9 << 20
    block.give_back_radiation()
    assert block.capacity == 0 and block.high_water == 3 << 20
    block.lease("rrtmg_lw_window").close()
    assert block.capacity == 3 << 20                    # What the boundary layer needs is still counted.
    block.give_back_radiation()
    assert block.capacity == 3 << 20                    # Nothing of the radiation's own: the memory stays.


def test_what_another_scheme_was_promised_stays_when_the_radiation_gives_back():
    block = TransientBlock(np)
    block.ask(5 << 20)
    lease = block.lease("rrtmg_lw_window")
    lease.take(8 << 20)
    lease.close()
    held = block.lease("cumulus")
    block.give_back_radiation()
    assert block.capacity == 8 << 20                    # Somebody works in it.
    held.close()
    block.give_back_radiation()
    assert block.capacity == 0 and block.high_water == 5 << 20


def test_the_radiation_of_a_deep_column_works_in_the_block_as_it_is():
    from gpuwm.core.transient_block import close_window, open_window
    block = TransientBlock(np)
    block.radiation_may_grow(False)
    for made, left in ((0, 0), (5 << 20, 5 << 20)):
        block.lease("mynn_pbl", need=made).close()
        for _ in range(2):                              # The second window had the first one's size before.
            with borrowing(block):
                window = open_window("rrtmg_sw_window")
                before = block.overflow_bytes
                arrays = [window.take(3 << 20), window.take(3 << 20), window.take(2 << 20)]
                inside = [np.shares_memory(a, block.buffer) for a in arrays] if made else [False] * 3
                assert inside == ([True, False, True] if made else [False] * 3)     # A gap still takes what fits.
                assert block.overflow_bytes - before == (3 << 20 if made else 8 << 20)
                assert window.take(0).size == 0         # No column in the light, and no block yet.
                close_window(window)
            assert block.capacity == left == block.high_water
    block.radiation_may_grow(True)
    window = block.lease("rrtmg_sw_window")
    window.take(9 << 20)
    window.close()
    block.lease("rrtmg_sw_window").close()
    assert block.capacity == 9 << 20


def test_a_block_the_steps_arrays_are_cut_from_does_not_step_aside():
    # Breakage: the step's slots keep their views for the run. The dropped buffer stayed on the card with them, and the
    # next call of the boundary layer made a second one beside it.
    from types import SimpleNamespace
    from gpuwm.core import step_scratch
    block = TransientBlock(np)
    block.lease("mynn_pbl", need=8 << 20).close()
    state = SimpleNamespace(_transient_block=block, p=np.empty((4, 10, 10), np.float32))
    assert not block.keeps_views
    view = step_scratch._after_physics(state, 0, (4, 10, 10))
    assert np.shares_memory(view, block.buffer) and block.keeps_views and not block.step_aside()


def test_the_block_steps_aside_for_a_radiation_call_and_comes_back():
    from gpuwm.core.transient_block import close_window, open_window
    block = TransientBlock(np)
    block.lease("mynn_pbl", need=9 << 20).close()
    assert block.step_aside() and block.capacity == 0
    with borrowing(block):
        window = open_window("rrtmg_lw_window")
        window.take(3 << 20)
        close_window(window)
        window = open_window("rrtmg_sw_window")
        assert block.capacity == 3 << 20                # The call holds what it takes and no more.
        close_window(window)
    block.come_back()
    block.lease("cumulus").close()
    assert block.capacity == 9 << 20                    # A scheme that takes what there is finds it again.
    block.keeps_views = True
    assert not block.step_aside() and block.capacity == 9 << 20

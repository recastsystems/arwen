"""A radiation call the card has no room for is made again in half the width.

A radiation scheme works on some of a domain's columns at a time and chooses how many by the memory that is free. Free
memory is no promise: the pool may have it in pieces, and a later call may find less than the first one, whose width
was kept. Such a call ended the forecast. The columns do not know each other, so the width is not in the result, and
the call can be made again with fewer of them.

:func:`in_a_width_that_fits` is the rule for RRTM longwave and RTE+RRTMGP. The older RRTMG has its own form of it
(:func:`gpuwm.core.rrtmg_legacy._with_a_width_that_fits`), which also moves the block it shares with the other schemes.
:func:`leave_card_room` is for all three. ``tests/test_radiation_call_without_room.py`` lists every scheme with what it
does.
"""
from __future__ import annotations

import sys


def _stands_still(cp) -> bool:
    """Whether the card may not be asked now: NumPy in place of CuPy, or a step that is being recorded."""
    from gpuwm.core.rrtm_lw import _stream_is_capturing
    return getattr(cp, "cuda", None) is None or _stream_is_capturing(cp)


def in_a_width_that_fits(call, width, *, least: int, cp, taken=None):
    """``(call(width), width)``, with the width halved until the card has room for the call.

    ``least`` is the narrowest width, and every halved one is a multiple of it. ``taken()`` is the width the last call
    really had, where the scheme may take fewer columns than it is allowed. Inside a recorded step nothing is repeated:
    the half-made call is in the recording.
    """
    from gpuwm.core.card_room import CALL_CAN_SHRINK
    from gpuwm.core.rrtm_lw import _stream_is_capturing

    def can_shrink():               # a narrower call comes before a plan's own limit on the pool gives way
        return int(width if taken is None else taken()) > least and not _stream_is_capturing(cp)
    while True:
        token = CALL_CAN_SHRINK.set(can_shrink)
        try:
            return call(width), width
        except MemoryError:                         # CuPy's OutOfMemoryError is one
            had = int(width if taken is None else taken())
            if not can_shrink():
                raise
        finally:
            CALL_CAN_SHRINK.reset(token)
        # Out of the handler, so nothing holds the arrays of the call that failed.
        width = max(least, had // 2 // least * least)
        print(f"note: the card had no room for radiation in {had:,} columns at a time; the calls of this domain now "
              f"take at most {width:,}. The forecast is the same.", file=sys.stderr, flush=True)
        if not _stands_still(cp):
            cp.get_default_memory_pool().free_all_blocks()


def leave_card_room(cp, room_bytes: int | None = None) -> None:
    """Give the pool's unused blocks back where less than ``room_bytes`` of the card are free beside them.

    The driver makes its streams, graphs and programs outside the pool, and a call that filled the card left it none.
    """
    if _stands_still(cp):
        return
    if room_bytes is None:
        from gpuwm.core.rrtmg_legacy import DRIVER_ROOM_BYTES
        room_bytes = DRIVER_ROOM_BYTES
    pool = cp.get_default_memory_pool()
    room, limit = int(cp.cuda.runtime.memGetInfo()[0]), int(pool.get_limit())
    if limit:
        room = min(room, limit - int(pool.total_bytes()))
    if room < room_bytes:
        pool.free_all_blocks()

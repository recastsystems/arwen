"""What gives way, and in which order, when a run in tiles asks the card for more than it has left.

A plan counts what a run holds, and a count can come out short: a suite nobody read block by block, a second program on
the card. Such a run ended at the request, some with gigabytes of fields on the card that could as well have lain in
system memory. Here the request finds room, cheapest first:

1. the pool gives its unused blocks back and asks again (CuPy does that by itself);
2. the fields the plan keeps on the card go back to system memory, one at a time (:mod:`tilestream.card_home`): each step
   sends them from then on;
3. the call that asked is made again in smaller pieces, where it can be (:data:`CALL_CAN_SHRINK`);
4. the pool's limit goes, where it is the plan's own. A limit somebody set never does.

Then the request is refused as before. This holds for what the steps ask for (:func:`steps`). A caller outside them, the
writer of a history frame say, has another way when the card refuses: it costs no field, and the plan's limit is only
lifted for its one request.

None of it changes a word of the forecast. The run says it once, its receipt has
the fields (``given_back`` of the domain's entry), and the next start of the same domain with the same windows, limit
and card keeps no more than this one could (:func:`tilestream.last_layout.home_room`).
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import os
import sys
import threading

#: Set by a call that can be made again in smaller pieces, for as long as it runs: a function that says whether it still can.
CALL_CAN_SHRINK = ContextVar("call_can_shrink", default=None)
_STEPS = ContextVar("card_room_steps", default=False)
#: What the memory pool of a run in one piece may hold under a limit of the user, or None (:func:`keep_within`).
_LIMIT = None


def keep_within(pool_bytes) -> None:
    """A radiation call widens, and a history frame is copied on the card, only while the pool stays inside ``pool_bytes``.

    None: into all the card has free. THE BREAKAGE THIS PREVENTS: a run in one piece under [tiles] vram_budget_bytes is
    planned with the call and the frame that fit the limit. Both ask the card what is free, and a larger one has room for
    four waves and a whole frame: the run would pass the limit it was admitted under.
    """
    global _LIMIT
    _LIMIT = None if pool_bytes is None else int(pool_bytes)


def left(free, held) -> int:
    """``free`` bytes of the card, or less where the limit leaves less to a pool that holds ``held``."""
    return int(free) if _LIMIT is None else min(int(free), max(0, _LIMIT - int(held)))


@contextmanager
def steps(on=True):
    """A sweep over the windows: what is asked for in here must be there."""
    token = _STEPS.set(on)
    try:
        yield
    finally:
        _STEPS.reset(token)


def copies():
    """The copies of the kept fields themselves: they hold the arrays, so one given back in the middle frees nothing.

    THE BREAKAGE: the first copy of a sweep asks for a small staging buffer and does without it where there is none. The
    order below answered with a field out of the list that was being copied: ``KeyError: 'diag/olr'``.
    """
    return steps(False)


class CardRoom:
    """The ``malloc`` of a memory pool with that order behind it. ``over`` serves another pool of the same run."""

    def __init__(self, pool, *, plan=None, after=None):
        import cupy as cp
        self._cp, self._pool = cp, pool
        #: The plan's own limit on the pool, and what the pool goes back to when it gives way.
        self.plan, self._after = plan, after
        self._said = False
        self._busy: set = set()

    def malloc(self, size):
        return self._from(self._pool, size)

    def over(self, pool):
        return lambda size: self._from(pool, size)

    def _from(self, pool, size):
        full = self._cp.cuda.memory.OutOfMemoryError
        me = threading.get_ident()
        try:
            return pool.malloc(size)
        except full as error:
            if me in self._busy:            # what is asked for while a field goes back
                raise
            refused = error
        if not _STEPS.get():
            return self._once(pool, size, refused)
        self._busy.add(me)
        try:
            return self._find(pool, size, full, refused)
        finally:
            self._busy.discard(me)

    def _once(self, pool, size, refused):
        if pool is not self._pool or self._after is None:
            raise refused
        limit = pool.get_limit()
        pool.set_limit(size=self._after)
        try:
            return pool.malloc(size)
        finally:
            pool.set_limit(size=limit)

    def _find(self, pool, size, full, refused):
        from tilestream import card_home
        gone = []
        beyond_the_plan = self.plan is not None and int(self._pool.total_bytes()) + int(size) > self.plan
        while (went := card_home.give_back(self._missing(pool, size))) is not None:
            gone.append(went)
            self._pool.free_all_blocks()
            try:
                memory = pool.malloc(size)
            except full as error:
                refused = error
                continue
            self._note(gone, beyond_the_plan)
            return memory
        if gone:
            self._note(gone, beyond_the_plan)
        shrink = CALL_CAN_SHRINK.get()
        if (shrink is None or not shrink()) and pool is self._pool and self._after is not None:
            after, self._after = self._after, None
            pool.set_limit(size=after)
            print(f"tiles: the run needs more card memory than its plan gave the arrays ({self.plan / 2**30:.2f} GiB); it "
                  "goes on with what the card has free", file=sys.stderr, flush=True)
            return pool.malloc(size)
        raise refused

    def _missing(self, pool, size) -> int:
        """Bytes that must come free on the card, or in the pool's limit, before ``size`` more can be had."""
        short = int(size) - int(self._cp.cuda.runtime.memGetInfo()[0])
        limit = int(pool.get_limit())
        if limit:
            short = max(short, int(pool.total_bytes()) + int(size) - limit)
        return short if short > 0 else int(size)

    def _note(self, gone, beyond_the_plan):
        """One line for the whole run; the receipt has every field, and the next start what is left to them."""
        for home, _ in gone:
            home.remember(beyond_the_plan)
        if not self._said:
            self._said = True
            names = [name.partition("/")[2] or name for _, name in gone]
            size = sum(home.returned[name] for home, name in gone)
            print(f"tiles: the card had no room for one more array, so {', '.join(names)} ({size / 2**20:.0f} MiB) "
                  f"now stay{'s' if len(names) == 1 else ''} in system memory. The forecast is the same; a step takes a little "
                  "longer.", file=sys.stderr, flush=True)


_shared = None


def spill_heap_bytes(cfgs) -> int:
    """The heap a deep column of Grell-Freitas continues in, outside every pool from its first launch on; else 0.

    With the 8 MiB the driver may round up: on an RTX 5080 the 256 MiB took 259 and a stack of 455 MiB 457.
    """
    from gpuwm.core.gfl_lanes import SPILL_HEAP_BYTES
    lanes = any(3 in (cfg.cu_physics, cfg.shcu_physics) and getattr(cfg, "cu_gf_version", "") == "gfl_873b414"
                for cfg in cfgs)
    return SPILL_HEAP_BYTES + (8 << 20) if lanes else 0


#: Card memory this process may take in all, in MiB, as the driver counts it: a user's own ceiling, for a card shared with a game.
MEMORY_ENV = "GPUWM_CARD_MEMORY_MIB"
#: Kept free under that ceiling for what the driver takes beside the pool once the steps run: the code of the kernels a run
#: loads after its start. THE BREAKAGE: without it four runs of two domains went 70 to 132 MiB over their ceiling.
LOADED_LATER_BYTES = 160 << 20
#: The pool's limit :func:`keep_inside` has set, and the one it found.
_kept: tuple[int, int] | None = None


def ceiling_bytes() -> int | None:
    """``GPUWM_CARD_MEMORY_MIB`` in bytes, None without one."""
    raw = os.environ.get(MEMORY_ENV, "").strip()
    if raw in ("", "0"):
        return None
    if not raw.isdigit() or int(raw) < 512:
        raise ValueError(f"{MEMORY_ENV} takes whole MiB from 512 on, or 0 for no ceiling, got {raw!r}")
    return int(raw) << 20


def keep_to_lease(at_exit, cfgs=()) -> int | None:
    """Hold the pool, its unused blocks among them, to what a memory lease or the user's ceiling leaves beside the driver's
    context, the kernels' stack and the heap the domains ``cfgs`` need. Returns the limit, None without either. Somebody set
    this one, so it never gives way.

    A run held whole was priced inside the lease and its pool then took what was free: blocks it had used once.
    THE BREAKAGE: 382 x 306 x 49 with Grell-Freitas under a lease of 14,000 MiB held 14,236; its heap was in no count.
    """
    from gpuwm.core.card_queue import granted_cards
    from gpuwm.core.device_probe import pool_lease_budget_bytes
    ceiling = ceiling_bytes()
    if not granted_cards() and ceiling is None:
        return None
    import cupy as cp
    lease = pool_lease_budget_bytes(int(cp.cuda.runtime.getDevice())) if granted_cards() else None
    if lease is None and ceiling is None:
        return None
    if lease is None or (ceiling is not None and ceiling < lease):
        lease, whose, way_out = ceiling, f"{MEMORY_ENV} gives this run", "Raise it, or draw a smaller box"
        later = LOADED_LATER_BYTES
    else:
        whose, way_out = "the card queue leased this run", "Ask the queue for a larger lease, or draw a smaller box"
        later = 0
    from gpuwm.core import kernel_stack, preflight
    profile = preflight.live_device_local_memory_profile()
    beside = kernel_stack.held_bytes() + int(preflight.CUDA_CONTEXT_BYTES if profile is None else profile.cuda_context_bytes)
    beside += spill_heap_bytes(cfgs) + later
    pool = cp.get_default_memory_pool()
    limit, before = lease - beside, int(pool.get_limit())
    if limit <= int(pool.used_bytes()):
        from gpuwm.core.streaming import StreamingRefused
        raise StreamingRefused(
            f"{whose} {lease / 2**30:.2f} GiB of graphics memory. The driver and the kernels take "
            f"{beside / 2**30:.2f} GiB of it and the start of the run {pool.used_bytes() / 2**30:.2f} GiB, so no step fits. "
            f"{way_out}", resource="vram", budget_bytes=lease)
    if before and before <= limit:
        return before
    pool.free_all_blocks()
    at_exit(lambda: pool.set_limit(size=before))
    pool.set_limit(size=limit)
    return limit


def keep_inside(total_mib, cfgs=()) -> int:
    """For a program that runs the engine itself: the whole process stays inside ``total_mib`` MiB of the card from here on.

    Call it after the model is built and before its first step. Runs of the ``gpuwm`` command read ``GPUWM_CARD_MEMORY_MIB``
    themselves. Called again it sets the new number, also a larger one. Returns the pool's limit in bytes; the rest is the
    driver's context and the kernels.
    """
    global _kept
    before = os.environ.get(MEMORY_ENV)
    os.environ[MEMORY_ENV] = str(int(total_mib))
    try:
        ceiling_bytes()
    except ValueError:
        os.environ.pop(MEMORY_ENV) if before is None else os.environ.update({MEMORY_ENV: before})
        raise
    import cupy as cp
    pool = cp.get_default_memory_pool()
    mine = _kept is not None and int(pool.get_limit()) == _kept[0]
    found = _kept[1] if mine else int(pool.get_limit())
    if mine:                                    # its own limit of the last call is nobody else's wish
        pool.set_limit(size=found)
    try:
        limit = keep_to_lease(lambda undo: None, cfgs)
    except Exception:
        if mine:
            pool.set_limit(size=_kept[0])
        raise
    _kept = (limit, found) if limit != found else None
    return limit


def hold(at_exit, *, plan=None, after=None):
    """Put the order behind CuPy's allocator until ``at_exit`` calls back. Once for each run; a later call may add the plan's limit."""
    global _shared
    import cupy as cp
    if _shared is not None:
        if plan is not None:
            _shared.plan, _shared._after = plan, after
        return _shared
    room = CardRoom(cp.get_default_memory_pool(), plan=plan, after=after)
    before = cp.cuda.get_allocator()
    try:
        cp.cuda.set_allocator(room.malloc)
    except ValueError:                      # inside another owner's ``using_allocator``: its pool, its rules
        return None
    _shared = room

    def end():
        global _shared
        _shared = None
        cp.cuda.set_allocator(before)
    at_exit(end)
    return room


def malloc_of(pool):
    """``pool.malloc``; in a run in tiles with the order above behind it, for a step that is recorded in a pool of its own."""
    return pool.malloc if _shared is None else _shared.over(pool)

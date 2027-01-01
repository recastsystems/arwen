"""One device byte buffer that scheme-local scratch of disjoint lifetimes borrows.

THE WASTE IT REMOVES (perf/308-hrrr-suite-memory, 26 Nov 2026).  A pool ledger of
the HRRR suite (Thompson mp28, MYNN gsd_41, RUC, legacy RRTMG) at 316 x 306 x 49 on
an RTX PRO 6000, every CuPy allocation by its call site, put the forecast's pool peak
at 16.6 GiB, and two scheme workspaces held 11.9 GiB of it at the same moment:

* MYNN's declared workspace, 5.27 GiB (37 slots from ``DomainState.scratch``), held
  for the whole run although every slot in it is written before it is read inside
  one ``mynn_pbl_step`` (preflight ``ScratchSlotLifetime`` "write_before_read",
  enforced by ``MynnPblScratch.poison``);
* the legacy RRTMG batched chain's per-call workspace (``SWBatchScratch`` and
  ``LWBatchScratch`` ``take`` slots, 5.0 GiB for the shortwave at the 4-wave width),
  which lives only inside one engine call.

The two never run at once: they are issued one after the other on the domain's one
stream.  So both now borrow the same bytes: the peak holds the larger of the two,
not their sum.  The arithmetic is untouched -- only the addresses the kernels are
handed change -- so the forecast is byte for byte the same.

HOW.  ``DomainState.transient_block()`` returns this object.  A scheme opens a
:class:`Lease` for the length of its call and carves its slots from offset 0 with
:meth:`Lease.take`.  One lease at a time: a second ``lease`` while one is open
raises, which is the breakage the guard names (two schemes writing one buffer,
silent corruption).  A lease that asks for more than the block holds gets the rest
from the pool for that call and the block is grown to the high-water mark at the
next lease, when nothing borrows it; growing frees the cached pool blocks once
(``free_all_blocks``) so the old block and the overflow go back to the driver
instead of staying in the pool's cache.

Stream rule: a lease's kernels and the next lease's kernels must be ordered on one
stream (a domain's physics is).  ``TRANSIENT_BLOCK`` is set per call by the legacy
radiation adapter, so the radiation engines borrow from the calling domain's block.
"""
from __future__ import annotations

import contextlib
import threading

import numpy as np

#: Byte alignment of every carved slot (the CuPy pool's own allocation unit).
ALIGN = 512
#: The block grows in whole MiB, so a few bytes of drift do not reallocate it.
GROW_QUANTUM = 1 << 20
#: How the names of the older RRTMG's leases begin.
RADIATION = "rrtmg_"


def _round_up(n: int, unit: int) -> int:
    return -(-int(n) // unit) * unit


class TransientBlock:
    """The borrowed device buffer of one domain (see the module docstring)."""

    def __init__(self, xp):
        self.xp = xp
        self.buffer = None
        #: The most bytes any lease has asked for (carved plus overflow).
        self.high_water = 0
        #: The same without the radiation's leases (:meth:`give_back_radiation`).
        self.beside_radiation = 0
        self.active = None
        #: Whether cumulus works here between the boundary layer and the dynamics (gpuwm.core.gfl_lanes.work_in_block).
        self.lends_cumulus = False
        #: Whether arrays cut from the buffer outlive their lease (gpuwm.core.resident_workspace.bind,
        #: gpuwm.core.step_scratch): the buffer then stays on the card whatever is dropped here.
        self.keeps_views = False
        #: Whether the radiation's leases make the block larger (:meth:`radiation_may_grow`).
        self.radiation_grows = True
        #: Receipt counters: block reallocations and bytes served from the pool.
        self.grows = 0
        self.overflow_bytes = 0

    @property
    def capacity(self) -> int:
        return 0 if self.buffer is None else int(self.buffer.nbytes)

    def lease(self, owner: str, need: int = 0, *, guest: bool = False) -> "Lease":
        """The block for one scheme call; a ``guest`` takes it as large as it is and asks for no size of its own."""
        if self.active is not None and self.active.owner == owner:
            # A scheme never nests its own calls: a lease of the same owner
            # still open is one an exception left behind; its views are dead.
            self.active.close()
        if self.active is not None:
            raise RuntimeError(
                f"transient block: {owner!r} asked for a lease while "
                f"{self.active.owner!r} holds it; two schemes would write the "
                "same bytes (gpuwm.core.transient_block)")
        want = max(int(self.high_water), int(need))
        radiation = owner.startswith(RADIATION)
        if not radiation and not guest:
            self.beside_radiation = max(self.beside_radiation, int(need))
        guest = guest or (radiation and not self.radiation_grows)
        if want > self.capacity and not guest:
            self._drop()
            self.buffer = self.xp.empty(_round_up(want, GROW_QUANTUM), dtype=np.uint8)
            self.grows += 1
        lease = Lease(self, owner, guest)
        self.active = lease
        return lease

    def radiation_may_grow(self, grows: bool) -> None:
        """Whether the radiation's calls set the block's size, or work in what the other schemes made it.

        THE BREAKAGE: 320 x 280 x 129 in tiles on 5,120 MiB. The first radiation call came before the step had made its
        arrays, took one wave and left a block of 1,852 MiB for the whole run. The microphysics' tables, counted in the
        plan, had no room in the same step. A later call that made the block larger would have cost the old buffer
        too: the step's arrays cut from it keep it on the card. So the calls of a deep column take what the block has,
        and the rest from the pool, which gives unused memory back where a later request finds no room.
        """
        self.radiation_grows = bool(grows)

    def _drop(self) -> None:
        self.buffer = None
        if self.xp.__name__ == "cupy":
            self.xp.get_default_memory_pool().free_all_blocks()
            # An ensemble member allocates from its own pool, and the
            # block just dropped went back there.
            own = getattr(getattr(self.xp.cuda.get_allocator(), "__self__", None), "pool", None)
            if own is not None:
                own.free_all_blocks()

    def ask(self, nbytes: int) -> None:
        """Have room for ``nbytes`` from the next lease on, for a scheme that takes what the block has."""
        self.high_water = max(int(self.high_water), int(nbytes))
        self.beside_radiation = max(self.beside_radiation, int(nbytes))

    def give_back_radiation(self) -> None:
        """Give back what only the radiation asked for, before a call that takes fewer columns at a time.

        THE BREAKAGE: 320 x 280 x 129 in tiles on 6,144 MiB. The first radiation call grew the block to 1,852 MiB, found
        no room for its next array and was made again in fewer columns, beside the same 1,852 MiB: the run ended in its
        first step at the least width too.
        """
        if self.active is not None and self.active.owner.startswith(RADIATION):
            self.active.close()                     # Left behind by the call that failed.
        if self.active is None:
            self.high_water = self.beside_radiation
            if self.capacity > _round_up(self.high_water, GROW_QUANTUM):
                self._drop()

    def step_aside(self) -> bool:
        """Give the whole buffer back for one radiation call, which then holds only what it takes itself.

        THE BREAKAGE: 320 x 280 x 129 in tiles on 6,144 MiB. MYNN's pieces had made the block 988 MiB, the narrowest
        radiation call used a third of it and put 762 MiB of its own beside it. The plan counts the larger of the two
        phases, not both, and the run ended 28 MiB short at its second radiation call.
        """
        if self.active is not None and self.active.owner.startswith(RADIATION):
            self.active.close()                     # Left behind by the call that failed.
        if self.active is not None or self.keeps_views:
            return False
        self.high_water = 0
        self._drop()
        return True

    def come_back(self) -> None:
        """After such a call: the next lease has the room the other schemes asked for again."""
        self.high_water = max(int(self.high_water), int(self.beside_radiation))

    def receipt(self) -> dict:
        return {"capacity_bytes": self.capacity, "high_water_bytes": int(self.high_water),
                "grows": int(self.grows), "overflow_bytes": int(self.overflow_bytes)}


class Lease:
    """One scheme call's borrowing of a :class:`TransientBlock`."""

    def __init__(self, block: TransientBlock, owner: str, guest: bool = False):
        self.block = block
        self.owner = owner
        #: A lease that leaves the block's size alone: an array the block has no room for takes no place in it.
        self.guest = guest
        self.offset = 0
        self.closed = False

    def take(self, nbytes: int) -> object:
        """``nbytes`` (uint8) carved after everything this lease took before."""
        if self.closed:
            raise RuntimeError(f"transient block: {self.owner!r} took from a closed lease")
        nbytes = int(nbytes)
        start = _round_up(self.offset, ALIGN)
        block = self.block
        fits = block.buffer is not None and start + nbytes <= block.capacity      # An empty array fits in no block too.
        if fits or not self.guest:
            self.offset = start + nbytes
        if fits:
            return block.buffer[start:start + nbytes]
        block.overflow_bytes += nbytes
        return block.xp.empty(nbytes, dtype=np.uint8)

    def array(self, shape, dtype):
        shape = tuple(int(s) for s in shape)
        count = 1
        for s in shape:
            count *= s
        dtype = np.dtype(dtype)
        return self.take(count * dtype.itemsize).view(dtype).reshape(shape)

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        block = self.block
        block.high_water = max(int(block.high_water), int(self.offset))
        if not self.owner.startswith(RADIATION) and not self.guest:
            block.beside_radiation = max(block.beside_radiation, int(self.offset))
        if block.active is self:
            block.active = None

    def __del__(self):  # a lease dropped without close (an exception path) frees the block
        try:
            self.close()
        except Exception:  # noqa: BLE001 - interpreter teardown
            pass


_CURRENT = threading.local()


#: The MYNN versions whose work lies in the block: the split solver's, and 6.1.1 (:func:`lent`).
BORROWERS = ("wrf_461", "gsd_41", "mynn_v611")


def mynn_borrows(state, bl_mynn_version: str) -> bool:
    """MYNN's split solver, or 6.1.1, on a domain with no shared scratch arena (a
    single-domain run): its write-before-read slots borrow the block.  The
    nested runs' arena already shares those slots between domains, and the
    generated whole-column solvers (wrf_471, wrf_480) own their workspace."""
    return (bl_mynn_version in BORROWERS
            and hasattr(state, "transient_block")
            and getattr(state, "_scratch_arena", None) is None)


def radiation_borrows_config(run, *, domains: int) -> bool:
    """:func:`radiation_borrows` from a run's configuration alone (the memory
    estimator's side of the same rule): one domain, MYNN's split solver."""
    return (int(domains) == 1
            and int(getattr(run, "bl_pbl_physics", 0) or 0) == 5
            and getattr(run, "bl_mynn_version", "wrf_461") in BORROWERS)


def radiation_borrows(state, cfg) -> bool:
    """The legacy RRTMG engines borrow the block only where MYNN does, so the
    bytes they borrow are bytes the domain already holds for MYNN; every other
    configuration keeps its per-call pool workspace exactly as before."""
    return (int(getattr(cfg, "bl_pbl_physics", 0) or 0) == 5
            and mynn_borrows(state, getattr(cfg, "bl_mynn_version", "wrf_461")))


@contextlib.contextmanager
def lent(state, owner: str, least: int, most: int = 0):
    """The work memory of one call of a scheme: ``(array, bytes)``, ``array(shape, dtype)`` carving what the call needs.

    A domain that runs alone lends its block. The domains of a nest step one after another and share the arena of the
    card's column schemes (:mod:`gpuwm.core.column_scratch`), as a call without a state does. A scheme that is faster with
    more room says ``most``: it gets what the block has already, up to that, and never makes it larger than ``least``.

    THE BREAKAGE THIS PREVENTS (30 Dec 2026, hrrr_next, 320 x 320 x 49): MYNN 6.1.1 took 40 % of the free memory at the
    first step and kept it, beside TEMPO's block, RUC's and the hail stage's, and the run ended in that step on 11 GiB.
    """
    import cupy as cp
    block = None
    if hasattr(state, "transient_block") and getattr(state, "_scratch_arena", None) is None:
        block = state.transient_block()
    if block is not None and block.active is None and not cp.cuda.get_current_stream().is_capturing():
        size = max(int(least), min(int(most), max(block.capacity, int(block.high_water))))
        lease = block.lease(owner, size)
        try:
            yield lease.array, size
        finally:
            lease.close()
        return
    from gpuwm.core import column_scratch
    size = max(int(least), min(int(most), column_scratch.held_bytes()))
    whole, at = column_scratch.borrow(size), 0

    def array(shape, dtype):
        nonlocal at
        dtype = np.dtype(dtype)
        count = int(np.prod(shape, dtype=np.int64))
        start = _round_up(at, ALIGN)
        at = start + count * dtype.itemsize
        if at > size:
            raise ValueError(f"{owner}: its work arrays need more than the {size:,} bytes it asked for")
        return whole[start:at].view(dtype).reshape(shape)

    yield array, size


def current_block() -> TransientBlock | None:
    """The block the radiation engines borrow from on this thread, if any.
    Never while the stream captures a graph: a graph would keep the block's
    addresses after the block regrows."""
    block = getattr(_CURRENT, "block", None)
    if block is not None:
        try:
            import cupy as cp
            if cp.cuda.get_current_stream().is_capturing():
                return None
        except Exception:  # noqa: BLE001 - no capture API means no capture
            pass
    return block


def current_window() -> "Lease | None":
    """The engine window's lease on this thread (:func:`open_window`), if any."""
    return getattr(_CURRENT, "window", None)


def open_window(owner: str) -> "Lease | None":
    """Lease the borrowing call's block for one engine window.

    The legacy adapter opens one per window: the window's McICA slabs
    (rrtmg_mcica) and the engine's take slots (SWBatchScratch,
    LWBatchScratch) carve from it one after another, so they share the
    block with MYNN as the engine's slots alone did, and the next window
    starts again at offset 0 (its kernels are ordered after this window's on
    the stream).  ``None`` outside a borrowing call."""
    block = current_block()
    if block is None:
        return None
    lease = block.lease(owner)
    _CURRENT.window = lease
    return lease


def close_window(lease: "Lease | None") -> None:
    if lease is None:
        return
    if getattr(_CURRENT, "window", None) is lease:
        _CURRENT.window = None
    lease.close()


def scratch_lease(owner: str):
    """``(lease, owned)`` for an engine's take slots: the open window's
    lease (not the engine's to close), else a lease of its own on the
    borrowing call's block, else ``(None, False)``."""
    window = current_window()
    if window is not None and not window.closed:
        return window, False
    block = current_block()
    if block is None:
        return None, False
    return block.lease(owner), True


def device_empty(shape, dtype):
    """``cupy.empty`` or, inside an engine window, the window's bytes."""
    import cupy as cp
    window = current_window()
    if window is not None and not window.closed:
        return window.array(shape, dtype)
    return cp.empty(shape, dtype=dtype)


@contextlib.contextmanager
def borrowing(block: TransientBlock | None):
    """Make ``block`` the radiation engines' block for the length of a call."""
    previous = getattr(_CURRENT, "block", None)
    previous_window = getattr(_CURRENT, "window", None)
    _CURRENT.block = block
    _CURRENT.window = None
    try:
        yield block
    finally:
        stale = getattr(_CURRENT, "window", None)
        if stale is not None:
            stale.close()
        _CURRENT.block = previous
        _CURRENT.window = previous_window

"""Host memory behind the card while a streamed child is built.

A ``[tiles]`` child steps in tile buffers, but the offline child runner
first builds it whole: state, boundary tables and physics driver, from which
it writes frame zero and fills the pinned host store.  That build used to
need the whole child on the card, so a 699x630x49 child whose tiles fit a
16 GB card was refused for a build of 13.9 GiB it holds for one minute.

While a :class:`BuildSpill` is open, every CuPy allocation is served by the
card's own pool first.  A block the pool refuses is pinned host memory,
which the same kernels read and write over the bus, so the numbers are the
card's to the bit and only the build is slower.  Copies out of and into such
a block keep their order with the kernels queued on it, as on the card.

:meth:`BuildSpill.settle` ends it once the child has been released: whatever
outlives the build (a cached lookup table, the store's template) is moved to
the card, because a step that read it over the bus would be slow for the
whole forecast with nothing in the log.  It moves arrays, not card addresses
written INSIDE an array: a table of those must not be made during a build.
"""
from __future__ import annotations

import gc
import weakref

GIB = 1 << 30

#: Smaller blocks are always asked of the card first, whatever it holds.
LARGE_BLOCK_BYTES = 1 << 20

#: Once the card has refused a block, large ones leave this much of its pool
#: to the small arrays and lookup tables still to come.  Nothing is held
#: back before that: a child that fits allocates as it always has.
CARD_RESERVE_BYTES = 256 << 20

#: What must be freed on the card before a level of use it refused is tried
#: again.  A refusal costs CuPy a whole garbage collection, and a full card
#: would otherwise charge it to every small array of the build.
CARD_RETRY_BYTES = 64 << 20

#: Left outside the pool for the CUDA context, libraries and kernel locals
#: (:func:`streaming.limit_tile_pool` leaves the same).  A build fills its
#: pool to the limit, so a limit over what the card has free would end in a
#: failed kernel load instead of host memory.
CARD_CONTEXT_BYTES = 1 << 30

#: The build that is open in this process.
_open: "BuildSpill | None" = None


def shared_allocator():
    """For an array kept beyond its maker's own pool: the card's default
    pool, or the open build's allocator."""
    import cupy as cp

    return cp.get_default_memory_pool().malloc if _open is None else _open.malloc


def available_host_bytes() -> int:
    """What may be page-locked now.  The plan is judged on the computer's
    whole memory and keeps the store's full reserve; against what is free at
    the moment, a quarter of that reserve keeps the system off its
    out-of-memory killer."""
    from tilestream.hoststore import host_memory, host_reserve_bytes

    memory = host_memory()
    return max(0, int(memory["available"]) - host_reserve_bytes(memory["total"]) // 4)


class BuildSpill:
    """The allocator of one build.  ``refuse`` is the caller's error class."""

    def __init__(self, *, refuse=RuntimeError):
        import cupy as cp

        self.cp = cp
        self.refuse = refuse
        self.card = cp.get_default_memory_pool()
        #: Private: no buffer the CPU writes ever comes out of it.  A CuPy
        #: pool because it keeps a freed block for the stream that used it,
        #: which is what makes reusing it before that stream drains safe.
        self.host = cp.cuda.MemoryPool(self._pin)
        self.blocks = weakref.WeakSet()
        self.spilled = False
        self.active = False
        #: By "is it a large block": the pool use beyond which the card is
        #: not asked.  None until it has refused one.
        self.walls = {True: None, False: None}
        self.card_peak = self.host_peak = 0

    # -- the allocator -----------------------------------------------------

    def open(self, planned: int | None = None) -> "BuildSpill":
        """Serve every thread's allocations.  ``using_allocator`` would cover
        this thread only, and the parent-strip prefetch allocates on its own.

        ``planned`` is the card memory the plan gave the run, context included:
        the build keeps to it too, so what the plan leaves free for the screen
        or another program stays free from the first minute."""
        global _open
        cuda = self.cp.cuda
        # The last segment of a moving child left its store's blocks here.
        from gpuwm.core.optional_pinned import free_idle
        free_idle(self.cp)
        self._limit = int(self.card.get_limit())
        self._previous = cuda.get_allocator()
        cuda.set_allocator(self.malloc)
        self.active, _open = True, self
        free, _ = cuda.runtime.memGetInfo()
        room = max(int(self.card.total_bytes()) + int(free) - CARD_CONTEXT_BYTES, 1)
        if planned:
            room = max(min(room, int(planned) - CARD_CONTEXT_BYTES), 1)
        self.card.set_limit(size=min(self._limit or room, room))
        return self

    def close(self) -> None:
        """The card's own allocator again; a build that raised ends here."""
        global _open
        if self.active:
            self.active, _open = False, None
            self.cp.cuda.set_allocator(self._previous)
            self.card.set_limit(size=self._limit)

    def malloc(self, size):
        large = size >= LARGE_BLOCK_BYTES
        wall = self.walls[large] if self.active else None
        if wall is None or self.card.used_bytes() + size <= wall:
            try:
                block = self.card.malloc(size)
            except self.cp.cuda.memory.OutOfMemoryError:
                if not self.active:
                    raise
                self.spilled = True
                self.walls[large] = min(
                    int(self.card.used_bytes()) + size - CARD_RETRY_BYTES,
                    int(self.card.get_limit()) - (CARD_RESERVE_BYTES if large else 0))
            else:
                if large:
                    self.card_peak = max(self.card_peak, int(self.card.total_bytes()))
                return block
        try:
            return self._from_host(size)
        except self._pin_errors():
            # The blocks this build has finished with may be what is short.
            self.host.free_all_blocks()
        try:
            return self._from_host(size)
        except self._pin_errors() as error:
            held = int(self.host.total_bytes())
            raise self.refuse(
                "Building this child needs more memory than the card has, and "
                f"the rest could not be pinned in host memory: the build holds "
                f"{self.card.total_bytes() / GIB:.2f} GiB on the card and "
                f"{held / GIB:.2f} GiB in host memory, and needs at least "
                f"{(held + size) / GIB:.2f} GiB there ({error}).  Free host "
                "memory, or run a smaller child") from error

    def _from_host(self, size):
        block = self.host.malloc(size)
        self.host_peak = max(self.host_peak, int(self.host.total_bytes()))
        return block

    def _pin_errors(self):
        from tilestream.hoststore import HostStoreError

        return (self.cp.cuda.memory.OutOfMemoryError,
                self.cp.cuda.runtime.CUDARuntimeError, HostStoreError)

    def _pin(self, size):
        """One page-locked block, as the memory the private pool splits."""
        from tilestream.hoststore import (HostMemoryExhausted, PinnedBlock,
                                          transfer_lock, transfer_pin_room)

        runtime, memory = self.cp.cuda.runtime, self.cp.cuda.memory

        class Block(PinnedBlock):
            def free(self):
                if getattr(self, "ptr", 0):
                    # Kernels still queued on it must finish before the
                    # pages go back to the system.
                    runtime.deviceSynchronize()
                super().free()

        # The device dereferences these blocks, unlike a transfer store.
        # A pageable substitute would give a kernel an invalid pointer.
        with transfer_lock:
            room = transfer_pin_room(size)
            if size > room:
                raise HostMemoryExhausted(
                    f"{size / GIB:.2f} GiB asked, {room / GIB:.2f} GiB may be pinned now")
            block = Block(size)
        self.blocks.add(block)
        return memory.MemoryPointer(memory.UnownedMemory(
            block.ptr, size, block, self.cp.cuda.device.get_device_id()), 0)

    # -- the end of the build ----------------------------------------------

    def settle(self) -> dict:
        """Close, move the survivors to the card and give the pages back."""
        self.close()
        self.cp.cuda.runtime.deviceSynchronize()
        moved = self._rehome() if self.host.used_bytes() else 0
        self.host.free_all_blocks()
        left = int(self.host.used_bytes())
        if left:
            raise self.refuse(
                f"{left} bytes of this child's build are still in host memory "
                "after it was released, held by something other than an array, "
                "and every step would read them over the bus")
        return dict(build_card_peak_bytes=self.card_peak,
                    build_host_peak_bytes=self.host_peak,
                    moved_to_card_bytes=moved, left_in_host_bytes=left)

    def _survivors(self) -> list:
        spans = [(block.ptr, block.ptr + block.nbytes) for block in self.blocks]
        kind = self.cp.ndarray
        # By the block's own address: an empty view holds its block too.
        return [item for item in gc.get_objects()
                if issubclass(type(item), kind)
                and any(low <= item.data.mem.ptr < high for low, high in spans)]

    def _rehome(self) -> int:
        """Point every array left in host memory at a copy on the card.

        The array objects stay the ones their owners hold, so no cache,
        driver or view has to be told; views of one block share the copy.
        """
        cuda = self.cp.cuda
        copies = {}
        for array in self._survivors():
            old = array.data.mem
            if old.ptr not in copies:
                new = cuda.alloc(old.size)
                cuda.runtime.memcpy(new.ptr, old.ptr, old.size,
                                    cuda.runtime.memcpyDefault)
                copies[old.ptr] = new
            layout = (array.shape, array.strides, array.dtype)
            data = copies[old.ptr] + (array.data.ptr - old.ptr)
            # An empty shape leaves the array's own in place (CuPy appends).
            array._init((), array.dtype, data, array.strides)
            if ((array.shape, array.strides, array.dtype) != layout
                    or array.data.ptr != data.ptr):
                raise self.refuse(
                    f"an array of shape {layout[0]} outlived this child's "
                    "build in host memory and could not be moved to the card")
        return sum(int(new.mem.size) for new in copies.values())

"""Page locking for small transfer buffers whose owners can run without it."""
from __future__ import annotations

import sys
import threading
import weakref

import numpy as np

#: Blocks of at least this many bytes are locked at their own size.
EXACT_FROM = 1 << 20
#: One thread may take it twice: a collection of garbage inside a guarded line can put a block back.
_lock = threading.RLock()
#: Size of a block -> the blocks of it that nobody holds now.
_idle: dict[int, list] = {}


def _put_back(size, memory):
    with _lock:
        _idle.setdefault(size, []).append(memory)


def idle_bytes() -> int:
    """What the blocks that nobody holds take together."""
    with _lock:
        return sum(size * len(blocks) for size, blocks in list(_idle.items()))


def free_idle(cp) -> None:
    """Hand every page-locked block that nobody holds back to the system, CuPy's own among them."""
    with _lock:
        _idle.clear()
    pool = getattr(cp, "get_default_pinned_memory_pool", None)
    if pool is not None:
        pool().free_all_blocks()


def lock_bytes(cp, nbytes):
    """Page-locked memory of ``nbytes``, kept for the next one that asks for as much.

    CuPy's pool takes the next power of two. The breakage: the 4.4 GiB of a
    checkpoint of 450 x 370 x 122 cells took 8 GiB, beside history frames that
    took 3.2 for their 1.9, and the system ended the forecast at its last step
    on a computer of 16 GB. The memory is not asked for where the computer
    has no room for it: the system does not refuse it, it ends the program.
    """
    nbytes = int(nbytes)
    raw = getattr(cp.cuda, "PinnedMemory", None)
    pointer = getattr(cp.cuda, "PinnedMemoryPointer", None)
    if nbytes < EXACT_FROM or raw is None or pointer is None:
        return cp.cuda.alloc_pinned_memory(nbytes)
    with _lock:
        idle = _idle.get(nbytes)
        memory = idle.pop() if idle else None
    if memory is None:
        if nbytes > room():
            free_idle(cp)
            if nbytes > room():
                raise MemoryError(f"no system memory for {nbytes} page-locked bytes")
        try:
            memory = raw(nbytes)
        except Exception as exc:
            from gpuwm.io.checkpoint_staging import allocation_refused
            if not allocation_refused(exc, cp):
                raise
            free_idle(cp)
            memory = raw(nbytes)
    # An array of the block, because CuPy's pointer takes no weak reference;
    # every view of it holds it.
    owner = np.frombuffer(pointer(memory, 0), np.uint8, count=nbytes)
    weakref.finalize(owner, _put_back, nbytes, memory).atexit = False
    return owner


def room() -> int:
    """System memory this program may still take, the limit it runs under included.  No bound where the system names none."""
    from gpuwm.core.build_spill import available_host_bytes
    try:
        return available_host_bytes()
    except (OSError, RuntimeError):     # the system still refuses for itself
        return sys.maxsize


def try_pinned(cp, nbytes, reason):
    """Return a pinned owner, or None for an allocation refusal only."""
    try:
        return lock_bytes(cp, nbytes)
    except Exception as exc:
        from gpuwm.io.checkpoint_staging import allocation_refused, warn_fallback
        if not allocation_refused(exc, cp):
            raise
        warn_fallback(reason)
        return None


def upload_buffer(cp, nbytes):
    """Retain the upload bytes through the same event on either memory type."""
    owner = try_pinned(cp, nbytes, "Could not lock RUC upload memory. "
                       "Ordinary memory may slow land-surface transfers.")
    return np.empty(nbytes, np.uint8) if owner is None else owner


def download_buffer(cp, shape, dtype, purpose, *, lock=True):
    """Return (owner, array). A missing pinned owner requires a blocking copy.

    ``lock=False`` asks for ordinary memory, which goes back to the system
    when the array does: locked blocks are kept for the next one.
    """
    size = int(np.prod(shape, dtype=np.int64)) * np.dtype(dtype).itemsize
    owner = try_pinned(cp, size, f"Could not lock {purpose} memory. "
                       "Synchronous copies may pause stepping.") if lock else None
    # With buffer=None the array owns ordinary memory, including for a
    # scalar, whose zero-dimensional shape must survive the transfer.
    return owner, np.ndarray(shape, dtype=dtype, buffer=owner)

"""Page locking for small transfer buffers whose owners can run without it."""
from __future__ import annotations

import numpy as np


def try_pinned(cp, nbytes, reason):
    """Return a pinned owner, or None for an allocation refusal only."""
    try:
        return cp.cuda.alloc_pinned_memory(nbytes)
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


def download_buffer(cp, shape, dtype, purpose):
    """Return (owner, array). A missing pinned owner requires a blocking copy."""
    size = int(np.prod(shape, dtype=np.int64)) * np.dtype(dtype).itemsize
    owner = try_pinned(cp, size, f"Could not lock {purpose} memory. "
                       "Synchronous copies may pause stepping.")
    # With buffer=None the array owns ordinary memory, including for a
    # scalar, whose zero-dimensional shape must survive the transfer.
    return owner, np.ndarray(shape, dtype=dtype, buffer=owner)

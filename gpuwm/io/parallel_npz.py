"""Checkpoint archives, written in Rust: ``np.savez``'s bytes, or the same members packed where that pays.

The writer is :func:`gpuwm.io.npfiles.write_archive` (``tools/rustwx/crates/netcdf-writer/src/npz.rs``).  What it keeps
from the Python writer it replaced (sentinel, 27 Oct 2026: a member restart took 16 to 68 s on one core):

* plain, one ordered stream of writes straight from the arrays' memory, the CRC-32 of every piece beside it on the other
  cores, and the archive is ``np.savez``'s byte for byte (tests/test_parallel_npz.py compares them);
* packed, pieces of 1 MiB on every core and only where a sample halves: half of a checkpoint is fields that are zero
  nearly everywhere, which pack in no time, and the winds and temperatures would take ten times as long to save a tenth.
"""
from __future__ import annotations

import os

from gpuwm.io import npfiles


def default_workers() -> int:
    """Worker threads: the cores this process may use, at most 16 (the page cache saturates first)."""
    override = os.environ.get("GPUWM_NPZ_WRITE_THREADS")
    if override:
        return max(1, int(override))
    try:
        cores = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cores = os.cpu_count() or 1
    return max(1, min(16, cores))


def write_npz(path, arrays, *, workers: int | None = None) -> int:
    """Write ``arrays`` (name -> array, in archive order) as ``np.savez(path, **arrays)`` would; returns the size."""
    return npfiles.write_archive(path, arrays, workers=default_workers() if workers is None else workers)


def write_compressed_npz(path, arrays, *, workers: int | None = None) -> int:
    """The same members, each packed where that halves it; ``np.load`` reads the archive.  Returns the size."""
    return npfiles.write_archive(path, arrays, packed=True, workers=default_workers() if workers is None else workers)

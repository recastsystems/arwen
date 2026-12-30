"""A history field that reaches the host as the chunks its file will hold."""
from __future__ import annotations

import zlib

import numpy as np

#: Chunk size the native NetCDF-4 writer aims at (netcdf4_stream.rs, CHUNK_TARGET_BYTES).
CHUNK_TARGET_BYTES = 4 << 20


class StoredField:
    """Zlib streams of byte-shuffled chunks, in row-major order of the chunk grid.

    The history writer appends them to the file as they are. Anything else
    reads the field through ``np.asarray``, which inflates it.
    ``nbytes`` is the size of the numbers, ``held_bytes`` what is in memory.
    """

    __slots__ = ("shape", "dtype", "extents", "data", "offsets", "sizes")

    def __init__(self, shape, dtype, extents, data, offsets, sizes):
        self.shape, self.extents = tuple(map(int, shape)), tuple(map(int, extents))
        self.dtype, self.data = np.dtype(dtype), data
        self.offsets = np.ascontiguousarray(offsets, np.uint64)
        self.sizes = np.ascontiguousarray(sizes, np.uint64)

    @property
    def ndim(self):
        return len(self.shape)

    @property
    def size(self):
        return int(np.prod(self.shape, dtype=np.int64))

    @property
    def nbytes(self):
        return self.size * self.dtype.itemsize

    @property
    def held_bytes(self):
        return int(self.sizes.sum())

    def __array__(self, dtype=None, copy=None):
        out = np.empty(self.shape, self.dtype)
        grid = tuple(-(-n // c) for n, c in zip(self.shape, self.extents))
        for index, at, size in zip(np.ndindex(grid), self.offsets.tolist(), self.sizes.tolist()):
            raw = np.frombuffer(zlib.decompress(self.data[at:at + size]), np.uint8)
            chunk = np.ascontiguousarray(raw.reshape(self.dtype.itemsize, -1).T).view(self.dtype).reshape(self.extents)
            here = tuple(slice(i * c, min((i + 1) * c, n)) for i, c, n in zip(index, self.extents, self.shape))
            out[here] = chunk[tuple(slice(0, s.stop - s.start) for s in here)]
        return out if dtype is None else out.astype(dtype, copy=False)

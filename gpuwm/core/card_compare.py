# SPDX-License-Identifier: Apache-2.0
"""How many 32-bit words differ between windows of pairs of card arrays.

The checks of a nest move compare the rebuilt child's base fields with the
outgoing child's on the shared ground.  They did it on the host: both whole
fields copied off the card, then the windows compared, pair after pair, while
the card waited.  This is the same count from one kernel launch over a table
of pairs and one small read.
"""
from __future__ import annotations

import numpy as np

_SOURCE = r'''
typedef unsigned int U32;
typedef unsigned long long U64;
/* table, ten words a pair: address a, address b, first word of the pair in
   the count of all words, levels, rows, columns of the window, then for a and
   for b the words from one row to the next and from one level to the next. */
extern "C" __global__ void gpuwm_window_words_differ(const U64* table, int pairs, U64 words, U32* out)
{
  U64 stride = (U64)gridDim.x * blockDim.x;
  for (U64 at = (U64)blockIdx.x * blockDim.x + threadIdx.x; at < words; at += stride) {
    int lo = 0, hi = pairs - 1;
    while (lo < hi) { int mid = (lo + hi + 1) >> 1; if (table[10*mid+2] <= at) lo = mid; else hi = mid - 1; }
    const U64* t = table + 10*lo;
    U64 n = at - t[2], i = n % t[5], j = (n / t[5]) % t[4], k = n / (t[5] * t[4]);
    const U32* a = (const U32*)t[0];
    const U32* b = (const U32*)t[1];
    if (a[k*t[7] + j*t[6] + i] != b[k*t[9] + j*t[8] + i]) atomicAdd(out + lo, 1u);
  }
}
'''
_KERNELS: dict = {}


def comparable(a, b) -> bool:
    """Both on one card, float32, C order in rows and columns, same shape."""
    if not (hasattr(a, "__cuda_array_interface__")
            and hasattr(b, "__cuda_array_interface__")):
        return False
    return (a.dtype == np.float32 and b.dtype == np.float32
            and a.shape == b.shape and a.ndim in (2, 3)
            and a.flags.c_contiguous and b.flags.c_contiguous
            and a.device.id == b.device.id)


def window_mismatches(pairs) -> list[int]:
    """Differing words of ``(a, b, a_window, b_window)`` rows, in order.

    A window is ``(rows, columns)``, two slices with both ends given; the two
    windows of a pair have the same extent.  Every pair must be
    :func:`comparable`, all on one card.
    """
    import cupy as cp

    pairs = list(pairs)
    if not pairs:
        return []
    table = np.zeros((len(pairs), 10), dtype=np.uint64)
    words = 0
    for row, (a, b, (aj, ai), (bj, bi)) in zip(table, pairs):
        rows, columns = aj.stop - aj.start, ai.stop - ai.start
        if (rows, columns) != (bj.stop - bj.start, bi.stop - bi.start) or min(rows, columns) < 1:
            raise ValueError("the windows of a compared pair differ in extent or are empty")
        ny, nx = a.shape[-2:]
        levels = 1 if a.ndim == 2 else a.shape[0]
        row[:] = (a.data.ptr + 4 * (aj.start * nx + ai.start),
                  b.data.ptr + 4 * (bj.start * nx + bi.start),
                  words, levels, rows, columns, nx, ny * nx, nx, ny * nx)
        words += levels * rows * columns
    with pairs[0][0].device:
        card = cp.cuda.runtime.getDevice()
        kernel = _KERNELS.get(card)
        if kernel is None:
            kernel = _KERNELS[card] = cp.RawKernel(_SOURCE, "gpuwm_window_words_differ")
        out = cp.zeros(len(pairs), dtype=cp.uint32)
        blocks = min((words + 255) // 256, 1 << 14)
        kernel((blocks,), (256,), (cp.asarray(table), np.int32(len(pairs)),
                                   np.uint64(words), out))
        return [int(n) for n in out.get()]


__all__ = ["comparable", "window_mismatches"]

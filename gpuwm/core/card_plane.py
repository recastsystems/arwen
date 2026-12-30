# SPDX-License-Identifier: Apache-2.0
"""A finished horizontal plane that stays on the card while it is searched.

THE BREAKAGE THIS PREVENTS: a tracker without ``cadence_seconds`` looks at
every step, and every look copied the whole plane it had just computed on the
card to the host, to read one place, two extremes and a ring of cells from it.

The numbers are the host's own, bit for bit: the card only compares and picks,
and what needs adding up (the ring's mean, a centroid) is added on the host.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np


class Extremes(NamedTuple):
    """Of a box's finite cells; ``place`` is the first least cell, (j, i) in the plane."""

    least: float
    greatest: float
    place: tuple[int, int]


class CardPlane:
    """A ``(ny, nx)`` card array read as the host's float64 plane would be.

    ``plane[rows, columns]`` of two slices, two index arrays or one cell is a
    host value and brings back those cells alone; :meth:`extremes` brings back
    three numbers.  ``numpy.asarray`` still gives the whole plane.
    """

    ndim = 2

    def __init__(self, values):
        self._values = values
        self.shape = tuple(int(n) for n in values.shape)
        self._boxes: dict = {}
        self._extremes: dict = {}

    @staticmethod
    def _host(values) -> np.ndarray:
        return np.asarray(values.get(), dtype=np.float64)

    def _key(self, rows, columns):
        j0, j1, _ = rows.indices(self.shape[0])
        i0, i1, _ = columns.indices(self.shape[1])
        return j0, max(j0, j1), i0, max(i0, i1)

    def __array__(self, dtype=None, copy=None):
        whole = self[:, :]
        return whole if dtype is None else whole.astype(dtype, copy=False)

    def __getitem__(self, item):
        rows, columns = item
        if isinstance(rows, slice):
            key = self._key(rows, columns)
            if key not in self._boxes:
                import cupy as cp

                j0, j1, i0, i1 = key
                self._boxes[key] = self._host(cp.ascontiguousarray(self._values[j0:j1, i0:i1]))
            return self._boxes[key]
        if np.ndim(rows):
            import cupy as cp

            return self._host(self._values[cp.asarray(rows), cp.asarray(columns)])
        j, i = int(rows), int(columns)
        for (j0, j1, i0, i1), box in self._boxes.items():
            if j0 <= j < j1 and i0 <= i < i1:
                return box[j - j0, i - i0]
        for seen in self._extremes.values():
            if seen is not None and seen.place == (j, i):
                return np.float64(seen.least)
        return self._host(self._values[j, i])[()]

    def __neg__(self):
        return _Negated(self)

    def sought(self, box):
        """:meth:`extremes` of ``box`` where they were asked for already, else None."""
        return self._extremes.get(self._key(*box))

    def extremes(self, box) -> Extremes | None:
        """The least and greatest finite value of ``box`` and where the least is; None without one."""
        key = j0, j1, i0, i1 = self._key(*box)
        if key not in self._extremes:
            self._extremes[key] = None
            if j1 > j0 and i1 > i0:
                import cupy as cp

                window = self._values[j0:j1, i0:i1]
                finite = cp.isfinite(window)
                low = cp.where(finite, window, cp.inf)
                at, least, greatest = cp.stack([
                    cp.argmin(low).astype(cp.float64), low.min().astype(cp.float64),
                    cp.where(finite, window, -cp.inf).max().astype(cp.float64)]).get()
                if least != np.inf:
                    j, i = divmod(int(at), i1 - i0)
                    self._extremes[key] = Extremes(float(least), float(greatest), (j0 + j, i0 + i))
        return self._extremes[key]


class _Negated:
    """``-plane``, taken on the host from the cells that are read."""

    ndim = 2

    def __init__(self, plane):
        self._plane = plane
        self.shape = plane.shape

    def __getitem__(self, item):
        return -self._plane[item]

    def __array__(self, dtype=None, copy=None):
        whole = -np.asarray(self._plane)
        return whole if dtype is None else whole.astype(dtype, copy=False)


def on_card(value) -> bool:
    return hasattr(value, "__cuda_array_interface__")


__all__ = ["CardPlane", "Extremes", "on_card"]

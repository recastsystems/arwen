"""The base state of a nest that is born or moved, worked out on its card.

A move built it on the host: the parent's base fetched and widened, WRF's analytic base on the nest's own terrain, the
blend of the two, the base state on the blended column mass, the split of its geopotential, and five volumes back to the
card -- two fifths of the move, with the card idle.  Here it is one launch (kernels/nest_base.cu) with the host route's
operations and its library functions (kernels/portable_libm64.cuh), so every word is the host route's
(tests/test_nest_base_card.py).  A nest whose state lives in host memory keeps the host route.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gpuwm.core import constants as c

_HALF, _FULL = ("c1h", "c2h", "c3h", "c4h", "dnw"), ("c3f", "c4f")
_NOTHING = 0x7FF0000000000000


def on_card(value) -> bool:
    return hasattr(value, "__cuda_array_interface__")


@dataclass
class SplitProfile:
    """A base geopotential on the card: its FP32 profile, what the FP32 layer difference misses, the FP64 profile."""

    stored: object
    residual: object
    heights: object
    thinnest: object

    @property
    def shape(self):
        return self.stored.shape

    @property
    def ndim(self):
        return self.stored.ndim

    def host(self):
        """``(FP64 profile, thinnest distance of two half levels or None)`` in host memory."""
        profile = self.heights.get()
        if profile.shape[0] <= 2:
            return profile, None
        least, unusual = self.thinnest.get()
        if unusual:
            height = 0.5 * (profile[:-1] + profile[1:]) / c.G
            return profile, float(np.diff(height, axis=0).min())
        return profile, float(np.uint64(least).view(np.float64))


def _launch(name, columns, arguments):
    from gpuwm.core.kernels import get_kernel
    get_kernel("nest_base", name)(((columns + 127) // 128,), (128,), arguments)


def _thinnest():
    import cupy as cp
    return cp.asarray(np.array([_NOTHING, 0], np.uint64))


def split_profile(phb) -> SplitProfile:
    """The FP32 split of a base geopotential ``(levels + 1, ny, nx)`` that is on the card, FP32 or FP64."""
    import cupy as cp
    from gpuwm.ingest.real_device import widen

    heights = cp.ascontiguousarray(widen(phb))
    levels, columns = heights.shape[0] - 1, heights[0].size
    stored = cp.empty(heights.shape, cp.float32)
    residual = cp.empty((levels, *heights.shape[1:]), cp.float32)
    thinnest = _thinnest()
    _launch("nest_base_split", columns, (
        heights, stored, residual, thinnest, np.int32(columns), np.int32(levels), np.float64(c.G)))
    return SplitProfile(stored, residual, heights, thinnest)


def blended_base(coord, terrain, captures, *, p_top, base_temp, hypsometric_opt, spec_bdy_width,
                 blend_width, domain_shape=None, origin=(0, 0)):
    """The base of a nest on ``terrain`` (host, FP64) blended with its parent's ``captures`` ``(ht, mub, phb)`` (card,
    FP32), as a :class:`~gpuwm.core.grid.BaseState` of card arrays, or None where the host route refuses a column."""
    import cupy as cp
    from gpuwm.core.grid import BaseState, finalize_vertical_coord

    finalize_vertical_coord(coord, p_top)
    blended_p_top = float(coord.p_top)
    ny, nx = terrain.shape
    levels, columns, lapse = np.asarray(coord.dnw).size, ny * nx, 50.0
    ht, mub, phb = (cp.ascontiguousarray(cp.asarray(value, dtype=cp.float32)) for value in captures)
    if hypsometric_opt not in (1, 2) or ht.shape != (ny, nx) or mub.shape != (ny, nx) or phb.shape != (levels + 1, ny, nx):
        raise ValueError(f"no base for hypsometric_opt={hypsometric_opt} with parent captures of {ht.shape}, {mub.shape} "
                         f"and {phb.shape} on a child of {(levels, ny, nx)}")
    coefficients = np.concatenate([np.asarray(getattr(coord, name), dtype=np.float64) for name in (*_HALF, *_FULL)])
    volume = levels, ny, nx
    out_ht, out_mub = cp.empty((ny, nx), cp.float32), cp.empty((ny, nx), cp.float32)
    pb, thb, alb, residual = (cp.empty(volume, cp.float32) for _ in range(4))
    heights, stored = cp.empty(phb.shape, cp.float64), cp.empty(phb.shape, cp.float32)
    thinnest, bad = _thinnest(), cp.zeros(1, cp.uint32)
    whole = (ny, nx) if domain_shape is None else domain_shape
    # NestBaseConstants and NestBaseShape of the kernel, in their order.
    numbers = np.array([float(p_top), float(base_temp), lapse, 200.0, float((base_temp / lapse) ** 2), c.G, c.RD, c.P0,
                        c.RCP, blended_p_top], np.float64)
    shape = np.array([columns, levels, nx, int(hypsometric_opt), *whole, *origin, spec_bdy_width, blend_width], np.int32)
    _launch("nest_base_blended", columns, (
        cp.asarray(np.ascontiguousarray(terrain, dtype=np.float64)), ht, mub, phb, cp.asarray(coefficients), out_ht,
        out_mub, pb, thb, alb, heights, stored, residual, thinnest, bad, cp.asarray(numbers), cp.asarray(shape)))
    if int(bad.get()[0]):
        return None
    return BaseState(mub=out_mub, p_top=blended_p_top, pb=pb, alb=alb, thb=thb,
                     phb=SplitProfile(stored, residual, heights, thinnest), terrain_z=out_ht)


__all__ = ["SplitProfile", "blended_base", "on_card", "split_profile"]

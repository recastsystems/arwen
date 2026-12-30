"""Ground of a nest that opens inside a nest placed during the run.

The place of such a nest is known only when its parent has been placed, so
the fine ground it can stand on is that of the whole outermost grid at its
own resolution.  As one statics corridor (:mod:`gpuwm.static.corridor`) that
is a size nobody can hold: 776 bytes a cell, 15 GB for a nest of a third of a
kilometre in a 548 x 438 grid of 3 km, and nine times that one level further.

WHAT IS NEEDED OF ALL OF IT is the terrain: the time step is taken from the
steepest ground a nest can reach, and the slope bound smooths the reach as
one piece.  That is one plane, 8 bytes a cell, built in seconds.  Every other
field is worked out cell by cell from the geography source, so a window of it
holds the same words wherever the window begins.  A :class:`ReachGround`
therefore holds the finished terrain of the whole reach and builds the other
fields for a window around the nest, and a new window when the nest has left
the last one.

THE GROUND IS THE CORRIDOR'S, bit for bit, whichever windows were built and in
whichever order.  A run carried on from a checkpoint needs no record of them.
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import Mapping

import numpy as np

from gpuwm.static.corridor import (
    ChildStaticsCorridor, CorridorRefusal, ancestor_chain,
    build_child_statics_corridor, corridor_geometry, corridor_grid,
    corridor_terrain, geometry_window, placed_at_birth, planned_corridor)

SCHEMA = "gpuwm-reach-ground-v1"

#: Up to this many cells the whole reach is sealed as one corridor (1.6 GB).
WHOLE_REACH_CELLS = 2_000_000

#: Cells built beyond the footprint on each side, as a part of its length.
WINDOW_MARGIN = 0.5


def ground_by_window(exp, child_dc, static_highres=None) -> bool:
    """Does this nest get its ground window by window?

    Only a nest inside one that a field trigger places, and only where the
    reach is too large to seal.  Such a nest takes the 30-arc-second terrain,
    as a storm nest does, for the same reason: it can open anywhere, and the
    fine terrain of all of that is a large download.  A ``[static.highres]``
    table of the configuration itself still reaches it, through a corridor of
    the whole reach; the default overlay of fine grids does not.
    """
    by_id = {int(dc.grid_id): dc for dc in exp.domains}
    root = next(int(dc.grid_id) for dc in exp.domains
                if int(dc.parent_id) in (0, int(dc.grid_id)))
    parent = int(child_dc.parent_id)
    if parent == root or not any(
            placed_at_birth(dc) for dc in ancestor_chain(by_id, parent, root)):
        return False
    if static_highres is not None and getattr(static_highres, "enabled", False):
        from gpuwm.static.highres_production import default_row_of
        if default_row_of(static_highres) is None:
            return False
    _, _, nx, ny = planned_corridor(exp, child_dc).window
    return nx * ny > WHOLE_REACH_CELLS


def window_around(x0: int, y0: int, nx: int, ny: int, reach
                  ) -> tuple[int, int, int, int]:
    """The window built for a footprint, inside ``reach``."""
    rx, ry, rnx, rny = reach
    mx, my = int(nx * WINDOW_MARGIN), int(ny * WINDOW_MARGIN)
    wx0, wy0 = max(rx, x0 - mx), max(ry, y0 - my)
    wx1, wy1 = min(rx + rnx, x0 + nx + mx), min(ry + rny, y0 + ny + my)
    return wx0, wy0, wx1 - wx0, wy1 - wy0


class ReachGround:
    """The ground a :class:`ChildStaticsCorridor` of the whole reach would
    give, with only a window of it in memory.  Read the same way."""

    highres_applied = False

    def __init__(self, *, exp, child_dc, reference_grid, geography,
                 announce=print):
        by_id = {int(dc.grid_id): dc for dc in exp.domains}
        plan = planned_corridor(exp, child_dc)
        self.geometry = dict(plan.geometry)
        self._reach = geometry_window(plan.geometry)
        self._announce = announce
        self._label = f"d{int(child_dc.grid_id):02d}"
        self._build = dict(
            child_dc=child_dc, parent_run=by_id[int(child_dc.parent_id)].run,
            reference_grid=reference_grid, static_catalog=geography.catalog,
            frame_kwargs=plan.frame_kwargs)
        started = time.perf_counter()
        self._terrain, self.terrain_autosmooth = corridor_terrain(
            corridor_grid(reference_grid, plan.geometry), child_dc,
            geography.catalog)
        self._terrain.setflags(write=False)
        self._window: ChildStaticsCorridor | None = None
        digest = hashlib.sha256(json.dumps(
            {"schema": SCHEMA, "geometry": self.geometry,
             "geography": sorted((geography.receipt.get(
                 "geog_index_sha256") or {}).values())},
            sort_keys=True, default=str).encode("utf-8"))
        digest.update(np.ascontiguousarray(self._terrain).tobytes())
        self.cache_sha256 = digest.hexdigest()
        _, _, nx, ny = self._reach
        announce(
            f"statics corridor: {self._label} can open anywhere on {nx} x {ny}"
            f" of its cells; the terrain of all of them is read "
            f"({self._terrain.nbytes / 1e6:.0f} MB, "
            f"{time.perf_counter() - started:.1f} s, 30-arc-second source), "
            "the other ground is built around the nest as it opens and moves")

    @property
    def fields(self) -> Mapping[str, np.ndarray]:
        """What is held of the whole reach: its terrain."""
        return {"HGT_M": self._terrain}

    @property
    def host_bytes(self) -> int:
        return int(self._terrain.nbytes) + (
            0 if self._window is None else self._window.host_bytes)

    def crop(self, i_parent_start: int, j_parent_start: int
             ) -> dict[str, np.ndarray]:
        ratio = int(self.geometry["parent_grid_ratio"])
        return self.crop_at((int(i_parent_start) - 1) * ratio,
                            (int(j_parent_start) - 1) * ratio)

    def crop_at(self, x0: int, y0: int) -> dict[str, np.ndarray]:
        """The footprint's ground at a child-cell origin of the frame."""
        x0, y0 = int(x0), int(y0)
        nx = int(self.geometry["child_nx"])
        ny = int(self.geometry["child_ny"])
        rx, ry, rnx, rny = self._reach
        if x0 < rx or y0 < ry or x0 + nx > rx + rnx or y0 + ny > ry + rny:
            raise CorridorRefusal(
                f"footprint origin ({x0}, {y0}) + {nx}x{ny} child cells of "
                f"{self._label} lies outside its reach, child cells "
                f"{rx}..{rx + rnx - 1} x {ry}..{ry + rny - 1}")
        held = (None if self._window is None
                else geometry_window(self._window.geometry))
        if held is None or not (
                held[0] <= x0 and x0 + nx <= held[0] + held[2]
                and held[1] <= y0 and y0 + ny <= held[1] + held[3]):
            self._window = None         # let go before the next is built
            self._window = self._window_at(
                window_around(x0, y0, nx, ny, self._reach))
        return self._window.crop_at(x0, y0)

    def _window_at(self, window) -> ChildStaticsCorridor:
        started = time.perf_counter()
        x0, y0, nx, ny = window
        rx, ry = self._reach[:2]
        part = self._terrain[y0 - ry:y0 - ry + ny, x0 - rx:x0 - rx + nx]
        build = build_child_statics_corridor(
            window=window, finished_terrain=np.array(part, copy=True),
            **self._build)
        self._announce(
            f"statics corridor: {self._label}: ground of {nx} x {ny} cells "
            f"from ({x0}, {y0}) built in {time.perf_counter() - started:.1f} s")
        return ChildStaticsCorridor(
            geometry=build.entry, fields=build.fields,
            cache_sha256=self.cache_sha256)


__all__ = ["ReachGround", "WHOLE_REACH_CELLS", "ground_by_window",
           "window_around"]

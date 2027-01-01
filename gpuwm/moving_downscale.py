"""``gpuwm downscale --follow``: a step-down that moves.

Two things can move in a step-down, and this door handles both.

THE PARENT MOVES.  A storm run's following nest writes every history frame
where the nest was at that instant, so its frames do not share one grid and
``gpuwm downscale`` (which places its child once on one parent grid) refuses
them.  Every frame of such a nest still lies on ONE lattice: a nest moves by
whole cells of its own parent, so its cells always land on the same ground
points.  This door reads each frame's place on that lattice off the frame
itself (its first mass point through the parent's own projection,
:func:`frame_footprints`), so any producer's moving frames are read on their
own footprint.  For each stretch of the run it cuts, from every frame of the
stretch, the same window of ground (:func:`crop_frame`): a parent archive
that no longer moves, which the ordinary offline child reads unchanged.  What
the child reads of it keeps clear of the parent's edge rows, whose ground is
not the parent's own (:mod:`gpuwm.moving_ground`).

THE CHILD MOVES.  A following child is a sequence of ordinary offline
children, one per ``--follow-every`` seconds, each placed where the storm
will be over its stretch (:func:`plan_segments`): ``storm`` follows the
parent run's storm track (``storm-track.dNN.csv``, written by the storm
tracker), or the moving parent's own centre when the run wrote none;
``parent`` keeps the child's place inside the moving parent; ``fixed``
holds it on the ground.  A segment is joined to the one before it the way a
moving nest's move is: it starts from the parent at its new placement and
then carries the earlier segment's last checkpoint, bitwise, onto every cell
both placements cover (:mod:`gpuwm.offline_child_warm`), and the freshly
covered strip takes the parent's accumulated rain since the child began
(:func:`strip_accumulations`).  So the forecast continues across a move
instead of spinning up again; only the strip starts from the parent.

THE RECORD.  The run folder holds one frame per output time (the segments'
own frames, hard-linked in time order), the last segment's final checkpoint
(so the run is itself a parent for a further step, moving or not), the maps,
and ``moving-child.json``: every segment's window, placement, move and
receipt, and every frame's footprint, so a further step can be checked
inside it.  The frames are ONE moving nest's history: every segment writes
the child's start as its START_DATE and its place on the parent's lattice as
I/J_PARENT_START, so a reader joins them across the moves as it joins a
moving nest's frames, and the windows that span a segment's start (1 h
rain, the 1 h maxima) are drawn over the run's own frames once each segment
ends (:func:`draw_run_windows`).  A run-total window (1 h rain, the 6/12/24 h
totals) on ground the grid reached during the window has no start value in
the grid's own frames, so it is drawn again from a start on the grid's end
place that takes the parent's rain since the child began there
(:func:`draw_window_starts`).

AFTER A STOP, OR FOR A LATER END.  Every finished segment is whole on disk, so
``--carry-on`` keeps them, takes away what the unfinished one left and goes on
at the ordinary seam (:func:`_finished_segments`, :func:`_leftovers`).
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import functools
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from fractions import Fraction
from pathlib import Path

import numpy as np

from gpuwm import card_release
from gpuwm.clocks import Began
from gpuwm.config_authority import read_config_tables, read_config_text
from gpuwm.io import npfiles
from gpuwm.moving_ground import (CHILD_READS, SAME_GROUND_M, Blend, SharedGround, blended_rows, deepest, edge_rows,
                                 rows_from_edge)

FOLLOW_MODES = ("storm", "parent", "fixed", "target")
DEFAULT_FOLLOW_EVERY_SECONDS = 3600.0

#: Parent cells kept around the child inside each segment's window: SINT's
#: +-2 donor stencil plus room for the child's own relaxation reach.
CROP_MARGIN_PARENT_CELLS = 6

MOVING_CHILD_RECORD = "moving-child.json"
MOVING_CHILD_SCHEMA = "gpuwm.moving-child.v1"
SEGMENTS_DIR = "segments"

#: Fields that identify a frame's grid (offline_child._STATIC_GEOMETRY_FIELDS
#: minus the vertical coordinate, which a move does not touch).  Every window
#: of one segment carries the first frame's values, after checking the others
#: agree, so the window archive has one geometry.
_GEOMETRY_OVERRIDES = ("XLAT", "XLONG", "MAPFAC_M", "HGT")
#: How far the frames of one segment may disagree on those fields before the
#: window is refused (degrees for XLAT/XLONG, metres for HGT).
_GEOMETRY_TOLERANCE = {"XLAT": 1e-3, "XLONG": 1e-3, "MAPFAC_M": 1e-4,
                       "HGT": 25.0}

_FRAME_NAME = re.compile(
    r"wrfout_d(?P<dom>\d{2})_(?P<t>\d{4}-\d{2}-\d{2}[_:]\d{2}[_:]\d{2}[_:]\d{2})$")


class MovingDownscaleRefusal(ValueError):
    """A moving step-down that cannot be planned or run, and why."""


@dataclass(frozen=True)
class Footprint:
    """One parent frame's place on the moving parent's lattice."""

    path: Path
    valid_time: datetime
    origin_i: int     # 0-based lattice index of the frame's first mass column
    origin_j: int
    nx: int
    ny: int

    def to_json(self) -> dict:
        return {"path": str(self.path),
                "valid_time": self.valid_time.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "origin": [self.origin_i, self.origin_j],
                "shape": [self.ny, self.nx]}


@dataclass(frozen=True)
class Segment:
    """One stretch of the following child, placed once."""

    index: int
    start: datetime
    end: datetime
    frames: tuple[Footprint, ...]
    child_i: int      # 0-based lattice index of the child's first parent cell
    child_j: int
    span_i: int       # child extent in parent cells
    span_j: int
    window_i: int     # 0-based lattice index of the window's first column
    window_j: int
    window_nx: int
    window_ny: int
    clamped: bool
    target: tuple[float, float]   # where the track wanted the child (lattice)
    blend: Blend | None = None    # the parent's edge rows without its own ground
    hypsometric_opt: int = 2      # the parent's own

    def to_json(self) -> dict:
        return {"index": self.index,
                "start": self.start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "end": self.end.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "child_lattice_start": [self.child_i, self.child_j],
                "child_span_parent_cells": [self.span_i, self.span_j],
                "window_lattice_start": [self.window_i, self.window_j],
                "window_shape": [self.window_ny, self.window_nx],
                "clamped_to_parent": self.clamped,
                "track_target_lattice": [round(self.target[0], 3),
                                         round(self.target[1], 3)],
                "parent_blended_rows": 0 if self.blend is None else self.blend.rows,
                "frames": [f.path.name for f in self.frames]}


def _frame_time(path: Path) -> datetime:
    match = _FRAME_NAME.match(path.name)
    if match is None:
        raise MovingDownscaleRefusal(f"{path} is not a wrfout_dNN_<time> frame")
    text = re.sub(r"[_:]", "-", match.group("t"))
    return datetime.strptime(text, "%Y-%m-%d-%H-%M-%S")


def _frame_domain(path: Path) -> int:
    return int(_FRAME_NAME.match(path.name).group("dom"))


def _corner(path: Path) -> tuple[float, float, int, int, float]:
    """First mass point (lat, lon), the mass shape and DX of one frame."""
    from gpuwm.offline_child import open_parent_history

    with open_parent_history(path) as dataset:
        lat = dataset.variables["XLAT"].read_window(i0=0, ni=1, j0=0, nj=1)
        lon = dataset.variables["XLONG"].read_window(i0=0, ni=1, j0=0, nj=1)
        return (float(np.asarray(lat).ravel()[0]),
                float(np.asarray(lon).ravel()[0]),
                len(dataset.dimensions["south_north"]),
                len(dataset.dimensions["west_east"]),
                float(dataset.getncattr("DX")))


def _workers(count: int) -> int:
    return max(1, min(int(count), os.cpu_count() or 1, 32))


def frame_footprints(frames) -> tuple[list[Footprint], object]:
    """Every frame's lattice origin, read off the frame through the projection.

    Returns the footprints and the first frame's projected grid, whose mass
    indices (1-based) define the lattice.  A frame whose first mass point is
    not on that lattice -- not a whole number of cells from the first
    frame's -- is refused: it was not written by a nest moving on one parent.
    """
    from gpuwm.offline_child_geography import parent_projected_grid

    frames = [Path(f) for f in frames]
    grid, _evidence = parent_projected_grid(frames[0])
    with ThreadPoolExecutor(max_workers=_workers(len(frames))) as pool:
        corners = list(pool.map(_corner, frames))
    dx0 = corners[0][4]
    footprints = []
    for path, (lat, lon, ny, nx, dx) in zip(frames, corners):
        if not math.isclose(dx, dx0, rel_tol=1e-6):
            raise MovingDownscaleRefusal(
                f"{path.name} has DX={dx:g} m and {frames[0].name} {dx0:g} m; "
                "one moving parent keeps one spacing")
        x, y = grid.latlon_to_ij(np.float64(lat), np.float64(lon))
        oi, oj = float(x) - 1.0, float(y) - 1.0
        ri, rj = round(oi), round(oj)
        if abs(oi - ri) > 0.05 or abs(oj - rj) > 0.05:
            raise MovingDownscaleRefusal(
                f"{path.name}'s first mass point sits {oi - ri:+.3f}, "
                f"{oj - rj:+.3f} cells off the lattice of {frames[0].name}; "
                "its frames are not one nest moving by whole parent cells")
        footprints.append(Footprint(path=path, valid_time=_frame_time(path),
                                    origin_i=int(ri), origin_j=int(rj),
                                    nx=int(nx), ny=int(ny)))
    return footprints, grid


def parent_moves(footprints) -> bool:
    return len({(f.origin_i, f.origin_j) for f in footprints}) > 1


# ---------------------------------------------------------------------------
# Where the child goes
# ---------------------------------------------------------------------------

def find_storm_track(frames, domain: int) -> Path | None:
    """The parent run's storm-track file for ``domain``, if it wrote one."""
    name = f"storm-track.d{int(domain):02d}.csv"
    folder = Path(frames[0]).resolve().parent
    for candidate in (folder, *list(folder.parents)[:3]):
        path = candidate / name
        if path.is_file():
            return path
    return None


def read_storm_track(path: Path) -> list[tuple[datetime, float, float]]:
    rows = []
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                when = datetime.strptime(row["valid_time"], "%Y-%m-%d_%H:%M:%S")
                lat, lon = float(row["lat_deg"]), float(row["lon_deg"])
            except (KeyError, ValueError):
                continue
            if math.isfinite(lat) and math.isfinite(lon):
                rows.append((when, lat, lon))
    rows.sort()
    return rows


def _interpolate_track(track, when: datetime) -> tuple[float, float] | None:
    if not track:
        return None
    if when <= track[0][0]:
        return track[0][1], track[0][2]
    if when >= track[-1][0]:
        return track[-1][1], track[-1][2]
    for (t0, a0, b0), (t1, a1, b1) in zip(track, track[1:]):
        if t0 <= when <= t1:
            span = (t1 - t0).total_seconds()
            w = 0.0 if span <= 0 else (when - t0).total_seconds() / span
            return a0 + w * (a1 - a0), b0 + w * (b1 - b0)
    return None


def child_targets(footprints, grid, *, mode: str, point, track=None):
    """Where the child's centre should be at each frame, on the lattice.

    The child keeps the offset the user gave at the start: from the storm
    (``storm``), from the moving parent's frame (``parent``), or from the
    ground (``fixed``).  Returns ``(targets, basis)``.
    """
    first = footprints[0]
    if point is None:
        # No point given: the child starts on the storm (the track's start)
        # or, without a track, at the centre of the moving parent's frame.
        start = (_interpolate_track(track, first.valid_time)
                 if mode == "storm" and track else None)
        if start is None:
            px = first.origin_i + (first.nx - 1) / 2.0
            py = first.origin_j + (first.ny - 1) / 2.0
        else:
            px, py = (float(v) - 1.0 for v in grid.latlon_to_ij(
                np.float64(start[0]), np.float64(start[1])))
    else:
        lat, lon = point
        px, py = grid.latlon_to_ij(np.float64(lat), np.float64(lon))
        px, py = float(px) - 1.0, float(py) - 1.0
    if mode == "fixed":
        return [(px, py) for _ in footprints], "fixed on the ground"
    if mode == "storm" and track:
        start = _interpolate_track(track, first.valid_time)
        sx0, sy0 = (float(v) - 1.0 for v in grid.latlon_to_ij(
            np.float64(start[0]), np.float64(start[1])))
        targets = []
        for f in footprints:
            here = _interpolate_track(track, f.valid_time)
            sx, sy = (float(v) - 1.0 for v in grid.latlon_to_ij(
                np.float64(here[0]), np.float64(here[1])))
            targets.append((px + sx - sx0, py + sy - sy0))
        return targets, "the parent run's storm track"
    basis = ("the moving parent's own centre (the run wrote no storm track)"
             if mode == "storm" else "its place in the moving parent")
    return [(px + f.origin_i - first.origin_i, py + f.origin_j - first.origin_j)
            for f in footprints], basis


def _start_offset(span: int) -> int:
    """Parent cells between a centred child's first cell and its centre.

    The door's own rule (downscale._centered_placement): a child of ``span``
    parent cells centred on parent cell c starts at c - offset.
    """
    return -int(math.floor(0.5 - (span - 1) / 2.0))


def uneven_cuts(times, *, seconds: float, every: float, output_interval: float) -> list[float]:
    """Where a child of a parent with uneven frames is placed anew: seconds from its start, both ends with it.

    A place begins with a parent frame and ends with one of the child's own,
    so a cut lies where both have one: the first such time ``every`` seconds
    or more after the cut before.
    """
    marks = [t for t in times if 0.0 < t <= seconds and t % output_interval == 0.0]
    if not marks or marks[-1] != seconds:
        both = [t for t in times if t > 0.0 and t % output_interval == 0.0]
        raise MovingDownscaleRefusal(
            f"a following child ends where its parent and itself both have a frame.  At {seconds:g} s that is not so: "
            f"the parent's frames lie {', '.join(f'{t:g}' for t in times[:12])}{', ...' if len(times) > 12 else ''} s "
            f"after the first and the child writes every {output_interval:g} s.  "
            + (f"The last common one is at {both[-1]:g} s: give --hours {both[-1] / 3600.0:g}" if both else
               "Give an --output-interval-seconds that divides one of them"))
    cuts = [0.0]
    for t in marks:
        if t - cuts[-1] >= every or t == seconds:
            cuts.append(t)
    return cuts


def plan_segments(footprints, targets, *, span_i: int, span_j: int,
                  start: datetime, seconds: float, every: float,
                  edge: int, margin: int = CROP_MARGIN_PARENT_CELLS,
                  blend: Blend | None = None, cuts=None, hypsometric_opt: int = 2):
    """Cut the run into stretches and place the child once in each.

    The window keeps ``edge`` rows from the edge of every frame of its
    stretch, and what the child reads of it (:data:`gpuwm.moving_ground.CHILD_READS`
    cells beyond itself) keeps clear of the rows a moving parent's ground is
    ``blend``ed in.  With WRF's five blended rows the first says the second.
    Where the parent leaves no room for more, the child takes as few of those
    rows as it can (:class:`gpuwm.moving_ground.SharedGround` puts them on one
    ground).
    ``cuts`` are the stretches' ends in seconds where the parent's frames lie
    at uneven times (:func:`uneven_cuts`); without them one is ``every`` long.
    """
    by_time = {f.valid_time: (f, t) for f, t in zip(footprints, targets)}
    end = start + timedelta(seconds=float(seconds))
    bounds = [] if cuts is None else [
        (start + timedelta(seconds=a), start + timedelta(seconds=b)) for a, b in zip(cuts, cuts[1:])]
    t = start if cuts is None else end
    while t < end:
        bounds.append((t, min(end, t + timedelta(seconds=float(every)))))
        t = bounds[-1][1]
    segments = []
    for index, (ta, tb) in enumerate(bounds):
        rows = [by_time[when] for when in sorted(by_time) if ta <= when <= tb]
        if not rows or rows[0][0].valid_time != ta or rows[-1][0].valid_time != tb:
            raise MovingDownscaleRefusal(
                f"the parent has no frame at {ta:%Y-%m-%d %H:%M} or "
                f"{tb:%Y-%m-%d %H:%M}; --follow-every must be a whole number "
                "of the parent's frame interval and the run must end on a frame")
        frames = tuple(row[0] for row in rows)
        tx = float(np.mean([row[1][0] for row in rows]))
        ty = float(np.mean([row[1][1] for row in rows]))
        ci = int(math.floor(round(tx) - (span_i - 1) / 2.0 + 0.5))
        cj = int(math.floor(round(ty) - (span_j - 1) / 2.0 + 0.5))
        lo_i = max(f.origin_i + edge + margin for f in frames)
        hi_i = min(f.origin_i + f.nx - edge - margin - span_i for f in frames)
        lo_j = max(f.origin_j + edge + margin for f in frames)
        hi_j = min(f.origin_j + f.ny - edge - margin - span_j for f in frames)
        if lo_i > hi_i or lo_j > hi_j:
            raise MovingDownscaleRefusal(
                f"from {ta:%H:%M} to {tb:%H:%M} the moving parent never leaves "
                f"room for a {span_i}x{span_j}-parent-cell child: it moves "
                f"{max(f.origin_i for f in frames) - min(f.origin_i for f in frames)}"
                f" x {max(f.origin_j for f in frames) - min(f.origin_j for f in frames)}"
                f" cells in that time and keeps {edge} boundary cells plus a "
                f"{margin}-cell margin on each side.  Ask for a smaller child or "
                "a shorter --follow-every")
        if blend is not None:
            keep = blend.rows + CHILD_READS
            lo_i, hi_i = _own_ground(lo_i, hi_i, max(f.origin_i + keep for f in frames),
                                     min(f.origin_i + f.nx - keep - span_i for f in frames))
            lo_j, hi_j = _own_ground(lo_j, hi_j, max(f.origin_j + keep for f in frames),
                                     min(f.origin_j + f.ny - keep - span_j for f in frames))
        clamped_i = min(max(ci, lo_i), hi_i)
        clamped_j = min(max(cj, lo_j), hi_j)
        segments.append(Segment(
            index=index, start=ta, end=tb, frames=frames,
            child_i=clamped_i, child_j=clamped_j, span_i=span_i, span_j=span_j,
            window_i=clamped_i - margin, window_j=clamped_j - margin,
            window_nx=span_i + 2 * margin, window_ny=span_j + 2 * margin,
            clamped=(clamped_i, clamped_j) != (ci, cj), target=(tx, ty), blend=blend,
            hypsometric_opt=hypsometric_opt))
    return segments


def _own_ground(low, high, own_low, own_high) -> tuple[int, int]:
    """The places between ``low`` and ``high`` that touch the fewest blended rows along one axis."""
    if own_low <= own_high:
        return max(low, own_low), min(high, own_high)
    return max(low, own_high), min(high, own_low)


# ---------------------------------------------------------------------------
# One window of ground from every frame of a segment
# ---------------------------------------------------------------------------

_SPATIAL = {
    ("south_north", "west_east"): (0, 0),
    ("south_north", "west_east_stag"): (0, 1),
    ("south_north_stag", "west_east"): (1, 0),
    ("south_north_stag", "west_east_stag"): (1, 1),
}


def _container(format_name: str) -> str:
    text = str(format_name).lower()
    if "64bit_data" in text or "cdf5" in text or "cdf-5" in text:
        return "cdf5"
    if text in ("classic", "netcdf3_classic", "cdf1", "cdf-1"):
        return "cdf1"
    return "cdf2"


def _typed_attrs(path: Path):
    """Global and per-variable attributes with their stored types."""
    from gpuwm.io import ncdata as netCDF4
    with netCDF4.Dataset(path) as dataset:
        glob = {name: dataset.getncattr(name) for name in dataset.ncattrs()}
        per_var = {name: {a: var.getncattr(a) for a in var.ncattrs()}
                   for name, var in dataset.variables.items()}
    return glob, per_var


def read_window_fields(path: Path, names, *, i0: int, j0: int, ni: int,
                       nj: int) -> dict[str, np.ndarray]:
    """Mass-grid windows of ``names`` (raw stored values, Rust decode).

    RAINC and RAINNC come back as the run's totals: what a run with
    ``bucket_mm`` emptied into its counters is added back.
    """
    from gpuwm.core.bucket_totals import MM, refill
    from gpuwm.offline_child import open_parent_history

    with open_parent_history(path) as dataset:
        present = [n for n in names if n in dataset.variables]
        if not present:
            return {}
        window = (int(i0), int(ni), int(j0), int(nj))
        counters = [MM[n] for n in present
                    if n in MM and MM[n] in dataset.variables]
        decoded = dataset._decode(present + counters, raw=True, scale=False,
                                  window=window)
        fields = {name: np.asarray(decoded[name][0], dtype=np.float64)
                  for name in present}
        for name in present:
            if MM.get(name) in counters:
                size = getattr(dataset, "BUCKET_MM", None)
                fields[name] = refill(
                    name, fields[name], decoded[MM[name]][0],
                    None if size is None else float(np.asarray(size).reshape(-1)[0]))
        return fields


def cut_values(dataset, *, i0: int, j0: int, nx: int, ny: int, wanted=None) -> dict[str, np.ndarray]:
    """The stored values of an open parent file, the horizontal fields cut to ``nx`` x ``ny`` cells from ``(j0, i0)``.

    ``wanted(name, dimensions)`` picks the variables; without it every one is read.
    """
    groups: dict[tuple, list[str]] = {}
    for name, variable in dataset.variables.items():
        if wanted is not None and not wanted(name, tuple(variable.dimensions)):
            continue
        key = tuple(variable.dimensions[-2:]) if variable.ndim >= 2 else ()
        groups.setdefault(_SPATIAL.get(key, None) if key in _SPATIAL
                          else None, []).append(name)
    values: dict[str, np.ndarray] = {}
    for stagger, names in groups.items():
        if stagger is None:
            decoded = dataset._decode(names, raw=True, scale=False)
        else:
            decoded = dataset._decode(
                names, raw=True, scale=False,
                window=(i0, nx + stagger[1], j0, ny + stagger[0]))
        for name in names:
            values[name] = decoded[name][0]
    return values


def crop_frame(source: Path, target: Path, *, origin_i: int, origin_j: int,
               window_i: int, window_j: int, nx: int, ny: int,
               overrides=None, centre=None, attributes=None, reference_point=None,
               stand=None) -> dict:
    """Write the window of ``source`` covering lattice cells
    [window_i, window_i+nx) x [window_j, window_j+ny) to ``target``.

    Read with the Rust NetCDF reader (windows cut in Rust) and written with
    the Rust classic writer, byte for byte in every stored value; the fields
    in ``overrides`` (the segment's reference geometry) replace the frame's
    own, which :func:`crop_segment` checked agree within tolerance.
    ``stand(dataset, values)`` first puts the columns of blended edge rows on
    that geometry's ground (:meth:`gpuwm.moving_ground.SharedGround.stand`).
    """
    from gpuwm.offline_child import open_parent_history

    i0 = int(window_i - origin_i)
    j0 = int(window_j - origin_j)
    # The typed attributes are read through netCDF4, which is not safe to
    # call from several threads at once: a caller cutting frames in a pool
    # reads them first, on its own thread, and hands them in.
    glob, attrs = attributes if attributes is not None else _typed_attrs(source)
    with open_parent_history(source) as dataset:
        dims = dataset.dimensions
        full_nx = len(dims["west_east"])
        full_ny = len(dims["south_north"])
        if i0 < 0 or j0 < 0 or i0 + nx > full_nx or j0 + ny > full_ny:
            raise MovingDownscaleRefusal(
                f"the window [{i0}, {i0 + nx}) x [{j0}, {j0 + ny}) leaves "
                f"{source.name} ({full_nx} x {full_ny})")
        values = cut_values(dataset, i0=i0, j0=j0, nx=nx, ny=ny)
        stood = {} if stand is None else {"on_shared_ground": stand(dataset, values)}
        sizes = {"west_east": nx, "west_east_stag": nx + 1,
                 "south_north": ny, "south_north_stag": ny + 1}
        updates = {
            "WEST-EAST_GRID_DIMENSION": np.int32(nx + 1),
            "SOUTH-NORTH_GRID_DIMENSION": np.int32(ny + 1),
            "WEST-EAST_PATCH_END_UNSTAG": np.int32(nx),
            "WEST-EAST_PATCH_END_STAG": np.int32(nx + 1),
            "SOUTH-NORTH_PATCH_END_UNSTAG": np.int32(ny),
            "SOUTH-NORTH_PATCH_END_STAG": np.int32(ny + 1),
            "GPUWM_MOVING_WINDOW": np.asarray([window_i, window_j, nx, ny],
                                              dtype=np.int32),
        }
        if centre is not None:
            updates["CEN_LAT"] = np.float32(centre[0])
            updates["CEN_LON"] = np.float32(centre[1])
        if reference_point is not None:
            updates["GPUWM_MOVING_REFERENCE"] = np.asarray(reference_point, dtype=np.float64)
        updates = {name: value for name, value in updates.items()
                   if name in glob or name.startswith("GPUWM_MOVING")
                   or name in ("CEN_LAT", "CEN_LON")}
        _write_like(dataset, target, values, glob=glob, attrs=attrs,
                    sizes=sizes, updates=updates, overrides=overrides)
    return {"source": str(source), "target": str(target),
            "window_in_frame": [i0, j0, nx, ny], **stood}


def _classic_dtype(variable) -> np.dtype:
    """The classic type a parent variable is written as.

    A character variable is ``S1`` whatever the reader calls it, as
    :mod:`gpuwm.core.dfi_output` writes it: the Rust reader reports a
    NetCDF-4 frame's character ``Times`` as ``String``, which
    :mod:`gpuwm.netcdf_bridge` maps to numpy ``object``, and the classic
    writer has no such type.  Breakage it prevents (2026-11-19): every
    moving grid cut from a deflate-compressed parent history, the default
    history format, failed at its first cut with "numpy dtype dtype('O')
    has no classic NetCDF external type", and the run lost its moving grid.
    """
    if getattr(variable, "is_character", False):
        return np.dtype("S1")
    dtype = np.dtype(variable.dtype)
    return np.dtype("S1") if dtype.kind in "OSU" else dtype


def _write_like(dataset, target: Path, values, *, glob, attrs, sizes=None,
                updates=None, overrides=None) -> None:
    """Every variable of ``dataset`` (raw stored ``values``) to ``target``.

    The Rust classic writer, with ``dataset``'s dimensions (those named in
    ``sizes`` resized), global attributes (``updates`` replacing or adding
    to ``glob``), variable attributes, types and records; the arrays in
    ``overrides`` replace the stored ones.
    """
    from gpuwm.io.nc_writer_bridge import ClassicSchema

    sizes = sizes or {}
    updates = updates or {}
    dims = dataset.dimensions
    schema = ClassicSchema(_container(dataset.format))
    dimids = {}
    unlimited = None
    for name, dimension in dims.items():
        if dimension.isunlimited():
            unlimited = name
            dimids[name] = schema.def_dim(name, 0, unlimited=True)
        else:
            dimids[name] = schema.def_dim(
                name, sizes.get(name, len(dimension)))
    for name, value in glob.items():
        if name in updates:
            continue
        schema.put_global_attr(name, value)
    for name, value in updates.items():
        schema.put_global_attr(name, value)
    varids = {}
    for name, variable in dataset.variables.items():
        varids[name] = schema.def_var(
            name, _classic_dtype(variable),
            [dimids[d] for d in variable.dimensions])
        for attr, value in attrs.get(name, {}).items():
            schema.put_var_attr(varids[name], attr, value)
    records = {name for name, variable in dataset.variables.items()
               if unlimited is not None and variable.dimensions
               and variable.dimensions[0] == unlimited}
    nrec = len(dims[unlimited]) if unlimited is not None else 0
    with schema.create(target) as writer:
        for name, variable in dataset.variables.items():
            data = (overrides or {}).get(name)
            if data is None:
                array = np.asarray(values[name])
            else:
                array = np.asarray(data).reshape(np.shape(values[name]))
            dtype = _classic_dtype(variable)
            if dtype.kind != "S":
                array = array.astype(dtype)
            if name in records:
                for record in range(nrec):
                    writer.write_record(record, varids[name], array[record])
            else:
                writer.write_var(varids[name], array)


def _segment_geometry(segment: Segment) -> tuple[dict, dict, np.ndarray | None]:
    """The segment's reference geometry, checked across its frames, and where a nest changed the ground.

    The first frame's.  Heights are compared where both sides hold the
    parent's own ground: the margin of the window may lie in the parent's
    blended edge rows, and the child reads none of that.  Where it has to read
    such rows, a cell's height is the frame's it lies deepest in.

    A two-way nest inside the parent gives it its own ground, so the parent's
    changes where such a nest moved: the third value says, for every frame, in
    which cells (:mod:`gpuwm.nest_ground`), and there heights are not compared.
    """
    reference = None
    disagreement = {name: 0.0 for name in _GEOMETRY_OVERRIDES}
    readings = []
    with ThreadPoolExecutor(max_workers=_workers(len(segment.frames))) as pool:
        readings = list(pool.map(lambda f: read_window_fields(
            f.path, _GEOMETRY_OVERRIDES,
            i0=segment.window_i - f.origin_i, j0=segment.window_j - f.origin_j,
            ni=segment.window_nx, nj=segment.window_ny), segment.frames))
    reference = readings[0]
    rows, own = edge_rows(segment), None
    if rows is not None and all("HGT" in reading for reading in readings):
        own = rows >= segment.blend.rows
        held = own[0]
        shape = np.shape(reference["HGT"])
        if deepest(segment) is not None:
            donor, held = rows.argmax(axis=0), own.any(axis=0)
            heights = np.stack([reading["HGT"].reshape(donor.shape) for reading in readings])
            reference = {**reference, "HGT": np.take_along_axis(heights, donor[None], axis=0).reshape(shape)}
        own = own & held
    nested = _under_nests(segment, reference, readings, own)
    for index, (frame, reading) in enumerate(zip(segment.frames[1:], readings[1:]), start=1):
        for name, value in reading.items():
            if name not in reference:
                continue
            apart = np.abs(value - reference[name])
            if name == "HGT" and own is not None:
                apart = np.where(own[index].reshape(shape), apart, 0.0)
            if name == "HGT" and nested is not None:
                apart = np.where(nested[index].reshape(np.shape(apart)), 0.0, apart)
            diff = float(np.max(apart))
            if name == "XLONG":
                diff = float(np.max(np.abs(
                    (value - reference[name] + 180.0) % 360.0 - 180.0)))
            disagreement[name] = max(disagreement[name], diff)
            if diff > _GEOMETRY_TOLERANCE[name]:
                raise MovingDownscaleRefusal(
                    f"{frame.path.name} and {segment.frames[0].path.name} "
                    f"disagree on {name} by {diff:g} over the same ground (tolerance "
                    f"{_GEOMETRY_TOLERANCE[name]:g}), away from the parent's blended edge "
                    "rows: they are not frames of one run.  Give the frames of one parent "
                    f"run only: look in {frame.path.parent} for wrfout files another run "
                    "left there, or run the parent again into an empty folder")
    return reference, disagreement, nested


def _under_nests(segment: Segment, reference, readings, own) -> np.ndarray | None:
    """``(frame, j, i)``: where a two-way nest inside the parent gave a frame another ground than ``reference``'s.

    ``None`` where none did.  A difference no nest explains is left to the check of the heights when it is within its
    tolerance, and refused with the reason when it is not.
    """
    from gpuwm.nest_ground import NotOneRun, ask_one_run, changed_ground

    if any("HGT" not in reading for reading in readings):
        return None
    shape = segment.window_ny, segment.window_nx
    apart = np.stack([np.abs(reading["HGT"] - reference["HGT"]).reshape(shape) for reading in readings])
    if own is not None:
        apart = np.where(own, apart, 0.0)
    nested = apart > SAME_GROUND_M
    if not nested.any():
        return None
    try:
        # The whole parent is asked, not the window alone: frames of two runs differ everywhere.
        changed, i0, j0, largest = changed_ground(
            segment.frames, rows=0 if segment.blend is None else segment.blend.rows, more_than=SAME_GROUND_M)
        ask_one_run(segment.frames, changed, i0=i0, j0=j0, largest=largest)
    except NotOneRun as reason:
        if float(apart.max()) <= _GEOMETRY_TOLERANCE["HGT"] or not reason.of_a_nest:
            return None
        raise MovingDownscaleRefusal(
            f"{reason}.  Give the frames of one parent run only: look in {segment.frames[0].path.parent} for wrfout "
            "files another run left there, or run the parent again into an empty folder") from None
    return nested


def crop_segment(segment: Segment, folder: Path, grid, *, one_ground=False) -> dict:
    """Every frame of ``segment`` cut to its window, in ``folder``.

    ``one_ground`` hands every window the whole parent's own reference point
    in the window's cells.  Without it a window is placed by its centre as the
    file stores it, in float32: up to half a metre off, so the child's own
    terrain differs by some 0.1 m between two windows over the same ground.
    """
    folder.mkdir(parents=True, exist_ok=True)
    reference, disagreement, *nested = _segment_geometry(segment)
    nested = nested[0] if nested else None
    if nested is not None or disagreement.get("HGT", 0.0) > SAME_GROUND_M:
        print(f"gpuwm downscale --follow: the parent's ground under segment {segment.index + 1} changes between its frames, "
              "as under a two-way nest of the parent.  The segment has the height of its first frame; the later frames' air "
              + ("is put on that ground" if nested is not None else
                 f"is taken as it is (the change is {disagreement['HGT']:.0f} m at most)"), flush=True)
    # The first frame's geometry, written into every window (crop_frame
    # gives it the variable's own shape and type).
    overrides = dict(reference)
    shared = None if (deepest(segment) is None and nested is None) or "HGT" not in reference else SharedGround(
        segment, reference["HGT"], nested=nested)
    cx = segment.window_i + (segment.window_nx + 1) / 2.0
    cy = segment.window_j + (segment.window_ny + 1) / 2.0
    centre = tuple(float(v) for v in grid.ij_to_latlon(
        np.float64(cx), np.float64(cy)))

    started = time.perf_counter()
    attributes = {frame.path: _typed_attrs(frame.path) for frame in segment.frames}

    from gpuwm.moving_window import given_up
    stopped = given_up()

    def one(frame: Footprint):
        if stopped():
            raise RuntimeError("the run ended before this cut was asked for")
        return crop_frame(
            frame.path, folder / frame.path.name, origin_i=frame.origin_i,
            origin_j=frame.origin_j, window_i=segment.window_i,
            window_j=segment.window_j, nx=segment.window_nx,
            ny=segment.window_ny, overrides=overrides, centre=centre,
            attributes=attributes[frame.path],
            stand=None if shared is None else functools.partial(shared.stand, frame),
            reference_point=None if not one_ground else (
                grid.ref_lat, grid.ref_lon,
                grid.known_x - segment.window_i, grid.known_y - segment.window_j))

    with ThreadPoolExecutor(max_workers=_workers(len(segment.frames))) as pool:
        receipts = list(pool.map(one, segment.frames))
    return {"frames": receipts, "geometry_disagreement": disagreement,
            "centre_latlon": list(centre), "reference": reference,
            "seconds": time.perf_counter() - started,
            "workers": _workers(len(segment.frames))}


#: The parent checkpoint's header, read once a chain: ``(file version, header)``.
_parent_header: tuple | None = None


def _header_of_parent(restart: Path) -> dict:
    """The header of ``restart``; read again when the file is not the same one, unchanged."""
    global _parent_header
    from gpuwm.io.restart import read_restart_header
    from gpuwm.moving_restart import _version

    version = _version(Path(restart))
    if _parent_header is None or _parent_header[0] != version:
        header = read_restart_header(restart)
        if _version(Path(restart)) != version:
            return header           # written meanwhile: not kept
        _parent_header = version, header
    return copy.deepcopy(_parent_header[1])


def window_physics_evidence(restart: Path, target: Path, *, nx: int,
                            ny: int) -> Path:
    """The parent checkpoint's header, re-shaped to a segment's window.

    ``gpuwm downscale`` binds a child's physics from its parent's checkpoint
    header and checks the header's grid against the frames'; a window's
    frames are smaller than the moving parent's, so the header handed on
    says the window's shape.  Nothing else in it changes, and no array is
    copied (the door reads the header only).
    """
    from gpuwm.io.restart import _HEADER_KEY

    header = _header_of_parent(restart)
    header.setdefault("config", {})
    header["config"]["nx"] = int(nx)
    header["config"]["ny"] = int(ny)
    header["moving_window_of"] = str(restart)
    payload = np.frombuffer(json.dumps(header).encode("utf-8"), dtype=np.uint8)
    if not target.parent.is_dir():      # to make one that is there waits for the disk's journal
        target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "wb") as handle:
        npfiles.savez(handle, **{_HEADER_KEY: payload})
    return target


def _bilinear_to_child(field: np.ndarray, *, ratio: int, span_i: int,
                       span_j: int) -> np.ndarray:
    """Parent cells (with a one-cell ring round the child) onto child cells.

    ``field`` covers parent cells [-1, span + 1) relative to the child's
    first parent cell; child cell c sits at parent coordinate
    (c + 0.5) / ratio - 0.5 (WRF's nest geometry, odd or even ratio).
    """
    def axis(n_child: int):
        x = (np.arange(n_child) + 0.5) / ratio - 0.5 + 1.0   # +1: the ring
        i0 = np.floor(x).astype(int)
        return i0, x - i0

    jy, wy = axis(span_j * ratio)
    ix, wx = axis(span_i * ratio)
    a = field[np.ix_(jy, ix)]
    b = field[np.ix_(jy, ix + 1)]
    c = field[np.ix_(jy + 1, ix)]
    d = field[np.ix_(jy + 1, ix + 1)]
    wx = wx[np.newaxis, :]
    wy = wy[:, np.newaxis]
    return ((1 - wy) * ((1 - wx) * a + wx * b) + wy * ((1 - wx) * c + wx * d))


def strip_accumulations(segment: Segment, first: Footprint, *, ratio: int,
                        target: Path) -> Path | None:
    """The parent's rain since the child began, on this segment's child grid.

    The value at segment start minus the value at the child's start, at the
    same ground; ground the parent did not cover at the child's start counts
    from the parent's own start there.  Interpolated bilinearly onto the
    child's cells (WRF interpolates the exposed cells' rain from the parent).
    The warm start writes it only where the child takes the parent's rain:
    the freshly covered strip and the earlier child's specified ring.
    """
    from gpuwm.offline_child_warm import STRIP_ACCUMULATOR_HISTORY

    # The child's parent cells with a one-cell ring lie inside the window's
    # margin, so inside the frame: nothing is missing here.
    since = parent_accumulations_since(
        segment.frames[0], first, child_i=segment.child_i,
        child_j=segment.child_j, span_i=segment.span_i,
        span_j=segment.span_j, ratio=ratio,
        names=tuple(STRIP_ACCUMULATOR_HISTORY.values()))
    if not since:
        return None
    out = {slot: since[name] for slot, name in STRIP_ACCUMULATOR_HISTORY.items()
           if name in since}
    target.parent.mkdir(parents=True, exist_ok=True)
    npfiles.savez(target, **out)
    return target


def parent_accumulations_since(now: Footprint, first: Footprint, *,
                               child_i: int, child_j: int, span_i: int,
                               span_j: int, ratio: int,
                               names) -> dict[str, np.ndarray]:
    """The parent's accumulations from ``first`` to ``now`` on a child grid.

    The child sits at lattice cell (``child_i``, ``child_j``) with
    ``span_i`` x ``span_j`` parent cells.  Each of ``names`` the ``now``
    frame carries is its value minus ``first``'s at the same ground (ground
    ``first`` did not cover counts from the parent's own start there),
    floored at zero and interpolated bilinearly onto the child's cells
    (float32, keyed by history name).  Parent cells ``now`` does not cover
    are NaN, and so is every child cell they reach.
    """
    gi, gj = child_i - 1, child_j - 1
    ni, nj = span_i + 2, span_j + 2
    lo_i, hi_i = max(gi, now.origin_i), min(gi + ni, now.origin_i + now.nx)
    lo_j, hi_j = max(gj, now.origin_j), min(gj + nj, now.origin_j + now.ny)
    if lo_i >= hi_i or lo_j >= hi_j:
        return {}
    later = read_window_fields(now.path, names, i0=lo_i - now.origin_i,
                               j0=lo_j - now.origin_j, ni=hi_i - lo_i,
                               nj=hi_j - lo_j)
    if not later:
        return {}
    e_lo_i = max(gi, first.origin_i)
    e_hi_i = min(gi + ni, first.origin_i + first.nx)
    e_lo_j = max(gj, first.origin_j)
    e_hi_j = min(gj + nj, first.origin_j + first.ny)
    earlier = {}
    if e_lo_i < e_hi_i and e_lo_j < e_hi_j:
        earlier = read_window_fields(
            first.path, names, i0=e_lo_i - first.origin_i,
            j0=e_lo_j - first.origin_j, ni=e_hi_i - e_lo_i,
            nj=e_hi_j - e_lo_j)
    out = {}
    for name in names:
        if name not in later:
            continue
        value = np.full((nj, ni), np.nan)
        value[lo_j - gj:hi_j - gj, lo_i - gi:hi_i - gi] = later[name].reshape(
            hi_j - lo_j, hi_i - lo_i)
        if name in earlier:
            before = earlier[name].reshape(e_hi_j - e_lo_j, e_hi_i - e_lo_i)
            value[e_lo_j - gj:e_hi_j - gj, e_lo_i - gi:e_hi_i - gi] -= before
        value = np.maximum(value, 0.0)
        out[name] = _bilinear_to_child(
            value, ratio=ratio, span_i=span_i, span_j=span_j).astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# Windows that start before the grid reached their ground
# ---------------------------------------------------------------------------

#: The run totals a window on a moving grid starts from: the precipitation
#: the renderer adds up (RAINC + RAINNC + RAINSH, rw_wrfbatch total_precip)
#: and the strip's other accumulators (offline_child_warm
#: STRIP_ACCUMULATOR_HISTORY).
WINDOW_START_ACCUMULATORS = ("RAINC", "RAINNC", "RAINSH", "SNOWNC",
                             "GRAUPELNC", "HAILNC")

#: The windowed products a wrfout history draws as the difference of two
#: run totals (rusty-weather windowed_store qpf_difference: the store holds
#: no hourly increment), and their window in hours.
DIFFERENCED_WINDOWS = {"qpf_1h": 1, "qpf_6h": 6, "qpf_12h": 12, "qpf_24h": 24}

WINDOW_STARTS_DIR = "window-starts"


def _segment_at(segments, when: datetime):
    """The segment whose frame the run folder keeps at ``when``.

    A segment after the first starts on the time the one before it ended,
    and the earlier segment's frame is the one kept there (:class:`_Collector`).
    """
    for segment in segments:
        if segment.start <= when <= segment.end:
            return segment
    return None


def reseeded_after(moves, end_place, *, nx: int, ny: int, ratio: int,
                   ring: int) -> np.ndarray:
    """The cells of the grid at ``end_place`` a later warm start reseeded.

    ``moves`` are the (from place, to place) lattice moves the grid made
    after a window's start.  At each, the warm start gave the parent's
    rain to the freshly covered strip and the earlier child's specified
    ring (``ring`` cells, the child's spec_zone): the same mask
    (offline_child_warm._strip_mask) on the same plan the warm start
    builds.  True on every cell of the end grid that took it at any of them.
    """
    from gpuwm.core.nest_relocation import Placement, plan_relocation
    from gpuwm.offline_child_warm import _strip_mask

    out = np.zeros((ny, nx), dtype=bool)
    for before, after in moves:
        shift_i = (after[0] - before[0]) * ratio
        shift_j = (after[1] - before[1]) * ratio
        base = 1 + max(abs(shift_i), abs(shift_j))
        plan = plan_relocation(
            placement_from=Placement(grid_id=2, i_parent_start=base,
                                     j_parent_start=base),
            placement_to=Placement(grid_id=2, i_parent_start=base + shift_i,
                                   j_parent_start=base + shift_j),
            parent_grid_ratio=1, child_nx=nx, child_ny=ny)
        mask = _strip_mask(plan, (ny, nx), ring=ring)
        # End-grid cell (j, i) is cell (j + dj, i + di) of the grid it moved to.
        di = (end_place[0] - after[0]) * ratio
        dj = (end_place[1] - after[1]) * ratio
        lo_i, hi_i = max(0, -di), min(nx, nx - di)
        lo_j, hi_j = max(0, -dj), min(ny, ny - dj)
        if lo_i < hi_i and lo_j < hi_j:
            out[lo_j:hi_j, lo_i:hi_i] |= mask[lo_j + dj:hi_j + dj,
                                              lo_i + di:hi_i + di]
    return out


def window_start_values(start_frame: Path, *, start_place, end_place,
                        nx: int, ny: int, ratio: int,
                        parent_now: Footprint | None,
                        parent_first: Footprint,
                        reseeded: np.ndarray | None = None) -> tuple[dict, dict]:
    """The run totals at a window's start, on the grid's place at its end.

    ``start_frame`` is the grid's own frame at the window's start, at
    lattice place ``start_place``; ``end_place`` is where the grid is when
    the window ends.  Ground the grid covered at the start, and kept its own
    totals on until the end, keeps its own frame's values.  Ground it
    reached later, and ground a later warm start gave the parent's rain
    (``reseeded``, :func:`reseeded_after`: the strip and the earlier
    child's specified ring), takes the parent's accumulation since the
    child began, at the window's start (:func:`parent_accumulations_since`,
    the quantity the warm start gives that ground,
    :func:`strip_accumulations`), so the window there is the parent's rain
    until the warm start plus the grid's own after.  An accumulator the
    parent does not carry starts from zero there, as the warm start leaves
    it; ground the parent did not cover at the start either stays missing
    (NaN).

    Returns ``(values, cells)``: the arrays by history name, and how many
    cells came from the grid's own frame, from the parent, and are missing.
    """
    from gpuwm.offline_child_warm import STRIP_ACCUMULATOR_HISTORY

    own = read_window_fields(start_frame, WINDOW_START_ACCUMULATORS,
                             i0=0, j0=0, ni=nx, nj=ny)
    parent = {}
    if parent_now is not None:
        parent = parent_accumulations_since(
            parent_now, parent_first, child_i=end_place[0],
            child_j=end_place[1], span_i=nx // ratio, span_j=ny // ratio,
            ratio=ratio, names=tuple(STRIP_ACCUMULATOR_HISTORY.values()))
    covered = None
    if parent:
        covered = np.isfinite(next(iter(parent.values())))
    di = (end_place[0] - start_place[0]) * ratio
    dj = (end_place[1] - start_place[1]) * ratio
    # End-grid cells [lo, hi) are start-grid cells [lo + d, hi + d).
    lo_i, hi_i = max(0, -di), min(nx, nx - di)
    lo_j, hi_j = max(0, -dj), min(ny, ny - dj)
    keep = np.zeros((ny, nx), dtype=bool)
    if lo_i < hi_i and lo_j < hi_j:
        keep[lo_j:hi_j, lo_i:hi_i] = True
    if parent and reseeded is not None:
        # Without the parent's rain the warm start reseeded nothing.
        keep &= ~reseeded
    values = {}
    for name, stored in own.items():
        stored = stored.reshape(ny, nx)
        if name in parent:
            start = parent[name].astype(np.float64)
        elif covered is not None:
            start = np.where(covered, 0.0, np.nan)
        else:
            start = np.full((ny, nx), np.nan)
        if lo_i < hi_i and lo_j < hi_j:
            moved = np.full((ny, nx), np.nan)
            moved[lo_j:hi_j, lo_i:hi_i] = stored[lo_j + dj:hi_j + dj,
                                                 lo_i + di:hi_i + di]
            start[keep] = moved[keep]
        values[name] = start
    own_cells = int(keep.sum())
    reference = values.get("RAINNC", next(iter(values.values()), None))
    missing = 0 if reference is None else int(np.isnan(reference).sum())
    return values, {"own": own_cells,
                    "parent": nx * ny - own_cells - missing,
                    "missing": missing}


def write_window_start(end_frame: Path, target: Path, *, when: datetime,
                       values: dict) -> Path:
    """The frame a window starts from, on the grid's place at its end.

    ``end_frame`` (the window's closing frame) with its time set to
    ``when`` (``Times``, and ``XTIME`` counted back by the window) and the
    run totals in ``values`` replacing its own.  It is drawn from as the
    window's start and nothing else: :func:`draw_window_starts` asks only
    the differenced windows of it and removes it after the draw.  Its other
    fields are the closing frame's, so it carries the closing frame's grid,
    place and identity, which is what joins it to that frame's series.
    """
    from gpuwm.core.bucket_totals import MM
    from gpuwm.offline_child import open_parent_history

    glob, attrs = _typed_attrs(end_frame)
    with open_parent_history(end_frame) as dataset:
        names = list(dataset.variables)
        decoded = dataset._decode(names, raw=True, scale=False)
        stored = {name: decoded[name][0] for name in names}
        times = np.asarray(stored["Times"])
        if times.shape[0] != 1:
            raise MovingDownscaleRefusal(
                f"{end_frame.name} holds {times.shape[0]} times; a window "
                "start is cut from a one-time frame")
        end = _frame_time(end_frame)
        stamp = when.strftime("%Y-%m-%d_%H:%M:%S").encode("ascii")
        overrides = {"Times": np.frombuffer(stamp, dtype="S1").reshape(times.shape)}
        if "XTIME" in stored:
            overrides["XTIME"] = (np.asarray(stored["XTIME"], dtype=np.float64)
                                  - (end - when).total_seconds() / 60.0)
        for name, array in values.items():
            if name in stored:
                overrides[name] = np.asarray(array).reshape(np.shape(stored[name]))
                # ``values`` are whole run totals, so nothing is left in the
                # closing frame's bucket counter to add to them.
                counter = MM.get(name)
                if counter in stored:
                    overrides[counter] = np.zeros_like(stored[counter])
        target.parent.mkdir(parents=True, exist_ok=True)
        _write_like(dataset, target, stored, glob=glob, attrs=attrs,
                    overrides=overrides)
    return target


def _differenced_windows(render_products) -> dict[str, int]:
    """The differenced windows (:data:`DIFFERENCED_WINDOWS`) a request asks for."""
    from gpuwm.live_products import catalog_windowed_slugs, windowed_request

    if render_products is None or str(render_products).strip().lower() in ("", "none"):
        return {}
    request = windowed_request(render_products, catalog_windowed_slugs)
    terms = {term.strip().lower() for term in str(request).split(",") if term.strip()}
    if "windowed" in terms:
        return dict(DIFFERENCED_WINDOWS)
    return {slug: hours for slug, hours in DIFFERENCED_WINDOWS.items() if slug in terms}


def draw_window_starts(out: Path, closing, render_products, *, segments,
                       parent_frames, parent_first: Footprint, ratio: int,
                       nx: int, ny: int, scratch: Path, ring: int = 1) -> dict:
    """The differenced windows ending on ``closing`` whose start the grid left.

    A run-total window (1 h rain, the 6/12/24 h totals) is the closing
    frame's run total minus the one at the window's start.  When the grid
    moved in between, the start frame sits at another place and the
    renderer, joining the two places (rw_wrfbatch nest_move), has no start
    value on the ground the grid reached later, so the window is drawn only
    on ground the grid kept: on a 333 m grid that moves most of its own
    width an hour, almost none of it.  Here each such window is drawn again
    from a start frame on the closing frame's own place
    (:func:`window_start_values`, :func:`write_window_start`), the grid's
    own values where it was and the parent's since the child began where it
    was not, so the window covers the whole grid.  ``segments`` are the
    segments run so far, the last being the one whose frames close;
    ``ring`` is the child's spec_zone, the earlier child's ring each warm
    start gives the parent's rain (:func:`reseeded_after`).

    Breakage it prevents: a WOOF setup run's moving 333 m grid showed its
    1 h rain on 22 % of the grid, and the storms, all on ground the grid
    reached during the hour, not at all (regional-storm test, HRRR
    2025-05-19, 2026-10-27).
    """
    from gpuwm.go_cli import render_command, render_inputs_file

    record = {"frames": [Path(f).name for f in closing], "products": None,
              "starts": [], "draws": [], "maps": 0, "seconds": 0.0}
    windows = _differenced_windows(render_products)
    if not closing or not windows or not segments:
        return record
    record["products"] = ",".join(windows)
    end = segments[-1]
    end_place = (end.child_i, end.child_j)
    domain = _frame_domain(Path(closing[0]))
    own_frames = {_frame_time(f): f for f in out.glob(f"wrfout_d{domain:02d}_*")
                  if _FRAME_NAME.match(f.name)}
    starts: dict[datetime, Path] = {}
    began = Began()
    started = time.perf_counter()
    render = out / "png"
    try:
        for frame in sorted(Path(f) for f in closing):
            closes = _frame_time(frame)
            wanted = []
            for slug, hours in windows.items():
                when = closes - timedelta(hours=hours)
                source = _segment_at(segments, when)
                start_frame = own_frames.get(when)
                if source is None or start_frame is None:
                    continue
                start_place = (source.child_i, source.child_j)
                if start_place == end_place:
                    continue        # the run folder's own frames close it
                if when not in starts:
                    after = segments.index(source)
                    moves = [((a.child_i, a.child_j), (b.child_i, b.child_j))
                             for a, b in zip(segments[after:], segments[after + 1:])]
                    values, cells = window_start_values(
                        start_frame, start_place=start_place,
                        end_place=end_place, nx=nx, ny=ny, ratio=ratio,
                        parent_now=parent_frames.get(when),
                        parent_first=parent_first,
                        reseeded=reseeded_after(moves, end_place, nx=nx,
                                                ny=ny, ratio=ratio, ring=ring))
                    starts[when] = write_window_start(
                        frame, scratch / start_frame.name, when=when,
                        values=values)
                    record["starts"].append({
                        "time": when.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "from_place": list(start_place),
                        "end_place": list(end_place), "cells": cells})
                wanted.append((slug, when))
            if not wanted:
                continue
            plan = {"render": render,
                    "render_products": ",".join(slug for slug, _ in wanted)}
            context = sorted({starts[when] for _, when in wanted})
            with render_inputs_file() as inputs:
                command = render_command(plan, [frame], context_frames=context,
                                         inputs_file=inputs)
                completed = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
            draw = {"frame": frame.name, "products": plan["render_products"],
                    "rc": completed.returncode}
            if completed.returncode != 0:
                draw["stderr"] = (completed.stderr or "")[-2000:]
                print(f"gpuwm downscale --follow: {plan['render_products']} "
                      f"ending on {frame.name} was not drawn from its start "
                      f"on this place (render exited {completed.returncode}): "
                      f"{draw['stderr'][-400:]}", flush=True)
            record["draws"].append(draw)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    record["seconds"] = round(time.perf_counter() - started, 1)
    record["maps"] = sum(
        1 for p in (render.rglob("*.png") if render.is_dir() else ())
        if not p.is_symlink() and p.stat().st_mtime >= began.since() - 1.0)
    return record


# ---------------------------------------------------------------------------
# The door
# ---------------------------------------------------------------------------

def _child_extent(args, ratio: int) -> tuple[int, int]:
    if args.child_size is None:
        raise MovingDownscaleRefusal(
            "--follow needs --child-size NX[,NY]: a following child keeps one "
            "extent through every move")
    parts = [int(p) for p in str(args.child_size).split(",")]
    nx = parts[0]
    ny = parts[1] if len(parts) > 1 else parts[0]
    asked_nx, asked_ny = nx, ny
    nx, ny = nx - nx % ratio, ny - ny % ratio
    if min(nx, ny) < 2 * ratio:
        raise MovingDownscaleRefusal(
            f"--child-size {args.child_size} is smaller than two parent cells "
            f"at ratio {ratio}")
    if (nx, ny) != (asked_nx, asked_ny):    # said as for a still child (gpuwm.downscale._fit_requested_extent)
        from gpuwm.explain import warn
        warn(f"child extent {asked_nx}x{asked_ny} is adjusted to {nx}x{ny}: a child is a whole number of parent cells "
             f"times the ratio {ratio}",
             why="The placement has no other unit; the extent you asked for cannot be laid on the parent grid exactly.")
    return nx, ny


@dataclass(frozen=True)
class OwnChild:
    """A following child's own configuration: everything but its place."""

    path: Path
    cfg: object
    ratio: int

    @property
    def nx(self) -> int:
        return int(self.cfg.nx)

    @property
    def ny(self) -> int:
        return int(self.cfg.ny)

    def whole_steps(self, seconds: float) -> bool:
        from gpuwm.offline_child_clock import mark_seconds
        # A variable step ends on any hundredth of a second.
        step = mark_seconds(self.cfg) or Fraction(self.cfg.dt).limit_denominator(1_000_000)
        return (Fraction(seconds).limit_denominator(1_000_000) / step).denominator == 1


def own_child(args, *, parent_dx: float) -> OwnChild:
    """The child ``--child-config`` describes, for a child whose place is its path's.

    The same file an ordinary child takes.  What a move cannot carry, or
    what would leave the file and the command line saying two things, is
    refused here, before a parent frame is cut.
    """
    from gpuwm.downscale import refuse_settings_beside_a_file
    from gpuwm.offline_child import (
        require_offline_child_root_forcing, resolve_child_run_config)
    from gpuwm.parent_strip import _ENV as STRIP_REQUEST

    path = Path(args.child_config)
    refuse_settings_beside_a_file(args)
    if getattr(args, "physics_profile", None) is not None:
        raise MovingDownscaleRefusal(
            "--physics-profile chooses the physics of a child derived from its "
            "parent; a --child-config TOML names its own physics")
    if not path.is_file():
        raise MovingDownscaleRefusal(f"--child-config {path} does not exist")
    cfg = resolve_child_run_config(path, child_levels=getattr(args, "child_levels", None))
    from gpuwm.offline_child_keeps import kept_settings, say
    cfg = kept_settings(cfg, None, following=True, tell=say)
    require_offline_child_root_forcing(cfg)
    ratio = int(round(float(parent_dx) / float(cfg.dx)))
    if ratio < 1 or not math.isclose(float(cfg.dx) * ratio, float(parent_dx), rel_tol=2e-7):
        raise MovingDownscaleRefusal(
            f"{path.name} runs at dx = {cfg.dx:g} m, which is not the parent's "
            f"{parent_dx:g} m over a whole number")
    if args.ratio is not None and int(args.ratio) != ratio:
        raise MovingDownscaleRefusal(
            f"--ratio {int(args.ratio)} and {path.name} disagree: its {cfg.dx:g} m are "
            f"the parent's {parent_dx:g} m over {ratio}")
    if args.child_size is not None:
        parts = [int(p) for p in str(args.child_size).split(",")]
        if (parts[0], parts[-1]) != (int(cfg.nx), int(cfg.ny)):
            raise MovingDownscaleRefusal(
                f"--child-size {args.child_size} and {path.name} disagree: the file "
                f"says {cfg.nx}x{cfg.ny}.  Leave --child-size out")
    if cfg.nx % ratio or cfg.ny % ratio or min(cfg.nx, cfg.ny) < 2 * ratio:
        raise MovingDownscaleRefusal(
            f"{path.name}'s {cfg.nx}x{cfg.ny} cells must be whole parent cells at "
            f"ratio {ratio}, two of them at least")
    if STRIP_REQUEST in os.environ:
        raise MovingDownscaleRefusal(
            f"a following child cannot run with {STRIP_REQUEST} is set: a perimeter strip is "
            "written along one fixed box, and this child moves away from it")
    return OwnChild(path=path, cfg=cfg, ratio=ratio)


def derived_child(out: Path, ratio: int) -> OwnChild:
    """The first segment's child, as the file it wrote says (kept beside the frames): what every later segment runs."""
    from gpuwm.downscale import DERIVED_CHILD_CONFIG_NAME
    from gpuwm.offline_child import resolve_child_run_config

    from gpuwm.offline_child_keeps import kept_settings, say

    path = Path(out) / DERIVED_CHILD_CONFIG_NAME
    return OwnChild(path=path, cfg=kept_settings(resolve_child_run_config(path), None, following=True, tell=say),
                    ratio=ratio)


def goes_on_whole(args) -> bool:
    """Whether a move carries everything the child holds (gpuwm.offline_child_carry).

    A perimeter strip is written along one fixed box by a child that starts
    at its own clock's zero, so a run asked for one keeps the seam that
    starts every segment from the parent (gpuwm.offline_child_warm).
    """
    from gpuwm.parent_strip import _ENV as STRIP_REQUEST

    return args.child_config is not None or STRIP_REQUEST not in os.environ


def path_places(segments, grid, *, ratio: int) -> list:
    """``(footprint, footprint with spare ground)`` of every place of a
    following child, each place once.

    The spare is what the rounding of a segment's own cut may take: a cell
    and a half of the parent, and 0.005 degrees.
    """
    from gpuwm.static.highres_fetch import FootprintBBox, _continued_longitude_range
    from gpuwm.static.highres_production import HALO

    def box(segment, spare, degrees):
        margin = HALO / ratio + spare       # parent cells; the footprint's own degrees are added below
        x, y = np.meshgrid(
            np.linspace(segment.child_i + 0.5 - margin, segment.child_i + segment.span_i + 0.5 + margin, 9),
            np.linspace(segment.child_j + 0.5 - margin, segment.child_j + segment.span_j + 0.5 + margin, 9))
        lat, lon = (np.asarray(value, dtype=np.float64) for value in grid.ij_to_latlon(x, y))
        return FootprintBBox(float(lat.min()), float(lat.max()), *_continued_longitude_range(lon)).padded(degrees)

    places = {}
    for segment in segments:
        places.setdefault((segment.child_i, segment.child_j), segment)
    return [(box(segment, 0.0, 0.03), box(segment, 1.5, 0.035)) for segment in places.values()]


def path_ground(segments, grid, *, ratio: int) -> list:
    """The areas that hold the ground of a following child's whole path.

    Every place is known before the first segment.  Neighbouring places
    are joined as long as the joined box is no larger than the places' own
    boxes together, so a long path becomes several areas and no path asks
    for more ground than its places would one by one.  A place that shares
    none is left out: its segment fetches its own, as any child does.
    """
    from gpuwm.static.highres_fetch import FootprintBBox

    def size(box):
        return (box.lat_max - box.lat_min) * (box.lon_max - box.lon_min)

    joined = []
    for _, box in path_places(segments, grid, ratio=ratio):
        if joined:
            last, asked, count = joined[-1]
            both = FootprintBBox(min(last.lat_min, box.lat_min), max(last.lat_max, box.lat_max),
                                 min(last.lon_min, box.lon_min), max(last.lon_max, box.lon_max))
            if size(both) <= asked + size(box):
                joined[-1] = (both, asked + size(box), count + 1)
                continue
        joined.append((box, size(box), 1))
    return [box for box, _, count in joined if count > 1]


#: Options that mean something to one still child and nothing to a chain, with what each would have broken.
NOT_FOR_A_CHAIN = {
    "i_parent_start": "names a cell of a still parent, and a following child is placed by what it follows; "
                      "give --point LAT,LON for where it starts",
    "child_config_sha256": "checks a --child-config, and none is given: this child's configuration is derived",
    "child_surface_from": "holds the surface of one place, and the child leaves that place at its first move; "
                          "leave it out: every segment takes its ground from the geography files",
    "warm_from": "is the seam --follow uses, not an input to it: it joins its own segments",
    "warm_strip": "is the seam --follow uses, not an input to it: it joins its own segments",
    "until_strip_end": "reads a parent strip, which holds the edges of one still box; --follow reads the parent's frames",
}
NOT_FOR_A_CHAIN["j_parent_start"] = NOT_FOR_A_CHAIN["i_parent_start"]
NOT_FOR_A_CHAIN["warm_shift"] = NOT_FOR_A_CHAIN["warm_strip"]
NOT_FOR_A_CHAIN["parent_strip"] = NOT_FOR_A_CHAIN["until_strip_end"]

#: The targets of ``--follow target`` that read each option.
TARGET_OPTIONS = {
    "follow_path": ("path",), "follow_path_again": ("path",), "follow_segment": ("low", "cape-shear", "boundary", "object"),
    "follow_boundary_field": ("boundary",), "follow_field": ("object",),
    "follow_threshold": ("low", "cape-shear", "boundary", "object"),
}


def refuse_unused_options(args) -> None:
    """Refuse by name every given option that nothing on this route would read."""
    def given(name):
        value = getattr(args, name, None)
        return value is not None and value is not False and not (name == "parent_strip" and value in ("auto", "off"))

    for name, why in NOT_FOR_A_CHAIN.items():
        if given(name) and not (name == "child_config_sha256" and given("child_config")) and not (
                name == "child_surface_from" and args.follow == "fixed"):
            raise MovingDownscaleRefusal(f"--{name.replace('_', '-')} {why}")
    target = str(getattr(args, "follow_target", None) or "").replace("_", "-")
    for name in ("follow_target", *TARGET_OPTIONS):
        option = "--" + name.replace("_", "-")
        if given(name) and args.follow != "target":
            raise MovingDownscaleRefusal(
                f"{option} belongs to --follow target; --follow {args.follow} would not read it")
        if given(name) and target and target not in TARGET_OPTIONS.get(name, (target,)):
            raise MovingDownscaleRefusal(
                f"{option} is read by --follow-target {' or '.join(TARGET_OPTIONS[name])}, not by {target}")


def child_places(segments, grid) -> list:
    """``[lat, lon]`` of the child's centre in every segment."""
    x, y = (np.asarray([value(s) for s in segments], dtype=np.float64)
            for value in (lambda s: s.child_i + 0.5 + s.span_i / 2, lambda s: s.child_j + 0.5 + s.span_j / 2))
    lat, lon = grid.ij_to_latlon(x, y)
    return [[round(float(a), 5), round(float(b), 5)] for a, b in zip(np.ravel(lat), np.ravel(lon))]


def history_names(config: Path) -> list[str]:
    """The fields every history file of the child in ``config`` holds."""
    from gpuwm.config import load_history_selection
    from gpuwm.io.history_layout import produced_history_shapes
    from gpuwm.io.history_selection import HistorySelection
    from gpuwm.offline_child import resolve_child_run_config

    selection = load_history_selection(config) or HistorySelection()
    return sorted(selection.select(produced_history_shapes(resolve_child_run_config(config))))


def _segment_call(args, segment, cropped, evidence, *, ratio, child_shape, domain, start, out, own=None,
                  own_sha256=None, epoch=None, whole=True, **more):
    """``(arguments, [lat, lon])`` of the ordinary child one segment is: what a run starts and a review plans.

    ``own`` is the child as a file holds it (the user's, or the one the first
    segment derived): such a segment takes the file and its corner, and
    ``more`` carries the whole child over the move, or with ``whole`` False
    what the versions up to 3.1.3 carried (gpuwm.offline_child_warm).
    """
    from gpuwm.downscale import CHILD_SETTING_OPTIONS

    # The child's centre cell in the window, so the door's own centring
    # puts its first cell exactly where the plan did.
    local_i = segment.child_i - segment.window_i + _start_offset(child_shape[0] // ratio)
    local_j = segment.child_j - segment.window_j + _start_offset(child_shape[1] // ratio)
    lat, lon = (float(cropped["reference"][name].reshape(segment.window_ny, segment.window_nx)[local_j, local_i])
                for name in ("XLAT", "XLONG"))
    seconds = (segment.end - segment.start).total_seconds()
    place = dict(point=f"{lat!r},{lon!r}", child_size=f"{child_shape[0]},{child_shape[1]}", hours=seconds / 3600.0)
    if own is not None:
        place = dict(
            child_config=own.path, child_config_sha256=own_sha256, point=None, child_size=None, hours=None,
            i_parent_start=segment.child_i - segment.window_i + 1, j_parent_start=segment.child_j - segment.window_j + 1,
            output_interval_seconds=None, segment_seconds=seconds, carry_whole=whole, carry_epoch=epoch)
        if args.child_config is None:   # a derived child's file already holds what these chose
            place.update(dict.fromkeys(("physics_profile", "les_below_m", "les_closure", "child_levels",
                                        *CHILD_SETTING_OPTIONS)))
    return _segment_args(
        args, parent=[str(cropped["folder"])], parent_domain=domain, parent_restart=str(evidence), ratio=ratio,
        out=out, simulation_start=start,
        # Where this segment's frames say the child sits: its place on
        # the parent's lattice (1-based, as WRF counts), not in the
        # window it runs in, so that every segment's frames are one
        # moving nest's history (offline_child_run._write_frame).
        history_parent_start=(segment.child_i + 1, segment.child_j + 1), **place, **more), [lat, lon]


def _chain_disk(args, cut: Path, segment, left, freed=0, carry_on=False) -> dict:
    """What the segments ``left`` will ask of the disk (offline_child_run.chain_disk_projection), from one's cut.

    The disk is the run folder's, wherever the asking segment writes.  That
    one cut is on it already, so it is free space the chain does not need again.
    """
    size = sum(path.stat().st_size for path in cut.glob("wrfout_d*"))
    frames = sum(len(other.frames) for other in left)
    return {"segment_seconds": [(other.end - other.start).total_seconds() for other in left],
            "parent_window_bytes": size * frames // len(segment.frames), "freed_bytes": freed + size,
            "outdir": str(args.out), "carry_on": carry_on}


def _review_place(args) -> Path:
    """Where a review cuts its one segment: on the disk of ``--out``, as the run will.

    A whole segment of the parent's frames can be gigabytes, and a temporary
    folder is main memory on many machines.  A run folder that is there keeps
    it inside (its parent may be another disk, or not ours to write); a plan
    alone goes beside ``--out``, where its file goes too.
    """
    out = Path(args.out).absolute()
    if not args.dry_run and out.is_dir():
        return out
    place = out.parent
    while not place.is_dir():
        place = place.parent
    return place


@contextlib.contextmanager
def _review(args, segments, *, grid, restart, ratio, child_shape, domain, start, freed=0, warnings=True,
            own=None, own_sha256=None, one_ground=False):
    """The ordinary door's --dry-run of the longest of ``segments``, priced for the disk of all of them.

    Gives ``(plan file, config file, what it printed, its refusal after the
    plan or None, the segment, the review's own folders)``; the folders are
    gone afterwards.  A refusal before the plan is raised as it is.  Without
    ``warnings`` the door's are left to the run that follows.
    """
    import errno
    import io
    import tempfile

    from gpuwm import downscale
    from gpuwm.offline_child import parts_of_one_parent

    longest = max(segments, key=lambda s: (s.end - s.start, s.window_nx * s.window_ny))
    refusal = None
    with tempfile.TemporaryDirectory(prefix=REVIEW_FOLDER, dir=_review_place(args)) as held:
        folder, child = Path(held) / "parent", Path(held) / "child"
        try:
            cropped = crop_segment(longest, folder, grid, **({"one_ground": True} if one_ground else {}))
        except OSError as error:
            if error.errno != errno.ENOSPC:
                raise
            raise MovingDownscaleRefusal(
                f"the disk that holds {args.out} is full: it does not take one segment's part of the parent's frames, "
                "which the check of the whole run reads.  Nothing was changed") from error
        chain_disk = _chain_disk(args, folder, longest, segments, freed, carry_on=not args.dry_run)
        evidence = window_physics_evidence(restart, folder / "parent-physics.npz",
                                           nx=longest.window_nx, ny=longest.window_ny)
        call, _ = _segment_call(args, longest, {**cropped, "folder": folder}, evidence, ratio=ratio,
                                child_shape=child_shape, domain=domain, start=start, out=child, dry_run=True, own=own,
                                own_sha256=own_sha256, chain_disk=chain_disk)
        said = io.StringIO()
        planned = downscale.downscale_plan_path(child, dry_run=True)
        try:
            # A note nobody sees here is not yet said: the run says it.
            unseen = contextlib.nullcontext() if warnings else parts_of_one_parent()
            with unseen, contextlib.redirect_stdout(said), contextlib.redirect_stderr(sys.stderr if warnings else io.StringIO()):
                downscale.downscale_main(call)
        except ValueError as error:     # the door's refusals; one after the plan is said once the plan is written
            if not planned.is_file():
                raise
            refusal = error
        config = own.path if own is not None else downscale.derived_child_config_path(child, dry_run=True)
        yield planned, config, said.getvalue(), refusal, longest, (folder, child)


def _given_back(files, folders) -> int:
    """The bytes the disk gets back when these go: a file with several names once, one named elsewhere too not at all."""
    held = {}
    for path in (*files, *(path for folder in folders for path in folder.rglob("*"))):
        if not path.is_symlink() and path.is_file():
            stat = path.stat()
            held.setdefault((stat.st_dev, stat.st_ino), [stat.st_size, stat.st_nlink])[1] -= 1
    return sum(size for size, others in held.values() if others <= 0)


#: What a segment's plan says of the options its ``child.toml`` does not hold.
_OPTIONS_IN_THE_PLAN = {
    "--child-levels": ("child_levels_override",), "--child-surface-from": ("child_surface_from",),
    "--child-transport": ("lateral_boundary_hydrometeors", "child_transport"),
    "--edge-hold": ("lateral_boundary_hydrometeors", "envelope_km"),
    "--lake-state": ("child_settings", "values", "lake_state_source"),
    "--lake-state-path": ("child_settings", "values", "lake_state_path"),
}


def _same_child(args, derived: Path, plan: dict) -> None:
    """Refuse options that ask for another child than ``--out`` holds, where its version noted no call.

    The child it derived stands beside the frames, and each finished segment kept its plan.  A value today's version
    derives otherwise from the same options is no other child: the file's stays
    (:func:`gpuwm.downscale.derived_child_difference`)."""
    from gpuwm.downscale import (
        DERIVED_CHILD_CONFIG_NAME, OPTIONS_OF_THE_SUITE, derived_child_difference, given_child_settings)

    out = Path(args.out)
    try:
        began = json.loads(next(iter(sorted((out / SEGMENTS_DIR).glob("s[0-9]*/downscale-plan.json")))).read_text("utf-8"))
    except (StopIteration, ValueError):
        began = {}
    for option, keys in _OPTIONS_IN_THE_PLAN.items():
        before, now = began, plan
        for key in keys:
            before, now = ((side or {}).get(key, KeyError) if isinstance(side, dict) else KeyError for side in (before, now))
        if KeyError not in (before, now) and (before or None) != (now or None):
            raise MovingDownscaleRefusal(
                f"--carry-on: {out} was made with {option} {before}, this call has {now}: repeat the options the chain "
                "was started with, or give another --out")
    file = out / DERIVED_CHILD_CONFIG_NAME
    if not file.is_file():
        return      # the run names it: it is what every later segment runs
    first, changed, there = derived_child_difference(
        file.read_text("utf-8"), derived.read_text("utf-8"), named=given_child_settings(args), place=False,
        levels_named=args.child_levels is not None,
        physics_named=any(getattr(args, option, None) is not None for option in OPTIONS_OF_THE_SUITE))
    if first is None and changed:
        key, value = next(iter(changed.items()))
        first = f"{key} = {there.get(key)!r} there, {value!r} now"
    if first is not None:
        raise MovingDownscaleRefusal(
            f"--carry-on: these options ask for another child than {out} holds ({first}).  Repeat the options the "
            "chain was started with, or give another --out")


def _refuse_what_is_left(args, left, *, older=False, **how) -> None:
    """The refusal of the segments a --carry-on still has to run, before it takes anything away."""
    with _review(args, left, warnings=False, **how) as (planned, derived, said, refusal, _, _):
        plan = json.loads(planned.read_text("utf-8"))
        disk = plan.get("disk") or {}
        if older and how.get("own") is None:
            _same_child(args, derived, plan)
    for line in said.splitlines():
        if " will write about " in line:
            print(line.replace(str(Path(planned).parent / "child"), str(args.out)), flush=True)
    if refusal is not None:
        raise refusal
    if disk.get("refusal"):
        raise MovingDownscaleRefusal(
            f"--carry-on: {disk['refusal']}.  Nothing was changed: what the unfinished segments hold is counted as free")


def review_chain(args, record, segments, *, grid, restart, ratio, child_shape, domain, start, own=None,
                 own_sha256=None, one_ground=False) -> int:
    """``--dry-run``: the plan of the whole chain beside ``--out``; nothing is run, fetched or left behind.

    Every segment is the same child on another place, so the ordinary door
    reviews one of them, the longest, on its own cut of the parent.  What it
    says of the grid, the settings, the memory and the card holds for all,
    and it prices the disk of every segment, as the run does before its first.
    """
    from gpuwm import downscale
    from gpuwm.supervisor import atomic_write_json

    out = Path(args.out)
    with _review(args, segments, grid=grid, restart=restart, ratio=ratio, child_shape=child_shape, domain=domain,
                 start=start, own=own, own_sha256=own_sha256, one_ground=one_ground) as (planned, config, said, refusal, longest, (folder, child)):
        fields = history_names(config)
        toml = read_config_text(config)

        def real(text):
            """The review's own folder is gone when the plan is read: its paths become the chain's."""
            for own, path in ((str(child), str(out)), (str(folder), record["parent"]["frames_dir"])):
                text = text.replace(json.dumps(own)[1:-1], json.dumps(path)[1:-1]).replace(own, path)
            return text

        plan = json.loads(real(planned.read_text("utf-8")))
    # The door saw one segment's window and the window's own checkpoint: a reader looks on the parent.
    corner = {"i_parent_start": longest.child_i + 1, "j_parent_start": longest.child_j + 1}
    for part in ("placement", "child_grid"):
        if isinstance(plan.get(part), dict):
            plan[part].update({key: value for key, value in corner.items() if key in plan[part]})
    if isinstance(plan.get("physics_binding"), dict):
        plan["physics_binding"].update(evidence_path=str(restart), evidence_sha256=_sha256(restart))
    said = real(said.split("{\n", 1)[0])
    out.parent.mkdir(parents=True, exist_ok=True)
    if own is None:
        config = downscale.derived_child_config_path(out, dry_run=True)
        config.write_text(toml, encoding="utf-8")
    rows, before = [], None
    for segment, place in zip(segments, child_places(segments, grid)):
        moved = [0, 0] if before is None else [(segment.child_i - before.child_i) * ratio,
                                               (segment.child_j - before.child_j) * ratio]
        rows.append({**segment.to_json(), "child_centre_latlon": place, "moved_child_cells": moved})
        before = segment
    plan.update(
        outdir=str(out), child_config=str(config), output_fields=fields,
        parent_frames=sorted({str(frame.path) for segment in segments for frame in segment.frames}),
        parent={**(plan.get("parent") or {}), "run_dir": record["parent"]["frames_dir"], "restart": str(restart),
                "domain": domain, "frames": len(record["parent"]["footprints"])},
        moving_child={**{key: record[key] for key in ("follow", "child")}, "reviewed_segment": longest.index,
                      "segments": rows})
    plan_path = downscale.downscale_plan_path(out, dry_run=True)
    atomic_write_json(plan_path, plan)
    print(said, end="")
    for row in rows:
        print(f"gpuwm downscale --follow: segment {row['index'] + 1} of {len(rows)}, {row['start'][11:16]}-"
              f"{row['end'][11:16]}, centre {row['child_centre_latlon'][0]:.4f}, {row['child_centre_latlon'][1]:.4f}, "
              f"moved {row['moved_child_cells'][0]},{row['moved_child_cells'][1]} child cells")
    downscale.print_downscale_plan(plan, plan_path)
    if refusal is not None:
        raise refusal
    return 0


def _segment_args(args, **changes) -> argparse.Namespace:
    namespace = argparse.Namespace(**vars(args))
    namespace.follow = None
    namespace.carry_on = False
    namespace.moving_child = True
    namespace.follow_every = None
    namespace.dry_run = False
    namespace.child_config = None
    namespace.i_parent_start = None
    namespace.j_parent_start = None
    for key, value in changes.items():
        setattr(namespace, key, value)
    return namespace


def _link(source: Path, target: Path) -> None:
    if target.exists() or target.is_symlink():
        return
    try:
        target.symlink_to(os.path.relpath(source, target.parent))
    except OSError:
        shutil.copy2(source, target)


def _link_frame(source: Path, target: Path) -> None:
    """A history frame into the run folder as a file OF that folder.

    A hard link (a copy where the disk cannot link): the frames of every
    segment then sit in one folder, which is what makes them one run to a
    reader.  The renderer keys a history series on the folder its file is
    in, after following symbolic links (gpuwm.render
    _history_series_identity), so symlinked frames read as one run per
    segment folder and a window spanning a segment start was never drawn.
    """
    if target.exists() or target.is_symlink():
        return
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


class _Collector:
    """Links each segment's frames and maps into the run folder as they land.

    One frame per output time: a segment after the first starts on the time
    the one before it ended, and that earlier frame (the forecast itself) is
    the one kept.  Maps the same way, by their path under ``png/``.  Swept
    every few seconds while a segment runs, so a reader of the run folder
    sees the first map as soon as the first segment draws it.
    """

    def __init__(self, out: Path):
        self.out = out
        self.frames: set[str] = set()
        self.maps: set[str] = set()
        self._lock = threading.Lock()

    def sweep(self, folder: Path) -> None:
        with self._lock:
            for frame in sorted(folder.glob("wrfout_d*")):
                if _FRAME_NAME.match(frame.name) is None or frame.name in self.frames:
                    continue
                self.frames.add(frame.name)
                _link_frame(frame, self.out / frame.name)
            png = folder / "png"
            if not png.is_dir():
                return
            for picture in sorted(png.rglob("*.png")):
                relative = str(picture.relative_to(png))
                if relative in self.maps:
                    continue
                self.maps.add(relative)
                target = self.out / "png" / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                _link(picture, target)

    def watch(self, folder: Path, every: float = 5.0):
        stop = threading.Event()

        def loop():
            while not stop.wait(every):
                try:
                    self.sweep(folder)
                except OSError:
                    pass

        thread = threading.Thread(target=loop, name="moving-collector",
                                  daemon=True)
        thread.start()
        return stop, thread


def _child_spec_zone(out: Path) -> int:
    """The child's spec_zone, the ring its warm starts reseed (default 1).

    Read from the child configuration the run folder keeps (the first
    segment's, which every segment shares but for its placement), the
    value offline_child_warm.apply_warm_start reads off the child's config.
    """

    from gpuwm.config import RunConfig

    default = int(RunConfig.spec_zone)
    for config in sorted(out.glob("*.toml")):
        try:
            document = read_config_tables(config)
        except (OSError, ValueError):
            continue
        value = (document.get("run") or {}).get("spec_zone")
        if value is not None:
            return int(value or 0)
    return default


def _segment_render_products(folder: Path) -> str | None:
    """The product request a segment was drawn with (its plan's admitted spec)."""
    from gpuwm.downscale import DOWNSCALE_PLAN_NAME

    try:
        plan = json.loads((folder / DOWNSCALE_PLAN_NAME).read_text("utf-8"))
    except (OSError, ValueError):
        return None
    value = plan.get("render_products")
    return None if value is None else str(value)


def draw_run_windows(out: Path, closing, render_products) -> dict:
    """The windows ending on ``closing``, drawn over the run folder's frames.

    A segment draws what its own frames hold, and every window that reaches
    back past its start (1 h rain at the first whole hour of a segment, a
    6 h or run-total window at any hour) needs frames earlier segments
    wrote, which only the run folder holds as one history.  So once a
    segment's frames are in, its whole-hour frames are drawn again for the
    windowed part of the request alone (live_products.windowed_request),
    beside every earlier frame of the grid: the context the end-of-run
    windowed pass of every other route gives a window
    (live_products.windowed_passes).  The renderer joins the frames at
    earlier places as one moving nest's (rw_wrfbatch nest_move), so the
    windows close across the moves.

    Breakage it prevents: WOOF setup-following runs showed no 1 h rain on
    their moving 1 km and 333 m grids at any hour (production
    the recorded run, 2026-10-27).
    """
    from gpuwm.go_cli import render_command, render_inputs_file
    from gpuwm.live_products import catalog_windowed_slugs, windowed_request

    closing = sorted(Path(f) for f in closing)
    record = {"frames": [f.name for f in closing], "products": None,
              "context": 0, "rc": None, "maps": 0, "seconds": 0.0}
    if not closing or render_products is None or str(render_products).strip().lower() in ("", "none"):
        return record
    request = windowed_request(render_products, catalog_windowed_slugs)
    record["products"] = request or None
    if not request:
        return record
    domains = {f.name[:len("wrfout_dNN")] for f in closing}
    last = closing[-1].name
    context = sorted(
        f for f in out.glob("wrfout_d*")
        if _FRAME_NAME.match(f.name) and f.name[:len("wrfout_dNN")] in domains
        and f.name < last and f not in closing)
    record["context"] = len(context)
    render = out / "png"
    began = Began()
    started = time.perf_counter()
    plan = {"render": render, "render_products": request}
    with render_inputs_file() as inputs:
        command = render_command(plan, closing, context_frames=context,
                                 inputs_file=inputs)
        completed = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    record["seconds"] = round(time.perf_counter() - started, 1)
    record["rc"] = completed.returncode
    record["maps"] = sum(
        1 for p in (render.rglob("*.png") if render.is_dir() else ())
        if not p.is_symlink() and p.stat().st_mtime >= began.since() - 1.0)
    if completed.returncode != 0:
        record["stderr"] = (completed.stderr or "")[-2000:]
        print(f"gpuwm downscale --follow: the windows ending on "
              f"{', '.join(record['frames'])} were not drawn (render exited "
              f"{completed.returncode}): {record['stderr'][-400:]}", flush=True)
    return record


def _target_track(args, footprints, point):
    """``--follow target``: the target's track over the parent's frames, and its record."""
    from gpuwm.setup_targets import SetupTargetRefusal, TargetConfig, follow_track, read_path

    target = getattr(args, "follow_target", None)
    if not target:
        raise MovingDownscaleRefusal(
            "--follow target needs --follow-target (low, cape-shear, boundary, object or path)")
    segment = getattr(args, "follow_segment", None)
    if segment is not None:
        try:
            values = [float(v) for v in str(segment).split(",")]
        except ValueError:
            values = []
        if len(values) != 4:
            raise MovingDownscaleRefusal("--follow-segment is LAT,LON,LAT,LON")
        segment = [values[:2], values[2:]]
    try:
        config = TargetConfig.for_target(target, threshold=getattr(args, "follow_threshold", None),
                                         boundary_field=getattr(args, "follow_boundary_field", None),
                                         object_field=getattr(args, "follow_field", None), segment=segment)
        if config.target == "path":
            if getattr(args, "follow_path", None) is None:
                raise MovingDownscaleRefusal("--follow-target path needs --follow-path FILE (timed points)")
            config.path = read_path(args.follow_path)
        start_point = point
        if start_point is None and segment is not None:
            start_point = ((segment[0][0] + segment[1][0]) / 2.0, (segment[0][1] + segment[1][1]) / 2.0)
        track, fixes = follow_track([f.path for f in footprints], [f.valid_time for f in footprints],
                                    config, start_point)
    except SetupTargetRefusal as error:
        raise MovingDownscaleRefusal(str(error)) from None
    basis = ("the user's path (not a tracker)" if config.target == "path" else
             f"the {config.target} target, fixed on each parent frame from model state")
    hits = sum(1 for f in fixes if f.get("ok"))
    return track, {"target": config.target, "basis": basis, "fixes": fixes, "hits": hits,
                   "frames": len(fixes), "config": {k: v for k, v in vars(config).items() if k != "path"}}


def _write_track_window(source: Path, target: Path, *, start: datetime,
                        end: datetime) -> None:
    with open(source, newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    if not rows:
        return
    kept = [rows[0]]
    for row in rows[1:]:
        try:
            when = datetime.strptime(row[0], "%Y-%m-%d_%H:%M:%S")
        except (ValueError, IndexError):
            continue
        if start <= when <= end:
            kept.append(row)
    with open(target, "w", newline="", encoding="utf-8") as handle:
        csv.writer(handle, lineterminator="\n").writerows(kept)


def _child_frame_footprints(frames) -> list[dict]:
    frames = list(frames)
    if not frames:
        return []
    with ThreadPoolExecutor(max_workers=_workers(len(frames))) as pool:
        corners = list(pool.map(_corner, frames))
    return [{"frame": frame.name, "first_mass_point": [lat, lon], "shape": [ny, nx]}
            for frame, (lat, lon, ny, nx, _dx) in zip(frames, corners)]


def _moving_edge_record(segments):
    """Keep zero and missing receipts distinct and in segment order."""
    edges = [row.get("lateral_boundary_hydrometeors") for row in segments]
    return {"by_segment": edges} if any(edge is not None for edge in edges) else None


# ---------------------------------------------------------------------------
# Going on with a chain (--carry-on)
# ---------------------------------------------------------------------------

#: What a call may change between the first run and ``--carry-on``: where and for how long it runs, the card, and
#: whether it runs whole or in tiles.  The path, the parent and its checkpoint are compared by what they give;
#: everything else word for word.
CARRY_ON_MAY_DIFFER = frozenset((
    "out", "hours", "carry_on", "func", "command", "parent", "parent_restart", "follow_path", "follow_path_again",
    "vram_gib", "auto_vram",
    "tiles", "tiles_vram_gib", "card", "devices", "no_memory_gate", "dry_run", "explain", "interactive", "help_all",
    "highres_cache", "health_interval_seconds"))

#: The folder of a check's own cut (:func:`_review`) begins with this.
REVIEW_FOLDER = ".gpuwm-follow-"

#: A segment's own folders under ``segments/``: its run, its cut of the parent, its window starts.
_SEGMENT_FOLDER = re.compile(rf"s(?P<index>\d{{2,}})(?P<part>-parent|-{WINDOW_STARTS_DIR})?")


#: Options that name a file and arrive as text.
_FILES_AS_TEXT = ("lake_state_path", "parent_strip")


def _sha256(path) -> str | None:
    if not Path(path).is_file():
        return None
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _call_note(args) -> dict:
    """The settings of a call that ``--carry-on`` compares (``record["call"]``); a file with its checksum, because
    another one can have come under the same name."""
    def words(key, value):
        if not isinstance(value, Path) and not (key in _FILES_AS_TEXT and value and Path(value).is_file()):
            return None if value is None else str(value)
        path = Path(value).resolve()
        if not path.is_file():
            return str(path)
        return f"{path} (sha256 {_sha256(path)})"

    note = {key: words(key, value) for key, value in sorted(vars(args).items()) if key not in CARRY_ON_MAY_DIFFER}
    return {**note, **_kind_of_start(args)}


def _kind_of_start(args) -> dict:
    """What decides every segment's start beside the options as typed, as it is in force: one chain has one kind."""
    from gpuwm import wrf_exact
    from gpuwm.downscale import _flag_pressure
    from gpuwm.offline_child_geography import (
        CHILD_PRESSURE_ALL_WATER, CHILD_PRESSURE_PARENT, _raw_static_table, default_child_pressure)

    table = _raw_static_table(args.child_config) if getattr(args, "child_config", None) else None
    pressure = _flag_pressure(args) or (table or {}).get("pressure") or default_child_pressure(True)
    return {"parent_pressure": str(pressure == CHILD_PRESSURE_PARENT),
            "all_water_pressure": str(pressure == CHILD_PRESSURE_ALL_WATER), "GPUWM_WRF_EXACT": str(bool(wrf_exact.ENABLED))}


def _pressure_it_began_with(args, old: dict) -> None:
    """Where neither the option nor the child's file names whose pressure a stretch starts with, the chain's own stays.

    THE BREAKAGE: the default moved, and a chain begun with the one before was asked for ``--parent-pressure``."""
    from gpuwm.downscale import _flag_pressure
    from gpuwm.offline_child_geography import _raw_static_table

    call = old.get("call") or {}
    began = call.get("parent_pressure", "False")    # a version that noted none knew the balanced start alone
    table = _raw_static_table(args.child_config) if getattr(args, "child_config", None) else None
    if _flag_pressure(args) is not None or (table or {}).get("pressure"):
        return
    if call.get("all_water_pressure") == "True":
        args.all_water_pressure = True
    elif began in ("True", "False"):
        args.parent_pressure = began == "True"


def _settings_it_began_with(checkpoint: Path, own: OwnChild) -> dict:
    """What the finished segments ran and the child's file does not name (``nest_settings``), said once.

    THE BREAKAGE: a chain begun with an earlier version ended at the first setting whose default had moved since
    ("mu_relax_version: restart='wrf_480' run='wrf_481'"), and the file its settings stand in named none of it."""
    from gpuwm.io import restart_continuation
    from gpuwm.io.restart import read_restart_header
    from gpuwm.offline_child_carry import GROUND_SETTINGS

    header = read_restart_header(checkpoint)
    if restart_continuation.other_release(header):
        version = restart_continuation.writer_version(header)
        print(f"gpuwm downscale --follow: this chain was started with gpuwm {version}.  "
              f"{restart_continuation.settings_words(version)}", flush=True)
    return restart_continuation.nest_settings(checkpoint, own.cfg, own.path, leave=GROUND_SETTINGS)


def _utc(text: str) -> datetime:
    return datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ")


def _earlier_record(out: Path) -> dict | None:
    """``moving-child.json`` of the call that made ``out``; None when no segment was finished there."""
    path = out / MOVING_CHILD_RECORD
    if not path.is_file():
        return None
    try:
        record = json.loads(path.read_text("utf-8"))
    except ValueError as error:
        raise MovingDownscaleRefusal(f"--carry-on: {path} cannot be read ({error})") from None
    if not isinstance(record, dict) or record.get("schema") != MOVING_CHILD_SCHEMA:
        raise MovingDownscaleRefusal(f"--carry-on: {path} is not a following child's record")
    return record


def _noted_no_call(old: dict | None) -> bool:
    """A chain of 3.1.3 or older with something to go on from: its record notes neither its call nor a kind of move.

    The first record after it went on notes both and says ``begun_by``, so that a second --carry-on goes the same way."""
    return old is not None and any(row.get("result") == "PASS" for row in old["segments"]) and (
        "call" not in old or "begun_by" in old)


def _segment_restart(out: Path, index: int) -> Path | None:
    """A finished segment's own checkpoint, wherever the run folder is now."""
    folder = out / SEGMENTS_DIR / f"s{index:02d}"
    try:
        name = json.loads((folder / "report.json").read_text("utf-8")).get("final_restart")
    except (OSError, ValueError):
        return None
    path = folder / Path(name).name if name else None
    return path if path is not None and path.is_file() else None


def _finished_segments(out: Path, old: dict, record: dict, segments) -> list[dict]:
    """The finished segments of ``old`` that are the start of THIS run; a difference is refused by name.

    Everything a segment hands on is on disk: its folder has its frames, its checkpoint and a report.json, and the
    record is written after every segment.  What must hold:

    * the same child (ratio, size, start, output interval), ``--follow`` mode and other settings (levels, LES closure,
      physics profile, ground, ...; ``record["call"]``, and for a chain whose version noted none the child it derived,
      :func:`_same_child`);
    * the same parent (domain, spacing, checkpoint, frame interval) with the same frames at the same places; more may
      have come;
    * every finished segment is the one planned now at its place in the row (times, place, window, frames), which is
      what another path would break.  The point the path asked for may move within the cell.

    The end may be later, never earlier.  A last segment the earlier end had cut short is run again in full.  When
    segments remain, the last kept one must have its checkpoint; the checkpoints of the others may be gone.
    """
    new = json.loads(json.dumps(record, default=str))

    def differs(what, before, now):
        return MovingDownscaleRefusal(f"--carry-on: {out} was made with {what} {before}, this call has {now}")

    for part, keys in (("child", ("ratio", "nx", "ny", "start", "output_interval_seconds")), ("follow", ("mode",)),
                       ("parent", ("domain", "spacing_m", "restart", "frame_interval_seconds"))):
        for key in keys:
            if old[part].get(key) != new[part].get(key):
                raise differs(f"{part} {key} =", old[part].get(key), new[part].get(key))
    # A version before the whole move noted no kind: it started every segment again.
    before, now = (side["child"].get("seam", "restarted") for side in (old, new))
    if before != now:
        kinds = {"whole": "moves that carry the whole child",
                 "restarted": "moves that start the child again from its parent"}
        raise MovingDownscaleRefusal(
            f"--carry-on: {out} was made with {kinds.get(before, before)}, this call has {kinds[now]}: one chain has "
            "one kind.  Run it again into another --out")
    # A version that noted no call knew neither a child of the user's own nor another start than the balanced one.
    noted = old.get("call", {**new["call"], "child_config": None, "parent_pressure": "False"})
    for key in sorted((noted.keys() | new["call"].keys()) - CARRY_ON_MAY_DIFFER):
        before, now = noted.get(key), new["call"].get(key)
        # A version that has one more option, left alone here, runs what the earlier one ran.
        if before != now and not (key not in noted and now in (None, "False")):
            raise differs(key if key.isupper() else f"--{key.replace('_', '-')}", before, now)
    before, now = ([(row["valid_time"], row["origin"], row["shape"]) for row in side["parent"]["footprints"]]
                   for side in (old, new))
    if before[:len(now)] != now[:len(before)]:
        raise MovingDownscaleRefusal(f"--carry-on: the parent's frames are not those {out} was made from")

    done = []
    passed = [row for row in old["segments"] if row.get("result") == "PASS"]
    if passed and _utc(passed[-1]["end"]) > segments[-1].end:
        raise MovingDownscaleRefusal(
            f"--carry-on: {out} already reaches {passed[-1]['end']} and this call ends at "
            f"{segments[-1].end:%Y-%m-%dT%H:%M:%SZ}: give a later end, or another --out")
    for kept, segment in zip(passed, segments):
        planned = {key: value for key, value in segment.to_json().items()
                   if key not in ("track_target_lattice", "clamped_to_parent", "parent_blended_rows")}
        other = [key for key, value in planned.items() if kept.get(key) != value]
        if other and kept is passed[-1] and kept["start"] == planned["start"] and _utc(kept["end"]) < segment.end:
            break   # the earlier end cut it short
        if other:
            raise MovingDownscaleRefusal(
                f"--carry-on: segment {segment.index + 1} of {out} is not the one planned now "
                f"({', '.join(other)} differ): another path, box or time")
        done.append(kept)
    if len(done) < len(segments):   # the next one takes over from a checkpoint
        whole = len(done)
        while done and _segment_restart(out, len(done) - 1) is None:
            done.pop()
        if whole and not done:
            raise MovingDownscaleRefusal(
                f"--carry-on: no finished segment of {out} has its checkpoint any more; run it again into another "
                "--out")
    if done:
        _same_parent(out, segments[len(done) - 1])
    return done


def _as_begun(old: dict, segments, place) -> list[Segment]:
    """``segments``, the finished ones of ``old`` at the places they were given.

    Every segment is placed by itself, so a chain keeps the finished ones where
    they ran and goes on by today's rule.  Each notes how many blended rows its
    window kept clear of; one made before the windows did notes none.
    ``place(rows)`` is the whole plan with ``rows`` of them.
    """
    plans, begun = {}, list(segments)
    for index, (kept, segment) in enumerate(zip(
            [row for row in old["segments"] if row.get("result") == "PASS"], segments)):
        rows = int(kept.get("parent_blended_rows", 0))
        if rows != (0 if segment.blend is None else segment.blend.rows):
            if rows not in plans:
                plans[rows] = place(rows)
            begun[index] = plans[rows][index]
    return begun


def _where_it_went(old: dict, segments) -> list[Segment]:
    """``segments``, the finished ones of ``old`` where they ran (``--follow-path-again``): the path that placed them has
    been corrected since."""
    went = list(segments)
    for index, (kept, segment) in enumerate(zip(
            [row for row in old["segments"] if row.get("result") == "PASS"], segments)):
        (child_i, child_j), (window_i, window_j) = kept["child_lattice_start"], kept["window_lattice_start"]
        went[index] = replace(segment, child_i=child_i, child_j=child_j, window_i=window_i, window_j=window_j,
                              clamped=bool(kept["clamped_to_parent"]), target=tuple(kept["track_target_lattice"]))
    return went


class _PathAgain:
    """``--follow-path-again``: the file of the path is read again as each segment begins.

    Whoever watches the run writes a corrected path beside the old file and
    renames it.  The segments that have not begun are placed anew by the rule
    that placed them first; what was prepared ahead for another place is not
    used (:meth:`gpuwm.moving_window._Window.take`).  A file that cannot be
    read leaves the path as it was: that is no reason to end a run.
    """

    def __init__(self, path: Path, footprints, grid, track, place):
        self.path, self.footprints, self.grid, self.place = Path(path), footprints, grid, place
        self.track, self.sum = track, None
        try:
            rows, now = self._read()
            if rows == list(track):     # else it was written anew since: the first segment reads that
                self.sum = now
        except (OSError, ValueError, KeyError, TypeError):
            pass

    def _read(self):
        """``(rows, checksum)`` of one and the same version of the file."""
        from gpuwm.setup_targets import read_path

        while True:
            before = zlib.crc32(self.path.read_bytes())
            rows = read_path(self.path)
            if zlib.crc32(self.path.read_bytes()) == before:
                return rows, before

    def begins(self, segments, index: int) -> bool:
        """Before segment ``index``: whether ``segments[index:]`` stand anew.  Says one line either way."""
        changed = False
        try:
            rows, now = self._read()
            if now != self.sum:
                targets, _ = child_targets(self.footprints, self.grid, mode="storm", point=None, track=rows)
                segments[index:] = self.place(targets)[index:]
                self.track, self.sum, changed = rows, now, True
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"gpuwm downscale --follow: {self.path} could not be read again before segment {index + 1} ({error}); "
                  "the child goes on along the path it has", file=sys.stderr, flush=True)
        print(json.dumps({"event": "path_read", "segment": index + 1, "changed": changed,
                          "child_ij": [segments[index].child_i, segments[index].child_j], "path_crc32": self.sum}), flush=True)
        return changed


def _same_parent(out: Path, segment: Segment) -> None:
    """Refuse a parent that was run again since: its frame at the seam must hold what the kept cut of it holds."""
    frame = segment.frames[-1]
    kept = out / SEGMENTS_DIR / f"s{segment.index:02d}-parent" / frame.path.name
    if not kept.is_file():
        return
    window = {"ni": segment.window_nx, "nj": segment.window_ny}
    was = read_window_fields(kept, ("PSFC", "T2", "U10", "V10", "HGT"), i0=0, j0=0, **window)
    now = read_window_fields(frame.path, tuple(was), i0=segment.window_i - frame.origin_i,
                             j0=segment.window_j - frame.origin_j, **window)
    if "HGT" in was and "HGT" in now:    # the cut put those columns on another ground
        own = (np.abs(now.pop("HGT") - was.pop("HGT")) <= SAME_GROUND_M).reshape(segment.window_ny, segment.window_nx)
        if deepest(segment) is not None:
            own &= rows_from_edge(frame, i0=segment.window_i, j0=segment.window_j, **window) >= segment.blend.rows
        was, now = ({name: value[..., own] for name, value in side.items()} for side in (was, now))
    from gpuwm.ingest.host_arrays import same_or_both_lost
    if any(name not in now or not same_or_both_lost(was[name], now[name]) for name in was):
        raise MovingDownscaleRefusal(
            f"--carry-on: the parent's {frame.path.name} is not the one {out} was made from: the parent was run again")


def _leftovers(out: Path, done: int, *, domain: int, until: datetime) -> tuple[list[Path], list[Path]]:
    """``(files of the run folder, segment folders)`` that the segments after the ``done`` finished ones left.

    Only what this run made itself: the folders by the names it gives them, a frame or map of the run folder because
    an unfinished segment's own folder holds it, the earlier end's checkpoint because a segment holds it.  A link where
    the run makes a folder or a frame, and a later frame of the child that no unfinished segment holds, are refused by
    name.  Everything else in the folder stays.  Nothing is taken away here.
    """
    def refuse(path, why):
        return MovingDownscaleRefusal(
            f"--carry-on: {path} {why}; nothing was changed.  Move it away, or give another --out")

    root = out / SEGMENTS_DIR
    if root.is_symlink():
        raise refuse(root, "is a link, not the folder this run made")
    # The cut of a check that was killed.
    folders = [entry for entry in sorted(out.glob(REVIEW_FOLDER + "*")) if entry.is_dir() and not entry.is_symlink()]
    for entry in sorted(root.iterdir()) if root.is_dir() else ():
        match = _SEGMENT_FOLDER.fullmatch(entry.name)
        if match is not None and int(match["index"]) >= done:
            if entry.is_symlink() or not entry.is_dir():
                raise refuse(entry, "is not a folder this run made")
            folders.append(entry)
    runs = [folder for folder in folders if folder.parent == root and _SEGMENT_FOLDER.fullmatch(folder.name)["part"] is None]
    # A cut made ahead that no segment took over (gpuwm.moving_window).
    folders += [entry for entry in sorted(root.glob(".follow-*")) if entry.is_dir() and not entry.is_symlink()]
    theirs = {path.name for folder in runs for path in folder.glob("wrfout_d*") if _FRAME_NAME.match(path.name)}
    files = []
    for frame in sorted(out.glob("wrfout_d*")):
        if _FRAME_NAME.match(frame.name) is None or _frame_domain(frame) != domain or _frame_time(frame) <= until:
            continue
        if frame.is_symlink() or frame.name not in theirs:
            raise refuse(frame, "is later than the last finished segment and was not made by the unfinished one")
        files.append(frame)
    maps = [out / "png" / path.relative_to(folder / "png")
            for folder in runs for path in (folder / "png").rglob("*.png")]
    files += [path for path in maps if path.is_symlink() or path.is_file()]
    held = {path.name for path in root.glob("s*/gpuwmrst_d*")}
    files += [path for path in sorted(out.glob("gpuwmrst_d*"))
              if path.name in held or path.is_symlink() and root.resolve() in path.resolve().parents]
    return files, folders


def _write_record(out: Path, record: dict) -> None:
    """The record, whole or not at all: a run stopped while it was written must still be able to go on."""
    from gpuwm.fetch_guard import atomic_write_text

    atomic_write_text(out / MOVING_CHILD_RECORD, json.dumps(record, indent=2, sort_keys=True, default=str) + "\n")


def _refuse_used(out: Path) -> None:
    if out.exists() and any(out.iterdir()):
        raise MovingDownscaleRefusal(f"--out {out} already holds files")


def _take_back(out: Path, crop_dir: Path, *, first: bool, made: bool) -> None:
    """Remove what this call put into ``out`` for a segment that was refused before it began, and nothing else.

    Cutting a segment can take minutes, and somebody may have put a file of
    his own into the folder since.  A folder that was there before stays, but
    empty again, so that the corrected call is not told the folder is used.
    """
    shutil.rmtree(crop_dir)
    if not first:
        return
    for name in ("target-track.csv", "target-fixes.json"):
        (out / name).unlink(missing_ok=True)
    for folder in (out / SEGMENTS_DIR, *((out,) if made else ())):
        with contextlib.suppress(OSError):      # not empty: not only ours
            folder.rmdir()


def _own_folder(out: Path, held: contextlib.ExitStack, *, required: bool) -> None:
    """The lock a following child holds on its run folder while it works there.

    Two calls at once would each take away the segment the other is running.  The operating system gives the lock back
    when its holder ends, however it ends.  A call without ``--carry-on`` takes away nothing, so it also runs where
    this account can keep no lock.
    """
    from gpuwm.fetch_guard import FetchLockBusy, FetchLockRootRefused, hold

    lock = hold("moving-child", out, timeout_s=0.0, progress=lambda text: None)
    try:
        lock.acquire()
    except FetchLockBusy as error:
        raise MovingDownscaleRefusal(
            f"another gpuwm downscale --follow is working in {out} ({error.holder}); nothing was changed") from None
    except (FetchLockRootRefused, OSError):
        if required:
            raise
    else:
        held.callback(lock.release)


def _line_to_go_on() -> str:
    """The line that started this call, with ``--carry-on``."""
    words = sys.argv[1:]
    line = ["gpuwm", *words, *([] if "--carry-on" in words else ["--carry-on"])]
    typed = subprocess.list2cmdline(line) if os.name == "nt" else shlex.join(line)
    if "downscale" not in words or len(typed) > 2000:   # started from a program, or every frame named
        return "the same call with --carry-on"
    return typed


def _ground_did_not_come(error, out: Path, done: int, planned: int):
    """The refusal of a later segment's ground, with what is finished and
    how to go on from there."""
    kept = "segment 1 is" if done == 1 else f"segments 1 to {done} are"
    return type(error)(
        f"{str(error).rstrip('.')}.  Of {planned} segments, {kept} finished and kept in {out}",
        remedy=f"{error.remedy.rstrip('.')}.  Then go on with segment {done + 1}: {_line_to_go_on()}",
        folders=(*error.folders, out))


def _no_room(error) -> OSError | None:
    """The write that found the disk full, itself or behind the error that reports it (the checkpoint's writer)."""
    from gpuwm.cli_paths import _NO_ROOM

    while error is not None and not (isinstance(error, OSError) and error.errno in _NO_ROOM):
        error = error.__cause__
    return error


def _disk_is_full(error: OSError, out: Path) -> MovingDownscaleRefusal:
    """Which disk is full, what of the run is finished, and the line that goes on.

    THE BREAKAGE THIS ENDS: a checkpoint that found no room ended the run in a traceback of the writer's thread, and a
    frame that found none in a sentence that named no folder and did not say that the finished segments stay.
    """
    from gpuwm.cli_paths import existing_folder

    named = next((name for name in (error.filename2, error.filename) if isinstance(name, (str, bytes, os.PathLike))),
                 out)
    folder = existing_folder(named)
    try:
        free = f" ({shutil.disk_usage(folder).free / 1024**3:.1f} GiB free)"
    except OSError:
        free = ""
    try:
        done = len((_earlier_record(out) or {}).get("segments", ()))
    except (OSError, MovingDownscaleRefusal):
        done = None
    if done:
        kept = (f"  {'Segment 1 is' if done == 1 else f'Segments 1 to {done} are'} finished and kept in {out}, "
                "with the checkpoint the run goes on from.")
        then = f"go on: {_line_to_go_on()}"
    else:
        kept = "" if done is None else "  No segment is finished yet."
        then = f"look at {out}" if done is None else f"remove {out} and start the same line again"
    which = "" if done is None else f" of segment {done + 1}"
    return MovingDownscaleRefusal(f"the disk that holds {folder} is full{free}, so a file{which} could not be written.{kept}\n"
                                  f"  remedy: free some space there, then {then}")


def moving_downscale_main(args) -> int:
    """``gpuwm downscale --follow MODE``."""
    from gpuwm.moving_inputs import moving_inputs
    from gpuwm.offline_child import parts_of_one_parent

    try:
        with contextlib.ExitStack() as held, moving_inputs(), parts_of_one_parent():
            return _moving_downscale(args, held)
    except (OSError, RuntimeError) as error:
        full = _no_room(error)
        if full is None or args.dry_run:
            raise
        raise _disk_is_full(full, Path(args.out)) from error


def _moving_downscale(args, held) -> int:
    from gpuwm.downscale import (
        PARENT_RESTART_LATEST, _discover_parent_series, _frame_spacing_m, _parse_point,
        _resolve_parent_restart, _verify_child_config_hash, downscale_main, hours_in_seconds, uneven_output_seconds)
    from gpuwm import products_missing
    from gpuwm.io.restart import read_restart_header
    from gpuwm.offline_child_geography import WRF_BLEND_WIDTH
    from gpuwm.products_missing import MAPS_NOT_DRAWN_EXIT

    started = time.perf_counter()
    mode = str(args.follow)
    if mode not in FOLLOW_MODES:
        raise MovingDownscaleRefusal(f"--follow must be one of {FOLLOW_MODES}")
    if args.parent_restart is None:
        raise MovingDownscaleRefusal(
            "--follow binds the child's physics from the parent's gpuwm "
            "checkpoint: pass --parent-restart PATH|latest")
    refuse_unused_options(args)
    every = float(args.follow_every or DEFAULT_FOLLOW_EVERY_SECONDS)
    own = None
    if args.child_config is None:
        ratio = int(args.ratio if args.ratio is not None else 3)
        child_nx, child_ny = _child_extent(args, ratio)

    frames = _discover_parent_series([Path(p) for p in args.parent],
                                     args.parent_domain)
    if args.child_config is not None:
        own = own_child(args, parent_dx=_frame_spacing_m(frames[0]))
        ratio, child_nx, child_ny = own.ratio, own.nx, own.ny
        if args.hours is not None or args.output_interval_seconds is not None:
            from gpuwm.explain import warn
            warn("--hours/--output-interval-seconds are ignored with "
                 "--child-config; the TOML's run_seconds and "
                 "output_interval_s are used")
    span_i, span_j = child_nx // ratio, child_ny // ratio
    domain = _frame_domain(frames[0])
    carry_on = bool(getattr(args, "carry_on", False))
    if carry_on and getattr(args, "dry_run", False):
        raise MovingDownscaleRefusal(
            "--carry-on takes away what a stopped segment left and runs it again; --dry-run runs nothing.  Give one "
            "of the two.  Nothing was changed")
    out = Path(args.out)
    old = _earlier_record(out) if carry_on else None
    if old is not None:
        _pressure_it_began_with(args, old)
    if old is not None and str(args.parent_restart) == PARENT_RESTART_LATEST:
        # The one that was the latest when the chain began: a parent that went on has written others since.
        restart = Path(old["parent"]["restart"])
        if not restart.is_file():
            raise MovingDownscaleRefusal(
                f"--carry-on: the parent checkpoint {out} was made with is gone: {restart}")
    else:
        restart = _resolve_parent_restart(args.parent_restart, frames, domain)
    header = read_restart_header(restart)
    parent_config = dict(header.get("config") or {})
    edge = int(parent_config.get("spec_bdy_width", 5)) + 1

    if own is None and not args.dry_run and not getattr(args, "parent_terrain", False):
        from gpuwm.offline_child_geography import begin_ground_digests
        begin_ground_digests(_frame_spacing_m(frames[0]) / ratio, highres_cache=getattr(args, "highres_cache", None))
    footprints, grid = frame_footprints(frames)
    footprints.sort(key=lambda f: f.valid_time)
    start = footprints[0].valid_time
    window = (footprints[-1].valid_time - start).total_seconds()
    if own is not None:
        seconds = float(own.cfg.run_seconds)
    else:
        seconds = hours_in_seconds(args.hours) if args.hours is not None else window
    if seconds > window + 1e-6:
        raise MovingDownscaleRefusal(
            f"the child asks for {seconds / 3600:g} h and the parent frames "
            f"cover {window / 3600:g} h from {start:%Y-%m-%d %H:%M}")
    times = [(f.valid_time - start).total_seconds() for f in footprints]
    gaps = [b - a for a, b in zip(times, times[1:])]
    interval, uneven = max(gaps), min(gaps) != max(gaps)
    if uneven and old is not None:
        # The chain began with this one; a parent that went on may have left a longer one since.
        interval = float(old["parent"]["frame_interval_seconds"])
    if uneven:
        output_interval = float(own.cfg.output_interval_s if own is not None else
                                args.output_interval_seconds or uneven_output_seconds(gaps, parent_config))
        if own is None and args.hours is None:
            seconds = max([t for t in times if t % output_interval == 0.0] or [seconds])
    every = min(every, seconds)
    if not uneven and (every % interval or seconds % interval):
        raise MovingDownscaleRefusal(
            f"--follow-every {every:g} s and the run length {seconds:g} s must "
            f"be whole numbers of the parent's {interval:g} s frame interval")
    if own is not None:
        output_interval = float(own.cfg.output_interval_s)
        if not uneven and not own.whole_steps(every):
            raise MovingDownscaleRefusal(
                f"--follow-every {every:g} s is no whole number of the child's "
                f"{own.cfg.dt:g} s steps")
    elif not uneven:
        output_interval = float(args.output_interval_seconds or interval)
    cuts = uneven_cuts(times, seconds=seconds, every=every, output_interval=output_interval) if uneven else None
    if cuts is not None and own is not None and not all(own.whole_steps(cut) for cut in cuts):
        raise MovingDownscaleRefusal(
            f"the child would be placed anew at {', '.join(f'{cut:g}' for cut in cuts[1:-1])} s, and not each of them "
            f"is a whole number of its {own.cfg.dt:g} s steps")
    if uneven:
        from gpuwm.offline_child import tell_uneven
        tell_uneven(frames[0].parent, min(gaps), max(gaps))     # of the whole parent: a part may hold even ones only
        # What hangs on the frames' interval is the same in every part of the chain.
        args.chain_interval_seconds = interval
        if own is None:
            args.output_interval_seconds = output_interval
    if not uneven and every % output_interval:
        raise MovingDownscaleRefusal(
            f"--follow-every {every:g} s must be a whole number of the child's "
            f"{output_interval:g} s output interval, so every segment ends on "
            "a frame")

    point = None if args.point is None else _parse_point(args.point)
    if point is None and mode == "fixed":
        raise MovingDownscaleRefusal(
            "--follow fixed needs --point LAT,LON: where on the ground the "
            "child stays")
    target_record = None
    if mode == "target":
        if point is not None and args.follow_target == "path":
            print("gpuwm downscale --follow: --point is not used: the path says where the child starts", flush=True)
        # A severe-weather setup, fixed on the parent's own frames (gpuwm.setup_targets): a surface low, the
        # CAPE x shear area, a dryline/front, a thresholded feature, or the user's own path.
        target_track, target_record = _target_track(args, footprints, point)
        targets, basis = child_targets(footprints, grid, mode="storm",
                                       point=None, track=target_track)
        basis = target_record["basis"]
        track_path = None
    else:
        track_path = find_storm_track(frames, domain) if mode == "storm" else None
        track = read_storm_track(track_path) if track_path is not None else None
        targets, basis = child_targets(footprints, grid, mode=mode,
                                       point=point, track=track)

    def place(rows, targets=targets):
        return plan_segments(
            footprints, targets, span_i=span_i, span_j=span_j, start=start, seconds=seconds, every=every, edge=edge,
            blend=Blend(rows) if rows else None, cuts=cuts,
            hypsometric_opt=int(parent_config.get("hypsometric_opt", 2)))

    blended = blended_rows(
        footprints, int(parent_config.get("spec_bdy_width", 5)) + int(header.get("blend_width", WRF_BLEND_WIDTH)))
    segments = place(blended)
    again = None
    if getattr(args, "follow_path_again", False):
        again = _PathAgain(args.follow_path, footprints, grid, target_track,
                           lambda corrected: place(blended, corrected))
    older = _noted_no_call(old)
    whole = old["child"].get("seam") == "whole" if older else goes_on_whole(args)
    own_sha256 = None
    if own is not None:
        # Every segment reads the file again; one edited meanwhile is refused.
        own_sha256 = _verify_child_config_hash(own.path, getattr(args, "child_config_sha256", None))

    if not carry_on:
        _refuse_used(out)
    if not args.dry_run:
        _own_folder(out, held, required=carry_on)
    if not carry_on:
        _refuse_used(out)   # another call may have begun in it just now
    if target_record is not None:
        track_path = out / "target-track.csv"
    record = {
        "schema": MOVING_CHILD_SCHEMA,
        "parent": {"frames_dir": str(Path(frames[0]).resolve().parent),
                   "domain": domain, "restart": str(restart),
                   "moves": parent_moves(footprints),
                   "spacing_m": _frame_spacing_m(frames[0]),
                   "frame_interval_seconds": interval,
                   "footprints": [f.to_json() for f in footprints]},
        "follow": {"mode": mode, "basis": basis,
                   "target": None if target_record is None else target_record["target"],
                   "track": None if track_path is None else str(track_path),
                   "every_seconds": every,
                   "point": None if point is None else list(point)},
        "child": {"ratio": ratio, "nx": child_nx, "ny": child_ny,
                  "start": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                  "hours": seconds / 3600.0,
                  "output_interval_seconds": output_interval,
                  "seam": "whole" if whole else "restarted",
                  **({} if own is None else {"config": str(own.path)})},
        "call": _call_note(args),
        **({"begun_by": "3.1.3 or older"} if older else {}),
        "segments": [],
    }
    if args.dry_run:
        return review_chain(args, record, segments, grid=grid, restart=restart, ratio=ratio,
                            child_shape=(child_nx, child_ny), domain=domain, start=start, own=own,
                            own_sha256=own_sha256, one_ground=whole)
    finished, files, folders = [], [], []
    begun = False       # whether the disk of every segment still to run has been asked for
    if carry_on and out.exists() and any(out.iterdir()):
        old = _earlier_record(out)   # read again, now that nobody else writes it
        if old is None:
            raise MovingDownscaleRefusal(
                f"--carry-on: {out} holds files but no {MOVING_CHILD_RECORD}: no segment was finished there, or it is "
                "not a following child's folder.  Nothing was changed; run the call without --carry-on into a new "
                "--out")
        begun_at = _as_begun(old, segments, place)
        if again is not None:
            begun_at = _where_it_went(old, begun_at)
        finished = _finished_segments(out, old, record, begun_at)
        segments = [*begun_at[:len(finished)], *segments[len(finished):]]
        if len(finished) < len(segments):
            files, folders = _leftovers(
                out, len(finished), domain=domain + 1,
                until=segments[len(finished) - 1].end if finished else start - timedelta(seconds=1))
            _refuse_what_is_left(
                args, segments[len(finished):], grid=grid, restart=restart, ratio=ratio, child_shape=(child_nx, child_ny),
                domain=domain, start=start, freed=_given_back([*files, out / "report.json"], folders), own=own,
                own_sha256=own_sha256, one_ground=whole, older=older)
            begun = True
        # Up to 3.1.3 every segment derived its child again.  Here the file of the first is every one's, so a value this
        # version derives otherwise does not come in at a move.
        keeps_its_file = whole or older
        if finished and keeps_its_file and own is None:      # before anything is taken away; a finished folder may be gone
            from gpuwm.downscale import DERIVED_CHILD_CONFIG_NAME
            if not (out / DERIVED_CHILD_CONFIG_NAME).is_file():
                raise MovingDownscaleRefusal(
                    f"--carry-on: {out / DERIVED_CHILD_CONFIG_NAME} is missing, which holds this child's settings.  "
                    "Copy it back from the folder of any finished segment, or run the chain again into another --out")
            own = derived_child(out, ratio)
            own_sha256 = _verify_child_config_hash(own.path, None)
        if finished and keeps_its_file and len(finished) < len(segments):
            args.begun_with = _settings_it_began_with(_segment_restart(out, len(finished) - 1), own)
        # Everything that can refuse has.  The record goes first and a folder last, so that a stop in between leaves
        # a folder the next --carry-on takes away.
        # The folder may have been moved or copied since: its rows name the present place.
        record["segments"] = [
            {**row, "folder": str(out / SEGMENTS_DIR / f"s{index:02d}"),
             "window_frames": [
                 {**cut, "target": str(out / SEGMENTS_DIR / f"s{index:02d}-parent" / Path(cut["target"]).name)}
                 for cut in row.get("window_frames") or ()]}
            for index, row in enumerate(finished)]
        if len(finished) < len(segments):
            _write_record(out, record)
        # Written anew below, and never into a file another folder shares (a copy made of hard links).
        files += [out / "report.json"]
        if track_path is not None:
            files += [out / "target-track.csv", out / "target-fixes.json", out / f"storm-track.d{domain + 1:02d}.csv"]
        for path in files:
            path.unlink(missing_ok=True)
        for folder in folders:
            shutil.rmtree(folder)
    made = not out.exists()
    out.mkdir(parents=True, exist_ok=True)
    if target_record is not None:
        from gpuwm.setup_targets import write_track_csv
        write_track_csv(track_path, target_track)
        (out / "target-fixes.json").write_text(
            json.dumps(target_record, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"gpuwm downscale --follow {mode}: {len(segments)} segment(s) of "
          f"{every / 60:g} min, child {child_nx}x{child_ny} at ratio {ratio}, "
          f"following {basis}", flush=True)
    reach = [segment.index + 1 for segment in segments if deepest(segment) is not None]
    if reach:
        print(f"gpuwm downscale --follow: in {len(reach)} of {len(segments)} segment(s) the moving parent has no "
              f"room for the child inside its own ground (the first: {reach[0]}).  It reads some of the "
              f"{segments[reach[0] - 1].blend.rows} edge rows whose ground is blended; the parent's frames are put on "
              "one ground there first.  A larger parent or a shorter --follow-every gives the room", flush=True)
    if carry_on:
        print(f"gpuwm downscale --follow: {len(finished)} of {len(segments)} segment(s) are done already", flush=True)
    runs = []
    previous = None
    epoch = None
    parent_frames = {f.valid_time: f for f in footprints}
    collector = _Collector(out)
    from gpuwm.static.highres_fetch import HighresFetchRefusal, soil_areas
    ground = path_ground(segments, grid, ratio=ratio)
    from gpuwm.moving_window import STRIP_FILE, cut, strip as strip_ahead, used
    window_maps = 0
    for segment, row in zip(segments, record["segments"]):   # what --carry-on kept
        folder, kept = Path(row["folder"]), _segment_restart(out, segment.index)
        previous = {"segment": segment, "folder": str(folder), "result": "PASS",
                    "rc": products_missing.exit_code(products_missing.read(folder)),
                    "final_restart": None if kept is None else str(kept)}
        runs.append(previous)
        collector.sweep(folder)
        epoch = (row.get("warm_start") or {}).get("physics_epoch_seconds")
        window_maps += sum((row.get(key) or {}).get("maps", 0) for key in ("run_windows", "window_starts"))
    if runs:
        collector.frames.update(path.name for path in out.glob(f"wrfout_d{domain + 1:02d}_*")
                                if _FRAME_NAME.match(path.name))
    # Keep the checkpoint path as the default. This choice concerns only
    # the current process, never the identity of a saved forecast.
    turn = None
    if os.environ.get("GPUWM_FOLLOW_STILL", "").strip() == "1":
        from gpuwm.moving_resident import Turn
        turn = Turn()
    from gpuwm.moving_close import Closing, Seam, SegmentFilesError
    before = None       # the segment before while its files are written beside this one's start
    from gpuwm.whole_lines import whole_lines
    lines = whole_lines()
    lines.__enter__()   # the thread that writes them reports between this one's lines
    held.push(lines.__exit__)

    def finish_before():
        if before is not None:
            before.leave()

    held.callback(finish_before)    # whatever ends the chain: a finished segment is recorded
    if len(runs) < len(segments):
        from gpuwm.moving_compile import read_packs_ahead
        read_packs_ahead()
    already = len(runs)

    def places():
        return path_places(segments[already:], grid, ratio=ratio)

    for index in range(already, len(segments)):
        if again is not None and again.begins(segments, index):
            from gpuwm.setup_targets import write_track_csv
            write_track_csv(track_path, again.track)
        segment = segments[index]
        seg_started = time.perf_counter()
        name = f"s{segment.index:02d}"
        crop_dir = out / SEGMENTS_DIR / f"{name}-parent"
        following = segments[segment.index + 1] if segment.index + 1 < len(segments) else None
        rain = None     # what the next segment's new ground got, read while this one runs
        if following is not None and not (whole and (following.child_i, following.child_j)
                                          == (segment.child_i, segment.child_j)):
            rain = footprints[0].path, functools.partial(strip_accumulations, first=footprints[0], ratio=ratio)
        cropped = cut(crop_segment, segment, crop_dir, grid, following, one_ground=whole or None, rain=rain)
        evidence = window_physics_evidence(
            restart, crop_dir / "parent-physics.npz",
            nx=segment.window_nx, ny=segment.window_ny)
        warm = {}
        if previous is not None:
            shift = ((segment.child_i - previous["segment"].child_i) * ratio,
                     (segment.child_j - previous["segment"].child_j) * ratio)
            strip = None if whole and shift == (0, 0) else strip_ahead(crop_dir) or strip_accumulations(
                segment, footprints[0], ratio=ratio, target=crop_dir / STRIP_FILE)
            warm = {"warm_from": Path(previous["final_restart"]),
                    "warm_shift": f"{shift[0]},{shift[1]}",
                    "warm_strip": strip}
        if not begun:
            warm["chain_disk"] = _chain_disk(args, crop_dir, segment, segments[segment.index:])
            begun = True
        seg_out = out / SEGMENTS_DIR / name
        seg_args, centre = _segment_call(
            args, segment, {**cropped, "folder": crop_dir}, evidence, ratio=ratio, child_shape=(child_nx, child_ny),
            domain=domain, start=start, out=seg_out, own=own, own_sha256=own_sha256, epoch=epoch,
            whole=whole, **warm)
        line = (f"gpuwm downscale --follow: segment {segment.index + 1} of "
                f"{len(segments)}, {segment.start:%H:%M}-{segment.end:%H:%M}, "
                f"child at lattice ({segment.child_i}, {segment.child_j})"
                + ("" if previous is None else
                   f", moved {warm['warm_shift']} child cells"))
        if before is None:
            print(line, flush=True)
        else:
            # A reader takes this line to mean that the segment before is whole
            # (the storm runner deletes older restart files at it), so it is
            # said when that one's files stand in the record.
            before.next_line = line
        if turn is not None:
            turn.advance(segment, following, whole)
            seg_args._following_turn = turn
        if turn is not None and turn.state is not None:
            turn.prepare(warm["warm_from"])
        elif runs:          # the door prices this segment on the card's free memory
            card_release.free_between_runs()
            if index > already:
                from gpuwm.downscale_pricing import ran_here
                ran_here()
        # A resident follower hands over its live arrays instead (moving_resident).
        after = Closing() if whole and following is not None and turn is None else None
        seg_args._seam = Seam(before, after)
        stop, watcher = collector.watch(seg_out)
        try:
            with soil_areas(ground, places=places, begun=segment.index > already):
                rc = downscale_main(seg_args)
        except BaseException as error:
            finish_before()
            if isinstance(error, ValueError) and not seg_out.exists():
                # refused before it began: nothing of it stays
                _take_back(out, crop_dir, first=not runs, made=made)
            if before is not None and before.error is not None:
                # The chain ends with the segment before, as it did when that
                # one's files were finished first: nothing of this one stays.
                shutil.rmtree(seg_out, ignore_errors=True)
                shutil.rmtree(crop_dir, ignore_errors=True)
                if not isinstance(error, SegmentFilesError):
                    from gpuwm.offline_child_run import _why_it_ended
                    print(f"gpuwm downscale --follow: segment {segment.index + 1} of {len(segments)} had ended "
                          f"as well: {_why_it_ended(error)}", file=sys.stderr, flush=True)
                raise before.error from before.error.__cause__
            if runs and isinstance(error, HighresFetchRefusal):
                raise _ground_did_not_come(error, out, len(runs), len(segments)) from error
            raise
        finally:
            def unwatch(stop=stop, watcher=watcher):
                stop.set()
                watcher.join(timeout=10)

            if after is not None and after.taken:
                after.at_end(unwatch)       # its last frame is still to land
            else:
                unwatch()
            if seg_out.is_dir():
                collector.sweep(seg_out)
        if before is not None:
            before.settle()     # it was, before the first step
        before = None
        if previous is None:
            # The run folder's own child config: the first segment's, which
            # every segment shares but for its placement.
            for config in ([own.path] if own is not None else sorted(seg_out.glob("*.toml"))):
                shutil.copy2(config, out / config.name)
            if whole and own is None:
                own = derived_child(out, ratio)
                own_sha256 = _verify_child_config_hash(own.path, None)
        run = {"segment": segment, "folder": str(seg_out), "rc": rc,
               "final_restart": None, "result": None}

        def record_segment(segment=segment, name=name, seg_out=seg_out, seg_started=seg_started, cropped=cropped,
                           centre=centre, rc=rc, run=run, ahead=used()):
            """What the finished files of this segment say, into the chain's record."""
            from gpuwm.live_products import _on_whole_hour
            maps = 0
            report = json.loads((seg_out / "report.json").read_text("utf-8"))
            placed = report.get("placement") or {}
            expected = (segment.child_i - segment.window_i + 1,
                        segment.child_j - segment.window_j + 1)
            if (placed.get("i_parent_start"), placed.get("j_parent_start")) != expected:
                raise MovingDownscaleRefusal(
                    f"segment {segment.index} was placed at "
                    f"({placed.get('i_parent_start')}, {placed.get('j_parent_start')}) "
                    f"in its window, not the planned {expected}")
            run.update(final_restart=report.get("final_restart"), result=report.get("result"))
            record["segments"].append({
                **segment.to_json(),
                "folder": str(seg_out), "result": report.get("result"),
                "window_frames": cropped["frames"],
                "window_seconds": cropped["seconds"],
                "prepared_ahead": ahead,
                "window_workers": cropped["workers"],
                "geometry_disagreement": cropped["geometry_disagreement"],
                "window_centre_latlon": cropped["centre_latlon"],
                "child_centre_latlon": centre,
                "warm_start": report.get("warm_start"),
                "lateral_boundary_hydrometeors": report.get("lateral_boundary_hydrometeors"),
                "wall_seconds": time.perf_counter() - seg_started,
                "child_wall_seconds": report.get("wall_seconds"),
            })
            # The windows this segment's whole hours close, over the run's own
            # history (every segment's frames), now that its frames are in.
            closing = [out / name for name in sorted(collector.frames)
                       if _frame_domain(Path(name)) == domain + 1
                       and segment.start < _frame_time(Path(name)) <= segment.end
                       and _on_whole_hour(out / name)]
            products = _segment_render_products(seg_out)
            windows = draw_run_windows(out, closing, products)
            maps += windows["maps"]
            record["segments"][-1]["run_windows"] = windows
            # The run-total windows among them that start before the grid
            # reached part of their ground, drawn again from a start on this
            # segment's place (the parent's values where the grid was not).
            moved = draw_window_starts(
                out, closing, products, segments=segments[:segment.index + 1],
                parent_frames=parent_frames, parent_first=footprints[0],
                ratio=ratio, nx=child_nx, ny=child_ny,
                scratch=out / SEGMENTS_DIR / f"{name}-{WINDOW_STARTS_DIR}",
                ring=_child_spec_zone(out))
            maps += moved["maps"]
            record["segments"][-1]["window_starts"] = moved
            _write_record(out, record)
            return maps

        runs.append(run)
        if after is not None and after.taken:
            # Its files are being finished; the next segment starts beside
            # them and records this one before its own first step.
            before = after

            def settled(record_segment=record_segment, seg_out=seg_out, closing=after):
                nonlocal window_maps
                collector.sweep(seg_out)
                window_maps += record_segment()
                closing.say_next()

            after.record = settled
            run.update(final_restart=str(after.checkpoint), result=after.report["result"])
            report = after.report
        else:
            window_maps += record_segment()
            report = json.loads((seg_out / "report.json").read_text("utf-8"))
        if whole and previous is not None:
            epoch = (report.get("warm_start") or {}).get("physics_epoch_seconds")
        if rc not in (0, MAPS_NOT_DRAWN_EXIT) or report.get("result") != "PASS":
            break  # a segment whose maps are missing still hands its state on
        previous = run
    if before is not None:
        # The chain ends early, on a segment that failed its own check.
        before.leave()
        if before.error is not None:
            raise before.error
        before = None
    last = runs[-1].get("final_restart") if runs else None
    if last:
        _link(Path(last), out / Path(last).name)
    if track_path is not None:
        # The storm this child followed, over its own window, under the
        # child's own domain number: a further step inside this moving child
        # follows the same storm (find_storm_track looks beside the frames).
        _write_track_window(track_path, out / f"storm-track.d{domain + 1:02d}.csv",
                            start=start, end=start + timedelta(seconds=seconds))
    assembled = {"frames": len(collector.frames), "maps": len(collector.maps),
                 "run_window_maps": window_maps}
    passed = (len(runs) == len(segments)
              and all(r["result"] == "PASS" for r in runs))
    record["frames"] = _child_frame_footprints(
        sorted(p for p in out.glob("wrfout_d*")
               if _FRAME_NAME.match(p.name)))
    record["assembled"] = assembled
    record["result"] = "PASS" if passed else "FAIL"
    record["wall_seconds"] = time.perf_counter() - started
    _write_record(out, record)
    (out / "report.json").write_text(json.dumps({
        "result": record["result"], "pipeline": "gpuwm-moving-downscale",
        "lateral_boundary_hydrometeors": _moving_edge_record(record["segments"]),
        "segments": len(runs), "planned_segments": len(segments),
        "frames": assembled["frames"], "maps": assembled["maps"],
        "final_restart": runs[-1].get("final_restart") if runs else None,
        "wall_seconds": record["wall_seconds"],
        "record": MOVING_CHILD_RECORD}, indent=2) + "\n", encoding="utf-8")
    print(f"gpuwm downscale --follow: {record['result']}, {len(runs)} of "
          f"{len(segments)} segments, {assembled['frames']} frames, "
          f"{assembled['maps']} maps, {record['wall_seconds']:.0f} s", flush=True)
    if passed and any(r["rc"] == MAPS_NOT_DRAWN_EXIT for r in runs):
        return MAPS_NOT_DRAWN_EXIT
    return 0 if passed else 1


__all__ = ["CROP_MARGIN_PARENT_CELLS", "DEFAULT_FOLLOW_EVERY_SECONDS",
           "DIFFERENCED_WINDOWS", "FOLLOW_MODES", "MOVING_CHILD_RECORD",
           "MOVING_CHILD_SCHEMA", "MovingDownscaleRefusal",
           "WINDOW_START_ACCUMULATORS", "child_targets", "crop_frame",
           "draw_window_starts", "frame_footprints", "moving_downscale_main",
           "parent_accumulations_since", "plan_segments", "reseeded_after",
           "strip_accumulations", "window_physics_evidence",
           "window_start_values", "write_window_start"]

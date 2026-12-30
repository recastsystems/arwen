"""The ground a two-way nest gives its parent, where a child is made from that parent's files.

With feedback a parent takes the terrain of its nest and the base state on it.
When the nest moves, is born or ends, the parent's HGT changes where the nest
came to stand, and the parent itself has not moved.

THE BREAKAGE THIS ENDS: ``gpuwm downscale`` took such frames for a parent that
moved, or for the frames of two runs, and refused both the child that stands
still ("parent history geometry/static state changes between frames") and the
one that follows ("disagree on HGT by 38.0839 over the same ground ...: they
are not frames of one run"), also where the child lay away from the nest.

* The frames are one run's when the coordinates are the same and the ground
  differs only where a nest of this parent stood (:func:`ask_one_run`).  Where
  it stood is read off the nests' own files beside the parent's and off the
  run's list of moves.  Without either, the parent's file must say that it ran
  with feedback, and the change must keep clear of the parent's edge, where no
  nest stands.
* The child stands on the ground of its first parent frame.  The columns of a
  later frame that stand on another ground are put on that one as they are read
  (:class:`FirstGround`), the way :class:`gpuwm.moving_ground.SharedGround` does
  it for a parent's blended edge: the air keeps its height, and the mass between
  the two grounds is added or taken off at the foot of the column.  Taken as
  they are, 100 m of ground would reach the child's edge as some 12 hPa.
* Columns whose ground did not change are the file's, word for word.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np

#: A stretch of a child that follows always ran where a nest changed the ground under it by no more than the tolerance of
#: the heights (25 m): it has the height of its first parent frame and takes the later frames' air as it is, up to 3 hPa
#: beside that height.  "as-it-is" keeps those runs word for word; "one-ground" puts that air on the height too, as is
#: done, whatever stands here, wherever such a parent was refused before.
SMALL_CHANGE_UNDER_A_FOLLOWING_CHILD = "as-it-is"

#: Parent cells round the places of the files in which a changed ground still counts as the nest's: a nest moves
#: between two frames as well.
ROOM = 10

#: Rows from the parent's edge a changed ground keeps clear of when no file says where the nest stood.
CLEAR_OF_THE_EDGE = 10


class NotOneRun(ValueError):
    """The ground of these frames differs and no nest explains it.

    ``of_a_nest``: their files speak of a two-way nest, which is not the reason either.
    """

    def __init__(self, text, *, of_a_nest=True):
        super().__init__(text)
        self.of_a_nest = of_a_nest


def _header(path):
    from gpuwm.io import ncdata

    with ncdata.Dataset(path) as dataset:
        held = {name: dataset.getncattr(name) for name in dataset.ncattrs() if name in (
            "GRID_ID", "PARENT_ID", "I_PARENT_START", "J_PARENT_START", "PARENT_GRID_RATIO", "GPUWM_FEEDBACK")}
        held["shape"] = tuple(len(dataset.dimensions[name]) for name in ("south_north", "west_east"))
    return held


def _feeds_back(header) -> bool | None:
    """Whether the run of this file fed its nests back; ``None`` where the file does not say."""
    said = header.get("GPUWM_FEEDBACK")
    return None if said is None else str(said).strip().lower() == "experimental"


def _moves(folder, grid_id):
    """``(i, j)`` of a nest in its parent, 1-based, at every move the run wrote down."""
    for name in ("relocation_receipts.json", f"relocation_receipts.d{grid_id:02d}.json"):
        try:
            entries = json.loads((folder / name).read_text(encoding="utf-8"))
            entries = entries["receipts"] if isinstance(entries, dict) else entries
            for entry in entries:
                for key in ("placement_from", "placement_to"):
                    place = entry.get(key)
                    if isinstance(place, dict) and int(place["grid_id"]) == grid_id:
                        yield int(place["i_parent_start"]), int(place["j_parent_start"])
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue


def nest_places(frames) -> dict[int, tuple[int, int, int, int]]:
    """Where each nest of this parent stood, ``(i0, j0, i1, j1)`` round all its places, in the parent's lattice.

    ``frames`` are :class:`gpuwm.moving_downscale.Footprint` rows of one parent.
    """
    from gpuwm.moving_downscale import _FRAME_NAME

    own = None
    stands_still = len({(frame.origin_i, frame.origin_j) for frame in frames}) == 1
    boxes = {}

    def stood(grid_id, i, j, ni, nj):
        i0, j0, i1, j1 = boxes.get(grid_id, (i, j, i + ni, j + nj))
        boxes[grid_id] = min(i0, i), min(j0, j), max(i1, i + ni), max(j1, j + nj)

    for frame in frames:
        named = _FRAME_NAME.search(frame.path.name)
        if named is None:
            continue
        for other in sorted(frame.path.parent.glob(f"wrfout_d??_{named['t']}")):
            if other.name == frame.path.name:
                continue
            if own is None:
                own = int(_header(frames[0].path).get("GRID_ID", 0))
            try:
                nest = _header(other)
                if int(nest["PARENT_ID"]) != own or int(nest["GRID_ID"]) == own:
                    continue
                ratio = int(nest["PARENT_GRID_RATIO"])
                nj, ni = (-(-cells // ratio) for cells in nest["shape"])
                corner = int(nest["I_PARENT_START"]) - 1, int(nest["J_PARENT_START"]) - 1
            except (OSError, KeyError, ValueError):
                continue
            stood(int(nest["GRID_ID"]), frame.origin_i + corner[0], frame.origin_j + corner[1], ni, nj)
            if stands_still:
                # The list of moves counts in the parent's cells of its time.
                for i, j in _moves(frame.path.parent, int(nest["GRID_ID"])):
                    stood(int(nest["GRID_ID"]), frame.origin_i + i - 1, frame.origin_j + j - 1, ni, nj)
    return boxes


def ask_one_run(frames, changed, *, i0: int, j0: int, largest: float) -> dict:
    """Refuse frames whose ground differs where no nest of this parent stood; what explains the change otherwise.

    ``changed`` is true where the ground differs, over the lattice cells from ``(j0, i0)``.
    """
    feeds_back = [_feeds_back(_header(frame.path)) for frame in frames]
    cells = int(changed.sum())
    what = (f"the parent's ground (HGT) differs in {cells} cell{'s' if cells != 1 else ''}, by up to {largest:g} m, "
            f"between {frames[0].path.name} and the frames after it")
    if False in feeds_back:
        silent = frames[feeds_back.index(False)].path.name
        raise NotOneRun(f"{what}, and {silent} is of a run without feedback, whose ground cannot change: they are not "
                        "frames of one run", of_a_nest=False)
    j, i = np.nonzero(changed)
    j, i = j + j0, i + i0
    boxes = nest_places(frames)
    if boxes:
        outside = np.ones(cells, dtype=bool)
        for west, south, east, north in boxes.values():
            outside &= ~((i >= west - ROOM) & (i < east + ROOM) & (j >= south - ROOM) & (j < north + ROOM))
        if outside.any():
            k = int(np.argmax(outside))
            nests = ", ".join(f"d{grid_id:02d} in i {west + 1}-{east} and j {south + 1}-{north}"
                              for grid_id, (west, south, east, north) in sorted(boxes.items()))
            raise NotOneRun(f"{what}, {int(outside.sum())} of them where no nest of this parent stood (the first at "
                            f"i {i[k] + 1}, j {j[k] + 1}; {nests}): they are not frames of one run")
        return {"nests": {f"d{grid_id:02d}": list(box) for grid_id, box in sorted(boxes.items())}}
    inside = (i >= max(f.origin_i for f in frames) + CLEAR_OF_THE_EDGE) & (
        i < min(f.origin_i + f.nx for f in frames) - CLEAR_OF_THE_EDGE) & (
        j >= max(f.origin_j for f in frames) + CLEAR_OF_THE_EDGE) & (
        j < min(f.origin_j + f.ny for f in frames) - CLEAR_OF_THE_EDGE)
    if None in feeds_back or not inside.all():
        raise NotOneRun(f"{what}.  No wrfout file of a nest of this parent lies beside them in {frames[0].path.parent} that "
                        "would explain it: they are not frames of one run, or a two-way nest moved and its files of the same "
                        "times lie elsewhere", of_a_nest=None not in feeds_back)
    return {"nests": {}}


def _moves_with_the_ground(name, dimensions) -> bool:
    from gpuwm.moving_ground import _COLUMN, _WITH_HEIGHT

    return name in (*_COLUMN, *_WITH_HEIGHT, "HGT", "PSFC", "XLAND", "LANDMASK") or bool(
        {"bottom_top", "bottom_top_stag"} & set(dimensions[:-2]))


def changed_ground(frames, *, rows: int = 0, more_than: float = 0.0):
    """``(changed, i0, j0, largest)``: where the ground of a later frame differs from the first one's, on the lattice.

    Compared where both frames lie ``rows`` or more from their edge: the rows before are blended into another ground.
    """
    from gpuwm.moving_downscale import read_window_fields
    from gpuwm.moving_ground import rows_from_edge

    first = frames[0]
    changed, largest = np.zeros((first.ny, first.nx), dtype=bool), 0.0
    heights = read_window_fields(first.path, ("HGT",), i0=0, j0=0, ni=first.nx, nj=first.ny)["HGT"].reshape(first.ny, -1)
    for frame in frames[1:]:
        i, j = max(first.origin_i, frame.origin_i), max(first.origin_j, frame.origin_j)
        ni = min(first.origin_i + first.nx, frame.origin_i + frame.nx) - i
        nj = min(first.origin_j + first.ny, frame.origin_j + frame.ny) - j
        if ni < 1 or nj < 1:
            continue
        there = read_window_fields(frame.path, ("HGT",), i0=i - frame.origin_i, j0=j - frame.origin_j, ni=ni, nj=nj)
        here = np.s_[j - first.origin_j:j - first.origin_j + nj, i - first.origin_i:i - first.origin_i + ni]
        apart = np.abs(there["HGT"].reshape(nj, ni) - heights[here])
        for side in (first, frame):
            apart[rows_from_edge(side, i0=i, j0=j, ni=ni, nj=nj) < rows] = 0.0
        changed[here] |= apart > more_than
        largest = max(largest, float(apart.max()))
    return changed, first.origin_i, first.origin_j, largest


class FirstGround:
    """The later frames, ``(path, valid time)``, of a parent that stands still, on the ground of its first one."""

    def __init__(self, frames, *, hypsometric_opt: int = 2):
        from gpuwm.moving_downscale import Footprint

        shape = _header(frames[0][0])["shape"]
        self.frames = [Footprint(path=Path(path), valid_time=when, origin_i=0, origin_j=0, nx=shape[1], ny=shape[0])
                       for path, when in frames]
        self.hypsometric_opt = int(hypsometric_opt)
        ground = [self._ground(frame) for frame in self.frames]
        apart = [np.abs(height - ground[0]) for height in ground]
        changed = np.logical_or.reduce([difference > 0.0 for difference in apart])
        self.largest = max(float(difference.max()) for difference in apart)
        self.cells = int(changed.sum())
        self.explained = ask_one_run(self.frames, changed, i0=0, j0=0, largest=self.largest)
        self._changed = {frame.path: difference > 0.0 for frame, difference in zip(self.frames, apart)}
        self._height = ground[0]
        self._stood, self._lock = {}, threading.Lock()

    @staticmethod
    def _ground(frame):
        from gpuwm.moving_downscale import read_window_fields

        height = read_window_fields(frame.path, ("HGT",), i0=0, j0=0, ni=frame.nx, nj=frame.ny)["HGT"]
        return np.asarray(height, dtype=np.float64).reshape(frame.ny, frame.nx)

    def receipt(self) -> dict:
        return {"ground_of": self.frames[0].path.name, "cells": self.cells, "largest_change_m": self.largest,
                "frames": [frame.path.name for frame in self.frames if self._changed[frame.path].any()], **self.explained}

    def _columns(self, path, window):
        """``(first row, first column, fields)`` of the changed columns of a frame under ``window``, or ``None``."""
        with self._lock:
            key = path, window
            if key not in self._stood:
                while len(self._stood) > 1:     # one frame is used while the next is read
                    self._stood.pop(next(iter(self._stood)))
                self._stood[key] = self._stand(path, window)
            return self._stood[key]

    def _stand(self, path, window):
        from gpuwm.moving_downscale import Segment, cut_values
        from gpuwm.moving_ground import SharedGround
        from gpuwm.offline_child import open_parent_history

        frame = next(frame for frame in self.frames if frame.path == path)
        changed = np.zeros((frame.ny, frame.nx), dtype=bool)
        cut = tuple(slice(first, first + cells) for first, cells in window)
        changed[cut] = self._changed[path][cut]
        if not changed.any():
            return None
        j, i = np.nonzero(changed)
        # One column more on each side, so that a face beside a changed column has both its masses.
        j0, i0 = max(0, int(j.min()) - 1), max(0, int(i.min()) - 1)
        nj, ni = min(frame.ny, int(j.max()) + 2) - j0, min(frame.nx, int(i.max()) + 2) - i0
        first = self.frames[0]
        box = Segment(index=0, start=first.valid_time, end=frame.valid_time, frames=(first, frame), child_i=i0, child_j=j0,
                      span_i=ni, span_j=nj, window_i=i0, window_j=j0, window_nx=ni, window_ny=nj, clamped=False,
                      target=(0.0, 0.0), hypsometric_opt=self.hypsometric_opt)
        here = np.s_[j0:j0 + nj, i0:i0 + ni]
        ground = SharedGround(box, self._height[here], nested=np.stack([np.zeros((nj, ni), dtype=bool), changed[here]]))
        with open_parent_history(path) as dataset:
            values = cut_values(dataset, i0=i0, j0=j0, nx=ni, ny=nj, wanted=_moves_with_the_ground)
            ground.stand(frame, dataset, values)
        values["HGT"] = np.asarray(self._height[here], dtype=np.float32)[None]
        return j0, i0, values

    def put(self, path, name, value, dimensions, window):
        """``value``, a field of the frame at ``path``, with its changed columns on the first frame's ground.

        ``window`` is ``((first row, rows), (first column, columns))`` of the parent the caller's field with levels
        covers; a horizontal field may cover the whole parent all the same.
        """
        from gpuwm.moving_ground import _STAGGER

        plane = tuple(dimensions[-2:])
        if plane not in _STAGGER or path == self.frames[0].path:
            return value
        stood = self._columns(path, window)
        if stood is None or name not in stood[2]:
            return value
        j0, i0, values = stood
        new = np.asarray(values[name][0])
        rows, cells = (count + (face == _STAGGER[plane]) for count, face in
                       ((self.frames[0].ny, 0), (self.frames[0].nx, 1)))
        corner = (0, 0) if value.shape[-2:] == (rows, cells) else (window[0][0], window[1][0])
        j, i = j0 - corner[0], i0 - corner[1]
        out = np.array(value)
        target = out[..., max(0, j):j + new.shape[-2], max(0, i):i + new.shape[-1]]
        source = new[..., max(0, -j):, max(0, -i):]
        target[...] = source[..., :target.shape[-2], :target.shape[-1]]
        return out


#: The frames of this process that stand on the ground of another: ``{path: FirstGround}``.
_ON_ANOTHER: dict[Path, FirstGround] = {}


def serve(paths, ground: FirstGround | None) -> None:
    """Read these frames on ``ground`` from here on; ``None``: as they are."""
    for path in paths:
        path = Path(path).resolve()
        if ground is None:
            _ON_ANOTHER.pop(path, None)
        else:
            _ON_ANOTHER[path] = ground


def on_first_ground(dataset, name, value):
    """A field just read off a parent's file, its columns on the ground the child stands on."""
    if not _ON_ANOTHER:
        return value
    path = Path(dataset.filepath()).resolve()
    ground = _ON_ANOTHER.get(path)
    if ground is None:
        return value
    whole = (0, ground.frames[0].ny), (0, ground.frames[0].nx)
    window = getattr(dataset, "columns", None)
    return ground.put(path, name, value, dataset.variables[name].dimensions, whole if window is None else window)


__all__ = ["CLEAR_OF_THE_EDGE", "FirstGround", "NotOneRun", "ROOM", "SMALL_CHANGE_UNDER_A_FOLLOWING_CHILD", "ask_one_run", "nest_places", "on_first_ground",
           "serve"]

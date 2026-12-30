"""The edge rows of a moving parent, where the ground is not its own.

A nest's outer ``spec_bdy_width`` rows carry its parent's coarse terrain, and
over the next ``blend_width`` rows that terrain goes over into the nest's own
(WRF's ``blend_terrain``, :func:`gpuwm.core.nest_interp.blend_terrain`).  A
nest that moves lays those rows on other ground: what was an edge row in one
frame lies deeper in the next and has its own terrain there.  So two frames of
one run give one place two heights, and an air column over it stands on
another ground in each.

THE BREAKAGE THIS ENDS: a child that followed a storm towards the edge of its
parent stopped before its first step over hills ("disagree on HGT by 29.48 over
the same ground").  The window ``gpuwm downscale --follow`` cuts has a margin of
six cells round the child, and that margin reached into the blended rows.  The
child itself reads two cells beyond its edge (:data:`CHILD_READS`), and those
stood on the parent's own ground in every frame: the check compared ground
nobody reads.

* Heights are compared where both frames hold the parent's own ground
  (:func:`edge_rows`); a child keeps the place it always had.
* A parent whose terrain is blended over more rows than WRF's five
  (``blend_width``) reaches the cells the child does read.  How many rows they
  are is the parent's own setting, and the frames themselves say whether there
  are any (:func:`blended_rows`): a parent on its own parent's terrain has
  none.  The child is kept clear of them in every frame of its stretch
  (:func:`gpuwm.moving_downscale.plan_segments`).
* Where such a parent is too small for that, or moves too far within one
  stretch, the child reads as few of them as it can, and there every cell takes
  the ground of the frame it lies deepest in (:func:`deepest`).  The other frames'
  columns are put on that ground (:class:`SharedGround`) with the air at the
  height it has in its own frame: the mass between the two grounds is added or
  taken off at the foot of the column, and everything above stays where it is.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

#: How far apart (m) two frames may put ground that is the parent's own and
#: still mean the same: the windows of a chain that starts again at every move
#: lie up to half a metre apart, on a slope some 0.1 m of height.
SAME_GROUND_M = 1.0

#: Parent cells beyond its own edge that a child reads: the two donors of the
#: interpolation (gpuwm.core.nest_interp.register_nest; land and water fields
#: take the four cells around a column).
CHILD_READS = 2

#: The water that weighs on the air below it.
_WATER = ("QVAPOR", "QCLOUD", "QRAIN", "QICE", "QSNOW", "QGRAUP", "QHAIL", "QICE2")

#: What a column is read from; a frame without one of them is refused by the door that reads the cut.
_COLUMN = ("MU", "MUB", "PH", "PHB", "P", "PB", "T", "QVAPOR", "ZNW", "P_TOP")

#: What real.exe's ``adjust_soil_temp_new`` moves with the height of the
#: ground, and the 2 m values a child starts from.
_WITH_HEIGHT = ("TSK", "TSLB", "TMN", "SOILT1", "T2", "TH2")

_MASS = ("south_north", "west_east")
_STAGGER = {_MASS: None, ("south_north", "west_east_stag"): 1, ("south_north_stag", "west_east"): 0}


@dataclass(frozen=True)
class Blend:
    """The edge rows of a moving parent that do not carry its own ground."""

    rows: int


def rows_from_edge(frame, *, i0: int, j0: int, ni: int, nj: int) -> np.ndarray:
    """How many rows the cells of a lattice window lie from the nearest edge of ``frame``: 0 on its outer row."""
    i = np.arange(i0, i0 + ni) - frame.origin_i
    j = np.arange(j0, j0 + nj) - frame.origin_j
    return np.minimum(np.minimum(j, frame.ny - 1 - j)[:, None], np.minimum(i, frame.nx - 1 - i)[None, :])


def _change_by_row(before, after, nests=()) -> np.ndarray | None:
    """The greatest change of HGT over one move, by rows from the nearer edge of the two frames.

    ``nests`` are the boxes of the parent's own two-way nests (:func:`gpuwm.nest_ground.nest_places`): the ground
    under them changes with them and says nothing about the parent's edge.
    """
    from gpuwm.moving_downscale import read_window_fields

    i0, j0 = max(before.origin_i, after.origin_i), max(before.origin_j, after.origin_j)
    ni = min(before.origin_i + before.nx, after.origin_i + after.nx) - i0
    nj = min(before.origin_j + before.ny, after.origin_j + after.ny) - j0
    if ni < 1 or nj < 1:
        return None
    ground, rows = [], []
    for frame in (before, after):
        ground.append(read_window_fields(frame.path, ("HGT",), i0=i0 - frame.origin_i, j0=j0 - frame.origin_j,
                                         ni=ni, nj=nj).get("HGT"))
        rows.append(rows_from_edge(frame, i0=i0, j0=j0, ni=ni, nj=nj))
    if ground[0] is None or ground[1] is None:
        return None
    change = np.zeros(min(before.nx, before.ny) // 2 + 1)
    apart = np.abs(ground[1] - ground[0]).reshape(rows[0].shape)
    for west, south, east, north in nests:
        apart[max(0, south - j0):max(0, north - j0), max(0, west - i0):max(0, east - i0)] = 0.0
    np.maximum.at(change, np.minimum(*rows).ravel(), apart.ravel())
    return change


def blended_rows(footprints, configured: int, *, beside_nests: bool = True) -> int:
    """How many rows from its edge the ground of a moving parent is not its own.

    ``configured`` is ``spec_bdy_width + blend_width`` of the parent.  The
    frames on both sides of every move are compared over the ground both
    cover: 0 when the edge rows change no more than the ground far inside
    does (a parent on its own parent's terrain, or on the sea), more than
    ``configured`` when the rows behind them change as well (a checkpoint
    that does not say its ``blend_width``).  Ground the parent's own two-way
    nests changed is left out, unless ``beside_nests`` is false.
    """
    moves = [(a, b) for a, b in zip(footprints, footprints[1:])
             if (a.origin_i, a.origin_j) != (b.origin_i, b.origin_j)]
    if not moves:
        return 0
    from gpuwm.moving_downscale import _workers
    from gpuwm.nest_ground import nest_places

    with ThreadPoolExecutor(max_workers=_workers(len(moves))) as pool:
        changes = [change for change in pool.map(
            lambda pair: _change_by_row(*pair, nest_places(pair).values() if beside_nests else ()), moves)
            if change is not None]
    if not changes:
        return configured
    change = np.maximum.reduce(changes)
    inside = max(configured, len(change) // 2)
    rounding = float(change[inside:].max(initial=0.0))
    if float(change[:inside].max()) <= rounding:
        return 0
    rows = configured
    while rows < inside and change[rows] > rounding + SAME_GROUND_M:
        rows += 1
    return rows


def edge_rows(segment):
    """How many rows every cell of the window lies from the edge of each frame, the blended ones at most.

    ``None`` for a parent without such rows.
    """
    if segment.blend is None:
        return None
    return np.stack([np.minimum(rows_from_edge(
        frame, i0=segment.window_i, j0=segment.window_j, ni=segment.window_nx, nj=segment.window_ny),
        segment.blend.rows) for frame in segment.frames])


def deepest(segment):
    """``(which frame every cell of the window lies deepest in, its rows from the edge in every frame)``.

    Rows beyond the blended ones count alike and the first frame wins a tie,
    so ground that is the parent's own throughout is the first frame's.
    ``None`` when the child reads no blended row of any frame.
    """
    rows = edge_rows(segment)
    if rows is None:
        return None
    i, j = (max(0, at - CHILD_READS - window) for at, window in (
        (segment.child_i, segment.window_i), (segment.child_j, segment.window_j)))
    read = rows[:, j:segment.window_ny - j, i:segment.window_nx - i]
    return None if read.min() >= segment.blend.rows else (rows.argmax(axis=0), rows)


class SharedGround:
    """One ground, and one base state, for the frames of a window whose child reads blended rows.

    ``nested`` is true, for every frame, where a two-way nest inside the parent gave it another ground than
    ``height`` (:mod:`gpuwm.nest_ground`).  Those columns stand on the first frame's.
    """

    def __init__(self, segment, height, *, nested=None):
        from gpuwm.moving_downscale import read_window_fields

        shape = segment.window_ny, segment.window_nx
        self.height = np.asarray(height, dtype=np.float64).reshape(shape)
        self.hypsometric_opt = segment.hypsometric_opt
        self.order = {frame.path: k for k, frame in enumerate(segment.frames)}
        lies = deepest(segment)
        donor, self.other = np.zeros(shape, dtype=int), np.zeros((len(segment.frames), *shape), dtype=bool)
        if lies is not None:
            donor, self.other = lies[0], lies[1] < segment.blend.rows
        if nested is not None:
            self.other = self.other | nested
        edge = self.other.any(axis=0)
        self.base = {}
        for k in np.unique(donor[edge]):
            frame = segment.frames[int(k)]
            read = read_window_fields(
                frame.path, ("MUB", "PB", "PHB"), i0=segment.window_i - frame.origin_i,
                j0=segment.window_j - frame.origin_j, ni=segment.window_nx, nj=segment.window_ny)
            theirs = edge & (donor == k)
            for name, value in read.items():
                value = np.asarray(value).reshape((-1, *shape))
                self.base.setdefault(name, np.full(value.shape, np.nan))[:, theirs] = value[:, theirs]

    def stand(self, frame, dataset, values) -> dict:
        """Put the columns of ``frame`` that stand on another ground on this one; ``values`` is changed."""
        before = np.asarray(values["HGT"][0], dtype=np.float64)
        rise = self.height - before
        cells = self.other[self.order[frame.path]] & (rise != 0.0)
        if not cells.any() or not all(name in values for name in _COLUMN):
            return {"columns": 0}
        dims = {name: tuple(variable.dimensions[1:]) for name, variable in dataset.variables.items()
                if name in values and tuple(variable.dimensions[-2:]) in _STAGGER}
        _air(values, dims, cells, self.base, znw=values["ZNW"], p_top=values["P_TOP"],
             hybrid_opt=int(getattr(dataset, "HYBRID_OPT", 2)), etac=float(getattr(dataset, "ETAC", 0.2)),
             hypsometric_opt=self.hypsometric_opt)
        _ground(values, cells, before, self.height)
        return {"columns": int(cells.sum()), "largest_rise_m": float(rise[cells].max()),
                "largest_drop_m": float(-rise[cells].min())}


def _at(mass, nodes, field):
    """``field``, whose levels lie at ``nodes``, at the levels ``mass``; an end's value beyond it.

    Both are the dry mass above a level, so they fall with height.
    """
    foot = np.clip((nodes[None] >= mass[:, None]).sum(axis=1) - 1, 0, len(nodes) - 2)
    low, high = (np.take_along_axis(nodes, foot + k, axis=0) for k in (0, 1))
    weight = np.clip((low - mass) / (low - high), 0.0, 1.0)
    return ((1.0 - weight) * np.take_along_axis(field, foot, axis=0)
            + weight * np.take_along_axis(field, foot + 1, axis=0))


def _air(values, dims, cells, base, *, znw, p_top, hybrid_opt, etac, hypsometric_opt) -> None:
    """The air of the columns ``cells`` on the ground of ``base``, every parcel at the height it had.

    The dry mass over the new ground is the column's own where the new ground
    cuts it, and its lowest layer carried on where the new ground lies below.
    Every level field is read at the mass its new level has above it.  The
    pressure keeps what it holds beyond the weight of the air and its water,
    and the geopotential is built up from the new ground for that pressure
    with the engine's own hydrostatic layers, so the state the child reads is
    in the balance the parent's was.
    """
    from gpuwm.core import constants as c
    from gpuwm.core.grid import finalize_vertical_coord, make_vertical_coord
    from gpuwm.ingest import host_arrays

    znw = np.asarray(znw, dtype=np.float64).reshape(-1)
    top = float(np.asarray(p_top).reshape(-1)[0])
    coord = make_vertical_coord(znw.size - 1, hybrid_opt=hybrid_opt, etac=etac, eta_levels=znw)
    finalize_vertical_coord(coord, top)
    c3f, c4f = (np.asarray(value, dtype=np.float64)[:, None] for value in (coord.c3f, coord.c4f))

    def columns(name):
        value = np.asarray(values[name][0], dtype=np.float64)
        return value[..., cells]

    # The dry mass over the new ground, on the column's own geopotential.  Between two
    # interfaces that is linear in the logarithm of the pressure.
    was = np.asarray(values["MUB"][0], dtype=np.float64) + np.asarray(values["MU"][0], dtype=np.float64)
    phi = columns("PHB") + columns("PH")
    pressure = np.log(c3f * was[cells] + c4f + top)
    ground = base["PHB"][0][cells]
    layer = np.clip((phi <= ground).sum(axis=0) - 1, 0, len(phi) - 2)[None]
    lower, upper = (np.take_along_axis(phi, layer + k, axis=0)[0] for k in (0, 1))
    at_low, at_high = (np.take_along_axis(pressure, layer + k, axis=0)[0] for k in (0, 1))
    now = was.copy()
    now[cells] = np.exp(at_low + (at_high - at_low) * (ground - lower) / (upper - lower)) - top

    ladders = {}
    for axis in (None, 1, 0):
        old, new = (was, now) if axis is None else (host_arrays.face_mass(was, axis), host_arrays.face_mass(now, axis))
        moved = old != new
        edges = [c3f * plane[moved] + c4f for plane in (old, new)]
        ladders[axis] = moved, edges, [0.5 * (edge[:-1] + edge[1:]) for edge in edges]

    water = [columns(name) for name in _WATER if name in values]
    water_before = sum(water)
    weight_before, foot_before = _weight(ladders[None][1][0], water_before, top)
    # Pressures are read by what they hold beyond that weight.
    beyond = {name: columns(name) + base_state - weight_before for name, base_state in
              (("P", columns("PB")), ("P_HYD", 0.0)) if name in values}
    for name, where in dims.items():
        if name in ("P", "PB", "PH", "PHB", "P_HYD") or where[:-2] not in (("bottom_top",), ("bottom_top_stag",)):
            continue
        moved, edges, centres = ladders[_STAGGER[where[1:]]]
        old, new = edges if where[0] == "bottom_top_stag" else centres
        value = np.array(values[name])
        value[0][:, moved] = _at(new, old, np.asarray(value[0], dtype=np.float64)[:, moved])
        values[name] = value

    old, new = ladders[None][2]
    weight, foot = _weight(ladders[None][1][1], sum(columns(name) for name in _WATER if name in values), top)
    pressures = {name: weight + _at(new, old, value) for name, value in beyond.items()}
    total = pressures.pop("P")
    volume = (c.RD / c.P0) * (columns("T") + c.T0) * (1.0 + c.RVOVRD * columns("QVAPOR")) * (
        total / c.P0) ** (-c.CV / c.CP)
    phb = base["PHB"][:, cells]
    split = host_arrays.geopotential_split(
        phb[:, None], coord, now[cells][None], volume[:, None], top, hypsometric_opt)
    for name, column in (("PHB", phb), ("PB", base["PB"][:, cells]), ("MUB", base["MUB"][0][cells]),
                         ("MU", now[cells] - base["MUB"][0][cells]), ("PH", split[:, 0]),
                         ("P", total - base["PB"][:, cells]), *pressures.items()):
        value = np.array(values[name])
        value[0][..., cells] = column
        values[name] = value
    if "PSFC" in values:
        value = np.array(values["PSFC"])
        value[0][cells] += foot - foot_before
        values["PSFC"] = value


def _weight(edges, water, top):
    """The weight of air and water at the layers' centres, and at the foot of the column (Pa)."""
    layers = (edges[:-1] - edges[1:]) * (1.0 + water)
    foot = top + np.cumsum(layers[::-1], axis=0)[::-1]
    return foot - 0.5 * layers, foot[0]


def _ground(values, cells, before, after) -> None:
    """The temperatures of the land at its new height, by the engine's own law for a change of terrain."""
    from gpuwm.ingest.soil import _soil_temperature_elevation_delta

    if "XLAND" in values:
        land = np.asarray(values["XLAND"][0]) < 1.5
    elif "LANDMASK" in values:
        land = np.asarray(values["LANDMASK"][0]) > 0.5
    else:
        return
    change = np.where(cells, np.asarray(_soil_temperature_elevation_delta(after, before, land)), 0.0)
    for name in _WITH_HEIGHT:
        if name in values:
            value = np.array(values[name])
            value[0] = value[0] + change.astype(value.dtype)
            values[name] = value


__all__ = ["Blend", "CHILD_READS", "SAME_GROUND_M", "SharedGround", "blended_rows", "deepest", "edge_rows",
           "rows_from_edge"]

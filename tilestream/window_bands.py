"""What one window of a sweep has computed, handed on to the next on the card.

Windows overlap by twice the halo, so a value that is right on every column a window holds is computed again by
each neighbour. Here a window computes only the columns no earlier window of the same step has computed, takes the
others from narrow bands on the card, and leaves its own last columns and rows there. Windows go row by row, so what
is left to compute is always one rectangle.

A group is a set of fields that become final at the same place of the step (radiation is one, the land surface could
be another). Inside a window's step, in this order:

    part = group.part(key)     the rectangle still to compute; the whole need where nothing can be taken
    ...                        compute it, into arrays of the window's own shape
    group.paste(arrays)        the other columns arrive
    group.keep(arrays)         what the later windows need leaves; every column of the need must be right by now

`paste` may come as late as just before the first reader. Windows in two buffers run side by side on the card. A group
therefore records an event after `keep`, and the next window's first copy of that group waits for it, and for nothing
else of the window before. Call both outside a recording: an event of a recording orders nothing outside it. A band
holds one step: `begin` forgets the step before, `key` names the call inside the step (its due
step, its kind), and a window whose earlier neighbours kept nothing under that key computes its whole need.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import math
from typing import Callable, NamedTuple

import numpy as np

from gpuwm.core import window_share
from tilestream.spec import _aligned_cuts, _balanced_axis, aligned_window_x, balanced_window

#: Tests set this: bands and the columns a window leaves out are filled with NaN (integers with -1), so a value read
#: before it has arrived shows in the answer.
PROOF = False


class BandError(RuntimeError):
    """The calls of a group came in an order, or with fields, its bands cannot serve."""


class Field(NamedTuple):
    """One array of a group: its levels, a face axis ("x" or "y", "" for cell centres) and its word size."""

    levels: int = 1
    face: str = ""
    itemsize: int = 4


@dataclass(frozen=True)
class Part:
    """A window's share of one group, in the window's own cell columns."""

    x: int
    y: int
    width: int
    height: int
    need: tuple            # (x, y, width, height) that must be right after the paste
    left: int = 0          # columns of the need that come from the window before
    top: int = 0           # rows of the need that come from the row of windows before

    @property
    def whole(self) -> bool:
        """Nothing is taken: the window computes its whole need."""
        return not (self.left or self.top)

    @property
    def slices(self) -> tuple:
        return slice(self.y, self.y + self.height), slice(self.x, self.x + self.width)

    def columns(self, nx):
        """The rectangle's cells as flat indices into a window ``nx`` wide."""
        rows = np.arange(self.y, self.y + self.height, dtype=np.int64)
        return (rows[:, None] * nx + np.arange(self.x, self.x + self.width)).reshape(-1)


class _Axis:
    """The windows along one axis: where the need of each begins and ends, in cells of the domain."""

    def __init__(self, spans, edge):
        self.start, self.stop = [a for a, _ in spans], [b for _, b in spans]
        #: The first cell a window leaves to the next one.
        self.give = [b - edge for b in self.stop[:-1]] + self.stop[-1:]
        self.regular = all(a <= b < give <= stop <= after for a, b, give, stop, after
                           in zip(self.start, self.start[1:], self.give, self.stop, self.give[1:]))
        self.overlap = max(map(self.taken, range(len(spans))))
        self.longest = max(b - a for a, b in spans)

    def taken(self, i) -> int:
        """Cells of window ``i``'s need that come from the window before it."""
        return self.give[i - 1] - self.start[i] if i else 0


def _need(low, high, begin, length, reach):
    if reach is None:
        return begin, begin + length
    return max(low - reach, begin), min(high + reach, begin + length)


class Layout:
    """Which rectangle each window computes and what it takes from which, for one plan and one ``reach``.

    ``reach``: how many columns beyond its own a window must have; ``None`` for all it holds.
    ``edge``: the outermost columns of the need that are computed but handed to nobody, where a scheme treats the
    rim of its window as the rim of the domain.
    ``whole_rows``: a window computes its rows from end to end and takes only rows from the windows above; of the
    window before it needs the corner those rows have passed out of the rows band.
    """

    def __init__(self, specs, reach=None, edge=0, whole_rows=False):
        self.specs = list(specs)
        rows = {}
        for spec in self.specs:
            rows.setdefault(spec.ty, []).append(spec)
        self.at = [(j, i) for j, row in enumerate(rows.values()) for i in range(len(row))]
        ordered = [spec for row in rows.values() for spec in row]
        first = next(iter(rows.values()))
        spans_x = [[_need(s.i0, s.i1, s.ci0, s.cnx, reach) for s in row] for row in rows.values()]
        spans_y = [{_need(s.j0, s.j1, s.cj0, s.cny, reach) for s in row} for row in rows.values()]
        self.x = _Axis(spans_x[0], edge)
        self.y = _Axis([min(spans) for spans in spans_y], edge)
        #: Every row holds the same columns, in the order of the sweep. Another plan is stepped without bands.
        self.regular = bool(ordered == self.specs and len(first) * len(rows) == len(self.specs)
                            and all(spans == spans_x[0] for spans in spans_x)
                            and all(len(spans) == 1 for spans in spans_y) and self.x.regular and self.y.regular)
        self.useful = self.regular and len(self.specs) > 1
        self.edge, self.whole_rows = edge, whole_rows

    def need(self, k) -> tuple:
        """``(x, y, width, height)`` in window ``k``."""
        spec, (j, i) = self.specs[k], self.at[k]
        if not self.regular:
            return 0, 0, spec.cnx, spec.cny
        return (self.x.start[i] - spec.ci0, self.y.start[j] - spec.cj0,
                self.x.stop[i] - self.x.start[i], self.y.stop[j] - self.y.start[j])

    def part_after(self, k, kept) -> Part:
        """What window ``k`` computes when the windows at the places ``kept`` have left theirs."""
        j, i = self.at[k]
        # Above the rim of this window lies what the next window of the row above left.
        above = {(j - 1, i), (j - 1, i + 1) if self.edge and i + 1 < len(self.x.start) else (j - 1, i)}
        return self.part(k, (j, i - 1) in kept, above <= set(kept))

    def part(self, k, left=True, top=True) -> Part:
        """What window ``k`` computes when the windows to its left and above have left theirs."""
        need = x, y, width, height = self.need(k)
        if not self.useful:
            return Part(*need, need)
        j, i = self.at[k]
        if i and not left:
            return Part(*need, need)
        left, top = 0 if self.whole_rows else self.x.taken(i), self.y.taken(j) if top else 0
        # A window with nothing left to compute still computes one column: no scheme is asked for none.
        dx, dy = min(left, width - 1), min(top, height - 1)
        return Part(x + dx, y + dy, width - dx, height - dy, need, left, top)

    def computed(self) -> int:
        """Columns computed in one pass over the windows."""
        return sum(p.width * p.height for p in map(self.part, range(len(self.specs))))

    def shapes(self, field) -> tuple:
        """``(columns band, rows band)`` of one field, without its levels."""
        fy, fx = field.face == "y", field.face == "x"
        return (((self.y.overlap if self.whole_rows else self.y.longest) + fy, self.x.overlap + fx),
                (self.y.overlap + fy, self.x.stop[-1] - self.x.start[0] + fx))

    def nbytes(self, fields) -> int:
        """Bytes the bands of ``fields`` hold on the card."""
        if not self.useful:
            return 0
        return sum(f.levels * f.itemsize * sum(math.prod(s) for s in self.shapes(f)) for f in fields)


class Group:
    """One group's bands."""

    def __init__(self, bands, name, reach=None, edge=0, whole_rows=False):
        self.bands, self.name, self.layout = bands, name, Layout(bands.specs, reach, edge, whole_rows)
        self._store, self._kept = {}, {}
        self._now = None
        #: The event after the last `keep`. It outlives the step: the next one writes over the same bands.
        self._done = None

    # -- the calls of a step ---------------------------------------------------

    def part(self, key=None) -> Part:
        """The columns this window computes. ``key`` is the same for every window of one call of the step."""
        k = self.bands.window_index()
        again = self._now is not None and self._now[0] == k
        kept = {at for at, (was, _) in self._kept.items() if was == key}
        part = Part(*self.layout.need(k), self.layout.need(k)) if again else self.layout.part_after(k, kept)
        # A second call in the same window has no bands of its own.
        self._now = [k, part, key, not again and self.layout.useful, part.whole]
        return part

    def blank(self, arrays) -> None:
        """With ``PROOF``: spoil the columns of the need this window has not computed."""
        if not PROOF:
            return
        _, part, *_ = self._open()
        for name, array in arrays.items():
            fy, fx = _faces(array, self._spec())
            for y0, y1, x0, x1 in self._taken(part, fy, fx):
                array[..., y0:y1, x0:x1] = _spoiled(array)

    def join(self, arrays) -> None:
        """The arrays of one call are written: the earlier windows' columns go in, and what later windows need is kept."""
        self.blank(arrays)
        self.paste(arrays)
        self.keep(arrays)

    def paste(self, arrays) -> None:
        """Put the columns earlier windows computed into ``arrays`` (name to array of the window's shape)."""
        k, part, *_ = now = self._open()
        if part.whole:
            return
        self._wait()
        x, y, _, height = part.need
        j, i = self.layout.at[k]
        for name, array in arrays.items():
            columns, rows = self._bands_of(name, array)
            fy, fx = _faces(array, self._spec())
            beside = self.layout.x.taken(i)
            if part.top:
                x0 = x + (beside + fx if beside else 0)
                x1 = x + part.need[2] + fx
                at = self.layout.x.start[i] - self.layout.x.start[0] - x
                array[..., y:y + part.top + fy, x0:x1] = rows[..., :part.top + fy, x0 + at:x1 + at]
            if beside:
                high = (part.top if self.layout.whole_rows else height) + fy
                array[..., y:y + high, x:x + beside + fx] = columns[..., :high, :beside + fx]
        now[4] = True

    def keep(self, arrays) -> None:
        """Leave what the later windows need from ``arrays``, whose need is right in every column by now."""
        k, part, key, useful, pasted = self._open()
        if not useful:
            return
        if not pasted:
            raise BandError(f"{self.name}: keep before paste in window {k}")
        self._wait()
        x, y, _, height = part.need
        layout, (j, i) = self.layout, self.layout.at[k]
        # The need's end, less the rim nobody takes.
        x1, y1 = x + layout.x.give[i] - layout.x.start[i], y + layout.y.give[j] - layout.y.start[j]
        right = layout.x.taken(i + 1) if i + 1 < len(layout.x.start) else 0
        below = layout.y.taken(j + 1) if j + 1 < len(layout.y.start) else 0
        for name, array in arrays.items():
            columns, rows = self._bands_of(name, array, make=True)
            fy, fx = _faces(array, self._spec())
            high = (layout.y.taken(j) if layout.whole_rows else height) + fy
            if right and high > fy:
                columns[..., :high, :right + fx] = array[..., y:y + high, x1 - right:x1 + fx]
            if below:
                # Left of here the window before has written; right of here the row above is still to be read.
                x0 = x + (layout.x.taken(i) + fx if i else 0)
                at = layout.x.start[i] - layout.x.start[0] - x
                rows[..., :below + fy, x0 + at:x1 + fx + at] = array[..., y1 - below:y1 + fy, x0:x1 + fx]
        self._kept[j, i] = key, frozenset(arrays)
        cuda = getattr(self.bands.xp, "cuda", None)
        if cuda is not None:
            self._done = cuda.get_current_stream().record()

    # -- inside ----------------------------------------------------------------

    def _spec(self):
        return self.layout.specs[self._now[0]]

    def _wait(self):
        """Behind this group's copies of the window before, which ran in another buffer's stream."""
        if self._done is not None:
            self.bands.xp.cuda.get_current_stream().wait_event(self._done)
            self._done = None

    def _open(self):
        if self._now is None or self._now[0] != self.bands.window_index():
            raise BandError(f"{self.name}: part() comes first in every window")
        return self._now

    def _taken(self, part, fy, fx):
        x, y, width, height = part.need
        if part.left:
            yield y, y + height + fy, x, x + part.left
        if part.top:
            yield y, y + part.top, x, x + width + fx

    def _bands_of(self, name, array, make=False):
        lead = tuple(array.shape[:-2])
        held = self._store.get(name)
        fy, fx = _faces(array, self._spec())
        if held is not None and held[0].shape[:-2] == lead and held[0].dtype == array.dtype:
            return held
        if not make:
            raise BandError(f"{self.name}: no earlier window kept {name}")
        shapes = self.layout.shapes(Field(face="y" if fy else "x" if fx else ""))
        held = self._store[name] = tuple(self.bands.xp.empty(lead + shape, array.dtype) for shape in shapes)
        if PROOF:
            for band in held:
                band[...] = _spoiled(band)
        return held

    def nbytes(self) -> int:
        """What this group's bands hold now."""
        return sum(band.nbytes for held in self._store.values() for band in held)


def _spoiled(array):
    return float("nan") if array.dtype.kind == "f" else -1


def _faces(array, spec) -> tuple:
    """``(1, 0)`` for faces along y, ``(0, 1)`` along x, zeros for cell centres."""
    ny, nx = array.shape[-2:]
    face = ny - spec.cny, nx - spec.cnx
    if face not in ((0, 0), (0, 1), (1, 0)):
        raise BandError(f"an array of {ny} x {nx} is no field of a window of {spec.cny} x {spec.cnx}")
    return face


class Row(NamedTuple):
    """A group every tiled run of a kind carries: its reach and rim from the settings and the plan's halo."""

    name: str
    when: Callable         # (cfg) -> bool
    reach: Callable        # (cfg, halo) -> columns or None
    edge: Callable         # (cfg) -> columns
    fields: Callable       # (cfg) -> the Fields the bands hold, for the price
    whole_rows: bool = False


def _radiation(cfg) -> bool:
    from gpuwm.core.radiation_columns import scheme_shares
    return scheme_shares(cfg)


def _radiation_fields(cfg) -> list:
    """The arrays of a `gpuwm.core.physics.RadiationResult`, as many as the settings can ask for."""
    from gpuwm.core.physics_inventory import radiation_boundary_flux_names
    aerosol = bool(getattr(cfg, "aer_opt", 0))
    # Longwave and shortwave heating, cloud fraction, their unrounded sum; an aerosol's optical depth.
    volumes = 4 + aerosol
    # SWDOWN, GLW, GSW, COSZEN, OLR; direct and diffuse; four spectral parts for the land; an aerosol's own.
    surfaces = 11 + len(radiation_boundary_flux_names(cfg)) + 12 * aerosol
    return [Field(int(cfg.nz))] * volumes + [Field()] * surfaces


class _Held(dict):
    """The fields of a run by name, each as its `Field`: one level for the names given, ``nz`` for the rest."""

    def __init__(self, nz, flat):
        super().__init__()
        self.nz, self.flat = nz, frozenset(flat)

    def __contains__(self, name):
        return True

    def __missing__(self, name):
        return Field(1 if name in self.flat else self.nz)


def _fast() -> bool:
    """Strict numerics and a strict WRF process compute every column of every window."""
    from gpuwm import numerics
    from gpuwm.wrf_exact import ENABLED
    return not ENABLED and numerics.peek() != "strict"


def _rim(cfg) -> int:
    """The columns on a window's rim that radiation may have wrong: the microphysics of a domain with prescribed sides
    keeps off its rim, a window has the settings of the domain, and some schemes tell radiation the sizes they made."""
    return max(1, int(getattr(cfg, "spec_zone", 0) or 0))


def _mynn(cfg) -> bool:
    return int(cfg.bl_pbl_physics) == 5 and _fast()


def _gfl(cfg) -> bool:
    from gpuwm.core.gfl import VERSION
    return int(cfg.cu_physics) == 3 and cfg.cu_gf_version == VERSION and _fast()


def _gfl_edge(cfg) -> int:
    from gpuwm.core.gfl import _EDGE_BAND
    own = _EDGE_BAND if any(getattr(cfg, n, False) for n in ("specified", "nested", "open_x", "open_y")) else 0
    return max(own, _rim(cfg))


def _gfl_fields(cfg):
    from gpuwm.core.gfl import _LEVEL_OUT, _PLANES
    return [Field(cfg.nz)] * len(_LEVEL_OUT) + [Field()] * len(_PLANES)


def _mynn_fields(cfg):
    from gpuwm.core.mynn480_gpu import EDMF_2D
    from gpuwm.core.mynn_pbl_runtime import (
        MYNN_MIXSCALARS_QN, MYNN_PBL_DIAGNOSTICS_2D, MYNN_PBL_DIAGNOSTICS_INT_2D, MYNN_PBL_TENDENCY_FIELDS,
        written_fields)
    options = {name: getattr(cfg, name) for name in
               ("bl_mynn_version", "icloud_bl", "bl_mynn_edmf", "bl_mynn_tkeadvect")}
    held = _Held(cfg.nz, ("pblh", "rmol", "kpbl", *MYNN_PBL_DIAGNOSTICS_2D, *MYNN_PBL_DIAGNOSTICS_INT_2D, *EDMF_2D))
    rates = {name: Field(cfg.nz) for name in MYNN_PBL_TENDENCY_FIELDS}
    numbers = ({out: Field(cfg.nz) for _, _, out in MYNN_MIXSCALARS_QN}
               if cfg.bl_mynn_mixscalars or cfg.scalar_pblmix else {})
    return list(written_fields(options, held, rates, numbers).values())


#: One row per group. Each reaches as far as the window. Radiation hands its rim on to nobody (`_rim`), and neither
#: does a group that runs after it and reads its fluxes.
ROWS: tuple = (
    Row("radiation", _radiation, lambda cfg, halo: None, _rim, _radiation_fields),
    # The scheme walks its columns row by row, so it can leave out whole rows only.
    Row("mynn", _mynn, lambda cfg, halo: None, _rim, _mynn_fields, whole_rows=True),
    # A window has the settings of the domain, so the scheme leaves out the window's own rim too.
    Row("cumulus", _gfl, lambda cfg, halo: None, _gfl_edge, _gfl_fields),
)


def _rows(cfg):
    return [row for row in ROWS if row.when(cfg)]


def for_run(cfg, specs, xp=None):
    """The bands a run of ``cfg`` over ``specs`` carries, or ``None``.

    Never more than `price` says: a plan whose last windows are pushed far over their neighbours goes without.
    """
    first, rows = specs[0], _rows(cfg)
    bands = WindowBands(specs, {r.name: (r.reach(cfg, first.halo), r.edge(cfg), r.whole_rows) for r in rows}, xp)
    held = sum(bands.groups[row.name].layout.nbytes(row.fields(cfg)) for row in rows)
    return bands if 0 < held <= price(cfg, first.halo, first.cnx, first.cny) else None


#: Aligned cuts in x lie on multiples of 16 cells: two neighbours share up to twice that more than two halos.
_CUT_GRAIN = 32


def _overlap(whole, window, halo) -> int:
    """The most cells two neighbours of ``window`` cells share on an axis of ``whole``, in any plan of that window."""
    if window >= whole:
        return 0
    own = max(1, window - 2 * halo)
    count, starts = max(2, -(-(whole - 2 * halo) // own)), []
    if balanced_window(whole, count, halo) == window:
        starts.append([_balanced_axis(whole, count, halo, i)[2] for i in range(count)])
    cuts = _aligned_cuts(whole, count, halo)
    if cuts and aligned_window_x(whole, count, halo) == window:
        starts.append([min(max(cut - halo, 0), whole - window) for cut in cuts[:-1]])
    if not starts:
        starts.append([min(max(low - halo, 0), whole - window) for low in range(0, whole, own)])
    return max(window - min(b - a for a, b in zip(row, row[1:])) for row in starts)


def price(cfg, halo, nx=None, ny=None) -> int:
    """Bytes the bands of a run of ``cfg`` hold beside windows of ``nx x ny`` cells; without them, the most any plan
    of balanced windows holds."""
    total = 0
    if nx is None:
        nx, ny, x, y = cfg.nx, cfg.ny, 2 * halo + _CUT_GRAIN, 2 * halo + 1
    else:
        x, y = _overlap(cfg.nx, nx, halo), _overlap(cfg.ny, ny, halo)
    for row in _rows(cfg) if x or y else ():
        reach = row.reach(cfg, halo)
        wide, high = (x, y) if reach is None else (min(x, 2 * reach), min(y, 2 * reach))
        for f in row.fields(cfg):
            fy, fx = f.face == "y", f.face == "x"
            down = high if row.whole_rows else ny
            total += f.levels * f.itemsize * ((wide + fx) * (down + fy) + (high + fy) * (cfg.nx + fx))
    return total


class WindowBands:
    """The bands of one tiled run: ``groups`` maps a name to its ``(reach, edge, whole_rows)`` (see `Layout`)."""

    def __init__(self, specs, groups, xp=None):
        if xp is None:
            import cupy as xp
        self.specs, self.xp = list(specs), xp
        self._window = None
        self.groups = {name: Group(self, name, *how) for name, how in groups.items()}

    def begin(self) -> None:
        """A step begins: nothing kept before it is read again."""
        self._window = None
        for group in self.groups.values():
            group._kept, group._now = {}, None

    @contextmanager
    def window(self, k, buffer=None):
        """The step of window ``k`` in ``buffer``; inside it `gpuwm.core.window_share` finds the groups."""
        self._window = int(k)
        for group in self.groups.values():
            group._now = None
        try:
            with window_share.sharing(self, buffer):
                yield self
        except BaseException:
            self.begin()
            raise
        finally:
            self._window = None

    def window_index(self) -> int:
        if self._window is None:
            raise BandError("no window is being stepped")
        return self._window

    def nbytes(self) -> int:
        return sum(group.nbytes() for group in self.groups.values())

    def release(self) -> None:
        """Give the bands back; the next step makes them again."""
        self.begin()
        for group in self.groups.values():
            group._store = {}

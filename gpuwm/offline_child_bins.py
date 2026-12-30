"""The size spectra of a downscaled FAST_SBM child (mp_physics=30).

FAST_SBM carries 142 size bins: 33 of liquid, 33 of ice and snow, 33 of
graupel or hail and 43 of condensation nuclei.  History files hold what they
add up to, five masses and six numbers, as WRF's do (its Registry sends the
bins to a stream of their own).  So a child started from a parent's files has
its spectra to make, at its start and at every frame of its edge.

THE RULE.  A mass goes onto the bins the scheme counts it in (cloud below
bin 15, rain from there on; ice up to bin 18, snow above; graupel on all), with
the shape :mod:`gpuwm.core.fast_sbm_bulk_start` gives a bulk analysis and the
mean size the parent's own number says.  Mass and number are then both the
parent's.  A mass without a number (a parent's first frame, before its scheme
ran) takes the bulk analysis' intercepts.  The nuclei have the scheme's own
profile over land or over water, as many as the parent holds.

WHERE.  The start is filled before the first step, because the relaxation
toward the edge would put a trace into empty cells and the scheme's own fill
passes over every cell that holds one.  The edge tables are made from the
parent's tables, at both ends of each interval, as an interval is first read:
all of them at once are 142 fields for each parent frame.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import replace
from functools import lru_cache
import operator
import threading
from types import SimpleNamespace

import numpy as np

from gpuwm.core.fast_sbm_bulk_start import (
    CLOUD_N_LAND, CLOUD_N_WATER, CLOUD_SIGMA, RHO_W, _TABLES, diameter_edges_m,
    mass_grid_kg)
from gpuwm.core.fast_sbm_contract import BIN_SPECIES
from gpuwm.io import npfiles

FAST_SBM = 30
_ICE_N, _ICE_SIGMA = 1.0e5, 1.5
#: (mass, number, first bin plane, end, shape, what a mass without a number takes):
#: the bin ranges are the scheme's own sums (fast_sbm_column.cuh, FSBM_KRDROP 15 and FSBM_KRICE 18).
CATEGORIES = (
    ("qc", "nc", 0, 14, CLOUD_SIGMA, None),
    ("qr", "nr", 14, 33, None, 8.0e6),
    ("qi", "ni", 33, 51, _ICE_SIGMA, _ICE_N),
    ("qs", "ns", 51, 66, None, 3.0e6),
    ("qg", "ng", 66, 99, None, 4.0e6),
)
_WATER = 99
_SHAPES = 512
#: The scheme's nuclei bins are a third of a doubling wide: number = this times their sum.
_LN2_THIRD = float(np.float32(np.log(2.0) / 3.0))
_SIDES = ("west", "east", "south", "north")
#: Edge intervals that hold their bins at one time: two read last, one made ahead.
KEPT_INTERVALS = 3
#: Cells made at a time, in whole rows (fast_sbm_bulk_start.SLAB_CELLS says why).
_SLAB_CELLS = 65536


def made_species(mp_physics) -> tuple[str, ...]:
    """The transported species of a scheme that no history file holds and the child makes."""
    return BIN_SPECIES if int(mp_physics) == FAST_SBM else ()


@lru_cache(maxsize=None)
def _shapes(first: int, end: int, sigma: float | None):
    """``(number per kg of a shape, its mass fractions)`` from the finest to the coarsest mean size."""
    from math import erf

    base = first - first % 33
    x = mass_grid_kg()
    _, lower, upper = diameter_edges_m(x)
    x, lower, upper = (row[first - base:end - base] for row in (x, lower, upper))
    rows = [np.eye(len(x))[0]]
    for size in np.geomspace(lower[0] / 30.0, upper[-1] * 30.0, _SHAPES):
        if sigma is None:
            number = np.exp(-lower / size) - np.exp(-upper / size)
        else:
            wide = np.sqrt(2.0) * np.log(sigma)
            number = np.array([erf(np.log(b / size) / wide) - erf(np.log(a / size) / wide)
                               for a, b in zip(lower, upper)])
        mass = number * x
        if mass.sum() > 0.0 and np.isfinite(mass).all():
            rows.append(mass / mass.sum())
    rows.append(np.eye(len(x))[-1])
    fractions = np.array(rows)
    per_mass = fractions @ (1.0 / x)
    order = np.argsort(per_mass, kind="stable")
    per_mass, fractions = per_mass[order], fractions[order]
    keep = np.concatenate(([True], np.diff(per_mass) > 0.0))
    return per_mass[keep], fractions[keep].T.copy()


def _module(value):
    if isinstance(value, np.ndarray):
        return np
    import cupy
    return cupy


def _usual_number(xp, q, rho, land, intercept, sigma):
    """Number per kg of a mass that has none: the bulk start's intercepts."""
    if intercept is None:
        return xp.where(land, CLOUD_N_LAND, CLOUD_N_WATER) / rho
    if sigma is not None:
        return intercept / rho
    slope = (np.pi * RHO_W * intercept / (rho * q)) ** 0.25
    return intercept / slope / rho


def water_bins(xp, fields, rho, land):
    """The 99 water bins of flat ``fields``, ``{plane: (cells, values)}``.

    ``fields`` hold masses and numbers per kg of air, or both times the same
    column mass; ``rho(cells)`` and ``land(cells)`` are read only where a mass
    has no number, and ``rho`` then answers ``(density, column mass)``.
    """
    made = {}
    for mass, number, first, end, sigma, intercept in CATEGORIES:
        q = fields[mass]
        cells = xp.nonzero(q > 0)[0]
        if not int(cells.size):
            continue
        q = q[cells].astype(xp.float64)
        n = xp.maximum(fields[number][cells].astype(xp.float64), 0.0)
        bare = xp.nonzero(n <= 0)[0]
        if int(bare.size):
            density, column = rho(cells[bare])
            n[bare] = column * _usual_number(xp, q[bare] / column, density, land(cells[bare]),
                                             intercept, sigma)
        per_mass, fractions = _shapes(first, end, sigma)
        table, wanted = xp.asarray(per_mass), n / q
        wanted = xp.clip(wanted, table[0], table[-1])
        low = xp.clip(xp.searchsorted(table, wanted, side="right") - 1, 0, len(per_mass) - 2)
        part = (wanted - table[low]) / (table[low + 1] - table[low])
        for plane, row in zip(range(first, end), fractions):
            row = xp.asarray(row)
            made[plane] = cells, (((1.0 - part) * row[low] + part * row[low + 1]) * q).astype(xp.float32)
    return made


@lru_cache(maxsize=None)
def _nuclei():
    """The scheme's nuclei bins over land and over water, per cm^3 of air at its lowest level."""
    from gpuwm.tables import table_path
    with npfiles.load(table_path("fast-sbm", _TABLES)) as tables:
        return tuple(np.asarray(tables[name], dtype=np.float64) for name in ("fccnr_con", "fccnr_mar"))


def nuclei_bins(xp, number, surface_rho, column, land):
    """The 43 nuclei bins for ``number`` per kg (times ``column``), one plane after the other.

    Where the parent holds none (before its first step), as many as the
    scheme's own first call gives: its profile at the lowest level's density.
    """
    number = number.astype(xp.float64)
    bare = number <= 0
    own = column * 1.0e6 / surface_rho
    for over_land, over_water in zip(*_nuclei()):
        profile = xp.where(land, over_land, over_water)
        total = xp.where(land, *(float(row.sum()) * _LN2_THIRD for row in _nuclei()))
        yield xp.where(bare, own * profile, number * profile / total).astype(xp.float32)


def start(state, xland) -> dict:
    """Give a child's start its spectra, from the masses and numbers interpolated from the parent.

    Also the temperature and vapour of "the step before", which WRF sets over
    the scheme's whole reach in its first call, the outer row with it.
    """
    xp = _module(state.qc)
    nz, ny, nx = state.qc.shape
    xland = xp.asarray(xland)
    rows = max(1, _SLAB_CELLS // (nz * nx))
    cells = 0
    state.fast_sbm_bins[:_WATER] = 0
    for first in range(0, ny, rows):
        part = np.s_[:, first:first + rows]
        fields = {name: getattr(state, name)[part].ravel()
                  for row in CATEGORIES for name in row[:2]}
        shape = state.qc[part].shape
        ground = xp.broadcast_to(xland[None, first:first + rows] < 1.5, shape)
        flat = ground.ravel()
        inverse = state.alt[part].ravel()
        made = water_bins(xp, fields, lambda at: (1.0 / inverse[at].astype(xp.float64), 1.0),
                          lambda at: flat[at])
        for plane, (at, values) in made.items():
            target = xp.zeros(flat.size, dtype=xp.float32)
            target[at] = values
            state.fast_sbm_bins[(plane,) + part] = target.reshape(shape)
        cells += int(xp.count_nonzero(sum(fields[row[0]] > 0 for row in CATEGORIES)))
        lowest = xp.broadcast_to(1.0 / state.alt[:1, first:first + rows].astype(xp.float64), shape)
        for plane, values in enumerate(nuclei_bins(xp, state.nn[part], lowest, 1.0, ground), _WATER):
            state.fast_sbm_bins[(plane,) + part] = values
    if getattr(state, "use_theta_m", 0):
        state.th_old[...] = state.total_theta()
    else:
        base = state.thb if state.thb.ndim == 3 else state.thb[:, None, None]
        state.th_old[...] = base + state.thp
    state.qv_old[...] = state.qv
    return {"cells_with_water": cells, "bins": len(BIN_SPECIES)}


class _Edge:
    """The bins of one edge interval, from the interval's own tables."""

    def __init__(self, cfg, state, xland, width):
        from gpuwm.ingest.edge_numbers import _EdgeColumns
        from gpuwm.ingest.lateral_bc import extract_lateral_side
        from gpuwm.offline_child import _to_host

        def host(name):
            return _to_host(getattr(state, name))

        coord = SimpleNamespace(**{name: host(name) for name in ("dnw", "c1h", "c2h", "c1f", "c2f")})
        self.columns = _EdgeColumns(cfg, coord, SimpleNamespace(mub=host("mub2d"), phb=host("phb")), width)
        land = _to_host(xland) < 1.5
        self.land = {side: extract_lateral_side({"land": land}, side, width)["land"][0]
                     for side in _SIDES}

    def _frame(self, side, values):
        """The 142 coupled tables of one side of one frame."""
        from gpuwm.ingest.edge_numbers import _FrameAir

        air = _FrameAir(self.columns, side, values)
        shape = values["qc"].shape
        mass = np.broadcast_to(air.mass, shape)
        density = np.asarray(air.rho(), dtype=np.float64)
        land = np.broadcast_to(self.land[side], shape)
        flat = land.ravel()
        out = np.zeros((len(BIN_SPECIES),) + shape, dtype=np.float32)
        water = water_bins(
            np, {name: values[name].ravel() for row in CATEGORIES for name in row[:2]},
            lambda at: (density.ravel()[at], mass.ravel()[at].astype(np.float64)), lambda at: flat[at])
        for plane, (at, made) in water.items():
            out[plane].ravel()[at] = made
        for plane, made in enumerate(nuclei_bins(np, values["nn"], density[:1], mass, land), _WATER):
            out[plane] = made
        return out

    def __call__(self, interval):
        from gpuwm.ingest import host_arrays
        from gpuwm.ingest.edge_numbers import _CLEARED
        from gpuwm.ingest.lateral_bc import FieldBoundary, SideBoundary, record_built_end_frame
        from gpuwm.state_serialization_contract import as_sealed

        water = tuple(name for row in CATEGORIES for name in row[:2]) + ("nn",)
        names = ("mu", "theta", "phi", "qv") + water
        duration = float(interval.end_seconds) - float(interval.start_seconds)
        made = {}
        for side in _SIDES:
            begin, finish = {}, {}
            for name in names:
                table = getattr(interval.fields[name], side)
                begin[name] = value = np.asarray(table.value, dtype=np.float32)
                last = value + np.asarray(table.tendency, dtype=np.float32) * np.float32(duration)
                finish[name] = (np.where(last > _CLEARED * np.abs(value), last, np.float32(0))
                                if name in water else last)
            before, after = self._frame(side, begin), self._frame(side, finish)
            rate = host_arrays.boundary_tendency(before, after, duration)
            for plane, name in enumerate(BIN_SPECIES):
                made.setdefault(name, {})[side] = SideBoundary(before[plane], rate[plane])
        complete = record_built_end_frame(
            replace(interval, fields={**interval.fields,
                                      **{name: FieldBoundary(**sides) for name, sides in made.items()}}),
            interval.end_frame_sha256)
        # The parent's tables are the forcing's identity; these follow from them.
        object.__setattr__(complete, "sealed_interval", as_sealed(interval))
        return complete


class _Series:
    """An edge series whose intervals get their bins as they are read, the next one ahead."""

    window_cache_size = 2

    def __init__(self, series, make):
        self.sealed_series, self._make = series, make
        self.validate = None
        self.bounds = getattr(series, "bounds", None) or tuple(
            (float(one.start_seconds), float(one.end_seconds)) for one in series)
        self._lock, self._kept, self._next = threading.Lock(), OrderedDict(), None
        self._pool = None

    def _offline_setup_cache(self):
        own = getattr(self.sealed_series, "_offline_setup_cache", None)
        if own is not None:
            return own()
        return self.__dict__.setdefault("_digests", {})

    def __len__(self):
        return len(self.bounds)

    def _build(self, index):
        return self._make(self.sealed_series[index])

    def __getitem__(self, key):
        if isinstance(key, slice):
            return tuple(self[i] for i in range(*key.indices(len(self))))
        index = range(len(self))[operator.index(key)]
        with self._lock:
            if index in self._kept:
                return self._kept[index]
            ahead, self._next = self._next, None
            made = ahead[1].result() if ahead is not None and ahead[0] == index else None
            if made is None:
                if ahead is not None:
                    ahead[1].result()       # one reader of the parent's tables at a time
                made = self._build(index)
            if self.validate is not None:
                self.validate(made)
            while len(self._kept) >= self.window_cache_size:
                self._kept.popitem(last=False)
            self._kept[index] = made
            if index + 1 < len(self):
                if self._pool is None:
                    from concurrent.futures import ThreadPoolExecutor
                    self._pool = ThreadPoolExecutor(1, thread_name_prefix="child-bins")
                self._next = index + 1, self._pool.submit(self._build, index + 1)
            return made


def edge(boundaries, cfg, state, xland):
    """``boundaries`` with the bins the parent's files do not hold."""
    make = _Edge(cfg, state, xland, int(boundaries.spec_bdy_width))
    series = boundaries.intervals
    if hasattr(series, "give_species"):     # a parent strip builds its tables ahead by itself
        series.give_species(make)
        return boundaries
    return replace(boundaries, intervals=_Series(series, make))


#: What a scheme carries between steps and a child cannot take from its parent's files, one line of the log each.
_WORDS = {
    # module_mp_cammgmp_driver.F zeroes the fractions of the call before in its first call.
    11: ("gpuwm downscale: the child's CAM cloud fractions begin at zero, as at every start of the scheme; "
         "its masses and numbers are the parent's."),
    FAST_SBM: ("gpuwm downscale: history files hold no FAST_SBM size bins. The child's are made from the "
               "parent's masses and numbers, at the start and at the edge."),
}


def words(mp_physics) -> str | None:
    """The one line of the run log on what the child's scheme begins with, or ``None``."""
    return _WORDS.get(int(mp_physics))


__all__ = ["CATEGORIES", "FAST_SBM", "edge", "made_species", "nuclei_bins", "start",
           "water_bins", "words"]

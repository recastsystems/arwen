"""Sea temperature and sea ice through a run, from the forcing files the preparation reads.

THE BREAKAGE (item 257): ``sst_update`` was 0 on every native GFS and ERA5
run and could not be turned on there: ``sst_update = 1`` needed
``[physics] surface_analysis`` naming a manifest made by hand.  A three-day
run kept its first hour's sea temperature and ice edge to the end, although
every later forcing time of the files it had downloaded carries newer ones.

With ``sst_update = 1`` and no ``surface_analysis`` on a native GFS or ERA5
preparation, each forcing time's water temperature on the outer domain (the
assembly the start's open water is made from) and its sea-ice fraction
(snapped as real.exe snaps the start's) are written beside the prepared
bundle in the ``gpuwm-surface-analysis-v1`` form
:class:`gpuwm.surface_analysis.SurfaceAnalysis` reads, and the forecast binds
it (:func:`bind_prepared_series`).  Record 0 is the start's own open water and
ice, so the first step changes nothing.  Each time's values hold until the
next, over open sea only (``mask = "ocean"``): land is untouched and lake
cells keep their own start or lake model.

A nest takes the outer domain's change since the start, interpolated to its
grid and added to its own start values (:class:`NestedSeries`), so its finer
coastline and start pattern stay and it follows the same analysis.

The forecast may start before the later times are built (chained
preparation, gpuwm/ingest/boundary_stream.py); the manifest grows as they are,
and every time is written before the boundary interval that ends on it is
published, so the model never reaches a time whose record is missing.

``gpuwm domain`` writes ``sst_update = 1`` for a GFS or ERA5 run longer than
:data:`AUTO_HOURS` (``--sst-update``).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
from dataclasses import replace
from datetime import timezone
from pathlib import Path

import numpy as np

SCHEMA = "gpuwm-surface-analysis-v1"
NEST_SCHEMA = "gpuwm-surface-nest-v1"
TIME_POLICY = "hold-latest-no-lookahead"
KIND = "forcing-series"

#: ``gpuwm domain --sst-update auto`` turns the series on above this run
#: length: over a forecast shorter than about a day the sea temperature
#: moves little against the start's.
AUTO_HOURS = 24

#: The ``gpuwm domain --source`` values whose preparation writes the series
#: (gpuwm/gfs_direct.py, gpuwm/era5_direct.py).
SERIES_SOURCES = ("gfs", "era5")

#: MODIS's ISWATER, ISICE and ISLAKE, for a static cache without land-use
#: metadata (the GFS door assumes the same table, and says so).
MODIS_CATEGORIES = {"water": 17, "ice": 15, "lake": 21}

#: How far, in outer-grid cells, a nest's water cell looks for the outer
#: domain's nearest water when none of its four neighbours is water.
NEST_REACH_CELLS = 4

#: The plain words for a refusal, in one place.
SET_IT_OFF = "set sst_update = 0"


def series_path(prepared_root, grid_id: int = 1) -> Path:
    """The series folder of a prepared bundle's domain, beside the bundle."""
    root = Path(prepared_root)
    return root.with_name(root.name + "-surface") / f"d{int(grid_id):02d}"


def manifest_path(prepared_root, grid_id: int = 1) -> Path:
    return series_path(prepared_root, grid_id) / "manifest.json"


def wanted(cfg) -> bool:
    """A domain that asks for the update and names no manifest of its own."""
    return bool(getattr(cfg, "sst_update", 0)) and not getattr(cfg, "surface_analysis", "")


def refuse_unfollowable_nests(exp, *, route: str, only=None) -> None:
    """A nest the series cannot follow, refused before the preparation.

    A nest takes the outer domain's change on its own fixed grid from the
    run's start.  One that moves, is spawned, or starts later would read
    changes for a grid or a start it does not have.
    """
    relocation = getattr(exp, "relocation", None)
    moving = relocation is not None and getattr(relocation, "enabled", False)
    for domain in (exp.domains[1:] if only is None else (only,)):
        if not wanted(domain.run):
            continue
        where = f"d{int(domain.grid_id):02d}"
        if (getattr(domain, "spawn", None) is not None or getattr(domain, "follow", None) is not None
                or moving):
            raise ValueError(
                f"sst_update = 1 with the moving or spawned nest {where} ({route}): a nest takes the outer "
                "domain's sea temperature and ice change on its own fixed grid, and this one moves.  "
                f"{SET_IT_OFF}, or keep the nest fixed")
        if domain.start_time is not None and domain.start_time != exp.start_time:
            raise ValueError(
                f"sst_update = 1 with nest {where} starting at {domain.start_time:%Y-%m-%d %H:%M}, after "
                f"the run's start ({route}): a nest takes the outer domain's change since its own start, "
                f"which this series does not hold yet.  {SET_IT_OFF}, or start the nest with the run")


def held_where_divided(exp, grids, *, log=print):
    """``exp`` with the start's sea temperature and ice held all run, when one of ``grids`` runs in tiles or over cards.

    THE BREAKAGE THIS PREVENTS: ``gpuwm domain`` writes ``sst_update = 1`` for a long GFS or ERA5 run before it is
    known whether a card holds the domain.  The series' planes are the whole domain's, and a tile or a card's share
    of the domain binds them at its own shape, so such a run stopped at its start.  It goes on as it did before the
    series existed, and says so.  A ``surface_analysis`` of the user's own is left as it is.
    """
    grids = sorted({int(grid) for grid in grids})
    if not grids or not any(wanted(domain.run) for domain in exp.domains):
        return exp
    names = ", ".join(f"d{grid:02d}" for grid in grids)
    log(f"WARNING sea temperature and ice: held as at the start for the whole run (sst_update = 1 is not followed), because "
        f"{names} runs in tiles or over several cards and a part of a domain does not read the series yet")
    return replace(exp, domains=tuple(
        replace(domain, run=replace(domain.run, sst_update=0)) if wanted(domain.run) else domain
        for domain in exp.domains))


def _host(value):
    from gpuwm.ingest.host_arrays import contiguous
    if hasattr(value, "get"):
        value = value.get()
    return contiguous(value)


#: The water temperatures a plane may hold, K: real.exe's own limits of a usable SST.
_WATER = "isfinite(sst) & (sst >= 170.0) & (sst <= 400.0)"


def fused_water_temperature(fields):
    """real.exe's per-cell water temperature: SST where it is one, else the skin temperature."""
    skin = _host(fields["SKINTEMP"])
    if "SST" not in fields:
        return skin
    from gpuwm.ingest.field_formula import compute
    return compute(f"where({_WATER}, sst, skin)", sst=_host(fields["SST"]), skin=skin)


def source_ice(fields):
    """The forcing's sea-ice fraction, or None when it carries none."""
    for key in ("XICE", "SEAICE"):
        if key in fields:
            return _host(fields[key])
    return None


def ice_threshold(fractional: bool) -> float:
    """The least fraction that is ice; compared in float32, as the surface driver classifies it."""
    return 0.02 if fractional else 0.5


def snapped_ice(fraction, land, *, fractional: bool, skin=None, water_temperature=None,
                seaice_threshold: float = 100.0):
    """real.exe's sea-ice fraction on water, as gpuwm/ingest/soil.py makes the start's.

    GRIB flag values above 200 are no ice (module_soil_pre.F:95-100);
    fractional sea ice keeps a fraction at or above 0.02 (compared in
    float32, as the surface driver classifies it) and zeroes the rest; the
    binary arm snaps at 0.5 to 0 or 1.  Open water whose skin is below
    ``seaice_threshold`` becomes ice (1, or its fraction under fractional
    sea ice), as at the start.  Land is NaN, so the load leaves it alone.
    """
    from gpuwm.ingest.field_formula import compute
    raw = _host(fraction)
    analysed = compute("where(land | ~isfinite(raw) | (raw > 200.0), 0.0, clip(raw, 0.0, 1.0))", raw=raw, land=land)
    frozen = compute("~land & (float32(ice) >= least)", ice=analysed, land=land, least=ice_threshold(fractional))
    if skin is not None:
        from gpuwm.ingest.soil import seaice_threshold_cells
        cold = seaice_threshold_cells(skin, compute("~land & ~frozen", land=land, frozen=frozen), seaice_threshold,
                                      fallback=water_temperature)
        frozen = compute("frozen | cold", frozen=frozen, cold=cold)
    return compute("where(land, missing, where(frozen, ice, 0.0))", land=land, frozen=frozen, missing=float("nan"),
                   ice=analysed if fractional else 1.0)


def _categories(landuse_attrs):
    attrs = dict(landuse_attrs or {})
    if all(name in attrs for name in ("ISWATER", "ISICE", "ISLAKE")):
        return int(attrs["ISWATER"]), int(attrs["ISICE"]), int(attrs["ISLAKE"])
    return MODIS_CATEGORIES["water"], MODIS_CATEGORIES["ice"], MODIS_CATEGORIES["lake"]


def _coordinates_sha256(grid):
    lat, lon = grid.latlon_mass()
    return _coordinate_digest(lat, lon)


def _coordinate_digest(latitude, longitude):
    """The SHA-256 of both coordinate planes as float32, latitude first."""
    from gpuwm.ingest.host_arrays import contiguous
    digest = hashlib.sha256()
    for plane in (latitude, longitude):
        digest.update(contiguous(_host(plane), np.float32))
    return digest.hexdigest()


def _masks(static, landuse_attrs, shape):
    """Static water and the model's own LAKEMASK (gpuwm/core/landuse.py: LU_INDEX == ISLAKE).

    The planes must never add a lake column the model does not have.
    """
    from gpuwm.ingest.field_formula import compute
    from gpuwm.ingest.host_arrays import integer_categories
    land = compute("land >= 0.5", land=_host(static["LANDMASK"]))
    if land.shape != tuple(shape):
        raise ValueError("the sea temperature series land mask differs from the domain's shape")
    _, _, islake = _categories(landuse_attrs)
    category = integer_categories(_host(static["LU_INDEX"]))
    if category is None:
        raise ValueError("the sea temperature series needs whole land-use categories")
    return land, compute("(category == lake) & ~land", category=category, lake=int(islake), land=land)


def _write_plane(folder, name, values):
    from gpuwm.ingest.host_arrays import contiguous
    from gpuwm.ingest.field_formula import compute
    values = np.asarray(values)
    data = (compute("float32(where(flag, 1.0, 0.0))", flag=values) if values.dtype == np.bool_
            else contiguous(values, np.float32))
    part = folder / (name + ".part")
    part.write_bytes(data)
    os.replace(part, folder / name)
    return {"filename": name, "sha256": hashlib.sha256(data).hexdigest()}


def _write_json(path, document):
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(part, path)


def series_writer(root, exp, times, *, static, landuse_attrs, grid, route: str,
                  water_overlay=None):
    """The writer for the outer domain, or None when the run does not ask for one."""
    if not any(wanted(domain.run) for domain in exp.domains):
        return None
    refuse_unfollowable_nests(exp, route=route)
    if not wanted(exp.root.run):
        raise ValueError(
            f"sst_update = 1 on a nest and not on the outer domain d{int(exp.root.grid_id):02d} ({route}): "
            "a nest follows the outer domain's sea temperature and ice change, so the outer domain "
            "needs it too.  Set sst_update in [shared], where it applies to every domain")
    if water_overlay is not None:
        raise ValueError(
            f"sst_update = 1 with a water-temperature overlay ({route}): the overlay gives the start's "
            "water temperature and the series would take every later time's from the forcing, so the "
            f"run would jump from one to the other at the first update.  Drop the overlay, or {SET_IT_OFF}")
    return SurfaceSeriesWriter(root, exp.root.run, times, grid_id=exp.root.grid_id,
                               run_seconds=exp.run_seconds, static=static,
                               landuse_attrs=landuse_attrs, grid=grid, route=route)


class SurfaceSeriesWriter:
    """Write the outer domain's sea temperature and ice planes as its forcing times are built."""

    def __init__(self, root, cfg, times, *, grid_id, run_seconds, static, landuse_attrs, grid, route):
        from gpuwm.core.landuse import ruc_fractional_seaice, seaice_threshold_of

        self.route = route
        self.grid_id = int(grid_id)
        self.shape = (int(cfg.ny), int(cfg.nx))
        self.times = tuple(times)
        if not self.times:
            raise ValueError("a sea temperature series needs at least the start time")
        offsets = [(t - self.times[0]).total_seconds() for t in self.times]
        if any(b <= a for a, b in zip(offsets, offsets[1:])):
            raise ValueError("sea temperature series times must be ordered and distinct")
        # Each time holds until the next; the last for the rest of the run
        # (to the last forcing time when the run length is not known here)
        # and one forcing interval past its end.
        spans = [int(round(b - a)) for a, b in zip(offsets, offsets[1:])]
        end = offsets[-1] if run_seconds is None else float(run_seconds)
        tail = max(int(round(end - offsets[-1])), 0)
        self.intervals = spans + [tail + (spans[-1] if spans else 3600)]
        self.fractional = bool(ruc_fractional_seaice(cfg))
        self.threshold = float(seaice_threshold_of(cfg))
        self.dir = series_path(root, self.grid_id)
        if self.dir.parent.exists():
            # This folder is this bundle's series alone; a preparation that
            # stopped part-way left it, and the bundle it served is gone.
            shutil.rmtree(self.dir.parent)
        self.dir.mkdir(parents=True)
        from gpuwm.ingest.field_formula import compute
        self.land, lake = _masks(static, landuse_attrs, self.shape)
        iswater, isice, _ = _categories(landuse_attrs)
        self.categories = {"water": iswater, "ice": isice}
        self.coordinates_sha256 = _coordinates_sha256(grid)
        self.water = _write_plane(self.dir, "water.f32", compute("~land", land=self.land))
        self.lake = _write_plane(self.dir, "lake.f32", lake)
        self.schedule = [dict(valid_time=self._stamp(t), interval_seconds=int(s))
                         for t, s in zip(self.times, self.intervals)]
        self.records: dict[int, list[dict]] = {}
        self.with_ice: bool | None = None
        self.lock = threading.Lock()
        self.seconds = 0.0

    @staticmethod
    def _stamp(value):
        return (value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)).isoformat()

    def write(self, index: int, fields, *, water_temperature=None, xice=None):
        """One forcing time.

        ``water_temperature`` is the route's assembled field (the start's
        open water is made from the same); without it, real.exe's per-cell
        fuse.  ``xice`` is the start's own snapped ice for record 0; other
        times snap the forcing's (:func:`snapped_ice`).
        """
        import time

        started = time.perf_counter()
        index = int(index)
        stamp = self._stamp(self.times[index])
        interval = int(self.intervals[index])
        from gpuwm.ingest.field_formula import compute
        sst = _host(fused_water_temperature(fields) if water_temperature is None else water_temperature)
        if sst.shape != self.shape:
            raise ValueError(f"forcing time {index}: water temperature {sst.shape} is not the domain's {self.shape}")
        if xice is not None:
            ice = compute("where(land, missing, ice)", land=self.land, ice=_host(xice), missing=float("nan"))
        else:
            raw = source_ice(fields)
            ice = None if raw is None else snapped_ice(
                raw, self.land, fractional=self.fractional,
                skin=_host(fields["SKINTEMP"]) if "SKINTEMP" in fields else None,
                water_temperature=sst, seaice_threshold=self.threshold)
        # Land and a value no water has are held, not loaded.
        sst = compute(f"where(~land & {_WATER}, sst, missing)", land=self.land, sst=sst, missing=float("nan"))
        rows = [dict(target="SST", mask="ocean", valid_time=stamp, interval_seconds=interval,
                     **_write_plane(self.dir, f"sst-{index:05d}.f32", sst))]
        if ice is not None:
            rows.append(dict(target="SEAICE", mask="ocean", valid_time=stamp, interval_seconds=interval,
                             **_write_plane(self.dir, f"ice-{index:05d}.f32", ice)))
        with self.lock:
            if self.with_ice is None:
                self.with_ice = ice is not None
            elif self.with_ice != (ice is not None):
                raise ValueError(
                    f"forcing time {index}: the forcing carries sea ice at some times and not at others, "
                    "so the ice would hold at one time's edge while the temperature moved on")
            self.records[index] = rows
            self._publish()
        self.seconds += time.perf_counter() - started

    def _publish(self):
        records = [row for index in sorted(self.records) for row in self.records[index]]
        _write_json(self.dir / "manifest.json", dict(
            schema=SCHEMA, time_policy=TIME_POLICY, shape=list(self.shape),
            surface_categories=self.categories, water=self.water, lake=self.lake,
            coordinates_sha256=self.coordinates_sha256, schedule=self.schedule,
            producer=dict(kind=KIND, route=self.route, fractional_seaice=int(self.fractional),
                          seaice_threshold=self.threshold),
            records=records))

    @property
    def written(self) -> int:
        return len(self.records)


def _nest_chain(exp, domain):
    """(i_parent_start, j_parent_start, ratio) from ``domain`` up to the outer domain's child."""
    by_id = {int(d.grid_id): d for d in exp.domains}
    chain = []
    current = domain
    while int(current.parent_id) != 0:
        chain.append([int(current.i_parent_start), int(current.j_parent_start),
                      int(current.parent_grid_ratio)])
        current = by_id[int(current.parent_id)]
    if int(current.grid_id) != int(exp.root.grid_id):
        raise ValueError(f"d{int(domain.grid_id):02d} does not descend from the outer domain")
    return chain


def write_nest_link(prepared_root, exp, domain, *, grid, static, landuse_attrs) -> Path:
    """A nest's link to the outer domain's series: its masks, grid and place in the outer grid."""
    refuse_unfollowable_nests(exp, route="forecast", only=domain)
    cfg = domain.run
    shape = (int(cfg.ny), int(cfg.nx))
    folder = series_path(prepared_root, domain.grid_id)
    folder.mkdir(parents=True, exist_ok=True)
    from gpuwm.ingest.field_formula import compute
    land, lake = _masks(static, landuse_attrs, shape)
    link = folder / "manifest.json"
    _write_json(link, dict(
        schema=NEST_SCHEMA, time_policy=TIME_POLICY, shape=list(shape),
        outer=f"../d{int(exp.root.grid_id):02d}/manifest.json",
        chain=_nest_chain(exp, domain), coordinates_sha256=_coordinates_sha256(grid),
        water=_write_plane(folder, "water.f32", compute("~land", land=land)),
        lake=_write_plane(folder, "lake.f32", lake)))
    return link


#: The in-process route's series (gpuwm/runtime.py prepare_real_case): the
#: forecast runs in the process that prepared it, so the series lives in a
#: folder of this process, removed when it exits, found again by the start
#: time and the outer grid.
_RUNTIME: dict = {}


def _runtime_key(start_time, cfg):
    stamp = start_time if start_time.tzinfo is not None else start_time.replace(tzinfo=timezone.utc)
    return (stamp.isoformat(), int(cfg.nx), float(cfg.dx))


def runtime_series_root(start_time, cfg) -> Path:
    """This process's series root for an in-process preparation, made on first use."""
    import atexit
    import tempfile

    key = _runtime_key(start_time, cfg)
    if key not in _RUNTIME:
        base = Path.home() / ".gpuwm" / "cache" / "surface-series"
        base.mkdir(parents=True, exist_ok=True)
        for old in base.glob("*-*"):
            # Folders of processes that died before their exit removed them.
            pid = old.name.split("-", 1)[0]
            if pid.isdigit() and int(pid) != os.getpid() and not _alive(int(pid)):
                shutil.rmtree(old, ignore_errors=True)
        folder = Path(tempfile.mkdtemp(prefix=f"{os.getpid()}-", dir=base))
        atexit.register(shutil.rmtree, folder, True)
        _RUNTIME[key] = folder / "case"
    return _RUNTIME[key]


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def runtime_writer(cfg, times, *, start_time, static, landuse_attrs, grid, grid_id, route):
    """The in-process route's writer for its outer domain, or None when it does not ask for one."""
    if not wanted(cfg):
        return None
    return SurfaceSeriesWriter(runtime_series_root(start_time, cfg), cfg, times, grid_id=grid_id,
                               run_seconds=None, static=static, landuse_attrs=landuse_attrs,
                               grid=grid, route=route)


def bind_runtime_series(cfg, start_time, *, grid_id, outer_cfg=None, exp=None, grid=None,
                        static=None, landuse_attrs=None):
    """The in-process route's ``cfg`` with its series bound (:func:`bind_prepared_series`)."""
    if not wanted(cfg):
        return cfg
    outer = cfg if outer_cfg is None else outer_cfg
    root = _RUNTIME.get(_runtime_key(start_time, outer))
    where = f"d{int(grid_id):02d}"
    if root is None:
        raise ValueError(
            f"sst_update = 1 on {where}: this preparation wrote no sea temperature series in this process "
            f"(the {' and '.join(SERIES_SOURCES).upper()} preparations write one as they build the forcing "
            f"times).  Name a manifest in surface_analysis, or {SET_IT_OFF}")
    if outer_cfg is None and int(cfg.ny) != int(json.loads(
            manifest_path(root, grid_id).read_text(encoding="utf-8"))["shape"][0]):
        raise ValueError(
            f"sst_update = 1 on {where} prepared in row windows: the sea temperature series holds "
            f"whole-domain planes and a window does not read part of one yet.  {SET_IT_OFF}")
    if exp is None:
        return replace(cfg, surface_analysis=str(manifest_path(root, grid_id).resolve()))
    return bind_prepared_series(cfg, root, grid_id, exp=exp, grid=grid, static=static,
                                landuse_attrs=landuse_attrs)


def bind_prepared_series(cfg, prepared_root, grid_id: int, *, exp, grid=None, static=None,
                         landuse_attrs=None, sliced=False):
    """``cfg`` with ``surface_analysis`` naming its bundle's series, when it asks for one.

    A domain with ``sst_update = 1`` and no manifest of its own reads the
    series its preparation wrote (:class:`SurfaceSeriesWriter`); a nest
    reads the outer domain's through its link (:func:`write_nest_link`).
    Refused by name: a bundle prepared without the series, and a domain
    split into row slabs over cards, whose planes are the whole domain's.
    """
    if not wanted(cfg):
        return cfg
    where = f"d{int(grid_id):02d}"
    outer = manifest_path(prepared_root, exp.root.grid_id)
    if not outer.is_file():
        raise ValueError(
            f"sst_update = 1 on {where} reads the sea temperature series the preparation writes beside the "
            f"bundle ({outer}), and there is none: the bundle was prepared by a route that does not write "
            f"one (the {' and '.join(SERIES_SOURCES).upper()} preparations do), or the folder did not travel "
            f"with it.  Prepare it again, name a manifest in surface_analysis, or {SET_IT_OFF}")
    if sliced:
        raise ValueError(
            f"sst_update = 1 on {where} with the domain split over cards: the sea temperature series holds "
            f"whole-domain planes and a slab does not read part of one yet.  Run it on one card, or {SET_IT_OFF}")
    if int(grid_id) == int(exp.root.grid_id):
        return replace(cfg, surface_analysis=str(outer.resolve()))
    if grid is None or static is None:
        raise ValueError(f"sst_update = 1 on nest {where}: the door gave no grid or statics to place it with")
    domain = next(d for d in exp.domains if int(d.grid_id) == int(grid_id))
    link = write_nest_link(prepared_root, exp, domain, grid=grid, static=static,
                           landuse_attrs=landuse_attrs)
    return replace(cfg, surface_analysis=str(link.resolve()))


class _OuterToNest:
    """Bilinear interpolation from the outer grid to a nest's mass points, over finite values only, in Rust."""

    def __init__(self, chain, shape, outer_shape):
        # The nest's points in outer rows and columns: one line each way, not a field.
        lines = []
        for size, corner, last in ((shape[0], 1, outer_shape[0] - 1), (shape[1], 0, outer_shape[1] - 1)):
            line = [float(place) for place in range(size)]
            # A child's first staggered corner sits on its parent's
            # (i_parent_start, j_parent_start) corner: mass point i of the child
            # is parent mass coordinate (ips - 1) + (i + 0.5) / ratio - 0.5.
            for link in chain:
                line = [(link[corner] - 1) + (place + 0.5) / link[2] - 0.5 for place in line]
            lines.append([min(max(place, 0.0), float(last)) for place in line])
        self.outer_shape = tuple(outer_shape)
        self.rows, self.columns = (np.array(line) for line in lines)
        self.shape = tuple(shape)

    def __call__(self, plane):
        from gpuwm.ingest.field_formula import compute
        from gpuwm.ingest.host_arrays import how_many, nearest_points, put_flagged
        from gpuwm.ingest.lake_state import sample_field
        plane = _host(plane)
        row, column = np.broadcast_to(self.rows[:, None], self.shape), np.broadcast_to(self.columns, self.shape)
        out = sample_field(np.arange(self.outer_shape[0], dtype=np.float64),
                           np.arange(self.outer_shape[1], dtype=np.float64), plane, row, column)
        missing = compute("~isfinite(out)", out=out)
        if how_many(out, "finite") < out.size and how_many(plane, "finite"):
            # No water at the four corners: the nearest outer water cell within reach.
            water = np.argwhere(compute("isfinite(plane)", plane=plane))
            wanting = np.argwhere(missing)
            asked = np.stack([np.rint(self.rows)[wanting[:, 0]], np.rint(self.columns)[wanting[:, 1]]], axis=1)
            _, which = nearest_points(water, asked, reach=NEST_REACH_CELLS + 0.1)   # whole cells: 4 is in, 4.12 is not
            found = which[:, 0] < len(water)
            filled = np.full(len(asked), np.nan)
            filled[found] = plane[tuple(water[which[found, 0]].T)]
            put_flagged(out, missing, filled)
        return out


def nested_series(link, *, shape, start_time, cfg, latitude, longitude, start_sst, start_xice):
    """The nest's :class:`gpuwm.surface_analysis.SurfaceAnalysis`, made from the outer domain's series."""
    from gpuwm.ingest.field_formula import compute
    from gpuwm.ingest.host_arrays import contiguous
    from gpuwm.surface_analysis import SurfaceAnalysis, _instant, _read_plane, _series_identity

    class NestedSeries(SurfaceAnalysis):
        """Each outer record's change since the start, interpolated and added to the nest's own start.

        Open water at the start takes its start temperature plus the outer
        domain's change; water that starts under ice takes the outer
        domain's temperature itself (its start value is the ice's skin).
        The ice fraction is the nest's start fraction plus the outer change,
        snapped as the start's.  Record 0 is therefore the nest's start.
        """

        def __init__(self):
            import cupy as cp

            self.path = Path(link).resolve()
            self.link = json.loads(self.path.read_text(encoding="utf-8"))
            if self.link.get("schema") != NEST_SCHEMA:
                raise ValueError("a nested sea temperature series needs its gpuwm-surface-nest-v1 link")
            if list(shape) != self.link["shape"]:
                raise ValueError("nested surface series shape differs from the nest")
            if _coordinate_digest(latitude, longitude) != self.link["coordinates_sha256"]:
                raise ValueError("nested surface series coordinates differ from the nest")
            self.outer = (self.path.parent / self.link["outer"]).resolve()
            raw = self.outer.read_bytes()
            self.raw_sha256 = hashlib.sha256(raw).hexdigest()
            self.document = json.loads(raw.decode("utf-8"))
            if "schedule" not in self.document:
                raise ValueError("a nest follows a series written by its preparation, which declares a schedule")
            self.growing = True
            self.shape = tuple(shape)
            self.outer_shape = tuple(self.document["shape"])
            self.sha256 = hashlib.sha256(
                (_series_identity(self.document) + json.dumps(self.link, sort_keys=True)).encode()).hexdigest()
            self.start = _instant(start_time)
            self.cfg = cfg
            self.categories = self.document["surface_categories"]
            self.water = _read_plane(self.path.parent, self.link["water"], self.shape)
            self.lake = _read_plane(self.path.parent, self.link["lake"], self.shape)
            self.fractional = bool(int(self.document["producer"].get("fractional_seaice", 0)))
            self.start_sst = _host(start_sst)
            self.start_xice = _host(start_xice)
            self.open_start = compute("(water > 0.5) & (float32(ice) < least)", water=self.water,
                                      ice=self.start_xice, least=ice_threshold(self.fractional))
            self.interpolate = _OuterToNest(self.link["chain"], self.shape, self.outer_shape)
            self.base = {}
            self.records = []
            self.planes = {}
            self.held = {}
            self.events = []
            self.device = (cp.asarray(self.water), cp.asarray(self.lake))
            self.uploaded = cp.empty(self.shape, dtype=cp.float32)
            for row in self.document["records"]:
                self._take(row)
            from gpuwm.surface_analysis import selected_records
            selected_records(self.records, self.start)
            self.next_update = self.start

        def _take(self, row):
            self._check_row(row)
            outer = _host(_read_plane(self.outer.parent, row, self.outer_shape))
            target = row["target"]
            if target not in self.base:
                if _instant(row["valid_time"]) != _instant(self.document["schedule"][0]["valid_time"]):
                    raise ValueError("the outer series' first record of each field is its start")
                self.base[target] = outer
            change = self.interpolate(compute("now - start", now=outer, start=self.base[target]))
            change = compute("where(isfinite(change), change, 0.0)", change=change)
            if target == "SST":
                plane = compute("where(open, start + change, now)", open=self.open_start, start=self.start_sst,
                                change=change, now=self.interpolate(outer))
                plane = compute(f"where((water >= 0.5) & {_WATER}, sst, missing)", water=self.water, sst=plane,
                                missing=float("nan"))
            elif target == "SEAICE":
                plane = compute("clip(start + change, 0.0, 1.0)", start=self.start_xice, change=change)
                plane = compute("where(water < 0.5, missing, where(float32(ice) >= least, kept, 0.0))",
                                water=self.water, ice=plane, least=ice_threshold(self.fractional),
                                kept=plane if self.fractional else 1.0, missing=float("nan"))
            else:
                raise ValueError(f"a nest does not follow the outer series' {target}")
            import cupy as cp
            data = contiguous(plane, np.float32)
            memory = cp.cuda.alloc_pinned_memory(data.nbytes)
            host = np.frombuffer(memory, dtype="<f4", count=data.size).reshape(self.shape)
            np.copyto(host, data)
            self.planes[row["filename"]] = (memory, host)
            self.records.append(row)

        def refresh(self):
            raw = self.outer.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if digest == self.raw_sha256:
                return
            document = json.loads(raw.decode("utf-8"))
            if _series_identity(document) != _series_identity(self.document):
                raise ValueError("the outer domain's sea temperature series changed its grid, masks or schedule")
            known = {row["filename"]: row for row in self.records}
            for row in document["records"]:
                if row["filename"] in known:
                    if known[row["filename"]] != row:
                        raise ValueError("the outer domain's series rewrote a record it had published")
                    continue
                self._take(row)
            self.document = document
            self.raw_sha256 = digest

    return NestedSeries()

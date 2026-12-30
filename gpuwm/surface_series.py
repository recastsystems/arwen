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
from functools import lru_cache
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


def goes_on_from_its_state(exp, domain) -> bool:
    """Whether a nest follows the outer domain from the sea it holds, record by record, not from its start input.

    A nest that moves, or is born from its parent during the run, has no start values of its own on the grid it
    stands on; nor has a nest below one.
    """
    movers = {int(d.grid_id) for d in exp.domains
              if getattr(d, "spawn", None) is not None or getattr(d, "follow", None) is not None}
    table = getattr(exp, "relocation", None)
    if getattr(table, "enabled", False):
        if getattr(table, "follow", None) is not None or getattr(table, "moves", None):
            movers.add(int(table.grid_id))
        if getattr(table, "containment", None) is not None:      # a nest above slides to keep the mover inside
            movers.update(int(d.grid_id) for d in exp.domains)
    by_id = {int(d.grid_id): d for d in exp.domains}
    while domain is not None and int(domain.parent_id) != 0:
        if int(domain.grid_id) in movers:
            return True
        domain = by_id.get(int(domain.parent_id))
    return False


def later_start(exp, domain):
    """The start of a nest that starts after the run, or None."""
    given = getattr(exp, "domain_start_time", None)
    start = getattr(domain, "start_time", None) if given is None else given(domain.grid_id)
    return None if start is None or start == exp.start_time else start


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
                seaice_threshold: float = 100.0, floor: float = 0.0):
    """real.exe's sea-ice fraction on water, as gpuwm/ingest/soil.py makes the start's.

    GRIB flag values above 200 are no ice (module_soil_pre.F:95-100);
    fractional sea ice keeps a fraction at or above 0.02 (compared in
    float32, as the surface driver classifies it) and zeroes the rest; the
    binary arm snaps at 0.5 to 0 or 1.  Open water whose skin is below
    ``seaice_threshold`` becomes ice (1, or its fraction under fractional
    sea ice), as at the start.  ``floor`` is the least fraction of an ice cell
    (``ice_fraction_floor_of``).  Land is NaN, so the load leaves it alone.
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
                   ice=compute("maximum(ice, least)", ice=analysed, least=floor) if fractional and floor else
                   analysed if fractional else 1.0)


def least_ice(plane, document, cfg):
    """A record's ice of a series this package wrote, no fraction below the run's least (``ice_fraction_floor_of``).

    A series written before 3.1.4 holds the fractions of the analysis; one written since is left as it is.
    """
    from gpuwm.core.landuse import ice_fraction_floor_of
    from gpuwm.ingest.field_formula import compute
    least = ice_fraction_floor_of(cfg)
    if not least or (document.get("producer") or {}).get("kind") != KIND:
        return plane
    return compute("where(ice > 0.0, maximum(ice, least), ice)", ice=plane, least=least, dtype=np.float32)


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
        from gpuwm.core.landuse import ice_fraction_floor_of, ruc_fractional_seaice, seaice_threshold_of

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
        self.floor = ice_fraction_floor_of(cfg)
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
        self.lake_cells = lake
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
        # Forcing without a sea-ice record holds the start's ice, so the start loads none either.  Breakage: an ERA5
        # file without ice stopped every sst_update = 1 run at its start (29 Dec 2026).
        if xice is not None and not (self.with_ice is False and source_ice(fields) is None):
            ice = compute("where(land, missing, ice)", land=self.land, ice=_host(xice), missing=float("nan"))
        else:
            raw = source_ice(fields)
            ice = None if raw is None else snapped_ice(
                raw, self.land, fractional=self.fractional,
                skin=_host(fields["SKINTEMP"]) if "SKINTEMP" in fields else None,
                water_temperature=sst, seaice_threshold=self.threshold, floor=self.floor)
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

    def start_sst(self, sst, *, skin, xice):
        """The start's SST carrier, with the start's own water temperature on every open lake cell.

        The series holds no lake value, and the update sets the skin of all open water from the SST carrier each step
        (gpuwm/core/kernels/surface_analysis.cu).  ERA5 has an SST on the large lakes beside its lake model's water,
        from which the start's lakes are made; left in the carrier, it replaced them at the first step.
        """
        from gpuwm.ingest.field_formula import compute
        dtype, sst = sst.dtype, _host(sst)
        return compute("where(lake & (ice <= 0.0), skin, sst)", lake=self.lake_cells, ice=_host(xice), skin=_host(skin),
                       sst=sst, dtype=dtype)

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


def make_followable(manifest, *, fractional) -> None:
    """The outer domain's records of WRF's own files (wrflowinp, met_em), in place, with what a nest that moves
    follows them by: the times they are for and whether their ice is a fraction.  The folder their files lie in is no
    part of what they are, so a run carried on from a copy elsewhere is the same run."""
    path = Path(manifest)
    document = json.loads(path.read_text(encoding="utf-8"))
    if "schedule" in document:
        return
    times = {row["valid_time"]: int(row["interval_seconds"]) for row in document["records"]}
    document["schedule"] = [dict(valid_time=at, interval_seconds=times[at]) for at in sorted(times)]
    document["inputs"] = [{**row, "path": Path(row["path"]).name} for row in document.get("inputs", ())]
    document["producer"] = {**document.get("producer", {}), "fractional_seaice": int(bool(fractional))}
    _write_json(path, document)


def bind_to_the_run(manifest, latitude, longitude) -> None:
    """Records made from met_em files, in place, as the run's own.

    metgrid's files hold geogrid's coordinates, computed in single precision and up to some metres from the run's.  The
    records are bound to the file's, byte for byte, so every run from such files was refused as standing on another
    grid.  The met_em door calls this once it has held the file's coordinates against the run's.  The folder the records
    were made in goes too: it is part of their identity, and a run carried on in another folder was refused.
    """
    path = Path(manifest)
    document = json.loads(path.read_text(encoding="utf-8"))
    own = {**document, "coordinates_sha256": _coordinate_digest(latitude, longitude),
           "inputs": [{**row, "path": Path(row["path"]).name} for row in document["inputs"]]}
    if own != document:
        _write_json(path, own)


def write_nest_link(prepared_root, exp, domain, *, grid, static, landuse_attrs, outer=None, coordinates=None) -> Path:
    """A nest's link to the outer domain's series: its masks, grid and place in the outer grid.

    ``outer`` names a manifest that does not lie beside the bundle; ``coordinates`` are the latitudes and longitudes
    the nest's own file holds, where they are not made from ``grid``.
    """
    cfg = domain.run
    shape = (int(cfg.ny), int(cfg.nx))
    folder = series_path(prepared_root, domain.grid_id)
    folder.mkdir(parents=True, exist_ok=True)
    from gpuwm.ingest.field_formula import compute
    land, lake = _masks(static, landuse_attrs, shape)
    link = folder / "manifest.json"
    start = later_start(exp, domain)
    _write_json(link, dict(
        **({"follows": "from-its-state"} if goes_on_from_its_state(exp, domain) else {}),
        **({} if start is None else {"starts": SurfaceSeriesWriter._stamp(start)}),

        schema=NEST_SCHEMA, time_policy=TIME_POLICY, shape=list(shape),
        outer=(f"../d{int(exp.root.grid_id):02d}/manifest.json" if outer is None
               else Path(os.path.relpath(Path(outer).resolve(), folder.resolve())).as_posix()),
        chain=_nest_chain(exp, domain),
        coordinates_sha256=_coordinates_sha256(grid) if coordinates is None else _coordinate_digest(*coordinates),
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
    if exp is None:
        return replace(cfg, surface_analysis=str(manifest_path(root, grid_id).resolve()))
    return bind_prepared_series(cfg, root, grid_id, exp=exp, grid=grid, static=static,
                                landuse_attrs=landuse_attrs)


def bind_prepared_series(cfg, prepared_root, grid_id: int, *, exp, grid=None, static=None,
                         landuse_attrs=None):
    """``cfg`` with ``surface_analysis`` naming its bundle's series, when it asks for one.

    A domain with ``sst_update = 1`` and no manifest of its own reads the
    series its preparation wrote (:class:`SurfaceSeriesWriter`); a nest
    reads the outer domain's through its link (:func:`write_nest_link`).
    ``grid`` and ``static`` are the whole domain's, also where its physics is
    initialized a slab of rows at a time.  Refused by name: a bundle prepared
    without the series.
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


def nested_series(link, *, shape, start_time, cfg, latitude, longitude, start_sst, start_xice, whole=True):
    """The nest's :class:`gpuwm.surface_analysis.SurfaceAnalysis`, made from the outer domain's series."""
    path = Path(link).resolve()
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("schema") != NEST_SCHEMA:
        raise ValueError("a nested sea temperature series needs its gpuwm-surface-nest-v1 link")
    if list(shape) != document["shape"]:
        raise ValueError("nested surface series shape differs from the nest")
    if _coordinate_digest(latitude, longitude) != document["coordinates_sha256"]:
        raise ValueError("nested surface series coordinates differ from the nest")
    from gpuwm.surface_analysis import _read_plane
    masks = {name: _read_plane(path.parent, document[name], tuple(shape)) for name in ("water", "lake")}
    given = dict(outer=(path.parent / document["outer"]).resolve(), start_time=start_time, cfg=cfg, whole=whole, **masks)
    if document.get("follows"):
        return _nest_classes().FollowedSeries(document, **given)
    return _nest_classes().NestedSeries(document, start_sst=_host(start_sst), start_xice=_host(start_xice), **given)


def followed_series(exp, model, child, parent_node, *, static, landuse_attrs, whole=True):
    """The updates of a nest that is being rebuilt where it now stands: it moved, or is born, or goes on from a
    checkpoint at another place than its start's.  None where it asks for none, or reads a manifest of its own.

    ``child`` and ``static`` are the whole nest's, also when it is rebuilt in parts (gpuwm/core/sea_windows.py).
    """
    cfg = child.run
    if not wanted(cfg):
        return None
    from gpuwm.core.streamed_state import callable_state
    from gpuwm.ingest.field_formula import compute
    from gpuwm.ingest.host_arrays import contiguous
    root = parent_node
    chain = [child]
    while root.parent is not None:
        chain.append(root.cfg)
        root = root.parent
    outer = getattr(getattr(callable_state(root.state), "physics", None), "surface_analysis", None)
    if outer is None:
        raise ValueError(f"sst_update = 1 on nest d{int(child.grid_id):02d} and not on the outer domain: a nest follows "
                         f"the outer domain's sea temperature and ice change.  Set it in [shared], or {SET_IT_OFF}")
    shape = (int(cfg.ny), int(cfg.nx))
    land, lake = _masks(static, landuse_attrs, shape)
    masks = {name: contiguous(compute("float32(where(flag, 1.0, 0.0))", flag=flag), np.float32)
             for name, flag in (("water", ~land), ("lake", lake))}
    link = dict(schema=NEST_SCHEMA, shape=list(shape), follows="from-its-state",
                chain=[[int(d.i_parent_start), int(d.j_parent_start), int(d.parent_grid_ratio)] for d in chain],
                **{name: {"sha256": hashlib.sha256(plane).hexdigest()} for name, plane in masks.items()})
    start = later_start(exp, child) if getattr(child, "spawn", None) is None else None
    if start is not None:
        link["starts"] = SurfaceSeriesWriter._stamp(start)
    series = _nest_classes().FollowedSeries(link, outer=Path(outer.path), start_time=exp.start_time, cfg=cfg,
                                            whole=whole, **masks)
    series.carry_member_offset(outer.member_offset)
    return series


def followed_in_parts(exp, model, child, parent_node, *, static, landuse_attrs):
    """:func:`followed_series` for a nest that is rebuilt a slab at a time, or None."""
    from gpuwm.core.sea_windows import DomainSea
    series = followed_series(exp, model, child, parent_node, static=static, landuse_attrs=landuse_attrs, whole=False)
    return None if series is None else DomainSea(series)


@lru_cache(maxsize=1)
def _nest_classes():
    """The two ways a nest follows the outer domain's records."""
    from types import SimpleNamespace

    from gpuwm.ingest.field_formula import compute
    from gpuwm.ingest.host_arrays import contiguous
    from gpuwm.surface_analysis import (
        SurfaceAnalysis, _instant, _read_plane, _series_identity, load_record, follow_records, selected_records)

    class OuterRecords(SurfaceAnalysis):
        """What both share: the outer domain's records, and where the nest stands in its grid."""

        def __init__(self, link, *, outer, start_time, cfg, water, lake, whole):
            self.link, self.outer = link, outer
            raw = self.outer.read_bytes()
            self.raw_sha256 = hashlib.sha256(raw).hexdigest()
            self.document = json.loads(raw.decode("utf-8"))
            if "schedule" not in self.document:
                raise ValueError("a nest follows a series written by its preparation, which declares a schedule")
            self.growing = True
            self.shape = tuple(link["shape"])
            self.outer_shape = tuple(self.document["shape"])
            self.sha256 = self._identify(self.document)
            self.start = _instant(start_time)
            self.cfg = cfg
            self.categories = self.document["surface_categories"]
            self.water, self.lake = water, lake
            self.fractional = bool(int(self.document["producer"].get("fractional_seaice", 0)))
            # WRF's own files hold a value over land too; a nest's sea follows the outer domain's water alone.
            self.outer_water = (_read_plane(self.outer.parent, self.document["water"], self.outer_shape)
                                if "water" in self.document else None)
            self.interpolate = _OuterToNest(link["chain"], self.shape, self.outer_shape)
            # The nest's own start, and the time whose record its start values are.
            self.starts = _instant(link["starts"]) if "starts" in link else self.start
            self.first = max(at for at in self._times() if at <= max(self.starts, self._times()[0]))
            self.records = []
            self._begin(whole)

        def _times(self):
            return [_instant(row["valid_time"]) for row in self.document["schedule"]]

        def _take_all(self):
            for row in self.document["records"]:
                self._take(row)
            if self.first <= self.start:
                selected_records(self.records, self.start)

        def _take(self, row):
            self._check_row(row)
            if row["target"] not in ("SST", "SEAICE"):
                if self.link.get("follows"):
                    return                      # wrflowinp's plants and albedo: the ground a nest reaches has its own
                raise ValueError(f"a nest does not follow the outer series' {row['target']}")
            self.records.append(row)

        def _outer(self, row):
            plane = _host(_read_plane(self.outer.parent, row, self.outer_shape))
            if self.outer_water is not None:
                plane = contiguous(compute("float32(where(water > 0.5, plane, missing))", water=self.outer_water,
                                           plane=plane, missing=float("nan")), np.float32)
            return least_ice(plane, self.document, self.cfg) if row["target"] == "SEAICE" else plane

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
                if _instant(row["valid_time"]) < self.first:
                    continue
                if row["filename"] in known:
                    if known[row["filename"]] != row:
                        raise ValueError("the outer domain's series rewrote a record it had published")
                    continue
                self._take(row)
            self.document = document
            self.raw_sha256 = digest

    class NestedSeries(OuterRecords):
        """Each outer record's change since the nest's start, interpolated and added to the nest's own start.

        Open water at the start takes its start temperature plus the outer
        domain's change; water that starts under ice takes the outer
        domain's temperature itself (its start value is the ice's skin).
        The ice fraction is the nest's start fraction plus the outer change,
        snapped as the start's.  The first record is therefore the nest's start.
        """

        def __init__(self, link, *, start_sst, start_xice, **given):
            super().__init__(link, **given)
            self.start_sst, self.start_xice = start_sst, start_xice
            self.open_start = compute("(water > 0.5) & (float32(ice) < least)", water=self.water,
                                      ice=self.start_xice, least=ice_threshold(self.fractional))
            self.base = {}
            self._take_all()

        def _identify(self, document):
            return hashlib.sha256(
                (_series_identity(document) + json.dumps(self.link, sort_keys=True)).encode()).hexdigest()

        def _take(self, row):
            when, target = _instant(row["valid_time"]), row["target"]
            if when < self.first:
                return                          # before the nest's start
            if target not in self.base:
                self._check_row(row)
                if when != self.first:
                    raise ValueError("the outer series' first record of each field is the nest's start")
                self.base[target] = self._outer(row)
            super()._take(row)
            self._pin(row)

        def _made(self, row):
            outer, target = self._outer(row), row["target"]
            change = self.interpolate(compute("now - start", now=outer, start=self.base[target]))
            change = compute("where(isfinite(change), change, 0.0)", change=change)
            if target == "SST":
                plane = compute("where(open, start + change, now)", open=self.open_start, start=self.start_sst,
                                change=change, now=self.interpolate(outer))
                plane = compute(f"where((water >= 0.5) & {_WATER}, sst, missing)", water=self.water, sst=plane,
                                missing=float("nan"))
            else:
                plane = compute("clip(start + change, 0.0, 1.0)", start=self.start_xice, change=change)
                plane = compute("where(water < 0.5, missing, where(float32(ice) >= least, kept, 0.0))",
                                water=self.water, ice=plane, least=ice_threshold(self.fractional),
                                kept=plane if self.fractional else 1.0, missing=float("nan"))
            return contiguous(plane, np.float32)

    class FollowedSeries(OuterRecords):
        """A nest that moves, or is born during the run, goes on from the sea it holds.

        Its fields already hold the record that stood at its last step: they came from its start input, from its
        parent at its birth, from the ground it left at a move, or from a checkpoint.  Each new record adds the outer
        domain's change from that one, interpolated to where the nest stands now.  Water under ice takes the outer
        temperature itself.  The ice fraction keeps its difference from the outer domain's as the nest would have
        taken it, so a cell without one stays without one.
        """

        def __init__(self, link, **given):
            super().__init__(link, **given)
            self.holds = self.opened_offset = None
            self.next_planes = {}
            self._take_all()

        def _identify(self, document):
            # The same for a nest at its first place and one that came back to it.
            place = dict(chain=self.link["chain"], shape=self.link["shape"], starts=self.link.get("starts"),
                         masks=[self.link[name]["sha256"] for name in ("water", "lake")])
            return hashlib.sha256((_series_identity(document) + json.dumps(place, sort_keys=True)).encode()).hexdigest()

        def _pin(self, row):
            pass

        def _held_at(self, instant):
            """The time of the record the nest's fields hold before their step at ``instant``.

            Every forcing time is a step's start, and the step that starts there loads its record: before it the
            fields hold the one before.  A nest's own start input holds the record of its start.
            """
            earlier = [at for at in self._times() if at < instant]
            return max([self.first, *earlier])

        def _row(self, target, when):
            for row in self.records:
                if row["target"] == target and _instant(row["valid_time"]) == when:
                    return row
            return None

        def due(self, elapsed_seconds):
            instant = self.start + float(elapsed_seconds)
            if self.asked is None or instant < self.asked:
                self.holds = self._held_at(instant)
            self.asked = instant
            now = max([self._times()[0], *(at for at in self._times() if at <= instant)])
            if now == self.holds:
                return []
            self.refresh()
            loads = []
            for target in ("SST", "SEAICE"):
                new, old = self._row(target, now), self._row(target, self.holds)
                if new is None and (target == "SST" or old is not None):
                    raise ValueError(f"the sea temperature series in {self.outer.parent} holds no record for this time; "
                                     "its preparation stopped before writing it")
                if new is None:
                    continue                    # a forcing without sea ice
                self.next_planes[target] = self._change(target, self._outer(new), self._outer(old))
                loads.append(new)
                self.events.append({"elapsed_seconds": float(elapsed_seconds), "manifest_sha256": self.sha256, **new})
            self.holds = now
            return loads

        def _change(self, target, now, held):
            """What :meth:`on_card` needs of one new record, on the nest's grid."""
            there = self.interpolate(now)
            if target == "SST":
                change = self.interpolate(compute("now - held", now=now, held=held))
                planes = compute("where(isfinite(change), change, 0.0)", change=change), there
            else:
                planes = there, self._snapped(self.interpolate(held))
            return tuple(contiguous(plane, np.float32) for plane in planes)

        def _snapped(self, ice):
            return compute("where(float32(ice) >= least, kept, 0.0)", ice=ice, least=ice_threshold(self.fractional),
                           kept=ice if self.fractional else 1.0)

        def host_planes(self, row):
            return self.next_planes[row["target"]]

        def carry_member_offset(self, offset):
            # The nest's water already holds it; only water that comes out from under ice has to take it.
            self.opened_offset = offset

        def on_card(self, row, planes, fields, masks):
            """The record on the nest's own water.  Land keeps what it holds, whatever mask the outer files' rows name:
            ice laid on a land cell made water of it when the ice went.
            """
            import cupy as cp
            return cp.where(masks[0] > .5, self._on_water(row, planes, fields, masks), cp.float32(cp.nan))

        def _on_water(self, row, planes, fields, masks):
            import cupy as cp
            least = cp.float32(ice_threshold(self.fractional))
            if row["target"] == "SST":
                change, there = planes
                return cp.where(fields["xice"] < least, fields["sst"] + change, there)
            there, held = planes
            mine = fields["xice"]
            if not self.fractional:
                # A nest born over an ice edge holds the fractions its parent's cells gave it, and ``held`` is whole ice
                # or open water: 0.67 lost its ice at the next record and 0.33 froze.
                mine = cp.where(mine >= least, cp.float32(1.0), cp.float32(0.0))
            ice = cp.clip(there + (mine - held), cp.float32(0.0), cp.float32(1.0))
            ice = cp.where(ice >= least, ice if self.fractional else cp.float32(1.0), cp.float32(0.0))
            if self.opened_offset is not None:
                offset = cp.float32(cp.asnumpy(self.opened_offset).reshape(-1)[0])
                opened = (masks[0] > .5) & (masks[1] < .5) & cp.isfinite(there) & (fields["xice"] >= least) & (ice < least)
                fields["sst"][...] = cp.where(opened, fields["sst"] + offset, fields["sst"])
            return cp.where(cp.isfinite(there), ice, there)

        def advance(self, fields, elapsed_seconds):
            import cupy as cp
            for row in self.due(elapsed_seconds):
                values = self.on_card(row, [cp.asarray(whole) for whole in self.host_planes(row)], fields, self.device)
                load_record(row, values, self.device, fields, self.cfg)
            follow_records(fields, self.cfg, self.categories)

    return SimpleNamespace(NestedSeries=NestedSeries, FollowedSeries=FollowedSeries)

"""``gpuwm fetch --prefetch CONFIG``: download, all at once, every large
first-use file a configuration's preparation will read.

Why: on a rented machine the card waits while preparation downloads its
files one after another.  On 3 Dec 2026 the 200 m domain's static build
sat on one core waiting for a 2.28 GB land-cover file while 127 cores and
the card did nothing.  This form starts every download the configuration
needs side by side, before the card is wanted, and prints what it fetched,
how big, how long and how fast.

What it covers (the static, terrain, geography and table doors):

* geography: the WPS_GEOG datasets and published static files the
  configuration reads (the same plan as ``gpuwm fetch-geog --config``);
* the lookup tables its physics reads (``gpuwm fetch-tables CONFIG``);
* WRF's monthly aerosol climatology (``gpuwm fetch-tables --wif``) when a
  domain runs aerosol-aware Thompson with external boundaries, the default
  suite finer than 4 km;
* the observed files the start reads beside its forcing (:mod:`gpuwm.start_beside`),
  where ``[fetch]`` names the source: HRRR's soil, the day's snow analysis with
  the hours that carry it to the start, the day's ice map;
* for each domain the ``[static.highres]`` overlay reaches: its terrain
  tiles, its land-cover file and its SoilGrids windows, into the same
  cache the run reads them from.

The land-cover file comes whole (2.28 GB, checked against its pinned sums):
programs that call this command look for ``CGLC_MODIS_LCZ.tif`` in the cache
afterwards, and a computer that goes offline then has every region.  A run
itself loads only the blocks under its domains.

Forcing (the analyses and boundaries) is not part of it: it is named by
``[case_data] forcing`` or fetched with ``gpuwm fetch --source ...``.

``--only terrain,landcover,soil`` loads just those kinds, one kind after the
other in the order named (the words are :data:`KINDS`), so that what a nest
cannot do without comes first; without it everything starts side by side.
Named there, ``landcover`` is the quick form: the blocks a run would load,
unless the whole file is in the cache already.

A geography folder that was cut down (tiles deleted to save room, the record
of the whole install still beside them) is never set aside here: it stays,
and the job says so, and names the tiles it lacks under the domains.

Nothing here downloads a byte itself: each job calls the door the run
calls, so what is fetched is exactly what the run will find in its cache.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from gpuwm.config_authority import read_config_tables


#: What can be named after ``--only``.
KINDS = ("geography", "tables", "aerosol", "terrain", "landcover", "soil", "start")


@dataclass
class Job:
    label: str
    run: object            # () -> (bytes_fetched, detail)
    kind: str = ""         # one of KINDS
    #: The preparation asks again for what this job cannot have, and goes on without it: no failure of the command.
    spare: bool = False


def parse_only(text: str) -> tuple[str, ...]:
    """The kinds named after ``--only``, in their order."""
    names = [word.strip().lower() for word in str(text).split(",")]
    unknown = [name for name in names if name not in KINDS]
    if unknown:
        raise ValueError(
            "--only takes " + ", ".join(KINDS) + ", separated by commas; not "
            + ", ".join(repr(name) for name in unknown))
    return tuple(dict.fromkeys(names))


@dataclass
class Done:
    label: str
    seconds: float
    bytes: int
    detail: str
    error: str | None = None
    spare: bool = False

    def line(self) -> str:
        if self.error is not None and self.spare:
            return f"  not yet {self.label}: {self.error}; the preparation asks for it again"
        if self.error is not None:
            return f"  FAILED  {self.label}: {self.error}"
        rate = (f", {self.bytes / max(self.seconds, 1e-9) / 1e6:.1f} MB/s"
                if self.bytes else "")
        size = (f"{self.bytes / 1e9:.2f} GB" if self.bytes >= 1e8
                else f"{self.bytes / 1e6:.1f} MB")
        return (f"  ok      {self.label}: {size} downloaded in "
                f"{self.seconds:.1f} s{rate}" + (f"; {self.detail}" if self.detail else ""))


def _file_sizes(root: Path, skip=()) -> dict[str, int]:
    """Every file under ``root`` and its size, leaving out the folders in ``skip``."""

    sizes: dict[str, int] = {}
    linked = set()   # TEMPO's corrected set names three files of the released one again: the bytes are there once
    skipped = {os.path.normpath(str(path)) for path in skip}
    for folder, folders, files in os.walk(root):
        folders[:] = [name for name in folders
                      if os.path.normpath(os.path.join(folder, name)) not in skipped]
        for name in files:
            path = os.path.join(folder, name)
            try:
                stat = os.lstat(path)
            except OSError:
                continue
            if stat.st_nlink > 1:
                if (stat.st_dev, stat.st_ino) in linked:
                    continue
                linked.add((stat.st_dev, stat.st_ino))
            sizes[path] = stat.st_size
    return sizes


def _command_job(label: str, argv: list[str], roots=(), skip=(), kind: str = "") -> Job:
    """A door that exists as its own command, run as its own process.

    ``roots`` are the folders the door stages into.  What it downloaded is
    counted as what it put there: the bytes of every file it added or
    grew.  Counted as nothing, the geography, the tables and the aerosol
    climatology were reported as 0.0 MB and the whole prefetch as 0.00 GB
    after about 1.7 GB had landed.  ``skip`` holds folders inside a root
    that another job stages into at the same time.
    """

    folders = [Path(root) for root in roots]

    def run():
        before = {}
        for root in folders:
            before.update(_file_sizes(root, skip))
        result = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if result.returncode != 0:
            tail = " ".join((result.stderr or result.stdout).split())[-600:]
            raise RuntimeError(f"`{shlex.join(argv[2:])}` exited "
                               f"{result.returncode}: {tail}")
        after = {}
        for root in folders:
            after.update(_file_sizes(root, skip))
        grown = {path: size - before.get(path, 0) for path, size in after.items()
                 if size > before.get(path, 0)}
        where = ", ".join(str(root) for root in folders) or "no folder named"
        return sum(grown.values()), (f"`{shlex.join(argv[2:])}` finished; "
                                     f"{len(grown)} file(s) new or grown in {where}"
                                     + "".join("; " + line for line in _left_standing(result.stderr)))
    return Job(label, run, kind)


def _left_standing(told: str | None) -> list[str]:
    """The lines in which ``fetch-geog`` says that it left a cut-down folder alone."""
    return [line.strip() for line in (told or "").splitlines() if "left as it is" in line]


def _geography_root(config_path: Path) -> Path | None:
    from gpuwm.geog_assets import config_geog_root

    try:
        return config_geog_root(config_path)
    except (OSError, ValueError):
        return None   # the job itself names what is wrong with the config


def _table_roots() -> list[Path]:
    """The folders ``gpuwm fetch-tables`` stages into: the user's table
    cache and every folder a table family's variable moves it to."""

    names = ("GPUWM_TABLE_ROOT", "GPUWM_THOMPSON_TABLE_ROOT", "GPUWM_TEMPO_TABLE_ROOT",
             "GPUWM_CAM_TABLE_ROOT")
    try:
        from gpuwm.physics_compat import THOMPSON_TABLE_ROOT_ENV
        names = tuple(dict.fromkeys((*names, THOMPSON_TABLE_ROOT_ENV)))
    except ImportError:
        pass
    roots = [Path.home() / ".gpuwm" / "tables"]
    roots += [Path(value).expanduser() for value in
              (os.environ.get(name, "").strip() for name in names) if value]
    return list(dict.fromkeys(roots))


def _wif_root() -> Path:
    from gpuwm.ingest.wif_dataset import resolve_wif_data_root

    return resolve_wif_data_root()


def _corridor_grids(exp) -> dict:
    """``grid id -> its own grid to the grid its fine ground is built on``, for the nests that move or start later.

    THE BREAKAGE THIS CLOSES: such a nest's preparation builds the ground of everything the nest can reach, and only the
    tiles under its declared place were loaded, so a machine that had prefetched "everything" stopped or went to the
    network for the rest.
    """
    from gpuwm.static.corridor import (configured_statics_corridor, corridor_grid, planned_corridor,
                                       validated_corridor_selection)

    asked = configured_statics_corridor(exp)
    if asked is None:
        return {}
    chosen = validated_corridor_selection(
        exp, asked if asked == "all" else tuple(int(gid) for gid in asked.split(",")))
    return {int(domain.grid_id): (lambda own, geometry=planned_corridor(exp, domain).geometry:
                                  corridor_grid(own, geometry))
            for domain in exp.domains if int(domain.grid_id) in chosen}


def _highres_jobs(config_path: Path, *, landcover_by_window: bool = False) -> list[Job]:
    """One job per high-resolution file set a domain's overlay will read.

    THE BREAKAGE ``landcover_by_window`` closes by being off (29 Dec 2026):
    the plain form read the land cover by window too, so a program that
    looks for the published file after it called the download unfinished.
    """

    from gpuwm.case_data import load_experiment_case
    from gpuwm.experiment import load_experiment
    from gpuwm.static import highres_fetch as hf
    from gpuwm.static import highres_production as hp
    from gpuwm.static.projection import grids_from_projection_config

    try:
        tables = read_config_tables(config_path)
    except (OSError, ValueError):
        tables = {}   # the case-data loader below names what is wrong
    if "case_data" in tables or "fetch" not in tables:
        exp, data = load_experiment_case(config_path, require_inputs=False)
        config = getattr(data, "static_highres", None)
    else:
        # A prepared-route configuration (a [fetch] table, as `gpuwm domain`
        # writes): its preparation reads the overlay through
        # load_static_highres, and the case-data loader refuses it for
        # having no [case_data].  Breakage it closes: `gpuwm fetch
        # --prefetch` stopped with that refusal on every config `gpuwm
        # domain` writes, the plain 3 km one included.
        exp = load_experiment(config_path)
        config = hp.load_static_highres(config_path)
    if config is None or not getattr(config, "enabled", False):
        return []
    jobs: list[Job] = []
    seen: set[tuple] = set()
    terrain_done: list[tuple] = []
    landcover_boxes: dict[tuple, list] = {}
    ground = _corridor_grids(exp)
    for domain, grid in zip(exp.domains, grids_from_projection_config(exp)):
        label = f"d{int(domain.grid_id):02d}"
        grid = ground.get(int(domain.grid_id), lambda own: own)(grid)
        if int(domain.grid_id) in getattr(config, "except_domains", ()) or not hp._scope_reaches(config, grid):
            continue
        cfg = hp.grid_highres_config(config, grid)
        cache = Path(cfg.cache_root)
        bbox = hf.domain_footprint(grid, hp.HALO)
        mode, coverage = hp._resolve_plan(cfg, bbox)
        terrain = {"usgs-3dep-13as": hf.fetch_three_dep_tiles,
                   "copernicus-dem-glo30": hf.fetch_copernicus_dem_tiles,
                   }.get(coverage.source_id)
        if terrain is None and coverage.source_id.startswith("srtm"):
            terrain = hf.fetch_srtm_gl1_tiles
        # A nest's tiles are a subset of its parent's when its footprint
        # lies inside the parent's: one job fetches them, and a second
        # would only wait on the first one's file locks.
        covered = any(source_id == coverage.source_id and where == cache
                      and earlier.contains(bbox)
                      for source_id, where, earlier in terrain_done)
        terrain_done.append((coverage.source_id, cache, bbox))
        if terrain is not None and not covered:
            def run_terrain(terrain=terrain, bbox=bbox, cache=cache):
                tiles, absent = terrain(bbox, cache)
                moved = sum(t.bytes for t in tiles if not t.cache_hit)
                return moved, (f"{len(tiles)} tile(s), "
                               f"{sum(1 for t in tiles if t.cache_hit)} already "
                               f"cached, {len(absent)} not published")
            jobs.append(Job(f"{label} terrain ({coverage.source_id})",
                            run_terrain, "terrain"))
        if mode != "all":
            continue
        source = hp._select_landcover(cfg)
        year, _ = source.year_for(exp.start_time.date())
        key = ("landcover", source.source_id, year, str(cache))
        boxes = landcover_boxes.setdefault(key, [])
        boxes.append(bbox)
        if key not in seen:
            seen.add(key)

            def run_landcover(source=source, year=year, cache=cache, boxes=boxes):
                if not landcover_by_window:
                    downloaded, raster = hf.fetch_landcover(source, year, cache)
                    moved = sum(d.bytes for d in downloaded if not d.cache_hit)
                    return moved, f"{raster.path}"
                # The road the run takes: each domain's window, out of the
                # blocks it covers or out of the whole file.
                moved = 0
                for box in boxes:
                    read = hp._read_landcover(source, year, box, cache)
                    moved += read.bytes_moved
                return moved, (f"{len(boxes)} domain window(s) out of "
                               f"{read.raster['path']}")
            jobs.append(Job(f"land cover ({source.source_id} {year})",
                            run_landcover, "landcover"))
        if getattr(cfg, "soil_source", "soilgrids") == "soilgrids":
            def run_soil(bbox=bbox, cache=cache):
                windows = hf.fetch_soilgrids(bbox, cache)
                return int(getattr(windows, "bytes_moved", 0)), \
                    f"{len(windows)} window(s)"
            jobs.append(Job(f"{label} soil (SoilGrids)", run_soil, "soil"))
    return jobs


def _wif_jobs(config_path: Path, exe: list[str]) -> list[Job]:
    """The aerosol climatology job, when the configuration's run stages it.

    Breakage it closes: since 3.0.11 a plain run finer than 4 km takes the
    aerosol-aware Thompson suite, which reads the 225 MB monthly aerosol
    climatology, and `gpuwm fetch --prefetch` did not list it, so a machine
    prefetched "everything" and still downloaded it at the run.  Asked with
    the run door's own function, so the two cannot disagree; a config that
    does not load is left to the geography job, which names why.
    """

    from gpuwm.experiment import load_experiment
    from gpuwm.preparation_assets import wif_cache_domains

    try:
        experiment = load_experiment(config_path)
        fetch = read_config_tables(config_path).get("fetch") or {}
    except Exception:  # noqa: BLE001 - see above
        return []
    if fetch.get("wif") is False or not wif_cache_domains(experiment):
        return []
    return [_command_job("aerosol climatology (fetch-tables --wif --wif-only)",
                         [*exe, "fetch-tables", "--wif", "--wif-only"], roots=[_wif_root()],
                         kind="aerosol")]


def _tables_job(config_path: Path, exe, *, roots, skip) -> Job:
    """The tables this configuration's physics reads, by the function the run asks itself.

    THE BREAKAGE THIS CLOSES (29 Dec 2026): it ran plain `gpuwm fetch-tables`, which brings the classic Thompson set
    whatever the physics.  A TEMPO configuration was called complete without TEMPO's 1 GB, and its run stopped where
    there was no connection.
    """
    label = "lookup tables (fetch-tables)"
    try:
        from gpuwm.experiment import load_experiment
        experiment = load_experiment(config_path)
    except Exception:  # noqa: BLE001 - the geography job names what is wrong with a configuration
        return _command_job(label, [*exe, "fetch-tables"], roots=roots, skip=skip, kind="tables")

    def run():
        from gpuwm.preparation_assets import stage_tables_for_run

        def sizes():
            return {path: size for root in roots for path, size in _file_sizes(root, skip).items()}
        before = sizes()
        refusal = stage_tables_for_run(experiment, say=lambda line: print(f"prefetch: {line}", file=sys.stderr, flush=True))
        if refusal is not None:
            raise RuntimeError(refusal)
        grown = [size - before.get(path, 0) for path, size in sizes().items() if size > before.get(path, 0)]
        return sum(grown), "every table this forecast reads is in place"
    return Job(label, run, "tables")


def _start_jobs(config_path: Path) -> list[Job]:
    """The observed files the start reads beside its forcing: soil, snow and the hours that carry it, ice.

    For a configuration whose ``[fetch]`` names its source; without one nobody can say which of them the source has itself.
    The ice map comes without a look at the lakes of the domain, for a machine that is to work without a connection.
    """
    import tomllib

    from gpuwm import start_beside
    from gpuwm.experiment import load_experiment

    try:
        fetch = tomllib.loads(config_path.read_text(encoding="utf-8")).get("fetch") or {}
        source = fetch.get("initial_source") or fetch.get("source")
        work = [] if not source else start_beside.tasks(load_experiment(config_path), source=str(source), ice=True)
    except Exception:  # noqa: BLE001 - the geography job names what is wrong with a configuration
        return []

    def job(name, fetch_it):
        def run():
            paths = fetch_it()
            return sum(Path(path).stat().st_size for path in paths), ""
        return Job(f"start files: {name}", run, "start", spare=True)
    return [job(name, fetch_it) for name, fetch_it in work]


def plan(config_path: Path, *, gpuwm_argv0: list[str] | None = None,
         only: tuple[str, ...] | None = None) -> list[Job]:
    """Every download job of ``config_path``; with ``only`` those kinds, in
    that order."""
    exe = gpuwm_argv0 or [sys.executable, "-m", "gpuwm"]
    geography = _geography_root(config_path)
    tables = _table_roots()
    # Each job counts its own folders; one that lies inside another job's
    # is left to that job, since both run at once.
    others = [root for root in (geography, _wif_root()) if root is not None]
    jobs = [
        _command_job("geography (fetch-geog --config)",
                     [*exe, "fetch-geog", "--config", str(config_path), "--leave-standing"],
                     roots=[geography] if geography is not None else [],
                     skip=[*tables, _wif_root()], kind="geography"),
        _tables_job(config_path, exe, roots=tables, skip=others),
    ]
    if only is None:
        return jobs + _wif_jobs(config_path, exe) + _highres_jobs(config_path) + _start_jobs(config_path)
    if "aerosol" in only:
        jobs += _wif_jobs(config_path, exe)
    if {"terrain", "landcover", "soil"} & set(only):
        jobs += _highres_jobs(config_path, landcover_by_window=True)
    if "start" in only:
        jobs += _start_jobs(config_path)
    return sorted((job for job in jobs if job.kind in only),
                  key=lambda job: only.index(job.kind))


def run_jobs(jobs: list[Job], *, workers: int | None = None,
             progress=print) -> list[Done]:
    done: list[Done] = []
    if not jobs:
        return done
    with ThreadPoolExecutor(max_workers=workers or len(jobs),
                            thread_name_prefix="prefetch") as pool:
        started = {}
        futures = {}
        for job in jobs:
            started[job.label] = time.monotonic()
            futures[pool.submit(job.run)] = job
        for future in as_completed(futures):
            job = futures[future]
            seconds = time.monotonic() - started[job.label]
            try:
                moved, detail = future.result()
                item = Done(job.label, seconds, int(moved or 0), str(detail))
            except Exception as error:  # noqa: BLE001 - every job is reported
                item = Done(job.label, seconds, 0, "",
                            error=" ".join(str(error).split())[:800], spare=job.spare)
            done.append(item)
            progress(item.line())
    return done


def _with_its_storm_nests(config_path: Path, folder: Path) -> Path:
    """The configuration as ``gpuwm go`` runs it: a [storm_nests] table as the nests it stands for.

    THE BREAKAGE THIS CLOSES: the table is no experiment table, so ``gpuwm fetch --prefetch`` refused every configuration
    that has one.  How many nests an automatic count gives depends on the card and changes no file: each of them can start
    anywhere in the same parent.
    """
    try:
        table = read_config_tables(config_path).get("storm_nests")
    except (OSError, ValueError):
        return config_path          # the jobs name what is wrong with it
    if not isinstance(table, dict):
        return config_path
    from gpuwm.storm_nests import expand_config_file
    expanded, _receipt = expand_config_file(
        config_path, folder / config_path.name, slots_override=1 if table.get("slots") == "auto" else None)
    return expanded


def prefetch_main(config, *, progress=print, only=None) -> int:
    import tempfile
    with tempfile.TemporaryDirectory(prefix="gpuwm-prefetch-") as folder:
        return _prefetch(_with_its_storm_nests(Path(config).expanduser().resolve(), Path(folder)), progress, only)


def _prefetch(config_path: Path, progress, only) -> int:
    if only is None:
        jobs = plan(config_path)
        groups = [jobs]
        progress(f"prefetch {config_path.name}: {len(jobs)} download job(s) "
                 "started side by side: " + ", ".join(job.label for job in jobs))
    else:
        only = parse_only(only) if isinstance(only, str) else tuple(only)
        jobs = plan(config_path, only=only)
        groups = [[job for job in jobs if job.kind == kind] for kind in only]
        progress(f"prefetch {config_path.name}: {len(jobs)} download job(s), "
                 "one kind after the other: " + ", ".join(job.label for job in jobs))
        for kind, group in zip(only, groups):
            if not group:
                progress(f"  none    {kind}: this configuration loads none")
    began = time.monotonic()
    done = [item for group in groups for item in run_jobs(group, progress=progress)]
    wall = time.monotonic() - began
    moved = sum(item.bytes for item in done)
    failed = [item for item in done if item.error is not None and not item.spare]
    later = [item for item in done if item.error is not None and item.spare]
    progress(f"prefetch {config_path.name}: {moved / 1e9:.2f} GB downloaded "
             f"in {wall:.1f} s of wall time "
             f"({moved / max(wall, 1e-9) / 1e6:.1f} MB/s together); "
             + (f"{len(failed)} job(s) FAILED, see above" if failed
                else f"{len(later)} file(s) left for the preparation to ask for, "
                     "the rest is in place" if later
                else "everything this configuration's preparation reads "
                     "is in place" if only is None
                else f"what was asked for ({', '.join(only)}) is in place"))
    return 1 if failed else 0

"""The observed files of a start, fetched beside its forcing instead of in the middle of its preparation.

THE BREAKAGE THIS PREVENTS (29 Dec 2026): a GFS start over North America fetched, one after the other and with every other
input in place, the day's snow analysis (22.8 MB), the HRRR hours that carry that snow to the start (15.0 MB for 18 UTC) and
HRRR's soil (27.9 MB).  On a rented machine whose line gave 15 to 29 KB/s the preparation stood still for most of an hour.

:mod:`gpuwm.start_files` says which files a start is going to ask for and fetches them, one fetch at a time for a file across
the processes of a machine.  This module only asks early: ``gpuwm go`` when it asks for the forcing, a preparation when it
begins, ``gpuwm fetch --prefetch`` with the rest.  The start then finds in its cache the bytes it would have fetched.  What
cannot be had is left to the start, which asks again at its own place and says what it does without it; an archive that is
asked once an hour (:func:`gpuwm.start_files._refusal`) is not asked again there.

The ice map is not asked here: the land mask says whether a domain has the lakes it is read for, and a preparation asks as
soon as it has the mask (:meth:`gpuwm.ingest.lake_ice.LakeIceProvider.ask_ahead`).
"""
from __future__ import annotations

import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

#: Set for the stages of a run whose files are asked for already, to the start they belong to.
ASKED_ENV = "GPUWM_START_FILES_ASKED"

#: Where and when HRRR's grids can hold sea ice: north of 42 N from November to June (the Gulf of Saint Lawrence and the
#: coast of Labrador), north of 55 N in every month (Alaska).  Outside of it the start still asks if its source says ice.
_ICE_SEASON = {11, 12, 1, 2, 3, 4, 5, 6}
_ICE_NORTH_OF, _ICE_ALL_YEAR_NORTH_OF = 42.0, 55.0


def _say(line: str) -> None:
    print(f"note: start: {line}", file=sys.stderr, flush=True)


def _packaged(source, document):
    """One document of the packaged mapping ``source`` is read through, or None for a source with a reader of its own."""
    from gpuwm.source_adapters import get_source_adapter
    from gpuwm.source_authorities import packaged_authorities

    profile = get_source_adapter(source).packaged_profile
    return None if profile is None else json.loads(packaged_authorities(profile)[document].read_text(encoding="utf-8"))


def _deep_soil(source, valid_time):
    """The deep-soil donor the mapping of ``source`` declares, as ``(name, fetch)``; None for a source without one."""
    from gpuwm.ingest import deep_soil_donor

    contract = (_packaged(source, "composition") or {}).get("soil_layers")
    if not deep_soil_donor.has_deep_donor(contract):
        return None
    donor, root = contract[deep_soil_donor.DEEP_DONOR_KEY], deep_soil_donor._cache_root(None)

    def fetch():
        failed = []
        for cycle, lead in deep_soil_donor.donor_candidates(donor, valid_time, datetime.now(timezone.utc)):
            try:
                return [deep_soil_donor._fetch(donor, cycle, lead, root)[0]]
            except Exception as error:  # noqa: BLE001 - the next cycle, as the start does
                failed.append(f"{type(error).__name__}: {error}")
        raise OSError("; ".join(failed))
    return f"deep soil from {donor['source_id']}", fetch


def _ice_share(source, grid, valid_time):
    """GFS's share of ice on the sea for a source that says only yes or no, as ``(name, fetch)``; None where the source has
    its own, where the file is here already, and where and when there is no sea ice to be shared."""
    from gpuwm.ingest import ice_share, start_air
    from gpuwm.source_adapters import get_source_adapter
    from gpuwm.wrf_exact import ENABLED as wrf_exact

    if wrf_exact:
        return None
    mapping = _packaged(source, "mapping")
    row = ice_share.row_for(ice_share.HRRR_NATIVE if mapping is None and get_source_adapter(source).source_id == "hrrr"
                            else (mapping or {}).get("name"))
    if row is None:
        return None
    north = float(grid.latlon_mass()[0].max())
    if not (north > _ICE_ALL_YEAR_NORTH_OF or north > _ICE_NORTH_OF and valid_time.month in _ICE_SEASON):
        return None
    root, times = start_air._cache_root(None), ice_share.analysis_times(row, valid_time)
    if not times or ice_share.in_cache(row, times[0], root):
        return None
    records = [(record["variable"], record["level"]) for record in row["records"].values()]

    def fetch():
        failed = []
        for when in times:
            try:
                return [start_air.fetch_records(row, when, root, records, ice_share._KEPT_AS)]
            except Exception as error:  # noqa: BLE001 - the analysis before it, as the start does
                failed.append(f"{when:%Y-%m-%d %H} UTC {type(error).__name__}: {error}")
        raise OSError("; ".join(failed))
    return f"share of ice on the sea from {row['id']}", fetch


def _takes_the_donor_soil(run) -> bool:
    """Whether the run's soil levels are as many as a donor's: the start leaves the donor alone where they are not."""
    from gpuwm.ingest import land_state

    model = land_state.load_rules()["soil_models"].get(land_state.target_soil_model(run.sf_surface_physics), {})
    return int(run.num_soil_layers) in {len(ladder) for ladder in model.get("node_ladders_cm", ())}


def tasks(experiment, *, source, grid=None, forcing=(), ice=False):
    """``[(name, fetch), ...]`` of what is not in the cache yet; each ``fetch()`` returns the paths it brought.

    ``ice`` adds the ice map without a land mask to go by: for a machine that is to work without a connection later.
    """
    from gpuwm import start_files

    if grid is None:
        from gpuwm.static.projection import grids_from_projection_config
        grid = grids_from_projection_config(experiment)[0]
    start = experiment.start_time

    def wanted(*kinds):
        return start_files.wanted(grid, start, sf_surface_physics=int(experiment.root.run.sf_surface_physics),
                                  source=source, forcing=forcing, kinds=kinds)

    def hours():
        return [file for file in wanted("snow-hours") if not file.cached()]

    def snow(files):
        # Which hours carry the snow depends on which day's analysis there was; without one there are none to be had.
        paths = [start_files.fetch(file, older=True) for file in files]
        missing = hours()
        if missing:
            with ThreadPoolExecutor(max_workers=min(8, len(missing)), thread_name_prefix="gpuwm-start-hours") as pool:
                paths += pool.map(start_files.fetch, missing)
        return paths

    out = []
    analysis = wanted("snow")
    if analysis and (any(not file.cached() for file in analysis) or hours()):
        out.append((" and ".join(file.what for file in analysis) + " with the hours that carry it to the start",
                    lambda: snow(analysis)))
    out += [(file.what, lambda file=file: [start_files.fetch(file, older=file.kind == "ice")])
            for file in wanted(*(("soil",) if _takes_the_donor_soil(experiment.root.run) else ()),
                               *(("ice",) if ice else ())) if not file.cached()]
    return out + [task for task in (_deep_soil(source, start), _ice_share(source, grid, start),
                                    _ocean_month(experiment, start)) if task is not None]


def _ocean_month(experiment, start):
    """The month of NOAA's mixed-layer depth an ocean model starts from; it was asked for once the forecast began."""
    run = experiment.root.run
    if (int(getattr(run, "sf_ocean_physics", 0)) != 2 or run.ocean_analysis or run.ocean_z
            or run.ocean_mld_climatology != "woa18"):
        return None
    from gpuwm.ocean.mixed_layer import climatology

    if (climatology.cache_root() / climatology.filename(start.month)).is_file():
        return None
    return (f"the ocean's mixed-layer depth of month {start.month:02d} (WOA18, 7 MB)",
            lambda: [climatology.acquire(start.month)])


class Beside:
    """The files under way; ``failed`` names what the start is left to ask for itself."""

    def __init__(self, work, say):
        self.say, self.failed, self.brought = say, {}, []
        self.threads = [threading.Thread(target=self._one, args=item, name=f"gpuwm-start-file-{number}", daemon=True)
                        for number, item in enumerate(work)]

    def _one(self, name, fetch):
        try:
            self.brought += fetch()
        except Exception as error:  # noqa: BLE001 - it must not end the run: the start asks again at its own place
            self.failed[name] = error
            if getattr(error, "until", None) is not None:
                return      # not asked again: the start says in one line what it does without the file
            self.say(f"{name}: not here ahead ({' '.join(str(error).split())[:300]}); the start asks again")

    def start(self):
        for number, thread in enumerate(self.threads):
            try:
                thread.start()
            except RuntimeError:   # no thread to be had: the start asks for itself
                del self.threads[number:]
                break
        return self

    def join(self, timeout=None):
        for thread in self.threads:
            thread.join(timeout)


def begin(experiment, *, source, grid=None, forcing=(), say=_say) -> Beside | None:
    """Fetch beside the caller what this start is going to ask for; None when there is nothing to fetch.

    Never raises and never waits: files that cannot be told ahead are asked for in their place, as before.  The stages the
    caller starts afterwards do not ask a second time.
    """
    from gpuwm import start_files

    if not source or start_files.offline():
        return None
    try:
        start = f"{experiment.start_time:%Y-%m-%dT%H:%M:%S}"
        if os.environ.get(ASKED_ENV) == start:
            return None
        os.environ[ASKED_ENV] = start
        work = tasks(experiment, source=str(source), grid=grid, forcing=forcing)
    except Exception as error:  # noqa: BLE001 - said, and left to the start
        say(f"its observed files could not be told ahead ({type(error).__name__}: {' '.join(str(error).split())[:200]}); "
            "it asks for them itself")
        return None
    if not work:
        return None
    say("loading beside the forcing: " + "; ".join(name for name, _ in work))
    return Beside(work, say).start()

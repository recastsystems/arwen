"""Pinned input assets acquired by a configured forcing fetch."""
from __future__ import annotations

import os
from pathlib import Path


def analyzed_aerosol_domains(experiment) -> tuple[int, ...]:
    """Domains whose preparation reads the source's analyzed aerosol numbers.

    An aerosol-aware Thompson domain (28, 29 or 38) asking for the analyzed
    aerosol: ``use_rap_aero_icbc``
    or ``mp28_aerosol_source = 'analysis'``, the same selection
    gpuwm.ingest.real resolves to ``analysis``.  A fetch that selects
    records (the HRRR index subset) asks for QNWFA/QNIFA for these, and
    for no one else, so every other subset keeps its bytes.
    """

    # TEMPO under use_rap_aero_icbc reads the same pair.  Named breakage:
    # without it the fetch and decoder skipped HRRR's QNWFA/QNIFA for TEMPO
    # and the initializer refused every frame ("carries no number fields").
    return tuple(int(domain.grid_id) for domain in experiment.domains if reads_analyzed_aerosol(domain.run))


def reads_analyzed_aerosol(run) -> bool:
    """:func:`analyzed_aerosol_domains`' question for one domain's settings."""

    from gpuwm.boundary_fields import tempo_analyzed_aerosol_boundaries

    return ((int(run.mp_physics) in THOMPSON_AEROSOL_FAMILY
             and (bool(run.use_rap_aero_icbc) or str(run.mp28_aerosol_source) == "analysis"))
            or tempo_analyzed_aerosol_boundaries(run))


def analyzed_aerosol_fetch_hints(experiment, fetch_hints):
    """``fetch_hints`` with the analyzed-aerosol selection the preparation needs.

    Only for a source whose own selection is the native HRRR subset
    (its route chain is ``prepared:hrrr``); whole-file and list-driven
    acquisitions already carry what they publish.
    """

    if not fetch_hints or not fetch_hints.get("source"):
        return fetch_hints
    from gpuwm.source_drivability import candidate_route_chain

    if (candidate_route_chain(fetch_hints["source"]) != "prepared:hrrr"
            or not analyzed_aerosol_domains(experiment)):
        return fetch_hints
    return {**fetch_hints, "analyzed_aerosol": True}


#: The analysed aerosol's two records (PMTF and PMTC on 50 levels) add this much to an HRRR hour.
HRRR_AEROSOL_MB_PER_HOUR = 59
#: The two numbers as a mapping names them.
_AEROSOL_ROLES = ("water_friendly_aerosol_number", "ice_friendly_aerosol_number")


def _publishes_analyzed_aerosol(source) -> bool | None:
    """Whether ``source`` has both analysed aerosol numbers; None for one without a mapping here to read it from."""

    import json

    from gpuwm.source_adapters import get_source_adapter
    from gpuwm.source_authorities import packaged_authorities

    if _hrrr_native(source):
        return True
    if source in ("gfs", "era5"):   # decoded by their own routes, which read no aerosol
        return False
    try:
        profile = get_source_adapter(source).packaged_profile
        if profile is None:
            return None
        fields = json.loads(packaged_authorities(profile)["mapping"].read_bytes()).get("fields") or {}
    except (KeyError, ValueError, OSError):
        return None
    return all(role in fields for role in _AEROSOL_ROLES)


def analyzed_aerosol_refusal(source, cycle=None) -> str | None:
    """One line when ``source`` (at ``cycle``) has no analysed aerosol, said before anything is downloaded.

    THE BREAKAGE THIS PREVENTS: ``mp28_aerosol_source = "analysis"`` with GFS downloaded the whole window and stopped in
    the preparation; with an HRRR cycle before version 2 the fetch said that the cycle was not in the archive.
    """

    asked = "the source's own aerosol is asked for (mp28_aerosol_source = \"analysis\", use_rap_aero_icbc or --analyzed-aerosol)"
    way_out = "or leave that out: the start then takes the monthly climatology"
    if _publishes_analyzed_aerosol(source) is False:
        return f"{asked}, and {source} has none: use hrrr or rap-native, {way_out}"
    hour = _cycle_hour(cycle)
    if _hrrr_native(source) and hour is not None and hour < HRRR_NUMBERS_FROM:
        return (f"{asked}, and HRRR has it since {HRRR_NUMBERS_FROM}Z only, and the cycle is {hour}Z: "
                f"use a later cycle, {way_out}")
    return None


def experiment_aerosol_refusal(experiment, source, cycle=None) -> str | None:
    """:func:`analyzed_aerosol_refusal` where a domain of ``experiment`` asks for the source's own aerosol."""

    return analyzed_aerosol_refusal(source, cycle) if source and analyzed_aerosol_domains(experiment) else None


def source_start_refusal(experiment, source, cycle=None) -> str | None:
    """What ``experiment`` asks of a start from ``source`` that no such start has, before anything is downloaded.

    The one question of ``gpuwm check``, every ``gpuwm go`` route, run-plan, a [case_data] run and an ensemble's
    review.  ``source`` is None for [case_data] files.
    """

    from gpuwm.ingest.start_maps import source_maps_refusal

    return experiment_aerosol_refusal(experiment, source, cycle) or source_maps_refusal(experiment)


def _hrrr_native(source) -> bool:
    from gpuwm.source_adapters import get_source_adapter

    try:
        return get_source_adapter(source).runner == "hrrr_f00_f12_v1"
    except (KeyError, ValueError):
        return False


def analyzed_aerosol_note(source) -> str:
    """What starting from the source's own aerosol costs, for the plan and the fetch."""

    cost = f", about {HRRR_AEROSOL_MB_PER_HOUR} MB more to download per forecast hour" if _hrrr_native(source) else ""
    return f"aerosol: {source}'s own analysis starts it and feeds its edges{cost}"


#: What an HRRR start reads beyond the default native inventory: HRRR's own
#: vertical velocity (carried as W, gpuwm.ingest.real
#: CARRIED_VERTICAL_VELOCITY_POLICY) and its own cloud-droplet, cloud-ice and
#: rain numbers (gpuwm.ingest.analyzed_numbers; a scheme that does not carry a
#: number drops it by the same row rule as WRF's inactive P_QN*).
#:
#: THE BREAKAGE THIS PREVENTS (Portland, HRRR 14 Dec 2026 15Z, 2 km over
#: 1,024 km): the native route started from HRRR's mass with W = 0 and every
#: number 0.  Reflectivity drawn from zero numbers put 20 dBZ or more over
#: 8.5 % of the start against 2.7 % with HRRR's own numbers, and the start
#: had no vertical motion anywhere.
HRRR_START_EXTRAS = ("OMEGA", "QNC", "QNI", "QNR")

#: The cloud, ice and rain numbers of HRRR_START_EXTRAS, and the first cycle
#: whose native files carry them.  HRRR version 1 published none: the
#: wrfnat indexes of 2014 to 2016 have no NCONCD, NCCICE or SPNCR up to
#: 23 Aug 2016 11Z and have them from 14Z.  THE BREAKAGE THIS PREVENTS
#: (2016-01-01 00Z, 15 Dec 2026): a default fetch of a version-1 cycle asked
#: for the numbers, 150 selectors matched nothing, and the fetch refused.
HRRR_NUMBERS = ("QNC", "QNI", "QNR")
HRRR_NUMBERS_FROM = "2016-08-23T14"


def _cycle_hour(cycle) -> str | None:
    """``cycle`` as ``YYYY-MM-DDTHH`` (UTC), or None when it names no hour ("latest", None)."""
    from datetime import datetime, timezone

    if isinstance(cycle, datetime):
        if cycle.tzinfo is not None:
            cycle = cycle.astimezone(timezone.utc)
        return cycle.strftime("%Y-%m-%dT%H")
    text = str(cycle or "").strip()
    if len(text) >= 13 and text[4] == "-" and text[10] in "T ":
        return text[:10] + "T" + text[11:13]
    return None


def hrrr_start_extras(cycle=None) -> tuple[str, ...]:
    """HRRR_START_EXTRAS that HRRR publishes for ``cycle``: without the
    numbers before HRRR_NUMBERS_FROM (HRRR version 1); all of them for a
    cycle not named."""
    hour = _cycle_hour(cycle)
    if hour is not None and hour < HRRR_NUMBERS_FROM:
        return tuple(name for name in HRRR_START_EXTRAS if name not in HRRR_NUMBERS)
    return HRRR_START_EXTRAS


def hrrr_start_fetch_hints(fetch_hints):
    """``fetch_hints`` with the HRRR start's own extras selected too.

    Only for a source whose own selection is the native HRRR subset (route
    chain ``prepared:hrrr``); whole-file acquisitions carry every record.
    """

    if not fetch_hints or not fetch_hints.get("source"):
        return fetch_hints
    from gpuwm.source_drivability import candidate_route_chain

    if candidate_route_chain(fetch_hints["source"]) != "prepared:hrrr":
        return fetch_hints
    return {**fetch_hints, "native_extras": ",".join(hrrr_start_extras(fetch_hints.get("cycle")))}


def hrrr_start_decoder_extras(series, posting=None) -> tuple[str, ...]:
    """The HRRR start extras the decoder reads: those the series' fetch brings.

    The fetch records what it selects beyond the default inventory
    (``native_extras``): in the schedule of its ``posting`` folder before it
    downloads anything, and in its manifest, beside the files the series
    lists, once the last one is down.  A preparation beside a running fetch
    (``posting``) has only the first.  The decoder stops on a file that lacks
    an extra named here.

    THE BREAKAGE ``posting`` PREVENTS (19 May 2025 20Z, 3 km, 15 Dec 2026): one
    ``gpuwm go`` command prepares while it downloads, found no manifest, and
    started with W = 0 and every hydrometeor number 0.

    A series fetched without them (an older fetch, a hand-made folder) is
    decoded as before, and one line says what its start lacks.
    """

    import json
    import sys

    if series is None:
        return ()
    fetched = ()
    record = {}
    try:
        if posting is not None:
            from gpuwm.ingest.boundary_stream import (
                POSTING_SCHEDULE_NAME, read_replaced_json)
            record = read_replaced_json(Path(posting) / POSTING_SCHEDULE_NAME)
        else:
            first = Path(series).read_text(encoding="utf-8").splitlines()[0].split("\t")[1]
            manifest = Path(first).parent / "fetch-manifest.json"
            record = json.loads(manifest.read_text(encoding="utf-8"))
        fetched = record.get("native_extras") or ()
    except (OSError, IndexError, ValueError, AttributeError):
        pass
    extras = tuple(name for name in HRRR_START_EXTRAS if name in fetched)
    published = hrrr_start_extras(record.get("cycle") if isinstance(record, dict) else None)
    if published != HRRR_START_EXTRAS and set(extras) == set(published):
        print("HRRR start: HRRR version 1 (cycles before 23 Aug 2016 14Z) published no cloud, ice or rain numbers; "
              "the start has none, as WRF started from it would", file=sys.stderr)
    elif len(extras) < len(HRRR_START_EXTRAS):
        lacking = ", ".join(name for name in HRRR_START_EXTRAS if name not in extras)
        print(f"HRRR start: the files were fetched without {lacking}. Without OMEGA the start has no vertical motion; "
              "without QNC, QNI and QNR it has no cloud, ice or rain numbers. gpuwm fetch brings them "
              "unless --native-extras leaves them out", file=sys.stderr)
    return extras


def wif_fetch_domains(experiment, fetch_hints) -> tuple[int, ...]:
    """Domains whose fetch can supply the default monthly aerosol dataset.

    Named files and named climatology directories remain authoritative.
    A working-directory dataset also keeps its existing ingest path. Only
    the canonical table cache is acquired or verified automatically.
    """
    if not fetch_hints or not fetch_hints.get("source") or fetch_hints.get("wif") is False:
        return ()
    return wif_cache_domains(experiment)


def wif_cache_domains(experiment) -> tuple[int, ...]:
    """Domains that read the monthly aerosol dataset from the shared cache.

    mp_physics=28 (or its family) on a domain with external boundaries, or
    with the monthly surface emission, whose dataset is neither named
    (``wif_climatology_path``, ``$GPUWM_WIF_CLIMATOLOGY``,
    ``$GPUWM_WIF_CLIMATOLOGY_ROOT``) nor found elsewhere, and whose aerosol
    source is not the synthetic profile.  Whether anything acquires it is
    the caller's question (:func:`wif_fetch_domains`).
    """
    from gpuwm.ingest.wif_climatology import (
        WIF_CLIMATOLOGY_PATH_ENV, WIF_CLIMATOLOGY_ROOT_ENV,
        resolve_wif_climatology)
    from gpuwm.ingest.wif_dataset import WIF_DATASET_FILE, resolve_wif_data_root

    if os.environ.get(WIF_CLIMATOLOGY_PATH_ENV) or os.environ.get(WIF_CLIMATOLOGY_ROOT_ENV):
        return ()
    cache_file = resolve_wif_data_root() / WIF_DATASET_FILE
    requested = []
    for domain in experiment.domains:
        cfg = domain.run
        if cfg.mp_physics not in THOMPSON_AEROSOL_FAMILY or cfg.wif_climatology_path:
            continue
        source = cfg.mp28_aerosol_source
        surface_monthly = cfg.use_rap_aero_icbc
        if source == "synthetic" or (source == "analysis" and not surface_monthly):
            continue
        if not cfg.specified and not surface_monthly:
            continue
        resolution = resolve_wif_climatology()
        if resolution.resolved and Path(resolution.path) != cache_file:
            continue
        requested.append(int(domain.grid_id))
    return tuple(requested)


def wif_fetch_resolution(domains: tuple[int, ...]) -> dict:
    """The pending acquisition plan, with no download or cache creation."""
    from gpuwm.ingest.wif_dataset import WIF_DATASET_ASSET, resolve_wif_data_root

    asset = WIF_DATASET_ASSET
    return {
        "scope": "fetch", "key": "wif_climatology",
        "value": str(resolve_wif_data_root() / asset.filename),
        "basis": "configured forcing fetch and selected aerosol physics",
        "domains": list(domains), "bytes": asset.bytes, "sha256": asset.sha256,
        "note": "The fetch stages the monthly aerosol dataset before forcing "
                "transfer and preparation, reusing its verified cache. Offline: "
                "gpuwm fetch-tables --wif --wif-only --from DIR.",
    }


def run_acquired_wif_domains(experiment, fetch_table) -> tuple[int, ...]:
    """The domains whose monthly aerosol dataset a forecast door stages itself.

    The answer `gpuwm go` composes its fetch from: a configured download
    source (``[fetch] source``, not local bytes) and no ``[fetch] wif =
    false``.  `gpuwm check` asks the same function, so what it says about a
    missing dataset matches what the run will do.
    """
    from gpuwm.source_drivability import local_input_requested

    fetch_table = dict(fetch_table or {})
    if local_input_requested(fetch_table):
        return ()
    return wif_fetch_domains(experiment, fetch_table)


def _domain_labels(domains) -> str:
    return ", ".join(f"d{int(d):02d}" for d in domains)


def wif_staging_refusal(domains, root) -> str:
    """Why a run that needed the monthly aerosol dataset stops before its start.

    THE BREAKAGE IT PREVENTS: an mp_physics=28 forecast with external
    boundaries and no climatology takes zero-inflow boundaries for the
    water- and ice-friendly aerosol, and aerosol-free air drains the
    domain's aerosol to zero in clear air, with nothing in the output
    saying so.  The sentence of that breakage is gpuwm.config's one
    spelling; this adds what failed and the offline ways in.
    """
    from gpuwm.config import MP28_AEROSOL_LATERAL_FORCING_PRECONDITION
    from gpuwm.ingest.wif_dataset import WIF_DATASET_FILE, WIF_DATASET_ROOT_ENV
    from gpuwm.table_assets import ASSET_URL_BASE_ENV

    return (f"{_domain_labels(domains)}: {WIF_DATASET_FILE} could not be staged "
            f"into {root} (the reason is printed above), so the run stops "
            "before the forecast starts. "
            + MP28_AEROSOL_LATERAL_FORCING_PRECONDITION
            + f" Offline: `gpuwm fetch-tables --wif --wif-only --from DIR` "
            "copies it from a WRF run/ directory or another machine's "
            f"~/.gpuwm/wif, a copy placed in {root} is used as it is "
            f"(${WIF_DATASET_ROOT_ENV} names another folder), and "
            f"${ASSET_URL_BASE_ENV} names a mirror that holds the raw file.")


def stage_wif_for_run(domains, *, say=print) -> str | None:
    """Stage the monthly aerosol dataset a forecast is about to need.

    Called by the doors that build a forecast, before anything of the run
    is fetched or claimed, for ``domains`` (:func:`run_acquired_wif_domains`).
    A copy already in the cache costs nothing here: the fetch stage and the
    ingest verify it.  Otherwise it says so in one line through ``say`` and
    runs `gpuwm fetch-tables --wif`'s own pinned download (exact size and
    SHA-256 before the atomic install, the same progress lines, the same
    cache).  Returns None when the dataset is in place, else the refusal
    (:func:`wif_staging_refusal`).

    Breakage it closes: since 3.0.11 every plain run finer than 4 km takes
    the aerosol-aware Thompson suite, and the dataset was fetched inside the
    fetch stage with its lines kept in the stage log, after the run folder
    was claimed, while `gpuwm domain` and `gpuwm check` warned that the
    aerosol would drain unless the user staged it by hand.
    """
    if not domains:
        return None
    from gpuwm.ingest import wif_climatology
    from gpuwm.ingest.wif_dataset import (
        WIF_DATASET_ASSET, WIF_DATASET_FILE, resolve_wif_data_root)

    root = resolve_wif_data_root()
    if (root / WIF_DATASET_FILE).is_file():
        return None
    say(f"aerosol: {_domain_labels(domains)} runs aerosol-aware Thompson "
        f"(mp_physics=28), which reads WRF's monthly water- and ice-friendly "
        f"aerosol climatology; staging {WIF_DATASET_FILE} "
        f"({WIF_DATASET_ASSET.bytes / 1e6:.0f} MB, once) into {root} before "
        "the forecast")
    if wif_climatology._download_wif_dataset(root) == 0:
        return None
    return wif_staging_refusal(domains, root)


#: Sets that are only downloaded: they load beside the forcing.  The others are made on the card or the processor, which
#: the preparation wants for itself, so they are made before it.
_LOADED_BESIDE = ("tempo", "ishmael", "cam3")


def _no_room_for(missing) -> str | None:
    """The refusal of a set its disk cannot take, or None; asked before the weather is fetched, not after."""
    import shutil

    needed: dict = {}
    for item in missing:
        folder = item.path.parent
        while not folder.exists() and folder != folder.parent:
            folder = folder.parent
        try:
            disk = folder.stat().st_dev
            here = sum(getattr(part.stat(), "st_blocks", 0) * 512
                       for part in item.path.parent.glob(f".{item.path.name}.fetch-partial-*"))
        except OSError:
            continue
        row = needed.setdefault(disk, [folder, 0, []])
        row[1] += max(0, item.bytes - here)
        row[2].append(item)
    for folder, bytes_, items in needed.values():
        try:
            free = shutil.disk_usage(folder).free
        except OSError:
            continue
        if bytes_ > free:
            return (f"the tables this forecast reads ({', '.join(item.path.name for item in items)}) need "
                    f"{bytes_ / 1e6:,.0f} MB in {items[0].path.parent} and its disk has {free / 1e6:,.0f} MB left; "
                    "make room there and repeat the command")
    return None


def _stage_families(families) -> str | None:
    """Fetch or make these sets; the refusal, or None."""
    from gpuwm import tables
    from gpuwm.geog_assets import GeogFetchError
    from gpuwm.table_assets import TableAssetError

    try:
        tables.stage_missing(families)
    except (OSError, ValueError, RuntimeError, TableAssetError, GeogFetchError) as error:
        from gpuwm import offline
        return (f"the physics tables this forecast reads could not be put in place: {str(error).rstrip('.')}."
                + ("" if offline.on() else
                   " A download that was cut off goes on where it stopped when the command is repeated."))
    return None


def stage_tables_for_run(experiment, *, say=print, beside=False) -> str | None:
    """Download the coefficient tables ``experiment``'s physics reads, before the run takes a card.

    The doors that call :func:`stage_wif_for_run` call this beside it.  With every table in place it
    costs a few file lookups.  Otherwise it names the files and their size in one line and runs the same
    pinned downloads the first model step would have started (:func:`gpuwm.tables.ensure`), with their
    progress on this terminal.  Returns None when the tables are in place, else the refusal.

    Breakage it closes: a first 3 km run fetched freezeH2O.dat (243 MiB) from inside its kernel pre-warm.
    The terminal said "compiling GPU kernels" for over two minutes, go stopped the pre-warm at 30 s with
    the download part way, and the forecast began it again with the card held (3.0.19).

    ``beside`` loads the sets that are only downloaded (TEMPO's 1 GB, ISHMAEL's) in a thread beside the forcing and the
    preparation and comes back at once.  The forecast's own loader waits for them, or asks again for what failed.  What
    can be known before is refused before: no connection allowed, no room on the disk.  The doors that start a forecast ask so,
    and hear with it what else of the forecast is not here and may not be fetched (:func:`_not_here_and_not_asked_for`).
    """
    from gpuwm import offline, tables

    others = _not_here_and_not_asked_for(experiment) if beside else None
    missing = tables.not_yet_here(experiment)
    if not missing:
        return others
    refusal = _no_room_for(missing)
    if refusal is not None:
        return refusal
    later = tuple(dict.fromkeys(item.scheme for item in missing
                                if beside and item.scheme in _LOADED_BESIDE and not offline.on()))
    for families, how in ((tuple(dict.fromkeys(item.scheme for item in missing if item.scheme not in later)),
                           "making or fetching them before the forecast"),
                          (later, "fetching them beside the weather and the preparation")):
        if not families:
            continue
        mine = [item for item in missing if item.scheme in families]
        say(f"tables: the {', '.join(TABLE_SCHEME_NAMES.get(name, name) for name in families)} scheme reads "
            f"{', '.join(dict.fromkeys(item.path.name for item in mine))} "
            f"({sum(item.bytes for item in mine) / 1e6:.0f} MB on disk, once); {how}")
        if families is later:
            _load_beside(families, say)
            continue
        refusal = _stage_families(families)
        if refusal is not None:
            return "\n".join(filter(None, (refusal, others)))
    return others


def _not_here_and_not_asked_for(experiment) -> str | None:
    """What the forecast reads beside its weather, its geography and its tables, where nothing may be fetched and it is not
    here: the ocean's month and the files of the waves.  None without ``GPUWM_OFFLINE``, before anything is looked at.

    THE BREAKAGE THIS CLOSES (30 Dec 2026): both were asked for once the weather was prepared, and the run stopped there.
    """
    from gpuwm import offline, start_beside

    if not offline.on():
        return None
    from gpuwm.ocean import wave_inputs

    month = start_beside._ocean_month(experiment, experiment.start_time)
    if month is not None:
        from gpuwm.ocean.mixed_layer import climatology
        month = offline.words(f"{month[0]}, {climatology.cache_root() / climatology.filename(experiment.start_time.month)},",
                              f"run `{climatology.STAGE_COMMAND}`")
    return "\n".join(filter(None, (month, wave_inputs.before_the_start(experiment)))) or None


#: The sets a thread of this process is loading; a second door of the same run does not start them again.
_UNDER_WAY: set = set()


def _load_beside(families, say):
    import threading

    families = tuple(name for name in families if name not in _UNDER_WAY)
    if not families:
        return None
    _UNDER_WAY.update(families)

    def load():
        try:
            refusal = _stage_families(families)
            if refusal is not None:
                say(f"tables: {refusal} The forecast asks for them again at its start.")
        finally:
            _UNDER_WAY.difference_update(families)
    thread = threading.Thread(target=load, name="gpuwm-tables", daemon=True)
    thread.start()
    return thread


#: How the doors name a table family to a person.
TABLE_SCHEME_NAMES = {"thompson": "Thompson", "thompson28": "aerosol-aware Thompson",
                      "thompson-fork": "HRRR Thompson", "thompson38": "hail-aware Thompson", "tempo": "TEMPO",
                      "rcon": "RCON", "ishmael": "ISHMAEL", "cam3": "CAM radiation"}


def wif_pending_note(domains) -> str | None:
    """`gpuwm check`'s line for a dataset the run will stage itself, or None."""
    if not domains:
        return None
    from gpuwm.ingest.wif_dataset import (
        WIF_DATASET_ASSET, WIF_DATASET_FILE, resolve_wif_data_root)

    root = resolve_wif_data_root()
    if (root / WIF_DATASET_FILE).is_file():
        return None
    return (f"{_domain_labels(domains)}: mp_physics=28 reads WRF's monthly "
            f"aerosol climatology ({WIF_DATASET_FILE}, "
            f"{WIF_DATASET_ASSET.bytes / 1e6:.0f} MB), not on this machine yet; "
            f"the run stages it into {root} before the forecast starts "
            "(`gpuwm fetch-tables --wif` stages it now; offline: "
            "`gpuwm fetch-tables --wif --wif-only --from DIR`)")

from gpuwm.config import THOMPSON_AEROSOL_FAMILY

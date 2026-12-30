"""The public files a wave preparation still lacks, told before its program is started.

``rw_waves_data`` and ``rw_waves_coupled_prepare`` look into their own store and fetch what is missing with curl.  Where
nothing may be fetched (:mod:`gpuwm.offline`) the list is asked here first, from the same source rows and by the same names
(``tools/waves_data/src/stage.rs`` and ``automatic.rs``), so that a run stops at once and names the file.  A file that is
there is left to the program, which holds it against its receipt and its checksum.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path

from gpuwm import offline

#: What brings the files: a preparation keeps them for every later one.
BRING = "start the forecast once more: it brings them and keeps them for later runs"
#: Files named in one sentence; the rest is counted.
_NAMED = 4


def _time(text) -> datetime:
    when = datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    return (when if when.tzinfo else when.replace(tzinfo=timezone.utc)).astimezone(timezone.utc)


def _six(when: datetime) -> datetime:
    return when.replace(hour=when.hour // 6 * 6, minute=0, second=0, microsecond=0)


def staged(sources, begin: datetime, end: datetime, *, stations=(), cycle: datetime | None = None) -> list[Path]:
    """Where the stage door keeps the files of ``sources`` it cannot do without, relative to its folder."""
    out = []
    for row in sources:
        kind = row.get("cadence")
        step = {"hourly": 1, "six_hourly_station": 6}.get(kind)
        times = [begin] if step is None else [
            begin + timedelta(hours=k * step) for k in range(int((end - begin).total_seconds() // 3600 // step) + 1)]
        for valid in () if row.get("optional") else times:
            of = (cycle if kind == "hourly" and cycle is not None else _six(valid))
            lead = int((valid - of).total_seconds() // 3600)
            for station in stations if kind in ("station_year", "six_hourly_station") else ("",):
                name = str(row["path"])
                for key, value in (("{date}", f"{of:%Y%m%d}"), ("{hour}", f"{of:%H}"), ("{year}", f"{of.year}"),
                                   ("{lead}", f"{lead:03d}"), ("{station}", station)):
                    name = name.replace(key, value)
                out.append(Path(name))
    return out


def _catalog(request) -> dict:
    named = request.get("source_catalog")
    path = Path(named) if named else Path(__file__).with_name("waves") / "data" / "public_sources.v1.json"
    return json.loads(path.read_text(encoding="utf-8"))


def missing(request: dict) -> list[Path]:
    """The files one request would fetch.  A request that reads prepared or staged files fetches none."""
    operation = request.get("operation", "prepare")
    if operation == "stage":
        folder, cycle = Path(request["output"]), request.get("forecast_cycle")
        wanted = [folder / name for name in staged(
            request.get("sources") or (), _time(request["start"]), _time(request["end"]),
            stations=request.get("stations") or (), cycle=_time(cycle) if cycle else None)]
        return [path for path in wanted if not path.is_file()]
    if operation != "prepare" or request.get("frames") is not None:
        return []
    catalog, shared = _catalog(request), request.get("shared_inputs") or {}
    inputs = Path(request.get("input_cache") or Path(request["output"]) / "inputs")
    start, end, out = _time(request["start"]), _time(request["end"]), []
    for role in ("bathymetry", "stations"):
        if shared.get(role) or role == "bathymetry" and (request.get("bathymetry") or {}).get("path"):
            continue            # a file of the user's own: the program says it if it is not there
        path = inputs / role / catalog[role]["path"]
        # The box of this grid, cut out by another server, does as well; whether it is this grid's the program knows.
        if not path.is_file() and not (catalog[role].get("region") and any(path.parent.glob("*.nc.receipt.json"))):
            out.append(path)
    hours = int(catalog["cycle_hours"])
    finish = start + timedelta(hours=-(-int((end - start).total_seconds()) // 3600))
    return out + [path for path in (inputs / "forecast" / name for name in staged(
        catalog["forecast"].values(), start, finish, cycle=start.replace(hour=start.hour // hours * hours)))
        if not path.is_file()]


def _refusal(lacking) -> str | None:
    if not lacking:
        return None
    places = "; ".join(str(path) for path in lacking[:_NAMED])
    more = f" and {len(lacking) - _NAMED} more files" if len(lacking) > _NAMED else ""
    return offline.words(f"what the waves are prepared from ({places}{more})", BRING)


def hold(request) -> None:
    """Stop before the program of ``request`` (or of the file it is written in) is started if it would have to fetch and
    nothing may be fetched."""
    if offline.on():
        refusal = _refusal(missing(request if isinstance(request, dict) else
                                   json.loads(Path(request).read_text(encoding="utf-8"))))
        if refusal is not None:
            raise offline.NotAsked(refusal)


def cache_root() -> Path:
    return Path(os.environ.get("GPUWM_WAVES_CACHE", str(Path.home() / ".gpuwm" / "cache" / "waves"))).resolve()


def _prepared(start: datetime, end: datetime) -> bool:
    """Whether a preparation of these hours is kept: which grid it is of is known once the domain is built."""
    for receipt in (cache_root() / "prepared").glob("*/receipt.json"):
        try:
            identity = json.loads(receipt.read_text(encoding="utf-8")).get("identity", {})
            if _time(identity["start"]) == start and _time(identity["end"]) >= end:
                return True
        except (OSError, ValueError, KeyError):
            continue
    return False


def before_the_start(experiment) -> str | None:
    """The refusal of a forecast with waves whose files are not here, before its weather is prepared; None otherwise."""
    from gpuwm.ocean.settings import resolve

    run = experiment.root.run
    if not offline.on() or not resolve(run)[0]:
        return None
    start = _time(experiment.start_time.isoformat())
    end = start + timedelta(seconds=float(run.run_seconds))
    if _prepared(start, end):
        return None
    shared = {role: os.environ.get(name) for role, name in
              (("bathymetry", "GPUWM_WAVES_BATHYMETRY"), ("stations", "GPUWM_WAVES_STATIONS"))}
    return _refusal(missing({"start": start.isoformat(), "end": end.isoformat(), "shared_inputs": shared,
                             "source_catalog": str(Path(__file__).with_name("coupled_sources.v1.json")),
                             "input_cache": str(cache_root() / "inputs"), "output": str(cache_root())}))

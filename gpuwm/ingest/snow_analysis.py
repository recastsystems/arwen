"""Observed snow at the start: an analysis replaces the forcing's snowpack.

Why this module exists
----------------------
Spring snow started far too light from every forcing.  Measured on the raw
source grids against SNOTEL (2023-04-27 12Z; ERA5 2023-04-12 12Z):

* GFS 0.25 deg: 4.0 mm SWE at 32 Sierra sites (observed 1242 mm) and 7.9 mm
  at 51 San Juan sites (observed 530 mm);
* HRRR f00: 531 mm in the Sierra (43 %) at a raw density of 294 kg/m3
  (observed 507), and 20 mm in the San Juans (4 %);
* ERA5: 271 mm at 43 Sierra sites (observed 1188 mm).

Our ingest carries each source faithfully (initial SNOW over raw source SWE
is 1.00 on the ERA5 route; the HRRR and GFS starts match their raw grids
within interpolation), and the source orography sits within 50-300 m of the
sites, so neither units, field choice nor elevation explain it: the forcings
themselves hold that little snow.  A Noah-MP forecast started on them melts
a veneer instead of the April pack.

What it does
------------
Rows of ``gpuwm/data/snow/snow-analysis.v1.json`` (SNODAS over CONUS today)
name an observed daily snow analysis, where to fetch it and how to read it.
For the newest analysis at or before the start (within the row's
``max_age_hours``), every target land cell the analysis covers takes the
analysis's grid-cell mean snow water (kg m-2) and snow depth (m), averaged
over the analysis pixels inside the cell's footprint.  Cells it does not
cover keep the forcing's snow unchanged, with the forcing's own depth rule,
save near the analysis's edge (:func:`_ease_edge`).  The analysis is a daily one:
:func:`carry_to_start` melts it and adds the snow that fell since, up to the
hour of the start.

ERA5's thin snow on high ground is kept only as far as the daily IMS snow map
(the one the lakes' ice is read from) sees it (:func:`keep_seen_snow_on_high_ground`).
Snow a coarse source spreads onto a warm coastal cell that map sees as open
water goes (:func:`clear_snow_the_map_sees_as_sea`).

``GPUWM_SNOW_ANALYSIS=off`` (or ``source``) is the opt-out: the forcing's
snow, byte-identical to before this module existed.  An analysis that
cannot be fetched or read falls back to the forcing's snow for that run and
says so on stderr in one line; it never stops a preparation.  An archive that
did not serve a day is not asked for that day again for an hour
(:data:`gpuwm.start_files.REFUSAL_KEPT`).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import gzip
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
from typing import Mapping
from urllib.parse import urlsplit

import numpy as np

from gpuwm import start_files
from gpuwm.ingest import field_formula, host_arrays

_TABLE = Path(__file__).resolve().parent.parent / "data" / "snow" / "snow-analysis.v1.json"
_SCHEMA = "gpuwm-snow-analysis-v1"
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun",
           "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
#: real.exe's depth rule for snow water with no depth (module_initialize_real.F
#: 517-543): 5:1 liquid-to-snow, a 200 kg m-3 initial density.  Written as
#: ``snow / 1000.0 * 5.0`` exactly as gpuwm.ingest.soil applies it.
_DEPTH_RULE_DIVISOR = 1000.0
_DEPTH_RULE_FACTOR = 5.0
#: Air above this (K) melts snow.
_MELTING_POINT_K = 273.15

_RULES: dict | None = None


def load_rules(path: Path | None = None) -> dict:
    global _RULES
    if path is None and _RULES is not None:
        return _RULES
    rules = json.loads(Path(path or _TABLE).read_text(encoding="utf-8"))
    if rules.get("schema") != _SCHEMA:
        raise ValueError(f"{path or _TABLE}: schema is not {_SCHEMA}")
    for row in rules["analyses"]:
        if row.get("format") != "nohrsc-raster-v1":
            raise ValueError(f"snow analysis {row.get('id')}: format "
                             f"{row.get('format')!r} has no reader")
        if set(row["members"]) != {"snow_water", "snow_depth"}:
            raise ValueError(f"snow analysis {row['id']}: members must be "
                             "snow_water and snow_depth")
    if path is None:
        _RULES = rules
    return rules


def _note(message: str, *, warning: bool = False) -> None:
    print(("warning: " if warning else "note: ") + message, file=sys.stderr, flush=True)


def _disabled(rules) -> bool:
    return os.environ.get(rules["opt_out_env"], "").strip().lower() in set(
        rules.get("opt_out_values", ("off",)))


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _fill(template: str, date: datetime) -> str:
    # %b is locale dependent; the archive's folder names are English.
    return template.replace("{date:%b}", _MONTHS[date.month - 1]).format(date=date)


def analysis_times(row, start: datetime) -> list[datetime]:
    """Every analysis at or before ``start`` within the row's max age, newest first.

    The newest one may not be published yet: NSIDC posts the 06Z SNODAS
    analysis at about 14:00Z (measured 2026-11-07 and 11-08, Last-Modified
    14:00:24Z), so a 12Z start asks for an analysis that is not on the
    archive.  The caller falls back to the previous one instead of dropping
    to the forcing's snow (defect: every real-time 06Z-13Z start lost the
    analysis to a 404).
    """

    start = _utc(start)
    candidate = start.replace(hour=int(row["analysis_hour_utc"]), minute=0,
                              second=0, microsecond=0)
    if candidate > start:
        candidate -= timedelta(days=1)
    first = datetime.fromisoformat(row["valid_from"].replace("Z", "+00:00"))
    out = []
    while (start - candidate <= timedelta(hours=float(row["max_age_hours"]))
           and candidate >= first):
        out.append(candidate)
        candidate -= timedelta(days=1)
    return out


def analysis_time(row, start: datetime) -> datetime | None:
    """The newest analysis at or before ``start``, or None past max age."""

    times = analysis_times(row, start)
    return times[0] if times else None


def _cache_root() -> Path:
    explicit = os.environ.get("GPUWM_SNOW_ANALYSIS_CACHE")
    if explicit:
        return Path(explicit)
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "gpuwm" / "snow-analysis"


def _whole_tar(path: Path) -> bool:
    try:
        with tarfile.open(path) as archive:
            return bool(archive.getnames())
    except (OSError, tarfile.TarError, EOFError):
        return False


def _file(row, date: datetime, root: Path, forcing=(), older=()) -> start_files.StartFile:
    spec = row["transport"]
    name = _fill(spec["file"], date)
    return start_files.StartFile(
        kind="snow", what=_fill(spec["what"], date), why=spec["why"], urls=(_fill(spec["url"], date),),
        path=root / row["id"] / name, about_bytes=spec["about_bytes"], good=_whole_tar, older=tuple(older), tries=3,
        local=start_files.copy_from(forcing, name, _whole_tar))


def _fetch(row, date: datetime, root: Path) -> Path:
    return start_files.fetch(_file(row, date, root))


def _why(error) -> str:
    """Why a file is not here, in few words: the line that says it names the day itself."""
    if not isinstance(error, start_files.StartFileUnavailable) or not error.reasons:
        return start_files.told(error)
    said = "; ".join(f"{urlsplit(url).netloc}: {why}" for url, why in error.reasons.items())
    return said + (f" (a start asks again from {error.until:%H:%M} UTC on)" if error.until else "")


def _reaches(row, lat, lon) -> bool:
    box = row["coverage_box"]
    return bool(field_formula.count(
        "(lat >= south) & (lat <= north) & (lon >= west) & (lon <= east)", lat=lat, lon=lon, south=box["lat"][0],
        north=box["lat"][1], west=box["lon"][0], east=box["lon"][1]))


def _covering(context):
    """``(row, its analysis times)`` of the first analysis that covers the start, or None."""

    rules = load_rules()
    if _disabled(rules):
        return None
    lat, lon = np.asarray(context.latitude, dtype=np.float64), host_arrays.wrap_longitude(context.longitude)
    return next(((row, times) for row in rules["analyses"]
                 if (times := analysis_times(row, context.valid_time)) and _reaches(row, lat, lon)), None)


def wanted_files(context) -> list[start_files.StartFile]:
    """The snow analysis a start asks for (:func:`gpuwm.start_files.wanted`), with the earlier ones that may stand in."""

    found = _covering(context)
    if found is None:
        return []
    row, times = found
    newest, *before = (time.replace(tzinfo=None) for time in times)
    older = [_file(row, date, _cache_root(), context.forcing) for date in before]
    return [_file(row, newest, _cache_root(), context.forcing, older)]


def wanted_hours(context) -> list[start_files.StartFile]:
    """The hourly analyses that carry the snow to the start: from the analysis in the cache, or else from the newest."""

    found, start = _covering(context), _utc(context.valid_time)
    if found is None:
        return []
    row, times = found
    carry, root = row.get("carry"), _cache_root()
    analysed = next((time for time in times if _file(row, time.replace(tzinfo=None), root).cached()), times[0])
    if not carry or start <= analysed or analysed < datetime.fromisoformat(carry["valid_from"].replace("Z", "+00:00")):
        return []
    between, last = _carry_hours(carry, analysed, start)

    def file(hour, names, older=()):
        return _hour_file(carry, hour, names, root, context.forcing, older)

    # The start's own hour may not be posted yet; the reader then takes the one before it.
    older = [file(hour, _WHOLE) for hour in (last - timedelta(hours=1), last - timedelta(hours=2)) if hour > analysed]
    return [file(analysed, _WHOLE), *(file(hour, _WARMTH) for hour in between),
            *([file(last, _WHOLE, older)] if last > analysed else [])]


def _header(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            out[key.strip()] = value.strip()
    return out


def read_nohrsc_member(archive: tarfile.TarFile, stem: str):
    """``(values in metres (ny, nx) float64, NaN for no data; header dict)``."""

    names = archive.getnames()

    def member(suffix):
        hits = [n for n in names if Path(n).name.startswith(stem) and n.endswith(suffix)]
        if not hits:
            raise KeyError(f"{stem}{suffix} is not in the archive")
        return archive.extractfile(hits[0]).read()

    head = _header(gzip.decompress(member(".txt.gz")).decode("latin-1"))
    ny, nx = int(head["Number of rows"]), int(head["Number of columns"])
    if int(head["Data bytes per pixel"]) != 2:
        raise ValueError(f"{stem}: only 2-byte rasters are read")
    units = head["Data units"].lower()
    if not units.startswith("meters"):
        raise ValueError(f"{stem}: units {head['Data units']!r} are not metres")
    divisor = float(units.split("/", 1)[1]) if "/" in units else 1.0
    slope = float(head.get("Data slope", 1.0))
    intercept = float(head.get("Data intercept", 0.0))
    nodata = float(head["No data value"])
    return host_arrays.snow_raster(member(".dat.gz"), (ny, nx), slope=slope, intercept=intercept, divisor=divisor,
                                   missing=nodata, name=stem), head


def _cell_spacing_m(lat: np.ndarray, lon: np.ndarray) -> float:
    """The target grid spacing, from its own mass points (median neighbour)."""

    if lat.ndim != 2 or min(lat.shape) < 2:
        return 0.0
    return host_arrays.cell_spacing(lat, lon)


def sample_footprint(values: np.ndarray, head: Mapping, lat, lon, spacing_m: float):
    """Mean of the valid analysis pixels inside each target cell's footprint.

    The footprint is ``floor(spacing / (2 * pixel))`` pixels each side of the
    nearest pixel along each axis, pixel widths in metres at the cell's
    latitude.  Returns ``(mean (lat's shape), found mask)``.
    """

    raster = [float(head[name]) for name in ("Benchmark x-axis coordinate", "Benchmark y-axis coordinate",
                                             "X-axis resolution", "Y-axis resolution")]
    row, col, hx_cell = host_arrays.footprint_cells(lat, lon, raster, spacing_m)
    hy = int(spacing_m // (2.0 * (math.radians(raster[3]) * 6371000.0)))
    return host_arrays.footprint_mean(values, row, col, hy, hx_cell)


def _sample(values, head, lat, lon, spacing_m):
    """:func:`sample_footprint` for one spacing, or for one per cell: cells of like spacing (within 10 %) go together."""

    if np.ndim(spacing_m) == 0:
        return sample_footprint(values, head, lat, lon, spacing_m)
    mean, found = np.empty(lat.shape), np.empty(lat.shape, bool)
    size, classes = host_arrays.size_classes(spacing_m, 1.1)
    for one, middle in classes:
        like = field_formula.compute("size == one", size=size, one=one)
        cells = (host_arrays.take_flagged(host_arrays.contiguous(value), like) for value in (lat, lon))
        for whole, part in zip((mean, found), sample_footprint(values, head, *cells, middle)):
            host_arrays.put_flagged(whole, like, part)
    return mean, found


#: The records the carry reads from an hourly analysis: index words, GRIB2 discipline, category, parameter, level type.
_CARRY_RECORDS = {
    "air": ("TMP:2 m above ground:anl:", 0, 0, 0, 103),
    "dew": ("DPT:2 m above ground:anl:", 0, 0, 6, 103),
    "water": ("WEASD:surface:anl:", 0, 1, 13, 1),
    "depth": ("SNOD:surface:anl:", 0, 1, 11, 1),
    "land": ("LAND:surface:anl:", 2, 0, 0, 1),
}


#: Which of them are read: all where the snow itself is compared, the warmth in between.
_WHOLE, _WARMTH = ("air", "dew", "water", "depth", "land"), ("air", "dew")


def _hour_file(carry, hour: datetime, names, root: Path, forcing=(), older=()) -> start_files.StartFile:
    from tools import download_hrrr_native_subset as transport

    def select(rows):
        found = []
        for name in names:
            label = _CARRY_RECORDS[name][0]
            at = [k for k, row in enumerate(rows) if row.raw.split(":", 3)[3].startswith(label)]
            if len(at) != 1:
                raise ValueError(f"the index holds {len(at)} records of {label}")
            found += at
        return tuple(sorted(found))

    path, about = carry["path"].format(time=hour), carry["about_bytes"]
    return start_files.StartFile(
        kind="snow-hours", what=carry["what"].format(time=hour), why=carry["start_why"],
        urls=tuple(f"{host}/{path}" for host in carry["hosts"]),
        path=root / carry["id"] / f"{hour:%Y%m%d%H}-{'-'.join(names)}.grib2", older=tuple(older), tries=3,
        about_bytes=about["whole" if len(names) == len(_WHOLE) else "warmth"],
        records=start_files.Records(transport._parse_index, select, lambda url: url + ".idx"),
        local=start_files.records_from(forcing, [Path(path).name], hour,
                                       {_CARRY_RECORDS[name][1:] for name in names}, len(names)))


def _carry_file(carry, hour: datetime, names, root: Path) -> Path:
    """The named records of one hourly analysis as one GRIB2 file, from the first host that has them."""

    return start_files.fetch(_hour_file(carry, hour, names, root))


def _carry_hours(carry, analysed: datetime, start: datetime):
    """``(the hours between, the last one)`` that are read after the hour of the analysis itself."""

    last = start.replace(minute=0, second=0, microsecond=0)
    step, between = timedelta(hours=int(carry["step_hours"])), []
    while analysed + step * (len(between) + 1) < last:
        between.append(analysed + step * (len(between) + 1))
    return between, last


def _carry_decode(path: Path, names):
    """``({name: (ny, nx) float64}, projection)`` of a file :func:`_carry_file` wrote."""

    from gpuwm.grib2_stack import stack_grib2

    select = [dict(key=name, discipline=d, category=c, parameter=p, constituent_type=None, aerosol_type=None,
                   level_type=level, levels=None) for name in names for _, d, c, p, level in (_CARRY_RECORDS[name],)]
    scratch = Path(tempfile.mkdtemp(prefix=".snow-carry-", dir=path.parent))
    try:
        stacked = stack_grib2(path, select, scratch / "decoded")
        projection = stacked[0].projection
        if projection is None:
            raise ValueError(f"{path.name}: expected a Lambert grid")
        return {field.key: host_arrays.owned(field.array[0]) for field in stacked}, dict(projection)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def carry_to_start(row, analysed: datetime, start: datetime, lat, lon, water, depth):
    """The analysis's snow (``water`` kg m-2, ``depth`` m) as it lies at the hour of the start.

    THE BREAKAGE THIS PREVENTS (22 December 2026 21Z, 3 km over the Great Lakes): the 06Z analysis, laid down unchanged
    15 hours later in a thaw, put 2 to 4 inches of snow over lower Michigan where it had gone, and six stations there ran
    13.8 F too cold after two hours.  The other way round, snow that fell after 06Z was missing.

    The row's ``carry`` names an hourly analysis (HRRR).  Between the two hours the snow loses ``melt_mm_per_degree_day``
    for its 2 m temperature above freezing and again for its dew point above freezing (moist air and rain give a melting
    pack their heat), at the pack's own density; and it gains the snow that the hourly analysis itself gained.  The hourly
    analysis's own snow is not taken: it is far too light in the mountains (325 mm where 940 mm is seen) and worse than
    this analysis in a steady cover.  Scores: the row's ``evidence``.

    Returns ``(water, depth, receipt)``; an hour that cannot be read is stepped over, and with none the snow stays as the
    analysis has it, with a warning.
    """

    carry = row.get("carry")
    analysed, start = _utc(analysed), _utc(start)
    hours = (start - analysed).total_seconds() / 3600.0
    if not carry or hours <= 0.0:
        return water, depth, {"hours": 0.0}
    from concurrent.futures import ThreadPoolExecutor

    from gpuwm.ingest.land_state import _donor_grid, _sample_land

    receipt = {"by": carry["id"], "hours": round(hours, 2)}
    try:
        if analysed < datetime.fromisoformat(carry["valid_from"].replace("Z", "+00:00")):
            raise ValueError(f"its archive begins {carry['valid_from']}")
        between, last = _carry_hours(carry, analysed, start)
        whole, warmth, unread = _WHOLE, _WARMTH, {}

        def read(hour, names):
            try:
                path = _carry_file(carry, hour, names, _cache_root())
                try:
                    return _carry_decode(path, names)
                except Exception:
                    path.unlink(missing_ok=True)
                    raise
            except Exception as error:
                unread[f"{hour:%Y-%m-%dT%H}Z"] = start_files.told(error)
                return None

        with ThreadPoolExecutor(max_workers=8) as pool:
            first = pool.submit(read, analysed, whole)
            middle = [pool.submit(read, hour, warmth) for hour in between]
            end, end_hour = read(last, whole), last
            while end is None and end_hour - timedelta(hours=1) > analysed:
                end_hour -= timedelta(hours=1)      # the start's own hour is not posted yet
                end = read(end_hour, whole)
            first, middle = first.result(), [item.result() for item in middle]
        if first is None or end is None:
            raise OSError("; ".join(f"{hour} {why}" for hour, why in sorted(unread.items())))
        projection, land = first[1], field_formula.compute("land > 0.5", land=first[0]["land"])
        series = [(analysed, first[0])] + [(hour, item[0]) for hour, item in zip(between, middle)
                                           if item is not None and hour < end_hour] + [(end_hour, end[0])]
        melted = np.zeros(land.shape)
        spans = [(h1 - h0).total_seconds() for (h0, _), (h1, _) in zip(series, series[1:])]
        # After the last hour there is: its warmth for the first three hours, then the mean one of the way so far.
        rest = (start - end_hour).total_seconds() / 86400.0
        for name, rate in carry["melt_mm_per_degree_day"].items():
            host_arrays.snow_melt(
                melted, [fields[name] for _, fields in series], _MELTING_POINT_K,
                [float(rate) * span / 86400.0 * 0.5 for span in spans], float(rate) * min(rest, 0.125),
                [span * 0.5 for span in spans], float(rate) * (rest - 0.125) if rest > 0.125 else 0.0,
                (end_hour - analysed).total_seconds())
        gained, deeper = host_arrays.snow_gain(end[0]["water"], first[0]["water"], end[0]["depth"], first[0]["depth"])
        x, y = _donor_grid(projection, carry["earth_radius_m"]).latlon_to_ij(lat, lon)
        (melt, fresh, fresh_depth), found = _sample_land(
            host_arrays.stack([melted, gained, deeper]), land, *(field_formula.compute("at - 1.0", at=at) for at in (x, y)),
            int(carry["search_radius_cells"]))
    except Exception as error:  # a per-run fallback, loudly
        _note(f"snow: the analysis of {analysed:%Y-%m-%d %H}Z could not be carried to the start "
              f"({type(error).__name__}: {error}); it is laid down as it was {hours:.0f} h before", warning=True)
        return water, depth, {**receipt, "not_carried": f"{type(error).__name__}: {error}"}
    light, heavy = (float(value) for value in carry["density_kg_m3"])
    new_water, new_depth, (cells, melting, bare, fallen_on), (gone, fallen) = host_arrays.snow_carry(
        water, depth, melt, fresh, fresh_depth, found, (light, heavy, _DEPTH_RULE_DIVISOR, _DEPTH_RULE_FACTOR))
    cells = max(cells, 1)
    receipt.update(
        last_hour=f"{end_hour:%Y-%m-%dT%H}Z", hours_not_read=dict(sorted(unread.items())),
        cells_melting=melting, cells_melted_bare=bare, cells_with_new_snow=fallen_on,
        mean_melted_kg_m2=round(gone / cells, 2), mean_new_kg_m2=round(fallen / cells, 2))
    _note(f"snow: the analysis of {analysed:%Y-%m-%d %H}Z carried {hours:.0f} h to the start by {carry['id']}: "
          f"{receipt['mean_melted_kg_m2']} kg/m2 melted ({receipt['cells_melted_bare']} cell(s) now bare), "
          f"{receipt['mean_new_kg_m2']} kg/m2 of new snow on {receipt['cells_with_new_snow']} cell(s)")
    return new_water, new_depth, receipt


def _ease_edge(row, lat, lon, covered, open_land, old, new, rim=None):
    """The analysis's correction, faded out over the source's snow beyond the analysis's edge.

    THE BREAKAGE THIS PREVENTS: a step in the snow along the Canadian border, the analysis on one side and the source on
    the other.  A cell the analysis does not reach, where the source has snow, takes the mean correction of the 16 nearest
    cells at the edge, whole beside it and none ``edge_km`` away, up to ``edge_most`` times the source's snow (a dusting
    beside a deep pack stays thin); ground the source has bare stays bare.  ``old`` and ``new`` are (water, depth);
    ``rim`` names the cells at the edge, found on the grid when it is None.  Returns ``(water, depth, cells changed)``.
    """

    reach = float((row.get("carry") or {}).get("edge_km", 0.0)) * 1000.0
    if (reach <= 0.0 or not field_formula.count("land & (snow > 0.0)", land=open_land, snow=old[0])
            or not host_arrays.flagged(covered)):
        return new[0], new[1], 0

    if rim is None:
        rim = host_arrays.covered_rim(covered, 4)
    if not host_arrays.flagged(rim):
        return new[0], new[1], 0
    light, heavy = (float(value) for value in row["carry"]["density_kg_m3"])
    return host_arrays.snow_ease_edge(lat, lon, open_land, rim, old, new, reach=reach,
                                      most=float(row["carry"]["edge_most"]), light=light, heavy=heavy)


def snow_on_a_mesh(lat, lon, valid_time: datetime, *, spacing_m, land, neighbours, water, depth):
    """A start's snow on any mesh: the newest analysis carried to ``valid_time`` where it covers land, eased beyond its edge.

    One value per cell: ``lat``, ``lon`` (degrees), ``spacing_m``, ``land`` (bool), ``water`` (kg m-2) and ``depth`` (m) of the
    source; ``neighbours`` is (cells, n) cell numbers, negative where there is none.  Returns ``(water, depth, receipt)``, or
    ``(None, None, receipt)`` with the reason in ``receipt["analysis"]`` when nothing is replaced.
    """

    rules = load_rules()
    if _disabled(rules):
        return None, None, {"analysis": f"off ({rules['opt_out_env']})"}
    lat, land = host_arrays.contiguous(lat), field_formula.flags(land)
    lon = field_formula.compute("(float64(lon) + 180.0) % 360.0 - 180.0", lon=lon)
    old = tuple(host_arrays.contiguous(value) for value in (water, depth))
    start, reasons = _utc(valid_time), []
    for row in rules["analyses"]:
        dates = analysis_times(row, start)
        if not dates:
            reasons.append(f"{row['id']}: no analysis within {row['max_age_hours']} h before {start:%Y-%m-%d %H}Z "
                           f"(archive from {row['valid_from']})")
            continue
        box = row["coverage_box"]
        here = field_formula.compute(
            "land & (lat >= south) & (lat <= north) & (lon >= west) & (lon <= east)", land=land, lat=lat, lon=lon,
            south=box["lat"][0], north=box["lat"][1], west=box["lon"][0], east=box["lon"][1])
        if not host_arrays.flagged(here):
            reasons.append(f"{row['id']}: the mesh lies outside its coverage")
            continue
        read, tried = _read_newest(row, dates, *(
            host_arrays.take_flagged(field, here) for field in (lat, lon, host_arrays.contiguous(spacing_m))))
        if read is None:
            reasons.append(f"{row['id']}: " + "; ".join(tried))
            _note(f"snow: this start has the source's own snow, not the observed analysis {row['id']}: {'; '.join(tried)}",
                  warning=True)
            continue
        date, path, swe, deep, found = read
        if not host_arrays.flagged(found):
            reasons.append(f"{row['id']}: covers none of this mesh's land")
            continue
        covered = host_arrays.put_flagged(np.zeros(lat.shape, bool), here, found)
        swe, deep, carried = carry_to_start(
            row, date, start, host_arrays.take_flagged(lat, covered), host_arrays.take_flagged(lon, covered),
            field_formula.compute("1000.0 * swe", swe=host_arrays.take_flagged(swe, found)),
            host_arrays.take_flagged(deep, found))
        swe = field_formula.compute("maximum(nan_to_num(swe), 0.0)", swe=swe)
        deep = field_formula.compute("where(swe > 0.0, maximum(nan_to_num(deep), 0.0), 0.0)", swe=swe, deep=deep)
        thin = field_formula.compute("(swe > 0.0) & (deep * 1000.0 < swe)", swe=swe, deep=deep)
        deep = field_formula.compute("where(thin, swe / divisor * factor, deep)", thin=thin, swe=swe, deep=deep,
                                     divisor=_DEPTH_RULE_DIVISOR, factor=_DEPTH_RULE_FACTOR)
        new = tuple(host_arrays.put_flagged(host_arrays.owned(value), covered, laid) for value, laid in zip(old, (swe, deep)))
        # The covered cells within four rings of one that is not, as on a grid.
        outside = host_arrays.neither(covered)
        for _ in range(4):
            before = outside
            for beside in np.asarray(neighbours).T:
                outside = field_formula.compute("outside | take(before, maximum(beside, 0)) & (beside >= 0)", outside=outside,
                                                before=before, beside=beside)
        out_water, out_depth, eased = _ease_edge(row, lat, lon, covered, host_arrays.without(land, covered), old, new,
                                                 rim=host_arrays.every(covered, outside))
        return out_water, out_depth, {
            "analysis": row["id"], "analysis_time": f"{date:%Y-%m-%dT%H}Z", "newer_analyses_unreadable": tried,
            "file": str(path), "land_cells_covered": host_arrays.flagged(covered),
            "water_mean_before_kg_m2": round(host_arrays.flagged_range(old[0], covered)[-1], 2),
            "water_mean_after_kg_m2": round(host_arrays.flagged_range(new[0], covered)[-1], 2),
            "depth_rule_cells": host_arrays.flagged(thin), "carried_to_start": carried,
            "cells_eased_beyond_the_edge": eased}
    return None, None, {"analysis": "none: " + "; ".join(reasons)}


def _read_newest(row, dates, lat, lon, spacing_m):
    """``((date, path, water m, depth m, found), tried)`` of the first of ``dates`` that can be read, or ``(None, tried)``."""

    tried, unreachable = [], False
    for date in dates:
        if unreachable and not _file(row, date.replace(tzinfo=None), _cache_root()).cached():
            tried.append(f"{date:%Y-%m-%d %H}Z not asked for, at the same server")
            continue
        try:
            path = _fetch(row, date.replace(tzinfo=None), _cache_root())
            with tarfile.open(path) as archive:
                swe_m, head = read_nohrsc_member(archive, _fill(row["members"]["snow_water"], date))
                depth_m, head_d = read_nohrsc_member(archive, _fill(row["members"]["snow_depth"], date))
            if swe_m.shape != depth_m.shape or any(
                    head[k] != head_d[k] for k in ("Benchmark x-axis coordinate", "Benchmark y-axis coordinate",
                                                   "X-axis resolution", "Y-axis resolution")):
                raise ValueError("snow water and snow depth rasters are on different grids")
            swe, found = _sample(swe_m, head, lat, lon, spacing_m)
            depth, _ = _sample(depth_m, head, lat, lon, spacing_m)
        except Exception as error:  # try the previous analysis, then the forcing, loudly
            tried.append(f"{date:%Y-%m-%d %H}Z {_why(error)}")
            unreachable = unreachable or getattr(error, "no_network", False)
            continue
        return (date, path, swe, depth, found), tried
    return None, tried


def _land(fields, landmask, lake_mask, shape):
    from gpuwm.ingest.soil import _host

    source = landmask if landmask is not None else fields.get("LANDMASK", fields.get("LANDSEA"))
    land = np.ones(shape, bool) if source is None else field_formula.compute("land >= 0.5", land=_host(source))
    return land if lake_mask is None else host_arrays.without(land, field_formula.flags(_host(lake_mask)))


#: ECMWF's snow analysis takes the satellite snow map below this height only (m).  Thinner snow than this is less than a
#: whole cover for the land schemes (kg m-2).  The map's share of snow is taken over this width (m), from ERA5's own spacing.
_HIGH_GROUND_M, _THIN_SNOW_MM, _SHARE_WIDTH_M = 1500.0, 50.0, 28000.0
#: The share of seen snow from which a cell keeps all of its own.
_WHOLE_FROM = 0.5


def keep_seen_snow_on_high_ground(fields, *, context, landmask=None, lake_mask=None, observed=None):
    """ERA5's thin snow on high ground, kept as far as the day's IMS map sees snow there.

    ERA5's snow above 1,500 m is its model's own: a few millimetres over most of Tibet, where the map has bare ground.
    A land scheme takes 5 mm for a cover of a half, and the 2 m air starts that much colder.  THE BREAKAGE THIS PREVENTS (27 November 2026
    00Z): snow on 89 % of the land above 3,000 m in Tibet where GFS has 33 %, and 2 m air up to 12 C colder than from GFS
    after six hours of a 120 km globe.

    A land cell above ``_HIGH_GROUND_M`` with less than ``_THIN_SNOW_MM`` of snow water, where the map sees snow on less
    than half of the 28 km round it, has its water and depth multiplied by twice that share.  On ERA5's own grid the error
    in the snow cover that Noah makes of the water, Tibet above 3,000 m against the map, falls from 0.21, 0.24 and 0.26 to
    0.09, 0.15 and 0.13 (10 February, 5 May and 27 November 2026), and between 1,500 and 3,000 m in the rest of the
    hemisphere from 0.14, 0.09 and 0.15 to 0.11, 0.07 and 0.11.  ECMWF's open data needs none of this.

    The same rule in gpuwm-hex, 24 h at 120 km from 27 November and 10 February 2026 00Z, against 2 m temperature every three
    hours at the stations above 2,000 m in and round Tibet (374 and 260 reports): the mean error goes from -1.27 to -0.76 C
    and from -1.02 to -0.52 C, the mean absolute error from 3.74 to 3.81 C and from 3.97 to 3.90 C.

    Asked of ERA5 only: ``fields`` holds the source's height, and the caller says that its snow is ERA5's.  Returns
    ``(fields, receipt)``; a map that cannot be read keeps the snow, and says so.
    """

    from gpuwm.ingest.lake_ice import acquire_observed_lake_ice, sample_ims_codes, window_radius
    from gpuwm.ingest.soil import _host

    names = [name for name in ("SNOW", "SNOW_EC", "SNOWH") if name in fields]
    height = fields.get("SOURCE_OROGRAPHY")
    if height is None or not {"SNOW", "SNOW_EC"} & set(names):
        return fields, {"map": "not asked: no snow water or no source height in the fields"}
    lat = np.asarray(context.latitude, dtype=np.float64)
    lon = host_arrays.wrap_longitude(context.longitude)
    water = (_host(fields["SNOW"]) if "SNOW" in fields
             else field_formula.compute("1000.0 * water", water=_host(fields["SNOW_EC"])))
    asked = field_formula.compute(
        "(water > 0.0) & (water < thin) & (height >= high) & (lat > 0.0) & land", water=water, thin=_THIN_SNOW_MM,
        height=_host(height), high=_HIGH_GROUND_M, lat=lat, land=_land(fields, landmask, lake_mask, lat.shape))
    if observed is not None:
        asked = host_arrays.without(asked, observed)
    if not host_arrays.flagged(asked):
        return fields, {"map": f"not asked: no thin snow on land above {_HIGH_GROUND_M:.0f} m"}
    try:
        seen, tried = acquire_observed_lake_ice(_utc(context.valid_time).replace(tzinfo=None))
        if seen is None:
            raise OSError("; ".join(tried) or "no map for these days")
        counts, _centre, _read = sample_ims_codes(
            seen.path, host_arrays.take_flagged(lat, asked), host_arrays.take_flagged(lon, asked),
            radius=window_radius(max(_cell_spacing_m(lat, lon), _SHARE_WIDTH_M), seen.source.pixel_m))
    except Exception as error:
        _note("snow: the daily snow map could not be read "
              f"({type(error).__name__}: {error}); ERA5's thin snow stays on high ground it may show bare", warning=True)
        return fields, {"map": f"unreadable: {type(error).__name__}: {error}"}
    factor = host_arrays.put_flagged(np.ones(lat.shape), asked, field_formula.compute(
        "minimum(where(bare + snow > 0, snow / maximum(bare + snow, 1.0), 1.0) / whole, 1.0)", bare=counts[:, 2],
        snow=counts[:, 4], whole=_WHOLE_FROM))
    lower = field_formula.compute("factor < 1.0", factor=factor)
    receipt = {**seen.identity(), "cells_asked": host_arrays.flagged(asked), "cells_lowered": host_arrays.flagged(lower),
               "cells_cleared": field_formula.count("factor == 0.0", factor=factor)}
    if not receipt["cells_lowered"]:
        return fields, receipt
    out = dict(fields)
    for name in names:
        out[name] = field_formula.compute("where(lower, factor * snow, snow)", lower=lower, factor=factor,
                                          snow=_host(fields[name]))
    _note(f"snow: ERA5's thin snow above {_HIGH_GROUND_M:,.0f} m kept as far as {receipt['provider']} "
          f"{seen.valid_time:%Y-%m-%d} sees it: {receipt['cells_lowered']} of {receipt['cells_asked']} land cell(s) "
          f"lowered, {receipt['cells_cleared']} to none")
    return out, receipt


#: Snow lies on ground whose skin is at or below this (K).
_MELTING_K = 273.15


def clear_snow_the_map_sees_as_sea(fields, *, context, landmask=None, lake_mask=None, observed=None):
    """Take a coarse source's snow off a warm coastal land cell the daily IMS map sees as open sea.

    THE BREAKAGE THIS PREVENTS (ECMWF open data, 19 December 2026 12Z, 3 km over southern Norway): the 0.25 degree snow
    water of the mountains lay on the coast, 19.5 mm at Floro and 6.5 mm at Trondheim, where the air was 47 F, and those
    stations ran 8.0 and 7.7 F too cold.  The 1 km map has open sea at every pixel of such a cell, so it has nothing to
    say of snow there: the snow comes from the source's grid alone.  A land cell whose skin starts above freezing and
    whose pixels are all open sea loses its snow.  Land the map does see keeps the source's snow: taking it off land the
    map showed bare made the 2 m temperature worse on a March day (2.21 to 3.02 F at the seven stations it touched).

    ``observed`` marks cells a snow-water analysis already set.  Returns ``(fields, receipt)``; a map that cannot be
    read keeps the snow, and says so.
    """

    from gpuwm.ingest.lake_ice import acquire_observed_lake_ice, sample_ims_codes, window_radius
    from gpuwm.ingest.soil import _host

    names = [name for name in ("SNOW", "SNOW_EC", "SNOWH") if name in fields]
    skin = next((fields[name] for name in ("SKINTEMP", "TSK") if name in fields), None)
    if not names or skin is None:
        return fields, {"map": "not asked: no snow or no skin temperature in the fields"}
    lat = np.asarray(context.latitude, dtype=np.float64)
    lon = host_arrays.wrap_longitude(context.longitude)
    snowy = np.zeros(lat.shape, bool)
    for name in names:
        snowy = field_formula.compute("snowy | (snow > 0.0)", snowy=snowy, snow=_host(fields[name]))
    asked = field_formula.compute(
        "snowy & (skin > melting) & (lat > 0.0) & land", snowy=snowy, skin=_host(skin), melting=_MELTING_K, lat=lat,
        land=_land(fields, landmask, lake_mask, lat.shape))
    if observed is not None:
        asked = host_arrays.without(asked, observed)
    if not host_arrays.flagged(asked):
        return fields, {"map": "not asked: no snow on land above freezing"}
    try:
        seen, tried = acquire_observed_lake_ice(_utc(context.valid_time).replace(tzinfo=None))
        if seen is None:
            raise OSError("; ".join(tried) or "no map for these days")
        counts, _centre, _read = sample_ims_codes(
            seen.path, host_arrays.take_flagged(lat, asked), host_arrays.take_flagged(lon, asked),
            radius=window_radius(_cell_spacing_m(lat, lon), seen.source.pixel_m))
    except Exception as error:
        _note("snow: the daily snow map could not be read "
              f"({type(error).__name__}: {error}); the source's snow stays on coast the map may see as sea", warning=True)
        return fields, {"map": f"unreadable: {type(error).__name__}: {error}"}
    # Codes: 1 open sea, 2 bare land, 3 sea ice, 4 snow on land; 0 off the map.
    sea = host_arrays.put_flagged(np.zeros(lat.shape, bool), asked, field_formula.compute(
        "(sea > 0) & (bare == 0) & (ice == 0) & (snow == 0)", sea=counts[:, 1], bare=counts[:, 2], ice=counts[:, 3],
        snow=counts[:, 4]))
    receipt = {**seen.identity(), "cells_asked": host_arrays.flagged(asked), "cells_cleared": host_arrays.flagged(sea)}
    if not receipt["cells_cleared"]:
        return fields, receipt
    out = dict(fields)
    for name in names:
        out[name] = field_formula.compute("where(sea, 0.0, snow)", sea=sea, snow=_host(fields[name]))
    _note(f"snow: {receipt['provider']} {seen.valid_time:%Y-%m-%d} sees open sea only on {receipt['cells_cleared']} of "
          f"{receipt['cells_asked']} land cell(s) with snow and a skin above freezing; the source's snow there is gone")
    return out, receipt


def apply_snow_analysis(fields, *, context, landmask=None, lake_mask=None):
    """The start's snow against what was observed: :func:`_replace_with_analysis`, then snow on coast the map sees as
    sea, then ERA5's thin snow on high ground.

    Returns ``(fields, receipt)``; ``fields`` is the input mapping itself whenever nothing changes.
    """

    # SNOW_EC is ERA5's name for its snow water, and no other source's.
    era5 = "SNOW_EC" in fields
    fields, receipt, observed = _replace_with_analysis(
        fields, context=context, landmask=landmask, lake_mask=lake_mask)
    if context is None or _disabled(load_rules()):
        return fields, receipt
    fields, coast = clear_snow_the_map_sees_as_sea(
        fields, context=context, landmask=landmask, lake_mask=lake_mask, observed=observed)
    receipt = {**receipt, "coast": coast}
    if not era5:
        return fields, receipt
    fields, high = keep_seen_snow_on_high_ground(
        fields, context=context, landmask=landmask, lake_mask=lake_mask, observed=observed)
    return fields, {**receipt, "high_ground": high}


def _replace_with_analysis(fields, *, context, landmask=None, lake_mask=None):
    """Replace the forcing's SNOW/SNOWH with an observed analysis where it covers.

    ``context`` is :class:`gpuwm.ingest.land_state.LandStateContext` (where
    and when).  Returns ``(fields, receipt, cells set or None)``; ``fields``
    is the input mapping itself whenever nothing is replaced.
    """

    rules = load_rules()
    if _disabled(rules):
        return fields, {"analysis": f"off ({rules['opt_out_env']})"}, None
    if context is None:
        return fields, {"analysis": "none: this route passed no domain context"}, None
    from gpuwm.ingest.soil import _host

    start = _utc(context.valid_time)
    reasons = []
    for row in rules["analyses"]:
        dates = analysis_times(row, start)
        if not dates:
            reasons.append(f"{row['id']}: no analysis within {row['max_age_hours']} h "
                           f"before {start:%Y-%m-%d %H}Z (archive from {row['valid_from']})")
            continue
        lat = np.asarray(context.latitude, dtype=np.float64)
        lon = host_arrays.wrap_longitude(context.longitude)
        if not _reaches(row, lat, lon):
            reasons.append(f"{row['id']}: the domain lies outside its coverage")
            continue
        spacing = _cell_spacing_m(lat, lon)
        read, tried = _read_newest(row, dates, lat, lon, spacing)
        if read is None:
            reasons.append(f"{row['id']}: " + "; ".join(tried))
            _note(f"snow: this start has the forcing's own snow, not the observed analysis {row['id']}: {'; '.join(tried)}",
                  warning=True)
            continue
        date, path, swe, depth, found = read
        if tried:
            _note(f"snow: {row['id']} newest analysis not readable ({'; '.join(tried)}); "
                  f"using {date:%Y-%m-%d %H}Z", warning=True)
        if "SNOW" in fields:
            snow = _host(fields["SNOW"])
            source_field = "SNOW"
        elif "SNOW_EC" in fields:
            snow = field_formula.compute("1000.0 * water", water=_host(fields["SNOW_EC"]))
            source_field = "SNOW_EC"
        else:
            snow = np.zeros(lat.shape)
            source_field = None
        if snow.shape != lat.shape:
            reasons.append(f"{row['id']}: snow field shape {snow.shape} is not the grid {lat.shape}")
            continue
        if "SNOWH" in fields:
            snowh = _host(fields["SNOWH"])
        else:
            # The forcing's own depth rule, applied now, so a cell the
            # analysis does not cover keeps exactly the depth it had.
            snowh = field_formula.compute("snow / divisor * factor", snow=snow, divisor=_DEPTH_RULE_DIVISOR,
                                          factor=_DEPTH_RULE_FACTOR)
        land = _land(fields, landmask, lake_mask, lat.shape)
        covered, uncovered = host_arrays.every(land, found), host_arrays.without(land, found)
        if not host_arrays.flagged(covered):
            reasons.append(f"{row['id']}: covers none of this domain's land")
            continue
        swe, depth, carried = carry_to_start(row, date, start, lat, lon, field_formula.compute("1000.0 * swe", swe=swe), depth)
        # A footprint mean can pair snow water with too little depth (a
        # density above water); real.exe's 200 kg m-3 rule stands in there.
        _, _, *laid, before, after, ruled, deep, density = host_arrays.analysed_snow(
            swe, depth, covered, snow, snowh, _DEPTH_RULE_DIVISOR, _DEPTH_RULE_FACTOR)
        out = dict(fields)
        out["SNOW"], out["SNOWH"], eased = _ease_edge(
            row, lat, lon, covered, uncovered, (snow, snowh), tuple(laid))
        receipt = {
            "analysis": row["id"],
            "analysis_time": f"{date:%Y-%m-%dT%H}Z",
            "newer_analyses_unreadable": tried,
            "file": str(path),
            "replaced": source_field,
            "footprint_spacing_m": round(spacing, 1),
            "land_cells_covered": host_arrays.flagged(covered),
            "land_cells_not_covered": host_arrays.flagged(uncovered),
            "swe_mean_before_kg_m2": round(before, 2),
            "swe_mean_after_kg_m2": round(after, 2),
            "density_median_kg_m3": round(density, 1) if deep else None,
            "depth_rule_cells": ruled,
            "carried_to_start": carried,
            "cells_eased_beyond_the_edge": eased,
        }
        _note(f"snow: {row['id']} {date:%Y-%m-%d %H}Z on {receipt['land_cells_covered']} of "
              f"{host_arrays.flagged(land)} land cell(s); mean SWE {before:.1f} -> "
              f"{receipt['swe_mean_after_kg_m2']:.1f} kg/m2 (gpuwm/data/snow/snow-analysis.v1.json)")
        return out, receipt, covered
    return fields, {"analysis": "none: " + "; ".join(reasons)}, None


__all__ = ["analysis_time", "analysis_times", "apply_snow_analysis", "carry_to_start", "clear_snow_the_map_sees_as_sea", "keep_seen_snow_on_high_ground", "load_rules",
           "read_nohrsc_member", "sample_footprint", "snow_on_a_mesh"]

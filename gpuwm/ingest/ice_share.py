"""How much of a sea-ice cell is ice, where the start's source says only that it is ice.

THE DEFECT.  HRRR publishes its sea ice as 0 or 1.  A run that keeps the share of the ice (``fractional_seaice = 1``,
the default with HRRR's physics) started every ice cell closed from side to side, and gave the ice its default 1 m,
where the GFS analysis of the same hour has on average 0.77 to 0.78 of the cell under ice of 0.4 to 0.5 m
(``gpuwm/data/ice-share.v1.json`` names the three days).  The open water between floes gives the winter air most of
the heat and vapour the sea gives it.

THE RULE.  A sea cell the source calls ice takes the share and the thickness of the nearest analysis cells that hold
ice; the source still says where the ice is, so a cell with no ice near it in the analysis keeps its 1.  Lakes are not
touched: the lake analysis gives them their own share (:mod:`gpuwm.ingest.lake_state`).  An analysis is a table row.
Strict numerics and the ``wrf_compat`` water policy keep the source's own ice, as WPS does.  An analysis that cannot
be fetched leaves the source's ice for that run and says so.
"""
from __future__ import annotations

import dataclasses
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import shutil
import sys
import tempfile
from urllib.error import HTTPError, URLError

import numpy as np

_TABLE = Path(__file__).resolve().parent.parent / "data" / "ice-share.v1.json"
_SCHEMA = "gpuwm-ice-share-v1"
#: K.  Sea water beside ice, as the surface physics holds it.
_SEA_K = 271.4
_SAID: set = set()
_KEPT_AS = "ice.grib2"


#: The mapping name of HRRR's native files, whose own reader carries none.
HRRR_NATIVE = "noaa-hrrr-native-hybrid-grib2"


def load_rows(path: Path | None = None) -> list:
    table = json.loads((path or _TABLE).read_text(encoding="utf-8"))
    if table.get("schema") != _SCHEMA:
        raise ValueError(f"{path or _TABLE}: schema is not {_SCHEMA}")
    return table["analyses"]


def row_for(source):
    """The table row for a source by its mapping's name, or None: the source has its own share, or no ice."""
    return next((row for row in load_rows() if source in row["for_sources"]), None)


def analysis_times(row, start: datetime) -> list:
    """The analyses at or before ``start``, the latest first."""
    start = start.replace(tzinfo=timezone.utc) if start.tzinfo is None else start.astimezone(timezone.utc)
    step = int(row["every_hours"])
    last = start.replace(minute=0, second=0, microsecond=0) - timedelta(hours=start.hour % step)
    first = datetime.fromisoformat(row["valid_from"].replace("Z", "+00:00"))
    times = [last - timedelta(hours=age) for age in range(0, int(row["max_age_hours"]) + 1, step)]
    return [when for when in times if when >= first]


def in_cache(row, when: datetime, root: Path) -> bool:
    """Whether the analysis of ``when`` lies in the cache."""
    from gpuwm.ingest.start_air import _complete_grib

    return _complete_grib(root / row["id"] / f"{when:%Y%m%d%H}" / _KEPT_AS)


def read(row, when: datetime, root: Path):
    """``(share, thickness)`` of one analysis, north to south from 90 N and eastward from 0 E."""
    from gpuwm.grib2_stack import stack_grib2
    from gpuwm.ingest.start_air import fetch_records

    records = row["records"]
    path = fetch_records(row, when, root, [(r["variable"], r["level"]) for r in records.values()], _KEPT_AS)
    selectors = [dict(key=key, discipline=r["grib"][0], category=r["grib"][1], parameter=r["grib"][2],
                      constituent_type=None, aerosol_type=None, level_type=1, levels=None)
                 for key, r in records.items()]
    scratch = Path(tempfile.mkdtemp(prefix=".ice-share-", dir=path.parent))
    try:
        fields = {field.key: np.array(field.array, dtype=np.float64)
                  for field in stack_grib2(path, selectors, scratch / "decoded")}
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    out = [values.reshape(values.shape[-2:]) for values in (fields["share"], fields["thickness"])]
    rows, columns = out[0].shape
    if columns != 2 * (rows - 1):
        raise ValueError(f"{row['id']}: a whole-globe grid was expected, not {rows} x {columns}")
    return tuple(out)


def onto(share, thickness, latitude, longitude):
    """``(share, thickness, found)`` at the given places, from the analysis cells around them that hold ice.

    The four around a place, weighted by nearness; where none of them has ice, the nearest of the sixteen around it.
    Open water beside the ice does not thin it: the source has drawn that edge already, on its own finer grid.
    """
    from gpuwm.ingest import field_formula, host_arrays

    step = 360.0 / share.shape[1]
    return host_arrays.ice_onto(
        share, thickness, field_formula.compute("(90.0 - float64(latitude)) / step", latitude=latitude, step=step),
        field_formula.compute("(float64(longitude) % 360.0) / step", longitude=longitude, step=step),
        field_formula.compute("cosine_of_degrees(latitude)", latitude=latitude))


def given(met, grid, cfg, *, source, lake, land, policy=None, cache_dir=None, receipt=None):
    """``met``, the start on its grid, with the analysis's ice share and thickness on the sea cells the source calls ice.

    ``source`` is the mapping's name (:data:`HRRR_NATIVE` for HRRR's native files).  ``met`` itself is returned where
    nothing changes: no sea ice, a source that has its own share, strict numerics.
    """
    from gpuwm.ingest import field_formula, host_arrays
    from gpuwm.ingest.ice_snow import THICKNESS
    from gpuwm.ingest.open_water import beyond_wps
    from gpuwm.wrf_exact import ENABLED as wrf_exact

    row = row_for(source)
    name = next((name for name in ("XICE", "SEAICE") if name in met.fields), None)
    if row is None or name is None or wrf_exact or not beyond_wps(policy):
        return met

    def host(value):
        return np.asarray(value.get() if hasattr(value, "get") else value)

    old = host(met.fields[name])
    sea = field_formula.compute("(old > 0.0) & (old <= 1.0) & ~land & ~lake", old=old, land=field_formula.flags(land),
                                lake=field_formula.flags(lake))
    cells = host_arrays.flagged(sea)
    if not cells:
        return met
    from gpuwm.ingest.start_air import _cache_root
    from gpuwm.start_files import told
    found, failures, offline, root = None, [], False, _cache_root(cache_dir)
    for when in analysis_times(row, met.valid_time):
        if offline and not in_cache(row, when, root):
            continue
        try:
            found = when, *read(row, when, root)
            break
        except Exception as error:  # the analysis before it, then the source's own ice, with a word
            failures.append(f"{when:%Y-%m-%d %H}Z {told(error)}")
            # Without a network each further analysis takes the download's 30 s of retries: only kept files from here on.
            offline = offline or (isinstance(error, (URLError, TimeoutError, ConnectionError))
                                  and not isinstance(error, HTTPError))
    if found is None:
        why = "; ".join(failures) or f"the archive begins on {row['valid_from'][:10]}"
        print(f"warning: sea ice: {cells:,} sea cells start wholly covered with ice, as {row['source_label']} "
              f"publishes them (yes or no); their share of ice was not read ({row['id']}: {why})", file=sys.stderr, flush=True)
        if receipt is not None:
            receipt["sea_ice_share"] = {"analysis": None, "why": why, "sea_ice_cells": cells}
        return met
    when, share, thickness = found
    latitude, longitude = (host_arrays.take_flagged(host_arrays.contiguous(host(value)), sea) for value in grid.latlon_mass())
    part, thick, near = onto(host_arrays.contiguous(share), host_arrays.contiguous(thickness), latitude, longitude)
    fractional = int(getattr(cfg, "fractional_seaice", 0)) == 1
    # A cell stays ice: the source has said that it is (real.exe drops a share under 0.02).
    part = (field_formula.compute("where(near, clip(part, 0.02, 1.0), 1.0)", near=near, part=part) if fractional
            else np.ones(near.shape))
    fields, ones = dict(met.fields), host_arrays.take_flagged(old, sea)

    def put(field, values, start=None):
        like = met.fields[name]
        new = host_arrays.owned(host(met.fields[field]) if start is None else start, np.float32)
        host_arrays.put_flagged(new, sea, values)
        if hasattr(like, "get"):
            import cupy as cp
            new = cp.asarray(new)
        fields[field] = new

    put(name, field_formula.compute("ones * part", ones=ones, part=part, dtype=np.float32))
    put(THICKNESS, field_formula.compute("where(near, thick, 0.0)", near=near, thick=thick, dtype=np.float32),
        start=np.zeros(old.shape, dtype=np.float32))
    if fractional and int(getattr(cfg, "sf_surface_physics", 0)) != 3 and "SKINTEMP" in fields:
        # The source's skin is its ice's.  A land model other than RUC (whose start mixes the two itself) takes a cell's
        # skin as ice and water together, and would read ice far colder than it is out of the ice's own.
        put("SKINTEMP", field_formula.compute(
            "part * minimum(skin, sea) + (1.0 - part) * sea", part=part, sea=_SEA_K,
            skin=host_arrays.take_flagged(host(met.fields["SKINTEMP"]), sea)))
    found = host_arrays.flagged(near)
    note = {"analysis": row["id"], "valid_time": f"{when:%Y-%m-%dT%H:00:00Z}", "sea_ice_cells": cells,
            "cells_with_ice_in_the_analysis": found,
            "mean_share": round(host_arrays.flagged_range(part, near)[-1], 3) if fractional and found else None,
            "mean_thickness_m": round(host_arrays.flagged_range(thick, near)[-1], 3) if found else None}
    if receipt is not None:
        receipt["sea_ice_share"] = note
    key = (old.shape, when)
    if key not in _SAID:
        _SAID.add(key)
        rest = cells - found
        what = [] if note["mean_share"] is None else [f"ice on {100.0 * note['mean_share']:.0f} % of a cell on average"]
        what += [] if note["mean_thickness_m"] is None else [f"{note['mean_thickness_m']:.2f} m thick"]
        kept = f"; {rest:,} with no ice near them there keep the source's whole cover" if rest else ""
        print(f"note: sea ice: {row['source_label']} says only yes or no; {found:,} of {cells:,} sea cells take "
              f"the GFS analysis of {when:%Y-%m-%d %H}Z{': ' * bool(what)}{', '.join(what)}{kept}", file=sys.stderr, flush=True)
    return dataclasses.replace(met, fields=fields)

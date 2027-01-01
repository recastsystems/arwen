"""The ``[fetch]`` table of a configuration that names no source yet.

``gpuwm import-namelist`` writes the domains, the physics and the times of a
WRF namelist pair.  A namelist does not say which model's files drive the run,
so the configuration carries no ``[fetch]`` table, and ``gpuwm go`` could
only answer that one was missing.  This module fills the table from the
configuration itself: its start, its length and its outer domain, for the
source the user names (``gpuwm go CONFIG --source NAME`` and
``gpuwm import-namelist --source NAME``).
"""

from __future__ import annotations

import math
from datetime import timedelta
from pathlib import Path
from gpuwm.config_authority import read_config_text

from gpuwm.prep_output import shell_word


class SourceRefusal(ValueError):
    """The named source cannot drive this configuration; the message says why."""


#: How far back from the start a run may take its cycle.
_CYCLE_SEARCH_HOURS = 24


def names_a_source(payload: dict) -> bool:
    """Whether a parsed configuration already says where its weather comes from."""

    fetch = payload.get("fetch")
    return "case_data" in payload or bool(isinstance(fetch, dict) and fetch.get("source"))


def _projection(experiment) -> dict:
    projection = experiment.projection
    return {name: getattr(projection, name) for name in (
        "map_proj", "ref_lat", "ref_lon", "truelat1", "truelat2", "stand_lon")}


def _window(source: str, start, run_hours: float):
    """``(cycle, lead, cadence, length)`` of the newest cycle at or before START that serves the run."""

    from gpuwm import fetch_routes
    from gpuwm.domain_wizard import fetch_window
    from gpuwm.source_adapters import get_source_adapter
    from gpuwm.source_cycles import cycle_grid_for

    analysis = get_source_adapter(source).max_forecast_hour == 0
    grid = cycle_grid_for(source)
    if grid is None:
        raise SourceRefusal(
            f"gpuwm knows no run times for {source}, so it cannot choose the run that starts "
            "this configuration. Next: write the [fetch] table by hand, or take another source "
            "(gpuwm sources lists them).")
    route = fetch_routes.table_route(source)
    said = None
    for lead in range(1 if analysis else _CYCLE_SEARCH_HOURS + 1):
        cycle = start - timedelta(hours=lead)
        if cycle.hour not in grid.hours and not analysis:
            continue
        try:
            cadence, length = fetch_window(source, run_hours, lead, cycle=cycle)
            horizon = None if analysis else grid.horizon(cycle)
            if horizon is not None and lead + length > horizon:
                raise ValueError(f"the {cycle:%Y-%m-%d %H} UTC run of {source} ends {horizon} hours "
                                 f"after its start, and this forecast needs hour {lead + length}")
            if route is not None:
                fetch_routes.resolve_leads(route, cycle, length, cadence=cadence, start_hour=lead)
        except ValueError as error:
            said = said or str(error)
            continue
        return cycle, lead, cadence, length
    raise SourceRefusal(
        f"no run of {source} in the {_CYCLE_SEARCH_HOURS} hours up to {start:%Y-%m-%d %H:%M} UTC "
        f"reaches {run_hours:g} hours from there"
        + (f": {said}" if said else "") + ". Next: take a source with longer runs "
        "(gfs reaches 16 days), or shorten the forecast.")


def fetch_table_for(experiment, source: str, *, out: str | None = None) -> dict:
    """The ``[fetch]`` table that drives EXPERIMENT from SOURCE."""

    from gpuwm.domain_wizard import (
        fetch_area_hint, source_fetch_takes_a_crop_box, source_has_fetch_front_door)
    from gpuwm.fetch import validate_fetch_hints
    from gpuwm.source_adapters import get_source_adapter
    from gpuwm.source_coverage import config_source_coverage_refusal

    try:
        adapter = get_source_adapter(source)
    except ValueError:
        raise SourceRefusal(f"no source is called {source}. Next: gpuwm sources") from None
    name = str(source).strip().lower()
    if experiment.projection is None or not experiment.vertical.p_top:
        raise SourceRefusal(
            "this configuration has no map projection and model top, so no model's files can start it.")
    if not source_has_fetch_front_door(name):
        raise SourceRefusal(
            f"{adapter.display_title} is not a source this command can write in: its files are named "
            "in the configuration one by one. Next: gpuwm domain --source " + name + " --help, or take "
            "a source that gpuwm go downloads by itself (hrrr, rrfs, gfs).")
    start = experiment.start_time
    if start is None or start.minute or start.second or start.microsecond:
        raise SourceRefusal(
            f"the forecast starts at {start}; a run of {name} starts on a whole hour. "
            "Next: set [experiment] start_time to one.")
    uncovered = config_source_coverage_refusal(experiment, name, source_option="--source")
    if uncovered is not None:
        raise SourceRefusal(uncovered)
    run_hours = float(experiment.run_seconds) / 3600.0
    cycle, lead, cadence, length = _window(name, start, run_hours)
    root = experiment.root.run
    table: dict = {"source": name, "cycle": cycle.strftime("%Y-%m-%dT%H"), "hours": length}
    if source_fetch_takes_a_crop_box(name):
        table["area"] = fetch_area_hint(_projection(experiment), int(root.nx), int(root.ny), source=name,
                                        root_dx_m=float(root.dx), target_option="the domain")
    if name == "era5":
        table["era5_provider"] = "arco"
    if out is not None:
        table["out"] = out
    if cadence is not None:
        table["cadence"] = int(cadence)
    if lead:
        table["forecast_start_hour"] = lead
    validate_fetch_hints(table, source=f"--source {name}")
    return table


def with_source(text: str, source: str, *, label: str, out: str | None = None,
                target: Path | None = None) -> str:
    """Append the fetch table and, for ERA5, the matching local file declarations."""

    import tomllib

    from gpuwm.domain_wizard import experiment_from_text
    from gpuwm.toml_document import emit_experiment_toml

    if names_a_source(tomllib.loads(text)):
        raise SourceRefusal(f"{label} names its source already.")
    table = fetch_table_for(experiment_from_text(text, source=label), source, out=out)

    tables = {"fetch": table}
    if table["source"] == "era5":
        from gpuwm.domain_wizard import _PACKAGED_VTABLE
        from gpuwm.fetch import era5_combined_name

        config = target or Path(label)
        root = Path(table.setdefault("out", f"data/{config.stem}"))
        tables["case_data"] = {
            "forcing": [(root / era5_combined_name(table["era5_provider"])).as_posix()],
            "forcing_interval_s": table["cadence"] * 3600,
            "vtable": _PACKAGED_VTABLE.name,
            "wps_namelist": f"{config.stem}.namelist.wps",
            "geog_root": "${GPUWM_CASE_DATA_ROOT}/WPS_GEOG",
            "sfcp_to_sfcp": True,
            "output_domain": 1,
            "output_title": f"gpuwm {config.stem}",
        }
    text = (text.rstrip("\n") + "\n\n# Where the weather comes from: the newest run of this model at the start above.\n"
            + emit_experiment_toml(tables))
    experiment_from_text(text, source=label)
    return text


def write_era5_inputs(config: Path, text: str) -> None:
    """Supply the two companions named by an imported ERA5 configuration.

    The ordinary import only writes WPS for a nondefault geography. ERA5
    also reads the file on default grids. Keep user files in either case.
    """
    from gpuwm.companion_domains import imported_wps_text
    from gpuwm.domain_wizard import _PACKAGED_VTABLE
    from gpuwm.explain import warn

    vtable = config.with_name(_PACKAGED_VTABLE.name)
    if vtable.exists():
        if vtable.read_bytes() != _PACKAGED_VTABLE.read_bytes():
            warn(f"kept your existing {vtable} (it differs from the packaged {_PACKAGED_VTABLE.name})")
    else:
        with vtable.open("xb") as stream:
            stream.write(_PACKAGED_VTABLE.read_bytes())
    wps = config.with_suffix(".namelist.wps")
    if not wps.exists():
        rendered = imported_wps_text(text, config, config, None)
        with wps.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(rendered)


def suggested_source(experiment) -> str:
    """A source that covers the configuration at its start: HRRR inside its area, else GFS."""

    from gpuwm.source_availability import availability, parse_cycle

    for name in ("hrrr", "gfs"):
        try:
            fetch_table_for(experiment, name)
            earliest = availability(name, math.ceil(experiment.run_seconds / 3600))["earliest"]
            if earliest and experiment.start_time < parse_cycle(earliest):
                continue
        except (ValueError, NotImplementedError):
            continue
        return name
    return "gfs"


def go_config_with_source(args, config: Path) -> Path:
    """``gpuwm go CONFIG --source NAME`` where CONFIG names no source: a copy that does.

    The user's file is left as it is.  The copy goes beside it, named after
    the source, so relative paths in it keep their meaning and the command
    may be typed again.
    """

    source = str(args.source)
    out = config.with_name(f"{config.stem}-{source}{config.suffix}")
    text = with_source(read_config_text(config), source, label=str(config), target=out)
    if out.is_file():
        if out.read_text(encoding="utf-8") != text:
            raise SourceRefusal(
                f"{out} is there already and holds something else. Next: run it as it is "
                f"(gpuwm go {shell_word(out)}), or move it away.")
    else:
        out.write_text(text, encoding="utf-8", newline="\n")
    companion = config.with_name(f"{config.stem}.namelist.wps")
    copied = out.with_name(f"{out.stem}.namelist.wps")
    from gpuwm.companion_domains import (
        imported_geog_data_res, imported_wps_text, is_imported_wps)

    if copied.is_file() and is_imported_wps(copied):
        copied.unlink()     # of an earlier import: the pair may name other geography now
    if companion.is_file() and not copied.exists():
        if is_imported_wps(companion):
            # The importer's own: written again with the spacing in time of
            # this source's files, which the import could not know.
            copied.write_text(imported_wps_text(text, out, out, imported_geog_data_res(companion)),
                              encoding="utf-8", newline="\n")
        else:
            copied.write_bytes(companion.read_bytes())
    if source.strip().lower() == "era5":
        write_era5_inputs(out, text)
    return out


def next_step(text: str, output: Path | None, *, source: str | None = None) -> str:
    """The last lines of ``gpuwm import-namelist``: the command that runs what it made."""

    from gpuwm.domain_wizard import experiment_from_text

    if output is None:
        return "Next: the same command with --output FILE.toml writes the configuration."
    typed = shell_word(output)
    if source is not None:
        return f"Next: gpuwm go {typed}"
    try:
        name = suggested_source(experiment_from_text(text, source=str(output)))
    except (ValueError, NotImplementedError):
        name = "gfs"
    return (f"Next: gpuwm go {typed} --source {name}\n"
            "  A namelist does not say which model's files start the run; --source does "
            "(hrrr, rrfs, gfs; gpuwm sources lists them all).\n"
            f"  With met_em files from WPS instead: gpuwm run {typed} --met-em DIR")

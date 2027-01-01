"""``gpuwm point RUN --point PLACE``: a run's forecast at a place, as a printed table and the meteogram.

Every run that keeps its sounding store folds each fixed grid's hourly column files into one point-forecast time
series, ``<run>/columns/<domain>/series.wser`` (rw-store ``rw-store.series.v1``, :mod:`gpuwm.live_columns`).  This
command reads it through ``rw_hex_points --series``, the Rust reader in the engine's point renderer: the place is found
on the grid from the file alone, every stored plane is sampled at every time (bilinear from the four stored corners,
each the f32 the hourly file holds), the table is printed, and gpuwm-hex's meteogram (2 m temperature and dewpoint,
10 m wind, pressure, precipitation) is drawn for the place.

THE GAP THIS CLOSES (item 395): the series file was written by every run and read by nothing, so a point forecast from
a run could only be had from the website, and the meteogram was drawn for hex's MPAS history alone.

A place on several grids is read from the finest (the highest-numbered domain that holds it); ``--domain`` names one.
A place on none is refused by name.  The meteogram asked for and not drawn exits 69, as a run whose maps were not
drawn does; the table is printed first either way.
"""
from __future__ import annotations

import csv
import math
import subprocess
import sys
from pathlib import Path

from gpuwm.config_authority import read_config_tables
from gpuwm.soundings import SERIES_NAME, point

#: The ``--abi`` token of an ``rw_hex_points`` that reads series files.
SERIES_TOKEN = "SERIES"
#: Exit code when the meteogram was asked for and not drawn (the table was printed): the code a run whose maps were
#: not drawn exits with.
EXIT_NOT_DRAWN = 69
KNOTS = 1.943_844_5


def series_files(run: Path, domain: str | None = None) -> list[tuple[str, Path]]:
    """The run's series files as ``(domain, path)``, finest grid first (``d03`` before ``d01``).

    ``run`` is a run folder (its ``columns/`` store), a column store, or one ``series.wser``."""
    run = Path(run)
    if run.is_file():
        return [(run.parent.name, run)]
    stores = [run / "columns", run] if (run / "columns").is_dir() else [run]
    found: list[tuple[str, Path]] = []
    for store in stores:
        for path in sorted(store.glob(f"*/{SERIES_NAME}")):
            if path.parent.name != "members":
                found.append((path.parent.name, path))
        if found:
            break
    if domain is not None:
        found = [row for row in found if row[0] == domain]
    if not found:
        store = run / "columns" if (run / "columns").is_dir() else run
        held = sorted(p.parent.name for p in store.glob("*/*.wcol")) if store.is_dir() else []
        if held:
            remedy = (f"its hourly column files are there ({', '.join(sorted(set(held)))}); fold them with "
                      f"`gpuwm soundings --series {store}`")
        else:
            remedy = (f"the run kept no sounding store (run with --no-soundings or GPUWM_COLUMNS=off?); write it from "
                      f"the histories with `gpuwm soundings {run} --columns {run / 'columns'}`, then "
                      f"`gpuwm soundings --series {run / 'columns'}`")
        where = f" for domain {domain}" if domain else ""
        raise ValueError(f"no point-forecast series ({SERIES_NAME}){where} under {run}: {remedy}")
    return sorted(found, key=lambda row: row[0], reverse=True)


def run_folder(run: Path) -> Path:
    """The run folder behind a run folder, its column store or one of its series files."""
    run = Path(run)
    if run.is_file():
        store = run.parent.parent
        return store.parent if store.name == "columns" else run.parent
    if run.name == "columns" and not (run / "columns").is_dir():
        return run.parent
    return run


def run_start(run: Path) -> str | None:
    """The run's start time from its ``run-config.toml`` (``start_time``), else None (the series' first time)."""
    path = Path(run) / "run-config.toml"
    if not path.is_file():
        return None
    try:
        config = read_config_tables(path)
    except (OSError, ValueError):
        return None
    stack = [config]
    while stack:
        table = stack.pop(0)
        value = table.get("start_time")
        if value is not None:
            return value.isoformat() if hasattr(value, "isoformat") else str(value)
        stack.extend(v for v in table.values() if isinstance(v, dict))
    return None


def renderer() -> Path:
    """``rw_hex_points`` that reads series files, or a refusal naming what to do."""
    from gpuwm.mpas_mesh import POINTS, MeshRequestError
    try:
        exe = POINTS.require()
    except MeshRequestError as error:
        raise RuntimeError(str(error)) from None
    try:
        abi = subprocess.run([str(exe), "--abi"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60).stdout
    except (OSError, subprocess.SubprocessError) as error:
        raise RuntimeError(f"{exe} did not run: {error}") from None
    if SERIES_TOKEN not in (abi or "").strip().split("\t"):
        raise RuntimeError(f"{exe} predates the series reader (its --abi line has no {SERIES_TOKEN}); "
                           f"{POINTS.remedy()}")
    return exe


def _spec(place: dict) -> str:
    label = str(place["label"]).replace(";", " ").replace("@", " ").strip() or f"{place['lat']:g},{place['lon']:g}"
    return f"{label}@{place['lat']!r},{place['lon']!r}"


def parse(stdout: str) -> dict:
    """``rw_hex_points --series`` output as data: fields (name, unit), per point slug its place, rows and meteogram,
    and the points off the grid."""
    out = {"series": {}, "fields": [], "points": {}, "rows": {}, "off": {}, "meteograms": {}, "not_drawn": {},
           "order": []}
    for line in stdout.splitlines():
        cells = line.split("\t")
        kind = cells[0]
        if kind == "SERIES":
            out["series"] = {"path": cells[1], **dict(c.split("=", 1) for c in cells[2:] if "=" in c)}
        elif kind == "FIELDS":
            out["fields"] = [tuple(c.rsplit(":", 1)) if ":" in c else (c, "") for c in cells[3:]]
        elif kind == "POINT":
            out["points"][cells[1]] = {"latlon": cells[2], **dict(c.split("=", 1) for c in cells[3:] if "=" in c)}
            out["order"].append(cells[1])
        elif kind == "ROW":
            values = [float(v) for v in cells[4:]]
            out["rows"].setdefault(cells[1], []).append((cells[2], float(cells[3]), values))
        elif kind == "OFF":
            out["off"][cells[1]] = cells[3] if len(cells) > 3 else "off the grid"
        elif kind == "METEOGRAM":
            out["meteograms"][cells[1]] = cells[2]
        elif kind == "NOT-DRAWN":
            out["not_drawn"][cells[1]] = cells[2] if len(cells) > 2 else "not drawn"
    return out


def _num(value: float, digits: int) -> str:
    return "-" if not math.isfinite(value) else f"{value:.{digits}f}"


#: The default table: (series plane, heading, digits); a plane the run did not store is left out.
COLUMNS = (
    ("t2_c", "T2 C", 1), ("td2_c", "Td2 C", 1), ("wind", "Wind kt", 0), ("gust_ms", "Gust kt", 0),
    ("mslp_hpa", "MSLP hPa", 1), ("precip_mm", "Precip mm", 2), ("step_mm", "Step mm", 2),
    ("sbcape_jkg", "SBCAPE", 0), ("refl_comp_dbz", "Refl dBZ", 0), ("visibility_m", "Vis km", 1))


def table(fields: list[tuple[str, str]], rows: list, *, all_fields: bool = False) -> str:
    """The printed table for one point: valid time, lead and the forecaster's planes (or every stored one)."""
    names = [name for name, _ in fields]
    if all_fields:
        head = ["Valid (UTC)", "+h"] + [f"{n} {u}".strip() for n, u in fields]
        body = [[valid.replace("T", " ")[:16] + "Z", _num(lead, 0)] + [_num(v, 3) for v in values]
                for valid, lead, values in rows]
    else:
        at = {name: i for i, name in enumerate(names)}
        shown = [c for c in COLUMNS if c[0] in at or (c[0] == "wind" and {"u10_ms", "v10_ms"} <= set(at))
                 or (c[0] == "step_mm" and "precip_mm" in at)]
        head = ["Valid (UTC)", "+h"] + [c[1] for c in shown]
        body, before = [], None
        for valid, lead, values in rows:
            get = lambda name: values[at[name]] if name in at else math.nan  # noqa: E731
            cells = [valid.replace("T", " ")[:16] + "Z", _num(lead, 0)]
            for name, _, digits in shown:
                if name == "wind":
                    u, v = get("u10_ms"), get("v10_ms")
                    speed = math.hypot(u, v) * KNOTS
                    direction = (math.degrees(math.atan2(-u, -v)) + 360.0) % 360.0
                    cells.append("-" if not math.isfinite(speed) else f"{direction:03.0f}/{speed:.0f}")
                elif name == "gust_ms":
                    cells.append(_num(get(name) * KNOTS, digits))
                elif name == "step_mm":
                    total = get("precip_mm")
                    cells.append("-" if before is None else _num(max(total - before, 0.0), digits))
                    before = total if math.isfinite(total) else before
                elif name == "visibility_m":
                    cells.append(_num(get(name) / 1000.0, digits))
                else:
                    cells.append(_num(get(name), digits))
            body.append(cells)
    widths = [max(len(str(r[i])) for r in [head, *body]) for i in range(len(head))]
    lines = ["  ".join(str(c).rjust(w) for c, w in zip(r, widths)) for r in [head, *body]]
    return "\n".join(lines)


def read_points(run: Path, places: list[dict], *, domain: str | None = None, member: str | None = None,
                out: Path | None = None, init: str | None = None, table_only: bool = False,
                exe: Path | None = None, timeout: float = 600) -> list[dict]:
    """Each place's forecast from the finest grid that holds it: one dict per place with its domain, series, fields,
    rows, meteogram (None with ``table_only``) and, for a place no grid holds, ``off`` with the reason."""
    run = Path(run)
    files = series_files(run, domain)
    exe = exe or renderer()
    run_dir = run_folder(run)
    out = Path(out) if out else run_dir / "render" / "points"
    init = init or run_start(run_dir)
    left = {_spec(p): p for p in places}
    found: list[dict] = []
    reasons: dict[str, list[str]] = {}
    for name, path in files:
        if not left:
            break
        argv = [str(exe), "--series", str(path), "--out-dir", str(out), "--points", ";".join(left)]
        if member:
            argv += ["--member", member]
        if init:
            argv += ["--simulation-start", init]
        if table_only:
            argv.append("--table-only")
        try:
            result = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"rw_hex_points --series did not finish in {timeout:g} s on {path}") from None
        got = parse(result.stdout)
        if result.returncode != 0 and not (got["off"] and not got["points"]):
            cause = (result.stderr or "").strip().splitlines()
            raise RuntimeError(f"{path}: " + (cause[-1] if cause else f"rw_hex_points exited {result.returncode}"))
        for spec in list(left):
            slug = _slug(left[spec]["label"], left[spec]["lat"], left[spec]["lon"])
            if slug in got["points"]:
                found.append({"place": left.pop(spec), "domain": name, "series": str(path), "slug": slug,
                              "member": got["series"].get("member"), "where": got["points"][slug],
                              "fields": got["fields"], "rows": got["rows"].get(slug, []),
                              "meteogram": got["meteograms"].get(slug), "not_drawn": got["not_drawn"].get(slug)})
            elif slug in got["off"]:
                reasons.setdefault(spec, []).append(name)
    for spec, place in left.items():
        grids = reasons.get(spec) or [name for name, _ in files]
        found.append({"place": place, "off": f"({place['lat']:g},{place['lon']:g}) is on none of the run's grids "
                                             f"({', '.join(grids)})"})
    return found


def _slug(name: str, lat: float, lon: float) -> str:
    """rw_mpas ``PointSpec::slug``: lowercase letters and digits, ``-`` elsewhere."""
    name = str(name).replace(";", " ").replace("@", " ").strip()
    out = ""
    for ch in name:
        if ch.isascii() and ch.isalnum():
            out += ch.lower()
        elif out and not out.endswith("-"):
            out += "-"
    out = out.rstrip("-")
    return out or f"p{lat:+.2f}{lon:+.2f}"


def register_cli(sub):
    parser = sub.add_parser(
        "point", help="A run's forecast at a place: a printed table and the meteogram, from its point-forecast series")
    parser.add_argument("run", type=Path, help="run folder, its column store (RUN/columns), or one series.wser")
    parser.add_argument("--point", "--station", action="append", required=True,
                        help="LAT,LON, NAME=LAT,LON, an airport's ICAO or IATA code (KOUN, OUN), a sounding site's "
                             "WMO number (72357), or an ID in --stations; repeat for multiple points")
    parser.add_argument("--stations", type=Path, help='JSON station catalogue: {"ID": [lat, lon]}')
    parser.add_argument("--domain", help="the grid to read (default: the finest that holds each point)")
    parser.add_argument("--member", help="an ensemble member's name (default det, else the first member)")
    parser.add_argument("--out", type=Path, help="meteogram folder (default RUN/render/points)")
    parser.add_argument("--init", help="the lead's start, e.g. 2026-10-22T00:00:00 (default the run's start_time)")
    parser.add_argument("--table-only", action="store_true", help="print the table and draw no meteogram")
    parser.add_argument("--all-fields", action="store_true", help="print every stored plane, in its stored unit")
    parser.add_argument("--csv", type=Path, metavar="FILE", help="also write every stored plane of every point here")
    parser.set_defaults(func=cli_main)


def cli_main(args) -> int:
    try:
        import json
        stations = ({} if args.stations is None
                    else {k.upper(): v for k, v in json.loads(args.stations.read_text(encoding="utf-8")).items()})
        places = [point(p, stations) for p in args.point]
        rows = read_points(args.run, places, domain=args.domain, member=args.member, out=args.out, init=args.init,
                           table_only=args.table_only)
    except (ValueError, RuntimeError, OSError) as error:
        print(f"gpuwm point: {error}", file=sys.stderr)
        return 2
    code = 0
    writer = None
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        handle = args.csv.open("w", newline="", encoding="utf-8")
        writer = csv.writer(handle)
    for row in rows:
        place = row["place"]
        if "off" in row:
            print(f"{place['label']}: not drawn: {row['off']}")
            code = code or 2
            continue
        where = row["where"]
        print(f"{place['label']} ({where['latlon']}) on {row['domain']}, member {row['member']}: "
              f"{where.get('nearest_km', '?')} km from the nearest grid point, grid {where.get('local_dx_km', '?')} km")
        print(table(row["fields"], row["rows"], all_fields=args.all_fields))
        if writer is not None:
            if handle.tell() == 0:
                writer.writerow(["point", "domain", "valid", "lead_h"] + [f"{n} [{u}]" for n, u in row["fields"]])
            for valid, lead, values in row["rows"]:
                writer.writerow([place["label"], row["domain"], valid, lead] + values)
        if not args.table_only:
            if row["meteogram"]:
                print(f"Meteogram: {row['meteogram']}")
            else:
                print(f"{place['label']}: the meteogram was not drawn: {row.get('not_drawn') or 'no picture written'}")
                code = EXIT_NOT_DRAWN
        print()
    if writer is not None:
        handle.close()
        print(f"Table: {args.csv}")
    return code

"""The maps, films and result files of a hunt (``gpuwm hunt``).

Three calls, each of which may be made at any time and does only what is not there yet:

* :func:`draw` -- maps of output files of a storm's nest, while the nest runs or after it;
* :func:`overview` -- one map of the forecast with the storms' paths and names;
* :func:`results` -- ``storm.txt``, the swaths, the films, ``README.txt`` and the page ``index.html``.

Everything is drawn by the engine's own renderer (``gpuwm render --look next``) on the processor; no graphics card is used. A
picture appears under its name only when it is whole, so the page never shows half of one.
"""

from __future__ import annotations

import html
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

LOOK = "next"
#: What is drawn of a nest, in the order of the page: the renderer's product and its name for people.
PRODUCTS = {
    "nest_reflectivity": "Radar echo",
    "lowest_level_vorticity": "Rotation at the ground",
    "lowest_level_wind": "Wind at the ground",
    "nest_sea_level_pressure": "Pressure",
    "storm_uh_2to5km": "Rotating updraft",
    "nest_2m_temperature": "Temperature",
}
#: The largest values over the ground a nest has passed: product, variable of the swath file, name.
SWATHS = {
    "swath_rotation": ("rotation_max", "Track of the rotation"),
    "swath_wind": ("wind_max", "Track of the wind"),
    "swath_pressure": ("pressure_dip_max", "Track of the pressure dips"),
    "swath_uh": ("uh_max", "Track of the updraft"),
}
#: Minutes between two maps.
EVERY = {"wide": 5, "outer": 5, "fine": 1}
#: Files given to the renderer at a time, and the width of a picture.
BATCH = 12
WIDTH = 1100
#: Storms without a nest that the page and the overview name.
NAMED = 5
FIELDS = Path(__file__).with_name("data") / "hunt-fields.json"
NOTE = ("The model makes tornado-like vortices. This is not a forecast that a tornado happens, and another run of this storm "
        "has other vortices.")

_NAME = re.compile(r"wrfout_d(\d+)_(\d{4})-(\d\d)-(\d\d)_(\d\d)[:_](\d\d)[:_](\d\d)")
_VALID = re.compile(r"valid_(\d{8})_(\d{6})z")
_WHOLE = re.compile(r"_(\d{8})_(\d\d)z_f(\d{3,})_")


def _read(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _write(path: Path, text: str) -> None:
    beside = path.with_name(path.name + ".part")
    beside.write_text(text, encoding="utf-8")
    os.replace(beside, path)


def _when(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def _time_of(path: Path) -> datetime | None:
    found = _NAME.search(Path(path).name)
    return datetime(*map(int, found.groups()[1:]), tzinfo=timezone.utc) if found else None


def _hunt_of(storm_dir: Path) -> Path:
    return Path(storm_dir).parent


# ---- drawing ----

def _run(words: list, log: Path, extra: dict | None = None) -> int:
    """A program beside the model: no card, not all of the processor, its words in a log file."""
    from gpuwm.rustwx import renderer_env

    env = {**renderer_env(), "RUSTWX_FIELD_TABLE": str(FIELDS), "CUDA_VISIBLE_DEVICES": "", **(extra or {})}
    env.setdefault("RAYON_NUM_THREADS", str(max(2, min(12, (os.cpu_count() or 4) // 2))))
    here = str(Path(__file__).resolve().parent.parent)
    env["PYTHONPATH"] = os.pathsep.join([here, *filter(None, [env.get("PYTHONPATH")])])
    quiet = {}
    if os.name == "nt":
        quiet["creationflags"] = subprocess.BELOW_NORMAL_PRIORITY_CLASS
    elif shutil.which("nice"):
        words = ["nice", "-n", "10", *words]
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a", encoding="utf-8", errors="replace") as out:
        out.write(f"\n$ {' '.join(map(str, words))}\n")
        out.flush()
        try:
            return subprocess.run([str(word) for word in words], env=env, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, **quiet).returncode
        except OSError as error:
            out.write(f"{error}\n")
            return 127


def _render(words: list, log: Path, width: int, name: str) -> int:
    """``gpuwm render`` in the look of the hunt: pages of this width, with the storm's name in place of the model's."""
    return _run([sys.executable, "-m", "gpuwm", "render", *words, "--look", LOOK, "--run-stamp", "off"], log,
                {"RUSTWX_LOOK_WIDTH": str(width), "RUSTWX_LOOK_RUN": name})


def _label(storm_dir: Path) -> str:
    return f"Storm {Path(storm_dir).name}"


def _log(storm_dir: Path) -> Path:
    return _hunt_of(storm_dir) / "log" / f"maps-{Path(storm_dir).name}.log"


def _domain(maps: Path, number: str) -> Path | None:
    """The folder the renderer gave this nest: its number and spacing."""
    return next(iter(sorted(maps.glob(f"d{int(number):02d}-*"))), None) if maps.is_dir() else None


def _picture(folder: Path, product: str, time: datetime) -> Path:
    return folder / product / f"{time:%Y-%m-%d}" / f"{time:%Y%m%d_%H%M%S}.png"


def _wanted(stage: str, files) -> dict[datetime, Path]:
    every = EVERY.get(stage, 5)
    times = {time: Path(path) for path in files if (time := _time_of(path))}
    return {time: path for time, path in sorted(times.items()) if time.minute % every == 0 and time.second == 0}


def draw(storm_dir, stage: str, files) -> dict:
    """Maps of these files that are not there yet: ``{"drawn": n, "missing": n}``; missing are those that could not be made."""
    storm_dir = Path(storm_dir)
    maps, wanted = storm_dir / "maps", _wanted(stage, files)
    if not wanted:
        return {"drawn": 0, "missing": 0}
    number = _NAME.search(next(iter(wanted.values())).name).group(1)

    def lacking():
        folder = _domain(maps, number)
        return {time: path for time, path in wanted.items() if folder is None or any(not _picture(folder, product, time).is_file() for product in PRODUCTS)}

    before = lacking()
    todo = list(before.values())
    for start in range(0, len(todo), BATCH):
        room = maps / f".{stage}"
        shutil.rmtree(room, ignore_errors=True)
        _render([*todo[start:start + BATCH], "--products", ",".join(PRODUCTS), "--out", room, "--scale-hold", maps / ".scales"],
                _log(storm_dir), WIDTH, _label(storm_dir))
        _move(room, maps, list(before)[start:start + BATCH])
    folder = _domain(maps, number)
    missing = sum(folder is None or not _picture(folder, product, time).is_file() for time in wanted for product in PRODUCTS)
    if before:
        page(_hunt_of(storm_dir))
    return {"drawn": max(0, len(before) * len(PRODUCTS) - missing), "missing": missing}


def _move(room: Path, maps: Path, times: list[datetime]) -> int:
    """Whole pictures of these times from where they were drawn to where they stay."""
    moved = 0
    for folder in room.glob("d*/*/*") if room.is_dir() else ():
        domain, product = folder.parts[-3], folder.parts[-2].removesuffix(f"_look-{LOOK}")
        named, bare = {}, []
        for picture in folder.glob("*.png"):
            found = _VALID.search(picture.name)
            if found:
                named[datetime.strptime("".join(found.groups()), "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)] = picture
            else:
                bare.append(picture)
        # A whole number of hours into a run the renderer's name has the hour of the start and that number, but not the
        # minute of the start: the time is the one of these files that has no picture yet and lies in that hour.
        for picture in bare:
            found = _WHOLE.search(picture.name)
            if not found:
                continue
            hour = datetime.strptime(found[1] + found[2], "%Y%m%d%H").replace(tzinfo=timezone.utc) + timedelta(hours=int(found[3]))
            fits = [time for time in times if time not in named and hour <= time < hour + timedelta(hours=1)]
            if len(fits) == 1:
                named[fits[0]] = picture
        for time, picture in named.items():
            target = _picture(maps / domain, product, time)
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(picture, target)
            moved += 1
    shutil.rmtree(room, ignore_errors=True)
    return moved


# ---- the overview ----

def _at(path: list, time: datetime) -> tuple[float, float] | None:
    """The place of a path at a time; None before its first and after its last point."""
    points = [(_when(row[0]), row[1], row[2]) for row in path]
    for (t0, a0, b0), (t1, a1, b1) in zip(points, points[1:]):
        if t0 <= time <= t1:
            part = (time - t0) / (t1 - t0) if t1 > t0 else 0.0
            return a0 + part * (a1 - a0), b0 + part * (b1 - b0)
    return None


def _box(centre, east_km, north_km, size_km, grid=None):
    """The corners of a nest's box; the engine keeps it 12 cells inside the forecast's grid, so it is drawn there."""
    import math

    if grid and grid.get("nx") and grid.get("middle"):
        far = 111.2 * math.cos(math.radians(centre[0]))
        for_east, for_north = ((centre[1] - grid["middle"][1] + 180) % 360 - 180) * far, (centre[0] - grid["middle"][0]) * 111.2
        east_most, north_most = (max(0.0, (cells / 2 - 12) * grid["dx_m"] / 1000 - size_km / 2) for cells in (grid["nx"], grid["ny"]))
        east_km = min(max(for_east + east_km, -east_most), east_most) - for_east
        north_km = min(max(for_north + north_km, -north_most), north_most) - for_north
    lat = centre[0] + north_km / 111.2
    lon = centre[1] + east_km / (111.2 * math.cos(math.radians(centre[0])))
    half, wide = 0.5 * size_km / 111.2, 0.5 * size_km / (111.2 * math.cos(math.radians(lat)))
    return [[lat - half, lon - wide], [lat - half, lon + wide], [lat + half, lon + wide], [lat + half, lon - wide]]


def _others(storms, taken) -> list[str]:
    """The best few of the storms that would carry a nest and got none; the rest are only counted."""
    return [storm["id"] for storm in storms if not storm.get("fit") and not storm.get("covered_by") and storm["id"] not in taken][:NAMED]


def _free(way, labels, grid):
    """The end of a storm's path for its name, or its start or middle when another name is there already."""
    import math

    apart = 0.05 * grid.get("nx", 0) * grid.get("dx_m", 0) / 1000
    far = lambda at: min((math.hypot((at[1] - one["lon"]) * math.cos(math.radians(at[0])), at[0] - one["lat"]) * 111.2 for one in labels), default=apart)
    return next((at for at in (way[-1], way[0], way[len(way) // 2]) if far(at) >= apart), way[-1])


def overlays(storms: dict, plan: dict, time: datetime) -> dict:
    """Paths and names of the hunted storms and the best others, and the boxes of the first nest at this time."""
    nests = {nest["storm"]: nest for nest in plan.get("nests", ())}
    named = {*nests, *_others(storms.get("storms", ()), nests)}
    grid = {**(storms.get("forecast") or {}), **(plan.get("forecast") or {})}
    lines, labels = [], []
    for storm in storms.get("storms", ()):
        if storm["id"] not in named:
            continue
        first, last = _when(storm["first"]), _when(storm["last"])
        way = [row[1:3] for row in storm.get("path", ()) if first <= _when(row[0]) <= last]
        chosen = storm["id"] in nests
        if len(way) > 1:
            lines.append({"points": way, "color": "#b0102a" if chosen else "#3a3f46", "width": 4 if chosen else 2})
        end = _free(way or [[storm["peak"]["lat"], storm["peak"]["lon"]]], labels, grid)
        labels.append({"lat": end[0], "lon": end[1], "text": storm["id"], "size": 1.7 if chosen else 1.1, "color": "#b0102a" if chosen else "#3a3f46", "bold": True})
    for nest in list(nests.values())[:1]:
        path = next((storm.get("path", ()) for storm in storms["storms"] if storm["id"] == nest["storm"]), ())
        centre = _at(path, time)
        for stage in nest["stages"] if centre else ():
            off = stage.get("offset") or {}
            lines.append({"points": _box(centre, off.get("east_km", 0.0), off.get("north_km", 0.0), stage["box_km"], grid), "color": "#101418", "width": 2, "closed": True})
    return {"in_look": True, "lines": lines, "labels": labels}


def overview(hunt_dir) -> Path | None:
    """The forecast's radar echo at the strongest time of the first storm, with every storm's path and name."""
    hunt_dir = Path(hunt_dir)
    storms, plan = _read(hunt_dir / "storms.json"), _read(hunt_dir / "plan.json")
    listed = {storm["id"]: storm for storm in storms.get("storms", ())}
    first = next((listed[nest["storm"]] for nest in plan.get("nests", ()) if nest["storm"] in listed), next(iter(listed.values()), None))
    source = plan.get("forecast") or storms.get("forecast") or {}
    if first is None or not source:
        return None
    domain = int(source.get("domain", 1))
    files = {time: path for path in Path(source.get("files_dir") or source["folder"]).glob(f"wrfout_d{domain:02d}_*") if (time := _time_of(path))}
    if not files:
        return None
    peak = _when(first["peak"]["time"])
    time = min(files, key=lambda t: (abs(t - peak), t))
    asked = json.dumps(overlays(storms, plan, time))
    told = hunt_dir / "log" / "overview.overlays.json"
    there = next(iter(sorted((hunt_dir / "overview").glob("*/*/*.png"))), None)
    if there and told.is_file() and told.read_text(encoding="utf-8") == asked:
        return there
    told.parent.mkdir(parents=True, exist_ok=True)
    fresh = told.with_suffix(".new.json")
    fresh.write_text(asked, encoding="utf-8")
    room = hunt_dir / ".overview"
    shutil.rmtree(room, ignore_errors=True)
    _render([files[time], "--products", "composite_reflectivity", "--overlays", fresh, "--out", room], hunt_dir / "log" / "maps-overview.log", 1400, "The forecast")
    drawn = next(iter(sorted(room.glob("d*/*/*/*.png"))), None)
    if drawn:
        shutil.rmtree(hunt_dir / "overview", ignore_errors=True)
        there = hunt_dir / "overview" / "composite_reflectivity" / f"{time:%Y-%m-%d}" / f"{time:%Y%m%d_%H%M%S}.png"
        there.parent.mkdir(parents=True)
        os.replace(drawn, there)
        os.replace(fresh, told)
    shutil.rmtree(room, ignore_errors=True)
    page(hunt_dir)
    return there


# ---- the results ----

def _span(first: str, last: str) -> str:
    a, b = _when(first), _when(last)
    minutes = round((b - a).total_seconds() / 60)
    same = a.date() == b.date()
    return f"{a.day} {a:%b %Y %H:%M} to {'' if same else f'{b.day} {b:%b} '}{b:%H:%M} UTC ({minutes // 60} h {minutes % 60:02d} min)"


def _place(row: dict) -> str:
    spot = f"{abs(row['lat']):.2f}{'N' if row['lat'] >= 0 else 'S'} {abs(row['lon']):.2f}{'E' if row['lon'] >= 0 else 'W'}"
    return f"{row['words']} ({spot})" if row.get("words") else spot


def _clock(text: str) -> str:
    return f"{_when(text):%H:%M} UTC"


def _where(row: dict) -> str:
    return f", {_place(row)}" if row.get("lat") is not None else ""


def _at_time(row: dict) -> str:
    return f", at {_clock(row['time'])}{_where(row)}" if row.get("time") else ""


#: A vortex in a word, by how much (m/s) the wind changes across it: from one side of a cell in its middle to the other.
STRENGTHS = ((7, "weak"), (15, "moderate"), (30, "strong"))


def _strong(per_s: float, dx_m: float) -> str:
    return next((word for most, word in STRENGTHS if per_s * dx_m < most), "very strong")


def _nest_folder(maps: Path, nest: dict) -> Path | None:
    """Where the maps of a nest of this spacing lie; its number depends on how many nests the forecast's grid needs."""
    return next(iter(sorted(maps.glob(f"d*-{nest['dx_m']:.0f}m"))), None) if nest.get("dx_m") else None


def words(storm: dict, maps: Path | None = None) -> str:
    """storm.txt: what the nests of one storm had, in plain sentences; ``maps`` is the folder of its maps."""
    nests = storm.get("nests") or {}
    kind = "fine" if (nests.get("fine") or {}).get("files") else "outer"
    nest = nests.get(kind) or {}
    whole = nests.get("outer") if (nests.get("outer") or {}).get("files") else nest
    turning = {"cyclonic": ", turning cyclonically", "other": ", turning the other way than a cyclone"}.get(storm.get("turns"), "")
    out = []
    if nest.get("files"):
        out.append(f"{storm['storm']} of {storm['forecast']}, {_span(whole['first'], whole['last'])}{turning}")
    else:
        out.append(f"{storm['storm']} of {storm['forecast']}: its nest left no output that can be read.")
    rotation, pressure, wind, updraft = (nest.get(key) or {} for key in ("rotation", "pressure", "wind", "updraft"))
    if rotation:
        # The maps show both ways of turning, so a stronger vortex that turns the other way is told too.
        other = nest.get("rotation_other_way") or {}
        other = other if any(other.get(key, 0) > rotation[key] for key in ("raw_per_s", "mean_1km_per_s")) else {}
        strength = lambda vortex: (f"{_strong(vortex['raw_per_s'], nest['dx_m'])}, {vortex['raw_per_s']:.2f} /s (1 km mean {vortex['mean_1km_per_s']:.2f}) at "
                                   f"{_clock(vortex['time'])}, {_place(vortex)}.")
        out.append(f"The strongest vortex at the ground{' that turned with the storm' if other else ''} in the {nest['dx_m']:.0f} m run: {strength(rotation)}")
        if other:
            out.append(f"One that turned the other way: {strength(other)}")
    lasting = nest.get("vortices") or []
    if rotation:
        out.append(f"Vortices that lasted 5 minutes or more: {len(lasting)}"
                   + (f"; the longest {max(round((_when(v['last']) - _when(v['first'])).total_seconds() / 60) for v in lasting)} min." if lasting else "."))
    if pressure:
        out.append(f"Lowest pressure in the storm {pressure['lowest_sea_level_hpa']:.0f} mb at sea level, {pressure['below_surroundings_hpa']:.{0 if pressure['below_surroundings_hpa'] >= 9.95 else 1}f} "
                   f"below the 10 km around it, at {_clock(pressure['time'])}{_where(pressure)}.")
    if wind.get("lowest_level_ms") is not None:
        height = f" ({nest['lowest_level_m']:.0f} m above the ground)" if nest.get("lowest_level_m") else ""
        ten = f", {wind['ten_m_ms']:.0f} m/s ({wind['ten_m_ms'] * 2.23694:.0f} mph) at 10 m" if wind.get("ten_m_ms") is not None else ""
        out.append(f"Strongest wind {wind['lowest_level_ms']:.0f} m/s ({wind['lowest_level_ms'] * 2.23694:.0f} mph) at the lowest level{height}{ten}{_at_time(wind)}.")
    if updraft:
        out.append(f"Strongest updraft {updraft['ms']:.0f} m/s at {_clock(updraft['time'])}{_where(updraft)}.")
    ended = storm.get("ended") or {}
    if ended:
        out.append(f"The nest ended at {_clock(ended['at'])}: {ended['why']}.")
    folder = _nest_folder(maps, nest) if maps else None
    if folder:
        out.append(f"Maps: maps/{folder.name}, or open index.html in the folder above.")
    out.append(NOTE)
    return "\n".join(out) + "\n"


def _swaths(storm_dir: Path, storm: dict) -> int:
    """The maps of what passed over the ground; how many are missing."""
    missing = 0
    for stage, nest in (storm.get("nests") or {}).items():
        source = storm_dir / f"swaths-{stage}.nc"
        folder = _nest_folder(storm_dir / "maps", nest)
        if not source.is_file() or folder is None:
            continue
        last = _when(nest["last"])
        for product, (variable, _) in SWATHS.items():
            target = _picture(folder, product, last)
            if target.is_file() and target.stat().st_mtime >= source.stat().st_mtime:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            part = target.with_name("." + target.name)
            _map(["--style", LOOK, "--cf", source, "--variable", variable, "--terrain", "ground_m", "--since", nest["first"], "--valid", nest["last"],
                  "--model", f"{_label(storm_dir)}, {nest['dx_m']:.0f} m grid", "--width", 1400, "--height", "auto", "--out", part], _log(storm_dir))
            if part.is_file():
                os.replace(part, target)
            else:
                missing += 1
    return missing


def _program() -> str | None:
    from gpuwm.hunt_storms import renderer

    found = renderer()
    return str(found) if found else None


def _map(options: list, log: Path) -> int:
    program = _program()
    return _run([program, *options], log, {"RUSTWX_LOOK_RUN": "storm"}) if program else 127


def _films(storm_dir: Path) -> int:
    """One film a product and nest, from the maps that are there.  How many could not be made."""
    missing = 0
    for folder in sorted((storm_dir / "maps").glob("d*-*")):
        for product in PRODUCTS:
            pictures = sorted((folder / product).glob("*/*.png"))
            film = storm_dir / "films" / f"{folder.name}-{product}.gif"
            if len(pictures) < 3 or film.is_file() and film.stat().st_mtime >= max(picture.stat().st_mtime for picture in pictures):
                continue
            film.parent.mkdir(parents=True, exist_ok=True)
            part = film.with_name("." + film.name)
            listed = storm_dir / "films" / ".pictures.txt"
            listed.write_text("\n".join(map(str, pictures)) + "\n", encoding="utf-8")
            _map(["--style", LOOK, "--film", part, "--pictures", listed, "--width", 720], _log(storm_dir))
            listed.unlink(missing_ok=True)
            if part.is_file():
                os.replace(part, film)
            else:
                missing += 1
    return missing


README = """Results of gpuwm hunt: the storms of a forecast, run again in fine nests that follow them.

index.html       open this first (a double click): the storms, their maps with a time slider, and what they had
overview/        one map of the forecast with the storms' paths and names
{storm:<17}one folder for each storm
  storm.txt      what it had, in a few sentences; storm.json has the same as numbers
  maps/          the maps: a folder for each nest (its spacing is in the name), kind of map and day (names are UTC)
  films/         the same maps as short films
  outer/ fine/   the model's own output files (large; not needed for the maps)
  swaths-*.nc    the largest values over the ground each nest has passed (NetCDF)
storms.json      all storms that were found; plan.json: which nests were chosen, and why
log/             what the programs said

The same command again goes on where it stopped and makes only what is not there.

""" + NOTE + "\n"


def results(storm_dir) -> dict:
    """The text, the swaths, the films and the page of a storm whose storm.json is written."""
    storm_dir = Path(storm_dir)
    storm = _read(storm_dir / "storm.json")
    if not storm:
        return {"missing": 1}
    _write(storm_dir / "storm.txt", words(storm, storm_dir / "maps"))
    hunt = _hunt_of(storm_dir)
    _write(hunt / "README.txt", README.format(storm=storm_dir.name + "/"))
    missing = 0
    if storm.get("maps"):
        missing = _swaths(storm_dir, storm) + _films(storm_dir)
    page(hunt)
    return {"missing": missing}


# ---- the page ----

def _shown(storm_dir: Path) -> list[dict]:
    """The nests of a storm with their pictures, fine first."""
    nests = []
    for folder in sorted((storm_dir / "maps").glob("d*-*"), reverse=True):
        groups = []
        for product, name in [*PRODUCTS.items(), *((key, value[1]) for key, value in SWATHS.items())]:
            pictures = sorted((folder / product).glob("*/*.png"))
            if pictures:
                groups.append({"id": product, "name": name, "swath": product in SWATHS,
                               "at": [f"{p.stem[:4]}-{p.stem[4:6]}-{p.stem[6:8]}T{p.stem[9:11]}:{p.stem[11:13]}:{p.stem[13:15]}Z" for p in pictures],
                               "film": f"{storm_dir.name}/films/{folder.name}-{product}.gif" if (storm_dir / "films" / f"{folder.name}-{product}.gif").is_file() else None})
        if groups:
            nests.append({"id": folder.name, "spacing": re.sub(r"(?<=\d)(?=k?m$)", " ", folder.name.split("-", 1)[-1]), "folder": f"{storm_dir.name}/maps/{folder.name}", "products": groups})
    return nests


def _title(name: str, storms: dict, told: list) -> str:
    """``Storms in Texas, 25 May 2024 (NAME)``."""
    first = next(iter(told), {})
    land = (first.get("words") or "").rpartition(", ")[2] if ", " in (first.get("words") or "") else ""
    time = first.get("peak") or (storms.get("forecast") or {}).get("first")
    day = f"{_when(time).day} {_when(time):%B %Y}" if time else ""
    where = f"Storms in {land}, {day}" if land and day else f"Storms of {day or land}" if day or land else ""
    return f"{where} ({name})" if where else f"Storms of {name}"


def page(hunt_dir) -> Path:
    """``index.html``: the storms with their maps and words; it needs no server and no network."""
    hunt_dir = Path(hunt_dir)
    storms, plan = _read(hunt_dir / "storms.json"), _read(hunt_dir / "plan.json")
    name = (storms.get("forecast") or {}).get("name") or hunt_dir.name.removeprefix("hunt-")
    chosen = {nest["storm"]: nest for nest in plan.get("nests", ())}
    listed = {storm["id"]: storm for storm in storms.get("storms", ())}
    drawn = [folder.parent.name for folder in sorted(hunt_dir.glob("*/maps"))]
    told = []
    for key in dict.fromkeys([*chosen, *drawn, *_others(listed.values(), {*chosen, *drawn})]):
        folder, storm = hunt_dir / key, listed.get(key, {})
        text = (folder / "storm.txt").read_text(encoding="utf-8") if (folder / "storm.txt").is_file() else ""
        # The page opens where the nest itself rotated most, and before that is known where the forecast did.
        nests = _read(folder / "storm.json").get("nests") or {}
        most = next((time for kind in ("fine", "outer") if (time := ((nests.get(kind) or {}).get("rotation") or {}).get("time"))), None)
        told.append({"id": key, "nests": _shown(folder), "text": text.removesuffix("\n").removesuffix(NOTE).strip(), "running": "" if text or key not in chosen else "running" if folder.is_dir() else "waiting",
                     "score": storm.get("score"), "words": (storm.get("peak") or {}).get("words"), "peak": most or (storm.get("peak") or {}).get("time")})
    over = next(iter(sorted((hunt_dir / "overview").glob("*/*/*.png"))), None)
    facts = {"title": (title := _title(name, storms, told)), "storms": told, "more": len(listed.keys() - {storm["id"] for storm in told}), "overview": over.relative_to(hunt_dir).as_posix() if over else None, "note": NOTE}
    template = (Path(__file__).with_name("data") / "hunt-page.html").read_text(encoding="utf-8")
    text = template.replace("{{title}}", html.escape(title)).replace("{{facts}}", json.dumps(facts, ensure_ascii=False).replace("</", "<\\/"))
    target = hunt_dir / "index.html"
    _write(target, text)
    return target

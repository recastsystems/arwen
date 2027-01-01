"""What a hunt runs: grids, times, sizes for the card, disk and time.

A storm gets two nests, a forecast coarser than 1.6 km a third one around them:

* ``outer`` (about 300 m, from the storm's birth) is where the storm gets its fine structure from;
* ``fine`` (about 100 m) runs in it, from the time the rotation is strong enough;
* ``wide`` (about 1 km, the forecast's own physics) stands between a coarse forecast and the outer one.

What fits the card is asked of the engine (``gpuwm downscale --dry-run``), never computed here.  The numbers below were
found with many runs of real storms; the comments say what each is for.
"""

from __future__ import annotations

import json
import math
import os
import re
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

PLAN_SCHEMA = "gpuwm.hunt-plan.v1"

OUTER_M, FINE_M, WIDE_M = 300.0, 100.0, 1000.0
RATIOS = range(2, 6)            # of one step
TWO_STEPS_M = 1600.0            # up to this spacing the forecast takes the outer nest itself
FINEST_M, COARSEST_M = 400.0, 4500.0    # spacings of a forecast that a hunt takes
COARSEST_FINE_M = 260.0         # the fine nest is never coarser
ASKED_NEAR = 0.12               # --dx: so much off the nearest spacing for an outer nest of the usual one (100 m: 333 and 111, not 200 and 100)

FINE_KM, FINE_LEAST_KM = 45.0, 40.0     # in a smaller box the rotation comes out too strong
OUTER_KM = (90.0, 120.0)
OUTER_SPARE_KM = 4.0            # room for a path that is moved to the rotation found in the outer nest
OWN_GROUND_CELLS = 18           # from the fine box to the outer one's edge: 12 rows there hold the coarser ground of the
                                # run around it, and the model reads 6 cells around the fine nest
MARGIN_CELLS = 12               # cells the model keeps between a nest and its parent's edge
WIDE_KM, WIDE_OUTPUT_S = 180.0, 60

INFLOW_MINUTES, INFLOW_KM = 60.0, (20.0, 60.0)  # how much farther the outer box reaches to the side the low-level air comes from
INFLOW_SHARE = 0.133            # the fine box: this part of its width off the storm, to that side
INFLOW_CLEAR_KM = 10.0          # but the core and so much behind it stay inside

MOVE_SHARE, MOVE_MAX_S, FINE_MOVE_S = 0.15, 900, 300
OUTPUT_S = {"wide": 60, "outer": 60, "fine": 30}
SPARSE_AFTER_S = 90 * 60        # a longer fine nest writes every minute, not every half
LEAD = timedelta(minutes=30)    # the outer nest runs so long before the fine one
AFTER = timedelta(minutes=45)   # a storm without a rotating updraft for so long is over
SLACK = timedelta(minutes=30)   # with --minutes the outer nest runs so much longer: the rotation can come later in it
MOST_INTERVAL_S = 900           # output farther apart gives no usable edge for a nest

LEVELS, LES_BELOW_M = (64, 1.75), 400

#: Seconds for one step of one cell on an RTX 5070 Ti: (ordinary large-eddy steps, fast ones), by microphysics.
CELL_STEP_S = {8: (22e-9, 13e-9)}
OTHER_CELL_STEP_S = (26e-9, 16e-9)
FORECAST_CELL_STEP_S = 21e-9    # the same for a forecast of about 1 km, everything in it
# A whole forecast there: its start and its files, a step of a cell, and radiation every 15 min for a second of a cell (1 and 3 km)
FORECAST_START_S, FORECAST_STEP_S, FORECAST_RADIATION_S = 55.0, 11e-9, 3.5e-10
# The model's own clock has 1.3 times that (1.25 to 1.33 in four forecasts of 1 and 3 km), and a run beside it so many seconds
FORECAST_CLOCK, FORECAST_BESIDE_S = 1.3, 12.0
START_S, START_MORE_S, MOVE_S, MOVE_MORE_S = 18.0, 1.0, 3.0, 0.8   # and more for every million cells: 4 s a move at 2, 9 at 8
TILES_TAKE = 2.0                # times as long: 1.96 measured with 6 tiles, 360 x 360 cells at 333 m, 7 GB free
MAP_S = 0.5                     # one map; they are drawn beside the run
BYTES_A_CELL = 45               # of one output file, with the maxima and severe weather fields
CHECKPOINT_BYTES_A_CELL = 105
MAP_BYTES = 1_900_000
MAPS_A_TIME = 6

FRAME = re.compile(r"wrfout_d(\d{2})_(\d{4}-\d{2}-\d{2})[_T](\d{2})[_:](\d{2})[_:](\d{2})$")
KM_PER_DEGREE = 111.2


class HuntStop(Exception):
    """What a user can meet: one sentence with the way out, and the exit code."""

    def __init__(self, sentence: str, code: int = 2):
        super().__init__(sentence)
        self.code = code


class CardTooSmall(HuntStop):
    """Not enough of the card's memory is free for any nest."""


# --- small things ------------------------------------------------------------------------------------------------------

def when(text) -> datetime:
    return datetime.strptime(str(text)[:19].replace("_", "T", 1) if "T" not in str(text) else str(text)[:19], "%Y-%m-%dT%H:%M:%S")


def stamp(time: datetime) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ")


def frame_time(path) -> datetime | None:
    match = FRAME.search(Path(path).name)
    return None if match is None else datetime.strptime("{}T{}:{}:{}".format(*match.groups()[1:]), "%Y-%m-%dT%H:%M:%S")


def clock(time) -> str:
    return f"{when(time) if isinstance(time, str) else time:%H:%M}"


def span(seconds: float) -> str:
    """``4 h 15 min``."""
    minutes = max(1, round(seconds / 60))
    return f"{minutes} min" if minutes < 60 else f"{minutes // 60} h" + (f" {minutes % 60} min" if minutes % 60 else "")


def gigabytes(count: float) -> str:
    value = count / 1e9
    return f"{value:.1f} GB" if value < 9.95 else f"{value:.0f} GB"


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def quote(word) -> str:
    """A path as it is written in a command."""
    return shlex.quote(str(word)) if os.name != "nt" else f'"{word}"' if " " in str(word) else str(word)


def write_text(path, text: str) -> None:
    """Whole or not at all."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    beside = path.with_name(f".{path.name}.{os.getpid()}")
    beside.write_text(text, encoding="utf-8", newline="\n")
    os.replace(beside, path)


def write_json(path, value) -> None:
    write_text(path, json.dumps(value, indent=1) + "\n")


def moved(lat: float, lon: float, east_km: float, north_km: float) -> tuple[float, float]:
    there = lat + north_km / KM_PER_DEGREE
    return round(there, 5), round((lon + east_km / (KM_PER_DEGREE * math.cos(math.radians(lat))) + 180) % 360 - 180, 5)


def engine() -> list[str]:
    return [sys.executable, "-m", "gpuwm"]


def environment() -> dict:
    """Of a program this one starts: it ends with it, and writes no sounding columns, which nobody asks a moving nest for."""
    from gpuwm.parent_death import child_environment

    return {"GPUWM_COLUMNS": "off", **os.environ, **child_environment(), "PYTHONUNBUFFERED": "1"}


BESIDE = re.compile(r"Details: |\.\. ")    # gpuwm go, below its reason: where its log is, how long it waited for a helper


def last_sentence(text: str) -> str:
    """What a program said last, without the lines of its event stream and what it puts below its reason."""
    lines = [line.strip() for line in text.splitlines() if line.strip() and not line.lstrip().startswith("{")]
    while len(lines) > 1 and BESIDE.match(lines[-1]):
        lines.pop()
    if len(lines) > 1 and lines[-1].startswith("what to do: "):     # the way out alone does not say what is wrong
        lines[-1] = f"{lines[-2]} {lines[-1]}"
    return re.sub(r"^(gpuwm \w+|go): ", "", lines[-1]) if lines else "it said nothing"


# --- the forecast ------------------------------------------------------------------------------------------------------

@dataclass
class Forecast:
    """A finished forecast: the files of the one grid the nests start from."""

    folder: Path
    files_dir: Path
    domain: int
    frames: list                    # [(time, path)]
    dx_m: float
    nx: int
    ny: int
    nz: int
    mp: int | None
    middle: tuple                   # lat, lon of the grid's middle
    checkpoint: Path | None = None
    no_checkpoint: str = ""
    lacks: str = ""                 # --list: what a hunt has to make first
    notes: list = field(default_factory=list)
    slower: float = 1.0             # how many times as long as on an RTX 5070 Ti one of its steps took
    took: float | None = None       # seconds its run took for each second of the forecast

    @property
    def first(self):
        return self.frames[0][0]

    @property
    def last(self):
        return self.frames[-1][0]

    @property
    def interval_s(self) -> int:
        times = [time for time, _ in self.frames]
        return int(max((b - a).total_seconds() for a, b in zip(times, times[1:]))) if len(times) > 1 else 0

    @property
    def files(self) -> list:
        return [path for _, path in self.frames]

    def around(self, start: datetime, end: datetime) -> list:
        """The files from the one before ``start`` to the one after ``end``: two at least, else no nest begins."""
        times = [time for time, _ in self.frames]
        first = min(max((n for n, time in enumerate(times) if time <= start), default=0), max(0, len(times) - 2))
        last = max(min((n for n, time in enumerate(times) if time >= end), default=len(times) - 1), first + 1)
        return [path for _, path in self.frames[first:last + 1]]


def is_hunt(folder: Path) -> bool:
    """Whether this is the folder of a hunt."""
    return (Path(folder) / "hunt.lock").is_file() and any((Path(folder) / name).is_file() for name in ("state.json", "storms.json", "forecast.json"))


def forecast_of(hunt: Path) -> Path | None:
    """The forecast that the hunt in this folder started from."""
    record = read_json(hunt / "forecast.json") or {}
    if record and not record.get("of"):
        if not record.get("done"):
            raise HuntStop(f"The forecast of the hunt in {hunt.name} has not run to its end; this goes on with both: gpuwm hunt {quote(record['config'])}")
        return hunt / "forecast"
    source = record.get("of") or ((read_json(hunt / "storms.json") or {}).get("forecast") or {}).get("folder")
    return Path(source) if source else None


def _frame_folders(folder: Path) -> dict:
    """``{folder: [output files]}`` below ``folder``; not the pieces of following nests, maps, downloads and other hunts."""
    found = {}
    for here, folders, names in os.walk(folder):
        folders[:] = sorted(name for name in folders if name not in ("segments", "png", "maps", "downloads", "columns", "geog")
                            and not is_hunt(Path(here) / name))
        frames = [Path(here) / name for name in names if FRAME.match(name)]
        if frames:
            found[Path(here)] = sorted(frames)
    return found


def _look_at(path: Path) -> dict:
    """What one output file says of its grid."""
    import numpy as np

    from gpuwm.offline_child import open_parent_history

    with open_parent_history(path) as data:
        ny, nx, nz = (len(data.dimensions[name]) for name in ("south_north", "west_east", "bottom_top"))

        def at(name, j, i):
            return float(np.asarray(data.variables[name].read_window(i0=i, ni=1, j0=j, nj=1)).ravel()[0])

        try:
            mp = int(data.getncattr("MP_PHYSICS"))
        except (AttributeError, KeyError, ValueError):
            mp = None
        return {"dx": float(data.getncattr("DX")), "nx": nx, "ny": ny, "nz": nz, "mp": mp,
                "corner": (at("XLAT", 0, 0), at("XLONG", 0, 0)), "middle": (at("XLAT", ny // 2, nx // 2), at("XLONG", ny // 2, nx // 2))}


def _speed(files_dir: Path, cells: int) -> tuple[float, float | None]:
    """What the forecast's own run says of this card: seconds for a step of a cell against an RTX 5070 Ti, and for a second
    of the forecast.  The report's clock is the model's alone; the time of the whole run has its downloads in it."""
    place, clock_s = files_dir, None
    try:
        clock_s = float(read_json(files_dir.parent / "report.json")["timing_seconds"]["forecast_and_io_inclusive"])
    except (KeyError, TypeError, ValueError):
        pass
    for _ in range(5):
        ran = read_json(place / "run-progress.json")
        if ran:
            try:
                began, ended = (datetime.fromisoformat(ran[key].replace("Z", "+00:00")) for key in ("started_at_utc", "updated_at_utc"))
                ran_s = (ended - began).total_seconds()
                model_s = float(ran["model_elapsed_seconds"])
                steps_s = cells * (int(ran["outer_step"]) * FORECAST_STEP_S + model_s * FORECAST_RADIATION_S)
                # The start does not hang on the card, and a small forecast says little of it.
                whole = (max(0.0, ran_s - FORECAST_START_S) + 30.0) / (steps_s + 30.0)
                if clock_s:
                    whole, ran_s = (clock_s + 10.0) / (FORECAST_CLOCK * steps_s + 10.0), clock_s + FORECAST_BESIDE_S
                if ran.get("status") == "complete" and 0.2 <= whole <= 5.0:     # one that waited or was carried on says nothing
                    return round(whole, 2), ran_s / model_s
            except (KeyError, TypeError, ValueError, ZeroDivisionError):
                pass
            break
        place = place.parent
    return 1.0, None


def read_forecast(folder: Path) -> Forecast:
    folder = Path(folder).resolve()
    if not folder.exists():
        raise HuntStop(f"{folder} is not there. Give the run-... folder that gpuwm go made, or a CONFIG.toml.")
    folder = is_hunt(folder) and forecast_of(folder) or folder
    found = _frame_folders(folder)
    if not found:
        raise HuntStop(f"{folder} holds no output files (wrfout_d*). Give the run-... folder that gpuwm go made, or a CONFIG.toml.")
    notes = []
    if len(found) > 1:
        newest = max(found, key=lambda place: found[place][-1].stat().st_mtime)
        notes.append(f"{folder.name} holds {len(found)} forecasts; this is the newest one: {newest.relative_to(folder)}")
    else:
        newest = next(iter(found))
    domains = {}
    for path in found[newest]:
        domains.setdefault(int(FRAME.match(path.name)[1]), []).append(path)
    still = {}
    for domain, paths in domains.items():
        first, last = _look_at(paths[0]), _look_at(paths[-1])
        if all(abs(a - b) < 1e-4 for a, b in zip(first["corner"], last["corner"])):
            still[domain] = first
    if not still:
        raise HuntStop(f"Every grid of {newest} moves with a storm; a hunt starts from one that stands still.")
    fits = {domain: seen for domain, seen in still.items() if FINEST_M <= seen["dx"] <= COARSEST_M} or still
    domain = min(fits, key=lambda one: (fits[one]["dx"], one))
    seen = fits[domain]
    if seen["dx"] < FINEST_M:
        raise HuntStop(f"This forecast has {seen['dx']:.0f} m already; a hunt makes about 100 m from a forecast of {FINEST_M:.0f} m to "
                       f"{COARSEST_M / 1000:g} km. For one nest in it: gpuwm downscale")
    if seen["dx"] > COARSEST_M:
        raise HuntStop(f"This forecast has {seen['dx'] / 1000:g} km, where no storm rotates as it should; a hunt needs {COARSEST_M / 1000:g} km or "
                       "finer. Make one with: gpuwm domain --point LAT,LON --root-dx 1")
    if len(domains) > 1:
        notes.append(f"The nests start in the forecast's grid d{domain:02d} ({seen['dx'] / 1000:g} km)")
    forecast = Forecast(folder=folder, files_dir=newest, domain=domain, frames=[(frame_time(path), path) for path in domains[domain]],
                        dx_m=seen["dx"], nx=seen["nx"], ny=seen["ny"], nz=seen["nz"], mp=seen["mp"], middle=seen["middle"], notes=notes)
    if len(domains) == 1:
        forecast.slower, forecast.took = _speed(newest, seen["nx"] * seen["ny"] * seen["nz"])
    from gpuwm.downscale import _resolve_parent_restart

    try:
        forecast.checkpoint = Path(_resolve_parent_restart("latest", forecast.files, domain))
    except (ValueError, OSError) as error:
        forecast.no_checkpoint = str(error)
    return forecast


# --- the card ----------------------------------------------------------------------------------------------------------

def card_now() -> dict | None:
    """Name, memory and what is free of the card the engine would take; None without one."""
    from gpuwm import cards
    from gpuwm.local_gpu import no_local_gpu

    if no_local_gpu() or os.environ.get("CUDA_VISIBLE_DEVICES") in ("", "-1"):
        return None
    listed = cards.readings()
    if not listed:
        return None
    chosen = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
    index = next((k for k, one in enumerate(listed) if chosen and one.uuid.startswith(chosen)), int(chosen) if chosen.isdigit() else 0)
    if index >= len(listed):
        return None
    names = cards.installed_cards()
    name = names[index].name if index < len(names) else "NVIDIA card"
    one = listed[index]
    return {"name": re.sub(r"^NVIDIA (GeForce )?", "", name), "total_gib": round(one.total_mib / 1024, 1),
            "free_gib": round((one.total_mib - one.used_mib) / 1024, 1), "assumed": False, "bus_id": one.bus_id}


def assumed_card(gib: float = 16.0) -> dict:
    return {"name": f"{gib:g} GB card", "total_gib": gib, "free_gib": gib, "assumed": True}


# --- grids -------------------------------------------------------------------------------------------------------------

def chain_of(dx_m: float, wanted_m: float | None = None) -> tuple[int | None, int, int]:
    """Ratios of the wide nest (None without one), the outer and the fine one: whole numbers, the nearest spacings."""
    wide = None
    if dx_m > TWO_STEPS_M:
        wide = min(RATIOS, key=lambda r: abs(math.log(dx_m / r / WIDE_M)))
        dx_m = dx_m / wide
    fine_m = wanted_m or FINE_M
    outer_m = min(OUTER_M, 3.5 * fine_m)
    if wanted_m:        # of the pairs that come near it the one with the usual outer nest
        off = {(a, b): abs(math.log(dx_m / a / b / wanted_m)) for a in RATIOS for b in RATIOS}
        near = [pair for pair in off if off[pair] <= min(off.values()) + ASKED_NEAR]
        return wide, *min(near, key=lambda pair: (abs(math.log(dx_m / pair[0] / outer_m)), off[pair]))
    outer = min(RATIOS, key=lambda r: abs(math.log(dx_m / r / outer_m)))
    allowed = [r for r in RATIOS if dx_m / outer / r >= 0.9 * fine_m] or [2]
    return wide, outer, min(allowed, key=lambda r: abs(math.log(dx_m / outer / r / fine_m)))


def coarser_chains(outer: int, fine: int, dx_m: float) -> list[tuple[int, int]]:
    """The pairs of ratios to try, the finest first: first the fine nest's step grows, then the outer one's."""
    pairs = [(outer, r) for r in range(fine, 1, -1)] + [(o, 2) for o in range(outer - 1, 1, -1)]
    kept = [pairs[0]]
    for pair in pairs[1:]:
        if dx_m / kept[-1][0] / kept[-1][1] < dx_m / pair[0] / pair[1] <= COARSEST_FINE_M:
            kept.append(pair)
    return kept


def cells_of(km: float, dx_m: float, ratio: int, up: bool = True) -> int:
    """Cells of a box this wide: whole cells of its parent."""
    count = km * 1000 / dx_m / ratio
    return max(8, math.ceil(count - 0.01) if up else math.floor(count + 0.01)) * ratio


def move_every(interval_s: int, speed_ms: float, box_km: float) -> int:
    """How often a nest is placed anew: on output times of its parent, when the storm has gone a part of the box."""
    seconds = min(MOVE_MAX_S, MOVE_SHARE * box_km * 1000 / max(speed_ms, 1.0))
    return max(1, math.floor(seconds / interval_s)) * interval_s


def off_middle(inflow, box_km: float, core_km: float) -> tuple[float, float]:
    """East and north (km) from the storm to the middle of the fine box: towards the inflow, but the core and
    ``INFLOW_CLEAR_KM`` behind it stay inside."""
    if not inflow:
        return 0.0, 0.0
    reach = inflow.get("core_reach_km") or {}
    parts = []
    for towards, behind in ((inflow["towards_east"], ("west", "east")), (inflow["towards_north"], ("south", "north"))):
        least = max(core_km, INFLOW_CLEAR_KM + float(reach.get(behind[0] if towards > 0 else behind[1], 0.0)))
        parts.append(math.copysign(min(abs(towards) * INFLOW_SHARE * box_km, max(0.0, box_km / 2 - least)), towards))
    return parts[0], parts[1]


def inflow_way(inflow) -> float:
    if not inflow:
        return 0.0
    return min(max(float(inflow["speed_ms"]) * INFLOW_MINUTES * 0.06, INFLOW_KM[0]), INFLOW_KM[1])


def edge_km(dx_m: float) -> float:
    """How far from the edge of the forecast's grid a storm has to be for its nest."""
    return FINE_KM / 2 + MARGIN_CELLS * dx_m / 1000


# --- times -------------------------------------------------------------------------------------------------------------

def busiest(track, minutes: float) -> tuple[datetime, datetime] | None:
    """The ``minutes`` with the most rotation near the ground."""
    points = [(when(row["time"]), float(row.get("uh_0_3km_m2s2") or 0.0)) for row in track or ()]
    if not points:
        return None
    length = timedelta(minutes=minutes)
    if points[-1][0] - points[0][0] <= length:
        return points[0][0], points[-1][0]
    best = max((start for start, _ in points if start + length <= points[-1][0]),
               key=lambda start: sum(value for time, value in points if start <= time <= start + length))
    return best, best + length


def times_of(storm: dict, forecast: Forecast, minutes: float | None) -> dict:
    first, last = when(storm["first"]), when(storm["last"])
    fine_start, fine_end = when(storm.get("strong_from") or storm["first"]), last + AFTER
    slack = timedelta(0)
    # Near an edge of the forecast's grid the box cannot go with the storm: only the part of its life farther inside
    inside = [when(time) for time in storm.get("inside") or ()] or [first, last]
    until = inside[1] if inside[1] < last - timedelta(minutes=2) else None
    fine_start, fine_end = max(fine_start, inside[0]), min(fine_end, until or fine_end)
    if minutes:
        window = busiest([row for row in storm.get("track") or () if inside[0] <= when(row["time"]) <= inside[1]] or storm.get("track"), minutes)
        if storm.get("by_hand"):        # no storm there: around the time that was given
            window = (when(storm["peak"]["time"]) - timedelta(minutes=minutes / 2),)
        if window:
            fine_start, fine_end = window[0], window[0] + timedelta(minutes=minutes)
        slack = SLACK
    frames = [time for time, _ in forecast.frames]
    fine_start = max(fine_start, forecast.first)
    outer_start = max([time for time in frames if time <= max(forecast.first, min(first, fine_start - LEAD))])
    outer_end = min([time for time in frames if time >= min(forecast.last, fine_end + slack, until or forecast.last)])
    minute = timedelta(minutes=1)
    fine_start = max(datetime(*fine_start.timetuple()[:5]), min(outer_start + LEAD, outer_end - 5 * minute))
    fine_end = min(fine_end, outer_end)
    if (outer_end - outer_start).total_seconds() < 1200 or fine_end - fine_start < 5 * minute:
        raise HuntStop(f"{storm['id']} has only {span((outer_end - outer_start).total_seconds())} of the forecast left; a nest needs 20 min or more. "
                       "A longer forecast has more: hours = ... in its CONFIG.toml, or another storm with --storm", 3)
    return {"outer": (outer_start, outer_end), "fine": (fine_start, fine_end)}


# --- asking the engine -------------------------------------------------------------------------------------------------

def nest_options(stage: str) -> list[str]:
    """What both nests have in common.  The physics stay the forecast's: only so is it the same storm."""
    if stage == "wide":
        return ["--physics-profile", "parent", "--nwp-diagnostics", "1", "--parent-pressure", "--accept-parent-cadence",
                "--render-products", "none", "--tiles", "auto"]
    return ["--physics-profile", "parent", "--les-below-m", f"{LES_BELOW_M}", "--les-closure", "tke", "--child-levels",
            f"{LEVELS[0]},{LEVELS[1]:g}", "--nwp-diagnostics", "1", "--severe-diagnostics", "1", "--parent-pressure",
            "--accept-parent-cadence", "--render-products", "none", "--tiles", "auto"]


class Asker:
    """``gpuwm downscale --dry-run``: what the card and the computer's memory hold.  Every answer is kept."""

    def __init__(self, forecast: Forecast, card: dict, folder: Path, frames: list, output_s: int = 60):
        self.forecast, self.card, self.folder, self.frames, self.output_s = forecast, card, Path(folder), frames[:3], output_s
        self.answers = {}

    def command(self, ratio: int, cells: int, out: Path, stage: str) -> list[str]:
        lat, lon = self.forecast.middle
        memory = ["--vram-gib", f"{self.card['total_gib']:g}"] if self.card["assumed"] else ["--auto-vram"]
        return [*engine(), "downscale", *map(str, self.frames), "--parent-domain", str(self.forecast.domain),
                "--parent-restart", str(self.forecast.checkpoint), "--point", f"{lat},{lon}", "--ratio", str(ratio),
                "--child-size", f"{cells},{cells}", *nest_options(stage), *memory, "--output-interval-seconds", str(self.output_s),
                "--dry-run", "--out", str(out)]

    def ask(self, ratio: int, cells: int, stage: str) -> dict:
        key = ratio, cells, stage == "wide"
        if key not in self.answers:
            self.answers[key] = self._ask(ratio, cells, stage)
        return self.answers[key]

    def _ask(self, ratio, cells, stage):
        self.folder.mkdir(parents=True, exist_ok=True)
        out = self.folder / f"ask-{ratio}-{cells}"
        done = subprocess.run(self.command(ratio, cells, out, stage), capture_output=True, text=True, env=environment(),
                              stdin=subprocess.DEVNULL, errors="replace")
        said = done.stdout + "\n" + done.stderr
        write_text(self.folder / f"ask-{ratio}-{cells}.log", said)
        document = read_json(Path(f"{out}.downscale-plan.json"))
        if done.returncode or document is None:
            sentence = last_sentence(done.stderr or done.stdout)
            if "smaller child" in said or "memory" in sentence.lower():
                return {"holds": False, "tiles": None, "why": sentence}
            raise HuntStop(f"The model does not take this forecast as the parent of a nest: {sentence} (its whole answer: "
                           f"{self.folder / f'ask-{ratio}-{cells}.log'})")
        memory, streaming, grid = document.get("memory") or {}, document.get("streaming") or {}, document.get("child_grid") or {}
        budget = (streaming if not self.card["assumed"] else memory).get("budget_bytes") or memory.get("budget_bytes")
        in_tiles = streaming.get("mode") == "streamed"
        return {"holds": True, "tiles": in_tiles, "need": memory.get("peak_envelope_bytes") or streaming.get("peak_envelope_bytes"),
                "budget": budget, "nz": int(grid.get("nz") or LEVELS[0]), "dt_s": float(grid.get("dt") or 0),
                "card_bytes": streaming.get("streamed_peak_bytes") if in_tiles else streaming.get("peak_envelope_bytes") or memory.get("peak_envelope_bytes"),
                "config": f"{out}.child.toml"}

    def said(self, key) -> dict:
        """One answer, in a few words for plan.json."""
        ratio, cells, _ = key
        answer, dx = self.answers[key], self.forecast.dx_m / ratio
        return {"dx_m": round(dx, 1), "box_km": round(cells * dx / 1000, 1), "needs_gib": round((answer.get("need") or 0) / 2 ** 30, 1) or None,
                "goes": ("in tiles" if answer["tiles"] else "in one piece") if answer["holds"] else "not at all"}

    def whole(self, ratio, cells, stage) -> dict | None:
        """The answer when the card holds this box in one piece."""
        answer = self.ask(ratio, cells, stage)
        return answer if answer["holds"] and not answer["tiles"] else None

    def largest_whole(self, ratio, most, least, stage) -> tuple[int, dict] | None:
        """The largest box from ``least`` to ``most`` cells that the card holds in one piece."""
        top = self.ask(ratio, most, stage)
        if top["holds"] and not top["tiles"]:
            return most, top
        if least >= most:
            return None
        low = self.ask(ratio, least, stage)
        if not low["holds"] or low["tiles"]:
            return None
        size = least
        if top.get("need") and top["need"] > low["need"] and low.get("budget"):
            share = (low["budget"] - low["need"]) / (top["need"] - low["need"])     # what a box needs grows with its area
            size = int(math.sqrt(least ** 2 + (most ** 2 - least ** 2) * min(1.0, max(0.0, share))))
        for _ in range(3):
            size = min(size, most - ratio) // ratio * ratio
            if size <= least:
                break
            answer = self.whole(ratio, size, stage)
            if answer:
                return size, answer
            size = min(size - ratio, int(size * 0.97))
        return least, low


# --- what it costs -----------------------------------------------------------------------------------------------------

def takes_seconds(stage: dict, forecast: Forecast, run_s: float) -> float:
    cells, moves, tiles, dt_s = stage["nx"] * stage["ny"] * stage["nz"], stage["segments"], stage["tiles"], stage["dt_s"]
    step = CELL_STEP_S.get(forecast.mp, OTHER_CELL_STEP_S)[1 if stage.get("fast") else 0] * forecast.slower
    return (cells * run_s / dt_s * step * (TILES_TAKE if tiles else 1.0) + START_S + START_MORE_S * max(0.0, cells / 1e6 - 2)
            + (MOVE_S + MOVE_MORE_S * cells / 1e6) * max(0, moves - 1))


def fast_steps(config) -> bool:
    """Whether the nest of this configuration takes the engine's fast large-eddy steps."""
    try:
        from gpuwm.core import les_gate
        from gpuwm.explain import muted_warnings
        from gpuwm.offline_child import resolve_child_run_config

        with muted_warnings():
            return not les_gate.stopped_by(resolve_child_run_config(config))
    except Exception:       # only the estimate of the time hangs on it
        return False


def price(stage: dict, forecast: Forecast, maps: bool) -> None:
    """Puts files, time and maps of a stage into it."""
    cells = stage["nx"] * stage["ny"] * stage["nz"]
    run_s = (when(stage["end"]) - when(stage["start"])).total_seconds()
    frames = run_s / stage["output_s"] + 1
    moves = math.ceil(run_s / stage["move_s"])
    stage["segments"] = moves
    stage["history_bytes"] = int(frames * cells * BYTES_A_CELL)
    stage["checkpoint_bytes"] = int(3 * cells * CHECKPOINT_BYTES_A_CELL)
    stage["seconds"] = round(takes_seconds(stage, forecast, run_s))
    every = 300 if stage["stage"] != "fine" else 60
    stage["maps"] = round(run_s / every + 1) * MAPS_A_TIME if maps and stage["stage"] != "wide" else 0


# --- one storm ---------------------------------------------------------------------------------------------------------

def _stage(name, domain, parent, ratio, dx_m, cells, answer, start, end, output_s, move_s, offset) -> dict:
    return {
        "stage": name, "domain": domain, "parent": parent, "ratio": ratio, "dx_m": round(dx_m, 2),
        "dt_s": round(answer["dt_s"] or dx_m / 200, 4), "nx": cells, "ny": cells, "nz": answer["nz"],
        "box_km": round(cells * dx_m / 1000, 1), "physics": "parent", "levels": None if name == "wide" else list(LEVELS),
        "les": None if name == "wide" else "tke", "start": stamp(start), "end": stamp(end), "output_s": output_s, "move_s": move_s,
        "offset": {"east_km": round(offset[0], 2), "north_km": round(offset[1], 2)}, "tiles": bool(answer["tiles"]),
        "needs_gib": round((answer.get("card_bytes") or 0) / 2 ** 30, 1), "fast": answer.get("fast", False)}


def fine_output_s(times) -> int:
    return 60 if (times[1] - times[0]).total_seconds() > SPARSE_AFTER_S else OUTPUT_S["fine"]


def nest_of(storm: dict, forecast: Forecast, choice: dict, card: dict, folder: Path) -> dict:
    """The nests of one storm, as large and as fine as the card holds them."""
    times = times_of(storm, forecast, choice.get("minutes"))
    inflow = storm.get("inflow")
    speed = float((storm.get("motion") or {}).get("speed_ms") or 10.0)
    core_km = float(storm.get("radius_km") or 6.0) + float(storm.get("path_error_km") or 1.5) + speed * FINE_MOVE_S / 2000
    interval = forecast.interval_s
    wide, outer, fine = chain_of(forecast.dx_m, choice.get("dx_m"))
    dx1 = forecast.dx_m / (wide or 1)
    asker = Asker(forecast, card, folder, forecast.around(*times["fine"]))
    pairs = coarser_chains(outer, fine, dx1) if not choice.get("dx_m") else [(outer, fine)]
    along = max(abs(inflow["towards_east"]), abs(inflow["towards_north"])) if inflow else 0.0

    def outer_box(ratio, fine_km):
        """(least, wanted) km of the outer nest around a fine one so wide."""
        dx = dx1 / ratio
        move_s = move_every(60 if wide else interval, speed, OUTER_KM[1])
        way = speed * (move_s + FINE_MOVE_S) / 1000
        least = fine_km + 2 * OWN_GROUND_CELLS * dx / 1000 + way + OUTER_SPARE_KM
        return least, max(least, min(max(least + inflow_way(inflow) * along, OUTER_KM[0]), OUTER_KM[1])), move_s

    if not card["assumed"]:     # both questions that a large card answers with yes, at once
        with ThreadPoolExecutor(2) as pool:
            r = pairs[0]
            size = cells_of(FINE_KM, dx1 / r[0] / r[1], r[0] * r[1])
            box = cells_of(outer_box(r[0], FINE_KM)[1], dx1 / r[0], r[0])
            for work in (pool.submit(asker.ask, r[0] * r[1] * (wide or 1), size, "fine"), pool.submit(asker.ask, r[0] * (wide or 1), box, "outer")):
                work.result()

    # The fine nest is asked straight in the forecast: the files of the outer one are not there yet
    chosen, finest = None, dx1 / pairs[0][0] / pairs[0][1]
    for number, (r_outer, r_fine) in enumerate(pairs):
        whole, dx = r_outer * r_fine, dx1 / r_outer / r_fine
        most, least = cells_of(FINE_KM, dx, whole), cells_of(FINE_LEAST_KM, dx, whole)
        got = asker.largest_whole(whole * (wide or 1), most, most if number == 0 and len(pairs) > 1 else least, "fine")
        if got:
            chosen = r_outer, r_fine, *got
            break
    if chosen is None:          # no spacing goes in one piece: tiles, at the finest that is not far below 170 m
        for r_outer, r_fine in sorted(pairs, key=lambda pair: abs(math.log(dx1 / pair[0] / pair[1] / 167))):
            whole, dx = r_outer * r_fine, dx1 / r_outer / r_fine
            answer = asker.ask(whole * (wide or 1), cells_of(FINE_KM, dx, whole), "fine")
            if answer["holds"]:
                chosen = r_outer, r_fine, cells_of(FINE_KM, dx, whole), answer
                break
    if chosen is None:
        need = min((answer.get("need") or 0) for answer in asker.answers.values()) or None
        raise CardTooSmall(too_small(card, need, dx1 / pairs[-1][0] / pairs[-1][1]))
    r_outer, r_fine, cells, answer = chosen
    dx_outer, dx_fine = dx1 / r_outer, dx1 / r_outer / r_fine
    fine_km = cells * dx_fine / 1000

    least, wanted, move_s = outer_box(r_outer, fine_km)
    room = (min(forecast.nx, forecast.ny) - 2 * MARGIN_CELLS) * forecast.dx_m / 1000
    if least > room:
        raise HuntStop(f"The forecast's grid is {min(forecast.nx, forecast.ny) * forecast.dx_m / 1000:.0f} km wide and the outer nest needs "
                       f"{least + 2 * MARGIN_CELLS * forecast.dx_m / 1000:.0f} km. Make a wider one: gpuwm domain --point LAT,LON --root-dx 1 --grid 300x300", 3)
    wanted = min(wanted, room)
    ask_ratio = r_outer * (wide or 1)
    most, low = cells_of(wanted, dx_outer, r_outer), cells_of(least, dx_outer, r_outer)
    got = asker.largest_whole(ask_ratio, most, low, "outer")
    if got is None:
        got = low, asker.ask(ask_ratio, low, "outer")
        if not got[1]["holds"]:
            raise CardTooSmall(too_small(card, got[1].get("need"), dx_outer))
    outer_cells, outer_answer = got
    outer_km = outer_cells * dx_outer / 1000

    offset = off_middle(inflow, fine_km, core_km)
    spare = max(0.0, outer_km - least) / 2 / along if along else 0.0
    outer_offset = tuple(have + spare * towards for have, towards in
                         zip(offset, (inflow["towards_east"], inflow["towards_north"]) if inflow else (0.0, 0.0)))
    answer["fast"], outer_answer["fast"] = fast_steps(answer["config"]), fast_steps(outer_answer["config"])
    stages, first = [], 2 if forecast.domain < 2 else forecast.domain + 1
    if wide:
        wide_km = min(max(WIDE_KM, outer_km + 2 * OWN_GROUND_CELLS * dx1 / 1000 + speed * 1.8 + 10), room)
        size = cells_of(wide_km, dx1, wide)
        wide_answer = asker.ask(wide, size, "wide")
        if not wide_answer["holds"]:
            raise CardTooSmall(too_small(card, wide_answer.get("need"), dx1))
        stages.append(_stage("wide", first, "forecast", wide, dx1, size, wide_answer, *times["outer"], WIDE_OUTPUT_S,
                             move_every(interval, speed, wide_km), outer_offset))
        first += 1
    stages.append(_stage("outer", first, "wide" if wide else "forecast", r_outer, dx_outer, outer_cells, outer_answer, *times["outer"],
                         OUTPUT_S["outer"], move_s, outer_offset))
    stages.append(_stage("fine", first + 1, "outer", r_fine, dx_fine, cells, answer, *times["fine"], fine_output_s(times["fine"]), FINE_MOVE_S, offset))
    return add_up({
        "storm": storm["id"], "stages": stages, "why_grid": why_grid(card, dx_fine, finest, fine_km, answer["tiles"], choice.get("dx_m")),
        "asked": {"dx_m": choice.get("dx_m"), "minutes": choice.get("minutes")},
        "asked_the_engine": [asker.said(key) for key in asker.answers], "ends": ends_when(storm, times, choice.get("minutes")),
        "near_edge": near_edge(storm, choice.get("minutes")),
        "still_strong_at_end": not choice.get("minutes") and when(storm["last"]) >= forecast.last - timedelta(minutes=10)},
        forecast, not choice.get("no_maps"))


def ends_when(storm: dict, times: dict, minutes) -> str:
    if minutes:
        return (f"after the {minutes:g} min with the most rotation near the ground, which the outer nest finds; that one ends at the latest "
                f"{clock(times['outer'][1])} UTC")
    return f"when {storm['id']} has had no rotating updraft for 45 min, at the latest {clock(times['outer'][1])} UTC"


def near_edge(storm: dict, minutes) -> str | None:
    """What an edge of the forecast's grid takes from the fine nest."""
    if minutes or not storm.get("inside") or storm.get("by_hand"):
        return None
    begins, ends = (when(time) for time in storm["inside"])
    parts = []
    if begins > max(when(storm.get("strong_from") or storm["first"]), when(storm["first"])) + timedelta(minutes=5):
        parts.append(f"before {clock(begins)}")
    if ends < when(storm["last"]) - timedelta(minutes=5):
        parts.append(f"after {clock(ends)}")
    return (f"{storm['id']} is too close to the edge of the forecast's grid {' and '.join(parts)} UTC, so its fine nest leaves that out; "
            "a larger grid has all of it.") if parts else None


def add_up(nest: dict, forecast: Forecast, maps: bool) -> dict:
    """Time, disk and maps of each stage, and of them all."""
    stages = nest["stages"]
    for stage in stages:
        price(stage, forecast, maps)
    nest.update({
        "maps_seconds": round(sum(stage["maps"] for stage in stages) * MAP_S),
        "disk_bytes": sum(stage["history_bytes"] + stage["checkpoint_bytes"] + stage["maps"] * MAP_BYTES for stage in stages),
        "seconds": round(sum(stage["seconds"] for stage in stages) + 60)})
    return nest


def shorter(nest: dict, storm: dict, forecast: Forecast, minutes: float, maps: bool) -> dict:
    """What the same nests cost with ``--minutes``."""
    times = times_of(storm, forecast, minutes)
    stages = [{**stage, **{key: stamp(time) for key, time in zip(("start", "end"), times["fine" if stage["stage"] == "fine" else "outer"])}}
              for stage in nest["stages"]]
    stages[-1]["output_s"] = fine_output_s(times["fine"])
    return add_up({**nest, "stages": stages}, forecast, maps)


def why_grid(card, dx_m, finest_m, box_km, tiles, asked) -> str:
    whose = f"a {card['total_gib']:.0f} GB card" if card["assumed"] else f"your {card['total_gib']:.0f} GB card"
    words = f"{dx_m:.0f} m"
    if asked:
        if abs(dx_m - asked) > 0.02 * asked:
            words += f", next to the {asked:g} m you asked for (nests go in whole steps)"
        else:
            words += " as you asked"
        return f"{words}; {whose} runs its {box_km:.0f} km box " + ("in tiles, which takes longer" if tiles else "in one piece")
    if tiles:
        return (f"{words} in tiles, because {whose} holds no box of {FINE_LEAST_KM:.0f} km in one piece ({card['free_gib']:.1f} GB of it are free); "
                "that takes longer")
    if dx_m > finest_m * 1.01:
        return (f"{words} because {whose} holds a {box_km:.0f} km box at it in one piece, and not at {finest_m:.0f} m "
                f"({card['free_gib']:.1f} GB of it are free)")
    return f"{words} because {whose} holds the whole {box_km:.0f} km box at it"


def too_small(card, need, dx_m) -> str:
    asks = f" needs {need / 2 ** 30:.1f} GB" if need else " needs more"
    who = "" if card["assumed"] else holders(card)
    return (f"The card has {card['free_gib']:.1f} GB free and the smallest nest ({dx_m:.0f} m, {FINE_LEAST_KM:.0f} x {FINE_LEAST_KM:.0f} km){asks}. "
            + (who + "; stop it and give the same command again." if who else "A card with more memory runs it."))


def holders(card) -> str:
    """Who else holds the card's memory: ``NAME (pid N) holds 11.4 GB``."""
    try:
        done = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_bus_id,pid,used_memory,process_name", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=20)
        rows = [[part.strip() for part in line.split(",", 3)] for line in done.stdout.splitlines() if line.count(",") >= 3]
        rows = [row for row in rows if row[0][-7:].lower() == str(card.get("bus_id", row[0]))[-7:].lower() and row[2].isdigit()]
        pid, used, name = max(((int(row[1]), int(row[2]), row[3]) for row in rows), key=lambda row: row[1])
        return f"{Path(name.split()[0]).name} (pid {pid}) holds {used / 1024:.1f} GB"
    except (OSError, ValueError, subprocess.SubprocessError):
        return ""


def asked_now(storm: dict, storms: dict, choice: dict) -> bool:
    """Whether this command names the storm by a place; the hunt's folder also knows the places of the commands before."""
    if not storm.get("asked"):
        return False
    places = storms.get("asked_at")
    if places is None:
        return True
    return any(places[n - 1] in choice.get("at", ()) for n in storm.get("asked_all") or [storm["asked"]])


def choose(storms: dict, choice: dict) -> tuple[list[dict], list[dict]]:
    """The storms to hunt and the others with the reason: the ones named first, then the best."""
    listed = {storm["id"]: storm for storm in storms["storms"]}
    named = []
    for name in choice.get("storm") or ():
        name = name.upper() if name.upper() in listed else name
        if name not in listed:
            raise HuntStop(f"There is no storm {name}; this forecast has {', '.join(listed) or 'none'} (gpuwm hunt FORECAST --list shows them).")
        if listed[name].get("fit"):
            raise HuntStop(f"{name} gets no nest: {listed[name]['fit']}.", 3)
        named.append(listed[name])
    asked = [storm for storm in storms["storms"] if asked_now(storm, storms, choice)]
    for storm in asked:
        if storm.get("fit"):
            raise HuntStop(f"The storm at the place you gave ({storm['id']}) gets no nest: {storm['fit']}.", 3)
    taken = []
    for storm in [*named, *asked]:
        if storm not in taken:
            taken.append(storm)
    most = max(choice.get("storms") or 1, len(taken)) if taken or choice.get("storms") is None else choice["storms"]
    for storm in storms["storms"]:
        if len(taken) < most and storm not in taken and not storm.get("fit") and storm.get("covered_by") not in [one["id"] for one in taken]:
            taken.append(storm)
    others = []
    for storm in storms["storms"]:
        if storm not in taken:
            why = storm.get("fit") or (f"the nest of {storm['covered_by']} has it too" if storm.get("covered_by") in [one["id"] for one in taken] else f"{taken[-1]['id']} has a higher score (--storms {len(taken) + 1} takes both)" if len(taken) == 1 else
                                       f"others have a higher score (--storms {len(taken) + 1} takes one more)")
            others.append({"storm": storm["id"], "why": why})
    return taken, others


def make(storms: dict, choice: dict, forecast: Forecast, *, card: dict, folder: Path, known: dict | None = None) -> dict:
    """The plan of a hunt; the nests that ``known`` (the plan before) has stay what they are."""
    taken, others = choose(storms, choice)
    kept = {nest["storm"]: nest for nest in (known or {}).get("nests", ())}
    nests = [kept.get(storm["id"]) or nest_of(storm, forecast, choice, card, folder) for storm in taken]
    import gpuwm

    return {
        "schema": PLAN_SCHEMA, "gpuwm": getattr(gpuwm, "__version__", None),
        "forecast": {"files_dir": str(forecast.files_dir), "domain": forecast.domain, "dx_m": forecast.dx_m,
                     "nx": forecast.nx, "ny": forecast.ny, "middle": list(forecast.middle),
                     "interval_s": forecast.interval_s, "checkpoint": str(forecast.checkpoint)},
        "asked": {"storms": choice.get("storms") or 1, "storm": list(choice.get("storm") or ()), "at": list(choice.get("at") or ()),
                  "dx_m": choice.get("dx_m"), "minutes": choice.get("minutes")},
        "card": {key: value for key, value in card.items() if key != "bus_id"}, "nests": nests, "not_run": others}

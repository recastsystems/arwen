"""Asks the storm finder (``rw_wrfbatch --storms``) and says what it found.

The finder reads the output files; nothing here opens one.  Each question is a JSON file, each answer one JSON document:

* :func:`find` -- the rotating storms of a forecast, the best first (``storms.json``);
* :func:`again` -- the same storm in the files of its outer nest: the fine nest's path and times;
* :func:`look` -- the new files of a nest that runs: does the storm live, and where does the nest go next;
* :func:`sum` -- the numbers of a finished nest, and the largest values over the ground it has passed.
"""

from __future__ import annotations

import contextlib
import functools
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

ABI = "gpuwm.storms.v1"
TOO_OLD = "The map program of this installation is older than this gpuwm: gpuwm fetch-bridges"
MISSING = "The map program of this installation is not there: gpuwm fetch-bridges"

#: Folder names that say nothing about a forecast.
PLAIN_FOLDERS = re.compile(r"(?i)wrfout|output|out|run([-_].*)?|runs|chain|forecast|history|data|[\d_TZ-]+")
LISTED = 8                      # storms of --list; the file has them all
NAME = " {:<3} "
PROGRESS = re.compile(r"PROGRESS (\d+) of (\d+)")


def _stop(sentence: str, code: int = 2) -> Exception:
    from gpuwm.hunt_plan import HuntStop

    return HuntStop(sentence, code)


# --- the program --------------------------------------------------------------------------------------------------------

def renderer():
    """The renderer's file or None.  Which one it is stands in the logs of the maps, not between the lines of a hunt that runs."""
    from gpuwm.rustwx import find_renderer

    said = io.StringIO()
    try:
        with contextlib.redirect_stderr(said):
            return find_renderer()
    finally:
        sys.stderr.write("".join(line for line in said.getvalue().splitlines(True) if not line.startswith("renderer: selected ")))


def program() -> list[str]:
    """The command that answers, asked once whether it can."""
    given = os.environ.get("GPUWM_RW_STORMS", "").strip()
    if given:
        words = [given] if Path(given).is_file() else [word.strip('"') for word in shlex.split(given, posix=os.name != "nt")]
    else:
        try:
            found = renderer()
        except (OSError, ValueError, RuntimeError) as error:
            raise _stop(str(error).split(".  ")[0] + "; unset it, or: gpuwm fetch-bridges") from None
        if found is None:
            raise _stop(MISSING)
        words = [str(found)]
    try:
        changed = os.stat(words[-1]).st_mtime_ns
    except OSError:
        changed = 0
    if not _answers(tuple(words), changed):
        raise _stop(TOO_OLD)
    return words


@functools.lru_cache(maxsize=8)
def _answers(words: tuple, changed: int) -> bool:
    try:
        done = subprocess.run([*words, "--storms", "--abi"], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return False
    return done.returncode == 0 and done.stdout.split()[:1] == [ABI]


_running: set = set()


def stop():
    """Ends the questions that are being answered in other threads, so that nobody waits for them."""
    for program_ in list(_running):
        program_.kill()


def _ask(do: str, request: dict, *, behind: bool = False, shown: bool = False) -> dict:
    """One question.  ``behind``: beside a running model, which goes first; ``shown``: how far it is, on a terminal."""
    from gpuwm.parent_death import child_environment

    command, options = program(), {}
    environment = {**os.environ, **child_environment()}
    if behind:
        environment.setdefault("RAYON_NUM_THREADS", str(max(1, min(8, (os.cpu_count() or 2) // 2))))
        if os.name == "nt":
            options["creationflags"] = subprocess.BELOW_NORMAL_PRIORITY_CLASS
        elif shutil.which("nice"):
            command = ["nice", "-n", "19", *command]
    with tempfile.TemporaryDirectory(prefix="gpuwm-hunt-") as folder:
        question = Path(folder) / f"{do}.json"
        question.write_text(json.dumps({**request, "do": do}, default=str), encoding="utf-8")
        with open(Path(folder) / "answer.json", "w+", encoding="utf-8") as answer:
            running = subprocess.Popen([*command, "--storms", str(question)], stdin=subprocess.DEVNULL, stdout=answer, stderr=subprocess.PIPE,
                                       text=True, encoding="utf-8", errors="replace", env=environment, **options)
            said, terminal = [], shown and sys.stderr.isatty()
            _running.add(running)
            try:
                with running.stderr:
                    for line in running.stderr:
                        far = PROGRESS.match(line)
                        if far is None:
                            said.append(line.strip())
                        elif terminal:
                            sys.stderr.write(f"\r  {far[1]} of {far[2]} times read ")
                            sys.stderr.flush()
                code = running.wait()
            except BaseException:
                running.kill()
                running.wait()
                raise
            finally:
                _running.discard(running)
                if terminal:
                    sys.stderr.write("\r" + " " * 40 + "\r")
                    sys.stderr.flush()
            answer.seek(0)
            text = answer.read()
    try:
        told = json.loads(text)
    except ValueError:
        told = None
    if code == 0 and isinstance(told, dict):
        return told
    if code == 3 and isinstance(told, dict) and told.get("error"):
        sentence = str(told["error"]).strip().rstrip(".")
        raise _stop(sentence[:1].upper() + sentence[1:] + ".")
    last = next((line for line in reversed(said) if line), f"it ended with code {code} and said nothing")
    raise _stop(f"The storm finder failed: {last}", 1)


# --- the four questions -------------------------------------------------------------------------------------------------

def find(files, domain: int, at=(), out=None, edge_km: float = 34.0, settings: dict | None = None) -> dict:
    """The storms of the forecast these files are; written to ``out``, whole or not at all."""
    files = [Path(path) for path in files]
    storms = _ask("find", {"files": [str(path) for path in files], "domain": domain, "at": list(at or ()), "edge_km": edge_km,
                           "settings": settings or {}}, shown=True)
    if files:
        storms["forecast"] = {"folder": str(files[0].parent), "name": name_of(files[0].parent), **storms["forecast"]}
    if out is not None:
        from gpuwm.hunt_plan import write_json

        write_json(out, storms)
    return storms


def again(request: dict) -> dict:
    return _ask("again", request, behind=False)


def look(request: dict) -> dict:
    return _ask("look", request, behind=True)


def sum(request: dict, behind: bool = False) -> dict:
    return _ask("sum", request, behind=behind)


def name_of(folder: Path) -> str:
    """What a forecast is called: the nearest folder above its files whose name says something."""
    for place in (Path(folder), *Path(folder).parents):
        name = re.sub(r"^hunt-(?=.)|-go$", "", place.name)
        if name and not PLAIN_FOLDERS.fullmatch(name):
            return name
    return Path(folder).name


# --- what is printed ----------------------------------------------------------------------------------------------------

def _when(text: str) -> datetime:
    return datetime.strptime(text[:19], "%Y-%m-%dT%H:%M:%S")


def _clock(text: str) -> str:
    return f"{_when(text):%H:%M}"


def _day(text: str) -> str:
    time = _when(text)
    return f"{time.day} {time:%b %H:%M}"


def _span(seconds: float) -> str:
    minutes = max(1, round(seconds / 60))
    return f"{minutes} min" if minutes < 60 else f"{minutes // 60} h" + (f" {minutes % 60} min" if minutes % 60 else "")


def _size(count: float) -> str:
    return f"{count / 1e9:.1f} GB" if count < 9.95e9 else f"{count / 1e9:.0f} GB"


def place(row: dict) -> str:
    """``14 km NW of Gainesville, Texas (33.71N 97.24W)``."""
    lat, lon = row["lat"], row["lon"]
    here = f"{abs(lat):.2f}{'S' if lat < 0 else 'N'} {abs(lon):.2f}{'W' if lon < 0 else 'E'}"
    return f"{row['words']} ({here})" if row.get("words") else here


def _storm_lines(storm: dict) -> list[str]:
    head = NAME.format(storm["id"]) + f"score {storm['score']:<4.0f} "
    if storm.get("by_hand"):
        return [head + f"the place you gave: {place(storm['peak'])}, no rotating storm is near it at {_clock(storm['peak']['time'])}"]
    if storm.get("fit"):
        return [head + f"no nest: {storm['fit']}" + (" (a place you gave)" if storm.get("asked") else "")]
    first, last, most, motion = storm["first"], storm["last"], storm["most"], storm.get("motion") or {}
    pad = " " * len(NAME.format(storm["id"]))
    life = f"{_clock(first)} to {_clock(last)} UTC ({_span((_when(last) - _when(first)).total_seconds())}), strongest {_clock(storm['peak']['time'])}"
    if motion.get("speed_ms", 0) >= 1:
        life += f", moving {motion['towards']} at {motion['speed_ms']:.0f} m/s"
    lines = [head + place(storm["peak"]) + (", a place you gave" if storm.get("asked") else ""), pad + life,
             pad + f"rotation {most['uh_2_5km_m2s2']:.0f} m2/s2 (2-5 km up), {most['uh_0_3km_m2s2']:.0f} (0-3 km), updraft {most['updraft_ms']:.0f} m/s"]
    if storm.get("turns") == "other":
        lines[-1] += "; it turns the other way round, against the sense of a cyclone"
    if storm.get("covered_by"):
        lines.append(pad + f"the nest of {storm['covered_by']} has it too")
    return lines


def _stage_line(stage: dict) -> str:
    cells = f"{stage['dx_m']:.0f} m, {stage['box_km']:.0f} x {stage['box_km']:.0f} km, {stage['nz']} levels, {_clock(stage['start'])} to {_clock(stage['end'])} UTC"
    return (f"  {stage['stage'] + ' nest':<11} {cells:<55} {stage['needs_gib']:>5.1f} GB on the card  {_size(stage['history_bytes']):>7} of files   "
            f"about {_span(stage['seconds'])}" + (", in tiles" if stage.get("tiles") else ""))


def _plan_lines(nest: dict, plan: dict) -> list[str]:
    head = {"done": f"{nest['storm']} is done already; it was:", "begun": f"{nest['storm']} has begun; the whole of it:"}
    lines = [head.get(nest.get("is"), f"It would run {nest['storm']}:"), *(_stage_line(stage) for stage in nest["stages"]), f"  {nest['why_grid']}."]
    free, fine = plan.get("disk_free_bytes"), nest["stages"][-1]
    line = f"  With the maps in all about {_span(nest['seconds'])} and {_size(nest['disk_bytes'])}" + (f"; {_size(free)} are free on this disk." if free else ".")
    minutes = (_when(fine["end"]) - _when(fine["start"])).total_seconds() / 60
    if minutes > 90 and not (nest.get("asked") or plan.get("asked") or {}).get("minutes"):
        left = 1 - 60 / minutes
        line += (f" (--minutes 60: at most {_span(nest['seconds'] - left * fine['seconds'])} and "
                 f"{_size(nest['disk_bytes'] - left * fine['history_bytes'])})")
    lines.append(line)
    lines.append(f"  It ends {nest['ends']}.")
    if nest.get("near_edge"):
        lines.append(f"  {nest['near_edge']}")
    return lines


def say_list(storms: dict, plan: dict | None) -> str:
    """What ``--list`` prints: the storms, and what would be run."""
    seen, listed = storms["forecast"], storms["storms"]
    every = f"{seen['interval_s'] / 60:g} min"
    lines = [f"{seen.get('name') or 'forecast'}, {seen['dx_m'] / 1000:.3g} km, {_day(seen['first'])} to {_day(seen['last'])} UTC, output every {every}"]
    if storms.get("unreadable"):
        count = len(storms["unreadable"])
        lines.append(f"{count} of its files cannot be read and {'was' if count == 1 else 'were'} left out: {', '.join(storms['unreadable'][:3])}" + (" ..." if count > 3 else ""))
    if not listed:
        lines.append("No storm with a rotating updraft.")
        return "\n".join(lines)
    points = (storms.get("settings") or {}).get("points") or {"strength": 70, "lifetime": 30}
    able = [storm for storm in listed if not storm.get("fit") and not storm.get("by_hand")]
    rest = f" ({len(listed) - len(able)} more are too weak, too short or too near an edge)" if len(able) < len(listed) else ""
    lines += [f"{len(able) or 'No'} {'storm' if len(able) == 1 else 'storms'} with a rotating updraft that a nest can follow{rest}, the best first.",
              f"Score: {points['strength']:.0f} for strength, {points['lifetime']:.0f} for a long life, compared with the strongest one here.", ""]
    planned = {nest["storm"] for nest in (plan or {}).get("nests", ())}
    shown = [storm for n, storm in enumerate(listed) if n < LISTED or storm["id"] in planned or storm.get("asked")]
    for storm in shown:
        lines += _storm_lines(storm)
    if len(shown) < len(listed):
        lines.append(f" and {len(listed) - len(shown)} with a lower score (all of them are in storms.json)")
    if plan and plan.get("nests"):
        card = plan.get("card") or {}
        lines.append("")
        if card.get("assumed"):
            lines.append(f"This machine has no NVIDIA card; these numbers are for one with {card['total_gib']:.0f} GB.")
        for nest in plan["nests"]:
            lines += _plan_lines(nest, plan)
    return "\n".join(lines)

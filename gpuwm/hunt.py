"""``gpuwm hunt``: the best rotating storms of a forecast, run again with nests that move with them.

This file is the command: its options and the order of its steps.  The parts:

* :mod:`gpuwm.hunt_storms`: asks the storm finder (``rw_wrfbatch --storms``) and says what it found;
* :mod:`gpuwm.hunt_plan`: grids, times, sizes for the card, disk and time;
* :mod:`gpuwm.hunt_run`: starts, watches, corrects, ends and carries on the ``gpuwm downscale`` runs;
* :mod:`gpuwm.hunt_maps`: the maps and the result files.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import re
import shutil
import signal
import sys
import threading
from datetime import datetime
from pathlib import Path

HELP = "find a forecast's best rotating storms and run them again with 300 m and 100 m nests that move with them"

DESCRIPTION = """\
Takes a forecast, finds its best rotating storms, goes back to before each one got going and runs it again with two
nests that move with it: an outer one of about 300 m and in it a fine one of about 100 m, both without a boundary
layer scheme (LES).  It ends when nothing is left to follow, and draws the maps.

  gpuwm hunt FORECAST_FOLDER --list     shows the storms and what they would cost; runs nothing
  gpuwm hunt FORECAST_FOLDER            hunts the best one
  gpuwm hunt CONFIG.toml                makes the forecast first, with all that a hunt needs
The same command again goes on where it stopped.

This is not --storm-nests (gpuwm go): those are 1 km nests that are born DURING a run on the storms it has then.  hunt
works on a forecast that is FINISHED, so it knows which storm will be the best one and starts before it does.

The model makes tornado-like vortices.  It does not forecast that a tornado happens, and two runs of one storm have
different vortices."""


def register_cli(subparsers) -> None:
    parser = subparsers.add_parser("hunt", help=HELP, description=DESCRIPTION,
                                   formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("forecast", metavar="FORECAST",
                        help="the folder of a finished forecast of gpuwm go or gpuwm run, or a CONFIG.toml to run first")
    parser.add_argument("--list", action="store_true", dest="list_storms",
                        help="show the storms found and what the ones it would run take; run nothing (needs no card)")
    parser.add_argument("--storms", type=int, default=None, metavar="N", help="hunt the N best storms, one after another (default 1)")
    parser.add_argument("--storm", action="append", default=None, metavar="S2", help="hunt this one from the list; repeat for more")
    parser.add_argument("--at", action="append", default=None, metavar="LAT,LON@TIME",
                        help="hunt the storm at this place and time (UTC, e.g. 35.2,-97.4@2024-05-06T23:30; south of the equator "
                             "--at=-33.9,151.2@TIME); repeat for more")
    parser.add_argument("--dx", type=float, default=None, metavar="METRES",
                        help="spacing of the fine nest (default: about 100 m, coarser when the card asks for it)")
    parser.add_argument("--minutes", type=float, default=None, metavar="N",
                        help="only the N minutes with the most rotation near the ground (default: as long as the storm lives)")
    parser.add_argument("--outdir", default=None, metavar="DIR", help="where everything goes (default: hunt-NAME beside the forecast)")
    parser.add_argument("--no-maps", action="store_true", help="draw no maps")
    files = parser.add_mutually_exclusive_group()
    files.add_argument("--keep-files", action="store_true", help="keep the nests' output files even when the disk gets tight")
    files.add_argument("--delete-files", action="store_true", help="delete a nest's output files once its maps are drawn")
    parser.set_defaults(func=main)


NO_CARD = "This machine has no NVIDIA card that gpuwm can use (gpuwm doctor says why); --list works without one."


# --- what is said -------------------------------------------------------------------------------------------------------

class Log:
    """One line per event, on the screen and in hunt.log."""

    def __init__(self, folder: Path | None = None):
        self.path, self.early, self.lock = None, [], threading.Lock()
        if folder:
            self.into(folder)

    def into(self, folder: Path):
        self.path = Path(folder) / "hunt.log"
        with self.path.open("a", encoding="utf-8") as out:
            out.writelines(self.early)
        self.early = []

    def __call__(self, line: str, *, file=None):
        with self.lock:
            try:
                if file is None and sys.stderr.isatty():
                    sys.stderr.write("\r" + " " * 100 + "\r")
                print(line, file=file or sys.stderr, flush=True)
            except OSError:         # the terminal is closed; hunt.log has it
                pass
            kept = "".join(f"{datetime.now():%Y-%m-%d %H:%M:%S} {part}\n" for part in line.splitlines())
            if self.path is None:
                self.early.append(kept)
            else:
                with self.path.open("a", encoding="utf-8") as out:
                    out.write(kept)


def place_and_time(text: str) -> dict:
    """``LAT,LON@TIME``."""
    from gpuwm.hunt_plan import HuntStop, stamp

    found = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*@\s*(\S+?)Z?\s*", text)
    time = None
    for form in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M", "%Y-%m-%d_%H:%M:%S", "%Y-%m-%d_%H:%M", "%Y-%m-%dT%H"):
        try:
            time = time or (datetime.strptime(found[3], form) if found else None)
        except ValueError:
            continue
    if time is None or abs(float(found[1])) > 90 or abs(float(found[2])) > 180:
        raise HuntStop(f"--at {text} is not LAT,LON@TIME: --at 35.2,-97.4@2024-05-06T23:30 (UTC)")
    return {"time": stamp(time), "lat": float(found[1]), "lon": float(found[2])}


class Lock:
    """One hunt in a folder; it goes with the process that holds it."""

    def __init__(self, folder: Path):
        from gpuwm.hunt_plan import HuntStop
        from gpuwm.output_claim import _lock

        self.stream = (folder / "hunt.lock").open("a+b")
        if not _lock(self.stream, exclusive=True):
            self.stream.seek(1)             # under Windows nobody else reads the first byte of a file that is held
            holder = self.stream.read().decode("ascii", "replace").strip()
            self.stream.close()
            raise HuntStop(f"A hunt runs in {folder} already (pid {holder}).")
        self.stream.truncate(0)
        self.stream.write(f" {os.getpid()}".encode())
        self.stream.flush()

    def leave(self):
        self.stream.close()


# --- the storms ---------------------------------------------------------------------------------------------------------

def files_mark(files) -> str:
    """Names, sizes and times of the forecast's files: with others the storms are looked for again."""
    text = "\n".join(f"{path.name} {(seen := path.stat()).st_size} {seen.st_mtime_ns}" for path in files)
    return hashlib.sha256(text.encode()).hexdigest()


def storms_of(folder: Path, forecast, at: list, say) -> dict:
    """The finder's answer, kept until the forecast's files change, so that S2 stays S2."""
    from gpuwm import hunt_plan, hunt_storms

    mark, kept = files_mark(forecast.files), hunt_plan.read_json(folder / "storms.json")
    if kept and kept.get("files_mark") != mark and any(folder.glob("*/outer")):
        raise hunt_plan.HuntStop(f"The forecast's files have changed since the hunt in {folder} began. --outdir another folder for the new ones.")
    before = list(kept.get("asked_at", ())) if kept and kept.get("files_mark") == mark else []
    if kept and kept.get("files_mark") == mark and all(row in before for row in at):
        return kept
    say(f"Looking for rotating storms in {len(forecast.files)} files...")
    every = before + [row for row in at if row not in before]       # P1 stays P1
    found = hunt_storms.find(forecast.files, forecast.domain, every, folder / "storms.json", edge_km=round(hunt_plan.edge_km(forecast.dx_m), 1))
    found.update(files_mark=mark, asked_at=every)
    hunt_plan.write_json(folder / "storms.json", found)
    return found


def nothing_found(storms: dict) -> str:
    listed = storms["storms"]
    least = (storms.get("settings") or {}).get("min_uh", 75)
    if not listed:
        most = storms.get("strongest_uh_2_5km_m2s2")
        there = f": the strongest has {most:.0f} m2/s2 (2-5 km up), at least {least:g} are needed" if most else f" (at least {least:g} m2/s2, 2-5 km up)"
        return (f"No storm in this forecast rotates enough for a nest{there}. "
                "--at LAT,LON@TIME hunts a place of your own.")
    return (f"No storm in this forecast gets a nest. The best one is {listed[0]['id']}: {listed[0].get('fit')}. "
            "--at LAT,LON@TIME hunts a place of your own.")


# --- the command --------------------------------------------------------------------------------------------------------

def main(args) -> int:
    from gpuwm import hunt_storms
    from gpuwm.hunt_plan import HuntStop
    from gpuwm.hunt_run import Stopped

    log, handlers = Log(), {}

    def ends(number, frame):
        hunt_storms.stop()
        raise Stopped

    if threading.current_thread() is threading.main_thread():
        for number in (signal.SIGTERM, signal.SIGINT, getattr(signal, "SIGHUP", signal.SIGTERM)):   # SIGHUP: the terminal is closed
            if number not in handlers and signal.getsignal(number) is not signal.SIG_IGN:
                handlers[number] = signal.signal(number, ends)
    try:
        return _hunt(args, log)
    except HuntStop as error:
        log(f"gpuwm hunt: {error}")
        return error.code
    except Stopped:
        log("gpuwm hunt: stopped; nothing is lost. The same command again goes on where it was.")
        return 130
    finally:
        for number, handler in handlers.items():
            signal.signal(number, handler)


def _choice(args) -> dict:
    from gpuwm.hunt_plan import HuntStop

    if args.storms is not None and args.storms < 1:
        raise HuntStop("--storms N is 1 or more")
    if args.minutes is not None and args.minutes < 5:
        raise HuntStop("--minutes N is 5 or more")
    if args.dx is not None and not math.isfinite(args.dx) or args.minutes is not None and not math.isfinite(args.minutes):
        raise HuntStop("--dx and --minutes take a number")
    if args.dx is not None and args.dx < 50:
        raise HuntStop(f"--dx {args.dx:g}: a nest of less than 50 m that holds the storm (45 km) has more than 50 million cells and takes days. "
                       "--dx takes 50 to 260 metres.")
    if args.dx is not None and args.dx > 260:
        raise HuntStop(f"--dx {args.dx:g}: a nest coarser than 260 m does not make the vortices a hunt is for (gpuwm downscale runs one). "
                       "--dx takes 50 to 260 metres.")
    return {"storms": args.storms, "storm": list(args.storm or ()), "at": [place_and_time(text) for text in args.at or ()], "dx_m": args.dx,
            "minutes": args.minutes, "no_maps": bool(args.no_maps)}


def _folder(args, forecast: Path) -> Path:
    from gpuwm.hunt_plan import is_hunt

    if args.outdir:
        return Path(args.outdir).expanduser().resolve()
    if is_hunt(forecast):       # its own folder: the hunt goes on there
        return forecast
    return forecast.parent / f"hunt-{forecast.stem if forecast.is_file() else forecast.name}"


def _command(args, minutes=None) -> str:
    """The same command without --list, to run what was listed."""
    import shlex

    words = ["gpuwm", "hunt", args.forecast]
    words += [part for name in args.storm or () for part in ("--storm", name)] + [f"--at={text}" for text in args.at or ()]
    for option, value in (("--storms", args.storms), ("--dx", args.dx), ("--minutes", minutes or args.minutes), ("--outdir", args.outdir)):
        words += [option, f"{value:g}" if isinstance(value, float) else str(value)] if value is not None else []
    words += [option for option, on in (("--no-maps", args.no_maps), ("--keep-files", args.keep_files), ("--delete-files", args.delete_files)) if on]
    return shlex.join(words)


def _hunt(args, log: Log) -> int:
    from gpuwm import hunt_forecast, hunt_maps, hunt_plan, hunt_run, hunt_storms
    from gpuwm.explain import explain_enabled
    from gpuwm.hunt_plan import HuntStop, gigabytes, span

    choice = _choice(args)
    given = Path(args.forecast).expanduser().resolve()
    folder = _folder(args, given)
    if given.is_file() and given.suffix.lower() != ".toml":
        raise HuntStop(f"{given.name} is neither a forecast folder nor a CONFIG.toml.")
    if not given.exists():
        raise HuntStop(f"{given} is not there. Give the run-... folder that gpuwm go made, or a CONFIG.toml.")
    listing = bool(args.list_storms)
    if given.is_dir():
        forecast = hunt_plan.read_forecast(given)       # before a folder is made: it may not be a forecast
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except (FileExistsError, NotADirectoryError):
        raise HuntStop(f"{folder} is a file; --outdir takes a folder for the results.") from None
    lock = Lock(folder)
    try:
        log.into(folder)
        if not listing:
            hunt_run.end_leftover(folder, log)
            log(f"Everything goes to {folder}; its page is {folder / 'index.html'}")
        if given.is_file():
            if not listing and hunt_plan.card_now() is None:
                raise HuntStop(NO_CARD)
            forecast = hunt_forecast.made(given, folder, log, only_look=listing)
        forecast = hunt_forecast.complete(forecast, folder, log, only_look=listing)
        for note in forecast.notes:
            log(note)
        storms = storms_of(folder, forecast, choice["at"], log)
        if not any(not storm.get("fit") for storm in storms["storms"]) and not choice["storm"]:
            if listing:
                log(hunt_storms.say_list(storms, None), file=sys.stdout)
            raise HuntStop(nothing_found(storms), 3)
        taken = [storm["id"] for storm in hunt_plan.choose(storms, choice)[0]]
        if forecast.lacks:          # --list: the storms are known, what they cost is not
            log(hunt_storms.say_list(storms, None), file=sys.stdout)
            log(f"\n{forecast.lacks}", file=sys.stdout)
            return 0
        for storm in storms["storms"]:
            if storm["id"] in taken and storm.get("by_hand") and not listing:
                log(nobody_there(storm, storms))
        card = hunt_plan.card_now()
        if card is None:
            if not listing:
                raise HuntStop(NO_CARD)
            card = hunt_plan.assumed_card()
        known = _known_plan(folder, forecast, choice, storms, taken)
        plan, later = None, None
        try:
            plan = hunt_plan.make(storms, choice, forecast, card=card, folder=folder / "log" / "asked", known=known)
        except HuntStop as error:
            if not listing:
                raise
            later = error
        if isinstance(later, hunt_plan.CardTooSmall) and card["free_gib"] < card["total_gib"] - 1:
            # Something else holds the card now: what the hunt takes once that has ended
            try:
                plan = hunt_plan.make(storms, choice, forecast, card={**card, "free_gib": card["total_gib"], "assumed": True},
                                      folder=folder / "log" / "asked-all", known=known)
                plan["card"]["assumed"] = False
            except HuntStop as error:
                later = error
        if plan is None:
            log(hunt_storms.say_list(storms, None), file=sys.stdout)
            raise later
        hunt = hunt_run.Hunt(folder, forecast, plan, storms, say=log, maps=not args.no_maps, keep=args.keep_files, delete=args.delete_files)
        if listing:                 # never plan.json: that is the plan of the nests that were begun
            hunt_plan.write_json(folder / "log" / "listed.json", plan)
        hunt.earlier = [nest for nest in (known or {}).get("nests", ()) if nest["storm"] not in taken]
        if listing:
            plan["disk_free_bytes"] = shutil.disk_usage(folder).free
            for nest in plan["nests"]:
                nest["is"] = "done" if hunt_run.finished(hunt, nest["storm"]) else "begun" if hunt_run.left_s(hunt, nest) is not None else "new"
            log(hunt_storms.say_list(storms, plan), file=sys.stdout)
            log(f"Run it:  {_command(args)}", file=sys.stdout)
            if later is not None:
                log(f"Not now: {later} The numbers above are for the whole card.", file=sys.stdout)
            return 0
        hunt.save()
        hunt.save_plan()
        _room(hunt, plan, args)
        for nest in plan["nests"]:
            if hunt_run.finished(hunt, nest["storm"]):
                continue
            if hunt.of(nest["storm"])["step"] == "done":
                log(f"{nest['storm']} was hunted without maps; they are drawn now")
                continue
            left = hunt_run.left_s(hunt, nest)
            if left is not None:
                log(f"{nest['storm']} goes on where it stopped" + (f", about {span(left)} for its nests" if left else ""))
                continue
            log(f"{nest['storm']}: {nest['why_grid']}; {len(nest['stages'])} nests, about {span(nest['seconds'])} and "
                f"{gigabytes(nest['disk_bytes'])}. It ends {nest['ends']}")
            if nest.get("near_edge"):
                log(nest["near_edge"])
            if nest.get("still_strong_at_end"):
                log(f"{nest['storm']} is still strong when the forecast ends; a longer forecast follows it longer (hours in its CONFIG.toml).")
            if explain_enabled(args):
                for row in nest.get("asked_the_engine", ()):
                    log(f"  {row['dx_m']:g} m, {row['box_km']:g} km: {row['goes']}" + (f", {row['needs_gib']} GB" if row["needs_gib"] else ""))
        if explain_enabled(args):
            for row in plan["not_run"][:20]:
                log(f"  {row['storm']} is not run: {row['why']}")
        worst = 0
        if not args.no_maps:
            hunt_maps.overview(folder)
        for nest in plan["nests"]:
            before = hunt_run.finished(hunt, nest["storm"])
            code = hunt_run.storm(hunt, nest)
            worst = max(worst, code)
            log(f"{nest['storm']} is done{' already' if before else ''}: {folder / nest['storm']}" + (" (some maps are missing: the same command again draws them)" if code else ""))
            if before and choice["minutes"] is None and hunt_run.minutes_of(hunt, nest):
                log(f"That was {hunt_run.minutes_of(hunt, nest):g} min of it. The whole storm: gpuwm hunt {hunt_plan.quote(forecast.files_dir)} --storm {nest['storm']} "
                    f"--outdir {hunt_plan.quote(folder.with_name(folder.name + '-whole'))}")
            _told(folder / nest["storm"] / "storm.txt", log)
        if (folder / "index.html").is_file():
            log(f"{'The page' if args.no_maps else 'The maps'}: open {folder / 'index.html'}")
        return worst
    finally:
        lock.leave()


def _told(path: Path, log):
    """The first lines of a storm's text."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for line in lines[:6]:
        if line and not line.startswith(("Maps: ", "The model makes")):
            log(f"  {line}")


def nobody_there(storm: dict, storms: dict) -> str:
    """A place of --at without a storm: that it is so, and the nearest storm at that time."""
    from gpuwm.hunt_plan import clock, when
    from gpuwm.hunt_run import _km

    peak, near = storm["peak"], []
    here = [peak["time"], peak["lat"], peak["lon"]]
    for other in storms["storms"]:
        rows = [row for row in other.get("path", ()) if other["first"] <= row[0] <= other["last"]] if not other.get("by_hand") else []
        if rows:
            row = min(rows, key=lambda row: abs(when(row[0]) - when(here[0])))
            near.append((math.hypot(*_km(here, row)), other["id"], row[0]))
    line = f"No rotating storm is near the place you gave at {clock(peak['time'])} UTC; the nests of {storm['id']} go there all the same."
    if near:
        far, name, time = min(near)
        line += f" The nearest is {name}, {far:.0f} km away at {clock(time)}: --storm {name}"
    return line


def _known_plan(folder: Path, forecast, choice: dict, storms: dict, taken: list) -> dict | None:
    """The nests begun here before, of this command's storms and of others; one that was begun stays what it is."""
    from gpuwm import hunt_plan
    from gpuwm.hunt_plan import HuntStop

    plan = hunt_plan.read_json(folder / "plan.json")
    if not plan or plan["forecast"]["files_dir"] != str(forecast.files_dir) or plan["forecast"]["domain"] != forecast.domain:
        return None
    listed = {storm["id"] for storm in storms["storms"]}
    kept = []
    for nest in plan["nests"]:
        begun = any((folder / nest["storm"] / stage["stage"]).exists() for stage in nest["stages"])
        if nest["storm"] not in listed or not begun:
            continue
        kept.append(nest)
        asked = nest.get("asked") or plan["asked"]
        for key, words in (("dx_m", "{:.0f} m"), ("minutes", "--minutes {:g}")):
            before, now = asked.get(key), choice[key]
            if now is not None and before != now and nest["storm"] in taken:
                was = words.format(nest["stages"][-1]["dx_m"]) if key == "dx_m" else words.format(before) if before else "all of the storm's life"
                raise HuntStop(f"{nest['storm']} was begun with {was}; --outdir another folder for {words.format(now)}")
    return {**plan, "nests": kept} if kept else None


def _room(hunt, plan: dict, args):
    """Whether the disk holds what is still to come; what is there already counts."""
    from gpuwm import hunt_plan
    from gpuwm.hunt_plan import HuntStop, gigabytes
    from gpuwm.hunt_run import reserve

    free = shutil.disk_usage(hunt.folder).free - reserve(hunt.folder)
    need, largest = 0.0, 0.0
    for nest in plan["nests"]:
        if hunt.of(nest["storm"])["step"] == "done":
            continue
        there = sum(path.stat().st_size for path in (hunt.folder / nest["storm"]).rglob("*") if path.is_file() and not path.is_symlink()
                    and "segments" not in path.parts)
        need += max(0.0, nest["disk_bytes"] - there)
        largest = max(largest, nest["disk_bytes"] - there)
    if (need if args.keep_files else largest) <= free:
        return
    nest = max((nest for nest in plan["nests"] if hunt.of(nest["storm"])["step"] != "done"), key=lambda nest: nest["disk_bytes"])
    out = ""
    for minutes in (120, 90, 60, 45, 30, 20, 10):
        if args.minutes and minutes >= args.minutes or any((hunt.dir(nest["storm"]) / stage["stage"]).exists() for stage in nest["stages"]):
            continue
        try:
            less = hunt_plan.shorter(nest, hunt.storm(nest["storm"]), hunt.forecast, minutes, hunt.maps)["disk_bytes"]
        except HuntStop:
            continue
        if less <= free and less < nest["disk_bytes"]:
            out = f" or: {_command(args, minutes=minutes)} ({gigabytes(less)}),"
            break
    kept = " (--keep-files keeps those of every storm)" if args.keep_files and len(plan["nests"]) > 1 else ""
    needs = need if args.keep_files else largest
    raise HuntStop(f"{nest['storm']} needs {gigabytes(needs)}{kept} and {gigabytes(max(0, free))} are free on this disk. Free "
                   f"{gigabytes(needs - free)},{out} or --outdir on another disk.")

"""Starts, watches, corrects, ends and carries on the ``gpuwm downscale`` runs of a hunt.

One storm is a chain of steps, each done when its files say so:

    (wide)  outer  again  fine  sum  maps

The outer nest follows the storm of the forecast.  ``again`` looks for the rotation in the outer nest's files, and the
fine nest follows that.  While a nest runs, its own files are looked at (every two model minutes) and its path is
corrected before each move, because in the finer nest the storm goes its own way.  The engine reads the path again as a
move begins (``--follow-path-again``), so none of this takes time of the run.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

from gpuwm import hunt_maps, hunt_plan, hunt_storms, proc_identity
from gpuwm.hunt_plan import HuntStop, clock, frame_time, gigabytes, moved, read_json, span, stamp, when, write_json, write_text

STATE_SCHEMA = "gpuwm.hunt-state.v1"
LOOK_EVERY_S = 120              # of the model's time
DEAD_MINUTES = 45
NOT_WORTH_KM = 0.5              # a correction this small is left
AT_ONCE_KM = {"wide": 3.0, "outer": 3.0, "fine": 1.5}  # one this large is for the next move, a smaller one for the move after it: the
                                # engine has made the next place ready while the nest runs, and would throw that away
TAKEN_UP = 2                     # a run that stops is taken up again so often before the hunt gives up
TRIES = 4                       # boxes tried when the card's memory runs out
DISK_FREE = 10e9, 0.05          # always free: so many bytes or this part of the disk, whichever is less
DISK_EVERY_S = 5.0
END_WAIT_S = 180                # the engine gets so long to finish the file it writes

NOTE = ("The model makes tornado-like vortices. This is not a forecast that a tornado happens, and another run of this storm "
        "has other vortices.")

SEGMENT = re.compile(r"gpuwm downscale --follow: segment (\d+) of (\d+)")
TOO_LARGE = re.compile(r"OutOfMemoryError|out of memory|The way out is a smaller child|does not fit|MemoryAdmission", re.I)
DISK_FULL = re.compile(r"No space left on device|is counted as free|disk is full", re.I)
NO_GROUND = re.compile(r"--parent-terrain")
BAD_CHECKPOINT = re.compile(r"gpuwmrst|checkpoint|BadZipFile|zip file|--parent-restart|--carry-on", re.I)


class Stopped(BaseException):
    """Ctrl-C or SIGTERM: everything started here ends in order."""


class DiskFull(HuntStop):
    pass


def reserve(folder: Path) -> float:
    return min(DISK_FREE[0], DISK_FREE[1] * shutil.disk_usage(folder).total)


# --- the engine's process ----------------------------------------------------------------------------------------------

class Engine:
    """One ``gpuwm downscale`` run: its output goes into a log, which is read as it grows."""

    def __init__(self, command, cwd: Path, log: Path):
        log.parent.mkdir(parents=True, exist_ok=True)
        self.log, self.rest = log, b""
        with log.open("ab") as out:
            self.began_at = out.tell()
            self.process = subprocess.Popen(list(map(str, command)), cwd=cwd, stdin=subprocess.DEVNULL, stdout=out,
                                            stderr=subprocess.STDOUT, start_new_session=True, env=hunt_plan.environment())
        self.reader = log.open("rb")
        self.reader.seek(self.began_at)
        self.record = log.parent / "running.json"       # for a hunt that is killed: see end_leftover
        write_json(self.record, proc_identity.identify(self.process.pid))

    def lines(self) -> list[str]:
        whole, _, self.rest = (self.rest + self.reader.read()).rpartition(b"\n")
        return whole.decode("utf-8", "replace").splitlines() if whole else []

    def running(self) -> bool:
        return self.process.poll() is None

    def end(self) -> int:
        """Ends it as ``kill`` does: SIGTERM, because one started in the background ignores SIGINT.  It finishes the file
        it writes."""
        if self.running():
            self.process.terminate()
            try:
                self.process.wait(END_WAIT_S)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        return self.process.returncode

    def text(self) -> str:
        with self.log.open("rb") as log:
            log.seek(self.began_at)
            return log.read().decode("utf-8", "replace")

    def close(self):
        self.reader.close()
        if not self.running():
            self.record.unlink(missing_ok=True)


def end_leftover(folder: Path, say):
    """A hunt that was killed (kill -9, the machine out of memory) could not end its engine run: this does, before another
    writes to the same files."""
    record = folder / "log" / "running.json"
    known = read_json(record)
    if known and proc_identity.alive(known):
        say("The last hunt here was killed and its run went on; that one is ended first.")
        until = time.monotonic() + END_WAIT_S
        proc_identity.signal_process(known, signal.SIGTERM)
        while proc_identity.alive(known):
            if time.monotonic() > until:
                proc_identity.signal_process(known, getattr(signal, "SIGKILL", signal.SIGTERM), tree=True)
                until += 30
            time.sleep(0.2)
    record.unlink(missing_ok=True)


# --- a hunt ------------------------------------------------------------------------------------------------------------

class Hunt:
    """The folder, the plan and how far it is; what all steps share."""

    def __init__(self, folder: Path, forecast, plan: dict, storms: dict, *, say, maps=True, keep=False, delete=False):
        self.folder, self.forecast, self.plan, self.storms, self.say = Path(folder), forecast, plan, storms, say
        self.maps, self.keep, self.delete = maps, keep, delete
        self.state = read_json(self.folder / "state.json") or {"schema": STATE_SCHEMA, "storms": {}}
        self.state["pid"] = os.getpid()
        self.name = (storms.get("forecast") or {}).get("name") or self.folder.name.removeprefix("hunt-")
        self.earlier: list = []     # nests that other commands have begun here: their plan stays

    def save(self):
        write_json(self.folder / "state.json", self.state)

    def save_plan(self):
        write_json(self.folder / "plan.json", {**self.plan, "nests": self.plan["nests"] + self.earlier})

    def storm(self, name: str) -> dict:
        return next(storm for storm in self.storms["storms"] if storm["id"] == name)

    def of(self, name: str) -> dict:
        return self.state["storms"].setdefault(name, {"step": "plan", "tries": 0, "stages": {}, "maps": {}})

    def dir(self, name: str) -> Path:
        return self.folder / name

    def step(self, name: str, step: str):
        self.of(name)["step"] = step
        self.save()


def frames_of(folder: Path) -> list[Path]:
    return sorted((path for path in Path(folder).glob("wrfout_d*") if frame_time(path)), key=frame_time)


def ended_as(out: Path) -> dict | None:
    """How a nest ended, or None while it has not: whole, or before its time because its storm was over."""
    if (read_json(out / "report.json") or {}).get("result") == "PASS":
        return {"over": None}
    return read_json(out / "storm-over.json")


def finished_until(out: Path) -> datetime | None:
    """The end of the last finished segment the engine can go on from."""
    rows = [row for row in (read_json(out / "moving-child.json") or {}).get("segments", ()) if row.get("result") == "PASS"]
    while rows and not list((out / "segments" / f"s{rows[-1]['index']:02d}").glob("gpuwmrst_d*.npz")):
        rows.pop()
    return when(rows[-1]["end"]) if rows else None


# --- where the box goes ------------------------------------------------------------------------------------------------

class Track:
    """The path of one nest: the storm's, the box's offset from it, and what its own files say while it runs."""

    def __init__(self, hunt: Hunt, name: str, stage: dict, path: list, not_before: datetime, sign: int, shift: dict | None = None,
                 there_from: datetime | None = None):
        # shift: how far the low-level rotation is from the updraft the path follows; there_from: before that time the storm
        # is not there yet, and an updraft that the look finds is another one
        self.there_from = there_from
        self.off = {key: stage["offset"][key] + (shift or {}).get(key, 0.0) for key in ("east_km", "north_km")}
        self.folder, self.stage, self.kind = hunt.dir(name), stage, stage["stage"]
        self.start, self.end = when(stage["start"]), when(stage["end"])
        self.path, self.not_before, self.sign = path, not_before, sign
        self.csv, self.kept = self.folder / f"path-{self.kind}.csv", self.folder / f"track-{self.kind}.json"
        self.looks_file = self.folder / f"looks-{self.kind}.jsonl"
        self.rows, self.goes, self.looks, self.over, self.last_alive = self._with_offset(path), [], [], None, None
        self.written = {}       # checksum of the file -> its rows
        self.begun = 0          # moves that have begun

    def _with_offset(self, path):
        return [[row[0], *moved(row[1], row[2], self.off["east_km"], self.off["north_km"])] for row in path]

    def begins(self, move: int) -> datetime:
        return self.start + timedelta(seconds=move * self.stage["move_s"])

    def go_on(self, until: datetime | None):
        """After a stop: what is known of the finished moves stays, what the broken one said is dropped."""
        known = read_json(self.kept) if until else None
        self.looks = []
        if known:
            self.rows, self.goes = known["rows"], [row for row in known["goes"] if when(row[0]) < until]
            for line in (self.looks_file.read_text("utf-8").splitlines() if self.looks_file.is_file() else ()):
                try:
                    look = json.loads(line)
                except ValueError:      # the machine went off while it was written
                    break
                if when(look["time"]) <= until:
                    self.looks.append(look)
            self.begun = len(self.goes)
        write_text(self.looks_file, "".join(json.dumps(look) + "\n" for look in self.looks))
        self.write()

    def write(self):
        text = "valid_time,lat,lon\n" + "".join(f"{row[0][:-1].replace('T', '_')},{row[1]},{row[2]}\n" for row in self.rows)
        self.written[zlib.crc32(text.encode())] = self.rows
        write_text(self.csv, text)
        write_json(self.kept, {"rows": self.rows, "goes": self.goes, "off": self.off})

    def move_began(self, move: int, checksum):
        """The engine has placed move ``move`` (from 1) by the file with this checksum."""
        rows, began, ends = self.written.get(checksum, self.rows), stamp(self.begins(move - 1)), stamp(self.begins(move))
        self.rows = [row for row in rows if row[0] <= ends] + [row for row in self.rows if row[0] > ends]
        self.goes = self.goes[:move - 1] + [[began, *self._goes(began, ends)]]
        self.begun = move
        write_json(self.kept, {"rows": self.rows, "goes": self.goes, "off": self.off})

    def request(self, files: list[Path]) -> dict:
        next_move = self.begins(self.begun)
        goes = self.goes[-1][1:] if self.goes else (0.0, 0.0)
        return {"do": "look", "files": [str(path) for path in files], "known": self.looks, "path": self.path, "sign": self.sign,
                "stage": self.kind, "begins": stamp(self.start), "not_before": stamp(self.not_before), "dead_minutes": DEAD_MINUTES,
                "next_move": stamp(next_move) if self.begun and next_move < self.end else None, "move_s": self.stage["move_s"],
                "half_box_km": self.stage["nx"] * self.stage["dx_m"] / 2000, "box_offset": self.off,
                "goes": {"east_km": goes[0], "north_km": goes[1]}}

    def answered(self, request: dict, answer: dict):
        looks = [look for look in answer.get("looks") or () if look]
        self.looks += looks
        with self.looks_file.open("a", encoding="utf-8", newline="\n") as out:
            out.writelines(json.dumps(look) + "\n" for look in looks)
        self.over, self.last_alive = answer.get("over"), answer.get("last_alive")
        # A move that began meanwhile has read the file: what this says is for a move that is no longer the next
        if request["next_move"] is None or request["next_move"] != stamp(self.begins(self.begun)) or not answer.get("path"):
            return
        if self.there_from and when(request["next_move"]) < self.there_from:
            return
        new, begins = self._with_offset(answer["path"]), request["next_move"]
        after, end = (stamp(when(begins) + timedelta(seconds=n * self.stage["move_s"])) for n in (1, 2))
        if self._apart(new, begins, after) < AT_ONCE_KM[self.kind]:
            begins, after = after, end
        if self._apart(new, begins, after) >= NOT_WORTH_KM:
            self.rows = [row for row in self.rows if row[0] <= begins] + [row for row in new if row[0] > begins]
            self.write()

    def _apart(self, rows, begins: str, ends: str) -> float:
        """How far (km) a move would go another way with these rows."""
        now = {row[0]: row for row in self.rows}
        return max((math.hypot(*_km(now[row[0]], row)) for row in rows if begins < row[0] <= ends and row[0] in now), default=0.0)

    def _goes(self, begins: str, ends: str) -> tuple[float, float]:
        """How far (km east, km north) a move goes beside the storm's path."""
        there = {row[0]: row for row in self._with_offset(self.path)}
        times = [row for row in self.rows if begins < row[0] < ends and row[0] in there]
        return tuple(round(far, 2) + 0.0 for far in _km(there[times[len(times) // 2][0]], times[len(times) // 2])) if times else (0.0, 0.0)


def _km(one, other) -> tuple[float, float]:
    """From one row of a path to another: km east, km north."""
    return (((other[2] - one[2] + 180) % 360 - 180) * hunt_plan.KM_PER_DEGREE * math.cos(math.radians(one[1])), (other[1] - one[1]) * hunt_plan.KM_PER_DEGREE)


# --- one nest ----------------------------------------------------------------------------------------------------------

class Progress:
    """What the engine's lines say."""

    def __init__(self, stage: dict, move: int = 0):
        self.stage, self.move, self.moves, self.seconds, self.files, self.new = stage, move, stage["segments"], float(move * stage["move_s"]), 0, []
        self.before = move * stage["move_s"]    # done before a stop
        self.said = self.before or -1.0
        self.first = None       # when the first step was told, and how far it was

    def left(self) -> float:
        """Seconds to the end: at the speed since the first step, before that at the planned one."""
        whole = self.moves * self.stage["move_s"]
        rate = self.stage["seconds"] / whole
        if self.first and self.seconds - self.first[1] >= 300:
            rate = (time.monotonic() - self.first[0]) / (self.seconds - self.first[1])
        return max(0.0, whole - self.seconds) * rate

    def read(self, line: str, track: Track):
        found = SEGMENT.match(line)
        if found:
            self.move, self.moves = max(self.move, int(found[1])), int(found[2])
            return
        if not line.startswith("{"):
            return
        try:
            event = json.loads(line)
        except ValueError:
            return
        kind = event.get("event")
        if kind == "path_read":
            self.move = max(self.move, int(event["segment"]))
            track.move_began(int(event["segment"]), event.get("path_crc32"))
        elif kind == "output_committed" and event.get("path"):
            self.files += 1
            self.new.append(event["path"])
        elif kind == "model_progress":
            here = float(event.get("nest_seconds") or (self.move - 1) * self.stage["move_s"] + float(event.get("model_seconds") or 0))
            self.seconds = max(self.seconds, here)
            self.first = self.first or (time.monotonic(), here)


def command_of(hunt: Hunt, name: str, stage: dict, files, restart, track: Track, *, carry_on: bool, parent_terrain: bool) -> list[str]:
    folder = hunt.dir(name)
    options = hunt_plan.nest_options(stage["stage"])
    if parent_terrain:      # on its parent's ground a nest has its parent's pressure; some engines refuse to be told so
        options.remove("--parent-pressure")
    return [*hunt_plan.engine(), "downscale", *(os.path.relpath(path, folder) if folder in Path(path).parents else str(path) for path in files),
            "--parent-domain", str(stage["domain"] - 1 if stage["parent"] != "forecast" else hunt.forecast.domain),
            "--parent-restart", str(restart), "--follow", "target", "--follow-target", "path", "--follow-path", track.csv.name,
            "--follow-path-again", "--follow-every", str(stage["move_s"]), "--ratio", str(stage["ratio"]),
            "--child-size", f"{stage['nx']},{stage['ny']}", *options, "--auto-vram",
            "--output-interval-seconds", str(stage["output_s"]), "--out", stage["stage"],
            *(["--parent-terrain"] if parent_terrain else []), *(["--carry-on"] if carry_on else [])]


def drop_old_pieces(out: Path, running: int):
    """What the finished pieces before the last two leave behind: their checkpoints and their cuts of the parent."""
    for folder in (out / "segments").glob("s*"):
        found = re.fullmatch(r"s(\d+)(-parent)?", folder.name)
        if found and int(found[1]) <= running - 3:
            if found[2]:
                shutil.rmtree(folder, ignore_errors=True)
            else:
                for path in folder.glob("gpuwmrst_*.npz"):
                    path.unlink(missing_ok=True)


def newest_checkpoint(out: Path) -> Path | None:
    """Of the last finished piece."""
    found = sorted(out.glob("segments/s*/gpuwmrst_d*.npz"), key=lambda path: (len(path.parent.name), path.parent.name))
    until = finished_until(out)
    whole = [path for path in found if until is None or (time := checkpoint_time(path)) is None or time <= until]
    return (whole or found or [None])[-1]


def checkpoint_time(path: Path) -> datetime | None:
    found = re.search(r"_(\d{4}-\d\d-\d\d)_(\d\d)_(\d\d)_(\d\d)", path.name)
    return datetime.strptime("{} {}:{}:{}".format(*found.groups()), "%Y-%m-%d %H:%M:%S") if found else None


def follow(hunt: Hunt, name: str, stage: dict, files: list[Path], restart: Path, track: Track, drawer=None) -> None:
    """One nest from its start, or from its last finished move, to its end.  Raises HuntStop, DiskFull or Stopped."""
    kind, folder = stage["stage"], hunt.dir(name)
    out, log = folder / kind, hunt.folder / "log" / f"{name}-{kind}.log"
    mine = hunt.of(name)["stages"].setdefault(kind, {})
    words = f"{kind} nest"
    parent_terrain = bool(mine.get("parent_terrain"))
    while True:
        until = finished_until(out) if out.exists() else None
        if until is None and out.exists():
            shutil.rmtree(out)
        track.go_on(until)
        done_moves = len(track.goes) if until else 0
        mine.update(began=mine.get("began") or stamp(datetime.utcnow()), until=stage["end"], over=None, dx_m=stage["dx_m"],
                    nx=stage["nx"], tiles=stage["tiles"])
        hunt.step(name, kind)
        if until:
            hunt.say(f"{name}: the {words} goes on from {clock(until)} UTC")
        else:
            hunt.say(f"{name}: the {words} runs from {clock(stage['start'])} to {clock(stage['end'])} UTC, {stage['dx_m']:.0f} m, "
                     f"{stage['box_km']:.0f} x {stage['box_km']:.0f} km{', in tiles' if stage['tiles'] else ''} (about {span(stage['seconds'])})")
        progress = Progress(stage, done_moves)
        engine = Engine(command_of(hunt, name, stage, files, restart, track, carry_on=until is not None, parent_terrain=parent_terrain), folder, log)
        try:
            _watch(hunt, name, stage, engine, progress, track, out, drawer)
            code = engine.end() if track.over else engine.process.wait()
        except BaseException:
            engine.end()
            raise
        finally:
            engine.close()
        text = engine.text()
        if track.over:
            write_json(out / "storm-over.json", track.over)
            mine.update(over=track.over, ended=stamp(datetime.utcnow()), until=track.over["at"])
            hunt.say(f"{name}: no rotating updraft since {clock(track.over['since'])} UTC, so the {words} ends at {clock(track.over['at'])}")
            return
        if code == 0 and ended_as(out):
            mine.update(ended=stamp(datetime.utcnow()))
            return
        sentence = hunt_plan.last_sentence(text)
        if DISK_FULL.search(text):
            raise DiskFull(f"The disk is full; {name}'s {words} stopped at {_reached(stage, progress)} UTC and nothing is lost. "
                           "Free some room and give the same command again.")
        if TOO_LARGE.search(text) and not progress.files:
            raise TooLarge(sentence)
        if code in (130, 143, -signal.SIGTERM, -signal.SIGINT):
            raise HuntStop(f"{name}'s {words} was ended from outside at {_reached(stage, progress)} UTC. The same command again goes on there.", 130)
        if not parent_terrain and not progress.files and NO_GROUND.search(text):
            parent_terrain = mine["parent_terrain"] = True
            hunt.say(f"The nests use the forecast's own terrain: the fine terrain could not be fetched ({sentence}).")
            continue
        mine["failed"] = mine.get("failed", 0) + 1
        hunt.save()
        if "--carry-on:" in text and until is not None:
            hunt.say(f"{name}: the model does not go on with the {words}, so it starts again from its beginning ({sentence})")
            shutil.rmtree(out)
            continue
        if until is not None and not progress.files and BAD_CHECKPOINT.search(sentence):
            newest = newest_checkpoint(out)
            hunt.say(f"{name}: the {words}'s checkpoint of {clock(until)} UTC cannot be read ({sentence}); it goes on from the one before")
            for path in newest.parent.glob("gpuwmrst_*") if newest else ():
                path.unlink()
            continue
        if mine["failed"] <= TAKEN_UP and progress.files:
            hunt.say(f"{name}: the {words} stopped at {_reached(stage, progress)} UTC ({sentence}); it goes on from its last finished move")
            continue
        raise HuntStop(f"{name}'s {words} failed at {_reached(stage, progress)} UTC: {sentence} (the whole of it: {log})", 1)


class TooLarge(Exception):
    """The card does not hold the box."""


def _reached(stage, progress) -> str:
    return clock(when(stage["start"]) + timedelta(seconds=max(progress.seconds, progress.before)))


def _watch(hunt, name, stage, engine: Engine, progress: Progress, track: Track, out: Path, drawer):
    """Until the run has ended or the storm is over: reads its lines, looks at its files, corrects its path, keeps the disk."""
    waiting, look, request, disk_at, pruned, in_vain = [], None, None, 0.0, 0, 0
    terminal = sys.stderr.isatty()
    with ThreadPoolExecutor(1, thread_name_prefix="hunt-look") as pool:
        while True:
            alive = engine.running()
            for line in engine.lines():
                progress.read(line, track)
            for text in progress.new:
                path = Path(text)
                time_of = frame_time(path)
                if time_of is None:
                    continue
                if drawer is not None:
                    drawer.landed(out / path.name)
                if (time_of - track.start).total_seconds() % LOOK_EVERY_S == 0 and time_of > track.start:
                    waiting.append(path)
            progress.new = []
            if progress.move != pruned:
                pruned = progress.move
                drop_old_pieces(out, progress.move - 1)
            if look is not None and look.done():
                try:
                    track.answered(request, look.result())
                    in_vain = 0
                except HuntStop as error:       # the nest goes on along the path it has, and the next look takes these files too
                    if not in_vain:
                        hunt.say(f"{name}: the files of the {stage['stage']} nest could not be looked at ({error}); it goes on along its path")
                    in_vain, waiting = in_vain + 1, ([Path(path) for path in request["files"]] if in_vain < 2 else []) + waiting
                look = None
                if track.over:
                    return
            if look is None and waiting:
                files = [path if path.exists() else out / path.name for path in waiting]
                files, waiting = [path for path in files if path.exists()], []
                if files:
                    request = track.request(files)
                    look = pool.submit(hunt_storms.look, request)
            if not alive:
                if look is not None:
                    try:
                        look.result()
                    except HuntStop:
                        pass
                return
            now = time.monotonic()
            if now - disk_at > DISK_EVERY_S:
                disk_at = now
                keep_room(hunt, name, stage, progress, out)
            _tell(hunt, name, stage, progress, terminal)
            time.sleep(0.25)


def in_place(line: str):
    """A line on the terminal that the next one replaces."""
    try:
        sys.stderr.write("\r" + line.ljust(100))
        sys.stderr.flush()
    except OSError:     # the terminal is closed
        pass


def _tell(hunt, name, stage, progress, terminal):
    whole = progress.moves * stage["move_s"]
    if progress.seconds <= progress.said or not whole:
        return
    line = f"{name} {stage['stage']} nest: {_reached(stage, progress)} UTC, {100 * progress.seconds / whole:.0f} %, move {progress.move} of {progress.moves}"
    line += f", about {span(progress.left())} left"
    if terminal:
        progress.said = progress.seconds
        in_place(line)
    elif progress.seconds - max(progress.said, 0.0) >= stage["move_s"]:     # a log gets a line for every move
        progress.said = progress.seconds
        hunt.say(line)


# --- the disk ----------------------------------------------------------------------------------------------------------

def keep_room(hunt: Hunt, name: str, stage: dict, progress, out: Path):
    free, least = shutil.disk_usage(out if out.exists() else hunt.folder).free, reserve(hunt.folder)
    if free >= least:
        return
    if not hunt.keep and let_go(hunt, name, least - free):
        return
    raise DiskFull(f"Stopped at {_reached(stage, progress)} UTC with {gigabytes(free)} left on the disk; nothing is lost. "
                   "Free some room and give the same command again.")


def let_go(hunt: Hunt, busy: str, need: float) -> bool:
    """Output files of finished nests whose maps are drawn, the oldest first."""
    freed = 0.0
    for name, state in hunt.state["storms"].items():
        if name == busy or state.get("step") != "done":
            continue
        for kind in ("wide", "outer", "fine"):
            freed += drop_files(hunt, name, kind)
        if freed >= need:
            return True
    return freed >= need


def drop_files(hunt: Hunt, name: str, kind: str) -> float:
    """Deletes a finished nest's output files and what its pieces left; its records stay."""
    out, freed = hunt.dir(name) / kind, 0.0
    if not out.is_dir() or not ended_as(out):
        return 0.0
    for path in [*out.glob("wrfout_d*"), *out.glob("gpuwmrst_d*")]:
        freed += 0 if path.is_symlink() else path.stat().st_size
        path.unlink()
    shutil.rmtree(out / "segments", ignore_errors=True)
    hunt.of(name)["stages"].setdefault(kind, {})["files"] = "deleted"
    hunt.save()
    return freed


# --- a storm from start to end -----------------------------------------------------------------------------------------

def left_s(hunt: Hunt, nest: dict) -> float | None:
    """Seconds the storm's nests still take, None when none has begun."""
    left, begun = 0.0, False
    for stage in nest["stages"]:
        out = hunt.dir(nest["storm"]) / stage["stage"]
        begun = begun or out.exists()
        if ended_as(out):
            continue
        until = finished_until(out)
        done = (until - when(stage["start"])).total_seconds() / (when(stage["end"]) - when(stage["start"])).total_seconds() if until else 0.0
        left += stage["seconds"] * (1 - min(1.0, max(0.0, done)))
    return left if begun else None


def minutes_of(hunt: Hunt, nest: dict) -> float | None:
    """``--minutes`` of the command that planned this nest."""
    return (nest.get("asked") or hunt.plan["asked"]).get("minutes")


def finished(hunt: Hunt, name: str) -> bool:
    """Whether nothing of a storm is left to do; one that was hunted with --no-maps still has its maps to come."""
    told = read_json(hunt.dir(name) / "storm.json")
    return hunt.of(name)["step"] == "done" and told is not None and bool(told.get("maps") or not hunt.maps)


def drop_all(hunt: Hunt, name: str):
    """``--delete-files``: the output files of a finished storm's nests; its storm.json says so."""
    if any([drop_files(hunt, name, kind) for kind in ("wide", "outer", "fine")]):
        told = read_json(hunt.dir(name) / "storm.json") or {}
        write_json(hunt.dir(name) / "storm.json", {**told, "files": {kind: "deleted" for kind in told.get("files", ())}})


def storm(hunt: Hunt, nest: dict) -> int:
    """All steps of one storm that are not done yet."""
    name = nest["storm"]
    found, state = hunt.storm(name), hunt.of(name)
    if finished(hunt, name):
        if hunt.delete:
            drop_all(hunt, name)
        return 0
    if state["step"] == "done" and hunt.maps and not frames_of(hunt.dir(name) / "fine") and not frames_of(hunt.dir(name) / "outer"):
        raise HuntStop(f"{name} was hunted without maps and its output files are deleted, so there is nothing to draw them from. "
                       f"Delete {hunt.dir(name)} and give the same command again to hunt it anew.")
    hunt.dir(name).mkdir(parents=True, exist_ok=True)
    if hunt.maps:       # the page says that this storm runs now
        hunt_maps.page(hunt.folder)
    drawer = Drawer(hunt, name) if hunt.maps else None
    try:
        code = _steps(hunt, nest, found, state, drawer)
    except BaseException:
        if drawer is not None:
            drawer.leave()
        raise
    return code


def _steps(hunt: Hunt, nest: dict, found: dict, state: dict, drawer) -> int:
    name, folder = nest["storm"], hunt.dir(nest["storm"])
    stages = {stage["stage"]: stage for stage in nest["stages"]}
    strongest = when(found.get("strongest_last") or found["last"])
    parent_files, parent_restart = hunt.forecast.files, hunt.forecast.checkpoint
    for kind in ("wide", "outer"):
        stage = stages.get(kind)
        if stage is None:
            continue
        out = folder / kind
        if not ended_as(out):
            start, end = when(stage["start"]), when(stage["end"])
            files = [path for path in parent_files if start <= frame_time(path) <= end]
            end = min(end, frame_time(files[-1]))
            files = _whole_moves(files, start, end, stage)
            track = Track(hunt, name, stage, found["path"], strongest, int(found.get("sign") or 1), there_from=when(found.get("strong_from") or found["first"]))
            _with_smaller(hunt, nest, stage, lambda stage=stage, files=files, track=track: follow(
                hunt, name, stage, files, parent_restart, track, drawer if kind == "outer" else None))
        parent_files, parent_restart = frames_of(out), newest_checkpoint(out)

    again = read_json(folder / "again.json")
    fine = stages["fine"]
    out = folder / "fine"
    if again is None or not parent_files and not ended_as(out):
        if not parent_files:
            raise HuntStop(f"The outer nest's files of {name} were deleted, and the fine one starts from them. Delete {folder} and give the same "
                           "command again.")
        hunt.step(name, "again")
        again = hunt_storms.again({
            "do": "again", "files": [str(path) for path in parent_files], "path": found["path"], "sign": int(found.get("sign") or 1),
            "storm": name, "strong_from": found.get("strong_from"), "outer_start": stages["outer"]["start"],
            "not_before": (found.get("inside") or [None])[0],
            "dx_m": stages["outer"]["dx_m"], "minutes": minutes_of(hunt, nest)})
        write_json(folder / "again.json", again)
        if again.get("start"):
            hunt.say(f"{name}: in the outer nest the storm rotates until {clock(again['alive_until'])} UTC"
                     f"{'' if again.get('off_km') is None else ', {:.1f} km from its path in the forecast'.format(again['off_km'])}")
    if not again.get("start"):
        hunt.say(f"{name}: in the outer nest nothing rotates any more, so there is no fine nest. Its maps show what happened to the storm.")
    elif not ended_as(out):
        _place_fine(fine, again, parent_files, hunt.forecast)
        hunt.save_plan()
        files = [path for path in parent_files if when(fine["start"]) <= frame_time(path) <= when(fine["end"])]
        track = Track(hunt, name, fine, again["path"], max(strongest, when(again["alive_until"])), int(found.get("sign") or 1), again.get("low_shift"))
        with ThreadPoolExecutor(1, thread_name_prefix="hunt-sum") as beside:    # the outer nest is added up while the card does the fine one
            beside.submit(add_up, folder, "outer", found["path"], found, True)
            _with_smaller(hunt, nest, fine, lambda: follow(hunt, name, fine, files, parent_restart, track, drawer))

    hunt.step(name, "sum")
    for kind in ("outer", "fine"):
        add_up(folder, kind, found["path"] if kind == "outer" else again.get("path"), found)
    missing = 0
    if drawer is not None:
        hunt.step(name, "maps")
        missing = drawer.finish()
    missing += results(hunt, nest, found, again)
    if not missing:     # else the same command draws them
        hunt.step(name, "done")
    if hunt.delete and not missing:
        drop_all(hunt, name)
    return 69 if missing else 0


def add_up(folder: Path, kind: str, path: list, found: dict, behind: bool = False):
    """The numbers of a finished nest and its swaths, once."""
    frames = frames_of(folder / kind)
    if not frames or (folder / f"sum-{kind}.json").is_file():
        return
    write_json(folder / f"sum-{kind}.json", hunt_storms.sum({
        "do": "sum", "files": [str(frame) for frame in frames], "path": path, "sign": int(found.get("sign") or 1), "stage": kind,
        "settle_s": 60, "storm": followed(folder, kind), "swaths": str(folder / f"swaths-{kind}.nc")}, behind=behind))


def followed(folder: Path, kind: str) -> list:
    """Where the storm was while this nest followed it: the nest's own path without the box's offset."""
    track = read_json(folder / f"track-{kind}.json") or {}
    off = track.get("off")
    return [[row[0], *moved(row[1], row[2], -off["east_km"], -off["north_km"])] for row in track.get("rows") or ()] if off else []


def _whole_moves(files, start, end, stage) -> list[Path]:
    """The run ends on a time its parent has a file at."""
    stage["start"], stage["end"] = stamp(max(start, frame_time(files[0]))), stamp(end)
    stage["segments"] = math.ceil((end - when(stage["start"])).total_seconds() / stage["move_s"])
    return files


def _place_fine(fine: dict, again: dict, files: list[Path], forecast):
    """The fine nest begins when the storm rotates strongly in the outer one, and runs to the outer one's end."""
    times = [frame_time(path) for path in files]
    start = max(time for time in times if time <= max(times[0], when(again["start"])))
    end = min(times[-1], when(again.get("end") or fine["end"]) if again.get("end") else times[-1])
    end = max(time for time in times if time <= end)
    fine.update(start=stamp(start), end=stamp(end), segments=math.ceil((end - start).total_seconds() / fine["move_s"]))
    fine["output_s"] = 60 if (end - start).total_seconds() > hunt_plan.SPARSE_AFTER_S else hunt_plan.OUTPUT_S["fine"]
    run = (end - start).total_seconds()
    fine["seconds"] = round(hunt_plan.takes_seconds(fine, forecast, run))


def fits_now(hunt: Hunt, nest: dict, stage: dict):
    """Asks the engine again when less of the card is free than when the plan was made: a box that went in one piece then
    would run in tiles now."""
    card, planned = hunt_plan.card_now(), hunt.plan["card"]
    if stage["tiles"] or card is None or not planned["assumed"] and card["free_gib"] > planned["free_gib"] - 0.3:
        return
    if (hunt.dir(nest["storm"]) / stage["stage"] / "moving-child.json").exists():
        return      # begun with this box
    ratio = 1
    for one in nest["stages"]:
        ratio *= one["ratio"]
        if one is stage:
            break
    asker = hunt_plan.Asker(hunt.forecast, card, hunt.folder / "log" / f"asked-{int(card['free_gib'] * 10)}", hunt.forecast.files)
    while not asker.whole(ratio, stage["nx"], stage["stage"]):
        smaller = next_box(stage)
        if smaller is None:
            who = hunt_plan.holders(card)
            hunt.say(f"{nest['storm']}: only {card['free_gib']:.1f} GB of the card are free{f' ({who})' if who else ''}, so the {stage['stage']} nest "
                     "runs in tiles, which takes longer")
            stage["tiles"] = True
            return
        ratio = ratio // stage["ratio"] * smaller.get("ratio", stage["ratio"])
        stage.update(smaller)
        hunt.say(f"{nest['storm']}: only {card['free_gib']:.1f} GB of the card are free, so the {stage['stage']} nest takes {stage['dx_m']:.0f} m and "
                 f"{stage['box_km']:.0f} km")
    hunt.save_plan()


def _with_smaller(hunt: Hunt, nest: dict, stage: dict, run):
    """Runs a nest; when the card has no room for it after all, the next box in the same order."""
    state = hunt.of(nest["storm"])
    fits_now(hunt, nest, stage)
    while True:
        try:
            return run()
        except TooLarge as error:
            state["tries"] = state.get("tries", 0) + 1
            smaller = next_box(stage)
            if state["tries"] >= TRIES or smaller is None:
                raise HuntStop(f"The card has no room for {nest['storm']}'s {stage['stage']} nest: {error} Stop what else holds its memory and "
                               "give the same command again.") from None
            stage.update(smaller)
            hunt.save()
            hunt.save_plan()
            hunt.say(f"{nest['storm']}: the card's memory ran out; the {stage['stage']} nest takes {stage['dx_m']:.0f} m and {stage['box_km']:.0f} km now")


def next_box(stage: dict) -> dict | None:
    """The same box with the next coarser step, then a smaller one."""
    if stage["stage"] == "fine" and stage["ratio"] > 2:
        ratio, parent_m = stage["ratio"] - 1, stage["dx_m"] * stage["ratio"]
        cells = stage["nx"] // stage["ratio"] * ratio
        return {"ratio": ratio, "dx_m": round(parent_m / ratio, 2), "dt_s": round(parent_m / ratio / 200, 4), "nx": cells, "ny": cells}
    cells = int(stage["nx"] * 0.93) // stage["ratio"] * stage["ratio"]
    least = hunt_plan.FINE_LEAST_KM * 1000 if stage["stage"] == "fine" else 60_000
    if cells * stage["dx_m"] < least - 500:
        return None
    return {"nx": cells, "ny": cells, "box_km": round(cells * stage["dx_m"] / 1000, 1)}


# --- maps and results --------------------------------------------------------------------------------------------------

class Drawer:
    """Draws the maps beside the run, one batch after the other; what is left when the model is done comes then."""

    BATCH = 10

    def __init__(self, hunt: Hunt, name: str):
        self.hunt, self.folder, self.waiting = hunt, hunt.dir(name), {}
        self.pool, self.work, self.ending = ThreadPoolExecutor(1, thread_name_prefix="hunt-maps"), [], False
        self.lock = threading.Lock()

    def landed(self, path: Path):
        kind = path.parent.name
        with self.lock:
            files = self.waiting.setdefault(kind, [])
            files.append(path)
            if len(files) >= self.BATCH:
                self.work.append(self.pool.submit(self._draw, kind, files))
                self.waiting[kind] = []

    def _draw(self, kind, files):
        if self.ending:
            return {"drawn": 0, "missing": len(files)}
        return hunt_maps.draw(self.folder, kind, [path for path in files if path.exists()])

    def finish(self) -> int:
        """Everything that is not there yet; the number of maps that could not be drawn."""
        for work in self.work:
            work.exception()
        missing = 0
        for kind in ("outer", "fine"):
            files = frames_of(self.folder / kind)
            if files:
                missing += int((self.pool.submit(self._draw, kind, files).result() or {}).get("missing") or 0)
        self.pool.shutdown(wait=True)
        return missing

    def leave(self):
        self.ending = True
        self.pool.shutdown(wait=True, cancel_futures=True)


def results(hunt: Hunt, nest: dict, found: dict, again: dict | None) -> int:
    """storm.json from the numbers of both nests; the words, the text and the swaths come from hunt_maps.  How many maps are missing."""
    folder, state = hunt.dir(nest["storm"]), hunt.of(nest["storm"])
    last = nest["stages"][-1] if again and again.get("start") else nest["stages"][-2]
    over = state["stages"].get(last["stage"], {}).get("over")
    if over:
        why = f"no rotating updraft for {DEAD_MINUTES} min"
    elif minutes_of(hunt, nest):
        why = f"the {minutes_of(hunt, nest):g} minutes that were asked for"
    elif last["stage"] == "fine" and state["stages"].get("outer", {}).get("over"):
        why = f"in the outer nest the storm had no rotating updraft for {DEAD_MINUTES} min by then"
    elif when(last["end"]) >= hunt.forecast.last - timedelta(minutes=1):
        why = "the forecast ends there"
    else:
        why = f"{DEAD_MINUTES} min after the storm of the forecast"
    if again and not again.get("start"):
        why = "nothing rotated any more in the outer nest"
    most = found.get("most") or {}
    write_json(folder / "storm.json", {
        "schema": "gpuwm.hunt-storm.v1", "storm": found["id"], "forecast": hunt.name, "score": found.get("score"),
        "turns": found.get("turns"), "sign": found.get("sign"),
        "ended": {"at": over["at"] if over else last["end"], "why": why},
        "forecast_storm": {key: most.get(key) for key in (
            "uh_2_5km_m2s2", "uh_0_3km_m2s2", "updraft_ms", "reflectivity_dbz", "vorticity_ground_per_s")},
        "nests": {kind: {**(read_json(folder / f"sum-{kind}.json") or {}), "grid": next(
            stage for stage in nest["stages"] if stage["stage"] == kind)} for kind in ("outer", "fine") if (folder / f"sum-{kind}.json").is_file()},
        "path": (again or {}).get("path") or found["path"], "maps": "maps" if hunt.maps else None,
        "files": {kind: "deleted" if state["stages"].get(kind, {}).get("files") == "deleted" else "kept" for kind in ("outer", "fine")},
        "note": NOTE})
    return int((hunt_maps.results(folder) or {}).get("missing") or 0)

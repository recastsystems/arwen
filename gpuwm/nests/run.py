# SPDX-License-Identifier: Apache-2.0
"""The nests as processes: one ``gpuwm downscale`` per card, its log, its stop and its carry-on.

A nest is launched exactly as it would be typed by hand. What this module adds is where it runs (its card, and the
processor half that card hangs on) and when: nothing it does reaches the forecast, so a nest's files are word for word
those of the same nest run alone.
"""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from gpuwm import proc_identity
from gpuwm.nests import machine, plan as planning, status as board
from gpuwm.nests.request import Nest
from gpuwm.nests.schedule import Card, Running, next_start, too_wide

#: How long the nests get to end by themselves before they are ended outright.
STOP_SECONDS = 180.0
#: Exit status of a forecast that finished and whose maps could not be drawn (docs/public/CLI-USER-MANUAL.md).
MAPS_MISSING = 69
POLL_SECONDS = 0.5
#: How often waiting nests are looked at again while no nest has ended: a card may be freed by another program.
RETRY_SECONDS = 5.0
STATUS_SECONDS = 3.0


@dataclass
class Live:
    """A nest that is running now."""

    nest: Nest
    row: dict
    cards: tuple[Card, ...]
    locks: contextlib.ExitStack
    link: int = 0
    process: subprocess.Popen | None = None
    identity: dict | None = None
    pids: tuple[int, ...] = ()
    host_used: int = 0
    host_peak: int = 0
    progress: dict = field(default_factory=dict)


def _finished(folder: Path) -> str | None:
    """``PASS``, or what else the child's own report says; ``None`` when it wrote none."""
    try:
        return str(json.loads((folder / "report.json").read_text(encoding="utf-8")).get("result"))
    except (OSError, ValueError, AttributeError):
        return None


def link_state(folder: Path, *, following: bool) -> str:
    """What an earlier call left of one link: ``done``, ``restart``, ``carry-on``, ``again`` or ``new``.

    ``again``: it was stopped before its first checkpoint, so there is nothing to go on from and it starts anew.
    """
    if not folder.is_dir():
        return "new"
    if following:
        record = folder / "moving-child.json"
        try:
            held = json.loads(record.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return "again"
        return "done" if held.get("result") == "PASS" else "carry-on"
    if _finished(folder) == "PASS":
        return "done"
    return "restart" if any(folder.glob("gpuwmrst_d*.npz")) else "again"


def take_away(folder: Path, out: Path) -> None:
    """Remove what a stopped link left, only below this run's own folder and only where a child was run."""
    folder, out = folder.resolve(), out.resolve()
    if out not in folder.parents or folder.is_symlink():
        raise ValueError(f"{folder} is not inside {out}; nothing was removed")
    if any(folder.iterdir()) and not any((folder / name).exists() for name in
                                         ("child.toml", "moving-child.json", "segments", ".gpuwm-output.owner")):
        raise ValueError(f"{folder} holds files no nest of this command wrote; move them away and run it again")
    shutil.rmtree(folder)


def put_aside(folder: Path, word: str) -> Path:
    """Keep what a link left that ended by itself, under a name that says so: its files are what shows why it ended.

    THE BREAKAGE THIS PREVENTS: a nest that failed before its first checkpoint was run again by the next call, and the
    folder of the failed try, its report, events and last history file, was deleted first.
    """
    number = 1
    while (kept := folder.with_name(f"{folder.name}.{word}-{number}")).exists():
        number += 1
    return folder.rename(kept)


class Nests:
    """All nests of one call. ``launch`` and the machine readings can be replaced, which is how it is tested."""

    def __init__(self, out: Path, nests, rows, cards, parent_reader, *, say=print, launch=subprocess.Popen,
                 read_memory=machine.read_memory, host_reserve=None, lock=None, wait_for_parent=False,
                 clock=time.monotonic, sleep=time.sleep):
        self.out, self.cards = Path(out), list(cards)
        self.nests = {nest.name: nest for nest in nests}
        self.rows = {row["name"]: row for row in rows}
        self.jobs = {row["name"]: planning.job_of(row, k) for k, row in enumerate(rows) if "refused" not in row}
        self.parent_reader, self.wait_for_parent = parent_reader, wait_for_parent
        self.say, self.launch, self.read_memory = say, launch, read_memory
        self.host_reserve = machine.host_reserve() if host_reserve is None else host_reserve
        self.lock = _card_lock if lock is None else lock
        self.clock, self.sleep = clock, sleep
        self.live: dict[str, Live] = {}
        self.state = {name: {"state": "refused", "reason": row["refused"]} if "refused" in row else {"state": "waiting"}
                      for name, row in self.rows.items()}
        for name, state in self.state.items():
            if state["state"] == "waiting" and (why := self.too_wide([name])):
                state.update(state="refused", reason=why)
        self.before: dict[str, str] = {}        #: how each nest stood when an earlier call ended
        self.stopping: str | None = None
        self._stopped_at = None
        self._said: dict[str, str] = {}
        self._status_at = None
        self._unwritten: str | None = None
        self._tried_at = None           # None: something changed, so look at once

    # ------------------------------------------------------------------ what a nest is
    def folder(self, name: str, link: int) -> Path:
        return self.out / name / self.rows[name]["links"][link]

    def words(self, name: str, link: int) -> list[str]:
        nest, row = self.nests[name], self.rows[name]
        source = self.parent_reader() if link == 0 else self._own_parent(name, link)
        devices = int(row["devices"] if link == 0 else nest.links[link].devices or 1)
        return planning.link_command(nest, link, parent=source, out=self.folder(name, link), track=self.track(name),
                                     devices=devices)

    def track(self, name: str) -> Path | None:
        return self.out / name / "track.csv" if self.nests[name].track else None

    def _own_parent(self, name: str, link: int):
        parent = planning.read_parent(self.folder(name, link - 1))
        return planning.Parent(parent.folder, parent.domain, parent.frames, planning.newest_checkpoint(parent))

    def first_open_link(self, name: str) -> tuple[int, str]:
        """The first link that is not finished, and how it goes on; past the last one when all are."""
        nest = self.nests[name]
        for link in range(len(nest.links)):
            found = link_state(self.folder(name, link), following=bool(nest.track))
            if found != "done":
                return link, found
        return len(nest.links), "done"

    def too_wide(self, names=None) -> str | None:
        """Why the nests that are not finished can never all run on these cards, in one line."""
        open_ = [name for name in (self.jobs if names is None else names)
                 if self.jobs[name].cards > len(self.cards) and self.first_open_link(name)[1] != "done"]
        return too_wide({name: self.jobs[name].cards for name in open_}, len(self.cards))

    # ------------------------------------------------------------------ starting
    def _not_ready(self, waiting) -> dict:
        """The nests whose parent files are not all there, and what is missing."""
        if not self.wait_for_parent:
            return {}
        parent = self.parent_reader()
        lacks = {job.name: parent.lacks(self.nests[job.name].links[0].start, self.nests[job.name].links[0].end)
                 for job in waiting if self.first_open_link(job.name)[0] == 0}
        return {name: f"for the parent: {why}" for name, why in lacks.items() if why}

    def _give_up(self) -> None:
        """A parent that ended early leaves some nests without files: they fail now instead of waiting for ever."""
        parent = self.parent_reader() if self.wait_for_parent else None
        for name, state in self.state.items():
            if parent is None or state["state"] != "waiting" or self.first_open_link(name)[0] > 0:
                continue
            link = self.nests[name].links[0]
            if (never := parent.never(link.start, link.end)) is not None:
                state.update(state="failed", reason=never, ended_at=board.now())
                self.say(f"{board.clock()} {name} failed: {never}")

    def start_what_fits(self) -> None:
        if self._tried_at is not None and self.clock() - self._tried_at < RETRY_SECONDS:
            return
        self._tried_at = self.clock()
        self._give_up()
        locked: dict[str, str] = {}
        while not self.stopping:
            waiting = [self.jobs[name] for name, state in self.state.items() if state["state"] == "waiting"]
            if not waiting:
                return
            own = {pid for live in self.live.values() for pid in live.pids}
            running = [Running(self.jobs[name], tuple(card.key for card in live.cards), live.host_used,
                               preparing=not live.link and not live.progress.get("part"))
                       for name, live in self.live.items()]
            idle = len(self.cards) - sum(len(live.cards) for live in self.live.values())
            memory = self.read_memory(self.cards, own) if idle > len(locked) else machine.Memory({}, None)
            if self.wait_for_parent and not self.parent_reader().ended:
                # The parent takes no card lock; the cards it computes on are its own until it is done.
                locked.update({key: "another program computes on it" for key in memory.shared})
            (job, cards), waits = next_start(waiting, self.cards, running, memory, not_ready=self._not_ready(waiting),
                                             locked=locked, host_reserve=self.host_reserve)
            for name, why in waits.items():
                self.state[name]["waits"] = why
            if job is None:
                return
            locks = contextlib.ExitStack()
            try:
                for card in cards:
                    locks.enter_context(self.lock(card.key, f"nests-{os.getpid()}-{job.name}"))
            except _CardHeld as error:
                locks.close()
                locked[error.key] = str(error)
                continue
            self._begin(job.name, cards, locks)

    def _begin(self, name: str, cards, locks) -> None:
        live = Live(self.nests[name], self.rows[name], tuple(cards), locks)
        self.live[name] = live
        self.state[name] = {"state": "running", "started_at": board.now(), "cards": [card.label for card in cards]}
        self._next_link(live)

    def _next_link(self, live: Live) -> None:
        name = live.nest.name
        link, how = self.first_open_link(name)
        if how == "done":
            self._end(live, "done")
            return
        folder = self.folder(name, link)
        live.link = link
        log = folder.with_name(folder.name + ".log")
        state = self.state[name]
        kept = None
        try:
            if how == "again" and self.before.get(name) == "stopped":
                take_away(folder, self.out)     # asked to stop before its first checkpoint: nothing in it to learn from
            elif how == "again":
                kept = put_aside(folder, "failed" if self.before.get(name) == "failed" else "unfinished")
                state["kept"] = str(kept)
            words = self.words(name, link)
            words += {"restart": ["--restart", "latest"], "carry-on": ["--carry-on"]}.get(how, [])
            state.update(link=self.rows[name]["links"][link], log=str(log), command=board.typed(words))
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open("ab") as stream:
                stream.write(f"[{board.now()}] {board.typed(words)}\n".encode())
                stream.flush()
                with _on_processors(live.cards):
                    live.process = self.launch([sys.executable, "-m", "gpuwm.cli", *words], stdin=subprocess.DEVNULL,
                                               stdout=stream, stderr=subprocess.STDOUT,
                                               env=self._environment(live.cards), start_new_session=os.name == "posix")
        except Exception as error:  # noqa: BLE001 - one nest that cannot start (a full disk, no memory left for one more
            #                          process) fails alone: an error that left this command took every running nest along
            self._end(live, "failed", reason=f"it could not be started: {type(error).__name__}: {error}")
            return
        live.identity = proc_identity.identify(live.process.pid)
        live.pids = (live.process.pid,)
        state["process"] = live.identity
        verb = {"restart": "goes on from its checkpoint", "carry-on": "goes on after its last finished part",
                "again": "starts again (it was stopped before its first checkpoint)"}.get(how, "starts")
        if kept is not None:
            verb = f"starts again (it ended before its first checkpoint; what it left is kept in {kept})"
        self.say(f"{board.clock()} {name} {self.rows[name]['links'][link]} {verb} on card "
                 f"{', '.join(card.label for card in live.cards)}; log {log}")

    def _environment(self, cards) -> dict:
        from gpuwm.gpu_smi import visibility_environment
        from gpuwm.parent_death import child_environment

        return {**os.environ, **visibility_environment(",".join(card.key for card in cards)), **child_environment()}

    # ------------------------------------------------------------------ watching
    def part_done(self, live: Live) -> float:
        work = live.row.get("work") or [1.0]
        here = float(live.progress.get("part") or 0.0)
        return (sum(work[:live.link]) + work[min(live.link, len(work) - 1)] * here) / (sum(work) or 1.0)

    def look(self) -> None:
        """Read where each running nest is, and close the ones that ended."""
        for live in list(self.live.values()):
            code = live.process.poll()
            name = live.nest.name
            link = live.nest.links[live.link]
            if code is None:
                live.pids = tuple(machine.process_tree(live.process.pid))
                live.host_used = machine.host_used(live.pids)
                live.host_peak = max(live.host_peak, live.host_used)
                live.progress = board.progress(self.folder(name, live.link), link)
                self.state[name].update(progress=live.progress, part=round(self.part_done(live), 4),
                                        host_gib=round(live.host_used / 2 ** 30, 2),
                                        host_peak_gib=round(live.host_peak / 2 ** 30, 2))
                continue
            live.progress = {}
            log = Path(self.state[name]["log"])
            if self.stopping:
                self._end(live, "stopped", reason=f"stopped by {self.stopping}")
            elif code in (0, MAPS_MISSING):
                if code == MAPS_MISSING:
                    self.state[name]["maps"] = "the forecast finished and its maps were not drawn; see the log"
                if link_state(self.folder(name, live.link), following=bool(live.nest.track)) == "done":
                    self._next_link(live)
                else:
                    self._end(live, "failed", reason="it ended without a passed report: " + _reason(log))
            else:
                ended = f"ended by signal {-code}; " if code < 0 else ""
                self._end(live, "failed", code=code, reason=ended + _reason(log))

    def _end(self, live: Live, state: str, **more) -> None:
        name = live.nest.name
        live.locks.close()
        self.live.pop(name, None)
        self._tried_at = None
        held = self.state[name]
        held.update(state=state, ended_at=board.now(), **more)
        held.pop("waits", None)
        if state == "done":
            held["part"] = 1.0
        self.say(f"{board.clock()} {name} {state}" + (f": {more['reason']}" if more.get("reason") else "")
                 + (f"; log {held['log']}" if state == "failed" and held.get("log") else ""))

    # ------------------------------------------------------------------ stopping
    def stop(self, name: str) -> None:
        """The first call asks every nest to stop; a later one changes nothing."""
        if self.stopping is None:
            self.stopping = name
            self._stopped_at = self.clock()

    def _tell(self, number: int, *, tree: bool = False) -> None:
        if os.name == "nt" and not tree:
            return              # Windows gave the nests the same Ctrl+C, and has no other clean way to stop them
        for live in self.live.values():
            if live.process.poll() is None and not proc_identity.signal_process(live.identity, number, tree=tree):
                with contextlib.suppress(OSError):
                    live.process.send_signal(number)

    # ------------------------------------------------------------------ all of it
    def wait_for_earlier(self) -> None:
        """Nests of an earlier call that was killed outright are told to stop by the system and may still be writing."""
        try:
            rows = board.read(self.out)["nests"]
            before = {row["name"]: row.get("process") for row in rows}
        except (OSError, ValueError, KeyError):
            return
        for row in rows:        # a nest that no call has come to since still stands as it ended before that
            self.before[row["name"]] = row.get("before") or row.get("state")
            if (state := self.state.get(row["name"], {})).get("state") == "waiting":
                state["before"] = self.before[row["name"]]
        until, said = self.clock() + STOP_SECONDS, False
        while (left := [name for name, process in before.items() if process and proc_identity.alive(process)]):
            if not said:
                self.say(f"{board.clock()} waiting for nests of an earlier call that are still stopping: {', '.join(left)}")
                said = True
            if self.clock() > until:
                raise ValueError(f"nests of an earlier call are still running: {', '.join(left)}")
            self.sleep(POLL_SECONDS)

    def run(self) -> int:
        self.wait_for_earlier()
        with _signals(self.stop):
            told = killed = False
            while True:
                self.look()
                if self.stopping and not told:
                    told = True
                    if self.live:
                        self.say(f"{board.clock()} {self.stopping}: {len(self.live)} running nests are asked to stop; "
                                 "the same command again carries on")
                    self._tell(signal.SIGTERM)
                elif told and not killed and self.clock() - self._stopped_at > STOP_SECONDS:
                    killed = True
                    self.say(f"{board.clock()} {len(self.live)} nests did not stop in {STOP_SECONDS:.0f} s and are ended")
                    self._tell(signal.SIGKILL if os.name == "posix" else signal.SIGTERM, tree=True)
                self.start_what_fits()
                self.publish()
                open_ = [s for s in self.state.values() if s["state"] in ("waiting", "running")]
                if not self.live and (self.stopping or not open_):
                    break
                self.sleep(POLL_SECONDS)
        for state in self.state.values():
            if state["state"] == "waiting":
                state.update(state="stopped", reason=f"not started: stopped by {self.stopping}")
        self.publish(final=True)
        return self.exit_code()

    def exit_code(self) -> int:
        states = [state["state"] for state in self.state.values()]
        if self.stopping:
            return {"SIGTERM": 143, "SIGHUP": 129}.get(self.stopping, 130)
        if any(state in ("failed", "refused") for state in states):
            return 1
        return MAPS_MISSING if any("maps" in state for state in self.state.values()) else 0

    def publish(self, *, final: bool = False) -> None:
        at = self.clock()
        kinds = {name: (state["state"], state.get("link")) for name, state in self.state.items()}
        if not final and kinds == self._said and self._status_at is not None and at - self._status_at < STATUS_SECONDS:
            return
        self._said, self._status_at = kinds, at
        try:
            board.write(self.out, self.state, cards=self.cards, order=list(self.rows), running=not final,
                        stopped_by=self.stopping)
        except OSError as error:        # a full disk must not end nests that still have room for their own files
            if final or str(error) != self._unwritten:
                self.say(f"{board.clock()} the status file cannot be written: {error}")
            self._unwritten = str(error)


class _CardHeld(RuntimeError):
    def __init__(self, key: str, why: str):
        super().__init__(why)
        self.key = key


@contextlib.contextmanager
def _card_lock(key: str, run_id: str):
    """The machine's card lock every ``gpuwm`` forecast door takes, so none of them starts on a nest's card."""
    from gpuwm.supervisor import GPUAlreadyLockedError, card_lock

    try:
        lock = card_lock(key, run_id=run_id).acquire()
    except GPUAlreadyLockedError as error:
        raise _CardHeld(key, str(error)) from None
    try:
        yield lock
    finally:
        lock.release()


@contextlib.contextmanager
def _on_processors(cards):
    """Start a process on the cards' own threads. A new process keeps the threads of the one that starts it, so this
    thread moves there for the start and back; nothing runs between fork and exec."""
    cpus = {cpu for card in cards for cpu in card.cpus}
    if not cpus or not hasattr(os, "sched_setaffinity"):
        yield
        return
    before = os.sched_getaffinity(0)
    try:
        os.sched_setaffinity(0, cpus & before or before)
    except OSError:                 # a container may forbid it; the nest then runs where the system puts it
        yield
        return
    try:
        yield
    finally:
        os.sched_setaffinity(0, before)


@contextlib.contextmanager
def _signals(stop):
    """Ctrl+C, SIGTERM and a closed terminal ask for a stop instead of ending this process with nests still running."""
    before = {}
    for name in ("SIGINT", "SIGTERM", "SIGHUP"):
        number = getattr(signal, name, None)
        if number is None or signal.getsignal(number) is signal.SIG_IGN:
            continue                # nohup and a shell's & mean their ignore
        with contextlib.suppress(ValueError, OSError):
            before[number] = signal.signal(number, lambda _n, _f, name=name: stop(name))
    try:
        yield
    finally:
        for number, earlier in before.items():
            signal.signal(number, earlier)


def _reason(log: Path) -> str:
    """Why a nest ended, from its log: the last thing it said to a person."""
    try:
        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size - 65536))
            text = stream.read().decode("utf-8", "replace")
    except OSError as error:
        return f"its log cannot be read ({error})"
    return planning.last_words(text) or "its log holds no message"

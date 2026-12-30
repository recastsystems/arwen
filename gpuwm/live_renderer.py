# SPDX-License-Identifier: Apache-2.0
"""One warm process that draws the frames of a running forecast, one after another.

A frame drawn as it lands used to start ``gpuwm render`` anew, and that started ``rw_wrfbatch`` two to six times: the
interpreter and its imports, the coastlines, the fonts and the base map were made again for each. Here the process of
``gpuwm render`` stays, and so does one ``rw_wrfbatch --worker --commands`` under it. Each frame is still the same
command line and its words, exit code and pictures are the same.

:class:`Renderers` is the forecast's side. :func:`main` (``python -m gpuwm.live_renderer``) is the process: one JSON
request a line on stdin, one JSON answer a line on stdout. Either process may die: the frame in hand is then drawn by
a new ``gpuwm render`` as before, and the next frame starts a new warm one.
"""
from __future__ import annotations

import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

_MODULE = "gpuwm.live_renderer"
_STDERR_TAIL = 20_000
#: What a worker's environment may differ in without a new worker: the threads it started with stay.
_THREAD_WORDS = ("RAYON_NUM_THREADS", "RUSTWX_LIVE_RENDER_DRAWING")
#: The command lines that read a history file, by their first word; the others start a process of their own.
_COMMANDS = ("--store-root", "--hubwind-request", "--solar-products")
#: How long a finished forecast waits for an idle process to end by itself.
_CLOSE_SECONDS = 5.0


class _Gone(RuntimeError):
    """The warm process ended before it answered."""


class _Warm:
    """One warm ``gpuwm render`` process.

    A thread of its own starts it and waits for it: the kernel ends a child when the thread that forked it ends
    (:mod:`gpuwm.parent_death`), and the threads that draw come and go.
    """

    def __init__(self, *, own_group: bool, nice: int, environment: Mapping[str, str], cwd: str):
        self.own_group, self.nice = own_group, nice
        self._errors = tempfile.TemporaryFile()
        self._started = threading.Event()
        self._failure: BaseException | None = None
        self.process: subprocess.Popen | None = None
        self.served = 0
        threading.Thread(target=self._keep, args=(dict(environment), cwd), name="gpuwm-live-renderer",
                         daemon=True).start()
        self._started.wait()
        if self._failure is not None:
            raise self._failure

    def _keep(self, environment: dict, cwd: str) -> None:
        from gpuwm import first_products

        try:
            self.process = subprocess.Popen(
                [sys.executable, "-m", _MODULE], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._errors,
                cwd=cwd, env=environment, **(first_products._own_group_options() if self.own_group else {}))
            first_products._lower_priority(self.process.pid, self.nice)
            setattr(self.process, first_products._OWN_GROUP_ATTRIBUTE, self.own_group)
        except BaseException as error:  # noqa: BLE001 - handed to the thread that asked
            self._failure = error
            return
        finally:
            self._started.set()
        self.process.wait()

    @property
    def alive(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def ask(self, request: dict) -> dict:
        try:
            self.process.stdin.write((json.dumps(request) + "\n").encode("utf-8"))
            self.process.stdin.flush()
            line = self.process.stdout.readline()
        except (OSError, ValueError) as error:
            raise _Gone(str(error)) from error
        if not line.endswith(b"\n"):
            raise _Gone("it ended while it drew")
        self.served += 1
        return json.loads(line)

    def last_words(self) -> str:
        try:
            end = self._errors.seek(0, os.SEEK_END)
            self._errors.seek(max(0, end - _STDERR_TAIL))
            return self._errors.read().decode("utf-8", "replace")
        except (OSError, ValueError):
            return ""

    def close(self, *, wait: float = _CLOSE_SECONDS) -> None:
        """End it: the end of its requests first, a kill when that does not do."""
        from gpuwm.first_products import _kill

        process = self.process
        if process is None:
            return
        try:
            process.stdin.close()
        except OSError:
            pass
        try:
            process.wait(wait)
        except subprocess.TimeoutExpired:
            _kill(process, own_group=self.own_group)


class Renderers:
    """The warm processes of one run; as many as draw at once, each kept for the next frame."""

    def __init__(self):
        self._lock = threading.Lock()
        self._idle: list[_Warm] = []
        self._closed = False
        #: Frames drawn warm, the processes started for them, and what the last one kept between two frames.
        self.record: dict[str, Any] = {"frames": 0, "processes": 0, "renderers_started": 0, "resident_bytes": None}

    def run(self, command: Sequence[str], *, own_group: bool = False, env_overrides: Mapping[str, str] | None = None,
            nice: int = 0) -> subprocess.CompletedProcess:
        """:func:`gpuwm.first_products._run_render` by a warm process, or by that function when there is none."""
        from gpuwm import first_products
        from gpuwm.go_cli import _stage_cwd, _stage_env

        def anew():
            return first_products._run_render(command, own_group=own_group, env_overrides=env_overrides, nice=nice)

        command = list(command)
        if command[1:3] != ["-m", "gpuwm.cli"] or os.name != "posix":
            return anew()
        environment = _stage_env()
        environment.update(env_overrides or {})
        try:
            warm = self._take(own_group, nice, environment, str(_stage_cwd()))
        except (OSError, RuntimeError):
            return anew()
        if warm is None:                       # closed: the run is over and takes no new process here
            return anew()
        ident = threading.get_ident()
        with first_products._RUNNING_LOCK:
            first_products._RUNNING[ident] = warm.process
        try:
            answer = warm.ask({"argv": command[3:], "env": dict(env_overrides or {}), "cwd": str(_stage_cwd())})
        except _Gone as gone:
            returncode = warm.process.wait()
            words = warm.last_words()
            if self._closed or returncode in (first_products._INTERRUPTED_EXIT, -2, -15):
                # Told to stop, not broken: nothing is started again for a run that ends.
                return subprocess.CompletedProcess(command, returncode or first_products._INTERRUPTED_EXIT, "", words)
            print(f"gpuwm: the process that draws the maps ended (exit {returncode}: {gone}); this frame is drawn by "
                  "a new one", file=sys.stderr, flush=True)
            # Off the record first: the new render records itself for this thread.
            with first_products._RUNNING_LOCK:
                first_products._RUNNING.pop(ident, None)
            again = anew()
            again.warm_failed = True
            return again
        except BaseException:
            first_products._kill(warm.process, own_group=own_group)
            raise
        finally:
            with first_products._RUNNING_LOCK:
                if first_products._RUNNING.get(ident) is warm.process:
                    first_products._RUNNING.pop(ident, None)
        kept = answer.get("renderer") or {}
        with self._lock:
            self.record["frames"] += 1
            self.record["renderers_started"] += kept.get("started", 0)
            self.record["resident_bytes"] = kept.get("resident_bytes")
        self._give_back(warm)
        from gpuwm.rustwx import relay_native_warnings

        relay_native_warnings(answer["stderr"])
        completed = subprocess.CompletedProcess(command, answer["returncode"], answer["stdout"], answer["stderr"])
        completed.frame_box = answer.get("frame_box")
        return completed

    def _take(self, own_group: bool, nice: int, environment: Mapping[str, str], cwd: str) -> _Warm | None:
        stale = []
        try:
            with self._lock:
                if self._closed:
                    return None
                while self._idle:
                    warm = self._idle.pop()
                    if warm.alive and (warm.own_group, warm.nice) == (own_group, nice):
                        return warm
                    stale.append(warm)
        finally:
            for warm in stale:
                warm.close(wait=0.5)
        with self._lock:
            self.record["processes"] += 1
        return _Warm(own_group=own_group, nice=nice, environment=environment, cwd=cwd)

    def _give_back(self, warm: _Warm) -> None:
        with self._lock:
            if not self._closed and warm.alive:
                self._idle.append(warm)
                return
        warm.close()

    def close(self) -> None:
        """No more frames. A process still drawing is the caller's to end (:func:`first_products.end_render`)."""
        with self._lock:
            self._closed = True
            idle, self._idle = self._idle, []
        for warm in idle:
            warm.close()


def make(count_env: Mapping[str, str] | None = None) -> Renderers | None:
    """The warm renderers of a run, or ``None`` where every frame gets a new process (``GPUWM_LIVE_MAPS=file``)."""
    from gpuwm.io.frame_box import live_maps

    if os.name != "posix" or live_maps(count_env) == "file":
        return None
    return Renderers()


# -- the process ----------------------------------------------------------


class _Worker:
    """``rw_wrfbatch --worker --commands`` beside this process, and :func:`subprocess.run` for everything else."""

    #: The question what a frame can draw and the drawing itself differ in their environment (the colour scales), which
    #: a renderer reads once; each keeps its own.
    KEPT = 2

    def __init__(self):
        self.process: subprocess.Popen | None = None
        #: The renderers at hand, the one used last at the end: ``(what it was started with, its threads, it)``.
        self._at_hand: list[tuple] = []
        self._refused: set = set()
        self.read: set[str] = set()
        self.not_sent: set[str] = set()
        #: Whether every command of this request that read a history file went through a worker.
        self.whole = True
        self.started, self.resident_bytes = 0, None

    def begin(self) -> None:
        self.read, self.not_sent, self.whole, self.started = set(), set(), True, 0

    def run(self, command, *, env, cwd=None, **options) -> subprocess.CompletedProcess:
        """What ``subprocess.run(command, capture_output=True, text=True, ...)`` gives."""
        command = [str(word) for word in command]
        if len(command) < 2 or command[1] not in _COMMANDS:
            return subprocess.run(command, env=env, cwd=cwd, **options)
        try:
            if self._ready(command[0], env, cwd):
                return self._ask(command)
        except _Gone as gone:
            self._end(self.process)
            print(f"note: the warm renderer ended ({gone}); this command is run by a new one", file=sys.stderr)
        self.whole = False
        return subprocess.run(command, env=env, cwd=cwd, **options)

    def _ready(self, binary: str, env: Mapping[str, str], cwd) -> bool:
        status = os.stat(binary)
        fixed = {name: value for name, value in env.items() if name not in _THREAD_WORDS}
        key = (binary, status.st_mtime_ns, status.st_size, str(cwd) if cwd else os.getcwd(), fixed)
        if (binary, status.st_mtime_ns) in self._refused:
            return False
        threads = _count(env.get("RAYON_NUM_THREADS"))
        for one in list(self._at_hand):
            started_with, its_threads, process = one
            if process.poll() is not None or (started_with == key and threads > its_threads + 1):
                self._end(process)
            elif started_with == key:
                self._at_hand.remove(one)
                self._at_hand.append(one)
                self.process = process
                return True
        while len(self._at_hand) >= self.KEPT:
            self._end(self._at_hand[0][2])
        self.process = subprocess.Popen(
            [binary, "--worker", "--commands"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, env=dict(env), cwd=cwd)
        self._at_hand.append((key, threads, self.process))
        self.started += 1
        _, errors, said = self._collect()
        if said is None or said.get("event") != "ready":
            # A renderer built before this: every command gets its own process, as before.
            self._end(self.process)
            self._refused.add((binary, status.st_mtime_ns))
            return False
        return True

    def _ask(self, command) -> subprocess.CompletedProcess:
        try:
            self.process.stdin.write((json.dumps({"id": "frame", "args": command[1:]}) + "\n").encode("utf-8"))
            self.process.stdin.flush()
        except OSError as error:
            raise _Gone(str(error)) from error
        out, errors, said = self._collect()
        if said is None:
            code = self.process.wait()
            sys.stderr.write(errors)
            raise _Gone(f"exit {code}")
        if said.get("event") != "result":
            raise _Gone(str(said.get("error")))
        self.read.update(said.get("box_read") or ())
        self.not_sent.update(said.get("box_not_sent") or ())
        self.resident_bytes = said.get("rss_bytes")
        if said["exit_code"]:
            self._end(self.process)            # it ends itself after a failure; the next command starts a new one
        return subprocess.CompletedProcess(command, said["exit_code"], out, errors)

    def _collect(self) -> tuple[str, str, dict | None]:
        """Both streams up to the worker's own line; ``None`` for a worker that ended without one."""
        found: dict[str, tuple[list, dict | None]] = {}

        def read(name, stream):
            lines, said = [], None
            for raw in stream:
                if raw.startswith(b"WORKER\t"):
                    said = json.loads(raw[7:])
                    break
                lines.append(raw)
            found[name] = lines, said

        beside = threading.Thread(target=read, args=("err", self.process.stderr), daemon=True)
        beside.start()
        read("out", self.process.stdout)
        beside.join()
        (out, said), (err, _) = found["out"], found["err"]
        text = [b"".join(lines).decode("utf-8", "replace").replace("\r\n", "\n") for lines in (out, err)]
        return text[0], text[1], said

    def end(self) -> None:
        for _, _, process in list(self._at_hand):
            self._end(process)

    def _end(self, process: subprocess.Popen) -> None:
        self._at_hand = [one for one in self._at_hand if one[2] is not process]
        if process is self.process:
            self.process = None
        try:
            process.stdin.close()
        except OSError:
            pass
        try:
            process.wait(5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        for stream in (process.stdout, process.stderr):
            stream.close()


def _count(value) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return os.cpu_count() or 1


def _answer(request: Mapping[str, Any], worker: _Worker) -> dict[str, Any]:
    from gpuwm import cli

    words = {"out": io.TextIOWrapper(io.BytesIO(), encoding="utf-8", errors="replace"),
             "err": io.TextIOWrapper(io.BytesIO(), encoding="utf-8", errors="replace")}
    kept = dict(os.environ), sys.stdout, sys.stderr, sys.argv
    worker.begin()
    started = time.perf_counter()
    try:
        os.environ.update(request.get("env") or {})
        if request.get("cwd"):
            os.chdir(request["cwd"])
        sys.stdout, sys.stderr = words["out"], words["err"]
        sys.argv = ["gpuwm", *request["argv"]]
        try:
            code = cli.main(list(request["argv"]))
        except SystemExit as leaving:
            code = leaving.code
            if code is not None and not isinstance(code, int):
                print(code, file=sys.stderr)
                code = 1
        except Exception:  # noqa: BLE001 - what a process prints before it exits 1
            import traceback
            traceback.print_exc()
            code = 1
    finally:
        environment, sys.stdout, sys.stderr, sys.argv = kept
        for name in set(os.environ) - set(environment):
            del os.environ[name]
        os.environ.update(environment)
    text = {}
    for name, stream in words.items():
        stream.flush()
        text[name] = stream.buffer.getvalue().decode("utf-8", "replace")
    return {"returncode": int(code or 0), "stdout": text["out"], "stderr": text["err"],
            "seconds": round(time.perf_counter() - started, 3),
            "renderer": {"started": worker.started, "resident_bytes": worker.resident_bytes},
            "frame_box": ({"read": sorted(worker.read), "not_sent": sorted(worker.not_sent)}
                          if worker.whole else None)}


def _asked_once(probe):
    """One ``--help`` and ``--abi`` for each renderer file, not two processes for each frame."""
    known: dict = {}

    def answer(path):
        status = os.stat(path)
        key = (str(path), status.st_mtime_ns, status.st_size)
        if key not in known or not known[key][0]:
            known[key] = probe(path)
        return known[key]
    return answer


def main() -> int:
    from gpuwm import rustwx
    from gpuwm.io import frame_box

    forecast = os.getppid()

    def ended(number, frame):                  # by the forecast's death, or with it
        # The kernel says it and then the watchdog of gpuwm.parent_death: the second word must not end this process
        # before the boxes are gone.
        signal.signal(number, signal.SIG_IGN)
        frame_box.clear_after(forecast)
        signal.signal(number, signal.SIG_DFL)
        os.kill(os.getpid(), number)

    for name in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), ended)
    # What a child process prints by mistake must not land among the answers, nor may it read the requests.
    answers = os.fdopen(os.dup(1), "wb")
    requests = os.fdopen(os.dup(0), "rb")
    os.dup2(2, 1)
    nothing = os.open(os.devnull, os.O_RDONLY)
    os.dup2(nothing, 0)
    os.close(nothing)
    worker = _Worker()
    rustwx.RUN = worker.run
    rustwx.probe_renderer = _asked_once(rustwx.probe_renderer)
    try:
        for line in requests:
            answers.write((json.dumps(_answer(json.loads(line), worker)) + "\n").encode("utf-8"))
            answers.flush()
    except KeyboardInterrupt:
        return 130                             # the run was stopped; the renderer got the same signal
    except BrokenPipeError:
        frame_box.clear_after(forecast)
        return 0
    worker.end()
    frame_box.clear_after(forecast)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

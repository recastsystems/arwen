"""A weather model that runs beside a game: one object to start, steer, read, save and stop it.

The model runs on a thread of its own.  Every method of :class:`Session` may be called from any thread and returns at
once unless it says that it waits; callbacks come on a third thread, so a slow one never holds up the model.
"""
from __future__ import annotations

from collections import deque
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import queue
import re
import threading
import time
import traceback

import numpy as np

from gpuwm.io import npfiles
from gpuwm.live.frames import Frame, Frames
from gpuwm.live.presets import MAY_FAIL, SPARE_MIB, Preset, card_memory, may_hold_mib, pick_preset, presets
from gpuwm.live.world import Column, Weather, World

#: Physics switches a live run turns on; a value the user has set stays.
SWITCHES = {"GPUWM_FLAT_FAST": "1", "GPUWM_NOAH_TRUE_LONGWAVE": "1", "GPUWM_SKIN_CAP_K": "350", "GPUWM_ENERGY_SUMS": "0",
            "GPUWM_CALM_SUN_EXCHANGE": "0.008"}
STATES = ("new", "compiling", "building", "running", "paused", "recovering", "stopped", "failed")
#: How many sessions of this process have the switches on, and what they put back when the last one ends.
_in_use = {"lock": threading.Lock(), "sessions": 0, "found": None}
#: With less than this none of the ready-made presets runs.
LEAST_MIB = 1500
EDGES_EVERY_S = 60.0
KEEP_EVERY_S = 600.0
PROBE_S = 1.0                   # how long a new run is timed before its clock starts
#: How far apart the ground of a save and that of the world may be at one outer cell, metres (300 Pa of air lie between).
OTHER_GROUND_M = 25.0
SAVE_FORMAT = "gpuwm-live-save/1"
NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")


class _Stop(Exception):
    """Leaves the run because the session was stopped."""


class _Again(Exception):
    """Leaves the run to build the model anew."""

    def __init__(self, build):
        super().__init__("build again")
        self.build = build


class _TooBig(Exception):
    """The model does not fit into the memory it may hold."""


class Promise:
    """Something the model will do at its next step."""

    def __init__(self):
        self._done, self._value, self._error = threading.Event(), None, None

    @property
    def ready(self) -> bool:
        return self._done.is_set()

    def result(self, timeout=None):
        """The outcome, once it is there; raises what went wrong, or TimeoutError."""
        if not self._done.wait(timeout):
            raise TimeoutError("not done yet")
        if self._error is not None:
            raise self._error
        return self._value

    def _set(self, value=None, error=None):
        if not self._done.is_set():
            self._value, self._error = value, error
            self._done.set()


class _Build:
    """What the next model is made from."""

    def __init__(self, spot, ground, t, kept=None, *, shorter=0, fresh=False):
        self.spot, self.ground, self.t, self.kept, self.shorter, self.fresh = spot, ground, t, kept, shorter, fresh


class _Kept:
    """The state of a run at one moment, on the host."""

    def __init__(self, t, spot, places, ticket, steering, ground):
        self.t, self.spot, self.places, self.ticket, self.steering, self.ground = t, spot, places, ticket, steering, ground

    def by_grid(self) -> dict:
        """What :class:`gpuwm.live._model.LiveModel` carries on from."""
        arrays, out = self.ticket.result(), {}
        for name, place in self.places.items():
            out[name] = (place, {k.split("|", 1)[1]: a for k, a in arrays.items() if k.startswith(name + "|")})
        return out


class Session:
    """A live weather run.  See docs/public/LIVE.md for a tour."""

    def __init__(self, world: World, weather: Weather | None = None, *, preset="auto", prefer="grid", rate=24.0,
                 card_share=0.6, memory_mib=None, frames=Frames(), save_dir=None, on_frame=None, on_state=None,
                 on_event=None, need_fast=True, _saved=None):
        if not isinstance(world, World):
            raise TypeError("world must be a gpuwm.live.World")
        self.world, self.weather = world, weather or Weather()
        if not (isinstance(preset, Preset) or preset == "auto" or preset in presets()):
            raise ValueError(f"unknown preset {preset!r}; there are auto, {', '.join(presets())}")
        self._preset_asked, self._prefer = preset, prefer
        self._memory_asked = None if memory_mib is None else float(memory_mib)
        least = 1 if isinstance(preset, Preset) else LEAST_MIB
        if memory_mib is not None and not least <= self._memory_asked < math.inf:
            raise ValueError(f"memory_mib must be {least} or more; the smallest preset takes about "
                             f"{presets()['card6'].peak_mib} MiB")
        self.preset: Preset | None = preset if isinstance(preset, Preset) else presets().get(preset)
        self.frames = Frames.of(frames)
        self.save_dir = None if save_dir is None else Path(save_dir)
        self._on = dict(frame=on_frame, state=on_state, event=on_event)
        self._need_fast = bool(need_fast)
        self._lock = threading.Condition()
        self._rate = self._share = 1.0
        self._paused = False
        self._check_clock(rate, card_share)
        self._rate, self._share = float(rate), float(card_share)
        self._state, self._detail, self._progress = "new", "", 0.0
        self.why, self.error = "", None
        self._player = (0.0, 0.0, None)
        self._todo: deque = deque()
        self._hand: queue.SimpleQueue = queue.SimpleQueue()
        self._latest: Frame | None = None
        self._stopping = False
        self._threads: list = []
        self._saved = _saved
        self._seq = 0
        self._t = 0.0 if _saved is None else float(_saved["t"])
        self._wall0 = time.monotonic()
        self._numbers = dict(rate_now=0.0, step_ms=0.0, memory_mib=0)
        self._live = None
        self._probe = self._holds = None
        self.session_id = os.urandom(6).hex()

    # ---------------------------------------------------------------- what a caller sees
    def start(self) -> "Session":
        """Start the model on its own thread; returns at once."""
        if self._threads:
            raise RuntimeError("this session was started before; make a new one")
        for name, work in (("gpuwm-live-hand", self._hand_over), ("gpuwm-live", self._work)):
            thread = threading.Thread(target=work, name=name, daemon=True)
            self._threads.append(thread)
            thread.start()
        return self

    @property
    def state(self) -> str:
        return self._state

    @property
    def detail(self) -> str:
        return self._detail

    @property
    def progress(self) -> float:
        return self._progress

    @property
    def clock(self) -> dict:
        """The clock and the cost of the run, as of now."""
        with self._lock:
            return dict(t=self._t, utc=self._utc(self._t), rate_set=self._rate, rate_now=round(self._numbers["rate_now"], 2),
                        paused=self._paused, card_share=self._share, step_ms=round(self._numbers["step_ms"], 2),
                        memory_mib=int(self._numbers["memory_mib"]), wall_s=round(time.monotonic() - self._wall0, 3),
                        frame_seq=self._latest.seq if self._latest else 0)

    def _utc(self, t) -> str:
        return (self.weather.when + timedelta(seconds=float(t))).isoformat(timespec="milliseconds") + "Z"

    def wait(self, state="running", timeout=None) -> bool:
        """Wait until the session is in ``state``.  False after ``timeout`` seconds; raises when the session has failed."""
        until = None if timeout is None else time.monotonic() + timeout
        with self._lock:
            while self._state != state:
                if self._state == "failed":
                    raise RuntimeError(self.error or "the live session failed")
                if self._state == "stopped":
                    return False
                left = None if until is None else until - time.monotonic()
                if left is not None and left <= 0:
                    return False
                self._lock.wait(1.0 if left is None else min(left, 1.0))
            return True

    @staticmethod
    def _check_clock(rate=None, card_share=None):
        if rate is not None and not 0.1 <= float(rate) <= 1000.0:
            raise ValueError("rate must lie between 0.1 and 1000 times real time")
        if card_share is not None and not 0.05 <= float(card_share) <= 1.0:
            raise ValueError("card_share must lie between 0.05 and 1")

    def set_clock(self, rate=None, paused=None, card_share=None) -> None:
        """How fast the weather's time runs, whether it stands, and how much of the card's time the model may take."""
        self._check_clock(rate, card_share)
        with self._lock:
            self._rate = self._rate if rate is None else float(rate)
            self._share = self._share if card_share is None else float(card_share)
            self._paused = self._paused if paused is None else bool(paused)
            self._anchor = None
            self._lock.notify_all()

    def move_to(self, east_m, north_m, height_m=None) -> None:
        """Where the player is, in game metres.  The fine grid follows, and the coarse one when the player leaves it."""
        east_m, north_m = _place(east_m, north_m)
        self._player = (east_m, north_m, None if height_m is None else float(height_m))

    def steer(self, wind=None, warmer_k=None, moister=None, lift_ms=None, edges=None, over_s=1800.0) -> Promise:
        """Push the air towards something else, in ``over_s`` model seconds.

        ``wind`` is (east, north) in m/s on top of the wind the run began with, or (heights, east, north) as lists;
        ``warmer_k`` and ``moister`` (a factor) are against the start too, ``lift_ms`` is a slow lifting (0.05 brings
        widespread rain, less than 0 clears the sky).  What is left out keeps its target.  ``edges="hold"`` feeds the
        starting air through the open sides instead of the air that has formed inside.
        """
        from gpuwm.live.air import Steering
        wish = dict(wind=wind, warmer_k=warmer_k, moister=moister, lift_ms=lift_ms, edges=edges, over_s=float(over_s))
        Steering(self.weather.column).aim(0.0, **wish)                 # refuses here what the model would refuse later
        return self._ask(lambda: self._steering.aim(self._t, **wish), write=True)

    def trigger(self, east_m, north_m, kind="warm_bubble", strength_k=2.0, radius_m=10000.0, height_m=1500.0) -> Promise:
        """Start something at a place: a ``"warm_bubble"`` that may grow into a storm, or a ``"cold_pool"``."""
        if kind not in ("warm_bubble", "cold_pool"):
            raise ValueError("kind is 'warm_bubble' or 'cold_pool'")
        if not (0 < strength_k <= 10 and 500 <= radius_m <= 100000 and 100 <= height_m <= 8000):
            raise ValueError("a trigger takes up to 10 K, 500 m to 100 km across and 100 to 8000 m of height")
        east_m, north_m = _place(east_m, north_m)
        wish = dict(east_m=east_m, north_m=north_m, kind=kind, strength_k=float(strength_k),
                    radius_m=float(radius_m), height_m=float(height_m))
        return self._ask(lambda: self._bubble(**wish), write=True)

    def frame(self, newer_than=0, wait_s=0.0) -> Frame | None:
        """The newest frame with a number above ``newer_than``, or None if there is none within ``wait_s``."""
        until = time.monotonic() + wait_s
        with self._lock:
            while self._latest is None or self._latest.seq <= newer_than:
                left = until - time.monotonic()
                if left <= 0 or self._state in ("stopped", "failed"):
                    return None
                self._lock.wait(left)
            return self._latest

    def wish(self, frames) -> None:
        """Change what frames hold and how often they come."""
        new = Frames.of({**{k: getattr(self.frames, k) for k in Frames.__dataclass_fields__},
                         **(frames if isinstance(frames, dict) else {k: getattr(frames, k) for k in Frames.__dataclass_fields__})})
        with self._lock:
            self.frames, self._frames_changed = new, True

    def read(self, names, grid="inner") -> Promise:
        """Copies of the model's own arrays by name (``u``, ``qv``, ``t2``, ``tslb`` ...), [up, north, east]."""
        names = [names] if isinstance(names, str) else list(names)
        if grid not in ("inner", "outer"):
            raise ValueError("grid is 'inner' or 'outer'")
        return self._ask(lambda: self._reader.queue({n: self._array(grid, n) for n in names}), read=True)

    def column(self, east_m, north_m) -> Promise:
        """The air over a place: heights above the sea and what is there, from the ground up."""
        east_m, north_m = _place(east_m, north_m)
        return self._ask(lambda: self._column(east_m, north_m), read=True)

    def save(self, name="auto") -> Promise:
        """Write the run to ``save_dir/name.npz``; the outcome is the path.  :func:`carry_on` goes on from it."""
        if self.save_dir is None:
            raise ValueError("this session has no save_dir")
        if not NAME.fullmatch(name):
            raise ValueError("a save's name is up to 64 letters, digits, - and _")
        return self._ask(lambda: self._keep(), read=True, then=lambda kept: self._write_save(name, kept))

    def stop(self, timeout=30.0) -> None:
        """End the run and give the card back."""
        with self._lock:
            self._stopping = True
            self._lock.notify_all()
        me = threading.current_thread()
        for thread in reversed(self._threads):
            if thread is not me:
                thread.join(timeout)
        if not self._threads:
            self._set_state("stopped", "")

    def __enter__(self):
        return self if self._threads else self.start()

    def __exit__(self, *_):
        self.stop()

    # ---------------------------------------------------------------- telling
    def _set_state(self, state, detail="", progress=0.0):
        with self._lock:
            if self._state in ("stopped", "failed"):
                return
            self._state, self._detail, self._progress = state, detail, float(progress)
            self._lock.notify_all()
        self._hand.put(("state", (state, detail)))

    def _event(self, kind, **more):
        self._hand.put(("event", dict(kind=kind, t=self._t, **more)))

    def _hand_over(self):
        """The thread that waits for copies and calls the caller's functions."""
        while True:
            kind, what = self._hand.get()
            if kind == "end":
                return
            if kind == "frame":
                what = self._finished(*what)
                with self._lock:
                    self._latest = what
                    self._lock.notify_all()
            elif kind == "copy":
                promise, ticket, then, _ = what
                try:
                    value = ticket.result(60.0) if hasattr(ticket, "result") else ticket
                    promise._set(then(value) if then else value)
                except Exception as error:
                    promise._set(error=error)
                continue
            call = self._on.get(kind)
            if call is not None:
                try:
                    call(*what) if kind == "state" else call(what)
                except Exception:
                    # A caller's mistake must not end its weather; it is said once per kind.
                    if kind not in self._complained:
                        self._complained.add(kind)
                        traceback.print_exc()

    _complained: set = set()

    def _finished(self, event, buffer, size, head, packer):
        event.synchronize()
        body = np.empty(size, np.uint8)
        np.copyto(body, buffer[:size])
        packer.give(buffer)
        self._flying -= 1
        return Frame(head, body)

    def _ask(self, work, *, read=False, write=False, then=None) -> Promise:
        promise = Promise()
        with self._lock:
            if self._state in ("stopped", "failed"):
                promise._set(error=RuntimeError(f"the session is {self._state}"))
                return promise
            self._todo.append((promise, work, read, then))
            self._lock.notify_all()
        return promise

    # ---------------------------------------------------------------- the model's thread
    def _work(self):
        try:
            build = self._open()
            while True:
                try:
                    self._run(build)
                except _Stop:
                    break
                except _Again as again:
                    build = again.build
                except Exception as error:
                    build = self._after(error, build)
            self._close("stopped", "")
        except _Stop:
            self._close("stopped", "")
        except BaseException as error:
            self.error = f"{type(error).__name__}: {error}" if not isinstance(error, (RuntimeError, ValueError)) else str(error)
            self._trace = traceback.format_exc()
            self._close("failed", self.error)

    def _drop(self):
        """Let go of the model and of all that holds a part of it, and give its memory back to the card."""
        self._fences.clear()
        self._live = self._edges = self._lands_of = self._lands = self._probe = self._ring_ticket = None
        self._free()

    def _switches_on(self):
        """Turn the switches of a live run on for this process, those the user has set left as they are."""
        import cupy as cp
        from gpuwm.core import card_room
        with _in_use["lock"]:
            if not _in_use["sessions"]:
                _in_use["found"] = ([name for name in SWITCHES if name not in os.environ],
                                    int(cp.get_default_memory_pool().get_limit()), card_room._LIMIT)
            _in_use["sessions"] += 1
            self._has_switches = True
            for name, value in SWITCHES.items():
                os.environ.setdefault(name, value)

    def _switches_back(self):
        """The last session leaves the switches and the pool as the first one found them: a forecast behind it is an ordinary one."""
        with _in_use["lock"]:
            if not self._has_switches:
                return
            self._has_switches = False
            _in_use["sessions"] -= 1
            if _in_use["sessions"]:
                return
            import cupy as cp
            from gpuwm.core import card_room
            mine, limit, within = _in_use["found"]
            for name in mine:
                if os.environ.get(name) == SWITCHES[name]:
                    del os.environ[name]
            cp.get_default_memory_pool().set_limit(size=limit)
            card_room.keep_within(within)

    _has_switches = False

    def _close(self, state, detail):
        try:
            try:
                self._drop()
            finally:
                self._switches_back()
        finally:
            self._set_state(state, detail)               # from here on nothing is taken in, so nobody is left waiting
            waiting = [what[0] for _, kind, what, _ in getattr(self, "_pending", ()) if kind == "copy"]
            for promise in waiting + [row[0] for row in list(self._todo)]:
                promise._set(error=RuntimeError(f"the session is {state}"))
            self._todo.clear()
            self._hand.put(("end", None))

    @staticmethod
    def _free():
        import gc
        gc.collect()
        try:
            import cupy as cp
            cp.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass

    _fences: deque = deque()
    _anchor = None
    _frames_changed = False
    _flying = 0

    def _open(self) -> _Build:
        self._fences, self._complained = deque(), set()
        self._set_state("building", "Looking at the card")
        self._switches_on()
        self._enter()
        import cupy as cp
        from gpuwm import cuda_wait
        cuda_wait.apply()
        self._free0 = cp.cuda.runtime.memGetInfo()[0]
        total, free = card_memory()
        # Never more than is free now, less what the game may still take; the smallest preset is tried all the same.
        self.memory_mib = self._memory_asked or min(may_hold_mib(total), max(free - SPARE_MIB, presets()["card6"].peak_mib))
        if self._saved is not None:
            self.preset = Preset(**self._saved["preset"])
            self.why = f"Preset {self.preset.name}, as in the save."
        elif self.preset is None:
            self.preset, self.why = pick_preset(self._memory_asked, self._rate, self._share, self._prefer, card_mib=total,
                                                free_mib=free)
        else:
            self.why = f"Preset {self.preset.name}, as asked."
        self._starts()
        return self._first()

    def _enter(self):
        try:
            from gpuwm import library
        except ImportError:                     # an engine without that door
            from gpuwm.core import regional_speed
            regional_speed.door()
        else:
            library.enter(fast=True)
        from gpuwm.core.regional_speed import fast_defaults_active
        if self._need_fast and not fast_defaults_active():
            raise RuntimeError("the fast kernels are switched off in this process (GPUWM_FAST_DEFAULTS=0 or strict numerics); "
                               "pass need_fast=False to run without them")

    def _starts(self):
        """What lives as long as the session, not as long as a model."""
        from gpuwm.live import air
        from gpuwm.live._model import eta_levels
        from gpuwm.live.frames import Packer, Reader
        dry = self.weather.column.with_(qv=np.zeros_like(self.weather.column.qv))
        saved = self._saved
        self._eta = tuple(saved["eta"]) if saved else eta_levels(dry, self.preset.levels, self.preset.top_m)
        self._steering = air.Steering(self.weather.column, self.weather.lift_ms)
        if saved:
            self._steering.set_state(saved["steering"])
        self._reader = Reader()
        self._packer = Packer(self.frames, heights=(0.0, self.preset.top_m - 500.0))
        self._good: _Kept | None = None
        self._failures, self._last_failure = 0, -1e9
        self._pending: deque = deque()
        self._next_frame = 0.0
        self._ring = None
        self._ring_ticket = None

    def _first(self) -> _Build:
        from gpuwm.live._model import Spot, spot_around
        if self._saved is not None:
            spot = Spot(**self._saved["spot"])
            ground, was = self._ground(spot), self._saved.get("ground")
            if was is not None:
                apart = float(np.abs(ground.coarse["heights"] - was).max())
                if apart > OTHER_GROUND_M:
                    raise ValueError(f"the ground here is not the one this save was made on: up to {apart:.0f} m apart. Its weather "
                                     "does not fit this world; start a new session")
            return _Build(spot, ground, self._t, self._saved["kept"])
        spot = spot_around(self.preset, *self._player[:2])
        return _Build(spot, self._ground(spot), 0.0, fresh=True)

    def _ground(self, spot):
        from gpuwm.live.world import Ground
        self._set_state("building", "Asking the world for its ground")
        d = self.preset.spacing_m
        return Ground(self.world, spot.west * d, spot.south * d, self.preset.outer, d)

    def _after(self, error, build) -> _Build:
        """What follows a run that ended by itself: the last good state with a shorter step, or a smaller preset, or the end."""
        import cupy as cp
        if self._stopping:
            raise _Stop
        memory = isinstance(error, (cp.cuda.memory.OutOfMemoryError, _TooBig, MemoryError))
        self._leave()
        if memory:
            build = self._smaller(f"{self.preset.name} did not fit into the {self.memory_mib:.0f} MiB the model may hold")
            if build is not None:
                return build
            total, free = card_memory()
            smaller = "" if self.preset.name == next(iter(presets())) else "take a smaller preset, or "
            raise RuntimeError(f"Preset {self.preset.name} does not fit into the {self.memory_mib:.0f} MiB of card memory the model may "
                               f"hold ({free} of {total} MiB are free). To help: {smaller}close what else uses the card.") from error
        if not (isinstance(error, ArithmeticError) or _is_health(error)):
            raise error
        now = self._t
        self._failures = self._failures + 1 if now - self._last_failure < 3 * KEEP_EVERY_S else 1
        self._last_failure = now
        if self._failures > 3:
            raise RuntimeError(f"the weather broke {self._failures} times in a row, last at {now:.0f} s: {error}")
        self._set_state("recovering", "The weather broke; going back to the last good moment")
        good = self._good
        t = 0.0 if good is None else good.t
        self._event("recovered", t_back=t, reason=str(error)[:300])
        self._ring = self._ring_ticket = None
        if good is None:
            return _Build(build.spot, build.ground, 0.0, fresh=True, shorter=self._failures)
        self._steering.set_state(good.steering)
        ground = build.ground
        if (good.spot.west, good.spot.south) != (build.spot.west, build.spot.south):
            ground = self._ground(good.spot)
        return _Build(good.spot, ground, good.t, good.by_grid(), shorter=self._failures)

    def _smaller(self, reason) -> _Build | None:
        """The next smaller preset, if the choice was left to the session and there is one."""
        known = list(presets().values())
        at = next((i for i, p in enumerate(known) if p.name == self.preset.name), 0)
        if self._preset_asked != "auto" or self._saved is not None or at == 0:
            return None
        self.preset, self._holds = known[at - 1], None
        self.why = f"Preset {self.preset.name}: {reason}."
        self._event("warning", text=self.why)
        self._leave()
        self._starts()
        build = self._first()
        build.t = self._t                                   # the clock does not go back
        return build

    def _leave(self):
        """Forget a run: nothing that was on its way from it is handed on; what was asked for is asked again of the next run."""
        again = []
        for _, kind, what, buffer in self._pending:
            if kind == "frame":
                self._packer.give(buffer)
                self._flying -= 1
            elif kind == "copy":
                promise, _, then, work = what
                again.append((promise, work, True, then))
        self._pending.clear()
        self._todo.extendleft(reversed(again))
        self._drop()

    def _run(self, build: _Build):
        """One model from its build to the end of its run."""
        from gpuwm.core.model import execute_experiment
        from gpuwm.live import _model, _nest, parts

        self._leave()
        self._limit(provisional=True)
        start = self.weather.when + timedelta(seconds=round(build.t))
        column, u, v = self._steering.edge_air(build.t, self._ring)
        dt = _model.longest_step(self.preset, column, build.shorter)
        experiment = _model.experiment(self.preset, start=start, dt=dt, p_surf=self.weather.column.p_surf, eta=self._eta,
                                       nest_i0=build.spot.i0, nest_j0=build.spot.j0, latitude=self.world.latitude)
        self._warm(experiment)
        self._set_state("building", "Building the model", 0.5)
        live = self._live = _model.LiveModel(
            preset=self.preset, ground=build.ground, spot=build.spot, world=self.world, base=self.weather.column, eta=self._eta,
            start=start, dt=dt, column=column, snow=self.weather.kind == "winter_snow", carried=build.kept)
        fresh = build.fresh
        build.kept = None
        self._dt, self._t0, self._t, self._steps = dt, build.t, build.t, 0
        self._edges = live.edges
        self._levels_z = _mean_heights(live.outer.state)
        self._shorter = build.shorter
        self._feed_edges(0.0)
        self._next_keep = build.t + (120.0 if self._good is None else KEEP_EVERY_S)
        self._wanted_ground = None
        self._anchor = None
        if fresh and self.weather.storms:
            self._first_storms()
        prepare = _nest.CarriedPhysics(live, on_move=self._nest_moved)
        runner = parts.nest_mover(live.model, where=self._where, every_s=max(_model.NEST_EVERY_S // dt * dt, dt), prepare=prepare,
                                  initializer=live.initializer(), deadband_cells=2)
        self._set_state("building", "The first steps", 0.8)
        self._step_wall = self._last_done = time.monotonic()
        execute_experiment(live.model, history_handler=None, progress_callback=self._step, relocation_runner=runner,
                           validate_state=True, experiment=live.experiment)
        raise RuntimeError("the run came to its end")

    def _warm(self, experiment):
        try:
            from gpuwm import library
        except ImportError:
            return
        library.enter(experiment, fast=True)

        def tell(done, whole):
            self._set_state("compiling", f"Compiling the model for this card: {done} of {whole} parts", done / max(whole, 1))
            if self._stopping:
                raise _Stop

        library.warm(experiment, wait=True, progress=tell)

    # ---------------------------------------------------------------- memory
    CONTEXT_MIB = 260.0
    _outside = 450.0                      # until it is measured, MiB

    def _limit(self, provisional=False):
        """Keep the memory pool inside what the model may hold, everything outside the pool counted."""
        import cupy as cp
        from gpuwm.core import card_room
        pool = self._pool = cp.get_default_memory_pool()
        if provisional:
            outside = self._outside
        else:
            gone = (self._free0 - cp.cuda.runtime.memGetInfo()[0] - pool.total_bytes()) / 2**20
            outside = self.CONTEXT_MIB + min(max(gone, 0.0), 500.0)
            self._outside = outside
        limit = int((self.memory_mib - outside) * 2**20)
        if limit < pool.used_bytes() or limit <= 0:
            raise _TooBig(f"the model needs more than the {self.memory_mib:.0f} MiB it may hold")
        if pool.total_bytes() > limit:
            pool.free_all_blocks()
        pool.set_limit(size=limit)
        card_room.keep_within(limit)
        self._numbers["memory_mib"] = outside + pool.total_bytes() / 2**20

    # ---------------------------------------------------------------- one step
    def _step(self, model_elapsed_seconds=0.0, outer_step=0, **_):
        """Between two outer steps: hand on what is good, read, then write, then wait for the clock."""
        import cupy as cp
        elapsed = float(model_elapsed_seconds)
        self._t = self._t0 + elapsed
        self._steps += 1
        if self._stopping:
            raise _Stop
        if self._steps == 3:
            self._limit()
            if self._holds is None and self._saved is None:
                self._set_state("building", "Timing the model on this card", 0.9)
                cp.cuda.Device().synchronize()
                self._probe = time.monotonic(), self._t, self._steps
            else:
                self._set_state("paused" if self._paused else "running", self.why)
        elif self._probe is not None and time.monotonic() - self._probe[0] >= PROBE_S and self._steps >= self._probe[2] + 4:
            self._judge_the_speed()
        self._settle()
        if self._good_now(outer_step):
            self._read_things(outer_step)
        self._write_things(elapsed)
        self._watch_the_rim()
        fence = cp.cuda.Event(disable_timing=True)
        fence.record()
        self._fences.append(fence)
        self._pace(outer_step)

    def _judge_the_speed(self):
        """What this card holds, measured on this very model; a smaller preset where the clock comes first."""
        import cupy as cp
        cp.cuda.Device().synchronize()
        (began, t, steps), self._probe = self._probe, None
        took = time.monotonic() - began
        self._holds = (self._t - t) / took * self._share
        self._numbers.update(step_ms=took / (self._steps - steps) * 1e3, rate_now=self._holds)
        number = f"{self._holds:.0f}" if self._holds >= 9.95 else f"{self._holds:.1f}"
        self.why = re.sub(MAY_FAIL.format("[^,]*"), "", self.why)              # it was not refused
        if self._prefer == "clock" and self._holds < 0.9 * self._rate:
            build = self._smaller(f"{self.preset.name} holds only about {number} times real time on this card")
            if build is not None:
                raise _Again(build)
        self.why += f" {self.preset.name} holds about {number} times real time" + (
            "." if self._share >= 0.99 else f" with {100 * self._share:.0f} % of the card's time.")
        self._set_state("paused" if self._paused else "running", self.why)

    def _good_now(self, outer_step) -> bool:
        """Whether copies made here may be used: the state was scanned just now, or a scan of it is on its way with them."""
        model = self._live.model
        if self._steps < 3 or self._probe is not None:
            return False
        if hasattr(model, "queue_health_scan"):
            wanted = self._due_frame() or self._t >= self._next_keep or any(row[2] for row in list(self._todo))
            if not wanted:
                return False
            self._scan = model.queue_health_scan()
            return True
        self._scan = None
        return outer_step % 4 == 0

    def _known_good(self, scan) -> bool:
        return scan is None or bool(self._live.model.healthy_at(scan))

    def _settle(self):
        """Hand on every copy whose state has turned out good."""
        while self._pending and self._known_good(self._pending[0][0]):
            _, kind, what, buffer = self._pending.popleft()
            if kind == "kept":
                old, self._good = self._good, what
                if old is not None and old.ticket is not what.ticket:
                    old.ticket.release()
            else:
                self._hand.put((kind, what))

    def _due_frame(self) -> bool:
        return time.monotonic() >= self._next_frame and self._flying < 3

    def _read_things(self, outer_step):
        if self._due_frame():
            self._queue_frame(outer_step)
        if self._t >= self._next_keep:
            self._pending.append((self._scan, "kept", self._keep(), None))
            self._next_keep = self._t + KEEP_EVERY_S
        for row in [row for row in list(self._todo) if row[2]]:
            self._todo.remove(row)
            promise, work, _, then = row
            try:
                self._pending.append((self._scan, "copy", (promise, work(), then, work), None))
            except Exception as error:
                promise._set(error=error)
        self._settle()

    def _queue_frame(self, outer_step):
        now, live = time.monotonic(), self._live
        if self._frames_changed:
            self._frames_changed = False
            self._packer.set(self.frames, (0.0, self.preset.top_m - 500.0))
        import cupy as cp
        if getattr(self, "_lands_of", None) is not live or getattr(self, "_lands_at", None) != live.inner.cfg.i_parent_start * 65536 + live.inner.cfg.j_parent_start:
            window = live.ground.window(live.inner.cfg.i_parent_start - 1, live.inner.cfg.j_parent_start - 1, self.preset.inner)
            self._lands = {"outer": cp.asarray(live.ground.coarse["land"]), "inner": cp.asarray(np.ascontiguousarray(window["land"]))}
            self._lands_of, self._lands_at = live, live.inner.cfg.i_parent_start * 65536 + live.inner.cfg.j_parent_start
        event, buffer, size, grids, entries = self._packer.queue(live.nodes(), live.places(), self._lands, t=self._t, dt=None)
        self._seq += 1
        drift = [round(float(x), 2) for x in self._drift()]
        for grid in grids.values():
            grid["drift_ms"] = drift
        head = dict(schema="wooflive/v1", seq=self._seq, t=self._t, step=int(outer_step), utc=self._utc(self._t),
                    wall_s=round(now - self._wall0, 3), rate_now=round(self._numbers["rate_now"], 2),
                    origin=dict(lat=self.world.latitude, lon=self.world.longitude), grids=grids, arrays=entries)
        self._flying += 1
        self._pending.append((self._scan, "frame", (event, buffer, size, head, self._packer), buffer))
        self._next_frame = max(self._next_frame + self.frames.every_s, now + 0.5 * self.frames.every_s)

    def _drift(self):
        """The wind that carries clouds: the mean between 2 and 5 km."""
        mean = self._mean_air()
        z = mean["z"]
        w = np.clip(np.minimum((z - 1500.0) / 1000.0, (5500.0 - z) / 1000.0), 0.0, 1.0)
        w = w / max(w.sum(), 1e-9)
        return float((mean["u"] * w).sum()), float((mean["v"] * w).sum())

    def _mean_air(self) -> dict:
        """The outer domain's air per level: the newest means that have arrived, the starting column before that."""
        if self._ring is not None:
            return self._ring
        column = self._steering.column(self._t)
        return dict(z=self._levels_z, **{k: np.interp(self._levels_z, column.z, getattr(column, k)) for k in ("theta", "qv", "u", "v")})

    def _write_things(self, elapsed):
        from gpuwm.core.diagnostics import update_diagnostics
        from gpuwm.live import air
        changed = False
        for row in [row for row in list(self._todo) if not row[2]]:
            self._todo.remove(row)
            promise, work, _, then = row
            try:
                promise._set(work())
                changed = True
            except Exception as error:
                promise._set(error=error)
        add = self._steering.between(self._t, self._t + self._dt, self._mean_air())
        nodes = self._live.nodes().values()
        if add is not None:
            for node in nodes:
                air.steer(node.state, add)
        if changed or add is not None:
            for node in nodes:
                update_diagnostics(node.state, node.cfg.run.hypsometric_opt)
        if elapsed + 1.5 * self._dt >= self._edges_until:
            self._feed_edges(elapsed)

    def _feed_edges(self, elapsed):
        """New air for the open sides, made from the means asked for a minute ago; nothing waits."""
        import cupy as cp
        from gpuwm.live import air
        ticket = self._ring_ticket
        if ticket is not None and ticket.ready:
            means = air.means(ticket.result()["ring"])
            if all(np.isfinite(a).all() for a in means.values()):
                self._ring = means
        state = self._live.outer.state
        column, u, v = self._steering.edge_air(self._t0 + elapsed, self._ring)
        if u is None:
            u, v = (np.interp(self._levels_z, column.z, a) for a in (column.u, column.v))
        self._edges.refresh(elapsed, column, u, v, over_s=EDGES_EVERY_S)
        self._edges_until = elapsed + EDGES_EVERY_S
        out = cp.empty((7, state.p.shape[0], air.SEGMENTS), cp.float32)
        air.queue_means(state, out, self._edges.width + 1, self._edges.width + 13)
        self._ring_ticket = self._reader.queue({"ring": out})

    # ---------------------------------------------------------------- the clock
    def _pace(self, outer_step):
        """Wait until the clock wants the next step, and leave the card to others for the rest of its time."""
        if self._probe is not None:                                # as fast as it goes
            while len(self._fences) > 2:
                self._fences.popleft().synchronize()
            self._step_wall = self._last_done = time.monotonic()
            self._anchor = None
            return
        started, self._step_wall = self._step_wall, time.monotonic()
        busy_from = max(self._last_done, started)
        if self._share < 0.99 or len(self._fences) > 2:
            keep = 0 if self._share < 0.99 else 2
            while len(self._fences) > keep:
                self._fences.popleft().synchronize()
        done = self._last_done = time.monotonic()
        rest = done + (done - busy_from) * (1.0 / self._share - 1.0) if self._share < 0.99 else done
        n = self._numbers
        n["step_ms"] += 0.1 * ((done - busy_from) * 1e3 - n["step_ms"])
        if self._anchor is None:
            self._anchor = (done, self._t)
            self._speed_from = (done, self._t)
        wall, t = self._anchor
        due = wall + (self._t - t) / self._rate
        if due < done - 1.0:
            # Too far behind to catch up: the clock goes on from here.
            self._anchor = (done, self._t)
        then, was = self._speed_from
        if done - then >= 2.0:
            n["rate_now"] = (self._t - was) / (done - then)
            self._speed_from = (done, self._t)
            n["memory_mib"] = self._outside + self._pool.total_bytes() / 2**20
            self._mind_the_speed(n["rate_now"])
        self._stand_until(max(due, rest))
        while self._paused and not self._stopping:
            if self._state == "running":
                self._set_state("paused", "")
            self._anchor = None
            n["rate_now"] = 0.0
            if any(row[2] for row in list(self._todo)) and self._good_now(4 * (outer_step // 4) if outer_step % 4 == 0 else 1):
                self._read_things(outer_step)
            self._stand_until(time.monotonic() + 0.05, paused=True)
        if self._state == "paused" and not self._paused:
            self._set_state("running", self.why)
        self._step_wall = time.monotonic()

    def _stand_until(self, when, paused=False):
        while not self._stopping and (paused or not self._paused):
            left = when - time.monotonic()
            if left <= 0:
                return
            if self._pending:
                self._settle()
                left = min(left, 0.005)
            with self._lock:
                if self._anchor is None and not paused:
                    return
                self._lock.wait(min(left, 0.25))

    _slow_since = None

    def _mind_the_speed(self, rate_now):
        if rate_now >= 0.85 * self._rate or self._paused:
            self._slow_since = None
        elif self._slow_since is None:
            self._slow_since = time.monotonic()
        elif time.monotonic() - self._slow_since > 20.0:
            self._slow_since = math.inf
            self._event("too_slow", rate_set=self._rate, rate_now=round(rate_now, 1),
                        text=f"This card runs the weather at {rate_now:.0f} times real time with the share it has, not at {self._rate:.0f}.")

    # ---------------------------------------------------------------- places
    def _where(self):
        """The player in cells of the outer domain, from its first corner."""
        d, spot = self.preset.spacing_m, self._live.spot
        return self._player[0] / d - spot.west, self._player[1] / d - spot.south

    def _nest_moved(self, node):
        place = self._live._place("inner", node.cfg)
        self._live.spot.i0, self._live.spot.j0 = node.cfg.i_parent_start - 1, node.cfg.j_parent_start - 1
        self._event("nest_moved", east0_m=place.east0_m, north0_m=place.north0_m)

    def _watch_the_rim(self):
        """Prepare the ground of a new outer domain once the player leaves the part a nest can stand on, then go there."""
        from gpuwm.live._model import RATIO, nest_bounds, spot_around
        from gpuwm.live.world import Ground
        live, wanted = self._live, self._wanted_ground
        if wanted is None:
            if self._steps % 4 or time.monotonic() < getattr(self, "_ground_again", 0.0):
                return
            low, high = nest_bounds(self.preset)
            half = self.preset.inner / (2 * RATIO)
            off = max(max(low + half - p, p - high - half) for p in self._where())
            if off <= half / 3:
                return
            spot = spot_around(self.preset, *self._player[:2])
            result: dict = {}

            def fetch():
                try:
                    result["ground"] = live.ground.shifted(spot.west - live.spot.west, spot.south - live.spot.south)
                except Exception as error:
                    result["error"] = error

            thread = threading.Thread(target=fetch, name="gpuwm-live-ground", daemon=True)
            thread.start()
            self._wanted_ground = (spot, thread, result)
            return
        spot, thread, result = wanted
        if thread.is_alive() or not self._good_here():
            return
        self._wanted_ground = None
        if "error" in result:
            self._ground_again = time.monotonic() + 5.0
            self._event("warning", text=f"The world gave no ground for the player's place: {result['error']}")
            return
        ground: Ground = result["ground"]
        kept = self._keep(moving=True)
        while self._pending:                      # what is on its way belongs to a good state; it is handed on
            self._settle()
            time.sleep(0.0005)
        # The nest stays on its ground as long as the player is in its middle.
        i0, j0 = live.spot.west + live.spot.i0 - spot.west, live.spot.south + live.spot.j0 - spot.south
        low, high = nest_bounds(self.preset)
        if low <= i0 <= high and low <= j0 <= high and max(abs(i0 - spot.i0), abs(j0 - spot.j0)) <= 4:
            spot.i0, spot.j0 = i0, j0
        arrays = kept.by_grid()
        n = self.preset.outer
        both = max(0, n - abs(spot.west - live.spot.west)) * max(0, n - abs(spot.south - live.spot.south)) / n ** 2
        self._event("outer_moved", east_m=(spot.west + n / 2) * self.preset.spacing_m,
                    north_m=(spot.south + n / 2) * self.preset.spacing_m, carried=round(both, 3))
        raise _Again(_Build(spot, ground, self._t, arrays if both > 0 else None, shorter=self._shorter, fresh=both == 0))

    def _good_here(self) -> bool:
        """At this step the state is known to be good, waiting for the verdict where it comes later."""
        model = self._live.model
        if hasattr(model, "queue_health_scan"):
            scan = model.queue_health_scan()
            while not model.healthy_at(scan):
                time.sleep(0.0005)
            return True
        return model.root.clock.step_count % 4 == 0

    # ---------------------------------------------------------------- what the asked-for things do
    def _array(self, grid, name):
        node = self._live.nodes()[grid]
        for held in (node.state, node.state.physics.fields, node.state.physics.microphysics):
            a = held.get(name) if isinstance(held, dict) else getattr(held, name, None)
            if getattr(a, "ndim", 0) >= 1 and hasattr(a, "get"):
                return a
        raise ValueError(f"the model has no array {name!r}")

    def _column(self, east_m, north_m):
        import cupy as cp
        for grid in ("inner", "outer"):
            node, place = self._live.nodes()[grid], self._live.places()[grid]
            i, j = round((east_m - place.east0_m) / place.spacing_m), round((north_m - place.north0_m) / place.spacing_m)
            if 0 <= i < node.cfg.run.nx and 0 <= j < node.cfg.run.ny:
                break
        else:
            raise ValueError("that place lies outside the weather's domain")
        s = node.state
        at = lambda a: a[..., j, i] if a.ndim == 3 else a
        nz = s.p.shape[0]
        z = (at(s.phb) + at(s.php)) / 9.81
        theta = at(s.thb) + at(s.thp)
        qv = at(s.qv)
        if getattr(s, "use_theta_m", 0):
            theta = theta / (1.0 + 461.6 / 287.0 * qv)
        rows = [0.5 * (z[1:] + z[:-1]), at(s.p), theta * (at(s.p) / 1e5) ** (287.0 / 1004.5), qv,
                0.5 * (s.u[:, j, i] + s.u[:, j, i + 1]), 0.5 * (s.v[:, j, i] + s.v[:, j + 1, i]), 0.5 * (s.w[1:, j, i] + s.w[:-1, j, i])]
        rows += [at(a) if (a := getattr(s, n, None)) is not None else cp.zeros(nz, cp.float32) for n in ("qc", "qr", "qi", "qs", "qg")]
        ticket = self._reader.queue({"rows": cp.stack([r.astype(cp.float32) for r in rows])})
        return _ColumnTicket(ticket, dict(grid=grid, t=self._t, east_m=place.east0_m + i * place.spacing_m,
                                          north_m=place.north0_m + j * place.spacing_m, ground_m=float(
                                              (self._live.ground.coarse["heights"][j, i]) if grid == "outer" else self._live.ground.window(
                                                  node.cfg.i_parent_start - 1, node.cfg.j_parent_start - 1, node.cfg.run.nx)["heights"][j, i])))

    def _bubble(self, *, east_m, north_m, kind, strength_k, radius_m, height_m):
        from gpuwm.live import air
        warm = kind == "warm_bubble"
        for name, node in self._live.nodes().items():
            place = self._live.places()[name]
            air.bubble(node.state, first_east=place.east0_m, first_north=place.north0_m, spacing_m=place.spacing_m, east_m=east_m,
                       north_m=north_m, radius_m=radius_m, height_m=height_m if warm else 0.0, depth_m=height_m,
                       kelvin=strength_k if warm else -strength_k, keep_humidity=warm)
        self._event("trigger", trigger=kind, east_m=east_m, north_m=north_m)

    def _first_storms(self):
        """The bubbles a kind of weather starts with: one or a line of them upwind of the player, or a few anywhere."""
        side = self.preset.outer * self.preset.spacing_m
        if self.weather.storms == "few":
            draw = np.random.default_rng(self.weather.seed)
            spots = [(self._player[0] + x * side, self._player[1] + y * side) for x, y in draw.uniform(-0.36, 0.36, (6, 2))]
            row = dict(strength_k=3.0, radius_m=7000.0)
        else:
            u, v = self._drift()
            speed = max(math.hypot(u, v), 3.0)
            ahead = 1500.0                                    # model seconds until it is there
            away = min(ahead * speed, 0.32 * side)
            east, north = (p - away * x / speed for p, x in zip(self._player[:2], (u, v)))
            along = [0.0] if self.weather.storms == "one" else np.arange(-3, 4) * 9000.0
            spots = [(east - v / speed * s, north + u / speed * s) for s in along]
            row = dict(strength_k=4.0, radius_m=12000.0 if self.weather.storms == "one" else 10000.0)
        for east, north in spots:
            place = dict(east_m=float(east), north_m=float(north), kind="warm_bubble", height_m=1500.0, **row)
            self._todo.append((Promise(), lambda place=place: self._bubble(**place), False, None))

    # ---------------------------------------------------------------- keeping and saving
    def _keep(self, moving=False) -> _Kept:
        """A copy of the whole weather on its way to the host."""
        live = self._live
        arrays = {f"{grid}|{name}": a for grid, fields in live.kept().items() for name, a in fields.items()}
        spot = type(live.spot)(live.spot.west, live.spot.south, live.inner.cfg.i_parent_start - 1, live.inner.cfg.j_parent_start - 1)
        return _Kept(self._t, spot, live.places(), self._reader.queue(arrays), self._steering.get_state(),
                     live.ground.coarse["heights"])

    def _write_save(self, name, kept: _Kept):
        arrays = kept.ticket.result()
        c = self.weather.column
        meta = dict(format=SAVE_FORMAT, t=kept.t, spot=vars(kept.spot), places={k: vars(p) for k, p in kept.places.items()},
                    preset={k: getattr(self.preset, k) for k in Preset.__dataclass_fields__}, eta=list(self._eta),
                    steering=kept.steering, weather=dict(kind=self.weather.kind, when=self.weather.when.isoformat() + "Z",
                                                         seed=self.weather.seed),
                    world=dict(latitude=self.world.latitude, longitude=self.world.longitude), engine=_version())
        self.save_dir.mkdir(parents=True, exist_ok=True)
        path = self.save_dir / f"{name}.npz"
        part = path.with_name(path.name + ".part")
        with open(part, "wb") as out:
            npfiles.savez(out, meta=np.frombuffer(json.dumps(meta).encode(), np.uint8),
                     column=np.stack([c.z, c.theta, c.qv, c.u, c.v]), p_surf=np.float64(c.p_surf),
                     ground=np.asarray(kept.ground, np.float32), **arrays)
        os.replace(part, path)
        self._event("saved", name=name, path=str(path))
        return path


class _ColumnTicket:
    def __init__(self, ticket, place):
        self._ticket, self._place = ticket, place

    def result(self, timeout=None):
        rows = self._ticket.result(timeout)["rows"].astype(float)
        z, p, t, q, u, v, w = rows[:7]
        e = np.maximum(q * p / (0.622 + q), 1.0)
        x = np.log(e / 611.2)
        names = ("cloud", "rain", "ice", "snow", "graupel")
        round_ = lambda a, n: [round(float(value), n) for value in a]
        return dict(self._place, z_m=round_(z, 1), p_hpa=round_(p / 100, 2), temp_c=round_(t - 273.15, 2),
                    dew_c=round_(np.minimum(243.5 * x / (17.67 - x), t - 273.15), 2), u=round_(u, 2), v=round_(v, 2), w=round_(w, 3),
                    g_kg={name: round_(a * 1e3, 4) for name, a in zip(names, rows[7:])})


def _place(east_m, north_m) -> tuple[float, float]:
    east_m, north_m = float(east_m), float(north_m)
    if not (math.isfinite(east_m) and math.isfinite(north_m) and max(abs(east_m), abs(north_m)) < 5e7):
        raise ValueError("a place needs finite game metres, less than 50 million from the origin")
    return east_m, north_m


def _mean_heights(state) -> np.ndarray:
    z = state.height_half()
    return np.asarray(z.mean(axis=(1, 2)) if z.ndim == 3 else z, float)


def _is_health(error) -> bool:
    try:
        from gpuwm.stability_recovery import HEALTH_FAILURES
    except ImportError:
        return False
    return isinstance(error, HEALTH_FAILURES)


def _version() -> str:
    try:
        from importlib.metadata import version
        return version("gpuwm")
    except Exception:
        return "unknown"


def carry_on(path, world: World, **options) -> Session:
    """A session that goes on from a save, not started yet.  ``options`` are those of :class:`Session`."""
    with npfiles.load(path) as file:
        meta = json.loads(bytes(file["meta"]).decode())
        if meta.get("format") != SAVE_FORMAT:
            raise ValueError(f"{path} is not a save of a live run")
        z, theta, qv, u, v = file["column"]
        p_surf = float(file["p_surf"])
        arrays = {name: file[name] for name in file.files if "|" in name}
        ground = file["ground"] if "ground" in file.files else None
    from gpuwm.live.frames import Place
    weather = Weather(meta["weather"]["kind"], when=meta["weather"]["when"], seed=meta["weather"]["seed"])
    weather.column = Column(theta, qv, u, v, p_surf, z)
    kept = {grid: (Place(**place), {name.split("|", 1)[1]: a for name, a in arrays.items() if name.startswith(grid + "|")})
            for grid, place in meta["places"].items()}
    for refused in ("preset", "_saved"):
        if options.get(refused) not in (None, "auto", meta["preset"]["name"]):
            raise ValueError("a save goes on with the preset it was made with")
        options.pop(refused, None)
    session = Session(world, weather, _saved=dict(meta, kept=kept, ground=ground), **options)
    d = meta["preset"]["spacing_m"]
    spot, half = meta["spot"], meta["preset"]["inner"] / 6.0
    session._player = ((spot["west"] + spot["i0"] + half) * d, (spot["south"] + spot["j0"] + half) * d, None)
    return session

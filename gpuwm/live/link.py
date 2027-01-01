"""The engine's end of the live link ``woof-link/1``: messages to and from a game's bridge over a local socket or a file.

A stream in either direction is the eight bytes ``WOOFLK01`` and then messages: u32 payload length, u8 kind, three zero
bytes, payload.  Numbers are little-endian.  Most payloads are JSON; frames and terrain are a u32 length, a JSON header
padded so that the arrays behind it start at a multiple of 16, and the arrays.
"""
from __future__ import annotations

import json
import math
import os
import queue
import socket
import struct
import threading
import time

import numpy as np

from gpuwm.live.frames import Frames
from gpuwm.live.world import Weather, World, flat, hills

MAGIC = b"WOOFLK01"
PROTO = 1
HELLO, STATE, CLOCK, FRAME, NEED_TERRAIN, EVENT, REPLY = range(1, 8)
WELCOME, START, PLAYER, TERRAIN, SET_CLOCK, STEER, TRIGGER, WISH, SAVE, STOP, PROBE = range(32, 43)
BINARY = (FRAME, TERRAIN)
MAX_PAYLOAD = 256 << 20
CAPS = ("steer", "trigger", "save", "probe", "terrain", "wish")
TOKEN_ENV = "WOOF_LINK_TOKEN"


def message(kind: int, payload) -> list:
    """The parts of one message, ready to be written one after the other."""
    parts = list(payload) if isinstance(payload, (tuple, list)) else [json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()]
    size = sum(len(p) for p in parts)
    if size > MAX_PAYLOAD:
        raise ValueError(f"a message of {size} bytes is too long")
    return [struct.pack("<IB3x", size, kind), *parts]


def split(payload) -> tuple[dict, dict]:
    """(header, {(grid, name): array}) of a binary payload; every number in it is checked, it came from outside."""
    if len(payload) < 4:
        raise ValueError("a binary message without a header")
    size, = struct.unpack_from("<I", payload)
    if size > len(payload) - 4:
        raise ValueError("a header longer than its message")
    head, start, out = json.loads(bytes(payload[4:4 + size])), 4 + size, {}
    for entry in head["arrays"]:
        grid = head["grids"][entry["grid"]]
        shape = ((int(grid["nz"]),) if "nz" in grid else ()) + (int(grid["ny"]), int(grid["nx"]))
        if min(shape) < 1 or math.prod(shape) > MAX_PAYLOAD:
            raise ValueError("an array of an impossible size")
        kind = np.dtype({"u8": "u1", "u16": "<u2", "f32": "<f4"}[entry["dtype"]])
        first, count = start + int(entry["off"]), math.prod(shape)
        if first < start or first + count * kind.itemsize > len(payload):
            raise ValueError("an array that reaches beyond its message")
        array = np.frombuffer(payload, kind, count, first).reshape(shape)
        if entry["dtype"] != "f32" and (entry.get("a", 0.0), entry.get("b", 1.0)) != (0.0, 1.0):
            array = np.float32(entry["a"]) + np.float32(entry["b"]) * array
        out[entry["grid"], entry["name"]] = array
    return head, out


def pack_terrain(number: int, heights, land=None, *, east0_m=0.0, north0_m=0.0, spacing_m=1.0, **more) -> list:
    """The payload of a TERRAIN message, for the other end of the link and for tests."""
    arrays = {"heights": np.asarray(heights, "<f4"), **{k: np.asarray(v, "<f4") for k, v in more.items()}}
    if land is not None:
        arrays["land"] = np.asarray(land, "u1")
    ny, nx = arrays["heights"].shape
    entries, blobs, at = [], [], 0
    for name, a in arrays.items():
        data = a.tobytes()
        entries.append(dict(name=name, grid="tile", dtype="u8" if a.dtype.itemsize == 1 else "f32", off=at))
        blobs += [data, b"\0" * (-len(data) % 16)]
        at += len(data) + -len(data) % 16
    head = dict(id=number, grids=dict(tile=dict(nx=nx, ny=ny, d_m=spacing_m, east0_m=east0_m, north0_m=north0_m)), arrays=entries)
    text = json.dumps(head).encode()
    text += b" " * (-(4 + len(text)) % 16)
    return [struct.pack("<I", len(text)) + text, *blobs]


def _finite(value) -> bool:
    """Whether every number in a JSON body is one; Python reads the words NaN and Infinity too."""
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(map(_finite, value.values()))
    return not isinstance(value, list) or all(map(_finite, value))


class Outlet:
    """Writes messages in order from a thread of its own.  Of frames only the newest waits; nothing else is dropped."""

    def __init__(self, write, failed=lambda error: None):
        self._write, self._failed = write, failed
        self._lock = threading.Condition()
        self._waiting: list = []
        self._frame = None
        self._open = True
        self._thread = threading.Thread(target=self._run, name="gpuwm-live-link-out", daemon=True)
        self._thread.start()

    def send(self, kind, payload):
        parts = message(kind, payload)
        with self._lock:
            if kind == FRAME:
                self._frame = parts
            else:
                self._waiting.append(parts)
            self._lock.notify_all()

    def _run(self):
        try:
            self._write([MAGIC])
            while True:
                with self._lock:
                    while self._open and not self._waiting and self._frame is None:
                        self._lock.wait()
                    if not self._waiting and self._frame is None:
                        return
                    todo, self._waiting = self._waiting, []
                    if self._frame is not None:
                        todo, self._frame = [*todo, self._frame], None
                for parts in todo:
                    self._write(parts)
        except (OSError, ValueError) as error:
            with self._lock:
                self._open, self._frame = False, None
            self._failed(error)

    def close(self, timeout=5.0):
        with self._lock:
            self._open = False
            self._lock.notify_all()
        if threading.current_thread() is not self._thread:
            self._thread.join(timeout)


def _to_socket(sock):
    def write(parts):
        for part in parts:
            sock.sendall(part)
    return write


def _reader(sock):
    def read(n):
        out = bytearray(n)
        view, at = memoryview(out), 0
        while at < n:
            got = sock.recv_into(view[at:], n - at)
            if not got:
                return None
            at += got
        return out
    return read


def messages(read):
    """(kind, dict or bytes) for every message ``read`` gives; ``read(n)`` returns n bytes or None at the end."""
    if read(8) != MAGIC:
        raise ValueError("the other end does not speak woof-link/1")
    while True:
        head = read(8)
        if head is None:
            return
        size, kind = struct.unpack("<IB3x", head)
        if size > MAX_PAYLOAD:
            raise ValueError(f"a message of {size} bytes is too long")
        body = read(size) if size else b""
        if body is None:
            return
        yield kind, (body if kind in BINARY else json.loads(bytes(body)) if size else {})


class Desk:
    """One link: starts sessions as it is told and answers for them."""

    def __init__(self, outlet: Outlet, *, save_dir=None, session=None):
        self.out, self.save_dir = outlet, save_dir
        self.session = None
        self._asked: dict[int, queue.SimpleQueue] = {}
        self._number = 0
        self._lock = threading.Lock()
        self._player = None
        self._gone = threading.Event()
        self._make = session
        self._ticker = threading.Thread(target=self._tick, name="gpuwm-live-link-clock", daemon=True)

    def hello(self):
        from gpuwm.live.session import _version
        self.out.send(HELLO, dict(proto=PROTO, role="engine", engine="gpuwm", version=_version(), session=os.urandom(6).hex(),
                                  token=os.environ.get(TOKEN_ENV, ""), card=_card(), caps=list(CAPS)))
        self._ticker.start()

    def _tick(self):
        """The clock twice a second, and a word every few seconds while nothing else is said."""
        n = 0
        while not self._gone.wait(0.5):
            n += 1
            session = self.session
            if session is None:
                continue
            if session.state in ("running", "paused"):
                self.out.send(CLOCK, session.clock)
            elif n % 6 == 0:
                self._state(session.state, session.detail)

    def _state(self, state, detail):
        session = self.session
        self.out.send(STATE, dict(state=state, detail=detail, progress=round(session.progress, 3) if session else 0.0,
                                  error=session.error if session else None))

    # -- the world on the other side
    def ground(self, east0_m, north0_m, nx, ny, spacing_m) -> dict:
        """Ask the game for a rectangle of its ground and wait for it."""
        answer: queue.SimpleQueue = queue.SimpleQueue()
        with self._lock:
            self._number += 1
            number = self._number
            self._asked[number] = answer
        ask = dict(id=number, east0_m=east0_m, north0_m=north0_m, nx=nx, ny=ny, spacing_m=spacing_m, want=["heights", "land"])
        try:
            for wait_s in (20.0, 40.0, 60.0):                       # asked again: the game may have been loading
                self.out.send(NEED_TERRAIN, ask)
                until = time.monotonic() + wait_s
                while time.monotonic() < until:
                    if self._gone.is_set() or (self.session is not None and self.session._stopping):
                        raise RuntimeError("the game is gone")
                    try:
                        got = answer.get(timeout=0.2)
                    except queue.Empty:
                        continue
                    if got["heights"].shape != (ny, nx):
                        raise ValueError(f"asked for {ny} x {nx} heights, got {got['heights'].shape}")
                    return got
            raise TimeoutError("the game sent no terrain")
        finally:
            with self._lock:
                self._asked.pop(number, None)

    def _terrain(self, payload):
        head, arrays = split(payload)
        with self._lock:
            answer = self._asked.get(int(head["id"]))
        if answer is not None:
            answer.put({name: a for (grid, name), a in arrays.items() if grid == "tile"})

    # -- what the game says
    def hear(self, kind, body):
        """Do what one message says; a message with an id gets one reply."""
        if kind == TERRAIN:
            return self._terrain(body)
        number = body.get("id")
        try:
            if not _finite(body):
                raise ValueError("the message holds a number that is none (NaN or Infinity)")
            result = self._do(kind, {k: v for k, v in body.items() if k != "id"})
        except Exception as error:
            if number is None:
                self.out.send(EVENT, dict(kind="warning", t=self.session.clock["t"] if self.session else 0.0, text=str(error)))
            else:
                self.out.send(REPLY, dict(id=number, ok=False, error=str(error), result=None))
            return None
        if number is None:
            return None
        if hasattr(result, "result"):
            threading.Thread(target=self._reply_later, args=(number, result), daemon=True).start()
        else:
            self.out.send(REPLY, dict(id=number, ok=True, error=None, result=result))
        return None

    def _reply_later(self, number, promise):
        try:
            result = promise.result(90.0)
            result = result if isinstance(result, dict) else None if result is None else os.path.basename(str(result))
            self.out.send(REPLY, dict(id=number, ok=True, error=None, result=result))
        except Exception as error:
            self.out.send(REPLY, dict(id=number, ok=False, error=str(error), result=None))

    def _do(self, kind, body):
        if kind == START:
            return self.start(body)
        if kind == STOP:
            self.end()
            return None
        if kind == PLAYER:
            self._player = (body["east_m"], body["north_m"], body.get("height_m"))
        session = self.session
        if kind == WISH:
            frames = {k: v for k, v in dict(body.get("frames") or {}).items() if v is not None}
            self._unknown(frames, Frames.__dataclass_fields__, "frames")
            # Without a run it is only looked at: the other end names it again in the next START.
            return session.wish(frames) if session is not None else Frames.of(frames) and None
        if kind in (WELCOME,) or (session is None and kind == PLAYER):
            return None
        if session is None:
            raise RuntimeError("no weather is running")

        def known(*names):
            self._unknown(body, names, {STEER: "steer", TRIGGER: "trigger", SET_CLOCK: "clock"}.get(kind, "this message"))
            return {k: body[k] for k in names if body.get(k) is not None}

        if kind == PLAYER:
            return session.move_to(*self._player)
        if kind == SET_CLOCK:
            return session.set_clock(**known("rate", "paused", "card_share"))
        if kind == STEER:
            return session.steer(**known("wind", "warmer_k", "moister", "lift_ms", "edges", "over_s"))
        if kind == TRIGGER:
            return session.trigger(**known("east_m", "north_m", "kind", "strength_k", "radius_m", "height_m"))
        if kind == SAVE:
            return session.save(body.get("name") or "auto")
        if kind == PROBE:
            return session.column(body["east_m"], body["north_m"])
        return None                                                   # a kind of a later version

    def _unknown(self, body, names, where):
        """Say which words of a message mean nothing here: a typing mistake would go unseen."""
        more = sorted(set(body) - set(names))
        if more:
            text = f"{where} does not know {', '.join(map(repr, more))}; there are {', '.join(names)}"
            self.out.send(EVENT, dict(kind="warning", t=self.session.clock["t"] if self.session else 0.0, text=text))

    def start(self, body: dict):
        """Make the session a START message describes.  One that cannot be made leaves the weather that runs as it is."""
        from gpuwm.live.session import NAME, Session, carry_on
        self._unknown(body, ("world", "weather", "preset", "prefer", "rate", "card_share", "memory_mib", "frames", "carry_on"), "start")
        w = dict(body.get("world") or {})
        self._unknown(w, ("kind", "seed", "latitude", "longitude", "spacing_m"), "start.world")
        place = dict(latitude=float(w.get("latitude", 45.0)), longitude=float(w.get("longitude", 0.0)))
        kind = w.get("kind", "asked")
        if kind == "hills":
            world = hills(int(w.get("seed") or 0), **place)
        elif kind == "flat":
            world = flat(**place)
        elif kind == "asked":
            world = World(source=self.ground, **place)
        else:
            raise ValueError(f"unknown kind of world {kind!r}")
        a = dict(body.get("weather") or {})
        self._unknown(a, ("kind", "seed", "when", "profile"), "start.weather")
        self._unknown(body.get("frames") or {}, Frames.__dataclass_fields__, "frames")
        weather = Weather(a.get("kind") or "summer_storms", seed=int(a.get("seed") or 0), profile=a.get("profile"),
                          **({"when": a["when"]} if a.get("when") else {}))
        options = {k: body[k] for k in ("preset", "prefer", "rate", "card_share", "memory_mib") if body.get(k) is not None}
        options.update(frames=Frames.of(body.get("frames") or {}), save_dir=self.save_dir, on_state=self._state,
                       on_frame=lambda frame: self.out.send(FRAME, frame.payload()), on_event=lambda event: self.out.send(EVENT, event))
        name = body.get("carry_on")
        if name:
            if self.save_dir is None:
                raise ValueError("this engine was started without --save-dir")
            if not NAME.fullmatch(name):
                raise ValueError("a save's name is up to 64 letters, digits, - and _")
            options.pop("preset", None)
            file = os.path.join(os.fspath(self.save_dir), name + ".npz")
            if not os.path.isfile(file):
                raise ValueError(f"there is no save named {name!r}")
            session = carry_on(file, world, **options)
        else:
            session = Session(world, weather, **options)
        if self._player is not None:
            session.move_to(*self._player)
        self.end()
        self.session = session
        session.start()
        return dict(session=session.session_id)

    def end(self):
        if self.session is not None:
            self.session.stop()

    def close(self):
        self._gone.set()
        self.end()
        self.out.close()


def _card() -> dict:
    try:
        import cupy as cp
        name = cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())["name"]
        return dict(name=name.decode() if isinstance(name, bytes) else str(name),
                    total_mib=int(cp.cuda.runtime.memGetInfo()[1] >> 20))
    except Exception as error:
        return dict(name=f"none ({type(error).__name__})", total_mib=0)


def serve(address: str, *, save_dir=None) -> int:
    """Connect to the game's bridge at ``host:port`` and do what it says until it closes the link."""
    host, _, port = address.rpartition(":")
    sock = socket.create_connection((host or "127.0.0.1", int(port)), timeout=20.0)
    sock.settimeout(None)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def lost(_):
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    desk = Desk(Outlet(_to_socket(sock), lost), save_dir=save_dir)
    desk.hello()
    try:
        for kind, body in messages(_reader(sock)):
            desk.hear(kind, body)
    except (OSError, ConnectionError):
        pass
    finally:
        desk.close()
        sock.close()
    return 0


def record(path, start: dict, seconds: float, *, save_dir=None, player=None) -> int:
    """Write what the link would carry to a ``.wlk`` file while a session runs for ``seconds`` of the wall clock.

    ``player(t)`` gives the place (east, north) after ``t`` seconds of running.
    """
    with open(path, "wb") as file:
        def write(parts):
            for part in parts:
                file.write(part)
        desk = Desk(Outlet(write), save_dir=save_dir)
        desk.hello()
        try:
            desk.start(start)
            desk.session.wait("running", 900.0)
            began = time.monotonic()
            while (gone := time.monotonic() - began) < seconds and desk.session.state not in ("failed", "stopped"):
                if player is not None:
                    desk.session.move_to(*player(gone))
                time.sleep(0.1)
        except RuntimeError:
            pass                                       # the state message says what happened
        finally:
            failed = desk.session is not None and desk.session.state == "failed"
            desk.close()
    return 1 if failed else 0

"""Fields of a running model for a game: packed on the card, copied without a stop.

``live_frame.cu`` turns the 3-D fields into bytes on even height levels and the ground fields into short numbers, a grid
per launch.  The packed bytes go to pinned host memory in the model's own stream; nothing here waits for the card.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
import math
import struct
import threading

import numpy as np

_BLOCK = 128
MASS_SCALE, MASS_MAX = 1e-4, 200001.0

#: name: (dtype, a, b, unit, drifts with the clouds); value = a + b * raw
GROUND = {
    "land": ("u8", 0.0, 1.0, "class", False), "ground": ("u16", -1000.0, 0.2, "m", False),
    "t2": ("u16", -100.0, 0.005, "degC", False), "td2": ("u16", -100.0, 0.005, "degC", False),
    "tskin": ("u16", -100.0, 0.005, "degC", False), "u10": ("u16", -163.84, 0.005, "m/s", False),
    "v10": ("u16", -163.84, 0.005, "m/s", False), "gust": ("u16", 0.0, 0.005, "m/s", False),
    "w_low": ("u16", -163.84, 0.005, "m/s", True), "rain": ("u16", 0.0, 0.01, "mm/h", True),
    "snow": ("u16", 0.0, 0.01, "mm/h", True), "ice": ("u16", 0.0, 0.01, "mm/h", True),
    "hail_mm": ("u16", 0.0, 0.01, "mm", True), "cloud_low": ("u8", 0.0, 1 / 255, "1", True),
    "cloud_mid": ("u8", 0.0, 1 / 255, "1", True), "cloud_high": ("u8", 0.0, 1 / 255, "1", True),
    "rain_sum": ("u16", 0.0, 0.1, "mm", False), "snow_depth": ("u16", 0.0, 0.0005, "m", False),
    "cloud_base": ("u16", 0.0, 0.5, "m", True), "cloud_top": ("u16", 0.0, 0.5, "m", True),
    "dbz_max": ("u16", -40.0, 0.002, "dBZ", True), "dbz_low": ("u16", -40.0, 0.002, "dBZ", True),
    "sun": ("u16", 0.0, 0.05, "W/m2", True), "vis": ("u16", 0.0, 2.0, "m", True), "mslp": ("u16", 800.0, 0.005, "hPa", False),
    "cape": ("u16", 0.0, 0.2, "J/kg", False), "shear1": ("u16", 0.0, 0.005, "m/s", False),
    "shear6": ("u16", 0.0, 0.005, "m/s", False), "uh": ("u16", -3276.8, 0.1, "m2/s2", True),
    "vort_low": ("u16", -0.32768, 1e-5, "1/s", True), "warm_nose": ("u16", -100.0, 0.005, "degC", False),
    "flash": ("u16", 0.0, 0.01, "1/km2/5min", True), "soil_wet": ("u16", 0.0, 1 / 65535, "1", False),
}
#: name: (range of a linear law, or None for the law of masses, unit)
VOLUME = {
    "cloud": (None, "g/m3"), "precip": (None, "g/m3"), "graupel": (None, "g/m3"), "dbz": ((0.0, 75.0), "dBZ"),
    "w": ((-20.0, 45.0), "m/s"), "u": ((-60.0, 60.0), "m/s"), "v": ((-60.0, 60.0), "m/s"), "temp": ((-80.0, 50.0), "degC"),
}
_GROUND_CODE = {name: i for i, name in enumerate(GROUND)}
_VOLUME_CODE = {name: i for i, name in enumerate(VOLUME)}


def _entry(name) -> dict:
    if name in VOLUME:
        span, unit = VOLUME[name]
        law = (dict(law="mass", scale=MASS_SCALE, max=MASS_MAX) if span is None
               else dict(law="lin", a=span[0], b=(span[1] - span[0]) / 255.0))
        return dict(name=name, dtype="u8", unit=unit, moves=True, **law)
    dtype, a, b, unit, moves = GROUND[name]
    return dict(name=name, dtype=dtype, law="lin", a=a, b=b, unit=unit, moves=moves)


def decode(entry, raw) -> np.ndarray:
    """Values out of a packed array and its header entry."""
    if entry["law"] == "mass":
        return (entry["scale"] * np.expm1(np.asarray(raw, np.float32) * np.float32(math.log(entry["max"]) / 255.0))).astype(np.float32)
    return np.float32(entry["a"]) + np.float32(entry["b"]) * np.asarray(raw, np.float32)


@dataclass(frozen=True)
class Frames:
    """What frames hold and how often they come.

    ``every_s`` is in seconds of the wall clock.  ``ground`` is ``"all"`` or names of ground fields, ``volume`` names of
    volumes; ``inner_stride`` and ``outer_stride`` thin the volumes out sideways, ``levels`` is their count of heights.
    """

    every_s: float = 1.0
    ground: object = "all"
    volume: tuple = ("cloud", "precip", "dbz", "w")
    inner_stride: int = 2
    outer_stride: int = 2
    levels: int = 64

    def __post_init__(self):
        ground = tuple(GROUND) if self.ground in ("all", None) else tuple(dict.fromkeys(self.ground))
        volume = tuple(dict.fromkeys(self.volume or ()))
        for names, known, what in ((ground, GROUND, "ground"), (volume, VOLUME, "volume")):
            unknown = [n for n in names if n not in known]
            if unknown:
                raise ValueError(f"unknown {what} fields {unknown}; there are {', '.join(known)}")
        for name in ("inner_stride", "outer_stride"):
            if not 1 <= int(getattr(self, name)) <= 4:
                raise ValueError(f"{name} must be 1 to 4")
        if not (16 <= int(self.levels) <= 128 and int(self.levels) % 16 == 0):
            raise ValueError("levels must be 16, 32, 48 ... 128")
        if not 0.05 <= float(self.every_s) <= 3600.0:
            raise ValueError("every_s must lie between 0.05 and 3600 seconds")
        object.__setattr__(self, "ground", ground)
        object.__setattr__(self, "volume", volume)

    @classmethod
    def of(cls, value) -> "Frames":
        if isinstance(value, cls):
            return value
        return cls(**{k: v for k, v in dict(value or {}).items() if k in cls.__dataclass_fields__ and v is not None})


class Frame:
    """One moment of the weather.  ``head`` is the header of the live link; arrays are packed as it says."""

    def __init__(self, head: dict, body):
        self.head, self._body = head, body
        self.seq, self.t, self.step = head["seq"], head["t"], head["step"]
        self.grids = head["grids"]
        self._entries = {(e["grid"], e["name"]): e for e in head["arrays"]}

    def names(self, grid) -> tuple[str, ...]:
        return tuple(n for g, n in self._entries if g == grid)

    def raw(self, name, grid="inner") -> np.ndarray:
        """The packed numbers, [north, east], or [up, north, east] of the grids ``inner3`` and ``outer3``."""
        e, g = self._entries[grid, name], self.grids[grid]
        shape = ((g["nz"],) if "nz" in g else ()) + (g["ny"], g["nx"])
        return np.frombuffer(self._body, dict(u8="u1", u16="<u2")[e["dtype"]], math.prod(shape), e["off"]).reshape(shape)

    def value(self, name, grid="inner") -> np.ndarray:
        """The field in its unit, float32."""
        return decode(self._entries[grid, name], self.raw(name, grid))

    def payload(self) -> tuple[bytes, memoryview]:
        """The two parts of a frame message of the live link."""
        text = json.dumps(self.head, separators=(",", ":")).encode()
        text += b" " * (-(4 + len(text)) % 16)
        return struct.pack("<I", len(text)) + text, memoryview(self._body)


class Pinned:
    """Pinned host buffers that are used again; making one costs milliseconds and stops the card."""

    def __init__(self, keep=6):
        self._free, self._lock, self._keep = [], threading.Lock(), keep

    def take(self, size):
        import cupyx
        with self._lock:
            for i, a in enumerate(self._free):
                if size <= a.size <= 2 * size + 65536:
                    return self._free.pop(i)
        return cupyx.empty_pinned((max(int(size), 1),), np.uint8)

    def give(self, buffer):
        with self._lock:
            if len(self._free) < self._keep:
                self._free.append(buffer)


class Ticket:
    """A copy on its way from the card."""

    def __init__(self, event, buffer, parts, pool):
        self._event, self._buffer, self._parts, self._pool, self._out = event, buffer, parts, pool, None
        self._lock = threading.Lock()

    @property
    def ready(self) -> bool:
        return self._out is not None or bool(self._event.done)

    def result(self, timeout=None) -> dict[str, np.ndarray]:
        """The arrays, once they are here.  Not to be called from a callback of the run itself."""
        import time
        until = None if timeout is None else time.monotonic() + timeout
        with self._lock:
            if self._out is None:
                while not self._event.done:
                    if until is not None and time.monotonic() > until:
                        raise TimeoutError("the card has not reached this copy yet")
                    time.sleep(0.0005)
                self._out = {name: self._buffer[at:at + n].view(dtype).reshape(shape).copy()
                             for name, (at, n, dtype, shape) in self._parts.items()}
                self._pool.give(self._buffer)
                self._buffer = None
        return self._out

    def release(self) -> None:
        """Give the memory back without looking at the copy."""
        with self._lock:
            if self._buffer is not None:
                self._event.synchronize()
                self._pool.give(self._buffer)
                self._buffer, self._out = None, {}
            elif self._out:
                self._out = {}


class Reader:
    """Copies of arrays on the card, made in the order of the work: ``queue`` returns at once.

    The copy holds the values the arrays have at the point of the call, whatever the model does with them afterwards.
    """

    def __init__(self):
        self._pool = Pinned()

    def queue(self, arrays) -> Ticket:
        import cupy as cp
        parts, at, whole = {}, 0, {}
        for name, a in arrays.items():
            a = cp.asarray(a)
            a = a if a.flags.c_contiguous else cp.ascontiguousarray(a)
            whole[name] = a
            parts[name] = (at, a.nbytes, a.dtype, a.shape)
            at += a.nbytes + (-a.nbytes) % 64
        buffer = self._pool.take(at)
        for name, a in whole.items():
            start, n, dtype, shape = parts[name]
            a.get(out=buffer[start:start + n].view(dtype).reshape(shape), blocking=False)
        event = cp.cuda.Event(disable_timing=True)
        event.record()
        return Ticket(event, buffer, parts, self._pool)


@dataclass
class Place:
    """Where a grid stands: the centre of its first cell in game metres, and its spacing."""

    east0_m: float
    north0_m: float
    spacing_m: float
    i0: int = 0                 # the first cell counted from the world's origin, in cells of this grid
    j0: int = 0


def height_law(low_m: float, high_m: float, levels: int) -> tuple[float, float, float]:
    """(z0, a, c) of z(k) = z0 + a k + c k^2: thin layers near the ground, thick ones aloft."""
    n = levels - 1
    a = 0.35 * (high_m - low_m) / n
    return float(low_m), float(a), float((high_m - low_m - a * n) / n ** 2)


class _Sums:
    """Precipitation sums of a grid as they were a while ago, for rates over at least ``LEAST_S`` of model time."""

    LEAST_S = 60.0

    def __init__(self):
        self.held = deque()         # (t, i0, j0, three planes on the card)

    def then(self, t, place, now):
        """The planes to take the difference to, and where their first cell lies seen from this grid."""
        import cupy as cp
        while self.held and self.held[-1][0] >= t:
            self.held.pop()
        while len(self.held) > 1 and self.held[1][0] <= t - self.LEAST_S:
            self.held.popleft()
        back = self.held[0] if self.held and self.held[0][0] <= t - self.LEAST_S else None
        if not self.held or t - self.held[-1][0] >= 0.5 * self.LEAST_S:
            self.held.append((t, place.i0, place.j0, cp.stack(now)))
        return back


class Packer:
    """Packs the two grids of a run into one block of bytes on the card and copies it out."""

    def __init__(self, frames: Frames, *, heights, ratio=3):
        self.frames, self.law_z, self.ratio = frames, height_law(*heights, frames.levels), ratio
        self._layout = None
        self._sums = {}
        self._pool = Pinned(keep=3)
        self._block = None
        self._tables = {}
        self.stamps = 0

    def set(self, frames: Frames, heights):
        self.frames, self._layout = frames, None
        self.law_z = height_law(*heights, frames.levels)

    def _plan(self, shapes, have):
        """Offsets of every array of a frame, and the header's entries."""
        entries, at, plan = [], 0, {}
        f = self.frames
        for grid, (nz, ny, nx) in shapes.items():
            off = np.full(len(GROUND), -1, np.int64)
            for name in f.ground:
                if name not in have[grid]:
                    continue
                e = _entry(name)
                off[_GROUND_CODE[name]] = at
                entries.append(dict(e, grid=grid, off=at))
                size = ny * nx * (1 if e["dtype"] == "u8" else 2)
                at += size + (-size) % 16
            volume = None
            if f.volume:
                stride = f.inner_stride if grid == "inner" else f.outer_stride
                box = (f.levels, (ny + stride - 1) // stride, (nx + stride - 1) // stride)
                volume = (at, stride, box)
                for name in f.volume:
                    entries.append(dict(_entry(name), grid=grid + "3", off=at))
                    at += math.prod(box)
            plan[grid] = (off, volume)
        return plan, entries, at

    @staticmethod
    def _laws():
        ground = np.zeros((len(GROUND), 2), np.float32)
        for i, (_, a, b, _, _) in enumerate(GROUND.values()):
            ground[i] = a, 1.0 / b
        volume = {}
        for name, (span, _) in VOLUME.items():
            volume[name] = ((255.0 / math.log(MASS_MAX), 1.0 / MASS_SCALE) if span is None
                            else (span[0], 255.0 / (span[1] - span[0])))
        return ground, volume

    def _pointers(self, node, land, back):
        """The kernels' table of addresses, sent anew only when an array has another address."""
        import cupy as cp
        slots, state = np.zeros(40, np.uint64), node.state
        driver = state.physics
        fields, rain = driver.fields, driver.microphysics
        put = lambda i, a: slots.__setitem__(i, 0 if a is None else a.data.ptr)
        for i, name in enumerate(("thp", "thb", "php", "phb", "p", "u", "v", "w", "qv", "qc", "qr", "qi", "qs", "qg", "nr")):
            put(i, getattr(state, name, None))
        for i, name in enumerate(("u10", "v10", "t2", "q2", "psfc", "tsk", "swdown", "snowh", "smois", "pblh"), 20):
            a = fields.get(name)
            put(i, a if a is not None and a.dtype == cp.float32 and a.flags.c_contiguous else None)
        put(30, land)
        for i, name in enumerate(("rainnc", "snownc", "graupelnc", None, None, None, "rainncv", "snowncv", "graupelncv"), 31):
            if name:
                put(i, getattr(rain, name, None))
        if back is not None:
            for i in range(3):
                put(34 + i, back[3][i])
        return slots

    @staticmethod
    def _present(slots) -> set:
        """The ground fields these arrays can give."""
        need = dict(tskin=25, rain=31, snow=31, ice=31, rain_sum=31, snow_depth=27, sun=26, soil_wet=28, land=30)
        return {name for name in GROUND if slots[need.get(name, 0)]}

    def queue(self, nodes, places, lands, *, t, dt):
        """Pack and copy.  ``nodes``, ``places`` and ``lands`` are by grid name.  Returns None when no buffer is free."""
        import cupy as cp
        from gpuwm.core.kernels import get_kernel
        from gpuwm.ensemble.severe import starts_from_lowest_level
        i32, f32 = np.int32, np.float32
        tables, spans = {}, {}
        for grid, node in nodes.items():
            rain = node.state.physics.microphysics
            now = [a if (a := getattr(rain, n, None)) is not None else cp.zeros_like(rain.rainnc)
                   for n in ("rainnc", "snownc", "graupelnc")]
            back = self._sums.setdefault(grid, _Sums()).then(t, places[grid], now)
            tables[grid] = self._pointers(node, lands[grid], back)
            place = places[grid]
            spans[grid] = (0.0, 0, 0) if back is None else (t - back[0], place.j0 - back[2], place.i0 - back[1])
        shapes = {grid: node.state.p.shape for grid, node in nodes.items()}
        have = {grid: self._present(s) for grid, s in tables.items()}
        key = (tuple(shapes.items()), tuple(sorted((g, tuple(sorted(h))) for g, h in have.items())))
        if self._layout is None or self._layout[0] != key:
            plan, entries, size = self._plan(shapes, have)
            ground_law, volume_law = self._laws()
            names = self.frames.volume
            on_card = dict(ground=cp.asarray(ground_law), codes=cp.asarray(np.array([_VOLUME_CODE[n] for n in names] or [0], np.int32)),
                           volume=cp.asarray(np.array([volume_law[n] for n in names] or [(0, 0)], np.float32)),
                           off={g: cp.asarray(p[0]) for g, p in plan.items()})
            self._block = None
            self._block = cp.empty(size, cp.uint8)
            self._layout = (key, plan, entries, size, on_card)
            self._tables = {}
        _, plan, entries, size, laws = self._layout
        z0, a, c = self.law_z
        grids = {}
        for grid, node in nodes.items():
            state, place = node.state, places[grid]
            nz, ny, nx = state.p.shape
            sent = self._tables.get(grid)
            if sent is None or not np.array_equal(sent[0], tables[grid]):
                sent = self._tables[grid] = (tables[grid], cp.asarray(tables[grid]))
            flags = i32(bool(getattr(state, "use_theta_m", 0))), i32(state.thb.ndim == 3)
            span, sj, si = spans[grid]
            get_kernel("live_frame", "live_ground")(((ny * nx + _BLOCK - 1) // _BLOCK,), (_BLOCK,), (
                sent[1], laws["off"][grid], laws["ground"], *flags, i32(nz), i32(ny), i32(nx), f32(place.spacing_m),
                f32(node.cfg.run.dt if dt is None else dt[grid]), f32(span), i32(sj), i32(si),
                i32(starts_from_lowest_level(place.spacing_m)), self._block))
            head = dict(nx=nx, ny=ny, d_m=place.spacing_m, east0_m=place.east0_m, north0_m=place.north0_m)
            grids[grid] = head
            if plan[grid][1] is not None:
                at, stride, (onz, ony, onx) = plan[grid][1]
                get_kernel("live_frame", "live_volume")(((ony * onx + _BLOCK - 1) // _BLOCK,), (_BLOCK,), (
                    sent[1], laws["codes"], laws["volume"], i32(len(self.frames.volume)), f32(z0), f32(a), f32(c), *flags,
                    i32(nz), i32(ny), i32(nx), i32(stride), i32(onz), i32(ony), i32(onx), self._block[at:]))
                shift = 0.5 * (stride - 1) * place.spacing_m
                grids[grid + "3"] = dict(nx=onx, ny=ony, nz=onz, d_m=stride * place.spacing_m, east0_m=place.east0_m + shift,
                                         north0_m=place.north0_m + shift, z=dict(z0_m=z0, a_m=a, c_m=c))
        buffer = self._pool.take(size)
        self._block.get(out=buffer[:size], blocking=False)
        event = cp.cuda.Event(disable_timing=True)
        event.record()
        return event, buffer, size, grids, entries

    def give(self, buffer):
        self._pool.give(buffer)

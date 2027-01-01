"""The ground a live run stands on, and the air it starts with.

Everything here is host arithmetic on small arrays, made when a run is built.
Positions are game metres: east and north of the world's origin, heights above
the sea.  Arrays are [north, east]; row 0 is the south edge.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import math

import numpy as np

METRES_PER_DEGREE = 111177.47
G, RD, CP, P0 = 9.81, 287.0, 1004.5, 1.0e5
KAPPA = RD / CP
VIRTUAL = 461.6 / 287.0

#: Class of the ground: (name, MODIS land use, soil, green %, soil moisture).
LAND = (
    ("water", 17, 14, 0.0, 1.0), ("grass", 10, 6, 60.0, 0.27), ("crops", 12, 6, 70.0, 0.29),
    ("forest", 5, 6, 80.0, 0.31), ("dry shrub", 7, 3, 25.0, 0.13), ("bare", 16, 3, 3.0, 0.08),
    ("wet", 11, 12, 70.0, 0.43), ("town", 13, 6, 15.0, 0.20), ("ice", 15, 16, 0.0, 0.30),
)
WATER, ICE = 0, 8


class World:
    """The ground: heights and what grows on it, from arrays, from a function, or both.

    ``heights`` (ny, nx) are metres above the sea; a cell at or below 0 with land 0 is water.  ``east0_m`` and
    ``north0_m`` are the centre of cell (0, 0).  ``source(east0_m, north0_m, nx, ny, spacing_m)`` gives a dict with
    ``heights`` and, if known, ``land`` (and ``soil_wet``, ``sea_c``, ``climate_c``) for any other rectangle, cell
    centres as asked; the session calls it on a thread of its own.  Without a source the ground beyond the arrays is
    the arrays' edge, carried on.
    """

    def __init__(self, heights=None, spacing_m=None, east0_m=0.0, north0_m=0.0, *, land=None, soil_wet=None, sea_c=None,
                 climate_c=None, latitude=45.0, longitude=0.0, source=None):
        if heights is None and source is None:
            raise ValueError("a World needs heights, a source function, or both")
        if not -85.0 <= float(latitude) <= 85.0:
            raise ValueError("latitude must lie between -85 and 85")
        self.latitude, self.longitude, self.source = float(latitude), float(longitude), source
        self.fields = {}
        if heights is not None:
            h = np.asarray(heights, np.float32)
            if h.ndim != 2 or min(h.shape) < 2 or not np.isfinite(h).all():
                raise ValueError("heights must be a finite (north, east) array")
            if not spacing_m or float(spacing_m) <= 0:
                raise ValueError("spacing_m must be given with heights")
            self.spacing_m, self.east0_m, self.north0_m = float(spacing_m), float(east0_m), float(north0_m)
            self.fields["heights"] = h
            for name, value in (("land", land), ("soil_wet", soil_wet), ("sea_c", sea_c), ("climate_c", climate_c)):
                if value is not None:
                    value = np.broadcast_to(np.asarray(value, np.uint8 if name == "land" else np.float32), h.shape)
                    self.fields[name] = value

    def lat_lon(self, east_m, north_m):
        """Labels for the sun: a flat world laid on the globe at its origin."""
        lat = self.latitude + np.asarray(north_m, float) / METRES_PER_DEGREE
        lon = self.longitude + np.asarray(east_m, float) / (METRES_PER_DEGREE * math.cos(math.radians(self.latitude)))
        return np.clip(lat, -89.0, 89.0), (lon + 180.0) % 360.0 - 180.0

    def covers(self, east0, north0, nx, ny, d) -> bool:
        h = self.fields.get("heights")
        if h is None:
            return False
        s = self.spacing_m
        return (east0 >= self.east0_m - s and north0 >= self.north0_m - s
                and east0 + (nx - 1) * d <= self.east0_m + h.shape[1] * s
                and north0 + (ny - 1) * d <= self.north0_m + h.shape[0] * s)

    def sample(self, east0_m, north0_m, nx, ny, spacing_m) -> dict:
        """The ground at the centres of a rectangle of cells."""
        if self.source is not None and not self.covers(east0_m, north0_m, nx, ny, spacing_m):
            got = {k: np.asarray(v) for k, v in dict(self.source(float(east0_m), float(north0_m), int(nx), int(ny),
                                                                 float(spacing_m))).items() if v is not None}
            if got.get("heights") is None or got["heights"].shape != (ny, nx):
                raise ValueError(f"the world's source gave no (ny, nx) = ({ny}, {nx}) heights")
            if not np.isfinite(got["heights"]).all():
                raise ValueError("the world's source gave heights that are not numbers")
            return got
        h = self.fields["heights"]
        x = (east0_m + np.arange(nx) * spacing_m - self.east0_m) / self.spacing_m
        y = (north0_m + np.arange(ny) * spacing_m - self.north0_m) / self.spacing_m
        x, y = np.clip(x, 0, h.shape[1] - 1), np.clip(y, 0, h.shape[0] - 1)
        out = {}
        for name, a in self.fields.items():
            if name == "land":
                out[name] = a[np.rint(y).astype(int)[:, None], np.rint(x).astype(int)[None]]
            else:
                a = _coarsened(a, spacing_m / self.spacing_m)
                i = np.minimum(x.astype(int), h.shape[1] - 2); j = np.minimum(y.astype(int), h.shape[0] - 2)
                fx, fy = (x - i)[None], (y - j)[:, None]
                g = lambda dj, di: a[(j + dj)[:, None], (i + di)[None]]
                out[name] = ((1 - fy) * ((1 - fx) * g(0, 0) + fx * g(0, 1)) + fy * ((1 - fx) * g(1, 0) + fx * g(1, 1))).astype(np.float32)
        return out


def _coarsened(a, ratio):
    """A running mean as wide as the coarser cells, so that a sample stands for its cell."""
    n = int(round(ratio))
    if n < 2:
        return a
    n += 1 - n % 2
    pad = n // 2
    for axis in (0, 1):
        width = [(0, 0), (0, 0)]; width[axis] = (pad + 1, pad)
        c = np.cumsum(np.pad(a, width, mode="edge"), axis=axis, dtype=np.float64)
        a = ((np.take(c, range(n, c.shape[axis]), axis) - np.take(c, range(0, c.shape[axis] - n), axis)) / n).astype(np.float32)
    return a


def _noise(x, y, cell, seed):
    """Smooth value noise in 0..1 with one node per ``cell`` metres, the same everywhere for the same seed."""
    fx, fy = x / cell, y / cell
    i, j = np.floor(fx).astype(np.int64), np.floor(fy).astype(np.int64)
    tx, ty = fx - i, fy - j
    tx, ty = tx * tx * (3 - 2 * tx), ty * ty * (3 - 2 * ty)

    def node(a, b):
        h = (a * 374761393 + b * 668265263 + int(seed) * 2147483647) & 0xFFFFFFFF
        h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
        return ((h ^ (h >> 16)) & 0xFFFFFF) / 16777215.0

    return (1 - ty) * ((1 - tx) * node(i, j) + tx * node(i + 1, j)) + ty * ((1 - tx) * node(i, j + 1) + tx * node(i + 1, j + 1))


def hills(seed=0, *, latitude=45.0, longitude=0.0, high_m=1800.0) -> World:
    """A world without an end for trying things out: plains, a mountain range every 60 km or so, lakes and woods."""

    def broadly(x, y):
        return 0.65 * _noise(x, y, 42e3, seed) + 0.35 * _noise(x, y, 17e3, seed + 1)

    # A player starts at the origin: where that lies in a lake, the origin is put further east, on land.
    near = np.arange(-4000.0, 4001.0, 500.0)
    moved = next(k * 10e3 for k in range(1000) if broadly(*np.meshgrid(near + k * 10e3, near)).min() >= 0.27)

    def source(east0, north0, nx, ny, d):
        x, y = np.meshgrid(moved + east0 + np.arange(nx) * d, north0 + np.arange(ny) * d)
        broad = broadly(x, y)
        ridge = 1.0 - np.abs(2.0 * _noise(x, y, 9e3, seed + 2) - 1.0)
        fine = _noise(x, y, 3e3, seed + 3)
        up = np.clip((broad - 0.45) / 0.4, 0.0, 1.0) ** 1.5
        h = 60.0 + 260.0 * (broad - 0.3) + high_m * up * (0.45 + 0.4 * ridge + 0.15 * fine) + 40.0 * (fine - 0.5)
        lake = broad < 0.27
        h = np.where(lake, 0.0, np.maximum(h, 5.0))
        green = _noise(x, y, 6e3, seed + 4)
        land = np.where(green > 0.55, 3, np.where(green > 0.35, 1, 2))
        land = np.where(h > 1500.0, 5, land)
        return dict(heights=h.astype(np.float32), land=np.where(lake, WATER, land).astype(np.uint8))

    return World(source=source, latitude=latitude, longitude=longitude)


def flat(height_m=100.0, *, land=1, latitude=45.0, longitude=0.0) -> World:
    """An even plain without an end."""

    def source(east0, north0, nx, ny, d):
        return dict(heights=np.full((ny, nx), height_m, np.float32), land=np.full((ny, nx), land, np.uint8))

    return World(source=source, latitude=latitude, longitude=longitude)


class Ground:
    """The ground under one outer domain, at the inner spacing, and what is taken from it for both grids.

    A cell's height is the same whatever domain asks for it: samples stand at multiples of the spacing and the smoothing
    reads a fixed rim around them.  So a domain that is set anew elsewhere has the same ground where the old one stood,
    to the last bit, and its columns can be carried over as they are.
    """

    RATIO = 3
    RIM = 6                      # outer cells read around the domain for the smoothing
    STEEP = 0.6

    def __init__(self, world: World, west_m: float, south_m: float, n: int, spacing_m: float, sampled=None):
        self.world, self.west_m, self.south_m = world, float(west_m), float(south_m)
        self.n, self.spacing_m = int(n), float(spacing_m)
        d, m = self.spacing_m / self.RATIO, (self.n + 2 * self.RIM) * self.RATIO
        raw = sampled if sampled is not None else world.sample(
            self.west_m - self.RIM * self.spacing_m + 0.5 * d, self.south_m - self.RIM * self.spacing_m + 0.5 * d, m, m, d)
        self.raw = {k: np.asarray(v) for k, v in raw.items()}
        h = self.raw["heights"].astype(np.float64)
        for name, a in self.raw.items():
            if a.shape != h.shape:
                raise ValueError(f"the world gave {name!r} with the shape {a.shape}; its heights have {h.shape}")
        land = self.raw.get("land")
        if land is not None and not ((land >= 0) & (land < len(LAND))).all():
            raise ValueError(f"the world's 'land' holds classes from 0 to {len(LAND) - 1}, got {land.min()} to {land.max()}")
        land = (np.where(h <= 0.0, WATER, 1) if land is None else land).astype(np.uint8)
        water = land == WATER
        h = np.where(water, np.maximum(h, 0.0), np.maximum(h, 0.5))
        h = _smooth(h, d, self.STEEP)
        crop = slice(self.RIM * self.RATIO, -self.RIM * self.RATIO)
        self.fine = self._surface({**self.raw, "heights": np.clip(h, 0.0, 9000.0), "land": land}, crop)
        three = lambda a: a.reshape(self.n, self.RATIO, self.n, self.RATIO)
        self.coarse = {}
        for name, a in self.fine.items():
            if name in ("land",):
                counts = np.stack([(three(a) == c).sum(axis=(1, 3)) for c in range(len(LAND))])
                self.coarse[name] = counts.argmax(axis=0).astype(np.uint8)
            else:
                self.coarse[name] = three(a).mean(axis=(1, 3))

    @staticmethod
    def _surface(raw, crop):
        out = dict(heights=raw["heights"][crop, crop], land=raw["land"][crop, crop])
        table = np.array([row[4] for row in LAND])
        wet = raw.get("soil_wet")
        out["soil_wet"] = table[out["land"]] if wet is None else np.clip(np.asarray(wet)[crop, crop] * 0.45, 0.03, 0.46)
        for name in ("sea_c", "climate_c"):
            if raw.get(name) is not None:
                out[name] = np.asarray(raw[name], np.float64)[crop, crop]
        return out

    def window(self, i0: int, j0: int, n: int) -> dict:
        """The inner cells of a nest of ``n`` cells whose first outer cell is (i0, j0), 0-based."""
        j, i = slice(j0 * self.RATIO, j0 * self.RATIO + n), slice(i0 * self.RATIO, i0 * self.RATIO + n)
        return {k: a[j, i] for k, a in self.fine.items()}

    def shifted(self, di: int, dj: int, sample=None) -> "Ground":
        """The ground of the domain ``di`` cells further east and ``dj`` further north; only the new strips are asked for."""
        sample = sample or self.world.sample
        d, r = self.spacing_m / self.RATIO, self.RATIO
        m = (self.n + 2 * self.RIM) * r
        west, south = self.west_m + di * self.spacing_m, self.south_m + dj * self.spacing_m
        x0, y0 = west - self.RIM * self.spacing_m + 0.5 * d, south - self.RIM * self.spacing_m + 0.5 * d
        si, sj = di * r, dj * r
        if abs(si) >= m or abs(sj) >= m:
            return Ground(self.world, west, south, self.n, self.spacing_m, sample(x0, y0, m, m, d))
        new = {k: np.empty((m, m), v.dtype) for k, v in self.raw.items()}
        keep = lambda s: (slice(max(0, -s), m - max(0, s)), slice(max(0, s), m - max(0, -s)))   # into the new, out of the old
        (tj, fj), (ti, fi) = keep(sj), keep(si)
        for k in new:
            new[k][tj, ti] = self.raw[k][fj, fi]
        strips = []
        if si:
            strips.append((slice(m - si, m) if si > 0 else slice(0, -si), slice(0, m)))
        if sj:
            strips.append((ti, slice(m - sj, m) if sj > 0 else slice(0, -sj)))
        for ci, cj in strips:
            got = sample(x0 + ci.start * d, y0 + cj.start * d, ci.stop - ci.start, cj.stop - cj.start, d)
            for k in new:
                if k not in got:
                    raise ValueError(f"the world's source gave {k!r} before and leaves it out now")
                new[k][cj, ci] = got[k]
        return Ground(self.world, west, south, self.n, self.spacing_m, new)


def _smooth(h, d, steep):
    """Two light passes everywhere and more where a slope is too steep for the grid; every value reads a fixed rim."""

    def once(a):
        p = np.pad(a, 1, mode="edge")
        return 0.5 * a + 0.125 * (p[1:-1, 2:] + p[1:-1, :-2] + p[2:, 1:-1] + p[:-2, 1:-1])

    def wide(a):
        p = np.pad(a, 1, mode="edge")
        p = (p[2:] + p[1:-1] + p[:-2]) / 3.0
        return (p[:, 2:] + p[:, 1:-1] + p[:, :-2]) / 3.0

    h = once(once(h))
    for _ in range(14):
        p = np.pad(h, 1, mode="edge")
        rise = np.maximum(np.maximum(np.abs(p[1:-1, 2:] - h), np.abs(p[1:-1, :-2] - h)),
                          np.maximum(np.abs(p[2:, 1:-1] - h), np.abs(p[:-2, 1:-1] - h))) / d
        h = np.where(rise > steep, wide(h), h)
    return h


# ---------------------------------------------------------------------- air

Z = np.concatenate([np.arange(0.0, 3000.0, 100.0), np.arange(3000.0, 20001.0, 250.0)])


def saturation(t, p):
    """Vapour mixing ratio at saturation over water (Bolton), kg/kg."""
    es = np.minimum(611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65)), 0.5 * p)
    return 0.622 * es / (p - es)


@dataclass(frozen=True)
class Column:
    """Air over the sea: heights, dry potential temperature, vapour, wind, and the dry surface pressure."""

    theta: np.ndarray
    qv: np.ndarray
    u: np.ndarray
    v: np.ndarray
    p_surf: float
    z: np.ndarray = field(default_factory=lambda: Z)

    def pressure(self):
        """(full pressure, dry pressure) at ``z``.  The dry one starts at ``p_surf`` on the sea."""
        z, th, q = self.z, self.theta, self.qv
        mid = lambda a: 0.5 * (a[1:] + a[:-1])
        warm, share = mid(th * (1 + VIRTUAL * q) / (1 + q)), 1.0 / (1.0 + mid(q))
        cooler = np.concatenate([[0.0], np.cumsum(G * np.diff(z) / (CP * warm))])
        full = self.p_surf
        for _ in range(6):
            p = P0 * np.maximum((full / P0) ** KAPPA - cooler, 0.02) ** (1 / KAPPA)
            fall = p[:-1] - p[1:]
            full = self.p_surf + float((fall * (1.0 - share)).sum())        # the weight of the vapour comes on top
        return p, self.p_surf - np.concatenate([[0.0], np.cumsum(fall * share)])

    def temperature(self):
        return self.theta * (self.pressure()[0] / P0) ** KAPPA

    def at(self, name, z):
        return np.interp(z, self.z, getattr(self, name))

    def with_(self, **changes) -> "Column":
        return Column(**{**{k: getattr(self, k) for k in ("theta", "qv", "u", "v", "p_surf", "z")}, **changes})


#: What :class:`Weather` knows.  t: K at the sea; lapse: (height, K/km) from there up; rh: (height, share);
#: wind: (height, east, north) m/s; lift: m/s at 5 km for as long as the run lasts; storms: bubbles put in at the start.
_KINDS = {
    "fair": dict(t=294.0, lapse=((0, 9.0), (1200, 9.3), (1500, 2.0), (2000, 6.3), (11000, 6.6), (12000, 0.0)),
                 rh=((0, 0.57), (1300, 0.78), (1800, 0.42), (12000, 0.20), (20000, 0.05)),
                 wind=((0, 3, 1), (3000, 7, 1), (10000, 16, 0))),
    "summer_storms": dict(t=301.0, lapse=((0, 9.0), (1000, 9.2), (1300, 5.0), (2500, 7.0), (6000, 7.4), (11500, 7.0), (12300, 0.0)),
                          rh=((0, 0.63), (1100, 0.87), (2500, 0.66), (6000, 0.50), (12000, 0.35), (20000, 0.05)),
                          wind=((0, 2, 3), (1000, 5, 5), (6000, 13, 5), (12000, 20, 4)), storms="few"),
    "supercell": dict(t=301.5, lapse=((0, 8.8), (1100, 8.8), (1400, 3.5), (2000, 7.2), (6000, 7.8), (11500, 7.2), (12300, 0.0)),
                      rh=((0, 0.68), (1100, 0.90), (1800, 0.68), (4000, 0.54), (12000, 0.30), (20000, 0.05)),
                      wind=((0, -4, 3), (500, -2, 9), (1500, 6, 12), (3000, 14, 11), (6000, 26, 9), (12000, 36, 8)), storms="one"),
    "squall_line": dict(t=302.0, lapse=((0, 9.0), (1100, 8.8), (1400, 4.5), (2500, 7.2), (11500, 7.3), (12300, 0.0)),
                        rh=((0, 0.68), (1100, 0.90), (2500, 0.70), (6000, 0.52), (12000, 0.35), (20000, 0.05)),
                        wind=((0, -8, 1), (2500, 9, 2), (6000, 12, 2), (12000, 16, 2)), storms="line"),
    "rain": dict(t=286.0, lapse=((0, 6.2), (9500, 6.4), (10500, 0.0)),
                 rh=((0, 0.92), (6000, 0.93), (8500, 0.75), (11000, 0.30), (20000, 0.05)),
                 wind=((0, 4, 4), (1500, 9, 6), (10000, 24, 6)), lift=0.05),
    "winter_snow": dict(t=271.0, lapse=((0, 5.6), (8500, 6.2), (9500, 0.0)),
                        rh=((0, 0.94), (5500, 0.96), (8000, 0.75), (10000, 0.30), (20000, 0.05)),
                        wind=((0, 3, -4), (1500, 7, -7), (9000, 22, -6)), lift=0.1),
    "tropical": dict(t=302.5, lapse=((0, 9.0), (600, 6.4), (5000, 5.6), (14500, 7.2), (16000, 0.0)),
                     rh=((0, 0.80), (600, 0.92), (3000, 0.80), (7000, 0.60), (13000, 0.50), (20000, 0.05)),
                     wind=((0, -5, 1), (3000, -7, 1), (12000, -2, 0))),
    "desert": dict(t=313.0, lapse=((0, 9.6), (3300, 9.4), (3700, 3.0), (11500, 6.8), (12300, 0.0)),
                   rh=((0, 0.12), (3300, 0.40), (4500, 0.18), (12000, 0.15), (20000, 0.05)),
                   wind=((0, 3, 1), (3500, 6, 2), (12000, 18, 2))),
}


def kinds() -> tuple[str, ...]:
    """The kinds of weather :class:`Weather` can start with."""
    return tuple(_KINDS)


class Weather:
    """The air a run starts with, and the date that sets the sun.

    ``when`` is UTC.  ``profile`` replaces the kind's column: a dict with ``z_m`` (heights above the sea, rising),
    ``theta_k``, ``rh`` (0..1) or ``qv`` (kg/kg), ``u``, ``v`` (m/s) and ``p_surf_pa``.
    """

    def __init__(self, kind="summer_storms", *, when="2026-07-01T12:00Z", profile=None, seed=0):
        if kind not in _KINDS:
            raise ValueError(f"unknown kind of weather {kind!r}; there are {', '.join(_KINDS)}")
        self.kind, self.seed = kind, int(seed)
        moment = when if isinstance(when, datetime) else datetime.fromisoformat(str(when).replace("Z", "+00:00"))
        self.when = (moment.astimezone(timezone.utc) if moment.tzinfo else moment).replace(tzinfo=None, microsecond=0)
        self.lift_ms = float(_KINDS[kind].get("lift", 0.0))
        self.storms = _KINDS[kind].get("storms")
        self.column = self._made(_KINDS[kind]) if profile is None else self._given(dict(profile))

    @staticmethod
    def _made(row) -> Column:
        at = np.array([r[0] for r in row["lapse"]], float); rate = np.array([r[1] for r in row["lapse"]], float) * 1e-3
        lapse = rate[np.searchsorted(at, 0.5 * (Z[1:] + Z[:-1]), side="right") - 1]
        t = row["t"] - np.concatenate([[0.0], np.cumsum(lapse * np.diff(Z))])
        p_surf = 101000.0
        rho = np.concatenate([[0.0], np.cumsum(G * np.diff(Z) / (RD * 0.5 * (t[1:] + t[:-1])))])
        p = p_surf * np.exp(-rho)
        rh = np.interp(Z, [r[0] for r in row["rh"]], [r[1] for r in row["rh"]])
        qv = np.maximum(rh * saturation(t, p), 2e-6)
        wind = np.array(row["wind"], float)
        return Column(t * (P0 / p) ** KAPPA, qv, np.interp(Z, wind[:, 0], wind[:, 1]), np.interp(Z, wind[:, 0], wind[:, 2]), p_surf)

    @staticmethod
    def _given(row) -> Column:
        z = np.asarray(row["z_m"], float)
        if z.ndim != 1 or z.size < 3 or not (np.diff(z) > 0).all():
            raise ValueError("profile['z_m'] must be a rising list of heights above the sea")
        read = lambda k: np.interp(Z, z, np.broadcast_to(np.asarray(row[k], float), z.shape))
        theta, p_surf = read("theta_k"), float(row.get("p_surf_pa", 101000.0))
        base = Column(theta, np.zeros_like(Z), theta * 0, theta * 0, p_surf)
        p = base.pressure()[0]
        if "qv" in row:
            qv = np.maximum(read("qv"), 1e-7)
        else:
            qv = np.maximum(np.clip(read("rh"), 0.0, 1.05) * saturation(theta * (p / P0) ** KAPPA, p), 1e-7)
        return Column(theta, qv, read("u"), read("v"), p_surf)

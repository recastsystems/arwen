"""The air of a live run on the card: starting columns, open edges, steering, bubbles.

The host works out numbers per level; the fields are written by ``live_air.cu``.
"""
from __future__ import annotations

import math

import numpy as np

from gpuwm.live.world import Column, G, VIRTUAL, Z

SIDES = ("west", "east", "south", "north")
_BLOCK = 128


def _launch(name, threads, args):
    from gpuwm.core.kernels import get_kernel
    get_kernel("live_air", name)(((int(threads) + _BLOCK - 1) // _BLOCK,), (_BLOCK,), args)


def _shape(state):
    return tuple(int(n) for n in state.p.shape)


def _coordinate(state):
    """The vertical coordinate as the kernels read it: ten rows of nz + 1 doubles."""
    import cupy as cp
    held = getattr(state, "_live_coordinate", None)
    if held is None:
        nz = _shape(state)[0]
        rows = np.zeros((10, nz + 1))
        for row, name in zip(rows, ("c1h", "c2h", "c3h", "c4h", "rdnw", "rdn", "c1f", "c2f", "c3f", "c4f")):
            value = np.asarray(cp.asnumpy(getattr(state, name)), np.float64).ravel()
            row[:value.size] = value
        held = state._live_coordinate = cp.asarray(rows)
    return held


def _flags(state):
    return np.int32(bool(getattr(state, "use_theta_m", 0))), np.int32(state.thb.ndim == 3)


def table(target: Column, base: Column) -> np.ndarray:
    """What :func:`fill` and the edges read: height, dry potential temperature, vapour, and how much more dry air
    stands over a height than in ``base``, the dry column the model's base state was made of."""
    return np.stack([target.z, target.theta, target.qv, target.pressure()[1] - base.pressure()[1]])


def fill(state, air, *, hypsometric_opt=1) -> None:
    """Give every column the air of ``air`` (:func:`table`), in balance over its own ground."""
    import cupy as cp
    nz, ny, nx = _shape(state)
    air = cp.asarray(air)
    _launch("live_column", ny * nx, (
        _coordinate(state), air, np.int32(air.shape[1]), np.float64(state.p_top), np.int32(hypsometric_opt),
        *_flags(state), np.int32(0), state.thb, state.phb, state.mub2d, state.thp, state.qv, state.php, state.mup,
        np.int32(nz), np.int32(ny), np.int32(nx)))


def balance(state, *, hypsometric_opt=1) -> None:
    """Heights that hold every column of ``state`` up as it is: its temperature, vapour and mass stay."""
    nz, ny, nx = _shape(state)
    _launch("live_column", ny * nx, (
        _coordinate(state), state.thp, np.int32(2), np.float64(state.p_top), np.int32(hypsometric_opt),
        *_flags(state), np.int32(1), state.thb, state.phb, state.mub2d, state.thp, state.qv, state.php, state.mup,
        np.int32(nz), np.int32(ny), np.int32(nx)))


def bubble(state, *, first_east, first_north, spacing_m, east_m, north_m, radius_m, height_m, depth_m, kelvin,
           keep_humidity=True) -> None:
    """Warm (or cool) an ellipsoid of air; its relative humidity stays when ``keep_humidity``."""
    nz, ny, nx = _shape(state)
    f = np.float32
    # Relative to the first cell: a float is too coarse for places far from the world's origin.
    _launch("live_bubble", ny * nx, (
        state.thp, state.thb, state.php, state.phb, state.qv, state.p, f(0), f(0), f(spacing_m), f(east_m - first_east),
        f(north_m - first_north), f(radius_m), f(height_m), f(depth_m), f(kelvin), np.int32(bool(keep_humidity)),
        *_flags(state), np.int32(nz), np.int32(ny), np.int32(nx)))


def steer(state, add) -> None:
    """Add (5, nz) numbers per level: east wind, north wind, dry potential temperature, factor and sum for vapour."""
    import cupy as cp
    nz, ny, nx = _shape(state)
    _launch("live_steer", (ny + 1) * (nx + 1), (
        cp.asarray(np.asarray(add, np.float32)), state.thp, state.thb, state.qv, state.u, state.v, *_flags(state),
        np.int32(nz), np.int32(ny), np.int32(nx)))


SEGMENTS = 64
MEANS = ("theta", "qv", "u", "v", "z", "mup")


def queue_means(state, out, near, far) -> None:
    """Sums over the cells ``near`` <= distance to the edge < ``far``; ``out`` is (7, nz, SEGMENTS) on the card."""
    nz, ny, nx = _shape(state)
    _launch("live_mean", nz * SEGMENTS, (
        state.thp, state.thb, state.php, state.phb, state.u, state.v, state.qv, state.mup, *_flags(state),
        np.int32(near), np.int32(far), np.int32(SEGMENTS), np.int32(nz), np.int32(ny), np.int32(nx), out))


def means(sums) -> dict[str, np.ndarray]:
    """Level means out of what :func:`queue_means` left."""
    total = np.asarray(sums, np.float64).sum(axis=2)
    return {name: total[i] / np.maximum(total[6], 1.0) for i, name in enumerate(MEANS)}


class OpenEdges:
    """The outer domain's open sides: tables on the card, written anew while the model runs.

    Every refresh gives the edges the air of one column, each edge column in balance over its own ground, and a wind
    that brings in as much air on one side as it takes out on the other, whatever the ground does to the depth of the air.
    """

    def __init__(self, state, cfg, base: Column):
        import cupy as cp
        self.state, self.cfg, self.base = state, cfg, base
        self.width = int(cfg.spec_bdy_width)
        nz, ny, nx = _shape(state)
        w = self.width
        self.shapes = {}
        for side in SIDES:
            flat = side in ("west", "east")
            plane = lambda n, up=0, right=0: (n, ny + up, w) if flat else (n, w, nx + right)
            self.shapes[side] = dict(u=plane(nz, 0, 0 if flat else 1), v=plane(nz, 1 if flat else 0), theta=plane(nz),
                                     phi=plane(nz + 1), mu=plane(1), qv=plane(nz))
        size = sum(math.prod(s) for fields in self.shapes.values() for s in fields.values())
        self._views = self._cut(cp.zeros(size, cp.float32))
        mub = cp.asnumpy(state.mub2d).astype(np.float64)
        rim = (mub[:, 0], mub[:, -1], mub[0], mub[-1])
        c1h, c2h = (cp.asnumpy(getattr(state, n)).astype(np.float64) for n in ("c1h", "c2h"))
        mass = np.stack([c1h * a.mean() + c2h for a in rim])                 # (side, level): the depth of the air there
        #: What the wind across a side is multiplied by, so that the four sides together leave the mass as it is.
        self.across = np.stack([mass[:2].mean(axis=0) / mass[0], mass[:2].mean(axis=0) / mass[1],
                                mass[2:].mean(axis=0) / mass[2], mass[2:].mean(axis=0) / mass[3]])
        self.attached = False

    def _cut(self, packed):
        out, at = {}, 0
        for side, fields in self.shapes.items():
            out[side] = {}
            for name, shape in fields.items():
                n = math.prod(shape)
                out[side][name] = packed[at:at + n].reshape(shape)
                at += n
        return out

    def _write(self, views, column: Column, u, v):
        import cupy as cp
        state = self.state
        nz, ny, nx = _shape(state)
        air = cp.asarray(table(column, self.base))
        wind = np.stack([np.stack([np.asarray(u), np.asarray(v)])] * 4)      # (side, component, level)
        wind[0, 0] *= self.across[0]; wind[1, 0] *= self.across[1]
        wind[2, 1] *= self.across[2]; wind[3, 1] *= self.across[3]
        wind = cp.asarray(wind)
        for number, side in enumerate(SIDES):
            t = views[side]
            _launch("live_edge", ((ny if number < 2 else nx) + 1) * self.width, (
                _coordinate(state), air, wind[number], np.int32(air.shape[1]), np.float64(state.p_top),
                np.int32(self.cfg.hypsometric_opt), *_flags(state), np.int32(number), np.int32(self.width),
                state.thb, state.phb, state.mub2d, t["u"], t["v"], t["theta"], t["phi"], t["mu"], t["qv"],
                np.int32(nz), np.int32(ny), np.int32(nx)))

    def refresh(self, now_s: float, column: Column, u, v, *, over_s: float) -> None:
        """From ``now_s`` (the state's clock) on the edges go from the air they have to this air, in ``over_s`` seconds."""
        from gpuwm.live.parts import refresh_edges
        self._write(self._views, column, u, v)
        refresh_edges(self.state, None if self.attached else self._views, self._views, start_s=now_s, end_s=now_s + over_s,
                      width=self.width, spec_zone=self.cfg.spec_zone, relax_zone=self.cfg.relax_zone)
        self.attached = True


class Steering:
    """Where the air is wanted to go, in model time: offsets from the starting column that change at a steady rate."""

    def __init__(self, start: Column, lift_ms: float = 0.0):
        self.start = start
        self.t0 = self.t1 = 0.0
        self._from = self._to = self._numbers(None, 0.0, 1.0, lift_ms)
        self.follow = True

    def _numbers(self, wind, warmer, moister, lift):
        n = self.start.z.size
        if wind is None:
            u = v = np.zeros(n)
        elif len(wind) == 3:
            z, east, north = (np.asarray(a, float) for a in wind)
            if z.ndim != 1 or z.size < 2 or not (np.diff(z) > 0).all():
                raise ValueError("the heights of a steered wind must rise")
            u, v = np.interp(self.start.z, z, east), np.interp(self.start.z, z, north)
        else:
            u, v = np.full(n, float(wind[0])), np.full(n, float(wind[1]))
        out = np.stack([u, v, np.full(n, float(warmer)), np.full(n, math.log(float(moister))), np.full(n, float(lift))])
        if not np.isfinite(out).all():
            raise ValueError("steering takes finite numbers")
        return out

    def aim(self, now_s, *, wind=None, warmer_k=None, moister=None, lift_ms=None, edges=None, over_s=1800.0):
        """Set new targets; what is left out keeps the target it has."""
        if wind is not None and max(np.max(np.abs(np.asarray(a, float))) for a in tuple(wind)[-2:]) > 60.0:
            raise ValueError("a steered wind may differ from the start by at most 60 m/s")
        if warmer_k is not None and abs(warmer_k) > 25.0:
            raise ValueError("warmer_k may be at most 25 K either way")
        if moister is not None and not 0.05 <= moister <= 4.0:
            raise ValueError("moister is a factor between 0.05 and 4")
        if lift_ms is not None and abs(lift_ms) > 0.5:
            raise ValueError("lift_ms may be at most 0.5 m/s either way")
        if edges not in (None, "follow", "hold"):
            raise ValueError("edges is 'follow' or 'hold'")
        fresh = self._numbers(wind, warmer_k or 0.0, 1.0 if moister is None else moister, lift_ms or 0.0)
        now, to = self.at(now_s), self._to.copy()
        for rows, given in ((slice(0, 2), wind), (slice(2, 3), warmer_k), (slice(3, 4), moister), (slice(4, 5), lift_ms)):
            if given is not None:
                to[rows] = fresh[rows]
        self._from, self._to, self.t0, self.t1 = now, to, float(now_s), float(now_s) + max(float(over_s), 1.0)
        if edges is not None:
            self.follow = edges == "follow"

    def get_state(self) -> dict:
        """What a save keeps of it."""
        return dict(t0=self.t0, t1=self.t1, first=self._from.tolist(), last=self._to.tolist(), follow=self.follow)

    def set_state(self, state) -> None:
        self.t0, self.t1, self.follow = float(state["t0"]), float(state["t1"]), bool(state["follow"])
        self._from, self._to = np.asarray(state["first"], float), np.asarray(state["last"], float)

    def at(self, t) -> np.ndarray:
        """East wind, north wind, warmth, log of the vapour factor and lift, against the start, at ``start.z``."""
        share = 1.0 if self.t1 <= self.t0 else min(max((t - self.t0) / (self.t1 - self.t0), 0.0), 1.0)
        return self._from + (self._to - self._from) * share

    def column(self, t) -> Column:
        """The starting column with the offsets of now."""
        o = self.at(t); s = self.start
        return s.with_(theta=s.theta + o[2], qv=np.minimum(s.qv * np.exp(o[3]), 0.04), u=s.u + o[0], v=s.v + o[1])

    def between(self, t0, t1, mean) -> np.ndarray | None:
        """What :func:`steer` adds for the time from ``t0`` to ``t1``; ``mean`` is the domain's own column (:func:`means`)."""
        a, b = self.at(t0), self.at(t1)
        change, lift = b - a, 0.5 * (a[4] + b[4])
        if not change[:4].any() and not lift.any():
            return None
        z = mean["z"]
        at = lambda row: np.interp(z, self.start.z, row)
        add = np.zeros((5, z.size))
        add[0], add[1], add[2], add[3] = at(change[0]), at(change[1]), at(change[2]), np.exp(at(change[3]))
        w = at(lift) * np.sin(np.pi * np.clip((z - z[0]) / 10000.0, 0.0, 1.0))
        add[2] -= w * np.gradient(mean["theta"], z) * (t1 - t0)
        add[4] -= w * np.gradient(mean["qv"], z) * (t1 - t0)
        return add

    def edge_air(self, t, ring) -> tuple[Column, np.ndarray, np.ndarray]:
        """The column the edges get, and the wind per level.

        ``edges="follow"``: mostly the air that is there, the mean of a ring just inside the edges, so that the day's
        warming comes in from outside too, pulled towards the steered column: strongly aloft, weakly near the ground.
        """
        want = self.column(t)
        if ring is None:
            return want, None, None
        z = ring["z"]
        pull = np.interp(z - z[0], [0.0, 1000.0, 3000.0], [0.12, 0.15, 0.5]) if self.follow else np.ones_like(z)
        wind_pull = np.interp(z - z[0], [0.0, 800.0, 3000.0], [0.1, 0.25, 0.5]) if self.follow else pull
        mix = lambda name, share: ring[name] + share * (np.interp(z, want.z, getattr(want, name)) - ring[name])
        u, v = mix("u", wind_pull), mix("v", wind_pull)
        if not self.follow:
            return want, u, v
        # On the column's own heights; above and below the model's layers the wanted column's shape goes on.
        back = lambda name, values: getattr(want, name) + np.interp(want.z, z, values - np.interp(z, want.z, getattr(want, name)))
        return want.with_(theta=back("theta", mix("theta", pull)), qv=np.maximum(back("qv", mix("qv", pull)), 1e-7)), u, v


__all__ = ["OpenEdges", "Steering", "balance", "bubble", "fill", "means", "queue_means", "steer", "table", "G", "VIRTUAL", "Z"]

"""Guards of the land surface for a run that must go on, such as a live one beside a game. All off unless asked for.

``GPUWM_SKIN_CAP_K=350``: skin and soil warmer than this are held at it, and colder than :data:`COLDEST` at that, after each call
of the land surface. Without it a column outside 150 to 400 K stops the run at the next health check. The first time it acts the
log says so once, with the place and the highest temperature met; :func:`limited` has the counts. A temperature that is not a
number is left as it is, and the run still stops.

``GPUWM_CALM_SUN_EXCHANGE=0.008``: sunlit land without snow keeps at least this heat exchange coefficient (m/s, in full from 400
W/m2 of sunshine, in proportion below) under the MM5 surface layer (``sf_sfclay_physics`` 1 and 91). See docs/public/SWITCHES.md for
what it does to the weather.

``GPUWM_ENERGY_SUMS=0``: the running sums of the radiation at the top and bottom of the air and of the surface heat fluxes (ACSWDNB,
ACHFX and the others) are neither kept nor written.

The work on fields is in kernels/surface_guards.cu; the counts come back without the run waiting for the card. The switches are read
when a domain's physics is built. Strict numerics and ``GPUWM_WRF_EXACT=1`` refuse all three.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

CAP_ENV = "GPUWM_SKIN_CAP_K"
EXCHANGE_ENV = "GPUWM_CALM_SUN_EXCHANGE"
SUMS_ENV = "GPUWM_ENERGY_SUMS"
#: Colder ground than this is held at it under a cap. The coldest air ever measured at the ground was 184 K.
COLDEST = 160.0
#: Launches between two copies of the counts.
LOOK_EVERY = 16
_THREADS = 256


def _exact() -> bool:
    from gpuwm import numerics
    from gpuwm.wrf_exact import ENABLED
    return bool(ENABLED) or numerics.peek() == "strict"


def _number(env: str, low: float, high: float):
    raw = os.environ.get(env, "").strip()
    if raw in ("", "0", "off"):
        return None
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if not low <= value <= high:
        raise ValueError(f"{env} takes a number from {low:g} to {high:g}, or 0 for off, got {raw!r}")
    if _exact():
        raise ValueError(f"{env} is refused under strict numerics and WRF-exact: those runs are WRF's surface word for word")
    return value


def skin_cap():
    """The warmest skin and soil may be (K), or None."""
    return _number(CAP_ENV, 320.0, 400.0)


def calm_sun_exchange():
    """The least heat exchange coefficient of sunlit land (m/s), or None."""
    return _number(EXCHANGE_ENV, 0.0005, 0.05)


def energy_sums() -> bool:
    """Whether the running energy sums are kept."""
    raw = os.environ.get(SUMS_ENV, "").strip().lower()
    if raw in ("", "1", "true", "yes", "on"):
        return True
    if raw not in ("0", "false", "no", "off"):
        raise ValueError(f"{SUMS_ENV} takes 1 or 0, got {raw!r}")
    if _exact():
        raise ValueError(f"{SUMS_ENV}=0 is refused under strict numerics and WRF-exact: WRF keeps these sums")
    return False


class _Counts:
    """The four words of surface_limits for one domain: on the card, and a copy that arrives while the run goes on."""

    def __init__(self, grid_id: int):
        import cupy as cp
        self.grid_id = grid_id
        self.card = cp.zeros(4, dtype=cp.uint32)
        self._memory = cp.cuda.alloc_pinned_memory(16)
        self._host = np.frombuffer(self._memory, np.uint32, 4)
        self._event = None
        self._calls = 0
        self.above = self.below = 0
        self.highest = 0.0
        self.column = None
        self._said = False

    def look(self, cap: float, shape) -> None:
        """Take the last copy if it is there, and start the next one now and then. Never waits."""
        import cupy as cp
        if self._event is not None:
            if not self._event.done:
                return
            self._event = None
            self._take(self._host.copy(), cap, shape)
        self._calls += 1
        if self._calls % LOOK_EVERY == 1:
            stream = cp.cuda.get_current_stream()
            self.card.data.copy_to_host_async(self._memory.ptr, 16, stream)
            self._event = stream.record()

    def _take(self, words, cap, shape):
        self.above, self.below = int(words[0]), int(words[1])
        if self.above:
            self.highest = float(words[2:3].view(np.float32)[0])
            self.column = tuple(int(v) for v in divmod(int(words[3]), int(shape[-1])))
        if self._said or not (self.above or self.below):
            return
        self._said = True
        where = f", at row {self.column[0]}, column {self.column[1]} among others" if self.above else ""
        what = f"{self.highest:.1f} K, held at {cap:g} K" if self.above else f"below {COLDEST:g} K, held at it"
        print(f"warning: d{self.grid_id:02d}: ground of {what}{where}. The run goes on; without {CAP_ENV} a run stops at "
              "400 K. This is said once.", file=sys.stderr, flush=True)


_COUNTS: dict = {}


def _counts(grid_id: int) -> _Counts:
    import cupy as cp
    key = (int(grid_id), int(cp.cuda.device.get_device_id()))
    if key not in _COUNTS:                     # one per domain for the process: a nest that moves goes on counting
        _COUNTS[key] = _Counts(int(grid_id))
    return _COUNTS[key]


def limited() -> dict:
    """What the cap did so far, by domain: columns held (each call counts), the highest temperature met and one place of it."""
    return {grid: dict(above=c.above, below=c.below, highest_k=c.highest, column=c.column)
            for (grid, _), c in sorted(_COUNTS.items())}


def _plain(array, size) -> bool:
    return array.dtype == np.float32 and array.flags.c_contiguous and array.size == size


def limit_ground(fields, cap: float, *, grid_id: int = 1) -> None:
    """Hold ``tsk`` and ``tslb`` inside :data:`COLDEST` and ``cap``: one launch."""
    from gpuwm.core.kernels import get_kernel
    tsk, tslb = fields["tsk"], fields["tslb"]
    n = int(tsk.size)
    if not (_plain(tsk, n) and _plain(tslb, n * int(tslb.shape[0]))):
        raise ValueError("the ground's temperatures must be contiguous float32 arrays")
    seen = _counts(grid_id)
    get_kernel("surface_guards", "surface_limits")(
        ((n + _THREADS - 1) // _THREADS,), (_THREADS,),
        (tsk, tslb, np.float32(COLDEST), np.float32(cap), np.int32(tslb.shape[0]), np.int32(n), seen.card))
    seen.look(cap, tsk.shape)


def keep_exchange(fields, least: float) -> None:
    """At least ``least`` m/s of heat exchange over sunlit land without snow: one launch."""
    from gpuwm.core.kernels import get_kernel
    names = ("swdown", "xland", "snow", "chs", "chs2", "cqs2")
    arrays = [fields.get(name) for name in names]
    if any(array is None for array in arrays):
        return                                 # no sunshine in this run, or no land surface that reads the coefficient
    n = int(arrays[0].size)
    if not all(_plain(array, n) for array in arrays):
        raise ValueError("the surface exchange coefficients must be contiguous float32 arrays")
    get_kernel("surface_guards", "calm_sun_exchange")(
        ((n + _THREADS - 1) // _THREADS,), (_THREADS,), (*arrays, np.float32(least), np.int32(n)))

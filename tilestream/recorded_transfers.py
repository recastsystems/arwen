"""Short copy lists for any suite, from a record of what its steps read and write.

:mod:`tilestream.step_record` holds, for each kind of step, which carriers the
step replaces before it reads them (``unread``), and which it does not take at
all: no kernel gets them and no line reads them (``untouched``).
From that, per step:

* up go all fields except the unread and the untouched ones;
* down come all fields except the untouched ones and, when nobody reads the
  store before the next step, those the next step replaces.

What stays on the card is thus only what a step does not write.  A field that a
recorded step left with the values it had proves nothing: a kernel may have
written the same numbers, and another place, season or hour writes others.

A field left behind is filled with 8.5e37 on the card, and with -8.5e37 in the
step after.  A step that computes with it mostly overflows, and never uses a
neighbour's values.  That is a guard and no proof: a scheme that compares such a
number, or caps what it makes of it, goes on with finite values and says nothing.
NaN would do less: ``fmaxf(NaN, x)`` is ``x``, and a scheme that checks its
arguments refuses NaN in one that it only writes.  A field recorded as
untouched must still hold that fill afterwards, in each window of each step
(:class:`Untouched`), or the run stops by name.  A forecast variable (``state/``)
and a field of one value per column always travel: that a state had no hail, or
that a running maximum had not begun, says nothing about the next step.
"""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np

from gpuwm.core.health_ledger import NotTheState
from tilestream.nudging_windows import leased
from tilestream import physics_inventory as inv
from tilestream import step_record

#: The byte that fills a field left behind, in even and in odd steps: +8.5e37 and -8.5e37.
_FILLS = (0x7E, 0xFE)
#: Steps after a start, a restart or a change in place that move every field.
FULL_STEPS = 2


class RecordError(NotTheState):
    """The step did something its record says it does not do."""


class StaleStore(dict):
    """The store between two steps when some of its fields wait for the next step."""

    def __init__(self, home, behind):
        super().__init__((k, v) for k, v in home.items() if k not in behind)
        self.behind = behind

    def __missing__(self, key):
        if key in self.behind:
            raise RecordError(f"{key} is read between two steps, but the last step was told that "
                              "nobody would and left it on the card")
        raise KeyError(key)

    def get(self, key, default=None):
        return self[key] if key in self or key in self.behind else default


#: Kain-Fritsch, KF with cumulus potential, the multi-scale one and the old one.
KAIN_FRITSCH = (1, 10, 11, 99)


def _ends_by_itself(row):
    """Which carriers a step of any kind may clear: what a Kain-Fritsch scheme holds, when a column's time is over.

    That time follows from the wind, not from a cadence, and no recorded step need show it
    (:meth:`gpuwm.core.physics.PhysicsDriver.finish_step`).  The other schemes hold nothing past their next call.
    """
    scheme = int(row.get("suite", {}).get("switches", {}).get("cu_physics", 0) or 0)
    timer = "scratch/cu_nca"
    if scheme not in KAIN_FRITSCH and not (timer in row["carriers"] and any(
            timer not in kind["unchanged"] for kind in row["kinds"].values())):
        return lambda name: False
    from gpuwm.core.physics_inventory import CUMULUS_HISTORY_RATES
    rates = {f"fields/{name}" for name in CUMULUS_HISTORY_RATES}
    return lambda name: (name.startswith(("driver/cumulus_tendencies/", "scratch/cu_", "cumulus/")) or name in rates
                         or name.startswith("fields/") and "_cu" in name)


class Lists:
    """The record of one suite as sets, by kind of step.

    A record has an ordinary step and one step per scheme with a cadence.  Where
    several of them run in one step, a field stays behind only if each of those
    steps alone allows it (:meth:`of`).
    """

    def __init__(self, row, moved=frozenset()):
        # ``moved``: what a part of the step outside the record writes (gpuwm.core.sea_windows.moved_by), so it always travels.
        self.unread, self.idle = {}, {}
        #: Last parts of the names that something beside the step reads (:meth:`also_read`).
        self.read = frozenset()
        held = _ends_by_itself(row)
        self._joined = {}
        kinds = row["kinds"]
        written = {k: set(row["carriers"]) - set(v["unchanged"]) for k, v in kinds.items()}
        ever = set().union(*written.values())
        seen = set().union(*(set(row["carriers"]) - set(v["untouched"]) for v in kinds.values()))
        # A field of one value per column always travels: together they are one
        # percent of the bytes, a mask or a latitude that a branch compares with a
        # number would mislead without a sign, and a running maximum looks replaced
        # until the time it starts from.
        deep = {k for k, size in row["carriers"].items() if size > 4.5 and k not in moved}
        for name, sets in kinds.items():
            self.unread[name] = frozenset(k for k in sets["unread"] if k in deep)
            # Neither read nor written by this step, and by a step of another kind it is.  A field that no recorded
            # step touched proves nothing: what touches it is rarer than the recording is long, and it travels.
            self.idle[name] = frozenset(k for k in sets["untouched"]
                                        if k in deep and k in seen and not k.startswith("state/") and not held(k))
        #: Replaced by every kind of step, so whichever comes next may find them missing.
        self.always_replaced = frozenset.intersection(*self.unread.values())
        #: Rates that no scheme of this suite gives; left out while they are zero.
        self.rates = frozenset(k for k in set(row["carriers"]) - set(row.get("handed", ()))
                               if k not in ever and k.startswith("driver/") and "_tendencies/" in k and not held(k))

    def also_read(self, names):
        """The points of traj_opt = 1 read fields by name after a window's step, also one the step does not touch: it
        comes up in every step.  One that the step replaces is there by then."""
        names = frozenset(names)
        if names != self.read:
            self.read = names
            self._joined.clear()

    def knows(self, name) -> bool:
        return all(part in self.unread for part in name.split("+"))

    def moves(self):
        """``(never up, never down)`` in an ordinary step nobody reads behind (:func:`tilestream.card_home.moves`)."""
        replaced, idle = self.of("ordinary" if self.knows("ordinary") else next(iter(self.unread)))
        return replaced | idle | self.rates, idle | self.rates | self.always_replaced

    def of(self, name):
        """``(unread, idle)`` of a step of this kind: what does not go up, and what of it does not come down either."""
        found = self._joined.get(name)
        if found is None:
            parts = set(name.split("+")) | ({"ordinary"} & set(self.unread))
            replaced = frozenset().union(*(self.unread[p] for p in parts))
            idle = frozenset.intersection(*(self.idle[p] for p in parts))
            for p in parts:  # replaced by one of them, and not read by any
                replaced &= self.unread[p] | self.idle[p]
            if len(parts - {"ordinary"}) < 2:  # a step that was recorded as it is
                replaced, idle = self.unread[name], self.idle[name]
            idle = frozenset(k for k in idle if k.rsplit("/", 1)[-1] not in self.read)
            found = self._joined[name] = replaced, idle
        return found


class Untouched:
    """Counts, on the card, the words of idle fields that no longer hold their fill."""

    SOURCE = """
    extern "C" __global__ void tile_idle_check(
        const unsigned long long* where, const unsigned long long* first,
        const unsigned int* want, int spans, unsigned long long total, int* bad)
    {
        const unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
        for (unsigned long long g = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
             g < total; g += step) {
            int lo = 0, hi = spans - 1;
            while (lo < hi) { const int mid = (lo + hi + 1) / 2; if (first[mid] <= g) lo = mid; else hi = mid - 1; }
            const unsigned int* field = (const unsigned int*)where[lo];
            if (field[g - first[lo]] != want[lo]) atomicMax(bad, lo + 1);
        }
    }"""

    def __init__(self):
        self.kernel = None
        self.tables = {}
        self.waiting = []

    def _table(self, slot, rows):
        import cupy as cp

        key = tuple((p, n, w) for _, p, n, w in rows)
        held = self.tables.get(slot)
        if held is None or held["key"] != key:
            first = np.concatenate(([0], np.cumsum([n for _, _, n, _ in rows])))
            held = self.tables[slot] = dict(
                key=key, total=int(first[-1]), names=[r[0] for r in rows],
                where=cp.asarray(np.array([r[1] for r in rows], np.uint64)),
                first=cp.asarray(first[:-1].astype(np.uint64)),
                want=cp.asarray(np.array([r[3] for r in rows], np.uint32)),
                bad=cp.zeros(1, cp.int32))
        return held

    def check(self, slot, rows, stream):
        """``rows``: (name, address, words, expected word), on the compute stream after the step."""
        import cupy as cp
        import cupyx

        if self.kernel is None:
            self.kernel = cp.RawKernel(self.SOURCE, "tile_idle_check")
        t = self._table(slot, rows)
        cp.cuda.runtime.memsetAsync(t["bad"].data.ptr, 0, 4, stream.ptr)
        self.kernel((512,), (256,), (t["where"], t["first"], t["want"], np.int32(len(rows)),
                                     np.uint64(t["total"]), t["bad"]), stream=stream)
        host = cupyx.empty_pinned(1, np.int32)
        cp.cuda.runtime.memcpyAsync(host.ctypes.data, t["bad"].data.ptr, 4,
                                    cp.cuda.runtime.memcpyDeviceToHost, stream.ptr)
        done = cp.cuda.Event(disable_timing=True)
        done.record(stream)
        self.waiting.append((done, host, t["names"]))

    def settle(self, wait=False):
        """Raise for the first finished check that found a changed word."""
        while self.waiting:
            done, host, names = self.waiting[0]
            if not wait and not done.done:
                return
            done.synchronize()
            self.waiting.pop(0)
            if int(host[0]):
                self.waiting.clear()
                raise RecordError(
                    f"{names[int(host[0]) - 1]} was written by a step whose record says that nothing "
                    f"writes it.  Set {step_record.OFF_ENV}=0 to move every field: the forecast then needs no "
                    f"record")


class RecordedInventory(inv.StepInventory):
    """The full manifest, with copies chosen per step from the suite's record."""

    def __init__(self, inventory, row, moved=frozenset()):
        super().__init__(inventory)
        self.lists = Lists(row, moved)
        self.bytes = dict(row["carriers"])
        self.watch = Untouched()
        self._worker_watches = []
        self.full = FULL_STEPS
        #: Written by the last step and not in the store (:func:`gpuwm.core.streaming.store_behind`).
        self.behind = frozenset()
        self.idle = frozenset()
        #: True where a nest or a parent reads this domain's state between steps.
        self.traded = False
        self.fill = _FILLS[1]
        self.kind = None
        self._spans = {}
        self._counts = None
        #: True while a window comes up for the step after this one.
        self.early = False

    def invalidate(self):
        super().invalidate()
        self.full = FULL_STEPS
        self.behind = frozenset()

    def worker_inventory(self):
        """One domain chooses the fields. Each worker checks its own buffers."""
        view = _WorkerInventory(self)
        self._worker_watches.append(view.watch)
        return view

    def settle(self, wait=False):
        self.watch.settle(wait)
        for watch in self._worker_watches:
            watch.settle(wait)

    def retire(self):
        """The run of these windows has ended and its last check is read: the tables that name their addresses go.

        THE BREAKAGE: a nest that moves is built again in the block of card memory it stepped in, and the stepper of the
        old place lives until the new one is in: 12 KiB of tables kept the whole block at every move.
        """
        self.watch.tables.clear()
        self._spans.clear()

    def usual(self) -> frozenset:
        """Fields an ordinary step leaves out, for the balance of the copy groups."""
        name = "ordinary" if "ordinary" in self.lists.unread else next(iter(self.lists.unread))
        return self.lists.unread[name] | self.lists.idle[name] | self.lists.rates

    def likely_skipped_keys(self, cfg):
        return self.usual()

    # -- which step is this ------------------------------------------------

    def _kind(self, run, cfg, control, scalars, refl_due):
        """The kind of this step, or None for a step without a list."""
        if (scalars is None or "elapsed_seconds" not in scalars
                or scalars.get("carriers_need_producer_refresh", False)
                or run.pre_step_hook is not None
                or leased(run)):
            return None
        drivers = [t.physics for t in run.tiles]
        if any(getattr(d, "eclipse", None) is not None
               or getattr(d, "carriers_need_producer_refresh", False) for d in drivers):
            return None
        return step_record.kind_now(cfg, run.tiles[0], scalars, control, refl_due)

    @contextmanager
    def sweep(self, run, cfg, control, scalars, *, refl_due=False, publish_ephemeral=True):
        self.settle()
        points = getattr(getattr(run, "domain_state", None), "_trajectory", None)
        if points is not None:
            self.lists.also_read(name.split(":")[-1] for row in points._bindings for name in row[:3] if name)
        now = self._kind(run, cfg, control, scalars, bool(refl_due))
        lists = self.lists
        usable = now is not None and lists.knows(now) and self.full <= 0
        if self.behind and not (usable and self.behind <= lists.of(now)[0]):
            raise RecordError(
                "the last step left fields on the card for a step that would replace them, and this "
                f"step ({now}) does not: {sorted(self.behind)[:4]}")
        if not usable:
            self.full -= 1
            self.kind = None
            yield
            return
        if self.zeros is None:
            store = run.store
            self.zeros = frozenset(k for k in lists.rates
                                   if k in store and inv._all_zero_words(store, (k,)))
        replaced, self.idle = lists.of(now)
        out = self.idle | self.zeros
        waiting = frozenset()
        if not publish_ephemeral:
            waiting = lists.always_replaced - out
            if self.traded:
                waiting = frozenset(k for k in waiting if not k.startswith(("state/", "radiation/")))
        self.kind = now
        self.fill = _FILLS[self.fill == _FILLS[0]]
        self.inputs = replaced | self.idle | self.zeros
        self.outputs = out | waiting
        self._counts = self._calls(run.tiles[0].physics if run.tiles else None, scalars)
        self._spans.clear()
        try:
            yield
            self.behind = waiting
        finally:
            self.inputs = self.outputs = self.idle = frozenset()
            self.kind = None

    @staticmethod
    def _calls(driver, scalars):
        counts = (scalars or {}).get("call_counts")
        return dict(counts) if counts is not None else None

    # -- one window --------------------------------------------------------

    def select_transfers(self, direction, tile, src, dst, stream):
        if self.kind is None:
            return
        if direction == "gather":
            if not self.early:
                self._watch_window(tile, dst)
        elif self._counts is not None:
            for scheme in ("radiation", "cumulus"):
                ran = tile.physics.call_counts.get(scheme, 0) > self._counts.get(scheme, 0)
                if ran != (scheme in self.kind.split("+")):
                    raise RecordError(f"{scheme} {'ran' if ran else 'did not run'} in a step taken for "
                                      f"a step of the kind {self.kind}")
        super().select_transfers(direction, tile, src, dst, stream)

    def came_up_early(self, tile, arrays):
        """A window of this step that came up in the last one: its guards belong to this step's list."""
        if self.kind is not None:
            self._watch_window(tile, arrays)

    def _watch_window(self, tile, arrays):
        self._spans[id(tile)] = self._left_behind(arrays)

    def _left_behind(self, arrays):
        """(name, address, words, word) of every field that stays behind in this buffer."""
        moved = sorted((int(a.data.ptr), int(a.data.ptr) + int(a.nbytes))
                       for k, a in arrays.items() if k not in self.inputs or k in self.zeros)
        rows, taken = [], set()
        import bisect
        starts = [m[0] for m in moved]
        ends = list(np.maximum.accumulate([m[1] for m in moved])) if moved else []
        for key in self.inputs - self.zeros:
            a = arrays.get(key)
            if a is None or a.dtype != np.float32 or not a.nbytes:
                continue
            lo, hi = int(a.data.ptr), int(a.data.ptr) + int(a.nbytes)
            i = bisect.bisect_left(starts, hi)
            if (i and ends[i - 1] > lo) or lo in taken:
                continue  # shares memory with a field that travels
            taken.add(lo)
            rows.append((key, lo, int(a.nbytes) // 4, self.fill * 0x01010101))
        return sorted(rows, key=lambda r: r[1])

    def _held_zero(self, tile):
        """(name, address, words, word) of every rate that stays behind because it is zero, where the step left it.

        A scheme that runs may put new arrays in place of the old ones, so they are looked up after the step."""
        found = {}
        for key in self.zeros:
            _, group, name = key.split("/", 2)
            a = getattr(tile.physics, group, None)
            for part in name.split("/"):
                a = a.get(part) if isinstance(a, dict) else getattr(a, part, None)
            if a is not None and a.nbytes and a.nbytes % 4 == 0:
                ptr = int(a.data.ptr)       # several may be views of one array of zeros
                if ptr not in found or found[ptr][2] < a.nbytes // 4:
                    found[ptr] = (key, ptr, int(a.nbytes) // 4, 0)
        return [found[ptr] for ptr in sorted(found)]

    def before_step(self, tile, slot, stream):
        """On the compute stream, once the buffer has let its last window go."""
        import cupy as cp

        if self.kind is None:
            return
        # One fill per field: a fill may not cross from one allocation into the next.
        for _, ptr, words, _ in self._spans.get(id(tile), ()):
            cp.cuda.runtime.memsetAsync(ptr, self.fill, 4 * words, stream.ptr)

    def after_step(self, tile, slot, stream):
        if self.kind is None:
            return
        rows = [r for r in self._spans.pop(id(tile), ()) if r[0] in self.idle] + self._held_zero(tile)
        if rows:
            self.watch.check((slot, self.kind, self.fill), rows, stream)


class _WorkerInventory(RecordedInventory):
    """Read the domain's masks and counters, keep device-owned state local.

    The domain enters RecordedInventory.sweep before submitting any workers
    and leaves it only after they all return. In particular, the first two
    full steps, the producer checks and the list of unpublished fields are
    advanced once. Buffer zero, its delayed check and its prefetch flag
    belong to a worker, even when two workers run on the same device.
    """

    def __init__(self, domain):
        self._domain = domain
        self.watch = Untouched()
        self._worker_watches = []
        self._spans = {}
        self.early = False

    def __getattr__(self, name):
        return getattr(self._domain, name)

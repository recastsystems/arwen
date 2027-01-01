"""Old-time halo bands shared by workers streaming one domain.

Order tiles by their position in each worker's queue, then by worker. This
order defines which side preserves a seam, not a barrier between positions.
The ordinary ring planner handles wrap, clamped windows and staggered faces.
Each worker owns its descriptors, streams and events. Only the pinned words
of a saved band are shared, with one writer per band.
"""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import replace
from itertools import accumulate, zip_longest
import threading

from tilestream import overlap, rings


def shares_for(specs, ncards):
    """Cut contiguous strips by work, keeping plan indices stable for hooks.

    Every window computes (and loads) its full padded extent. Only its
    owned cells travel back. Equal extents therefore give equal shares,
    with a cheaper ragged edge able to tip a cut either way.
    """
    if not 1 <= ncards <= len(specs):
        raise ValueError("each card needs at least one tile")
    costs = [2 * s.cnx * s.cny + s.interior_nx * s.interior_ny for s in specs]
    prefix = list(accumulate(costs, initial=0))
    cuts = [0]
    for i in range(1, ncards):
        target = prefix[-1] * i / ncards
        lo, hi = cuts[-1] + 1, len(specs) - (ncards - i)
        right = min(hi, bisect_left(prefix, target, lo, hi))
        cuts.append(min((right, max(lo, right - 1)), key=lambda k: abs(prefix[k] - target)))
    cuts.append(len(specs))
    return [tuple(range(a, b)) for a, b in zip(cuts, cuts[1:])]


def _order(shares, nbuffers):
    order = [k for row in zip_longest(*shares) for k in row if k is not None]
    # When only the last round is partial, a read up to N positions
    # ahead is at most one round ahead. Every worker has issued that
    # round's gathers before it submits the current round's scatters.
    # Two partial rounds could pull a later read inside that distance.
    short, long = min(map(len, shares)), max(map(len, shares))
    ahead = len(shares) if nbuffers >= 2 and short >= 2 and long - short <= 1 else 0
    return order, ahead


def ordered_specs(specs, ncards, nbuffers):
    """The very same order and lookahead for host admission and execution."""
    order, ahead = _order(shares_for(specs, ncards), nbuffers)
    return [specs[k] for k in order], ahead


class PeerFailed(RuntimeError):
    """The worker that would record a neighbour's event has failed."""


class Exchange:
    """One plan, projected into local schedules and cross-card edges."""

    def __init__(self, specs, shares, nbuffers, home, nz):
        order, ahead = _order(shares, nbuffers)
        self._position = {k: i for i, k in enumerate(order)}
        kinds = sorted({kind for _, kind, _, _ in rings.field_geometry(home, nz=nz)})
        self.plan = rings.build_ring_plan([specs[k] for k in order], kinds, prefetch_depth=ahead)
        self.schedule = overlap.OverlapSchedule.from_plan(self.plan)
        overlap.assert_schedule_covers_hazards(self.schedule, self.plan)
        self._arena = None
        self.step = -1
        self.failed = False
        self.ends = {}
        self.submitted = {}
        self.published = {}
        self.flags = []

    def begin(self):
        self.step += 1
        for flag in self.flags:
            flag.clear()

    def abort(self):
        self.failed = True
        for flag in self.flags:
            flag.set()

    def worker(self, share):
        return Worker(self, [self._position[k] for k in share])


class Worker:
    """A local ring with a device-side wait for each foreign dependency."""

    def __init__(self, exchange, positions):
        self.exchange = exchange
        self.positions = positions
        self.lookahead = False
        local = {k: j for j, k in enumerate(positions)}
        plan, sched = exchange.plan, exchange.schedule

        def own(rows):
            return [tuple(local[k] for k in rows[j] if k in local) for j in positions]

        def peers(rows):
            return [tuple(k for k in rows[j] if k not in local) for j in positions]

        # Band indices and offsets are global. Operations and event indices
        # in the regular one-card loop are local.
        self.plan = replace(
            plan, specs=[plan.specs[j] for j in positions],
            saves=[plan.saves[j] for j in positions], patches=[plan.patches[j] for j in positions],
            war_deps=own(plan.war_deps), patch_deps=own(plan.patch_deps),
            prefetch_depth=int(bool(plan.prefetch_depth)), needed={})
        self.patches = peers(sched.patch_waits)
        self.readers = peers(sched.scatter_waits)
        self.previous = [tuple(sorted(set(a) | set(b))) for a, b in
                         zip(peers(sched.gather_seam_waits), peers(sched.save_seam_waits))]
        # A boundary tile may only be read by its neighbour (asymmetric
        # clamping). The reverse edges matter when deciding who must signal.
        involved = {k for rows in (sched.patch_waits, sched.scatter_waits)
                    for j, row in enumerate(rows) for k in row if j not in local and k in local}
        self.boundary = [bool(k in involved or self.previous[i] or self.readers[i] or self.patches[i])
                         for i, k in enumerate(positions)]

    def arena(self, home, tiles, **kwargs):
        arena = rings.RingArena(self.plan, home, tiles, shared_host=self.exchange._arena, **kwargs)
        if self.exchange._arena is None:
            self.exchange._arena = arena
        return arena

    def bind(self, gathered, saved, new_event):
        for i, k in enumerate(self.positions):
            if self.boundary[i]:
                # Spectral nudging can rehearse all tiles before applying
                # the step. Its first records cannot satisfy the real pass.
                for rehearsal in (False, True):
                    self.exchange.submitted[k, rehearsal] = threading.Event()
                self.exchange.published[k] = threading.Event()
                self.exchange.flags.extend((self.exchange.published[k],
                                            self.exchange.submitted[k, False],
                                            self.exchange.submitted[k, True]))
                self.exchange.ends[k] = (gathered[i], saved[i], new_event(), new_event())

    def prepare_prefetch(self, i):
        """Called only after submitting all of this worker's scatters.

        Every peer still using the current gather/save is in previous[i].
        Wait for their record submissions before reusing the events. A
        shorter queue can finish first, so checking just once would drop
        the prefetch on that worker every step. No circular waits: every
        worker publishes all its own records before coming here.
        """
        if self.patches[i]:
            # A foreign patch would need next sweep's save. Leave that
            # window for the normal loop after the domain clock advances.
            return False
        for k in self.previous[i]:
            self.exchange.published[k].wait()
            if self.exchange.failed:
                raise PeerFailed("another tile worker failed before publishing its interior")
        return True

    def before_gather(self, i, stream, *, ahead=False):
        step = self.exchange.step + int(ahead)
        if step:
            # All workers submitted the preceding sweep before this one
            # began. Double buffering prevents a fast worker re-recording
            # the very event a slower neighbour still needs to wait for.
            for k in self.previous[i]:
                stream.wait_event(self.exchange.ends[k][2 + ((step - 1) & 1)])

    def saved(self, i):
        if self.boundary[i]:
            self.exchange.submitted[self.positions[i], self.lookahead].set()

    def _wait(self, edges, event, stream):
        # CUDA treats a wait on an unrecorded event as already satisfied.
        # Only wait on the host until the record has been submitted.
        for k in edges:
            self.exchange.submitted[k, self.lookahead].wait()
            if self.exchange.failed:
                raise PeerFailed("another tile worker failed before recording its halo")
            stream.wait_event(self.exchange.ends[k][event])

    def before_patch(self, i, stream):
        self._wait(self.patches[i], 1, stream)

    def before_scatter(self, i, stream):
        self._wait(self.readers[i], 0, stream)

    def scattered(self, i, stream):
        if self.boundary[i]:
            k = self.positions[i]
            self.exchange.ends[k][2 + (self.exchange.step & 1)].record(stream)
            self.exchange.published[k].set()

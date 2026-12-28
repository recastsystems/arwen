"""The event chain that lets a sweep's transfers run beside its compute.

:mod:`tilestream.driver` used to issue everything a buffer does -- gather,
ring save, ring patch, step, scatter -- on that buffer's ONE stream.  Inside
a buffer that serialises the copies against the compute by construction, and
the attribution run wrote down what it costs
(``tilestream/OVERLAP-ATTRIBUTION.md``): on the box the build was proven on,
2.3-3.3 s of transfer sat exposed per quiet step, 45% of it at the sweep
seam where the last tiles' scatters drain against an idle GPU and the next
step's first gathers fill against one.

The driver's overlap mode splits each buffer onto three streams -- a copy-in
stream (H2D: geography, boundary tables, carrier gather, ring patch), the
compute stream, and a copy-out stream (D2H: ring save, scatter) -- so the
copy engines and the SMs each have their own queue.  What made the single
stream CORRECT was its program order; take that away and every ordering the
ring scheme needs has to be stated as an event.  This module owns that
statement, in two halves:

* the STRUCTURAL edges, fixed per tile and independent of the plan.  The
  driver enforces these with one event per (tile, operation) class:

  - gather -> save (the save reads window cells the gather writes)
  - gather -> patch (same stream, program order: both write window cells)
  - save -> step (the step overwrites the band the save is reading out)
  - patch -> step (the step reads the cells the patch restores)
  - step -> scatter (the scatter copies the interior the step wrote), with
    the observer / health / post-step hooks recorded BEHIND the step event
    so a hook that reads the buffer is ordered ahead of the scatter too
  - scatter -> the buffer's next gather (the gather overwrites the window
    the scatter is still reading)

* the PLAN-SHAPED edges, which depend on which rectangles actually
  intersect and are the reason this is a module and not four lines in the
  driver.  :class:`OverlapSchedule` computes them from a
  :class:`tilestream.rings.RingPlan`; the driver waits on exactly these
  lists and nothing else.

THE FOUR PLAN-SHAPED HAZARDS, one list each
-------------------------------------------
``patch_waits[j]`` -- RAW on the arena, within a sweep.  patch(j) reads
bands that save(k), k < j, wrote.  This is :attr:`RingPlan.patch_deps`
verbatim; it moves here so the driver has one place to take every wait
from.  Under the single-stream loop the same-buffer case was ordered for
free and skipped; save and patch now sit on DIFFERENT streams even when the
tiles share a buffer, so no case is skipped.

``scatter_waits[k]`` -- WAR on the store, within a sweep.  gather(j),
issued before scatter(k), reads store cells the scatter will overwrite.
This includes prefetched neighbours with j > k.  :attr:`RingPlan.war_deps` verbatim, waited on the
gather-complete event.

``gather_seam_waits[j]`` -- RAW on the store, ACROSS the sweep seam.
Within one sweep a gather may race an earlier tile's scatter because the
patch overwrites every byte they can disagree on; across the seam that
argument inverts -- sweep s+1's gather must see sweep s's values, the ring
holds time-s-minus-one, and nothing patches it.  The old loop bought this
ordering with ``deviceSynchronize`` at every sweep's end, which is exactly
the exposed fill/drain the attribution measured.  The event form: tile j's
gather waits on the PREVIOUS recording of the scatter event of every tile
whose writes reach j's window -- ``{j}`` (its own interior) union the
within-sweep lists read in both directions.

``save_seam_waits[j]`` -- WAR on the arena, ACROSS the sweep seam.
save(j) at sweep s+1 refills bands that patch(i) at sweep s is still
reading, for every i whose patch list names tile j.  Waited on the
patch-complete (copy-in ready) event's previous recording.

WHY THE SEAM WAITS MAY LAND ON THE WRONG SWEEP'S RECORDING, AND WHY THAT IS
STILL CORRECT: a CUDA event wait takes the event's most recent RECORDED
snapshot at issue time.  The driver issues sweeps in host program order, so
when tile j's gather at sweep s+1 waits on scatter(k): if k has not yet
been re-issued this sweep the snapshot is sweep s's scatter -- the exact
dependency; if k < j has already been re-issued, the snapshot is sweep
s+1's own scatter of k, which FOLLOWS sweep s's on the same stream --
strictly later, so the wait is conservative, never early.  An event that
has never been recorded satisfies the wait immediately, which is the first
sweep's correct answer: there is nothing to wait for, and the driver's
construction-time ``deviceSynchronize`` already fenced the store fill.

:func:`assert_schedule_covers_hazards` re-derives every intersection from
the plan's own gather/scatter rectangles -- the same independence
discipline as :func:`tilestream.rings.assert_ring_covers_reads` -- and
refuses a schedule with a missing edge.  The driver runs it at construction
for ``overlap="on"``, so a hand-edited or regressed dependency list is a
refusal at setup, not a plausible forecast.  ``overlap="unchained"`` skips
the checker and the waits both: it is the negative control that shows the
chain is essential, exactly as ``ring_ordering="submission"`` and
``write_mode="inplace"`` are kept to show for their own orderings.

What is deliberately NOT here: ``_advance_clock`` and
``set_carrier_scalars``.  The attribution run measured both below
0.02 ms/step -- they read and write host-side counters that the step's own
host code maintains synchronously at issue time -- so they need no event
and removing "their" synchronization would be optimizing the noise floor.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

from tilestream import rings as _rings


__all__ = [
    "OverlapError",
    "OverlapSchedule",
    "assert_schedule_covers_hazards",
]


class OverlapError(RuntimeError):
    """An overlap schedule is missing an ordering the ring scheme needs."""


@dataclass(frozen=True)
class OverlapSchedule:
    """Every plan-shaped wait of the dedicated-stream sweep, by tile.

    Tuples of tile indices, one entry per tile of the plan.  The driver
    walks these lists verbatim; nothing else in the loop decides an
    ordering.  See the module docstring for what each list orders and which
    event it is waited against.
    """

    ntiles: int
    #: patch(j) waits save(k): RAW on the arena, within a sweep.
    patch_waits: tuple[tuple[int, ...], ...]
    #: scatter(k) waits gather(j): WAR on the store, within a sweep.
    scatter_waits: tuple[tuple[int, ...], ...]
    #: gather(j) at sweep s+1 waits scatter(k) at sweep s: RAW on the store,
    #: across the seam.  Always contains j itself.
    gather_seam_waits: tuple[tuple[int, ...], ...]
    #: save(j) at sweep s+1 waits patch-ready(i) at sweep s: WAR on the
    #: arena, across the seam.
    save_seam_waits: tuple[tuple[int, ...], ...]

    @classmethod
    def from_plan(cls, plan: "_rings.RingPlan") -> "OverlapSchedule":
        """Derive the four lists from a ring plan's own dependency sets.

        ``patch_deps`` and ``war_deps`` are taken verbatim.  The two seam
        lists are compositions of the same sets read in both directions:
        tile k's writes reach tile j's reads exactly when
        ``k in patch_deps[j]`` (the band planner saved that overlap),
        ``j in war_deps[k]`` (including prefetched reads ordered ahead
        of the write), or ``k == j`` (the window owns its interior).  ``save_seam_waits`` is ``patch_deps`` transposed: the
        tiles whose patches read tile j's bands.
        """
        n = plan.ntiles
        reads_writes_of: list[set[int]] = [set() for _ in range(n)]
        patch_readers: list[set[int]] = [set() for _ in range(n)]
        for j in range(n):
            reads_writes_of[j].add(j)
            for k in plan.patch_deps[j]:
                reads_writes_of[j].add(k)
                patch_readers[k].add(j)
        for k in range(n):
            for j in plan.war_deps[k]:
                reads_writes_of[j].add(k)
        return cls(
            ntiles=n,
            patch_waits=tuple(tuple(d) for d in plan.patch_deps),
            scatter_waits=tuple(tuple(d) for d in plan.war_deps),
            gather_seam_waits=tuple(tuple(sorted(s))
                                    for s in reads_writes_of),
            save_seam_waits=tuple(tuple(sorted(s)) for s in patch_readers),
        )


def _write_read_pairs(plan: "_rings.RingPlan"):
    """``(writer, reader)`` tile pairs whose rectangles truly intersect.

    Re-derived from the specs' own ``Transfer`` objects through
    :func:`tilestream.rings._transfer_rects` -- NOT from ``war_deps`` or
    ``patch_deps`` -- so a plan whose dependency sets were built wrong, or a
    schedule assembled from the wrong plan, fails against the geometry
    rather than against a copy of itself.
    """
    n = plan.ntiles
    reads: dict[tuple[int, str], list] = {}
    writes: dict[tuple[int, str], list] = {}
    for i, spec in enumerate(plan.specs):
        for kind in plan.kinds:
            reads[(i, kind)] = _rings._transfer_rects(spec, "gather", kind)
            writes[(i, kind)] = _rings._transfer_rects(spec, "scatter", kind)
    pairs: set[tuple[int, int]] = set()
    for k in range(n):
        for j in range(n):
            if (k, j) in pairs:
                continue
            hit = False
            for kind in plan.kinds:
                for w_full, _wt in writes[(k, kind)]:
                    for r_full, _rt in reads[(j, kind)]:
                        if _rings._intersect(w_full, r_full) is not None:
                            hit = True
                            break
                    if hit:
                        break
                if hit:
                    break
            if hit:
                pairs.add((k, j))
    return pairs


def assert_schedule_covers_hazards(schedule: OverlapSchedule,
                                   plan: "_rings.RingPlan") -> None:
    """Raise unless every geometric hazard has an edge in the schedule.

    The independent re-check, deliberately built the way
    :func:`tilestream.rings.assert_ring_covers_reads` is built: it walks the
    plan's own gather/scatter rectangles and tests each true intersection
    against the schedule's lists, so a dependency dropped anywhere between
    the geometry and the waits is a refusal at setup.  Removing any one wait
    class from a schedule makes this fire, which is what the hermetic
    revert-check in :mod:`tilestream.test_overlap` asserts.
    """
    n = plan.ntiles
    if schedule.ntiles != n:
        raise OverlapError(
            f"schedule describes {schedule.ntiles} tiles but the plan has "
            f"{n}; the two were built from different plans")
    pairs = _write_read_pairs(plan)
    for k, j in sorted(pairs):
        # gather_seam_waits is indexed by the READER.
        if k not in schedule.gather_seam_waits[j]:
            raise OverlapError(
                f"tile {k}'s writes reach tile {j}'s window but the seam "
                f"list does not order gather({j}) after scatter({k}); the "
                "next sweep's gather could read the previous generation")
        if k == j:
            continue
        if k + plan.prefetch_depth < j:
            if k not in schedule.patch_waits[j]:
                raise OverlapError(
                    f"tile {j}'s patch reads tile {k}'s saved band but the "
                    f"schedule does not order patch({j}) after save({k})")
        else:
            if j not in schedule.scatter_waits[k]:
                raise OverlapError(
                    f"tile {j} reads store cells tile {k} overwrites but "
                    f"the schedule does not order scatter({k}) after "
                    f"gather({j})")
    for j in range(n):
        if j not in schedule.gather_seam_waits[j]:
            raise OverlapError(
                f"tile {j}'s own interior is missing from its seam list; "
                "the next sweep's gather could read its own stale interior")
        for k in schedule.patch_waits[j]:
            if j not in schedule.save_seam_waits[k]:
                raise OverlapError(
                    f"patch({j}) reads tile {k}'s bands but the schedule "
                    f"does not order the next sweep's save({k}) after it; "
                    "the arena could be refilled under a live read")


@contextmanager
def protect_flag_read():
    """Do not interrupt a destructive flag read between consuming and reporting.

    Restore and deliver a requested stop if validation passed. On a refusal
    the older scheme error takes precedence. Only the main thread runs
    Python signal handlers.
    """
    import signal
    import threading

    if threading.current_thread() is not threading.main_thread():
        yield
        return
    previous = {}
    pending = []

    def remember(number, frame):
        if not pending:
            pending.append((number, frame))

    try:
        for number in (signal.SIGTERM, signal.SIGINT):
            handler = signal.getsignal(number)
            if callable(handler):
                previous[number] = handler
                signal.signal(number, remember)
        yield
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)
    if pending:
        number, frame = pending[0]
        previous[number](number, frame)


class SweepChecks:
    """Keep the same validation slots for each compute stream across sweeps.

    A tiled downscale run has no domain health ledger. Without one the
    schemes read their status words synchronously inside each tile. Use the
    existing deferred checks, including their error descriptions. Separate
    streams must never OR into the same slots. Physics graphs also need the
    ledger identity and slot addresses to remain stable between replays.
    """

    def __init__(self, streams):
        from gpuwm.core.health_ledger import HealthLedger

        self.ledgers = []
        for stream in streams:
            # The initial clear, like every subsequent clear, belongs on
            # the owning stream. Nonblocking streams ignore the null stream.
            with stream:
                self.ledgers.append(HealthLedger(stream=stream))

        # HealthLedger drains every child, even when an earlier one failed.
        for child in self.ledgers[1:]:
            self.ledgers[0].attach(child)

    def poll_stream(self, index: int):
        """Drain any previous sweep snapshot for stream ``index`` and queue the
        current one ahead of large D2H scatters on the copy engine."""
        ledger = self.ledgers[index]
        ledger._finish_pending(wait=True)
        ledger._poll_own()

    def has_pending(self) -> bool:
        """Whether any compute stream has an unvalidated snapshot in flight."""
        return any(ledger._pending is not None for ledger in self.ledgers)

    def finish_pending(self):
        """Wait for and check already-queued snapshots from the previous sweep.

        Unlike :meth:`finish` / :meth:`drain`, this never polls or reads the
        live device ``_slots`` of the next sweep.  Every
        ledger's pending snapshot is drained in deterministic stream order so
        no snapshot is leaked even when an earlier stream raised.
        """
        failure = None
        for ledger in self.ledgers:
            try:
                ledger._finish_pending(wait=True)
            except BaseException as error:  # noqa: BLE001 - re-raised below
                if failure is None:
                    failure = error
        if failure is not None:
            raise failure

    def finish(self):
        """Queue the pinned snapshots before waiting on any of them."""
        self.ledgers[0].poll()
        self.drain()

    def drain(self):
        self.ledgers[0].drain()


def try_sweep_checks(streams):
    """If the status slots do not fit, keep the scheme's immediate checks."""
    try:
        return SweepChecks(streams)
    except Exception as exc:
        import cupy as cp
        from gpuwm.io.checkpoint_staging import allocation_refused, warn_fallback
        if not allocation_refused(exc, cp):
            raise
        warn_fallback("Could not allocate tile health slots. "
                      "Immediate checks may pause stepping.")
        return None


def use_sweep_checks(cfg, *, device_window=False, tile_scoped=False):
    """Use the forecast executor's health policy for standalone fast tiles.

    The carrier contract checks every footprint under a ledger, including
    all-water windows. Its source and age checks still run synchronously.
    """
    from gpuwm.core import arwen_plus, health_ledger, regional_speed

    # The ARWEN_PLUS land latch caches its census by TSK pointer. In a
    # rotating buffer the same pointer represents several footprints.
    return (getattr(cfg, "bl_pbl_physics", None) == 5
            and getattr(cfg, "sf_surface_physics", None) == 3
            and health_ledger.active() is None
            and regional_speed.fast_defaults_active()
            and regional_speed.fast_libm_enabled()
            and (device_window or tile_scoped or not arwen_plus.on("ARWEN_PLUS_LAND")))


def invalidate_land_census(tile, stream):
    """RUC must read its own census every time a footprint changes.

    A reused buffer has the same TSK address for every tile. Keep the
    immediate RUC status read even when other schemes defer their flags.
    """
    from gpuwm.core import arwen_plus, ruc_fused

    if not arwen_plus.on("ARWEN_PLUS_LAND"):
        return
    fields = tile.physics.fields
    tsk = fields["tsk"]
    key = (tsk.device.id, tuple(tsk.shape), fields["tslb"].shape[0], stream.ptr)
    workspace = ruc_fused._WORKSPACES.get(key)
    if workspace is not None:
        row = workspace.deferred.get(int(tsk.data.ptr))
        if row is not None:
            row["census"] = None


def duplex_resources(home, specs, event, n=16, *, tile_inv=None, skip_weight=None):
    """Install the extra fences together, or keep whole-scatter waits."""
    try:
        return host_groups(home, n, tile_inv=tile_inv, skip_weight=skip_weight), [[event() for _ in range(n + 1)] for _ in specs]
    except Exception as exc:
        import cupy as cp
        from gpuwm.io.checkpoint_staging import allocation_refused, warn_fallback
        if not allocation_refused(exc, cp):
            raise
        warn_fallback("Could not allocate overlap events. "
                      "Waiting for full tile transfers may slow stepping.")
        return None, None


def host_groups(home, n=16, tile_inv=None, skip_weight=None):
    parent = {k: k for k in home}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    def _union_spans(mapping):
        if not mapping:
            return
        spans = []
        for k, arr in mapping.items():
            if k not in parent or arr is None:
                continue
            data = getattr(arr, "data", None)
            ptr = int(data.ptr) if hasattr(data, "ptr") else int(arr.ctypes.data)
            nb = int(arr.nbytes)
            if nb > 0:
                spans.append((ptr, ptr + nb, k))
        end, owner = -1, None
        for lo, hi, k in sorted(spans):
            if lo < end and owner is not None:
                union(owner, k)
            if hi > end:
                end, owner = hi, k

    _union_spans(tile_inv)
    _union_spans(home)

    comps = {}
    for k in home:
        comps.setdefault(find(k), []).append(k)

    group = {}
    sw_root = find("fields/swdown") if "fields/swdown" in parent else None
    if sw_root is not None:
        for k in comps.pop(sw_root):
            group[k] = 0
    else:
        group["fields/swdown"] = 0

    _skip = frozenset(skip_weight) if skip_weight else frozenset()
    def _wt(k):
        return 0 if k in _skip else int(home[k].nbytes)
    ordered = [sorted(ks) for _r, ks in sorted(comps.items())]
    size = sum(_wt(k) for ks in ordered for k in ks)
    if size <= 0:
        size = sum(home[k].nbytes for ks in ordered for k in ks)
        _wt = lambda k: int(home[k].nbytes)
    pos = 0
    for ks in ordered:
        g = 1 + min(n - 1, n * pos // max(size, 1))
        for k in ks:
            group[k] = g
            pos += _wt(k)
    return group


def host_parts(plan, group, n=16):
    from tilestream.gather import TilePlan
    bins = [[] for _ in range(n + 1)]
    for c in plan.copies:
        g = group.get(c.name, n)
        bins[g].append(c)
    return tuple(
        TilePlan(
            plan.direction, plan.spec, cs,
            (plan.signature, q),
            tuple(dict.fromkeys(c.name for c in cs)),
        ) if cs else None
        for q, cs in enumerate(bins)
    )


def issue_parts(parts, src, dst, stream, *, wait=None, signal=None):
    for q, part in enumerate(parts):
        if part is not None:
            if wait is not None:
                stream.wait_event(wait[q])
            part.execute(src, dst, stream)
        if signal is not None:
            signal[q].record(stream)


def spans_compatible(spans):
    end, owner = -1, None
    for lo, hi, q in sorted(spans):
        if lo < end and q != owner:
            return False
        if hi > end:
            end, owner = hi, q
    return True

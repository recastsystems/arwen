"""Deferred readback of the scheme health status words.

Four schemes end their step by writing a bitmask of "this output went
non-finite / out of range" into a one-word device buffer and reading it
straight back to the host:

============================  ==============================================
site                          what the word means
============================  ==============================================
``microphysics.py``           per-output finite flags for the canonical
                              surface diagnostics, plus SR below/above range
``ysu.py``                    per-output finite flags in launcher order
``kf.py``                     per-output finite flags for the KF arrays
``rrtmgp.py``                 the fused input-plausibility guard
============================  ==============================================

Each readback is a blocking device-to-host copy, and PERF-FINDINGS.md measures
one at ~94 us of pipeline drain -- 50 queued full-size axpy kernels went from
0.566 to 0.660 ms/iteration with a single trailing ``int(status[0].item())``.
That is the small half of the cost.  The large half is that a blocking read is
a HOST BRANCH OVER DEVICE DATA, and a host branch over device data means the
step's launch sequence is a function of the VALUES in the arrays.  While that
is true no CUDA graph can be captured (capture refuses the transfer outright)
and, more fundamentally, no cache key computable on the host can be correct,
because the host cannot see what the branch saw.

So this module does not merely make the reads cheaper.  It is what makes the
step's topology a function of the clock, which is the precondition
:mod:`tilestream.graphcap` rests on.


THE FIRST CAUSE
---------------
A scheme that refuses its columns leaves a broken state behind, and what reads that state next refuses it too.  The
snapshots keep the steps apart and each site has its place in the step, so the error a run ends with is the EARLIEST
mark, and what came after it is named behind it (:func:`first_cause`).


HOW THE DEFERRAL WORKS, AND WHAT IT COSTS
-----------------------------------------
A :class:`HealthLedger` owns a small uint32 device buffer, one slot per site.
``record`` ORs the site's status word into its slot -- a device-to-device
operation, capturable, and commutative, so many steps (or many TILES) can
accumulate into one slot without ordering.  ``drain`` reads the whole buffer
in ONE copy at a synchronisation the caller already pays for, and raises the
same exception the blocking site would have raised, built by the same closure.

What changes for a HEALTHY run: nothing.  Not the arithmetic, not the field
bytes, not the number of steps.  The gate proves it.

What changes for a SICK run: the failure is reported later -- at the next
drain rather than inside the step -- so the model executes more work before it
aborts.  The exception type and the offending field name are preserved; the
message says when it was detected, because a report that pretends to be
instantaneous when it is not is worse than a late one.  This is the same
trade-off the codebase already accepted when it replaced per-substep mass-flux
readbacks with :class:`~gpuwm.core.dycore.MassFluxAccumulator`.

EXECUTOR POLICY
---------------
The resident forecast executor installs one ledger per domain and polls a
bounded number of pinned snapshots, one after each step. Polling only
queries completed CUDA events. History, checkpoint and final-return boundaries drain every
ledger before publishing or accepting a run. A failure can therefore advance
through internal nest work before it is reported. ``health_debug`` retains
immediate attribution. Other callers choose their own deferring scopes.
With no ledger installed, sites retain their immediate read and refusal.

DRAIN OR IT DID NOT HAPPEN
--------------------------
A ledger that is recorded into and never drained silently converts a fatal
error into no error at all. :meth:`HealthLedger.close` therefore drains.
The owner of a :func:`deferring` scope must drain or close its ledger on
all exit paths; that scope only routes records and restores the context.
The forecast executor drains in its finalizer as well as before publication.
Sites reach the ledger through :func:`read_status`.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from itertools import count
from typing import Callable


#: The ledger the schemes report into, or ``None`` for the historical
#: read-immediately behaviour.  Module-level because the reporting sites are
#: four levels down inside three schemes and threading a parameter through
#: every one of them would be a larger and more fragile change than this.
#:
#: A context variable, not a plain global.  Breakage it prevents: concurrent
#: ensemble members (gpuwm.ensemble.execution runs each on its own thread)
#: each wrap their domain step in :func:`deferring` with their OWN step
#: ledger (gpuwm.core.model, since ac988f1fd).  With one process-wide slot,
#: member A's scheme sites recorded into member B's ledger while the steps
#: overlapped, so a sick member's refusal was raised by another member's
#: drain or lost, and the out-of-order exits restored a stale ledger for good:
#: every later run in the process then deferred its health reads into a ledger
#: nobody drains, and an immediate refusal became no refusal at all (the 2.8.7
#: GPU shard failures in test_mynn_validation_batching, test_mynn_pbl_gpu,
#: test_gf_engine_smoke and test_graphcap, after
#: test_ensemble_runtime_forecast_gpu's four-member run).  A context variable
#: gives every thread, and every ``copy_context()`` member scope, its own slot.
_ACTIVE: "ContextVar[HealthLedger | None]" = ContextVar(
    "gpuwm_health_ledger", default=None)


#: Numbers the groups of marks of all ledgers, so that marks of two domains or two cards can be told apart by age.
_AGE = count()

#: The window (or the slab of a split) that steps now: its first column in the whole domain and the domain's size.
_WINDOW: "ContextVar[tuple | None]" = ContextVar("gpuwm_health_window", default=None)


#: The cells of that window which are its own, as (rows, columns, j0, j1, i0, i1) of its arrays; the rest are a neighbour's.
_OWN: "ContextVar[tuple | None]" = ContextVar("gpuwm_window_own_cells", default=None)


def window_at(spec=None) -> None:
    """Say which window steps next (a ``tilestream.spec.TileSpec``), so that a refused column has the domain's numbers
    and a sum over the domain takes each cell once (:func:`own_cells`)."""
    _WINDOW.set(None if spec is None else (int(spec.cj0), int(spec.ci0), int(spec.ny), int(spec.nx)))
    _OWN.set(None if spec is None else (int(spec.cny), int(spec.cnx), int(spec.j0 - spec.cj0), int(spec.j1 - spec.cj0),
                                        int(spec.i0 - spec.ci0), int(spec.i1 - spec.ci0)))


def own_cells(ny: int, nx: int) -> tuple[int, int, int, int]:
    """Rows j0 to j1 and columns i0 to i1 of the ``ny`` x ``nx`` arrays that step now which count for the domain here:
    all of them, or in a window those that no other window counts."""
    own = _OWN.get()
    if own is None:
        return 0, int(ny), 0, int(nx)
    if own[:2] != (int(ny), int(nx)):
        raise ValueError(f"a window of {own[0]} x {own[1]} cells steps, but arrays of {ny} x {nx} ask for its own cells")
    return own[2:]


def window():
    """The window that steps now, for :func:`whole_column`; None for a whole domain."""
    return _WINDOW.get()


def whole_column(flat: int, plane, window) -> tuple[int, int]:
    """Column ``flat`` of a window's ``plane`` (rows, columns) as ``(j, i)`` of the whole domain."""
    j, i = divmod(int(flat), int(plane[-1]))
    if window is None:
        return j, i
    j0, i0, ny, nx = window
    return (j0 + j) % ny, (i0 + i) % nx


def next_age() -> int:
    """The next number of the order in which the checks of a run judged its state, whoever reads them."""
    return next(_AGE)


class _Sites(dict):
    """The newest description of each site; ``since`` names the ones that reported since the last snapshot, in order."""

    def __init__(self):
        super().__init__()
        self.since: dict[str, None] = {}
        self.age = 0

    def __setitem__(self, site, describe):
        if not self.since:
            self.age = next(_AGE)
        self.since.setdefault(site)
        super().__setitem__(site, describe)

    def update(self, other):
        for site, describe in dict(other).items():
            self[site] = describe

    def clear(self):
        super().clear()
        self.since = {}


#: One number for every ledger of the process (see HealthLedger.number).
_NUMBERS = count(1)


class HealthLedger:
    """Accumulate scheme status words on the device; read them once, later.

    ``capacity`` bounds the number of distinct SITES, not the number of
    calls: a site's slot is ORed into, so a hundred steps and a hundred tiles
    share one word.  A full-physics step reports from about twenty -- four
    scheme status words plus one per validated radiation/cumulus output --
    and the default leaves room.
    """

    def __init__(self, capacity: int = 64, *, label: str = "",
                 stream=None, plain: bool = False) -> None:
        import cupy as cp

        #: What a recorded call knows this ledger by.  THE BREAKAGE THIS PREVENTS: it was known by its address, and the
        #: ledger of the next leg (a nest was born or ended) could get the same one, on the computer and on the card.
        #: The old recording then ran for a ledger that did not have its sites, and the run stopped with a KeyError.
        self.number = next(_NUMBERS)
        self._slots = cp.zeros(int(capacity), dtype=cp.uint32)
        self._index: dict[str, int] = {}
        self._describe: dict[str, Callable[[int], None]] = _Sites()
        self._label = label
        # The owner reads each mark one step later and writes nothing in between: a run then ends with the site's own error,
        # as without a ledger, and not with advice for a command that has no --health-debug.
        self._plain = plain
        self.records = 0
        self.drains = 0
        self._device = int(cp.cuda.runtime.getDevice())
        # Snapshots on their way to the host, oldest first: (event, row, sites, descriptions, age).
        self._pending: list = []
        # How many snapshots were sent and how many of them were read (see mark()).
        self._sent = self._read = 0
        # The first refused column of the sites that know it, and the slot each has in it.
        self._places = None
        self._place_of: dict[str, int] = {}
        # ``stream`` pins the stream drain() reads on.  A rank ledger records
        # on its rank's NON-BLOCKING compute stream and is drained from the
        # executor's thread, whose current stream on that card is the legacy
        # default stream: that stream does not order against a non-blocking
        # one, so a read there could copy the slots before the rank's last
        # record and miss its flag.  ``None`` (every one-card ledger) keeps
        # the historical choice: the stream current at the first poll/drain.
        self._poll_stream = stream
        self._pinned_mem = None
        self._pinned_host = None
        self._free_rows: list = []
        self._synchronous_poll = False
        self.polls = 0
        # The streams that have written since the last read (see _after_the_writers).
        self._writers: dict = {}
        # Ledgers drained with this one (see attach()).
        self._children: list[HealthLedger] = []

    def attach(self, child: "HealthLedger") -> None:
        """Drain ``child`` whenever this ledger drains.

        The [devices] road runs each rank's step on a worker thread and card
        of its own (tilestream.ranks.RankedRun).  Each rank records into its
        own ledger on its own card -- record() ORs into slots on the card the
        ledger was built on and edits its site dicts without a lock, so one
        ledger shared by concurrent ranks on several cards is not safe -- and
        the executor's step ledger owns their drains.  So a rank's refusal
        is raised where a one-card run raises it, as a DeferredHealthError
        at the step drain or at an output, checkpoint or final boundary.
        """
        if child is not self and all(c is not child for c in self._children):
            self._children.append(child)

    def detach(self, child: "HealthLedger") -> None:
        """Stop draining ``child`` (its owner drained it and is closing)."""
        self._children = [c for c in self._children if c is not child]

    def discard(self) -> None:
        """Drop the site descriptions and any pending snapshot, unread.

        For a ledger nobody will drain again (a rank ledger whose caller
        ledger was replaced by a retried leg's).  A failed drain keeps its
        descriptions, and those closures may own full atmospheric input
        generations; the ledger itself can outlive its owner inside a kept
        exception's traceback, so they are released here, not left to it.
        """
        for event, *_ in self._pending:
            try:
                event.synchronize()
            except Exception:
                pass
        self._pending = []
        self._describe.clear()
        self._pinned_host = None
        self._pinned_mem = None
        self._free_rows = []

    def mark(self) -> tuple:
        """How far the records made so far reach, for :meth:`read_through`."""
        return (self._sent + bool(self._describe.since), *(child.mark() for child in self._children))

    def read_through(self, mark: tuple) -> bool:
        """Whether every record made before ``mark`` has been read (a bad one was raised then)."""
        return self._read >= mark[0] and all(child.read_through(part) for child, part in zip(self._children, mark[1:]))

    def wrote_on(self, stream) -> None:
        """Name a stream whose work wrote a slot: :meth:`record`, or the replay of a graph that recorded one."""
        address = getattr(stream, "ptr", None)
        if address is not None:
            self._writers[int(address)] = stream

    @contextmanager
    def _after_the_writers(self, cp, stream):
        """Read and clear on ``stream`` behind every write queued so far, and in front of every later one.

        THE BREAKAGE THIS PREVENTS: the windows of a domain in tiles write
        their status words on streams of their own, and the executor reads and
        clears the slots on the default stream, which waits for no
        non-blocking stream.  A window's word that landed between the copy and
        the clearing was wiped unread, and its refusal with it.
        """
        writers, self._writers = self._writers, {}
        here = getattr(stream, "ptr", None)
        others = [writer for address, writer in writers.items() if here is not None and address != int(here)]
        for writer in others:
            event = cp.cuda.Event(disable_timing=True)
            event.record(writer)
            stream.wait_event(event)
        yield
        if others:
            cleared = cp.cuda.Event(disable_timing=True)
            cleared.record(stream)
            for writer in others:
                writer.wait_event(cleared)

    #: Snapshots that may be on their way at once: that many steps the marks of which are told apart.
    SNAPSHOTS = 4

    def poll(self) -> None:
        """Queue one pinned status copy and inspect completed copies only.

        The events are queried, never waited on. Each poll closes one step:
        its marks go up in a copy of their own, so that a mark is never
        reported as one of the step before it. Behind SNAPSHOTS copies that
        have not arrived, records accumulate in the device slots.
        Only the oldest copy keeps its own diagnostic closures; the others
        use the newest of each site, so no more of them are held than one
        copy needs.
        Attached child ledgers (multi-card rank ledgers) are polled on their
        own device and pinned compute stream, preserving non-blocking stream
        ordering. Output/checkpoint/final boundaries still call drain().
        """
        if not self._children:
            self._poll_own()
            return
        failures = []
        for ledger in (self, *self._children):
            try:
                ledger._poll_own()
            except Exception as error:  # noqa: BLE001 - re-raised below
                failures.append(error)
        if failures:
            # Another card's copy may hold an older mark and not have arrived.
            failures += _read_all((self, *self._children))
            _raise_oldest(failures)

    def _poll_own(self) -> None:
        import cupy as cp

        if self._synchronous_poll:
            self.polls += 1
            self._drain_own()
            return
        stream = self._poll_stream
        with cp.cuda.Device(self._device):
            if stream is None:
                stream = cp.cuda.get_current_stream()
                self._poll_stream = stream
            with stream:
                self.polls += 1
                self._finish_pending(wait=False)
                if len(self._pending) >= self.SNAPSHOTS or not self._describe.since:
                    return
                row = self._row(cp)
                if row is None:
                    # Read every flag on the owning stream before clearing.
                    self._synchronous_poll = True
                    self._drain_own()
                    return
                event, host, places, _ = row
                with self._after_the_writers(cp, stream):
                    self._slots.get(stream=stream, out=host, blocking=False)
                    if places is not None:
                        self._places.get(stream=stream, out=places, blocking=False)
                    event.record(stream)
                    self._clear_slots(cp)
                sites, describe = tuple(self._describe.since), None
                if not self._pending:
                    describe = dict(self._describe)
                    self._describe.clear()
                self._pending.append((event, row, sites, describe, self._describe.age))
                self._sent += 1
                self._describe.since = {}

    def _row(self, cp):
        """An event with host memory for one copy of the slots, or None where the computer cannot lock any."""
        import numpy as np

        size, places = int(self._slots.size), 0 if self._places is None else int(self._places.size)
        if self._pinned_host is None or self._pinned_host.shape[1] != size + places:
            from gpuwm.core.optional_pinned import try_pinned
            # A copy on its way keeps the memory it goes to: its row holds it.
            self._pinned_mem = try_pinned(
                cp, 4 * self.SNAPSHOTS * (size + places), "Could not lock health-check memory. "
                "Checking synchronously can pause stepping.")
            if self._pinned_mem is None:
                return None
            self._pinned_host = np.frombuffer(self._pinned_mem, dtype=np.uint32,
                                              count=self.SNAPSHOTS * (size + places)).reshape(self.SNAPSHOTS, -1)
            self._free_rows = [(cp.cuda.Event(disable_timing=True), row[:size], row[size:] if places else None, self._pinned_host)
                               for row in self._pinned_host]
        return self._free_rows.pop()

    def _clear_slots(self, cp) -> None:
        self._slots.fill(cp.uint32(0))
        if self._places is not None:
            self._places.fill(cp.uint32(_NO_PLACE))

    def _give_back(self, row) -> None:
        if row[3] is self._pinned_host:
            self._free_rows.append(row)

    def _finish_pending(self, *, wait: bool) -> None:
        while self._pending:
            event, row, sites, describe, age = self._pending[0]
            if wait:
                event.synchronize()
            elif not event.done:
                return
            del self._pending[0]
            self._read += 1
            host, places = row[1].copy(), None if row[2] is None else row[2].copy()
            self._give_back(row)
            self._raise_flags(host, dict.fromkeys(sites) if describe is None else describe, sites=sites, places=places,
                              age=age)
            if not self._pending and not self._describe.since:
                self._describe.clear()

    def _raise_flags(self, host, descriptions, *, sites=None, places=None, age=0) -> None:
        marked = [site for site in (descriptions if sites is None else sites) if int(host[self._index[site]])]
        if not marked:
            return
        site = marked[0]
        flags = int(host[self._index[site]])
        describe = descriptions[site] or self._describe[site]
        place = None if places is None or site not in self._place_of else int(places[self._place_of[site]])
        try:
            if place is None or place == _NO_PLACE:
                describe(flags)
            else:
                describe(flags, place)
        except (FloatingPointError, ValueError) as error:
            # The site's own text, typed, so the nested health
            # recovery answers a non-finite state found here as it
            # answers the step gate (see DeferredHealthError).  A
            # site's own refusal type is kept too (deferred_error).
            self._refuse(error if isinstance(error, DeferredHealthError)
                         else deferred_error(error, site.partition(_AT)[0]), error, marked, age, descriptions)
        except Exception as error:
            self._refuse(error, error, marked, age, descriptions)
        raise FloatingPointError(
            f"{site} reported health flags {flags:#x} but its "
            "description did not raise; a health site must refuse")

    def _refuse(self, first, error, marked, age, descriptions):
        """Raise ``first``, the oldest of ``marked``, with the ones behind it named; none is left to be raised later.

        A description may carry a ``hint``, what a user can do about that stop: it is said behind another site's too."""
        plain = getattr(self, "_plain", False)
        if plain:
            first, words = error, str(error).replace(deferred_note(), "")
            if type(first) is DeferredHealthError and first.site is None:
                first = error = FloatingPointError(words)       # check_finite, read at once
            first.args = (words, *first.args[1:])
            first._plain = True
        first._age = age
        rest = marked + self._rest()
        hints = dict.fromkeys(filter(None, (getattr(descriptions.get(site) or self._describe.get(site), "hint", None)
                                            for site in rest if site != marked[0])))
        later = dict.fromkeys(site.partition(_AT)[0] for site in rest)
        del later[marked[0].partition(_AT)[0]]
        if later and not plain:
            _add(first, "; after it these refused the state too: " + ", ".join(later) + "".join(hints))
        try:
            if first is error:
                raise first
            raise first from error
        finally:
            # An error that its own frame names keeps every description, and the card's memory they hold, alive.
            del first, error

    def _rest(self) -> list[str]:
        """The sites marked in every copy still on its way and in the slots, in order; all of them are cleared."""
        import cupy as cp

        found = []
        try:
            pending, self._pending = self._pending, []
            self._read = self._sent
            for event, row, sites, _, _ in pending:
                event.synchronize()
                found += [site for site in sites if int(row[1][self._index[site]])]
                self._give_back(row)
            sites, self._describe.since = tuple(self._describe.since), {}
            if sites:
                with cp.cuda.Device(self._device), (self._poll_stream or cp.cuda.get_current_stream()):
                    with self._after_the_writers(cp, cp.cuda.get_current_stream()):
                        host = cp.asnumpy(self._slots)
                        self._clear_slots(cp)
                found += [site for site in sites if int(host[self._index[site]])]
        except Exception:  # noqa: BLE001 - the run already failed: a read that cannot be made must not replace its reason
            pass
        return found

    @property
    def slots(self):
        return self._slots

    def _slot(self, site: str) -> int:
        i = self._index.get(site)
        if i is None:
            if len(self._index) >= int(self._slots.size):
                self._grow(site)
            i = len(self._index)
            self._index[site] = i
        return i

    def _grow(self, site: str) -> None:
        """Double the site slots (64 was a starting size, not a limit).

        Refused only inside a CUDA graph capture, where a new buffer would
        leave the captured records writing the old one and a flag would be
        lost: that is a missed health stop, so it is named.
        """
        import cupy as cp

        with cp.cuda.Device(self._device):
            stream = cp.cuda.get_current_stream()
            try:
                capturing = bool(stream.is_capturing())
            except (AttributeError, RuntimeError):
                capturing = False
            if capturing:
                raise RuntimeError(
                    f"health ledger is full at {self._slots.size} sites and "
                    f"{site!r} is first recorded inside a CUDA graph capture, "
                    "where growing it would leave the captured records writing "
                    "the old slots; build the ledger with a larger capacity")
            grown = cp.zeros(2 * int(self._slots.size), dtype=self._slots.dtype)
            with self._after_the_writers(cp, stream):
                grown[: self._slots.size] = self._slots
            self.wrote_on(stream)
            self._slots = grown

    def record(self, site: str, status, describe: Callable[[int], None], *, place=None) -> None:
        """OR ``status[0]`` into ``site``'s slot.  Device-to-device, capturable.

        ``place``: a word with the first refused column, counted along the window's rows. ``describe`` gets it behind
        the flags. Each window then has a slot of its own, because the column means nothing without its window.
        """
        import cupy as cp

        if place is not None:
            site = f"{site}{_AT}{','.join(map(str, (_WINDOW.get() or (0, 0))[:2]))}"
        i = self._slot(site)
        flags = status[:1].reshape(1)
        if flags.dtype != self._slots.dtype:
            # A site's status word may be a signed 32-bit integer (BEP's
            # error_flags carries a Fortran line number).  uint32 | int32
            # promotes to int64, which cannot be written back into the
            # uint32 slot, so every BEP and BEM run under a deferred ledger
            # crashed at its first urban call (17 combo-sweep runs,
            # 2026-10-07 round 2, hidden until then by the door's urban
            # refusal).  The words are flags: reinterpret the same 32 bits,
            # which keeps the record a view (no allocation, capturable).
            if (flags.dtype.kind not in "iu"
                    or flags.dtype.itemsize != self._slots.dtype.itemsize):
                raise TypeError(
                    f"health site {site!r} reported a {flags.dtype} status; "
                    "a status word is a 32-bit integer")
            flags = flags.view(self._slots.dtype)
        cp.bitwise_or(self._slots[i:i + 1], flags, out=self._slots[i:i + 1])
        if place is not None:
            k = self._place_of.setdefault(site, len(self._place_of))
            if self._places is None or k >= int(self._places.size):
                self._more_places(cp)
            cp.minimum(self._places[k:k + 1], place.reshape(1).view(cp.uint32), out=self._places[k:k + 1])
        self.wrote_on(cp.cuda.get_current_stream())
        self._describe[site] = describe
        self.records += 1

    def drain(self) -> None:
        """One D2H over every slot; raise for the oldest mark.

        Clearing happens BEFORE the raise so a caller that catches and
        continues does not re-raise the same historical failure for ever.
        Attached ledgers are drained too, every one of them even when an
        earlier one raised, so a recovery that catches the first refusal is
        not handed a second rank's flag from the same failed step at its
        next drain; the oldest refusal is raised.
        """
        if not self._children:
            self._drain_own()
            return
        _raise_oldest(_read_all((self, *self._children)))

    def _more_places(self, cp) -> None:
        """Room for the first refused column of twice as many windows."""
        old = self._places
        self._places = cp.full(16 if old is None else 2 * int(old.size), _NO_PLACE, dtype=cp.uint32)
        stream = cp.cuda.get_current_stream()
        if old is not None:
            with self._after_the_writers(cp, stream):
                self._places[: old.size] = old
        # The next window may write on a stream that has written nothing here yet. Once for each doubling.
        stream.synchronize()

    def _drain_own(self) -> None:
        import cupy as cp

        with cp.cuda.Device(self._device), (
                self._poll_stream or cp.cuda.get_current_stream()):
            self._finish_pending(wait=True)
            sites = tuple(self._describe.since)
            if not sites:
                self._describe.clear()
                return
            self.drains += 1
            self._sent += 1
            self._read = self._sent
            with self._after_the_writers(cp, cp.cuda.get_current_stream()):
                host = cp.asnumpy(self._slots)
                places = None if self._places is None else cp.asnumpy(self._places)
                self._clear_slots(cp)
            self._describe.since = {}
            self._raise_flags(host, self._describe, sites=sites, places=places, age=self._describe.age)
        # The synchronized read found every site healthy. Its diagnostic
        # closures are no longer needed and may own full atmospheric input
        # generations (YSU's producer-forensics mapping, for example).
        # Keep the slot indices, but release those arrays between steps;
        # record() installs the next description with the next status.
        # Failed drains retain their descriptions for inspection.
        self._describe.clear()

    def close(self) -> None:
        self.drain()


_AT = " in the window at "   # between a site and its window, in the name of a slot
_NO_PLACE = 0x7FFFFFFF


def _read_all(ledgers) -> list:
    """The refusals of all ``ledgers``, each read to its end."""
    failures = []
    for ledger in ledgers:
        try:
            ledger._drain_own()
        except Exception as error:  # noqa: BLE001 - the caller raises the oldest
            failures.append(error)
    return failures


def _raise_oldest(failures: list) -> None:
    """Raise the oldest of ``failures``, if there is one, and let go of the others."""
    if not failures:
        return
    try:
        raise min(failures, key=lambda error: getattr(error, "_age", float("inf")))
    finally:
        failures.clear()


def _add(error, words: str) -> None:
    error.args = (f"{error}{words}", *error.args[1:])


def drain_all(ledgers) -> None:
    """Drain several ledgers, every one of them, and raise the oldest refusal."""
    failures = []
    for ledger in ledgers:
        if ledger is not None:
            try:
                ledger.drain()
            except Exception as error:  # noqa: BLE001 - re-raised below
                failures.append(error)
    _raise_oldest(failures)


class NotTheState(RuntimeError):
    """A stop that says nothing of the air: the program found that it did not do what it had said it would."""


#: What no state of the air raises: such a stop, a file that is missing or cannot be written, no memory, a fault of the program.
RUN_FAULTS = (NotTheState, OSError, MemoryError, ImportError, NameError, AttributeError, TypeError, LookupError,
              AssertionError, NotImplementedError)


def first_cause(later: Exception, ledgers, guards=()) -> Exception:
    """The error a run ends with: the oldest mark a scheme left in ``ledgers``, or ``later`` where there is none.

    ``guards`` are waited for first (:func:`gpuwm.core.streaming.transfer_guards`).  What one of them finds is the cause, and
    neither it nor another of :data:`RUN_FAULTS` gives way to a mark: the mark becomes a note.  THE BREAKAGE THIS PREVENTS: a
    field that a window should have had stayed on the host, the land surface refused what it read there, and its mark came
    before the guard's own word.  The run "lost stability", went back twice and stopped at the same time of day again.

    THE BREAKAGE THIS PREVENTS: ACM2 stopped as WRF does (no level reaches the critical Richardson number, in a column it
    names), the state it left was not finite, and the run ended with "RRTMGP input validation failed", so the user looked
    at the radiation.  Read where an error leaves the run, never in a step that goes on.
    """
    for guard in guards:
        try:
            guard()
        except NotTheState as found:
            later = found
            break
        except Exception:  # noqa: BLE001 - the run already failed: a guard that cannot be read must not replace its reason
            continue
    try:
        drain_all(ledgers)
    except Exception as first:  # noqa: BLE001 - handed to the caller
        if isinstance(later, RUN_FAULTS):
            later.add_note(f"A scheme refused the state in the same run: {first}")
            return later
        mark = getattr(first, "_age", None)
        if mark is None or mark >= getattr(later, "_age", float("inf")):
            return later
        if not getattr(first, "_plain", False):
            _add(first, f"; then the run stopped with {type(later).__name__}: {later}")
        return first
    return later


def active() -> "HealthLedger | None":
    return _ACTIVE.get()


@contextmanager
def deferring(ledger: "HealthLedger | None"):
    """Route the health sites into ``ledger`` for the duration.

    ``None`` restores the historical immediate reads, which is what makes
    this safe to wrap around anything.
    """
    token = _ACTIVE.set(ledger)
    try:
        yield ledger
    finally:
        _ACTIVE.reset(token)


def read_status(status, *, site: str, describe: Callable[[int], None] | None, place=None) -> int:
    """The status word -- read now, or recorded for later and reported as 0.

    ``describe=None`` forces the immediate read, so a caller that has not
    said how to report a failure never gets a deferral it cannot describe.
    Returning ``0`` on the deferred path is exactly right: zero means "no
    fault seen", which is what every caller does nothing about, and the fault
    -- if there is one -- is reported by the drain instead.
    """
    ledger = _ACTIVE.get()
    if ledger is None or describe is None:
        return int(status[0].item())
    ledger.record(site, status, describe, place=place)
    return 0


def _array_module(cp, array):
    """``cupy`` or ``numpy``, whichever OWNS ``array``.

    ``cupy.get_array_module`` is the canonical answer and is used when it is
    there.  It is not always there: this package is driven from CPU harnesses
    that substitute a numpy-backed stand-in for the ``cp`` name
    (tests/test_wrf_legacy_radiation.py's ``_NumpyCupy`` is one), and such a
    stand-in implements the array API without implementing cupy's dispatch
    helper -- so the canonical call raises AttributeError from inside a
    finiteness CHECK, which is the one place an exception is indistinguishable
    from the thing being checked for.  The fallback answers the same question
    from the array's own type.
    """
    getter = getattr(cp, "get_array_module", None)
    if getter is not None:
        return getter(array)
    import numpy as _np

    return _np if isinstance(array, _np.ndarray) else cp


def check_finite(array, *, site: str, message: str) -> bool:
    """``bool(isfinite(array).all())`` -- read now, or recorded for later.

    The same trade as :func:`read_status`, for the eight-to-fifteen scheme
    outputs the driver validates one at a time on a radiation- or
    cumulus-due step (``physics.py:_validated_array``).  Each one was a full
    reduction FOLLOWED BY A BLOCKING READ; deferred, the reduction still
    runs -- the check is not weakened -- and only the read moves.

    Returns True when the array is known finite (or when the verdict has
    been deferred, which is the same thing as far as every caller's
    behaviour on a healthy step is concerned).
    """
    import cupy as cp

    # The array's OWN module, not this one's.  ArWen drives several of these
    # sites from a CPU harness that monkeypatches the scheme module's ``cp``
    # to numpy (tests/test_physics_driver.py's WSM6 SR case), and a hard
    # ``cupy.isfinite`` there raises ``TypeError: Unsupported type
    # numpy.ndarray``.  Found by their own suite, which is what it is for.
    xp = _array_module(cp, array)
    ledger = _ACTIVE.get()
    if ledger is None or xp is not cp:
        return bool(xp.isfinite(array).all())
    status = cp.logical_not(cp.isfinite(array).all()).astype(
        cp.uint32).reshape(1)
    ledger.record(site, status,
                  lambda _flags: _raise_nonfinite(message))
    return True


def _raise_nonfinite(message: str) -> None:
    raise DeferredHealthError(message + deferred_note())


class DeferredHealthError(FloatingPointError):
    """A non-finite model state found at a deferred health drain, typed.

    Still a :class:`FloatingPointError` with the site's own text, so every
    reader that matched the untyped error still matches.  Typed so that the
    nested health recovery (:mod:`gpuwm.stability_recovery`) answers it.
    THE BREAKAGE: on a default run the ledger is on, and a blow-up is nearly
    always found here (the step's own arrays are checked a few steps late)
    rather than at the per-step gate; the recovery took only the gate's and
    the full-state validator's types, so a nested run that blew up ended with
    a receipt of ``attempts: []`` and ``failures: []`` and no retry (3.0.5
    front-door run, a 12-3 km nest started at a 600 s step).
    """

    def __init__(self, message, *, site=None):
        super().__init__(message)
        self.site = None if site is None else str(site)
        self.phase = self.site or ""
        self.variable = None

    def __reduce__(self):
        return (_rebuild_deferred, (_refusal_kind(type(self)), str(self), self.site))


_DEFERRED_KINDS: dict[type, type] = {}


def _refusal_kind(cls) -> type:
    for kind in cls.__mro__[1:]:
        if kind not in (DeferredHealthError, FloatingPointError) and issubclass(kind, (FloatingPointError, ValueError)):
            return kind
    return FloatingPointError


def _deferred_class(kind: type) -> type:
    """DeferredHealthError that is also ``kind``, one class per kind.

    THE BREAKAGE: a site may refuse with a type of its own, documented as
    what a caller catches; ACM2's AcmFatal is WRF's wrf_error_fatal
    ('RIBX never exceeds RIC', module_bl_acm.F:464-470).  Since 3.0.5 the
    drain replaced it with a bare DeferredHealthError, so on every default
    run (the ledger is on) ``except AcmFatal`` caught nothing.  The class is
    both: the recovery still answers it, the site's type still matches, and
    its name, text and recovery receipt row are DeferredHealthError's as
    before.  A kind with its own constructor (HealthCheckError takes a
    report) keeps the bare DeferredHealthError.

    The same for a ValueError.  THE BREAKAGE: RUC, RRTMGP, the cloud fraction
    and others refuse a state with a ValueError, and only FloatingPointError
    was typed here, so where one of them saw the unstable state first (3 km,
    Thompson 28 and RUC, a 45 s step: "p8w must be finite") a nested run was
    not taken back to a shorter step.  Which of them sees it first is chance.
    """
    if (kind is FloatingPointError or issubclass(kind, DeferredHealthError)
            or kind.__init__ not in (FloatingPointError.__init__, ValueError.__init__)):
        return DeferredHealthError
    cls = _DEFERRED_KINDS.get(kind)
    if cls is None:
        cls = _DEFERRED_KINDS[kind] = type(
            "DeferredHealthError", (DeferredHealthError, kind),
            {"__module__": __name__, "__doc__": DeferredHealthError.__doc__})
    return cls


def _rebuild_deferred(kind: type, message: str, site):
    return _deferred_class(kind)(message, site=site)


def deferred_error(error: FloatingPointError | ValueError, site=None) -> DeferredHealthError:
    """The DeferredHealthError a drain raises for ``error``, keeping its type."""
    return _deferred_class(type(error))(str(error), site=site)


def deferred_note(ledger: "HealthLedger | None" = None) -> str:
    """The sentence appended to a deferred failure, so nobody is misled."""
    return (" (detected at a deferred health drain, so the run advanced past "
            "the step that produced it; re-run with the ledger disabled to "
            "stop on the exact step: run the forecast stage again with "
            "--health-debug, e.g. gpuwm sim ... --health-debug)")


def masked_clear(mask, array) -> None:
    """``array[...] = where(mask, 0, array)`` as ONE predicated in-place pass.

    Same written values, no temporary, and -- the reason it is here -- no
    host branch: the caller that used to skip this work when nothing was
    masked can now run it unconditionally, which is what makes its launch
    sequence independent of the data.  When the mask is empty the kernel
    reads the mask and writes nothing.

    Bit-exact by construction: it is a select-and-store with no arithmetic,
    so a lane that is not cleared keeps the bits it already had.
    """
    import cupy as cp

    xp = _array_module(cp, array)
    if xp is not cp:
        # Same reason as :func:`check_finite`: a CPU harness reaches here
        # with numpy arrays, and the point of this function is the written
        # VALUES, which numpy's own ``where`` produces identically.
        array[...] = xp.where(mask, xp.float32(0.0), array)
        return

    global _MASKED_CLEAR
    if _MASKED_CLEAR is None:
        _MASKED_CLEAR = cp.ElementwiseKernel(
            "bool m", "float32 a", "if (m) { a = 0.0f; }",
            "gpuwm_masked_clear")
    # The KF mask arrives as (1, ny, nx) so it broadcasts over the 3-D rates;
    # a 2-D carrier needs it back at (ny, nx), because an ElementwiseKernel
    # broadcasts its INPUTS but writes its output in place and will not
    # broadcast the destination.
    if mask.ndim == array.ndim + 1 and mask.shape[0] == 1:
        mask = mask[0]
    _MASKED_CLEAR(mask, array)


_MASKED_CLEAR = None

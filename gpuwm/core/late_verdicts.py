"""Health verdicts that are read a little later, so that a run does not stand still for them.

Two checks of a forecast made the host wait until the card had finished all its queued work: the scan of every field after
each fourth outer step, and the guards of a radiation call (cloud words, day columns, seeds, radii).  Each wait empties the
card's queue: the card then idles while Python queues the next step.

:class:`LateVerdicts` copies such a verdict into locked host memory behind the work it judges and looks at it when the card
has written it.  Nothing is checked less: the same words are read by the same code, which raises the same error.  What
changes is when:

* :meth:`~LateVerdicts.poll`, once an outer step, reads what has arrived and WAITS for a verdict that is
  :data:`STEPS_LATE` outer steps old, so a run that goes bad stops at most that many outer steps behind the check that
  found it.  No more than ``most_pending`` verdicts are ever on their way.
* :meth:`~LateVerdicts.drain` waits for all of them.  The run does that before a history frame, a checkpoint, a file of
  another stream, a nest move and its end, so none of these is ever made from a state behind a refused one.

``GPUWM_LATE_VERDICTS=0`` reads every verdict at once, as does ``health_debug``.  Domains in tiles or on several cards read
theirs as before.
"""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
import os
from typing import Callable

ENV = "GPUWM_LATE_VERDICTS"

#: Outer steps a verdict may be behind the state it judges.  One is enough for the card never to run dry between two steps;
#: two measured the same (228.0 ms a step of a 256 x 256 outer and 255 x 255 inner grid, RTX 5070 Ti) and would only let a
#: bad state live longer.
STEPS_LATE = 1


class LateVerdicts:
    """The verdicts of one run that are on their way to the host, oldest first."""

    def __init__(self, most_pending: int = 6) -> None:
        self.most_pending = max(1, int(most_pending))
        #: The outer step under way, or the last one done.
        self.step = 0
        #: How many were queued, and how many of them the host had to wait for.
        self.queued = self.waited = 0
        self._pending: deque = deque()
        self._scans: dict[int, int] = {}
        self._good = -1
        self._bad = False

    def __len__(self) -> int:
        return len(self._pending)

    def queue(self, value, verdict: Callable, *, step: int | None = None, phase: str | None = None, scan: bool = False) -> None:
        """Copy ``value`` (a CuPy array) to the host behind the work queued so far; ``verdict(host copy)`` raises if it is bad.

        The array may be written again right away: the copy is ordered with the launches of its stream.  ``scan`` marks one of
        the verdicts that :meth:`good_through` counts, the scan of a whole domain behind ``step``.
        """
        import cupy as cp
        import numpy as np

        step = self.step if step is None else int(step)
        while len(self._pending) >= self.most_pending:
            self._read_oldest()
        value = cp.ascontiguousarray(value)
        nbytes = int(value.nbytes)
        from gpuwm.core.optional_pinned import try_pinned
        memory = try_pinned(cp, nbytes, "Could not lock memory for late health checks. They are read at once, "
                                        "which can pause stepping.")
        if memory is None:
            verdict(cp.asnumpy(value))
            return
        host = np.frombuffer(memory, dtype=value.dtype, count=int(value.size)).reshape(value.shape)
        value.get(out=host, blocking=False)
        event = cp.cuda.Event(disable_timing=True)
        event.record()
        from gpuwm.core.health_ledger import next_age
        self.queued += 1
        if scan:
            self._scans[step] = self._scans.get(step, 0) + 1
        # ``value`` is kept until its copy is done; the memory it goes to is held by ``host``.
        self._pending.append((event, host, verdict, value, step, phase, scan, next_age()))

    def _read_oldest(self) -> None:
        event, host, verdict, _, step, phase, scan, age = self._pending[0]
        if not event.done:
            self.waited += 1
            event.synchronize()
        self._pending.popleft()
        try:
            verdict(host.copy())
        except Exception as error:
            self._bad = True
            error._age = age
            if self.step > step:
                behind = self.step - step
                error.args = (f"{error} (the state behind outer step {step}; read {behind} outer step{'s' * (behind > 1)} later)",
                              *error.args[1:])
            # What was queued behind it judges a state that came out of this one.
            self._pending.clear()
            raise
        if scan:
            self._scans[step] -= 1
            if not self._scans[step]:
                del self._scans[step]
                self._good = max(self._good, step)

    def poll(self) -> None:
        """Read the verdicts that have arrived, and wait for one that is :data:`STEPS_LATE` outer steps old."""
        while self._pending and (self._pending[0][0].done or self.step - self._pending[0][4] >= STEPS_LATE):
            self._read_oldest()

    def drain(self) -> None:
        """Wait for every verdict on its way and read it."""
        while self._pending:
            self._read_oldest()

    def good_through(self, step: int) -> bool:
        """Whether a scan queued behind ``step`` or a later one came back good, and nothing before it is still on its way."""
        return (not self._bad and self._good >= int(step)
                and all(entry[4] > int(step) for entry in self._pending))


class HealthDesk:
    """What a run's caller asks of its health between two outer steps (``model.queue_health_scan``, ``model.healthy_at``)."""

    def __init__(self, late: LateVerdicts | None, validators, ledgers, step: Callable[[], int]) -> None:
        import threading

        self.late, self._validators, self._ledgers, self._step = late, validators, ledgers, step
        self._marks: dict[int, tuple] = {}
        self._good = -1
        self._thread = threading.get_ident()

    def queue_scan(self, *, phase: str) -> int:
        """Scan every whole domain as it stands now; one verdict for all of them. Returns the outer step it judges."""
        if self._validators is None:
            raise RuntimeError("the run is over: there is nothing left to scan")
        step = int(self._step())
        queue_scans(self.late, self._validators, step=step, phase=phase)
        ledgers = [ledger for ledger in self._ledgers.values() if ledger is not None]
        self._marks[step] = tuple((ledger, ledger.mark()) for ledger in ledgers)
        if self.late is None:
            for ledger in ledgers:
                ledger.drain()
            self._good = max(self._good, step)
        return step

    def healthy_at(self, step: int) -> bool:
        """See :meth:`gpuwm.core.model.ExperimentState.healthy_at`."""
        import threading

        step = int(step)
        if self._good >= step:
            return True
        marks = self._marks.get(step)
        if marks is None or self.late is None:
            return self._good >= step
        if threading.get_ident() == self._thread:
            for ledger, _ in marks:
                ledger.poll()
            self.late.poll()
        if not (self.late.good_through(step) and all(ledger.read_through(mark) for ledger, mark in marks)):
            return False
        self._good = step
        for old in [known for known in self._marks if known <= step]:
            del self._marks[old]
        return True

    def close(self) -> None:
        """The run is over: keep what is known to be good and let go of the domains, whose memory the caller may want back."""
        for step, marks in self._marks.items():
            if self.late is not None and self.late.good_through(step) and all(
                    ledger.read_through(mark) for ledger, mark in marks):
                self._good = max(self._good, step)
        self._validators = self._ledgers = None
        self._marks = {}


def queue_scans(late: LateVerdicts | None, validators, *, step: int, phase: str, only=None) -> None:
    """Scan the domains of ``validators`` as they stand: read later through ``late``, or at once where that is None.

    A validator that has no late form (a domain in tiles, a split one) is read at once.
    """
    parts = []
    for gid, validator in validators.items():
        if only is not None and gid not in only:
            continue
        named = f"{phase}.d{gid:02d}"
        try:
            queue_scan = None if late is None else validator.queue_scan
        except AttributeError:
            queue_scan = None
        if queue_scan is None:
            validator.require_healthy(phase=named)
            continue
        part = queue_scan(phase=named)
        if part is not None:
            parts.append(part)
    if late is None:
        return
    import cupy as cp

    if not parts:
        parts.append((cp.zeros(1, cp.uint8), lambda host: None))
    sizes = [int(words.size) for words, _ in parts]
    checks = [verdict for _, verdict in parts]

    def verdict(host):
        start = 0
        for size, check in zip(sizes, checks):
            check(host[start:start + size].copy())
            start += size

    late.queue(cp.concatenate([words for words, _ in parts]), verdict, step=step, phase=phase, scan=True)


#: The run whose resident domain steps now; the guards of a radiation call hand their flags to it.
_ACTIVE: ContextVar[LateVerdicts | None] = ContextVar("gpuwm_late_verdicts", default=None)


def stopped_at_seam(failure) -> bool:
    """Whether ``failure`` ended the run between two steps because its next boundary file is late: the door then writes a
    checkpoint of the state as it stands."""
    return bool(getattr(failure, "at_seam", False))


def active() -> LateVerdicts | None:
    return _ACTIVE.get()


@contextmanager
def using(late: LateVerdicts | None):
    """Route the guards read in this context through ``late``; None reads them at once."""
    token = _ACTIVE.set(late)
    try:
        yield late
    finally:
        _ACTIVE.reset(token)


def for_run(*, health_debug: bool = False) -> LateVerdicts | None:
    """The verdicts of one run, or None where each is to be read at once."""
    if health_debug or os.environ.get(ENV, "").strip().lower() in ("0", "false", "no", "off"):
        return None
    try:
        import cupy
        if not cupy.cuda.runtime.getDeviceCount():
            return None
    except Exception:  # noqa: BLE001 - a harness without a card reads at once
        return None
    return LateVerdicts()


__all__ = ["ENV", "STEPS_LATE", "HealthDesk", "LateVerdicts", "active", "for_run", "queue_scans", "stopped_at_seam", "using"]

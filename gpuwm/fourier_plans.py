"""Plans of the card's Fourier library: one thread at a time uses the library, and a plan goes to its next user.

THE BREAKAGE: every member of an ensemble made plans of its own and destroyed them at its end, in a thread of its own.
NVIDIA's cuFFT (12.4) does not hold that: 18 threads that only transform patterns of 25 x 25 and end stopped after 2 to 328
rounds with a read at an empty address or CUFFT_INTERNAL_ERROR, and 36 members on one card were lost when the second half
of them started. With the plans handed on and the library used in turn 300 rounds ran every time, in a quarter of the time.

:func:`plan_of` gives a plan that stays its owner's until the owner ends and then goes to the next one that asks for the
same shape; :func:`alone` is for whoever makes and destroys plans of a passing size.
"""
from __future__ import annotations

from contextlib import contextmanager
import threading
import weakref

_LOCK = threading.RLock()
#: (card, shape, kind) -> rows of [weak reference to the owner, name, plan]
_ROWS: dict[tuple, list] = {}


class Plan:
    """``with plan:`` runs the transforms of ``cupy.fft`` in it, while no other thread uses the library.

    The stream it ran on last is kept: another stream waits for that one's work, which may still be in the plan's work area.
    """

    def __init__(self, plan):
        self.plan, self.stream = plan, None

    def __enter__(self):
        import cupy as cp

        _LOCK.acquire()
        try:
            stream = cp.cuda.get_current_stream()
            if self.stream is not None and self.stream.ptr != stream.ptr and not stream.is_capturing():
                stream.wait_event(self.stream.record())
            self.stream = stream
            return self.plan.__enter__()
        except BaseException:
            _LOCK.release()
            raise

    def __exit__(self, *raised):
        try:
            return self.plan.__exit__(*raised)
        finally:
            _LOCK.release()


def _ended(owner):
    return owner is None or isinstance(owner, threading.Thread) and not owner.is_alive()


def plan_of(work, *, owner=None, name="", kind="C2C") -> Plan:
    """The plan for transforms of ``work`` over its last two axes, for ``owner``: this thread, or an object that lives as
    long as it needs the plan. An owner with several plans of one shape in use at once tells them apart by ``name``."""
    import cupy as cp
    from cupyx.scipy.fft import get_fft_plan

    owner = threading.current_thread() if owner is None else owner
    with _LOCK:
        rows = _ROWS.setdefault((int(cp.cuda.runtime.getDevice()), tuple(work.shape), kind), [])
        for row in rows:
            if row[0]() is owner and row[1] == name:
                return row[2]
        row = next((row for row in rows if _ended(row[0]())), None)
        if row is None:
            row = [None, None, Plan(get_fft_plan(work, axes=(-2, -1), value_type=kind))]
            rows.append(row)
        row[:2] = weakref.ref(owner), name
        return row[2]


@contextmanager
def alone():
    """Nobody else uses the library in here, and none of its work is left on the card at either end."""
    import cupy as cp

    with _LOCK:
        cp.cuda.Device().synchronize()
        try:
            yield
        finally:
            cp.cuda.Device().synchronize()

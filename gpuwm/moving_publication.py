"""Keep tentative terrain receipts and notifications private to one worker.

Static preparation asks these questions as well, also in the preparation
wheel (rw-wps), which holds no forecast: this module imports none of the
moving child's others.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial
from pathlib import Path

_pending = ContextVar("pending_geography_publication", default=None)
#: The window of a following child's chain that prepares ahead (gpuwm.moving_window._Window).
_current = ContextVar("moving_window", default=None)


def active():
    return _current.get() is not None


def _stamp(path):
    st = Path(path).stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


@contextmanager
def holding():
    records = _Publications()
    token = _pending.set(records)
    try:
        yield records
    finally:
        _pending.reset(token)


def defer(callback, *args, **kwargs):
    pending = _pending.get()
    if pending is None:
        return False
    pending.append(partial(callback, *args, **kwargs))
    return True


def announce(*args, **kwargs):
    if not defer(print, *args, **kwargs):
        print(*args, **kwargs)

class _Publications(list):
    def __init__(self):
        super().__init__()
        self.sources = {}


def watch(*paths):
    """Record each local input before the first speculative read."""
    pending = _pending.get()
    if pending is not None:
        for path in paths:
            if path not in pending.sources:
                pending.sources[path] = _stamp(path)


def foreground_only():
    if _pending.get() is not None:
        raise RuntimeError("source acquisition must wait for the actual segment")

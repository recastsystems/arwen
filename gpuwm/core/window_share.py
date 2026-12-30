"""Where a step finds what the windows before it have computed already.

A domain in tiles steps window after window; `tilestream.window_bands` hands finished columns from one to the next.
The code of a step asks here, so it needs to know nothing of tiles: `group` answers None in every other run.
"""
from contextlib import contextmanager
from contextvars import ContextVar

_NOW = ContextVar("gpuwm_window_share", default=None)


@contextmanager
def sharing(bands, buffer):
    """Run the block, the step of one window, with ``bands`` for the state ``buffer``."""
    token = _NOW.set((bands, buffer))
    try:
        yield
    finally:
        _NOW.reset(token)


def group(name, state):
    """The bands of group ``name`` for the window ``state`` holds, or None."""
    now = _NOW.get()
    if now is None or now[1] is not state:
        return None
    return now[0].groups.get(name)

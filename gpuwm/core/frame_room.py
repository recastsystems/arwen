"""Room on the interpreter's frame stack for the step loop.

CPython 3.11 to 3.13, and 3.14 in its first releases, keep the frames of
running functions on a stack made of 16 KB pieces (Python/pystate.c,
``push_chunk``).  A call that does not fit the piece in use maps a new one, and
its return unmaps it (``_PyThreadState_PopFrame``); none is kept for the next
call.  Where a function called hundreds of times a step happens to begin on the
border of two pieces, each of those calls costs an ``mmap``, a page fault and a
``munmap``.  Later releases of 3.14 keep a spare piece.

THE BREAKAGE THIS PREVENTS: which functions meet a border depends on the size of
every frame below them.  One more local name in the model's step callback and
one more in the solver's step, neither slow by itself, moved a border into the
launches of a step, and every step of a small nest took milliseconds longer.

:func:`with_room` calls a function from an ordinary frame that asks for a large
stack.  It gets a piece of its own, and more than 200 KB of that piece stay free
for the calls made below it, about fifteen of the usual pieces.  The unused part
of the frame is never touched, so it costs address space and no memory.

Room is a convenience and never a condition: where the frame cannot be made or
cannot begin, the function is called without it.
"""
from __future__ import annotations

from functools import wraps
from types import FunctionType

#: Stack slots (8 bytes each) the outer frame asks for.  The interpreter doubles a piece until the frame fits, so
#: 256 KB and the frame's own words make a piece of 512 KB.
SLOTS = 32768


def _call(inside):
    return inside()


def _wide_call(slots=SLOTS):
    """:func:`_call` in a frame of ``slots``, or ``None`` where this interpreter does not make one.

    The interpreter reserves the stack a code object names and uses what its instructions need: a larger number is valid.
    """
    try:
        wide = FunctionType(_call.__code__.replace(co_stacksize=slots), globals(), _call.__name__)
        return wide if wide(lambda: slots) == slots else None
    except Exception:  # noqa: BLE001 - whatever it is, the loop runs without room
        return None


_WIDE = _wide_call()


def with_room(function):
    """``function``, called so that no call below it meets the border of a piece of the frame stack."""
    @wraps(function)
    def roomy(*args, **kwargs):
        begun = False

        def inside():
            nonlocal begun
            begun = True
            return function(*args, **kwargs)

        wide = _WIDE
        if wide is not None:
            try:
                return wide(inside)
            except Exception:
                if begun:                   # the function's own error
                    raise
        return function(*args, **kwargs)    # the frame did not begin (no memory for it)
    return roomy


__all__ = ["SLOTS", "with_room"]

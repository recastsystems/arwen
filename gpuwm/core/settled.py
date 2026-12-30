"""Answers the host works out once and keeps until a switch changes.

Every launch of a step asks which kernel it takes, and the answer comes from environment switches, the numerics mode and
whether an adjoint watches.  A step of the default suite asked the environment two thousand times and got the words of
the step before.  :func:`by_switches` keeps such an answer in one table.  The table is thrown away, whole, as soon as
any of these is not what it was when the table was begun:

* any word of ``os.environ``: added, changed or removed, by whatever route (the check compares the environment's own
  dictionary with a copy, 0.2 us, so nobody has to announce a change);
* the numerics mode a process has fixed (``gpuwm.numerics._mode``) and WRF-exact (``gpuwm.wrf_exact.ENABLED``);
* a launch observer or a seam handler attached or taken off (the regional adjoint);
* one of the functions and values the answers are made of (``RULES``) replaced by another.

A step looks once, when it begins (:func:`for_a_step`).

An answer that depends on anything else does not belong here, or carries it in its arguments.  A call that raises
keeps nothing: a refusal is worked out, and raised, each time.
"""
from __future__ import annotations

import os
import sys
import threading
import weakref
from contextlib import contextmanager
from functools import wraps
from operator import is_, itemgetter

import numpy as np

from gpuwm.core import ad_seams, launch_observer

__all__ = ["Launches", "RULES", "answers", "by_card", "by_configuration", "by_domain", "by_switches", "capturing", "card", "domain",
           "for_a_step", "forget", "form", "layout", "words"]

#: Module -> the names in it, functions and values, that decide an answer besides the environment.  A module that is not
#: imported counts as absent and is not imported for the question (importing gpuwm.wrf_exact would fix its mode).
RULES: dict[str, tuple[str, ...]] = {
    "gpuwm.numerics": ("_mode", "mode", "_resolve"),
    "gpuwm.wrf_exact": ("ENABLED", "effective_options"),
    "gpuwm.core.launch_observer": ("OBSERVER", "observed"),
    "gpuwm.core.ad_seams": ("HANDLER", "seam"),
    "gpuwm.core.regional_speed": ("wrf_exact_requested", "_mode_now", "_adjoint_attached", "strict_requested",
                                  "fast_defaults_active", "requested_by", "all_fast_requested", "_resolve_mode",
                                  "fast_default_holds", "_DEFAULT_TAKEN"),
    "gpuwm.core.arwen_plus": ("on", "holds", "requested", "_word", "_les_fast", "les_child", "moist_coordinates",
                              "_CHILD_PARTS", "_RUN_OFF"),
    "gpuwm.core.les_fast": ("selected", "_qualified"),
    "gpuwm.core.storm_platform": ("audited_device", "checked"),
    "gpuwm.core.preflight": ("live_device_local_memory_profile",),
}

#: More answers than this belong to configurations that are gone (an adaptive clock makes one for each step length).
MOST = 4096

#: So many nests of one process keep the table of their step.
NESTS = 16

#: So many calls of one function of :func:`by_domain` later, an answer nobody asked for again goes: a few steps.
IDLE = 60

_ABSENT = object()
_WORDS = (bool, int, float, str, np.bool_, np.int32, np.int64, np.float32, np.float64)
_NOW: tuple = (None, None, {})


def _no_nest():
    return None


#: What was settled for the nest that asks (gpuwm.core.arwen_plus puts its own question here), or None.  Nests of one process
#: that run different parts of the fast steps each have a table of their own.
nest = _no_nest


_HOMES: tuple = ()          # (the modules as last seen, for each a getter of its names and its namespace)


def _rules() -> tuple:
    """The rules as they are now.  Asked for each launch, so it reads the modules' own namespaces."""
    global _HOMES
    modules = tuple(map(sys.modules.get, RULES))
    try:
        if modules != _HOMES[0]:
            raise KeyError
        return tuple([pick(names) for pick, names in _HOMES[1]])
    except (KeyError, IndexError):
        pass
    rows = [(itemgetter(*names), vars(owner)) for owner, names in zip(modules, RULES.values()) if owner is not None]
    try:
        found = tuple([pick(names) for pick, names in rows])
        _HOMES = (modules, rows)
        return found
    except KeyError:                        # half imported, or a stand-in of a test
        return tuple([tuple([vars(owner).get(name) for name in names])
                      for owner, names in zip(modules, RULES.values()) if owner is not None])


def answers() -> dict:
    """The table that holds for the switches as they are now; an empty one when a switch has changed."""
    global _NOW
    table = _HERE.step
    if table is not None and launch_observer.OBSERVER is None and ad_seams.HANDLER is None and len(table) < MOST:
        return table
    environ = os.environ
    words = getattr(environ, "_data", environ)
    seen, rules, table = _NOW
    now = _rules()
    if words != seen or now != rules or len(table) >= MOST:
        table = {}
        _NOW = (dict(words), now, table)
    whose = nest()
    if whose is None:
        return table
    own = table.get((nest, whose))
    if own is None or len(own) >= MOST:
        own = table[nest, whose] = {}
    return own


class _Here(threading.local):
    """The step this thread is in.

    THE BREAKAGE THIS PREVENTS: ensemble members step on threads of their own.  With one step for the whole process,
    a member that began inside another's step and ended after it put that step's table back for good, and every later
    run of the process kept the answers of switches that had changed since."""
    step: dict | None = None    # the table, while a step runs that began with the table of the step before
    last: tuple = ()            # the tables the last steps began with, one for each nest that steps here


_HERE = _Here()


def for_a_step(step):
    """Look at the switches once when ``step`` begins, and not again for each of its few hundred questions.

    Only from the second step on that begins with the same table: the first one may fix the numerics mode on its way.
    An observer or a seam handler attached inside the step is still seen at once.  A switch changed by another thread
    in the middle of a step holds from the next step on."""
    @wraps(step)
    def stepped(*args, **kwargs):
        here = _HERE
        before, table = here.step, answers()
        here.step = table if any(table is one for one in here.last) else None
        here.last = (table, *[one for one in here.last if one is not table][:NESTS - 1])
        try:
            return step(*args, **kwargs)
        finally:
            here.step = before
    return stepped


@contextmanager
def outside_the_step():
    """Questions about another nest than the one this thread steps."""
    before, _HERE.step = _HERE.step, None
    try:
        yield
    finally:
        _HERE.step = before


def by_switches(function):
    """Keep ``function``'s answers, by its positional arguments, in :func:`answers`.

    An argument that cannot be hashed (an environment handed in as a mapping) is asked about afresh each time."""
    @wraps(function)
    def settled(*args, **kwargs):
        if kwargs:
            return function(*args, **kwargs)
        table = answers()
        key = (settled, args)
        try:
            found = table.get(key, _ABSENT)
        except TypeError:
            return function(*args)
        if found is _ABSENT:
            found = function(*args)
            if answers() is table:          # the call itself may have fixed the numerics mode
                table[key] = found
        return found
    return settled


def card() -> int | None:
    """The card current on this thread, or None where there is none (sources read without a card, stand-ins)."""
    global _GET_DEVICE
    if _GET_DEVICE is None:
        if "cupy" not in sys.modules:       # nobody in this process has asked for a card: a price is reckoned without one
            return None
        try:
            from cupy.cuda.runtime import getDevice
        except ImportError:
            return None
        _GET_DEVICE = getDevice
    try:
        return _GET_DEVICE()
    except Exception:                       # no card: the function itself says what it needs
        return None


_GET_DEVICE = None


def by_card(*, rests_on=None):
    """Keep a function's answers by card, by arguments and by switches: for the getters of kernel handles.

    A getter finds its module by a lock and a dictionary, and ``RawModule.get_function`` builds a new handle for each
    launch; the handle of the launch before is the same function of the same module.  ``rests_on`` returns what else
    the answer rests on, as a tuple (context variables, a lower getter that may be replaced); it is part of the key."""
    def decorate(function):
        @wraps(function)
        def settled(*args, **kwargs):
            here = card()
            if here is None:
                return function(*args, **kwargs)
            table = answers()
            key = (settled, here, args, tuple(kwargs.items()) if kwargs else None,
                   rests_on() if rests_on is not None else None)
            try:
                found = table.get(key, _ABSENT)
            except TypeError:
                return function(*args, **kwargs)
            if found is _ABSENT:
                found = function(*args, **kwargs)
                if answers() is table:
                    table[key] = found
            return found
        return settled
    return decorate


def by_configuration(*, rests_on=None):
    """Keep a function's answers for a run's configuration: arguments are words, None and ``RunConfig`` objects.

    A configuration is frozen, so it is known by its identity and kept in the table beside the answer (hashing its
    several hundred fields would cost more than the answer).  Any other object as an argument is asked about afresh.
    ``rests_on`` returns what else the answer rests on: a tuple of objects known by identity, and kept like the
    configuration, and one hashable word known by its value."""
    def decorate(function):
        @wraps(function)
        def settled(*args, **kwargs):
            if kwargs:
                return function(*args, **kwargs)
            kinds = _FROZEN or _frozen()
            for value in args:
                if type(value) not in kinds:
                    return function(*args)
            rest, word = rests_on() if rests_on is not None else _NOTHING
            table = answers()
            key = (settled, *map(id, args), *map(id, rest), word)
            known = table.get(key)
            if known is None:
                said = function(*args)
                again, word_again = rests_on() if rests_on is not None else _NOTHING
                if answers() is table and word == word_again and all(a is b for a, b in zip(rest, again)):
                    table[key] = (said, args, rest)
                return said
            return known[0]
        return settled
    return decorate


_DOMAINS: "weakref.WeakKeyDictionary[object, dict]" = weakref.WeakKeyDictionary()


def domain(state) -> dict:
    """The settled table of one domain: what its launches worked out from its own arrays.

    It lives as long as the state.  Whoever keeps something here keeps beside it the arrays, the configuration and the
    :func:`answers` it was worked out from, and uses it again only while each of them is the very object it was.  A
    stand-in that cannot be a weak key gets a table of its own each time, so nothing is kept for it."""
    try:
        return _DOMAINS[state]
    except KeyError:
        table = _DOMAINS[state] = {}
        return table
    except TypeError:
        return {}


def let_go(state) -> None:
    """Drop the settled table of a domain whose arrays are given back while its state object lives on.

    THE BREAKAGE: a nest that moves with its fields held in main memory gives its arrays back before the new ones are
    made; the bindings kept 130 of its 185 MB, and the move needed room for nearly a second nest."""
    try:
        _DOMAINS.pop(state, None)
    except TypeError:                   # a stand-in that cannot be a weak key has no table
        pass


class _Reader:
    """``state`` for the length of one binding: it writes down every attribute and scratch slot the binding reads.

    THE BREAKAGE: a table that named by hand what a launch rests on would go wrong in silence on the first array added
    to that launch and not to the table: the domain would step on the array of an earlier step."""
    __slots__ = ("_state", "read", "slots", "whole")

    def __init__(self, state):
        self._state, self.read, self.slots, self.whole = state, {}, {}, True

    def __getattr__(self, name):
        if name == "scratch":
            return self._slot
        try:
            value = getattr(self._state, name)
        except AttributeError:
            self.read[name] = _ABSENT
            raise
        # A method reads what it likes, and a table or an object may be given other arrays and stay the same object:
        # neither can be looked at again by its name, so such a binding is made afresh each time.
        self.whole = self.whole and (value is None or type(value) in _WORDS or _an_array(value))
        self.read[name] = value
        return value

    def _slot(self, shape, slot, *args, **kwargs):
        array = self.slots[slot] = self._state.scratch(shape, slot, *args, **kwargs)
        return array

    def let_go(self) -> None:
        """The binding is done: a launch that kept this keeps the state no longer alive, and reads it as it is then.

        A stand-in that takes no weak reference stays held: nothing is kept for it (:func:`domain`), so it goes with
        its launch."""
        self.read, self.slots = {}, {}
        try:
            self._state = weakref.proxy(self._state)
        except TypeError:
            pass


def _stands(state, read, slots) -> bool:
    """Whether everything a binding read is still what it read."""
    for name, held in read:
        now = getattr(state, name, _ABSENT)
        if now is not held and not (type(now) in _WORDS and type(held) is type(now) and repr(now) == repr(held)
                                    or _alike(held, now)):
            return False
    held = getattr(state, "_scratch", {})
    return all([held.get(slot) is array for slot, array in slots])


def _an_array(value) -> bool:
    return hasattr(value, "strides") and hasattr(value, "dtype")


def _alike(held, now) -> bool:
    """The same object, or another view of the same words: a level cut out of an array is a new object each time."""
    if held is now:
        return True
    import cupy as cp
    return (isinstance(held, cp.ndarray) and isinstance(now, cp.ndarray) and held.data.ptr == now.data.ptr
            and held.shape == now.shape and held.strides == now.strides and held.dtype == now.dtype)


def _parts(values, objects: list, words: list) -> None:
    """Split arguments into arrays and other objects, compared by identity, and words, compared by value."""
    for value in values:
        if isinstance(value, (tuple, list)):
            words.append(len(value))
            _parts(value, objects, words)
        elif value is None or isinstance(value, (bool, int, float, str, np.generic)):
            words.append((type(value), value, value == 0 and str(value)))       # -0.0 is not 0.0
        else:
            objects.append(value)


def by_domain(rests_on=None):
    """Keep what ``function(state, cfg, ...)`` binds for a launch: the same answer while every array, constant and scratch
    slot it read from ``state`` is the one it read, and ``cfg``, the other arguments and the switches are what they were.

    Only for a function that binds and does not launch.  A table or an object read from ``state`` cannot be watched
    this way, and neither can a method: a binding that reads one is made afresh each time; hand it the array.  ``rests_on`` returns the module's own words that may be
    replaced.  The answers of the last few steps' distinct numbers are kept: one for each field and stage."""
    def decorate(function):
        @wraps(function)
        def settled(state, cfg, *args, **kwargs):
            if type(state) is _Reader:      # a part of a larger binding: what it reads is what that one reads
                return function(state, cfg, *args, **kwargs)
            objects, words = [cfg], []
            _parts(args, objects, words)
            for name, value in kwargs.items():
                words.append(name)
                _parts((value,), objects, words)
            words = (tuple(words), rests_on() if rests_on is not None else None, card())
            table, turn = domain(state).setdefault(settled, ({}, [0]))
            turn[0] += 1
            held = table.get(words)
            if (held is not None and held[0] is answers() and len(held[1]) == len(objects)
                    and all(map(_alike, held[1], objects)) and _stands(state, held[2], held[3])):
                held[5] = turn[0]
                return held[4]
            table.pop(words, None)          # what it held may be large; it goes before anything new is made
            reader = _Reader(state)
            found = function(reader, cfg, *args, **kwargs)
            # An answer not asked for lately is that of a step length gone by; it would keep a replaced array alive.
            for old in [key for key, one in table.items() if turn[0] - one[5] > IDLE]:
                del table[old]
            if reader.whole:
                table[words] = [answers(), objects, tuple(reader.read.items()), tuple(reader.slots.items()), found,
                                turn[0]]
            reader.let_go()
            return found
        return settled
    return decorate


def _bound(value, keep):
    """``value`` as CuPy hands it to the driver, made once: the address of an array, the word of a scalar."""
    import cupy as cp
    from cupy.cuda import function
    if isinstance(value, cp.ndarray):
        return value if any(value is one for one in keep) else function.CIntptr(value.data.ptr)
    if isinstance(value, np.generic):
        return function.CNumpyArray(np.array(value))
    return value


def _cupys(kernel) -> bool:
    """Whether ``kernel`` is CuPy's own: it hands arguments to the driver and reads none of them."""
    import cupy as cp
    from cupy.cuda.function import Function
    from gpuwm.core.kernels import _DriverKernel
    return isinstance(kernel, (Function, cp.RawKernel, _DriverKernel))


def _handle(kernel):
    """The function of this card behind a ``RawKernel``, which looks it up again on each launch."""
    import cupy as cp
    from gpuwm.core.kernels import _DriverKernel
    if isinstance(kernel, _DriverKernel):
        return kernel._function
    if isinstance(kernel, cp.RawKernel) and not kernel.enable_cooperative_groups:
        return kernel.kernel
    return kernel


def words(kernel, args) -> tuple:
    """The arguments of ``kernel`` with their scalars already made what the driver reads.  A kernel wrapped in Python
    (the lateral strips choose their grid by the argument words, a launch observer writes them down) reads the
    scalars themselves, and there they stay as they are."""
    if not _cupys(kernel):
        return tuple(args)
    from cupy.cuda.function import CNumpyArray
    return tuple([CNumpyArray(np.array(one)) if isinstance(one, np.generic) else one for one in args])


class Launches:
    """The launches of one stretch of a step, issued as they come and written down beside.

    A stretch asked for again with the same addresses, shapes, scalars and switches is these launches again, word for
    word; :meth:`again` issues them without working out one argument.  The rows hold ADDRESSES and never the arrays:
    a held row must not keep a block alive that its owner has let go.  Whoever replays must therefore first have
    compared every address the stretch was given, except those of ``moving``: inputs that the pool places anew on
    each step, whose places in the rows are known and are written over when they moved.  A stretch that does something
    a row cannot say clears ``whole`` and is worked out each time."""

    __slots__ = ("rows", "whole", "_moving", "_places", "_fixed")

    def __init__(self, moving=()):
        self.rows, self.whole = [], True
        self._moving = [(a.data.ptr, a.nbytes) for a in moving]
        self._places = [[] for _ in self._moving]
        #: Two inputs in one place cannot be told apart in a row.
        self._fixed = len(set(self._moving)) != len(self._moving)

    def launch(self, kernel, grid, block, args, keep=(), named=()) -> None:
        """``keep`` names arguments this row must own (a small table on the card nobody else holds), ``named`` the
        addresses written in them: such a table is not written over, so none of these inputs may move."""
        kernel(grid, block, args)
        if not _cupys(kernel):              # it reads its arguments, which a row does not hold
            self.whole = False
            return
        bound = [_bound(one, keep) for one in args]
        self.rows.append((_handle(kernel), (grid, block, bound)))
        self._fixed |= any(start <= address < start + nbytes for address in named for start, nbytes in self._moving)
        for place, one in enumerate(args):
            address = getattr(getattr(one, "data", None), "ptr", None)
            if address is not None:
                for (start, nbytes), places in zip(self._moving, self._places):
                    if start <= address < start + nbytes:
                        places.append((bound, place, address - start))

    def fill(self, array, value) -> None:
        """``array.fill(value)`` of a contiguous array."""
        import cupy as cp
        array.fill(value)
        memory = cp.cuda.MemoryPointer(
            cp.cuda.UnownedMemory(array.data.ptr, array.nbytes, None, array.device.id), 0)
        self.rows.append((cp.ndarray((array.size,), array.dtype, memory).fill, (value,)))

    def zero(self, address: int, nbytes: int) -> None:
        import cupy as cp
        self._zero(cp, address, nbytes)
        self.rows.append((self._zero, (cp, address, nbytes)))

    @staticmethod
    def _zero(cp, address, nbytes):
        cp.cuda.runtime.memsetAsync(address, 0, nbytes, cp.cuda.get_current_stream().ptr)

    def again(self, moving=()) -> bool:
        """Issue the launches with ``moving`` where it is now; False, and nothing issued, if that cannot be done."""
        now = [(a.data.ptr, a.nbytes) for a in moving]
        if now != self._moving:
            if self._fixed or len(set(now)) != len(now) or [n for _, n in now] != [n for _, n in self._moving]:
                return False
            from cupy.cuda.function import CIntptr
            for (address, _), before, places in zip(now, self._moving, self._places):
                if address != before[0]:
                    for bound, place, offset in places:
                        bound[place] = CIntptr(address + offset)
            self._moving = now
        for call, args in self.rows:
            call(*args)
        return True


def capturing() -> bool:
    """Whether the current stream records a CUDA graph: its launches must not become a stretch of their own."""
    import cupy as cp
    stream = cp.cuda.get_current_stream()
    return bool(stream.ptr) and stream.is_capturing()


def form(arrays) -> tuple:
    """:func:`layout` without the addresses."""
    return tuple([(a.shape, a.strides, a.dtype) for a in arrays])


def layout(arrays) -> tuple:
    """What a launch sees of ``arrays``: address, shape, strides and type of each."""
    return tuple([None if a is None else (a.data.ptr, a.shape, a.strides, a.dtype) for a in arrays])


_NOTHING = ((), None)
_FROZEN: tuple = ()


def _frozen() -> tuple:
    global _FROZEN
    from gpuwm.config import RunConfig
    _FROZEN = (str, type(None), RunConfig)
    return _FROZEN


def forget() -> None:
    """Throw the table away: for whoever empties a cache of modules the answers hold handles of."""
    global _NOW
    _NOW = (None, None, {})
    _HERE.step, _HERE.last = None, ()

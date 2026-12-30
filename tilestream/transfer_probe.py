"""Find, by running the step itself, which carriers a tile step reads.

A tile buffer that receives no copy of a carrier holds whatever the last
window left there.  :func:`probe` measures what that does to a step: it puts
garbage in one carrier, runs one step, and compares every word of every
carrier with the same step from the true values.

* ``unread``: with garbage at the start, every carrier ends the step with the
  words of the clean step, and the first thing that the step does with the
  carrier replaces all of it (see below).  So the buffer need not receive it.
* ``untouched``: the garbage is still there at the end, nothing else
  changed, and the step gets by without the array: with a :class:`Wire` in its
  place nothing in the step takes it, no kernel and no line of Python.
* ``own``: only the carrier itself came out different, as a running sum or
  maximum does.  It must travel, but no other column reads it, so its halo
  need not.
* ``unchanged``: the clean step leaves the carrier's words as they were, so it
  need not be sent back after this step.

The garbage is what a buffer would really hold: the same field of other columns,
a little larger in the first trial and a little smaller in the second.  Both are
needed, because a running maximum hides a smaller value.  A field that is zero
almost everywhere shows nothing that way, so the finished sets are proved once more
with what the forecast itself puts there: 8.5e37 and -8.5e37 (:data:`HUGE`).  That
comes last, because a scheme that reads such a number may index outside its tables.
NaN is no use: ``fmaxf(NaN, x)`` is ``x``.
Whole numbers (categories, counters) are never candidates; they always travel.

What garbage measures is one state, and a branch the state never takes stays
unseen: the EEPS boundary layer reads the radiation's heating only under a low
cloud below a strong inversion, and without such a column its garbage changed
nothing.  Hence the wire.  A field that is handed over and showed no effect is
read under a condition: it counts as ``read``, and :meth:`Probe.classify` names it
under ``taken``.

The same holds for a field that is replaced: a kernel that writes it only in some
columns, or reads it first in some, shows nothing in a state without them.  So the
first thing that the step does with an ``unread`` carrier must replace all of it.
A line ``field[...] = value`` does, and the wire sees that.  A launch says only
that the kernel takes the pointer; there somebody has to READ the kernel, and
:data:`WRITTEN_WHOLE` names what was read.  :data:`LEFT_ALONE` does the same for a
field that a kernel takes in every step and reads only in steps of a kind of their
own.  Every other field travels.
"""
from __future__ import annotations

import functools
import hashlib
import inspect
import re
import sys
from typing import NamedTuple

SEARCH, PROOF = (0, 1), (0, 1, 2, 3)
#: The bytes 0x7E and 0xFE, four times: what a run fills a field with that stays behind.
HUGE = {2: 0x7E7E7E7E, 3: 0xFEFEFEFE}


def garbage(array, which):
    """``array`` moved by a few columns and changed by one percent, or a huge number."""
    import cupy as cp

    if which in HUGE and array.dtype == cp.float32:
        return cp.full(array.shape, HUGE[which], dtype=cp.uint32).view(cp.float32)
    which %= 2
    shift = tuple(range(-min(2, array.ndim), 0))
    moved = cp.roll(array, tuple(5 + 2 * n for n in range(len(shift))), axis=shift)
    if which == 0:
        return moved * array.dtype.type(1.01) + array.dtype.type(1e-7)
    return moved * array.dtype.type(0.99) - array.dtype.type(1e-9)


class Read(NamedTuple):
    """A road that somebody read line by line: from the function that takes the field first to the kernel's last word."""

    first: str      #: ``module:function`` that takes the field first
    texts: tuple    #: what else was read: ``file.cu:function`` or ``module:function``
    digest: str     #: of all these texts (:func:`text_read`)


#: The kernels that work out the pressure.
_PRESSURE = (
    # eos_fast.cu:33-64, launched over (nx, ny, nz) in blocks of (32, 8, 1): i < nx, j < ny, k < nz, then alt[idx] = a;
    # al[idx] = ap; p[idx] = ..., and none of the three is read.
    Read("gpuwm.core.dycore_fast:launch_eos", ("eos_fast.cu:calc_p_alpha_3d_fast",), "130aa92f2806ba64"),
    # diagnostics.cu:188-228, launched over nyw * nxw columns, all of them without a window (`_named` tells one): every
    # column writes k = 0 .. nz - 1 of all three and reads none.
    Read("gpuwm.core.diagnostics:update_diagnostics", ("diagnostics.cu:calc_p_alpha",), "35ccca7b3d439578"),
)
#: ``{field: (Read, ...)}``: what the first launch that takes the field writes in every column and level, before it or
#: anything else reads it.  The grid of the launch covers the domain, no column or level is left out under a condition,
#: and the kernel reads no word of the field that it has not written.
WRITTEN_WHOLE = {"state/p": _PRESSURE, "state/al": _PRESSURE, "state/alt": _PRESSURE}
#: ``{field: (Read, ...)}``: what a launch takes in every step and leaves alone but in steps that the record holds as a
#: kind of their own, by a condition over the whole domain that no column has a part in.  In those steps the garbage
#: shows, and the field travels.  This is only about a field that the garbage found ``untouched``.
LEFT_ALONE = {
    # tmn_update.cu:20-49: the days of the lagged soil temperature stand behind `if (!tmn_day(julian, dt)) return;`, and
    # tmn_day is the step's date and length alone.  Such a step is the kind "day", told by the same rule (day_ends).
    "fields/tlag": (Read("gpuwm.core.tmn_update:launch", (
        "tmn_update.cu:tmn_columns", "tmn_update.cu:tmn_day", "gpuwm.core.tmn_update:day_ends",
        "gpuwm.core.tmn_update:_julian"), "b40e44f73b4e5d5a"),),
}
# With another text, or if another function takes the field first, a field of either table travels, until somebody has
# read the new text and put its digest here.


@functools.lru_cache(maxsize=None)
def text_read(first, texts):
    """The digest of the text of ``first`` and of ``texts`` (:class:`Read`); None if one of them is not there."""
    from importlib import import_module
    from pathlib import Path

    import gpuwm

    kernels, out = Path(gpuwm.__file__).parent / "core" / "kernels", []
    for name in (first, *texts):
        where, _, part = name.partition(":")
        try:
            if where.endswith(".cu"):
                text = (kernels / where).read_text(encoding="utf-8")
                begin = re.search(rf"\b(?:void|bool|float|int)\s+{re.escape(part)}\s*\(", text)
                end = text.find("\n}", begin.start()) if begin else -1
                if end < 0:
                    return None
                out.append(text[begin.start():end])
            else:
                out.append(inspect.getsource(getattr(import_module(where), part)))
        except (AttributeError, ImportError, OSError):
            return None
    return hashlib.sha256("\0".join(out).encode()).hexdigest()[:16]


def _was_read(table, key, first):
    return any(first == row.first and text_read(row.first, row.texts) == row.digest for row in table.get(key, ()))


def written_whole(key, first):
    """Whether what the step does ``first`` with the field ``key`` replaces all of it."""
    return first == WHOLE or _was_read(WRITTEN_WHOLE, key, first)


def left_alone(key, first):
    """Whether what the step does ``first`` with the field ``key`` was read, and leaves it alone in such a step."""
    return _was_read(LEFT_ALONE, key, first)


#: The first use of a field that a line ``field[...] = value`` replaces.
WHOLE = "replaced"
#: What tells nothing of the words in a field.
_OUTSIDE = frozenset(("shape", "ndim", "dtype", "size", "nbytes", "itemsize", "strides", "flags", "device", "__class__"))


def _outside(frame):
    name = frame.f_globals.get("__name__", "")
    return name != __name__ and name.split(".")[0] not in ("cupy", "cupy_backends")


def _named(frame):
    if frame is None:
        return "nowhere"
    part = "" if frame.f_locals.get("window") is None else " in a window"
    return f"{frame.f_globals.get('__name__')}:{frame.f_code.co_name}{part}"


def _place():
    """``module:function`` of the line that does it: the innermost one outside of this file and of CuPy."""
    frame = sys._getframe(1)
    while frame is not None and not _outside(frame):
        frame = frame.f_back
    return _named(frame)


def _end(trace):
    """The same of the line where an error came up.  CuPy's own frames in a trace do not know who called them."""
    last = None
    while trace is not None:
        last = trace.tb_frame if _outside(trace.tb_frame) else last
        trace = trace.tb_next
    return _named(last)


class Wire:
    """Stands where a field was.  Whatever a step does with it, but to ask whether it is there and how large, goes into
    the book: ``{field: the first use}``.  Most of it stops the step."""

    __slots__ = ("_keys", "_whole", "_array", "_book")

    def __init__(self, keys, whole, array, book):
        for name, value in (("_keys", tuple(keys)), ("_whole", frozenset(whole)), ("_array", array), ("_book", book)):
            object.__setattr__(self, name, value)

    def __getattribute__(self, name):
        if name in _OUTSIDE:
            return getattr(object.__getattribute__(self, "_array"), name)
        _note(self)
        raise AttributeError(f"{name} of a field that was taken out of the step")

    def __setitem__(self, where, value):
        if where is not Ellipsis and not (type(where) is slice and where == slice(None)):
            _note(self)
            raise TypeError("a part of a field that was taken out of the step is replaced")
        if type(value) is Wire:
            _note(value)
        _note(self, whole=True)
        object.__getattribute__(self, "_array")[...] = value


def _note(wire, whole=False):
    book, place = object.__getattribute__(wire, "_book"), None
    for key in object.__getattribute__(wire, "_keys"):
        if key not in book:
            place = place or _place()
            book[key] = WHOLE if whole and key in object.__getattribute__(wire, "_whole") else place


def _taken(name):
    def use(self, *_):
        _note(self)
        raise TypeError(f"{name} of a field that was taken out of the step")
    return use


# Python looks these up in the class, past __getattribute__.
for _name in ("getitem delitem len iter contains array array_ufunc array_function bool int float index call enter eq ne lt le "
              "gt ge neg pos abs invert " + " ".join(f"{side}{op}" for side in ("", "r", "i") for op in
              ("add", "sub", "mul", "truediv", "floordiv", "mod", "pow", "and", "or", "xor", "lshift", "rshift", "matmul"))).split():
    setattr(Wire, f"__{_name}__", _taken(_name))
Wire.__hash__ = object.__hash__


def holders(root, wanted, array):
    """``[(put, held, keys)]``: every place below ``root`` that holds an array on the bytes of a field of ``wanted``
    (``{key: (first byte, end)}``); ``put(x)`` puts x there.  ``put`` is None where the place cannot be changed.
    ``array``: the class of the arrays."""
    import types

    found, seen, stack = [], set(), [root]

    def look(value, put):
        if isinstance(value, array):
            lo = int(value.data.ptr)
            keys = [k for k, (a, b) in wanted.items() if lo < b and a < lo + int(value.nbytes)]
            if keys:
                found.append((put, value, keys))
        elif value is not None and id(value) not in seen:
            stack.append(value)

    while stack:
        thing = stack.pop()
        if id(thing) in seen:
            continue
        seen.add(id(thing))
        if isinstance(thing, dict):
            for key, value in list(thing.items()):
                look(value, lambda x, d=thing, k=key: d.__setitem__(k, x))
        elif isinstance(thing, list):
            for n, value in enumerate(thing):
                look(value, lambda x, d=thing, k=n: d.__setitem__(k, x))
        elif isinstance(thing, (tuple, set, frozenset)):
            for value in thing:
                look(value, None)
        elif isinstance(thing, types.FunctionType):
            for cell in thing.__closure__ or ():
                try:
                    look(cell.cell_contents, lambda x, c=cell: setattr(c, "cell_contents", x))
                except ValueError:      # not filled yet
                    pass
        elif isinstance(thing, types.MethodType):
            stack += [thing.__self__, thing.__func__]
        elif type(thing).__name__ == "partial" and hasattr(thing, "func"):
            for value in (thing.func, *thing.args, *thing.keywords.values()):
                look(value, None)
        elif not isinstance(thing, (type, types.ModuleType)):
            own = getattr(thing, "__dict__", None)
            if isinstance(own, dict):
                for key, value in list(own.items()):
                    look(value, lambda x, d=own, k=key: d.__setitem__(k, x))
            for kind in type(thing).__mro__:
                names = kind.__dict__.get("__slots__", ())
                for name in (names,) if isinstance(names, str) else names:
                    if hasattr(thing, name):
                        look(getattr(thing, name), lambda x, d=thing, k=name: object.__setattr__(d, k, x))
    return found


class CardLost(RuntimeError):
    """A step read outside of its arrays, or memory ran out: nothing measured after it in this process counts."""


def _of_the_card(error):
    import cupy as cp

    return isinstance(error, (cp.cuda.memory.OutOfMemoryError, cp.cuda.runtime.CUDARuntimeError,
                              cp.cuda.driver.CUDADriverError))


def spans(manifest):
    """``{key: root}`` of the keys that share device memory."""
    rows = sorted((int(a.data.ptr), int(a.data.ptr) + int(a.nbytes), k)
                  for k, a in manifest.items() if a.nbytes)
    root, out, end = None, {}, -1
    for lo, hi, key in rows:
        if lo >= end:
            root = key
        out[key] = root
        end = max(end, hi)
    return out


class Probe:
    """One state at one instant, stepped again and again from the same words."""

    def __init__(self, state, cfg, inventory, step_kwargs=None):
        self.state, self.cfg, self.inventory = state, cfg, inventory
        self.step_kwargs = dict(step_kwargs or {})
        from tilestream import physics_inventory as inv

        self.inv = inv
        self.scalars = inv.carrier_scalars(state)
        self.start = {k: a.copy() for k, a in inventory(state).items()}
        self.root = spans(inventory(state))
        calls = getattr(state.physics, "call_counts", None) or {}
        before = dict(calls)
        self.end = self._run(())
        #: The schemes that the engine itself counted in this step.
        self.ran = {k for k, n in state.physics.call_counts.items() if n > before.get(k, 0)}
        again = self._run(())
        lost = self._not_finite(self.end) - self._not_finite(self.start)
        if lost:
            raise RuntimeError(f"the step makes {sorted(lost)[:5]} non-finite, so it shows nothing")
        self.unstable = self._differs(again, self.end)
        self.runs = 2

    def restore(self):
        """The state as it was given, before any trial."""
        import cupy as cp

        # What a trial that stopped on its way left open: the lease of the shared scratch and the end of a cumulus cell.
        block = getattr(self.state, "_transient_block", None)
        if block is not None and block.active is not None:
            block.active.close()
        if getattr(self.state.physics, "_cu_expiry_pending", False):
            self.state.physics.finish_step()
        live = self.inventory(self.state)
        for key, value in self.start.items():
            cp.copyto(live[key], value)
        self.inv.set_carrier_scalars(self.state, self.scalars)
        return live

    def _run(self, keys, which=0):
        import cupy as cp

        live = self.restore()
        for key in keys:
            cp.copyto(live[key], garbage(self.start[key], which))
        self._step()
        return {k: a.copy() for k, a in self.inventory(self.state).items()}

    def _step(self):
        from gpuwm.core.dycore import step
        from gpuwm.core.refl import consume_refl_10cm, refl_10cm_is_stashed

        # What the driver does when a buffer changes window: the lake packs its
        # columns anew, and only then reads its fixed planes.  A state that never
        # changes window would show them as fields that no step reads.
        lake = getattr(self.state.physics, "lake", None)
        if lake is not None:
            lake.invalidate_columns()
        # The smoke, too, works out in every step of a buffer what a whole domain keeps for the hour.
        if getattr(self.state, "chem", None) is not None:
            from tilestream.chem_windows import fresh
            fresh(self.state.chem)
        held = [(vars(owner), dict(vars(owner))) for owner in (self.state, self.state.physics)]
        try:
            step(self.state, self.cfg, **self.step_kwargs)
        except Exception:
            # The driver makes new rates in every step and hangs in what belongs to them one by one.  Half made ones go,
            # the whole ones from before come back; `restore` ends a cumulus cell that is still open.
            pending = getattr(self.state.physics, "_cu_expiry_pending", False)
            for now, before in held:
                now.update(before)
            if pending:
                self.state.physics._cu_expiry_pending = True
            raise
        finally:
            # THE BREAKAGE THIS PREVENTS: the microphysics hands the reflectivity over before its rain is checked, so a
            # trial that the check stops (mp_physics = 11 with nwp_diagnostics = 1: RAINNC not finite) left it on the
            # driver.  Every later trial then stopped on that, every field counted as read, and the recording failed.
            if refl_10cm_is_stashed(self.state):
                consume_refl_10cm(self.state)

    def _wired(self, keys):
        """``({field: the first use} of the fields of keys that the step took, whether it ended with the words of the clean
        step)``, with a :class:`Wire` in every place that holds one of them."""
        import cupy as cp

        live, book = self.restore(), {}
        wanted = {k: (int(live[k].data.ptr), int(live[k].data.ptr) + int(live[k].nbytes)) for k in keys}
        places = holders(self.state, wanted, cp.ndarray)
        shown = {k for _, _, found in places for k in found} - {k for put, _, found in places if put is None for k in found}
        if set(keys) - shown:           # held where nothing can be put in its place: nothing is shown
            return dict.fromkeys(set(keys) - shown, "held"), False
        self.runs += 1
        try:
            for put, array, found in places:
                lo = int(array.data.ptr)
                end = lo + (int(array.nbytes) if array.flags.c_contiguous else 0)
                put(Wire(found, [k for k in found if lo <= wanted[k][0] and wanted[k][1] <= end], array, book))
            self._step()
            ended = True
        except Exception as error:
            if _of_the_card(error):
                raise CardLost(f"the card stopped without {', '.join(sorted(keys)[:6])}: {type(error).__name__}: {error}"[:400]) from error
            ended, self.stopped = False, _end(error.__traceback__)
        finally:
            for put, array, _ in places:
                put(array)
        return ({k: use for k, use in book.items() if k in keys},
                ended and not self._differs(self.inventory(self.state), self.end) - self.unstable)

    def taken(self, keys):
        """``{field: the first use}`` of those of ``keys`` that the step takes, whatever it does with them: replaces them,
        hands them to a kernel or reads them itself."""
        left, found = set(keys), {}
        while left:
            book, ended = self._wired(left)
            if not book and ended:
                break
            if not book:                # stopped, and nobody was named: one by one
                book = {}
                for key in sorted(left):
                    one, ended = self._wired({key})
                    if one or not ended:
                        book[key] = one.get(key) or self.stopped
                book = book or dict.fromkeys(left, "together")
            found.update(book)
            left -= set(book)
        if found and self._differs(self._run(()), self.end) - self.unstable:
            raise RuntimeError("the clean step is another one after a step without some of its fields: nothing is shown")
        return found

    @staticmethod
    def _not_finite(arrays):
        import cupy as cp

        keys = [k for k, a in arrays.items() if cp.issubdtype(a.dtype, cp.floating)]
        flags = cp.asnumpy(cp.stack([~cp.isfinite(arrays[k]).all() for k in keys]))
        return {k for k, bad in zip(keys, flags) if bad}

    @staticmethod
    def _words(array):
        import cupy as cp

        return array.view({1: cp.uint8, 2: cp.uint16, 4: cp.uint32, 8: cp.uint64}[array.itemsize])

    def _differs(self, got, want):
        import cupy as cp

        keys = list(want)
        flags = cp.stack([(self._words(got[k]) != self._words(want[k])).any() for k in keys])
        return {k for k, bad in zip(keys, cp.asnumpy(flags)) if bad}

    def verdict(self, keys, trials=SEARCH):
        """``"unread"``, ``"untouched"`` or ``"read"`` for ``keys`` laid waste together."""
        keys = tuple(keys)
        roots = {self.root[x] for x in keys}
        shared = {k for k in self.root if self.root[k] in roots}
        answers = set()
        for which in trials:
            try:
                got = self._run(keys, which)
            except Exception as error:  # a guard that sees garbage has read it
                if _of_the_card(error):
                    raise CardLost(f"the card stopped on {', '.join(keys[:6])} ({len(keys)} fields) with fill {which}: "
                                   f"{type(error).__name__}: {error}"[:400]) from error
                self.refusals = getattr(self, "refusals", {})
                self.refusals[keys[0]] = f"{type(error).__name__}: {error}"[:200]
                return "read"
            finally:
                self.runs += 1
            bad = self._differs(got, self.end) - self.unstable
            if bad - shared:
                return "read"
            laid = {k: garbage(self.start[k], which) for k in keys}
            answers.add("unread" if not bad else
                        "own" if self._differs(got, laid) else "untouched")
        return next(a for a in ("own", "untouched", "unread") if a in answers)

    def _together(self, keys, wanted, trials=SEARCH):
        """The largest part of ``keys`` that keeps the verdict ``wanted`` when all are laid waste."""
        keys = sorted(keys)
        if not keys or self.verdict(keys, trials) == wanted:
            return keys
        if len(keys) == 1:
            return []
        half = len(keys) // 2
        first, second = (self._together(part, wanted, trials) for part in (keys[:half], keys[half:]))
        both = sorted(first + second)
        if not both or self.verdict(both, trials) == wanted:
            return both
        return max(first, second, key=len)

    def classify(self, guess=None, search=True):
        """The sets of this step.  Fields of one set are left behind together, so
        each set is also proved together.  ``guess`` is the row of another step:
        its sets are proved again together, and only the other fields are tried
        one by one (none of them without ``search``).

        A field of one value per column is not tried: it travels in every step
        (:class:`tilestream.recorded_transfers.Lists`), and a mask that does not
        fit its soil and its vegetation sends a kernel outside of its tables.
        """
        import cupy as cp

        tried = {k for k, a in self.start.items() if cp.issubdtype(a.dtype, cp.floating) and a.ndim > 2}
        if guess is None:
            out = {k: self.verdict((k,)) if k in tried else "read" for k in self.start}
        else:
            out = {k: next((n for n in ("unread", "untouched", "own") if k in guess[n]), "read")
                   for k in self.start}
            for wanted in ("unread", "untouched"):
                found = {k for k, v in out.items() if v == wanted}
                for key in found - set(self._together(found, wanted)):
                    out[key] = "read"
            for key, value in list(out.items()) if search else ():
                if value in ("read", "own", "untouched") and key in tried:
                    out[key] = self.verdict((key,))
        # An array that a kernel takes may be read in a column that this state does not have.
        taken = self.taken(k for k, v in out.items() if v in ("unread", "untouched"))
        shown = {"unread": written_whole, "untouched": left_alone}
        taken = {k: first for k, first in taken.items() if not shown[out[k]](k, first)}
        out.update(dict.fromkeys(taken, "read"))
        unchanged = set(self.start) - self._differs(self.end, self.start)
        for wanted in ("unread", "untouched"):
            found = {k for k, v in out.items() if v == wanted}
            for key in found - set(self._together(found, wanted, PROOF)):
                out[key] = "read"
        return {"unread": sorted(k for k, v in out.items() if v == "unread"),
                "untouched": sorted(k for k, v in out.items() if v == "untouched"),
                "own": sorted(k for k, v in out.items() if v == "own"),
                "read": sorted(k for k, v in out.items() if v == "read"),
                "taken": dict(sorted(taken.items())),
                "bytes": {k: int(a.nbytes) for k, a in self.start.items()},
                "unchanged": sorted(unchanged),
                "unstable": sorted(self.unstable), "runs": self.runs}


def step_kinds(cfg, limit=400):
    """``{kind: step number}``: the first step of each mix of due schemes after step 2."""
    from gpuwm.core.physics import _physics_interval_steps, _radiation_step_due

    out = {}
    radt = float(getattr(cfg, "radt_minutes", 0.0) or 0.0)
    cudt = float(getattr(cfg, "cudt_minutes", 0.0) or 0.0)
    cumulus = int(getattr(cfg, "cu_physics", 0) or 0)
    for n in range(3, limit):
        due = []
        if radt and _radiation_step_due(n, _physics_interval_steps(radt, cfg.dt), radt, cfg.ra_call_offset):
            due.append("radiation")
        if cumulus and (not cudt or (n - 1) % _physics_interval_steps(cudt, cfg.dt) == 0):
            due.append("cumulus")
        out.setdefault("+".join(due) or "ordinary", n)
    return out

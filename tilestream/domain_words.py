"""Small arrays that belong to the whole domain, on buffers that hold a part of it.

A clock of four numbers, the forcing of one surface series, the day and year counters of
the deep-soil update (tmn_update = 1), the error mark of a land scheme: such a word has no
rows and no columns, so no gather brings it to a buffer and no
scatter takes it back.  A step advances it once.  A buffer that steps three windows would
advance it three times, and the third window would average over the wrong calls.

:class:`DomainWords` starts every window with the domain's word.  Each buffer keeps the
word its first window of a sweep began with, on the card, and puts it back before its next
window; after the sweep every buffer holds the same new word.  The copies run in the
buffer's own queue, so nothing waits and no host memory is read by an upload.

A sum over the domain's cells (:data:`SUMS`) is another matter: every window adds its own
cells, on whichever buffer or card it runs.  Each buffer goes on from the store's word and
the domain's word is the store's plus what every buffer added to it.  These sums are whole
numbers, so neither the cut nor the order changes a bit.

The store's word is the domain's word for a reader (a checkpoint, a frame):
:meth:`write_back` puts it there when the run is drained.  A word that somebody else wrote
into the store since (a restart) reaches every buffer before its next window.

A domain split over several cards has one window on each: every card moves the same word on.
Cards that share the tiles of one store (:mod:`tilestream.cards`) have an object of this class
each and drain one after another: each adds its own part to the sum that lies in the store.
"""
from __future__ import annotations

import numpy as np

from gpuwm.core.physics_inventory import SCM_SURFACE_FORCING_FIELDS

#: Every step moves them on once, from the same word in every window.
CLOCKS = ("fields/g3_diag_clock", "scratch/ltng_ltngacttime",
          "fields/nday", "fields/nyear",  # core/tmn_update.py: seconds summed since midnight, days since the new year
          "scratch/tke_budget_steps",
          *(f"fields/{name}" for name in SCM_SURFACE_FORCING_FIELDS))
#: Set at the start and only read.
FIXED = ("scratch/ltng_calendar",
         # mp_physics = 95 (core/etanew.py): growth rates and constants of the step the run began with, the saturation tables.
         "state/etanew_restart_state", "state/etanew_tbpvs", "state/etanew_tbpvs0", "state/etanew_restart_dt")
#: Bits that any window may set; the domain's word has them all.
MARKS = ("fields/_ssib_status", "fields/_pwp_status")
#: Integer sums over the domain's own cells; every window adds its part (gpuwm/core/tke_budget.py).
SUMS = ("scratch/tke_budget_sums",)
KEYS = frozenset((*CLOCKS, *FIXED, *MARKS, *SUMS))


def _word(tile, key):
    """The buffer's own array of ``key``, or None where it holds none."""
    where, _, name = key.partition("/")
    if where == "state":
        return getattr(tile, name, None)
    if where == "scratch":
        return tile.existing_scratch(name)
    return getattr(getattr(tile, "physics", None), "fields", {}).get(name)


def _host(value) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return np.array(value)
    with value.device:
        return value.get()


class DomainWords:
    """The words of one store on the buffers of one run."""

    #: Whether other machines step other windows of this domain ([devices] hosts).
    split_over_hosts = False

    def __init__(self, home, tiles, keys):
        self.home, self.tiles, self.keys = home, tiles, tuple(keys)
        self._store = {}
        self._start = [{} for _ in tiles]
        self._served = [False] * len(tiles)
        self._stale = [True] * len(tiles)
        self._moved = False
        #: For each sum the buffers that went on from the store's word and hold what they added.
        self._adding = {key: set() for key in SUMS if key in self.keys}

    @classmethod
    def of(cls, home, tiles):
        """The words this store and these buffers share, or None without any."""
        keys = [key for key in sorted(KEYS & set(home)) if all(_word(tile, key) is not None for tile in tiles)]
        return cls(home, tiles, keys) if keys else None

    def begin(self) -> None:
        """A sweep starts.  A word that was written into the store since the last one goes to every buffer."""
        now = {key: _host(self.home[key]) for key in self.keys}
        for key, buffers in self._adding.items():
            if key not in self._store or self._store[key].tobytes() != now[key].tobytes():
                buffers.clear()
        if any(key not in self._store or self._store[key].tobytes() != word.tobytes() for key, word in now.items()):
            self._store = now
            self._stale = [True] * len(self.tiles)
        self._served = [False] * len(self.tiles)

    def before(self, buffer: int) -> None:
        """The next window of ``buffer`` starts, in that buffer's queue."""
        import cupy as cp

        start, first = self._start[buffer], not self._served[buffer]
        for key in self.keys:
            word = _word(self.tiles[buffer], key)
            adding = self._adding.get(key)
            if self._stale[buffer] if adding is None else buffer not in adding:
                word[...] = cp.asarray(self._store[key])
                if adding is not None:
                    adding.add(buffer)
            if key not in CLOCKS and adding is None:
                continue
            if first:
                start[key] = word.copy()
            elif adding is None:
                word[...] = start[key]
        self._stale[buffer], self._served[buffer], self._moved = False, True, True

    def again(self) -> None:
        """The step the buffers went through is taken once more: the clocks and the sums go back to its start."""
        for buffer, tile in enumerate(self.tiles):
            if self._served[buffer]:
                for key, word in self._start[buffer].items():
                    _word(tile, key)[...] = word

    def adopt(self) -> None:
        """The buffers were built with the domain's words; the store takes them."""
        self._served, self._moved = [True] * len(self.tiles), True
        for key, buffers in self._adding.items():
            self._store[key] = _host(_word(self.tiles[0], key))
            self._put(key, self._store[key])
            buffers.update(range(len(self.tiles)))
        self.write_back()
        self._stale = [False] * len(self.tiles)

    def _put(self, key, word) -> None:
        import cupy as cp

        home = self.home[key]
        home[...] = word if isinstance(home, np.ndarray) else cp.asarray(word)

    def write_back(self) -> None:
        """The domain's words into the store.  The queues are empty."""
        if not self._moved:
            return
        used = [tile for tile, served in zip(self.tiles, self._served) if served]
        for key in self.keys:
            if key in self._adding:
                # The store's word as it lies there: another card that shares these tiles may have added its part.
                word = _host(self.home[key]) + self._added(key)
                self._put(key, word)
                self._store[key] = word
                self._adding[key].clear()  # every buffer goes on from the new word
                continue
            words = [_host(_word(tile, key)) for tile in used]
            word = words[0]
            if key in MARKS:
                word = np.bitwise_or.reduce([_host(self.home[key]), *words])
            self._put(key, word)
            self._store[key] = np.array(word)
        self._moved = False

    def sums(self, keys) -> bool:
        """Whether one of ``keys`` is a sum of these words, whose store word is old until :meth:`write_back`."""
        return any(key in self._adding for key in keys)

    def _added(self, key) -> np.ndarray:
        """What every buffer, on every machine, added to the store's word since it went on from it."""
        base = self._store[key]
        added = np.zeros_like(base)
        for buffer in sorted(self._adding[key]):
            added += _host(_word(self.tiles[buffer], key)) - base
        from gpuwm.core import multihost
        session = multihost.session()
        if session is not None and self.split_over_hosts:
            rows = session.allgather("step", f"sum-{key}", added.tobytes())
            added = sum(np.frombuffer(bytes(row[1]), added.dtype).reshape(added.shape) for row in rows)
        return added

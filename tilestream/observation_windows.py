"""Observation nudging (obs_nudge_opt = 1) of a domain in tiles or split over cards.

The reports of the domain and its clock are kept once (:class:`gpuwm.fddaobs.forecast.Reports`), and each window nudges
its own columns toward them.  A report's error, what the model says at its place against what was measured, is taken
where its cell lies, but it moves every column within the radius of influence, a hundred kilometres and more.  So on a
step that takes the errors anew every one is taken before any column is nudged: in tiles by a first pass over the windows
that own a report in use (:mod:`tilestream.whole_values`), on a split by the cards meeting there.

The weights and the surface ratios last from one call to the next and lie in the domain's store like any other field;
the reports' own words (their level, their errors, the clock) are the domain's and go into the store when somebody reads it.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import threading

import numpy as np

from gpuwm.fddaobs.forecast import KEYS, WORDS, reports_of
from tilestream.whole_values import Owner

#: How long a card waits for the others of a split (as tilestream.cloud_shadow_gather).
WAIT_SECONDS = 900.0


class _Kept:
    """The reports' words on the card and in the domain's store."""

    def __init__(self):
        self.stale, self.moved = True, False

    def store_written(self) -> None:
        self.stale = True

    def _words_of(self, store):
        return {key.rpartition("_")[2]: np.array(_host(store[key])) for key in KEYS}

    def _write(self, store, reports) -> None:
        import cupy as cp

        for key in KEYS:
            word = _host(getattr(reports, key.rpartition("_")[2]))
            store[key][...] = word if isinstance(store[key], np.ndarray) else cp.asarray(word)
        self.moved = False


def _host(value) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return value
    with value.device:
        return value.get()


class Observations(Owner, _Kept):
    """The windows of one card.  They share the domain's arrays, so each writes its own reports there."""

    def __init__(self, cfg, specs, run):
        from gpuwm.core.wind_windows import Place

        _Kept.__init__(self)
        self.run, self.reports, self.ready = run, None, None
        self.places = [Place.window(spec) for spec in specs]
        self.windows = None

    def _of_the_windows(self, tile):
        reports = reports_of(tile)
        if reports is not self.reports:
            column, row = reports.cells()
            self.windows = np.full(reports.count, -1, np.int64)
            for itile, place in enumerate(self.places):
                self.windows[_inside(place, column, row)] = itile
            if (self.windows < 0).any():
                raise ValueError("obs_nudge_opt = 1: a report lies in no window of the domain")
            self.reports, self.stale = reports, True
        return reports

    def begin(self, sweep):
        import cupy as cp

        reports, queue = self._of_the_windows(sweep.tile), cp.cuda.get_current_stream()
        # The windows of the step before read what the clock writes now.
        for stream in self.run._streams:
            queue.wait_event(stream.record())
        if self.stale:
            reports.load(self._words_of(sweep.store))
            self.stale = False
        active = reports.advance(sweep.clock["elapsed_seconds"], float(sweep.tile_cfg.dt))
        self.ready, self.moved = queue.record(), True
        if active:
            sweep.rehearse(self, frozenset(self.windows[active.start:active.stop].tolist()))

    @contextmanager
    def rehearsing(self, itile, spec, tile):
        tile._fddaobs_owner.giving = True
        try:
            with ExitStack() as places:
                for owner in (*self.before, self):
                    places.enter_context(owner.window(itile, spec, tile))
                yield
        finally:
            tile._fddaobs_owner.giving = False

    @contextmanager
    def window(self, itile, spec, tile):
        import cupy as cp

        cp.cuda.get_current_stream().wait_event(self.ready)
        tile._fddaobs_owner.place = self.places[itile]
        yield

    def settle(self, store, rows):
        if self.moved:
            self._write(store, self.reports)


def _inside(place, column, row):
    i0, i1, j0, j1 = place.own
    return (column >= i0) & (column < i1) & (row >= j0) & (row < j1)


def refuse_unmet(cfg, options, step_mode) -> None:
    """Refuse a split whose cards cannot meet where the errors are taken."""
    if not int(getattr(cfg, "obs_nudge_opt", 0) or 0) or len(list(options.device_ids())) < 2:
        return
    hosts = getattr(options, "hosts", None)
    if step_mode == "threads" and not hosts:
        return
    from gpuwm.core.devices import DevicesRefused
    raise DevicesRefused(
        f"[devices] grid_id = {int(getattr(cfg, 'grid_id', 1))} sets obs_nudge_opt = 1, whose cards meet to put the errors "
        "of all reports together before a column is nudged; this run steps them "
        + ("on several machines ([devices] hosts)" if hosts else "one after another (the sequential step mode)")
        + ", so they cannot meet. Use the cards of one machine, leave this grid out of [devices] domains, or set "
        "obs_nudge_opt = 0.")


class MeetingOfCards(_Kept):
    """The cards of a split domain, each with the reports on it: they take their own errors and hand them round."""

    def __init__(self, run, home, template):
        import cupy as cp

        from gpuwm.core.wind_windows import Place

        super().__init__()
        self.run, self.home = run, home
        self.owners = [tile._fddaobs_owner for tile in run.tiles]
        domain = reports_of(run.tiles[0])
        column, row = domain.cells()
        self.mine, copies = [], []
        for rank, (owner, spec) in enumerate(zip(self.owners, run.specs)):
            with cp.cuda.Device(run.devices[rank]), run.compute_streams[rank]:
                copies.append(domain.copied())
                owner.take(copies[-1])
            owner.place, owner.meeting = Place.window(spec), self
            self.mine.append(_inside(owner.place, column, row))
        # Who asks the domain for its receipt asks its cards.
        for said in (domain, reports_of(template)):
            if said is not None:
                said.copies = copies
        self.active = [None] * len(copies)
        self._shared = {name: np.empty((domain.count, width), np.float32) for name, width in WORDS.items()}
        self._given, self._taken = (threading.Barrier(len(copies)) for _ in range(2))

    def begin(self) -> None:
        """A step of the domain starts; every card is quiet about the last one's words or behind them in its queue."""
        import cupy as cp

        for barrier in (self._given, self._taken):
            if barrier.broken:
                barrier.reset()
        if self.stale:
            words = self._words_of(self.home)
            for rank, owner in enumerate(self.owners):
                with cp.cuda.Device(self.run.devices[rank]), self.run.compute_streams[rank]:
                    owner.reports.load(words)
            self.stale = False
        self.moved = True

    def before(self, rank) -> None:
        """This card starts the step, in its own queue."""
        clock = self.run._clock
        self.active[rank] = self.owners[rank].reports.advance(clock["elapsed_seconds"], float(self.run.cfg.dt))

    def due(self, owner) -> bool:
        return bool(self.active[self.owners.index(owner)])

    def meet(self, owner) -> None:
        """This card has taken the errors of its reports; it goes on with everybody's."""
        import cupy as cp

        rank = self.owners.index(owner)
        reports, active = owner.reports, self.active[rank]
        rows = np.flatnonzero(self.mine[rank][active.start:active.stop]) + active.start
        for name, width in WORDS.items():
            self._shared[name][rows] = cp.asnumpy(getattr(reports, name)).reshape(-1, width)[rows]
        self._wait(self._given, rank)
        for name, width in WORDS.items():
            part = self._shared[name][active.start:active.stop]
            getattr(reports, name).reshape(-1, width)[active.start:active.stop] = cp.asarray(part)
        cp.cuda.get_current_stream().synchronize()
        # Nobody gives the next errors before everybody has these.
        self._wait(self._taken, rank)

    def _wait(self, barrier, rank) -> None:
        from tilestream.nudging_windows import MeetingAborted

        try:
            barrier.wait(WAIT_SECONDS)
        except threading.BrokenBarrierError as exc:
            raise MeetingAborted(f"card {rank} of the split waited where the errors of the reports are taken for "
                                 "another that did not come") from exc

    def abort(self) -> None:
        """A card failed: the others at the meeting go on to say so."""
        self._given.abort()
        self._taken.abort()

    def adopt(self) -> None:
        """The cards were built with the domain's words; the store takes them."""
        self.stale, self.moved = False, True
        self.write_back()

    def write_back(self) -> None:
        """The domain's words into the store.  The queues are empty."""
        if self.moved:
            self._write(self.home, self.owners[0].reports)


def for_cards(run, home, template=None):
    """The meeting of ``run`` (a RankedRun), or None without observation nudging."""
    return MeetingOfCards(run, home, template) if int(getattr(run.cfg, "obs_nudge_opt", 0) or 0) else None

"""Sea temperature and ice updates (sst_update = 1) of a domain that comes up in parts: the windows of a domain in
tiles, the share of each card, the row slabs of a store.

The records are the whole domain's (gpuwm/surface_analysis.py). :class:`DomainSea` keeps them once, on the host, and says
which of them a step loads; a part (:class:`SeaWindow`) loads its own columns of them, rim included, with the kernels of
the whole run. Everything after the load works on one column alone, so a part gives every column the words the whole
domain gives it.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import json
from pathlib import Path
import threading

import numpy as np

#: The records of the domain whose part is being initialized, and where that part lies (None: a window, placed later).
_WITHIN = ContextVar("gpuwm_sea_domain", default=None)

#: The driver fields the update writes, or reads from the step before. A step in tiles moves every one of them both
#: ways: what the copy lists call an input that nobody writes, or an output that nobody reads, was judged without it.
FIELDS = ("sst", "lakemask", "xice", "xicem", "xice_save", "xland", "ivgtyp", "isltyp", "vegfra", "tmn", "albedo", "albbck",
          "albsi", "emiss", "embck", "tsk", "tsk_save", "snow", "snowc", "snowh", "tslb", "smois", "sh2o",
          "albsol", "albbcksol", "ice_volume", "ice_snow_mass", "ice_energy", "ice_thickness", "ice_snow_depth", "ice_skin")
CARRIERS = frozenset("fields/" + name for name in FIELDS)


def moved_by(cfg) -> frozenset:
    """The carriers that always travel between the store and a window of ``cfg`` because of its sea update."""
    return CARRIERS if getattr(cfg, "sst_update", 0) else frozenset()


def without_updates(cfg):
    """``cfg`` as the copy lists and prices of tiles know it: the update adds :func:`moved_by` to them, no more."""
    if not getattr(cfg, "sst_update", 0):
        return cfg
    from dataclasses import replace
    return replace(cfg, sst_update=0, surface_analysis="")


@contextmanager
def within(domain, place=None):
    token = _WITHIN.set(None if domain is None else (domain, place))
    try:
        yield
    finally:
        _WITHIN.reset(token)


def bound():
    return _WITHIN.get()


def again(series):
    """:func:`within` for a driver that starts again on the records an earlier one was bound to (the digital filter)."""
    if isinstance(series, SeaWindow):
        return within(series.domain, series.place)
    return within(series)


def binding(domain, initialize):
    """``initialize``, called with the records of ``domain`` at hand."""
    def with_records(*args, **kwargs):
        with within(domain):
            return initialize(*args, **kwargs)
    return initialize if domain is None else with_records


def within_window(domain, window):
    """:func:`within` for the slab of a nest that ``window`` (its rows and columns) names."""
    from gpuwm.core.wind_windows import Place
    rows, columns = window
    return within(domain, None if domain is None else Place(
        columns.start, rows.start, columns.stop - columns.start, rows.stop - rows.start,
        columns.start, columns.stop, rows.start, rows.stop))


class DomainSea:
    """The records of the whole domain, and which of them each step loads."""

    #: How many steps back a part may ask again for what a step loads: every window of a step asks, some twice.
    REMEMBERED = 8

    def __init__(self, source=None, *, shape=None):
        self._source = source
        self.shape = tuple(source.shape if shape is None else (int(n) for n in shape))
        self.lock = threading.RLock()
        self.steps = {}
        self.goes_on = None
        self.given = None
        self.masks = None

    @classmethod
    def in_slabs(cls, cfg):
        """For a domain of ``cfg`` whose physics is initialized a slab of rows at a time; None without updates."""
        return cls(shape=(cfg.ny, cfg.nx)) if getattr(cfg, "sst_update", 0) else None

    # -- a domain that comes up in slabs gives its own start with them -----------------------------------------------

    def knows(self, place):
        """Whether this slab gave its start already; it does so once, before a digital filter runs."""
        if self._source is not None:
            return True
        return self.given is not None and bool(self.given["have"][place.cj0:place.cj0 + place.cny].all())

    def mask(self, name, manifest):
        if self._source is not None:
            return getattr(self._source, name)
        if self.masks is None:
            from gpuwm.surface_analysis import _read_plane
            path = Path(manifest).resolve()
            document = json.loads(path.read_text(encoding="utf-8"))
            if document.get("shape") != list(self.shape):
                raise ValueError("surface analysis grid shape differs from the model; remap the analysis with Rust before launch")
            self.masks = {key: _read_plane(path.parent, document[key], self.shape) for key in ("water", "lake")}
        return self.masks[name]

    def give(self, place, cfg, start_time, **planes):
        """A slab's rows of the domain's coordinates and of its start sea temperature and ice."""
        if start_time is None or any(value is None for value in planes.values()):
            raise ValueError("SST cycling needs the model's start time, latitude and longitude")
        if self.given is None:
            self.given = dict(have=np.zeros(self.shape[0], bool), cfg=cfg, start_time=start_time,
                              **{name: np.empty(self.shape, np.float32) for name in planes})
        rows = slice(place.cj0, place.cj0 + place.cny)
        for name, value in planes.items():
            self.given[name][rows] = value.get() if hasattr(value, "get") else np.asarray(value)
        self.given["have"][rows] = True

    @property
    def source(self):
        """The series behind the domain; for one that came up in slabs, checked against it once all of it is there."""
        if self._source is None:
            with self.lock:
                if self._source is None:
                    held = self.given
                    if held is None or not held["have"].all():
                        raise RuntimeError("the sea temperature updates were asked for before every slab of the domain "
                                           "had come up")
                    from gpuwm.config import piece_of
                    from gpuwm.surface_analysis import open_series
                    self._source = open_series(
                        held["cfg"].surface_analysis, shape=self.shape, start_time=held["start_time"],
                        cfg=piece_of(held["cfg"], ny=self.shape[0], nx=self.shape[1]),
                        latitude=held["latitude"], longitude=held["longitude"],
                        start_sst=held["sst"], start_xice=held["xice"], whole=False)
                    self.given = self.masks = None
        return self._source

    # -- inside a step -----------------------------------------------------------------------------------------------

    def due(self, elapsed_seconds):
        """``[(record, its whole planes), ...]`` the step at this time loads, the same for every part that asks."""
        when = float(elapsed_seconds)
        with self.lock:
            known = self.steps.get(when)
            if known is None:
                source = self.source
                if self.goes_on is not None:
                    source.goes_on_with(*self.goes_on)
                    self.goes_on = None
                known = [(row, source.host_planes(row)) for row in source.due(when)]
                earlier = sorted(time for time in self.steps if time < when)[1 - self.REMEMBERED:]
                self.steps = {time: self.steps[time] for time in earlier}
                self.steps[when] = known
            return known

    def goes_on_with(self, records, elapsed_seconds):
        """The fields come from a checkpoint of this time.  Every window of a running domain says so too, with the clock
        of its step: that changes nothing, those steps are known."""
        when = float(elapsed_seconds)
        with self.lock:
            if not self.steps or when < min(self.steps):
                self.steps.clear()
                self.goes_on = records, when

    def carry_member_offset(self, offset):
        with self.lock:
            self.source.carry_member_offset(offset)
            self.steps.clear()

    def cut(self, plane, place):
        """A part's own columns of a plane of the domain."""
        ny, nx = self.shape
        if 0 <= place.cj0 and place.cj0 + place.cny <= ny and 0 <= place.ci0 and place.ci0 + place.cnx <= nx:
            window = plane[place.cj0:place.cj0 + place.cny, place.ci0:place.ci0 + place.cnx]
        else:                                   # a window that looks across a periodic edge
            window = plane[np.ix_(np.arange(place.cj0, place.cj0 + place.cny) % ny,
                                  np.arange(place.ci0, place.ci0 + place.cnx) % nx)]
        return np.ascontiguousarray(window)


class SeaWindow:
    """The updates as one part of the domain sees them; stands where the whole domain's stand on a driver."""

    def __init__(self, domain, cfg, shape, place=None):
        self.domain, self.cfg, self.shape, self.place = domain, cfg, tuple(shape), place

    def __getattr__(self, name):
        # What a checkpoint, a receipt or a resumed run asks of the series is the domain's.
        if name.startswith("__") or name in ("domain", "cfg", "shape", "place"):
            raise AttributeError(name)
        return getattr(self.domain.source, name)

    def held_records(self):
        # A slab of a domain that is still coming up has nothing to say yet.
        return {} if self.domain._source is None else self.domain.source.held_records()

    def goes_on_with(self, records, elapsed_seconds):
        self.domain.goes_on_with(records, elapsed_seconds)

    def stand(self, place):
        """The part is now this one."""
        self.place = place

    def carry_member_offset(self, offset):
        self.domain.carry_member_offset(offset)

    def advance(self, fields, elapsed_seconds):
        import cupy as cp
        from gpuwm.surface_analysis import follow_records, load_record

        domain = self.domain
        records = domain.due(elapsed_seconds)
        source = domain.source
        if records:
            offset = source.member_offset
            if offset is not None:              # it may lie on another card
                offset = np.float32(cp.asnumpy(offset).reshape(-1)[0])
            place = self.place
            if place is None or (place.cny, place.cnx) != self.shape:
                raise RuntimeError("a part of a domain was stepped without being told where it lies; its sea temperature "
                                   "would be another place's")
            masks = [cp.asarray(domain.cut(mask, place)) for mask in (source.water, source.lake)]
            for row, planes in records:
                plane = source.on_card(row, [cp.asarray(domain.cut(whole, place)) for whole in planes], fields, masks)
                load_record(row, plane, masks, fields, self.cfg, offset)
        follow_records(fields, self.cfg, source.categories)


def bind_part(driver, cfg, start_time, latitude, longitude):
    """The updates of the part whose driver is being initialized (:func:`within`)."""
    domain, place = bound()
    if not isinstance(domain, DomainSea):       # the whole domain or nest, with its records at hand
        from gpuwm.surface_analysis import own_lakes
        driver.surface_analysis = domain
        own_lakes(driver, cfg, domain.device[1])
        return
    window = driver.surface_analysis = SeaWindow(domain, cfg, driver.fields["tsk"].shape, place)
    if place is None:
        return                                  # a tile buffer: its fields come from the store, its place with each window
    import cupy as cp
    from gpuwm.surface_analysis import own_lakes
    if not domain.knows(place):
        if not cfg.surface_analysis:
            raise ValueError("sst_update=1 needs surface_analysis pointing to a Rust-prepared manifest; without a "
                             "source stream the run would hold its initial SST")
        domain.give(place, cfg, start_time, latitude=latitude, longitude=longitude,
                    sst=driver.fields["sst"], xice=driver.fields["xice"])
    own_lakes(driver, cfg, cp.asarray(window.domain.cut(domain.mask("lake", cfg.surface_analysis), place)))


def domain_of(driver):
    """The records behind a driver of the whole domain or of a part of it; None without updates."""
    series = getattr(driver, "surface_analysis", None)
    if series is None or isinstance(series, SeaWindow):
        return None if series is None else series.domain
    held = getattr(series, "in_parts", None)
    if held is None:
        held = series.in_parts = DomainSea(series)
    return held


def stand(tile, spec):
    """Tell a tile buffer which window of its domain it holds now."""
    window = getattr(getattr(tile, "physics", None), "surface_analysis", None)
    if isinstance(window, SeaWindow):
        from gpuwm.core.wind_windows import Place
        window.stand(Place.window(spec))

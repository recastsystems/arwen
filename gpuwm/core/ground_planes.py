"""The ground planes of a domain after a step, whole on the card, wherever the domain itself lives.

The every-step cyclone products (:mod:`gpuwm.tc_accumulator`, :mod:`gpuwm.ensemble.cyclone_products`) read about a
dozen ground planes after each step. A domain in tiles or split over cards keeps its fields in a store, and what still
hangs on its ``DomainState`` is the copy it started from. :func:`ground_of` hands out the state itself where the domain
is whole, and otherwise a view that loads the named planes from the store, so the same arithmetic runs on the same words.
"""
from __future__ import annotations

from types import SimpleNamespace

#: What the products read: the surface physics' own planes and the two rain amounts with their bucket counters.
FIELDS = ("u10", "v10", "ust", "hfx", "qfx", "t2", "th2", "q2", "pblh", "psfc", "xland")
RAIN = ("mp_rainnc", "cu_rainc", "i_rainnc", "i_rainc")


class StorePlanes:
    """The planes of one committed step of a domain that lives in a store. Loaded as they are read, once each."""

    def __init__(self, state, stream):
        self._state, self._stream, self._held = state, stream, {}
        self.elapsed_seconds = float(state.elapsed_seconds)
        driver = getattr(state, "physics", None)
        self.physics = SimpleNamespace(surface_enabled=getattr(driver, "surface_enabled", True), fields=_Fields(self))
        size = getattr(state, "_bucket_mm", None)
        if size is not None:
            self._bucket_mm = size
        run = stream.tiled_run
        if getattr(run, "ranked", False):
            # Each card sends the parts it owns of these planes and nothing else; the store of a split domain is
            # only as fresh as the last download that named a field.
            present = set(run.store_keys())
            run.download([key for key in (*("fields/" + n for n in FIELDS), *("scratch/" + n for n in RAIN)) if key in present])
            run.wait_downloads(run.pending_downloads())
            self._store = run.raw_store
        else:
            self._store = stream.read_store()

    def plane(self, key):
        import cupy as cp
        if key not in self._held:
            value = self._store.get(key)
            self._held[key] = None if value is None else cp.asarray(value)
        return self._held[key]

    @property
    def ht(self):
        import cupy as cp
        from gpuwm.core.streaming import domain_field
        if "ht" not in self._held:
            self._held["ht"] = cp.asarray(domain_field(self._state, "ht", setup=True))
        return self._held["ht"]

    def existing_scratch(self, slot):
        return self.plane("scratch/" + slot)


class _Fields:
    """``physics.fields`` of the view: only what the store carries."""

    def __init__(self, planes):
        self._planes = planes

    def __contains__(self, name):
        return self._planes._store.get("fields/" + name) is not None

    def __getitem__(self, name):
        value = self._planes.plane("fields/" + name)
        if value is None:
            raise KeyError(name)
        return value


def ground_of(state):
    """``state`` where its domain is whole on the card, else the planes of its store."""
    if isinstance(state, StorePlanes):
        return state
    stream = getattr(state, "_streamed_domain", None)
    return state if stream is None else StorePlanes(state, stream)

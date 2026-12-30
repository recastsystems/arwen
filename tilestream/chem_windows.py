"""Transported chemistry in tiles: what a window's chemistry holds of its place, and the domain's mass ledger.

A buffer steps one window after another.  Its chemistry state
(:class:`gpuwm.core.chem_state.ChemState`) is one object, so before every window
:class:`ChemWindows` gives it what belongs to that window and takes back what the
step left:

* :data:`OF_THE_WINDOW` stays with the window from step to step;
* :data:`OF_THE_STEP` is worked out from the window's fields inside a step and must
  not reach the next window, which steps from the same clock;
* :data:`EVERYWHERE_THE_SAME` may stay on the buffer.

Fire emissions are read once for the whole domain (:class:`WindowFrames`): the amounts
come from the domain's own remapping, and a window gets its cut.  So are the planes of a
yearly inventory (:class:`WindowInventory`), whose cells are divided as the domain divides them.

The mass ledger counts every column once.  A window counts the columns it writes
(``ledger_window``) and leaves one step's changes on the card; after the last window
they are added in the order of the windows into the domain's vectors, which the store
holds.  :class:`tilestream.sfire_smoke.RankedSmokeLedger` does the same for a domain
split over cards, with the same sum (:func:`fold`).  Another order of the sum can
change the last bits of the ledger, never a tracer.  Where several cards sweep the
windows (:mod:`tilestream.cards`), the first adds the changes of all of them, in the
same order (:meth:`ChemWindows.put_together`), and they read one set of emission frames.
"""
from __future__ import annotations

import threading

from gpuwm.core.chem_context import LEDGER_BUCKETS
from gpuwm.core.chem_state import LEDGER_TOTALS, ledger_attr

#: One step's ledger vectors of a window, in this order.
NAMES = (*LEDGER_TOTALS, *LEDGER_BUCKETS)

OF_THE_WINDOW = ("initialized", "fire_trailing", "fire_carry_ready")
OF_THE_STEP = ("radiation_aerosols", "radiation_aerosols_time", "fire_inputs_loaded", "plume_rebuilt_columns",
               "plume_ran_ktau", "plume_ran_columns")
#: Fields of the place inside a table that may stay: a window makes them again.
FIELDS_IN_TABLES = {"gocart_dust_cache": ("erod", "isltyp")}
#: Tables, parameters and work arrays that every step writes before it reads them.
EVERYWHERE_THE_SAME = frozenset({
    "table", "transported", "prescribed", "shape", "arena", "prescribed_arena", "processes", "start_time",
    "prep", "ddvel", "history_due", "streamed_history", "externally_managed_ledger", "ledger_window",
    "gocart_dust_cache", "gocart_settling_cache", "gocart_drydep_cache", "gocart_optics_tauaer", "emission_frames",
    "gocart_seasalt_cache", "gocart_sulfur_roles", "gocart_ageing_cache", "gocart_ageing_work", "inventory_frames",
    "inventory_extent"})


def fold(vectors, views):
    """Add one step's ledger of every part (``views``, each ``[name, species]``) into the domain's ``vectors``."""
    import cupy as cp

    before = sum(view[NAMES.index("initial")] for view in views)
    after = sum(view[NAMES.index("current")] for view in views)
    # The flag is read on the card in every step: a checkpoint can replace these vectors.
    fresh = vectors["started"] == 0
    for name in ("initial", "current"):
        vectors[name][...] = cp.where(fresh, before, vectors[name])
    vectors["started"][...] = 1
    vectors["transport"][...] += before - vectors["current"]
    for name in LEDGER_BUCKETS:
        for view in views:
            vectors[name][...] += view[NAMES.index(name)]
    vectors["current"][...] = after


#: The cards of one domain ask its emission frames from their own threads.
_FRAMES = threading.Lock()


def _cut(spec):
    """The columns of a window in a plane of the domain."""
    import numpy as np

    return np.ix_((spec.cj0 + np.arange(spec.cny)) % spec.ny, (spec.ci0 + np.arange(spec.cnx)) % spec.nx)


class WindowFrames:
    """The domain's :class:`gpuwm.chem_emission_frames.EmissionFrames` as one window sees them.

    Only the columns that the window writes back (``columns``) burn.  Its margin has gone through the
    step without the neighbours beyond it, and a plume there would rise through air that no column has.
    """

    def __init__(self, frames, spec, columns):
        import numpy as np

        self.frames = frames
        south, north, west, east = columns
        self.margin = np.ones((spec.cny, spec.cnx), bool)
        self.margin[south:north, west:east] = False
        self.cut = _cut(spec)

    @property
    def reference_time(self):
        return self.frames.reference_time

    @property
    def absence_said(self):
        return self.frames.absence_said

    @absence_said.setter
    def absence_said(self, said):
        self.frames.absence_said = said

    def available_hours(self, source, field):
        return self.frames.available_hours(source, field)

    def together(self):
        return self.frames.together()

    def at(self, source, field, valid_time):
        with _FRAMES:
            value = self.frames.at(source, field, valid_time)[self.cut]
        value[self.margin] = 0
        return value


class WindowInventory:
    """The domain's yearly inventory as one window sees it.  Its planes stay on the card from step to step."""

    def __init__(self, frames, cut):
        self.frames, self.cut, self._planes = frames, cut, {}

    def at(self, source, field, valid_time=None):
        import cupy as cp

        plane = self._planes.get((source, field))
        if plane is None:
            with _FRAMES:
                value = self.frames.at(source, field, valid_time)[self.cut]
            plane = self._planes[source, field] = cp.asarray(value)
        return plane


def inventory_terms(cfg) -> int:
    """How many planes of a yearly inventory a run of ``cfg`` reads."""
    if not getattr(cfg, "chem_sets", "") or not getattr(cfg, "chem_sources", ""):
        return 0
    from gpuwm.chem_table import load
    from gpuwm.core.chem_inventory import pack_terms, rows

    table = load(cfg)
    enabled = set(getattr(table, "enabled_sources", ()))
    return len({(term.source, term.field) for term in pack_terms(rows(table)) if term.source in enabled})


def inventory_card_bytes(cfg) -> int:
    """The windows' cuts of those planes on the card; the margins of a window make them up to three times the domain."""
    return 3 * 4 * int(cfg.ny) * int(cfg.nx) * inventory_terms(cfg)


def fresh(chem):
    """Drop what the last step or the last window left in ``chem`` for itself, ahead of a step."""
    for table, names in FIELDS_IN_TABLES.items():
        for name in names:
            (getattr(chem, table, None) or {}).pop(name, None)
    for name in OF_THE_STEP:
        vars(chem).pop(name, None)


def _place(home, geography) -> dict:
    """Where the columns of the whole domain lie."""
    from tilestream.driver import geography_inventory

    return {"latitude": _host(home["fields/xlat"]), "longitude": _host(home["fields/xlong"]),
            "map_factors": _host(geography_inventory(geography)["setup/msft"])}


def _domain_frames(home, tile, cfg, geography):
    """The emission frames of the whole domain; every hour of the day before the start stays for all windows."""
    from gpuwm.chem_emission_frames import domain_frames

    frames = domain_frames(tile.chem.table, cfg, tile.chem, **_place(home, geography))
    frames.keep = max(frames.keep, 24)
    return frames


def tell_extent(tiles, home, geography) -> None:
    """The slabs of a split domain divide the inventory's cells as the whole domain does."""
    from gpuwm.chem_inventory_frames import extent

    if tiles[0].chem.table.rows_for("emission.inventory"):
        place = _place(home, geography)
        whole = extent(place["latitude"], place["map_factors"])
        for tile in tiles:
            tile.chem.inventory_extent = whole


def _host(value):
    import numpy as np

    return value if isinstance(value, np.ndarray) else value.get()


class ChemWindows:
    """The chemistry of one tiled run on one card."""

    #: The windows are a part of the domain's: another card's :meth:`put_together` closes the step.
    several = False

    @classmethod
    def of(cls, home, tiles, specs, cfg, geography=None):
        """None without chemistry, and for the smoke of a fire alone, which sums whole fields itself."""
        from tilestream.sfire_smoke import accepts

        if not getattr(cfg, "chem_sets", "") or accepts(cfg):
            return None
        return cls(home, tiles, specs, cfg, geography)

    def __init__(self, home, tiles, specs, cfg, geography):
        import cupy as cp
        from tilestream.sfire_smoke import GlobalSmokeLedger

        self.vectors = GlobalSmokeLedger._vectors(home)
        self.steps = cp.zeros((len(specs), len(NAMES), len(tiles[0].chem.transported)), cp.float64)
        self.kept = [{} for _ in specs]
        self.columns = []
        for spec in specs:
            transfer, = spec.scatter("mass")
            y, x = transfer.tile_y, transfer.tile_x
            self.columns.append((y.start, y.stop, x.start, x.stop))
        for tile in tiles:
            tile.chem.externally_managed_ledger = True
        self._done = []
        self._behind = [None] * len(specs)
        self.frames = None
        if tiles[0].chem.table.rows_for("emission.fire"):
            domain = _domain_frames(home, tiles[0], cfg, geography)
            self.frames = [WindowFrames(domain, spec, columns) for spec, columns in zip(specs, self.columns)]
        self.inventory = None
        if inventory_terms(cfg):
            from gpuwm.chem_inventory_frames import HostInventoryFrames
            domain = HostInventoryFrames(tiles[0].chem.table, dx_m=float(cfg.dx), **_place(home, geography))
            self.inventory = [WindowInventory(domain, _cut(spec)) for spec in specs]

    def before(self, window, tile) -> None:
        """In the buffer's stream, ahead of the window's step."""
        import cupy as cp

        chem = tile.chem
        if self._behind[window] is not None:
            cp.cuda.get_current_stream().wait_event(self._behind[window])
        fresh(chem)
        if self.frames is not None:
            chem.emission_frames = self.frames[window]
        if self.inventory is not None:
            chem.inventory_frames = self.inventory[window]
        chem.ledger_window = self.columns[window]
        for name in OF_THE_WINDOW:
            vars(chem).pop(name, None)
        vars(chem).update(self.kept[window])

    def after(self, window, tile, stream) -> None:
        """In ``stream``, behind the window's step."""
        import cupy as cp

        self.kept[window] = {name: vars(tile.chem)[name] for name in OF_THE_WINDOW if name in vars(tile.chem)}
        for row, name in enumerate(NAMES):
            self.steps[window, row] = getattr(tile, ledger_attr(name))
        done = cp.cuda.Event(disable_timing=True)
        done.record(stream)
        self._done.append(done)
        self._behind[window] = done

    def end(self, stream) -> None:
        """After the last window of a step, in its stream."""
        for done in self._done:
            stream.wait_event(done)
        self._done.clear()
        if self.several:
            return
        with stream:
            fold(self.vectors, list(self.steps))

    def with_others(self, others) -> None:
        """This card has the first windows of the domain, ``others`` the rest."""
        for each in (self, *others):
            each.several = True
            for mine, first in ((each.frames, self.frames), (each.inventory, self.inventory)):
                for window in mine or ():
                    window.frames = first[0].frames

    def put_together(self, others) -> None:
        """One step's ledger of every card's windows, in the order of the plan; the cards are quiet, this one is in use."""
        import cupy as cp
        from tilestream.meeting import to_host

        fold(self.vectors, [*self.steps, *(row for each in others for row in cp.asarray(to_host(each.steps)))])
        cp.cuda.get_current_stream().synchronize()

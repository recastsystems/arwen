"""A home on the card for the carriers a tiled domain moves every step.

A domain in tiles keeps its carriers in system memory, and every window brings them up and takes them down again.
Where the card has room beside the windows, chosen carriers live there instead: a window takes them from an array on
the card and gives them back to it, and nothing of them crosses the bus.  The store in system memory stays the place
every reader and writer outside the sweep knows.  :class:`CardHome` writes back what the steps have changed before
anybody reads the store, and loads everything again after somebody could have written to it.

What to keep is a question of bytes moved for each byte held (:func:`choose`): a carrier that goes both ways first,
then one that only goes up.  A carrier that an ordinary step does not move at all (:mod:`tilestream.suite_transfers`)
is never kept.  :func:`choose` needs shapes only, so a plan can ask it before anything is allocated.

A carrier can go back to system memory in the middle of a run (:func:`give_back`), when the card has no room for
something that must be there (:mod:`gpuwm.core.card_room`).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from types import SimpleNamespace
from typing import Any, Mapping
from weakref import WeakSet

from gpuwm.core import card_room

from tilestream import gather as _gather

#: Read or written on the host between steps, field by field: the lake columns are counted from the store's mask, and
#: the run loop reads the sun's peak from the store after each step.
STAYS_IN_THE_STORE = frozenset({"fields/lakemask", "fields/swdown",
                                # written after the last window of a step (tilestream.whole_values)
                                *("scratch/ltng_" + name for name in ("ic_flashrate", "cg_flashrate", "ic_flashcount",
                                                                      "cg_flashcount"))})
#: The map factors, terrain and latitudes, one name for all of them: read by every window, never written.
GEOGRAPHY = "geography"


@dataclass(frozen=True)
class Choice:
    """The carriers to keep, what they cost on the card and what an ordinary step no longer sends."""

    names: tuple = ()
    home_bytes: int = 0
    ring_bytes: int = 0
    up_bytes: int = 0
    down_bytes: int = 0

    @property
    def vram_bytes(self) -> int:
        return self.home_bytes + self.ring_bytes


def make_plan(src, dst, spec, direction, **options):
    """The copies between a window and the store; none where all that moves lives on the card."""
    if not src and not dst:
        return _gather.TilePlan(direction, spec, [], (direction, "nothing"), ())
    return _gather.make_plan(src, dst, spec, direction, **options)


def moves(cfg):
    """``(never up, never down)`` in an ordinary step of ``cfg``; both empty for a suite without a row or a record."""
    from gpuwm.core.sea_windows import moved_by
    from tilestream.physics_inventory import StepInventory
    from tilestream.suite_transfers import suite_for

    row = suite_for(cfg)
    if row is None:
        by_hand = StepInventory.ordinary_moves(cfg)
        if any(by_hand):            # as in gpuwm.core.streaming.attach: a record serves the suites without a hand list
            return by_hand
        from tilestream import step_record
        from tilestream.recorded_transfers import Lists

        record, _ = step_record.find(cfg)
        return (frozenset(), frozenset()) if record is None else Lists(record, moved_by(cfg)).moves()
    from tilestream.physics_inventory import edge_transfers
    never = row.zero | row.idle | row.written
    if edge_transfers():
        never |= row.ringed | row.reflectivity
    return never | row.radiation | row.radii, never | row.fixed | row.radiation | row.held | row.radii


def names_for(store, geography, cfg, decision, *, split=False, reserved=0) -> tuple:
    """The carriers of ``store`` that fit the room the plan gave (``card_home_bytes`` of its detail)."""
    from tilestream.autoplan import is_periodic_x, is_periodic_y
    from tilestream.spec import plan_tiles

    detail = decision.detail
    specs = plan_tiles(int(cfg.nx), int(cfg.ny), int(decision.tile_nx), int(decision.tile_ny), int(decision.halo), True,
                       periodic_x=is_periodic_x(cfg), periodic_y=is_periodic_y(cfg),
                       align_writeback=bool(detail.get("align_writeback")),
                       balance_edges=bool(detail.get("balanced_window")))
    found = ledger(cfg, specs, int(decision.nbuffers), shapes=store,
                   geography_bytes=sum(int(getattr(a, "nbytes", 0)) for a in (geography or {}).values()))
    if detail.get("card_home_geography"):
        # The store can hold a plane more than the plan counted. A plane then stays out, not 170 MB of base state.
        found.sort(key=lambda row: row[3] != GEOGRAPHY)
    room = max(0, room_for(cfg, decision) - reserved)
    if not split:
        return fit(found, room).names
    # Put maps in the existing allowance, never on top of it. Leave the
    # mapped fields in the ordinary ring. A field without a device mapping
    # stays on the normal copy path at construction.
    from tilestream.sparse_store import CANDIDATES, mask_bytes
    sparse = []
    if (int(cfg.mp_physics) == 18 and not is_periodic_x(cfg) and not is_periodic_y(cfg)
            and fit(found).vram_bytes > room):
        shape = (int(cfg.nz), int(cfg.ny), int(cfg.nx))
        size = mask_bytes(shape)
        for _, _, _, name, up, down in found:
            if (name in CANDIDATES and up and down and size <= room
                    and store[name].shape == shape):
                sparse.append(name)
                room -= size
    dense = fit([r for r in found if r[3] not in sparse], room)
    if not sparse:
        return dense.names, ()
    # Once the ordinary carriers have their space, spend the remainder on
    # whole stacks instead of leaving them on the bus. The ordered ledger
    # puts the cloud fractions and heating ahead of hydrometeor species.
    left = room - dense.vram_bytes
    promoted = []
    for _, stack, bands, name, _, _ in found:
        if name in sparse and stack + bands - size <= left:
            left -= stack + bands - size
            promoted.append(name)
            sparse.remove(name)
    return tuple(sorted((*dense.names, *promoted))), tuple(sparse)


def room_for(cfg, decision) -> int:
    """What the plan gave the kept carriers, or what an earlier start of the same windows had left for them."""
    from tilestream import last_layout
    room = int(decision.detail.get("card_home_bytes", 0))
    left = last_layout.home_room(cfg, decision)
    return room if left is None else min(room, left)


def detail_of(kept) -> dict:
    """What a plan says of the home it priced: its bytes, and whether the geography is part of them."""
    if not kept.names:
        return {}
    return {"card_home_bytes": kept.vram_bytes, **({"card_home_geography": True} if GEOGRAPHY in kept.names else {})}


#: Allocated with the physics and never a carrier: the lake's and the radiation's own planes, an eclipse's track.
_NOT_CARRIED = ("driver/lake/", "driver/radiation/", "fields/ecl", "fields/ecm", "fields/eco", "fields/elat_",
                "fields/elon_")
_DIAGNOSTICS = ("cldfra", "rthraten", "olr")


def store_names(shapes) -> dict:
    """The carriers a configuration allocates, by the names they have in a store."""
    out = {}
    for name, shape in shapes.items():
        head, _, rest = name.partition("/")
        if head == "driver" and rest in _DIAGNOSTICS:
            name = "diag/" + rest
        name = name.replace("driver/fields/", "fields/", 1).replace("driver/_pending", "driver/pending", 1)
        if not name.startswith(_NOT_CARRIED):
            out[name] = shape
    return out


def carrier_shapes(cfg) -> dict:
    """The carriers of ``cfg``'s store, counted from the configuration."""
    from gpuwm.core.devices_memory import inventory_shapes
    # The acoustic loop's pressure velocity is a carrier that no allocation list names.
    return {"acoustic/ww_pp": (int(cfg.nz) + 1, int(cfg.ny), int(cfg.nx)), **store_names(inventory_shapes(cfg))}


def price(cfg, specs, nbuffers: int, room: int | None = None, *, shapes=None, geography_bytes: int = 0) -> Choice:
    """The term of a plan: what a home in ``room`` bytes holds, costs and saves with these windows.

    Before a store exists its carriers are counted from the configuration (3.28 GB for a 700 x 630 x 49 domain of the
    3 km HRRR suite whose store then asked for 3.20); the run chooses again from the real store and never takes more
    than the room it was given.
    """
    return fit(ledger(cfg, specs, nbuffers, shapes=shapes, geography_bytes=geography_bytes), room)


@lru_cache(maxsize=2048)
def ring_cells(specs, depth) -> dict:
    """The cells of the windows' ring by kind.  They are the same for every price of a layout, and the plans of one domain
    ask for them again."""
    from tilestream.rings import saved_cells
    return saved_cells(specs, depth)


def ledger(cfg, specs, nbuffers: int, *, shapes=None, geography_bytes: int = 0, never=None) -> list:
    """The carriers a step of these windows moves (:func:`rows`), for a plan that asks :func:`fit` about many rooms."""
    if shapes is None:
        shapes = carrier_shapes(cfg)
    ring = SimpleNamespace(plane_cells=ring_cells(tuple(specs), max(0, nbuffers - 1)))
    cells = sum(int(s.cnx) * int(s.cny) for s in specs) / (int(cfg.nx) * int(cfg.ny))
    return rows(shapes, cfg, ring, cells, geography_bytes=geography_bytes, never=never)


def choose(shapes: Mapping[str, Any], cfg, ring_plan, redundancy: float, budget: int | None = None, *,
           geography_bytes: int = 0) -> Choice:
    """What to keep of ``shapes`` (``{carrier: shape or array}``) in ``budget`` bytes of card memory; None is all.

    ``ring_plan`` is the windows' :class:`tilestream.rings.RingPlan`: a carrier kept on the card keeps its bands there
    too.  ``redundancy`` is the windows' cells over the domain's.
    """
    return fit(rows(shapes, cfg, ring_plan, redundancy, geography_bytes=geography_bytes), budget)


def rows(shapes: Mapping[str, Any], cfg, ring_plan, redundancy: float, *, geography_bytes: int = 0, never=None) -> list:
    """``(bytes saved for each held, bytes, bands, name, up, down)`` of every carrier a step moves, best first.

    ``never`` is :func:`moves` of ``cfg`` where the caller has it already."""
    never_up, never_down = moves(cfg) if never is None else never
    ny, nx = int(cfg.ny), int(cfg.nx)
    found = []
    if geography_bytes:
        found.append((redundancy, geography_bytes, 0, GEOGRAPHY, int(redundancy * geography_bytes), 0))
    for name, value in shapes.items():
        shape = tuple(int(n) for n in getattr(value, "shape", value))
        if name in STAYS_IN_THE_STORE or len(shape) < 2 or shape[-2] not in (ny, ny + 1) or shape[-1] not in (nx, nx + 1):
            continue
        size = int(getattr(getattr(value, "dtype", None), "itemsize", 4))
        for n in shape:
            size *= n
        up = 0 if name in never_up else redundancy
        down = 0 if name in never_down else 1.0
        if not up + down:
            continue
        kind = ("v" if shape[-2] == ny + 1 else "u" if shape[-1] == nx + 1 else "mass")
        cells = ring_plan.plane_cells.get(kind, max(ring_plan.plane_cells.values()))
        band = size * cells // (shape[-2] * shape[-1]) if up else 0
        found.append(((up + down) * size / (size + band), size, band, name, int(up * size), int(down * size)))
    return sorted(found, key=lambda r: (-round(r[0], 6), -r[1], r[3]))


def fit(found: list, budget: int | None = None) -> Choice:
    """What of :func:`rows` is kept in ``budget`` bytes; None is all."""
    kept, home, ring, sent, back = [], 0, 0, 0, 0
    for _value, size, band, name, up, down in found:
        if budget is not None and home + ring + size + band > budget:
            continue
        kept.append(name)
        home, ring, sent, back = home + size, ring + band, sent + up, back + down
    return Choice(tuple(sorted(kept)), home, ring, sent, back)


#: The homes of this process.
_HOMES: WeakSet = WeakSet()


def give_back(need: int):
    """One carrier goes back to system memory from a home on this card: ``(home, name)``, or None where none is left.

    Of those that free ``need`` bytes alone the one a step moves the fewest bytes of; the largest where none does.
    """
    import cupy as cp
    here = int(cp.cuda.runtime.getDevice())
    found = [(sent, size, name, home) for home in _HOMES if home.device == here for sent, size, name in home.sizes()]
    if not found:
        return None
    enough = [row for row in found if row[1] >= need]
    _, _, name, home = (min(enough, key=lambda row: row[:3]) if enough else max(found, key=lambda row: row[1:3]))
    home.give_back(name)
    return home, name


class CardHome:
    """The arrays on the card, and the two whole-domain copies that keep the store true for everybody else."""

    def __init__(self, home, names, *, nz, ny, nx, cfg=None, sparse=()):
        import cupy as cp
        from tilestream.spec import plan_tiles

        self._store, self._nz = home, nz
        self._domain = plan_tiles(nx, ny, nx, ny, 0, False)[0]
        self._plans = {}
        self.arrays = {name: cp.empty(home[name].shape, home[name].dtype) for name in names}
        #: All that began here. A carrier given back stays one of them: its window's copies are still made here.
        self.sparse = None
        self.names = frozenset(self.arrays)
        if sparse:
            from tilestream.sparse_store import SparseStore
            maps = SparseStore(home, sparse, nz, ny, nx)
            if maps.host:
                self.sparse = maps
                self.names |= frozenset(maps.host)
        #: ``{name: bytes}`` of the carriers that went back to system memory during the run.
        self.returned: dict = {}
        self.device, self._cfg = int(cp.cuda.runtime.getDevice()), cfg
        self._issued: dict = {}
        self._on_return = None
        #: The store can be newer than the card: at the start, and after anybody took it who may have written to it.
        self.store_written = True
        #: Carriers a step has changed on the card since they were last written back.
        self.changed: set = set()
        self.loads = self.writes_back = 0
        _HOMES.add(self)

    @classmethod
    def make(cls, home, names, **extents):
        """The home, or None with a warning when the card has no room for it after all."""
        import cupy as cp
        from gpuwm.io.checkpoint_staging import allocation_refused, warn_fallback
        try:
            return cls(home, names, **extents)
        except Exception as exc:
            if not allocation_refused(exc, cp):
                raise
            cp.get_default_memory_pool().free_all_blocks()
            warn_fallback("Could not keep the fields of the domain on the card. Moving them through system memory "
                          "makes each step slower.")
            return None

    @property
    def nbytes(self) -> int:
        return (sum(int(a.nbytes) for a in self.arrays.values())
                + (self.sparse.mask.nbytes if self.sparse is not None else 0))

    def _plan(self, direction, src, dst, spec, *, place=None):
        key = (direction, place, tuple(src if direction == "scatter" else dst))
        plan = self._plans.get(key)
        if plan is None:
            plan = self._plans[key] = _gather.make_plan(src, dst, spec, direction, nz=self._nz)
        return plan

    def take(self, window, store) -> dict:
        """Remove from a copy's two lists the carriers that live here, and return the window's arrays."""
        out = {name: window.pop(name) for name in tuple(window) if name in self.names}
        for name in self.names:
            store.pop(name, None)
        return out

    def _from_the_store(self, window) -> tuple:
        """A window's carriers that still live here, and those that went back."""
        if not self.returned:
            return window, {}
        return ({name: arr for name, arr in window.items() if name in self.arrays},
                {name: arr for name, arr in window.items() if name not in self.arrays})

    def _issue(self, stream) -> None:
        """The last copy on ``stream``, for :meth:`give_back` to wait for."""
        import cupy as cp
        event = self._issued.get(stream.ptr)
        if event is None:
            event = self._issued[stream.ptr] = cp.cuda.Event()
        event.record(stream)

    @card_room.copies()
    def gather(self, itile, buffer, window, spec, stream) -> int:
        if not window:
            return 0
        if self.sparse is not None:
            self.sparse.copy(window, spec, itile, "gather", stream)
            window = {k: a for k, a in window.items() if k not in self.sparse.host}
        window, sent = self._from_the_store(window)
        if sent:
            src = {name: self._store[name] for name in sent}
            self._plan("gather", src, sent, spec, place=(itile, buffer)).execute(src, sent, stream)
        moved = 0
        if window:
            src = {name: self.arrays[name] for name in window}
            plan = self._plan("gather", src, window, spec, place=(itile, buffer))
            plan.execute(src, window, stream)
            moved = plan.nbytes
        self._issue(stream)
        return moved

    @card_room.copies()
    def scatter(self, itile, buffer, window, spec, stream) -> int:
        if not window:
            return 0
        if self.sparse is not None:
            self.sparse.copy(window, spec, itile, "scatter", stream)
            window = {k: a for k, a in window.items() if k not in self.sparse.host}
        window, sent = self._from_the_store(window)
        if sent:
            dst = {name: self._store[name] for name in sent}
            self._plan("scatter", sent, dst, spec, place=(itile, buffer)).execute(sent, dst, stream)
        moved = 0
        if window:
            dst = {name: self.arrays[name] for name in window}
            plan = self._plan("scatter", window, dst, spec, place=(itile, buffer))
            plan.execute(window, dst, stream)
            self.changed.update(window)
            moved = plan.nbytes
        self._issue(stream)
        return moved

    def sizes(self) -> list:
        """``(bytes a step moves of it, bytes, name)`` of every carrier here."""
        up, down = (frozenset(), frozenset()) if self._cfg is None else moves(self._cfg)
        return [((2 - (name in up) - (name in down)) * int(a.nbytes), int(a.nbytes), name)
                for name, a in self.arrays.items()]

    def give_back(self, name) -> None:
        """``name`` lives in system memory from here on, also from the middle of a step.

        Every window in work has a copy of its own, and the bands beside it stay where they are. The copies between
        windows and home are waited for by their events and not by the card, which cannot be waited for while a step is
        recorded as a graph. A recorded step has no address of this array: only copies read and write it, and they
        are issued anew for each window.
        """
        import cupy as cp
        for event in self._issued.values():
            event.synchronize()
        if name in self.changed and not self.store_written:
            stream = cp.cuda.Stream(non_blocking=True)
            src, dst = {name: self.arrays[name]}, {name: self._store[name]}
            _gather.make_plan(src, dst, self._domain, "scatter", nz=self._nz).execute(src, dst, stream)
            stream.synchronize()
            del src
        self.changed.discard(name)
        self._plans = {key: plan for key, plan in self._plans.items() if name not in key[2]}
        self.returned[name] = int(self.arrays.pop(name).nbytes)

    def remember(self, beyond_the_plan: bool) -> None:
        """Into the run's receipt, and for its next start where the run itself was larger than its plan."""
        if self._on_return is not None:
            self._on_return(dict(self.returned), beyond_the_plan)

    @card_room.copies()
    def load(self, stream) -> None:
        """Before a sweep: everything from the store, where somebody could have written to it."""
        if not self.store_written:
            return
        src = {name: self._store[name] for name in self.arrays}
        if self.sparse is not None:
            self.sparse.invalidate(stream)
        if src:
            self._plan("gather", src, self.arrays, self._domain).execute(src, self.arrays, stream)
        stream.synchronize()
        self.changed.clear()
        self.store_written = False
        self.loads += 1

    @card_room.copies()
    def write_back(self, stream, names=None) -> None:
        """The steps have ended and their copies have landed: what they changed goes to the store."""
        names = sorted(self.changed if names is None else self.changed.intersection(names))
        if not names:
            return
        src = {name: self.arrays[name] for name in names}
        dst = {name: self._store[name] for name in names}
        self._plan("scatter", src, dst, self._domain).execute(src, dst, stream)
        stream.synchronize()
        self.changed.difference_update(names)
        self.writes_back += 1


class TwoRings:
    """The bands of the carriers in the store and of those on the card, saved and patched as one ring."""

    def __init__(self, store, card):
        self.store, self.card = store, card
        self.plan, self.fields = store.plan, store.fields
        self.arena_on_device = store.arena_on_device
        self.card_bytes = 0
        self._saved = {}

    @property
    def nbytes(self) -> int:
        return self.store.nbytes + self.card.nbytes

    def prepare(self, home, tile, names):
        """Both arenas were allocated whole."""

    def save(self, itile, tile_arrays, stream) -> int:
        self.card_bytes += self.card.save(itile, tile_arrays, stream)
        moved = self.store.save(itile, tile_arrays, stream)
        # Two carriers of one window can share memory, one of them in each arena: no patch before both saves.
        self._saved[itile] = stream.record()
        return moved

    def patch(self, itile, tile_arrays, stream) -> int:
        saved = self._saved.pop(itile, None)
        if saved is not None:
            stream.wait_event(saved)
        self.card_bytes += self.card.patch(itile, tile_arrays, stream)
        return self.store.patch(itile, tile_arrays, stream)

    def free(self) -> None:
        self._saved.clear()
        self.store.free()
        self.card.free()

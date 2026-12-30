"""The hydrology of a domain that is stepped in parts: its windows ([tiles]) or its slabs on several cards ([devices]).

Water runs from one part to the next, so the catchments and the rivers stay in one piece on one card and are worked out
once a step. A part of the domain holds no rivers (:class:`HydroPart`). At the place in its step where the whole domain
calls the hydrology, right after the land surface, it gives its own columns of what the land surface has made to
planes of the whole domain. When every part has given, :class:`DomainHydro` runs the prepared stages once, on the numbers
the whole run has them on.

The same way serves a domain that is loaded in row slabs and is never whole on the card: the slabs only declare the fields
the hydrology adds to the land surface, and the stages are prepared once the store holds the whole domain.
"""
from __future__ import annotations

from collections import namedtuple
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
import threading
from types import MappingProxyType, SimpleNamespace

import numpy as np

#: What a physics driver being initialized is: a whole domain (None), a made-up domain without rivers, or a part.
_ROLE = ContextVar("gpuwm_hydro_role", default=None)
_NO_RIVERS = object()


class _Part:
    """A part is being built: of the domain whose driver is ``owner``, or a row slab of the map ``grid``."""

    def __init__(self, owner=None, grid=None):
        self.owner, self.grid = owner, grid


@contextmanager
def _as(role):
    token = _ROLE.set(role)
    try:
        yield
    finally:
        _ROLE.reset(token)


def part_of(driver):
    """Around the construction of a window or slab of the domain ``driver`` belongs to."""
    hydro = getattr(driver, "hydro", None)
    return _as(_NO_RIVERS if hydro is None else _Part(owner=hydro))


def rows_of(grid):
    """Around the construction of one row slab of the map ``grid``, before the domain exists."""
    return _as(_Part(grid=grid))


def made_up():
    """Around the construction of a domain that stands on no map: it has no rivers, unless it is a part of one that has."""
    role = _ROLE.get()
    return _as(_NO_RIVERS if role is None else role)


def attach_part(physics, state, settings):
    """``(settled, hydro)`` for a driver being initialized: settled is False for a whole domain."""
    role = _ROLE.get()
    if role is None:
        return False, None
    if role is _NO_RIVERS:
        return True, None
    if role.owner is None and not settings:
        return True, None
    part = HydroPart(physics, state, owner=role.owner, grid=role.grid, settings=settings)
    part.declare()
    physics.hydro = part
    return True, part


def _path(root, path):
    value = root[path[0]]
    for name in path[1:]:
        value = value[name] if isinstance(value, Mapping) else getattr(value, name)
    return value


def _split(path):
    """``physics.fields.qfx`` as its steps; a path without a root starts at the state."""
    steps = tuple(path.split("."))
    return steps if steps[0] in ("state", "physics") else ("state", *steps)


def _carrier_of(array, manifest):
    for key, value in manifest.items():
        if value is array:
            return key
    return None


class HydroPart:
    """Stands where the whole domain's hydrology stands, on the driver of one part of it."""

    #: Nothing of a part goes into a checkpoint: the domain writes the hydrology once.
    arrays = MappingProxyType({})

    def __init__(self, physics, state, *, owner=None, grid=None, settings=None):
        self.physics, self.state = physics, state
        #: The hydrology this part belongs to, or None where the domain is still being loaded.
        self.owner = owner.owner if isinstance(owner, HydroPart) else owner
        self.grid = owner.grid if isinstance(owner, HydroPart) else grid
        self.settings = owner.settings if isinstance(owner, HydroPart) else settings
        self.domain = None
        self.place = None

    def declare(self):
        """Add the fields the stages add to the land surface, so every part carries what the whole domain carries."""
        import importlib
        for row in (self.owner.stage_rows if self.owner is not None else resolved(self.settings)["stages"]):
            module, _, entry = row["factory"].partition(":")
            hook = getattr(importlib.import_module(module), entry + "_fields", None)
            if hook is not None:
                hook(self.physics)

    def stand(self, place):
        """The part is now this one (:class:`gpuwm.core.wind_windows.Place`)."""
        self.place = place

    def before_lsm(self, *, stream=None):
        """Nothing: :func:`of_domain` takes no stage that has to run ahead of the land surface."""

    def advance(self, dt_seconds=None, *, stream=None):
        if self.domain is not None:
            self.domain.take(self, float(dt_seconds))

    def array(self, path):
        return _path({"physics": self.physics, "state": self.state}, path)


def resolved(settings):
    from .runtime import resolve_settings
    return resolve_settings(settings)


#: What the launches read of the parent: where a part keeps it, the domain's plane, the store's name of it, and for an
#: amount of rain whose bucket is emptied (bucket_mm) its name beside the counter, else None.
Read = namedtuple("Read", "path plane carrier bucket")


class DomainHydro:
    """The hydrology of the whole domain, fed by its parts."""

    #: The fields of the store that a map of the rivers asks for by name (:func:`whole_field`).
    READ_AT_THE_END = ("fields/landmask",)

    def __init__(self, hydro, cells, reads, kept):
        import cupy as cp
        self.hydro = hydro
        self.ny, self.nx = cells
        self.reads = reads
        #: The hydrology's own name of a field it shares with the land surface -> the store's.
        self.kept = kept
        self.card = hydro.device_id
        #: What a full bucket holds, where the parent empties its buckets.
        self.bucket_mm = None
        #: The domain stepped in parts (gpuwm.core.streaming.StreamedDomain), once it exists.
        self.owner = None
        #: What the files at the end read of the domain, once its slabs are let go (:meth:`keep_for_the_end`).
        self.left = None
        self.given = {}
        self.seconds = None
        self._lock = threading.Lock()
        with cp.cuda.Device(self.card):
            self.stream = cp.cuda.Stream(non_blocking=True)
        hydro.refresh_parent = self.refresh

    # -- inside a step ---------------------------------------------------------------------------------------------

    def take(self, part, seconds):
        """The part's own columns, as the land surface has just left them. Copies are enqueued; nothing waits."""
        import cupy as cp
        from gpuwm.core.bucket_totals import whole_of
        place = part.place
        if place is None:
            raise RuntimeError("a part of the domain stepped before it was told which part it is; "
                               "its runoff cannot be given to the rivers")
        i0, i1, j0, j1 = place.own
        own = (Ellipsis, slice(j0 - place.cj0, j1 - place.cj0), slice(i0 - place.ci0, i1 - place.ci0))
        there = (Ellipsis, slice(j0, j1), slice(i0, i1))
        event, landed = None, []
        if self.hydro.reads_parent(seconds):
            stream = cp.cuda.get_current_stream()
            for path, plane, _carrier, bucket in self.reads:
                value = part.array(path)
                if bucket is not None:
                    value = whole_of(part.state, bucket, value)
                here = int(value.device.id)
                if here == self.card:
                    plane[there] = value[own]
                    continue
                # Another card: packed there, sent on that card's stream, laid into the plane on ours (step).
                packed = cp.ascontiguousarray(value[own])
                with cp.cuda.Device(self.card):
                    landing = cp.empty(packed.shape, packed.dtype)
                cp.cuda.runtime.memcpyPeerAsync(landing.data.ptr, self.card, packed.data.ptr, here,
                                                packed.nbytes, stream.ptr)
                landed.append((plane, there, landing, packed))
            event = stream.record()
        with self._lock:
            if self.given and self.seconds != seconds:
                raise RuntimeError(f"the parts of one step called the land surface for {self.seconds:g} s "
                                   f"and {seconds:g} s")
            self.seconds = seconds
            self.given[place.own] = (event, landed)

    def step(self):
        """After the last part of a step: the stages, once. Nothing on a step without a land surface call."""
        if not self.given:
            return
        given, self.given = self.given, {}
        covered = sum((i1 - i0) * (j1 - j0) for i0, i1, j0, j1 in given)
        if covered != self.ny * self.nx:
            raise RuntimeError(f"{covered} of {self.ny * self.nx} columns gave their runoff to the rivers in this step; "
                               "the rest would be missing from the catchments")
        import cupy as cp
        reads = self.hydro.reads_parent(self.seconds)
        with cp.cuda.Device(self.card), self.stream:
            for event, landed in given.values():
                if event is not None:
                    self.stream.wait_event(event)
                for plane, there, landing, _packed in landed:
                    plane[there] = landing
            meter = self.hydro.meter
            if meter is not None:
                meter.before_lsm_start()
            self.hydro.before_lsm()
            if meter is not None:
                meter.before_lsm_end()
                meter.advance_start()
            self.hydro.advance(self.seconds)
            if meter is not None:
                meter.advance_end()
            if reads:
                # The parts of the next step write into these planes, and products borrow the rivers' arrays.
                self.stream.synchronize()

    # -- the domain's store ----------------------------------------------------------------------------------------

    def refresh(self):
        """The planes as the store holds them now: what a forecast that ends between two routing times still owes."""
        import cupy as cp
        from gpuwm.core.bucket_totals import whole
        store = self.owner.complete_store("the runoff the rivers have not taken yet")
        with cp.cuda.Device(self.card), self.stream:
            for _path, plane, carrier, bucket in self.reads:
                value = self._here(store[carrier])
                if bucket is not None:
                    value = whole(value, self._here(store[_COUNTER + bucket]), self.bucket_mm)
                plane[...] = value
            self.stream.synchronize()

    def members(self, store) -> dict:
        """The hydrology's part of a checkpoint as host arrays, name for name what the whole domain writes."""
        import cupy as cp
        out = {}
        with cp.cuda.Device(self.card), self.stream:
            for key, value in self.hydro.arrays.items():
                held = store[self.kept[key]] if key in self.kept else value
                # np.ascontiguousarray would make a vector of a scalar, which a restart refuses.
                out["hydro/" + key] = np.array(cp.asnumpy(held), order="C")
        return out

    def keep_for_the_end(self):
        """Take to host memory what the files and maps at the end read of the domain, before its slabs are let go."""
        import cupy as cp
        store = self.owner.complete_store("the files of the rivers")
        self.left = {name: np.array(cp.asnumpy(store[name]))
                     for name in dict.fromkeys((*self.kept.values(), *self.READ_AT_THE_END)) if name in store}

    def _store(self, reader):
        return self.owner.complete_store(reader) if self.left is None else self.left

    def arrays(self) -> dict:
        """The hydrology's arrays on its card as the whole domain would hold them now, for the files written at the end."""
        import cupy as cp
        store = self._store("the files of the rivers")
        with cp.cuda.Device(self.card), self.stream:
            out = {key: self._here(store[self.kept[key]]) if key in self.kept else value
                   for key, value in self.hydro.arrays.items()}
            self.stream.synchronize()
        return out

    def _here(self, held):
        """A field of the store on the hydrology's card."""
        import cupy as cp
        if isinstance(held, cp.ndarray) and int(held.device.id) == self.card:
            return held
        return cp.asarray(np.ascontiguousarray(cp.asnumpy(held)))

    def metadata(self) -> dict:
        return self.hydro.checkpoint_metadata()

    def slots(self) -> dict:
        return {"hydro/" + key: (tuple(value.shape), value.dtype) for key, value in self.hydro.arrays.items()}

    def validate(self, header, restart_only):
        """Raise ``ValueError`` unless the checkpoint carries this hydrology."""
        incoming = {key[6:]: value for key, value in restart_only.items() if key.startswith("hydro/")}
        self.hydro.validate_checkpoint((header.get("driver") or {}).get("hydro"), incoming)

    def restore(self, header, incoming):
        import cupy as cp
        self.given = {}
        with cp.cuda.Device(self.card), self.stream:
            for key, target in self.hydro.arrays.items():
                if key not in self.kept:      # a parent field comes back with the store
                    target[...] = cp.asarray(incoming["hydro/" + key])
            self.stream.synchronize()
        self.hydro.restore_metadata(header["driver"]["hydro"])

    def whole(self, name):
        """One of the driver's fields over the whole domain, or None where the store has none of that name."""
        return self._store("a product of the rivers").get("fields/" + name)


class _WholeFields(dict):
    """The driver's fields as the whole domain's driver would hold them, brought to the card when a stage asks."""

    #: Named in a checkpoint and read by no launch; the store has them. One buffer stands for them all.
    UNREAD = ("smois", "sh2o")

    def __init__(self, store):
        super().__init__()
        self.store, self.blank = store, {}

    def __contains__(self, name):
        return super().__contains__(name) or "fields/" + name in self.store

    def __missing__(self, name):
        import cupy as cp
        if name in self.UNREAD:
            held = self.store["fields/" + name]
            shape = tuple(held.shape)
            if shape not in self.blank:
                self.blank[shape] = cp.zeros(shape, held.dtype)
            return self.blank[shape]
        return self.carrier("fields/" + name)

    def carrier(self, key):
        """One array of the store on the card, the same one for everybody who asks."""
        import cupy as cp
        name = key[7:] if key.startswith("fields/") else key
        if not super().__contains__(name):
            held = self.store[key]
            self[name] = held.copy() if isinstance(held, cp.ndarray) else cp.asarray(np.ascontiguousarray(held))
        return super().__getitem__(name)

    def get(self, name, default=None):
        return self[name] if name in self else default


class _NotKept(AttributeError):
    """A field of the parent that no store of a domain in parts has."""


class _Whole:
    """The driver or the state of a domain that was loaded in row slabs, as a stage looks for its fields there: what is
    given here is the domain's, a value is the slab's, and an array is the whole domain's out of the store."""

    def __init__(self, slab, store_fields, manifest, **given):
        self.__dict__.update(given, _slab=slab, _store_fields=store_fields, _manifest=manifest)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return self._whole(name, getattr(self._slab, name))

    def existing_scratch(self, slot):
        return self._whole(slot, self._slab.existing_scratch(slot))

    def _whole(self, name, value):
        import cupy as cp
        if isinstance(value, cp.ndarray):
            carrier = _carrier_of(value, self._manifest)
            if carrier is None or carrier not in self._store_fields.store:
                raise _NotKept(_NOT_KEPT.format(name))
            return self._store_fields.carrier(carrier)
        if isinstance(value, Mapping):
            return _WholeMapping(self, value)
        if value is None or callable(value) or isinstance(value, (bool, int, float, str, tuple, list, np.generic)):
            return value
        return _Whole(value, self._store_fields, self._manifest)


class _WholeMapping(Mapping):
    """A mapping of the slab's arrays, with the whole domain's in their place."""

    def __init__(self, owner, inner):
        self._owner, self._inner = owner, inner

    def __getitem__(self, name):
        return self._owner._whole(name, self._inner[name])

    def __iter__(self):
        return iter(self._inner)

    def __len__(self):
        return len(self._inner)


def _prepare_from_store(driver, part, store, cfg, state):
    """The whole domain's hydrology for a domain that was loaded in row slabs, from its store."""
    from tilestream.physics_inventory import carrier_manifest
    from .runtime import bind_parent
    fields = _WholeFields(store)
    slab = state if state is not None else SimpleNamespace(physics=driver)
    manifest = carrier_manifest(slab)
    physics = _Whole(driver, fields, manifest, fields=fields, bldt_seconds=driver.bldt_seconds,
                     noahmp_params=driver.noahmp_params, noahmp_geometry=None, hydro_parent_geometry=part.grid,
                     hydro=None, hydro_cost=None)
    state = _Whole(slab, fields, manifest, physics=physics,
                   thp=SimpleNamespace(shape=(int(cfg.nz), int(cfg.ny), int(cfg.nx))))
    import cupy as cp
    card = next(iter(driver.fields.values())).device.id
    with cp.cuda.Device(card):
        try:
            hydro = bind_parent(physics, state, cfg, part.settings, device_id=card)
        except _NotKept as error:
            raise ValueError(str(error)) from error
        cp.cuda.get_current_stream().synchronize()
    return hydro


def _refusal(hydro):
    if hydro.before_stages:
        return ("the stage " + ", ".join(repr(stage.name) for stage in hydro.before_stages)
                + " writes to the land surface ahead of its call, in every column at once")
    return None


#: The store's names of the counters of emptied buckets begin so (gpuwm.core.bucket_totals).
_COUNTER = "scratch/i_"
_NOT_KEPT = ("[hydro] reads {}, which a domain in parts does not keep from step to step. Name a field of physics.fields "
             "or state instead, or run the domain in one piece ([tiles] mode = \"off\", no [devices]).")


def reads_beyond_the_land_surface(cfg):
    """Why no list of what a step moves holds for the rivers of ``cfg``, or None.

    A list leaves out what a step does not need. The runoff is written by the land surface call the rivers follow; a stage
    that takes the rain or the weather (gpuwm.hydro.forcing) reads it also after a step that did not touch it."""
    settings = _asked_for(cfg)
    if settings is None or not any("parent_fields" in (row.get("options") or {})
                                   for row in resolved(settings).get("stages") or ()):
        return None
    return "a stage of the rivers reads rain and weather, also on a step that does not write them"


def of_domain(driver, cfg, store, *, state=None, hosts=False):
    """The hydrology of a domain about to be stepped in parts out of ``store``, or None without one.

    ``driver`` belongs to the whole domain or to the slab a store-direct domain keeps of itself; afterwards its
    ``hydro`` is the whole domain's, for the reports and products that read it there."""
    hydro = getattr(driver, "hydro", None)
    if hydro is None:
        return None
    if hosts:
        raise ValueError("[hydro] with [devices] hosts: the rivers need the runoff of every column on one card, and the "
                         "slabs of another machine cannot send theirs. Split the domain over the cards of one machine, "
                         "or set [hydro] enabled = false.")
    if isinstance(hydro, HydroPart):
        part, hydro = hydro, hydro.owner
        if hydro is None:
            hydro = _prepare_from_store(driver, part, store, cfg, state)
        driver.hydro, driver.hydro_cost = hydro, hydro.meter
    held = getattr(hydro, "_in_parts", None)
    if held is not None:
        return held
    why = _refusal(hydro)
    if why:
        raise ValueError(f"[hydro] cannot run with the domain in parts: {why}. Run the domain in one piece "
                         "([tiles] mode = \"off\", no [devices]), or leave that stage out of [hydro] stages.")
    reads, kept = {}, {}
    from tilestream.physics_inventory import carrier_manifest
    example = state if state is not None else SimpleNamespace(physics=driver)
    manifest = None
    for name, component in hydro.components.items():
        read = getattr(component, "parent_reads", ())
        buckets = getattr(component, "parent_buckets", {})
        for short, path in getattr(component, "parent_fields", {}).items():
            path = _split(path)
            if path[:2] == ("physics", "fields"):
                carrier = "fields/" + path[2]
            else:
                if manifest is None:
                    manifest = carrier_manifest(example)
                carrier = _carrier_of(_path({"physics": example.physics, "state": example}, path), manifest)
            if carrier is None or carrier not in store:
                raise ValueError(_NOT_KEPT.format(".".join(path)))
            bucket = buckets.get(short)
            if bucket is None:
                kept[f"{name}/{short}"] = carrier
            elif _COUNTER + bucket not in store:
                raise ValueError(_NOT_KEPT.format("the counter of the emptied buckets of " + ".".join(path)))
            if short in read:
                # A total beside emptied buckets is the stage's own array; every other field is one plane for all.
                reads[path if bucket is None else (name, short)] = Read(path, component.arrays[short], carrier, bucket)
        if buckets:
            component.totals_from_parts()
    # With the store on the card its arrays are the ones the launches read. A part would write this step's runoff under a
    # neighbour that still gathers the last one's, so the launches then read planes of their own.
    import cupy as cp
    own = {key: one._replace(plane=one.plane.copy()) for key, one in reads.items()
           if isinstance(store[one.carrier], cp.ndarray) and store[one.carrier].data.ptr == one.plane.data.ptr}
    if own:
        reads.update(own)
        for name, component in hydro.components.items():
            read = getattr(component, "parent_reads", ())
            if read:
                component.read_parent_from({
                    short: reads[key].plane for short in read
                    if (key := (name, short) if short in getattr(component, "parent_buckets", {})
                        else _split(component.parent_fields[short])) in reads})
    held = hydro._in_parts = DomainHydro(hydro, (int(cfg.ny), int(cfg.nx)), tuple(reads.values()), kept)
    held.bucket_mm = float(getattr(cfg, "bucket_mm", 0.0) or 0.0)
    return held


def placing(hook):
    """``hook`` (or None) as a tile hook that also tells a window of a domain with rivers where it stands."""
    from gpuwm.core.wind_windows import Place

    def placed(tile_state, tspec, itile, stream):
        if hook is not None:
            hook(tile_state, tspec, itile, stream)
        tile_state.physics.hydro.stand(Place.window(tspec))
    return placed


def bind(domain, tiles, specs=None):
    """Tell the parts whose they are, and where they stand if that never changes."""
    from gpuwm.core.wind_windows import Place
    for index, tile in enumerate(tiles):
        tile.physics.hydro.domain = domain
        if specs is not None:
            tile.physics.hydro.stand(Place.window(specs[index]))


def arrays_of(hydro):
    """The arrays of a hydrology as a forecast left them; a domain in parts has the land surface's fields in its store."""
    held = getattr(hydro, "_in_parts", None)
    return hydro.arrays if held is None else held.arrays()


def whole_field(physics, name):
    """A driver's field over the whole domain, also where the domain is stepped in parts."""
    held = getattr(getattr(physics, "hydro", None), "_in_parts", None)
    value = None if held is None else held.whole(name)
    return value if value is not None else (getattr(physics, "fields", None) or {}).get(name)


def _asked_for(cfg):
    """The hydrology's settings where the domain of ``cfg`` has it, else None."""
    from .runtime import beside_pending, current_settings, parent_grid
    settings = current_settings()
    if (beside_pending() or not settings or not settings.get("enabled")
            or int(getattr(cfg, "grid_id", 1)) != parent_grid(settings)):
        return None
    return settings


def card_bytes(cfg) -> int:
    """What the hydrology holds on the card beside the windows of ``cfg``: its own arrays and work memory, and the planes
    of the parent it reads. Zero where it is off or on another grid."""
    settings = _asked_for(cfg)
    if settings is None:
        return 0
    import json
    from . import memory
    key = (json.dumps(settings, sort_keys=True, default=str), int(cfg.nz), int(cfg.ny), int(cfg.nx), float(cfg.dt),
           float(cfg.bldt))
    if key not in _PRICED:
        settings = resolved(settings)
        plan = memory.plan(settings, context=memory.MemoryContext(
            "coupled", settings["numerics"], memory.land_interval(cfg), (int(cfg.nz), int(cfg.ny), int(cfg.nx))))
        plane = 4 * int(cfg.ny) * int(cfg.nx)
        # Seven planes of fluxes and stores at most, soil moisture and soil water in every soil layer, and for a stage that
        # reads rain and weather nine planes and what their gathering needs.
        beyond = 12 if reads_beyond_the_land_surface(cfg) else 0
        _PRICED.clear()
        _PRICED[key] = plan.inventory()["required_bytes"] + plane * (7 + beyond + 2 * int(getattr(cfg, "num_soil_layers", 0) or 9))
    return _PRICED[key]


_PRICED: dict = {}

"""A coupled ocean whose atmosphere comes up in parts: the windows of a domain in tiles, the slabs of a store or a split.

The waves and the surge stand on one grid over the whole domain and run once a step, on one card
(:class:`DomainOcean`). A part of the atmosphere has an :class:`OceanPart` where a whole domain has its coupler. For its
own columns, rim included, it takes the roughness of the sea from the wave grid with the kernels of the whole run; and it
gives the wind, pressure, temperature, moisture and friction velocity of the columns it answers for. When every part has
given, the ocean takes its step (:meth:`DomainOcean.step`), with the numbers and at the place in the step that a domain in
one piece has.

What the ocean remembers goes into a checkpoint from here (:meth:`DomainOcean.checkpoint`), under the names and in the
shapes of the whole run, and its history rows are made here, once a frame (:meth:`DomainOcean.frame_rows`).

A nest without an ocean of its own, whole or in windows, runs over the one of the domain it lies in (:class:`ParentSea`).
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
import sys
import threading
import weakref

#: The ocean of the domain whose part is being initialized, and where that part lies (None: a window, placed later).
_WITHIN = ContextVar("gpuwm_domain_ocean", default=None)

#: What a part gives each step, of the columns it answers for. The land mask goes along: sea ice and lakes can move it.
PLANES = ("u10", "v10", "psfc", "ust", "temperature", "qv", "xland")

#: How the history rows are called beside the store.
ROWS = "sea/"


@contextmanager
def within(domain, place=None):
    """Drivers made in here belong to parts of a domain with this ocean (None: a domain without one)."""
    token = _WITHIN.set((domain, place))
    try:
        yield
    finally:
        _WITHIN.reset(token)


def bound():
    """``(ocean of the domain, place)`` inside :func:`within`, else None."""
    return _WITHIN.get()


def domain_of(driver):
    """The domain's ocean behind a driver of the whole domain or of a part of it; None without one."""
    ocean = getattr(driver, "ocean", None)
    if ocean is None or isinstance(ocean, (DomainOcean, ParentSea)):
        return ocean
    if isinstance(ocean, OceanPart):
        return ocean.domain
    domain = DomainOcean(driver.fields["psfc"].shape)
    domain.take(ocean, driver.fields["xland"])
    driver.ocean = domain
    return domain


@lru_cache(maxsize=None)
def _kernels(device):
    """The exchange's kernels on the current card."""
    import cupy as cp
    from gpuwm.certify.kernel_manifest import record_module
    from .exchange import _CUDA
    module = cp.RawModule(code=_CUDA, options=())
    record_module("gpuwm.ocean.exchange:blocks", source=_CUDA, options=(), module=module)
    return module.get_function("prolong"), module.get_function("apply_roughness")


def _event(stream):
    import cupy as cp
    event = cp.cuda.Event(disable_timing=True)
    event.record(stream)
    return event


class _Surface:
    """The roughness of the sea and where its water is, on the wave grid, for parts on any card."""

    def __init__(self, card, stream):
        self.card, self.stream, self.lock = card, stream, threading.RLock()
        self.version, self.hosted = None, None
        self.elsewhere = {}
        self.host = self.wet = None     # both page-locked, for parts on other cards

    def put(self, version, roughness, water, ready):
        self.version, self.roughness, self.water, self.ready = version, roughness, water, ready

    def get(self):
        """``(roughness, water)`` on the asking card, behind the asking stream."""
        import cupy as cp
        here, stream = cp.cuda.Device().id, cp.cuda.get_current_stream()
        with self.lock:
            if here == self.card:
                held = (self.roughness, self.water, self.ready)
            else:
                held = self.elsewhere.get(here)
                if held is None or held[3] != self.version:
                    if self.hosted != self.version:
                        with cp.cuda.Device(self.card), self.stream:
                            # Parts on other cards were through with the last one before the ocean stepped.
                            self.stream.wait_event(self.ready)
                            self.host = _pinned(self.roughness, self.host)
                            if self.wet is None:
                                self.wet = _pinned(self.water)
                        self.hosted = self.version
                    water = cp.asarray(self.wet) if held is None else held[1]
                    held = (cp.asarray(self.host), water, _event(stream), self.version)
                    self.elsewhere[here] = held
        stream.wait_event(held[2])
        return held[:2]


class DomainOcean:
    """The one ocean of a domain in parts. Everything the coupler says about itself is asked through here."""

    #: The atmosphere's carriers hold nothing of the ocean: :meth:`checkpoint` gives it whole.
    checkpoint_target = None
    #: A checkpoint of the domain carries this ocean.
    carried = True

    #: For a domain with a digital filter: what makes an ocean once more out of the domain's store (:func:`begun_again`).
    remake = None

    def of_the_whole_domain(self):
        """What the host view of a domain in windows gives out for it (gpuwm.core.streamed_state)."""
        return self

    def __init__(self, shape):
        import cupy as cp
        self.coupler = None
        self.shape = tuple(int(n) for n in shape)
        self.card = cp.cuda.Device().id
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.lock = threading.RLock()
        #: Steps the ocean has seen in this process; what was worked out in another one is not for this one.
        self.generation = 0
        self.surface = _Surface(self.card, self.stream)
        self.free = None
        self.gifts, self.clock, self.packets = {}, None, {}
        self.rows = {}

    def take(self, coupler, xland):
        """The coupler this domain's parts share. ``xland``: the domain's land mask as it stands."""
        import cupy as cp
        exchange = coupler.exchange
        if exchange is None or exchange.shape != self.shape:
            raise ValueError("the coupled ocean was not made for this atmosphere domain")
        outputs = None if coupler.waves is None else coupler.waves.outputs
        if coupler.roughness_feedback and outputs is not None and not (
                hasattr(outputs, "z0") and hasattr(outputs, "dspr")):
            raise ValueError("wave roughness over a domain in parts needs the wave solver's z0 and dspr")
        with cp.cuda.Device(self.card):
            self.planes = {name: cp.zeros(self.shape, cp.float32) for name in PLANES}
            self.planes["xland"][...] = cp.asarray(xland, dtype=cp.float32)
            # The coupler looked at the land mask of the state it was made with, which a run in parts does not step.
            exchange.geometry = (*exchange.geometry[:3], self.planes["xland"])
            coupler.taken = self._taken
            self.coupler = coupler
            cp.cuda.runtime.deviceSynchronize()

    def __getattr__(self, name):
        if name.startswith("__") or name in ("coupler", "planes"):
            raise AttributeError(name)
        if self.coupler is None:
            raise AttributeError(f"the ocean of this domain is not made yet: {name}")
        return getattr(self.coupler, name)

    @contextmanager
    def on_card(self):
        import cupy as cp
        with cp.cuda.Device(self.card), self.stream:
            yield self.stream

    @property
    def feedback(self):
        return feeds(self)

    # -- inside a step --------------------------------------------------------------------------------------------------

    def coarse(self):
        """``(roughness, water)`` of the wave grid on the asking card and stream, as this step's surface layer sees them.

        Worked out at the first call of a step's surface layer, whichever part makes it, from the waves and the winds
        the last step left. A step without a surface layer leaves the roughness alone, as the whole run does."""
        with self.lock:
            if self.surface.version != self.generation:
                with self.on_card() as own:
                    cost = None if self.coupler.cost is None else self.coupler.cost.stages["roughness_feedback"]
                    if cost is not None:
                        cost.begin()
                    self.coupler.coarse_roughness()
                    if cost is not None:
                        cost.end()
                    self.surface.put(self.generation, self.coupler.z0, self.coupler.bathymetry.wet, _event(own))
            return self.surface.get()

    def placement(self):
        return ()

    def wave_cells(self, place):
        """The wave cells over each row and each column of a part."""
        import numpy as np
        (ny, nx), factor = self.shape, self.coupler.exchange.factor
        return ((np.arange(place.cj0, place.cj0 + place.cny) % ny) // factor,
                (np.arange(place.ci0, place.ci0 + place.cnx) % nx) // factor)

    def give(self, place, planes, roughness, now, dt):
        """The columns ``place`` answers for, of the step from ``now``. ``planes`` lie on the part's whole window."""
        import cupy as cp
        i0, i1, j0, j1 = place.own
        own = (slice(j0 - place.cj0, j1 - place.cj0), slice(i0 - place.ci0, i1 - place.ci0))
        there = (slice(j0, j1), slice(i0, i1))
        stream = cp.cuda.get_current_stream()
        given = [planes[name] for name in PLANES] + ([] if roughness is None else [roughness])
        if cp.cuda.Device().id == self.card:
            if self.free is not None:
                stream.wait_event(self.free)
            wanted = [self.planes[name] for name in PLANES] + [self.coupler.exchange.roughness]
            for target, value in zip(wanted, given):
                target[there] = value[own]
            gift = (there, len(given), None, _event(stream), None)
        else:
            if self.free is not None:
                self.free.synchronize()     # the ocean has read what this part sent for the last step
            packet = cp.stack([value[own] for value in given])
            host = self.packets.get(place.key)
            if host is None or host.shape[0] < len(given):
                host = self.packets[place.key] = _empty((len(PLANES) + 1, *packet.shape[1:]))
            packet.get(stream=stream, out=host[:len(given)], blocking=False)
            gift = (there, len(given), host, _event(stream), packet)
        with self.lock:
            clock = (float(now), float(dt))
            if self.gifts and clock != self.clock:
                raise RuntimeError(f"the parts of one step gave the ocean two clocks: {self.clock} and {clock}")
            self.clock = clock
            self.gifts[place.own] = gift

    def step(self):
        """Every part of the domain has given: the ocean's own step, on its own stream behind them."""
        import cupy as cp
        gifts, self.gifts = self.gifts, {}
        cells = sum((j1 - j0) * (i1 - i0) for i0, i1, j0, j1 in gifts)
        if cells != self.shape[0] * self.shape[1]:
            raise RuntimeError(f"the ocean was given {cells} of the domain's {self.shape[0] * self.shape[1]} columns this step")
        planes = self.planes
        with self.on_card() as stream:
            for there, count, host, event, _packet in gifts.values():
                if host is None:
                    stream.wait_event(event)
                    continue
                event.synchronize()
                sent = cp.asarray(host[:count])
                for k, name in enumerate(PLANES):
                    planes[name][there] = sent[k]
                if count > len(PLANES):
                    self.coupler.exchange.roughness[there] = sent[-1]
            self.coupler.atmosphere_step(
                {name: planes[name] for name in ("u10", "v10", "ust")},
                {"p_interface": planes["psfc"][None], "temperature": planes["temperature"][None], "qv": planes["qv"][None]},
                *self.clock)
        self.generation += 1

    def _taken(self):
        """The coupler has read the planes; the next step's parts may write them while the waves still run."""
        self.free = _event(self.stream)

    # -- between steps -------------------------------------------------------------------------------------------------

    def history_fields(self):
        """The rows by name, for planning a frame. Their values are :meth:`frame_rows`'s."""
        return {name: self.planes["qv"] for name in self.coupler.history_planes()}

    def part_rows(self, part):
        return {name: part.roughness for name in self.coupler.history_planes()}

    def frame_rows(self, xland=None):
        """The history rows as the whole run writes them, as host arrays that keep their place: ``{"sea/<row>": plane}``.

        ``xland``: the domain's land mask as it stands at the frame."""
        import cupy as cp
        import numpy as np
        coupler = self.coupler
        with self.lock, self.on_card() as stream:
            coupler.history_collect()
            if xland is not None:
                self.planes["xland"][...] = cp.asarray(xland, dtype=cp.float32)
            # Between two steps nobody reads the planes the parts gave; one of them takes each row in turn.
            fine = self.planes["qv"]
            for name, (key, array) in coupler.history_planes().items():
                coupler.exchange.history_field(key, array, coupler.bathymetry.wet, target=fine)
                held = self.rows.get(ROWS + name)
                if held is None:
                    held = self.rows[ROWS + name] = np.empty(self.shape, np.float32)
                fine.get(stream=stream, out=held)
        return self.rows

    def checkpoint(self):
        """``(metadata, {name: host array})`` as the whole run's checkpoint holds them, copied now."""
        import cupy as cp
        from .checkpoint import snapshot
        with self.lock, self.on_card() as stream:
            saved = snapshot(self.coupler)
            return saved["metadata"], {key: cp.asnumpy(value, stream=stream) for key, value in saved["arrays"].items()}

    def restore(self, metadata, arrays, xland=None):
        """A checkpoint's ocean, of a run in parts or in one piece."""
        import cupy as cp
        from .checkpoint import restore
        with self.lock, self.on_card() as stream:
            restore(self.coupler, metadata, arrays, cp.asarray)
            if xland is not None:
                self.planes["xland"][...] = cp.asarray(xland, dtype=cp.float32)
            stream.synchronize()
            self.gifts = {}
            self.generation += 1


def _empty(shape):
    import numpy as np
    from tilestream.gather import pinned_empty
    return pinned_empty(shape, np.float32)


def _pinned(array, out=None):
    """A page-locked copy of a plane, finished."""
    import cupy as cp
    out = _empty(array.shape) if out is None else out
    array.get(stream=cp.cuda.get_current_stream(), out=out)
    return out


def feeds(ocean):
    """Whether the waves of an ocean give the surface layer above them its roughness."""
    coupler = getattr(ocean, "coupler", ocean)
    return coupler.waves is not None and coupler.roughness_feedback


@lru_cache(maxsize=None)
def _say(line):
    print(line, file=sys.stderr, flush=True)


def ocean_under(state):
    """The ocean a domain's state runs over: its own, whole or in parts, a :class:`ParentSea`, or None."""
    run = getattr(getattr(state, "_streamed_domain", None), "_run", None)
    ocean = getattr(run, "ocean", None)
    if ocean is None:
        ocean = getattr(getattr(state, "physics", None), "ocean", None)
    return ocean.domain if isinstance(ocean, OceanPart) else ocean


class ParentSea:
    """The sea under a nest that has no ocean of its own: the waves and the water of the domain it lies in.

    Nothing of it belongs to the nest. The domain above moves its ocean with its own wind; the nest reads it: its surface
    layer takes the roughness of the waves, and its history shows them. The roughness is taken when the nest gets its
    sides (:meth:`refresh`), once a step of the parent. Which wave cell lies over a column follows from where the nest
    lies at the time, so after a move it reads the sea of its new place and nothing has to be carried."""

    checkpoint_target = None
    carried = False

    def __init__(self, cfg, shape):
        self.grid_id = int(getattr(cfg, "grid_id", 0) or 0)
        self.asked = str(getattr(cfg, "ocean_config", "") or "")
        self.shape = tuple(int(n) for n in shape)
        self.lock = threading.RLock()
        self.version, self.surface, self.planes = 0, None, None
        self.rows, self.shown, self.reading = {}, {}, {}
        self._node, self.said = None, False

    # -- where it is -----------------------------------------------------------------------------------------------------

    def join(self, node, *, needed=False):
        """The nest's place in the tree. ``needed``: it is about to step, so the domains above it are complete."""
        self._node = weakref.ref(node)
        ocean, above = self._above()
        if ocean is None:
            if needed:
                raise ValueError(
                    f"d{self.grid_id:02d} asks for a coupled ocean ({self.asked or 'waves'}), its own is not prepared for "
                    "this nest's grid, and no domain around it has one. Prepare the sea for this nest's grid (gpuwm ocean "
                    "prepare), or set ocean_config on the domain around it, whose sea the nest then runs over.")
            return
        around, outer = set(), node.parent
        while outer is not None:
            around.add(str(getattr(outer.cfg.run, "ocean_config", "") or ""))
            outer = outer.parent
        if self.asked and self.asked not in around:     # from its own table, not the one of [shared]
            raise ValueError(
                f"d{self.grid_id:02d} names an ocean of its own, ocean_config = {self.asked}, which is prepared for another "
                "grid than this nest's. Prepare it for this nest (gpuwm ocean prepare), or take ocean_config out of the "
                f"nest's table: it then runs over the sea of d{int(above.cfg.grid_id):02d}.")
        if not self.said:       # once a run: a nest that moves gets a new reader each time
            self.said = True
            took = ("takes the roughness of its waves and shows its rows" if feeds(ocean) else
                    "shows its rows; its waves do not change the roughness (roughness_feedback is off)")
            _say(f"note: ocean: d{self.grid_id:02d} runs over the sea of d{int(above.cfg.grid_id):02d}, whose wind moves "
                 f"it: the nest {took}. A fixed nest gets an ocean of its own from an ocean_config prepared for its grid "
                 "in its own [[domain]] table.")

    def _above(self):
        """``(ocean, node)`` of the next domain around this one that has an ocean of its own, or ``(None, None)``."""
        node = None if self._node is None else self._node()
        node = None if node is None else node.parent
        while node is not None:
            ocean = ocean_under(node.state)
            if ocean is not None and not isinstance(ocean, ParentSea):
                return ocean, node
            node = node.parent
        return None, None

    def placement(self):
        """``(first column, first row, ratio)`` of the nest and of every nest between it and the domain with the ocean."""
        node, (_ocean, above), steps = self._node(), self._above(), []
        while node is not above:
            steps.append((int(node.cfg.i_parent_start), int(node.cfg.j_parent_start), int(node.cfg.parent_grid_ratio)))
            node = node.parent
        return tuple(steps)

    def wave_cells(self, place):
        """The wave cells over each row and each column of a part."""
        import numpy as np
        ocean, _node = self._above()
        rows = np.arange(place.cj0, place.cj0 + place.cny) % self.shape[0]
        columns = np.arange(place.ci0, place.ci0 + place.cnx) % self.shape[1]
        for i_start, j_start, ratio in self.placement():
            rows, columns = j_start - 1 + rows // ratio, i_start - 1 + columns // ratio
        factor = ocean.exchange.factor
        return rows // factor, columns // factor

    @contextmanager
    def _theirs(self, ocean):
        """On the card and behind the work of the ocean above."""
        import cupy as cp
        if isinstance(ocean, DomainOcean):
            with ocean.lock, ocean.on_card() as stream:
                yield stream
            return
        card = ocean.z0.device.id
        with cp.cuda.Device(card):
            yield cp.cuda.get_current_stream()

    # -- inside a step --------------------------------------------------------------------------------------------------

    @property
    def feedback(self):
        ocean, _node = self._above()
        return ocean is not None and feeds(ocean)

    def refresh(self):
        """The roughness of the waves as the parent's step left them, for the nest's steps until the parent's next."""
        ocean, _node = self._above()
        if not feeds(ocean):
            return
        import cupy as cp
        coupler = getattr(ocean, "coupler", ocean)
        with self._theirs(ocean) as stream:
            # The parts of the nest are through with the last one before it is written over.
            reading, self.reading = self.reading, {}
            for (card, _key), event in reading.items():
                if card == cp.cuda.Device().id:
                    stream.wait_event(event)
                else:
                    event.synchronize()
            if self.planes is None:
                self.planes = cp.empty_like(coupler.alpha), cp.empty_like(coupler.z0)
                self.surface = _Surface(cp.cuda.Device().id, cp.cuda.Stream(non_blocking=True))
            # Beside the ocean's own, which its checkpoint holds as its own surface layer left them.
            coupler.coarse_roughness(*self.planes)
            self.version += 1
            self.surface.put(self.version, self.planes[1], coupler.bathymetry.wet, _event(stream))

    def coarse(self):
        if self.surface is None:
            raise RuntimeError(f"d{self.grid_id:02d} steps before its parent gave it the sea")
        return self.surface.get()

    def give(self, place, *_):
        """The nest's wind stays with the nest; its part has read the roughness of this step."""
        import cupy as cp
        with self.lock:
            self.reading[cp.cuda.Device().id, place.key] = _event(cp.cuda.get_current_stream())
            if self._node is None and not self.said:
                self.said = True
                _say(f"warning: ocean: d{self.grid_id:02d} runs without its parent and has no ocean prepared for its own "
                     f"grid: {self.asked or 'waves'} does nothing in this run. Prepare the sea for this grid (gpuwm ocean "
                     "prepare) and name it in ocean_config.")

    def step(self):
        """The domain above has stepped its ocean."""

    # -- between steps -------------------------------------------------------------------------------------------------

    def _frame(self, xland):
        """``(row, its plane on the nest's grid)`` of the sea as it stands, on the card of the ocean above."""
        import cupy as cp
        import numpy as np
        from gpuwm.core.wind_windows import Place
        ocean, _node = self._above()
        coupler = getattr(ocean, "coupler", ocean)
        ny, nx = self.shape
        prolong, _apply = _kernels(cp.cuda.Device().id)
        if isinstance(xland, cp.ndarray) and xland.device.id != cp.cuda.Device().id:
            xland = cp.asnumpy(xland)
        land, ice = cp.ascontiguousarray(cp.asarray(xland, dtype=cp.float32)), cp.zeros(self.shape, cp.float32)
        rows, columns = (cp.asarray(cells) for cells in self.wave_cells(Place.rows(0, ny, nx)))
        over = lambda plane: cp.take(cp.take(plane, rows, axis=0), columns, axis=1)
        water = over(coupler.bathymetry.wet)
        for name, (key, plane) in coupler.history_planes().items():
            fine = cp.empty(self.shape, cp.float32)
            prolong(((ny * nx + 255) // 256,), (256,), (
                over(plane), water, land, ice, fine, np.int32(nx), np.int32(ny), np.int32(nx), np.int32(1),
                np.int32(key not in ("elevation", "wet"))))
            yield name, fine

    def frame_rows(self, xland=None):
        """The history rows of a nest in parts, as host arrays that keep their place: ``{"sea/<row>": plane}``."""
        import numpy as np
        ocean, _node = self._above()
        if ocean is None:
            return self.rows
        with self.lock, self._theirs(ocean) as stream:
            for name, fine in self._frame(xland):
                held = self.rows.get(ROWS + name)
                if held is None:
                    held = self.rows[ROWS + name] = np.empty(self.shape, np.float32)
                fine.get(stream=stream, out=held)
        return self.rows

    def part_rows(self, part):
        import cupy as cp
        ocean, _node = self._above()
        if ocean is None:
            return {}
        if part.shape != self.shape:    # a window or a slab, asked for planning a frame
            return {name: part.roughness for name in getattr(ocean, "coupler", ocean).history_planes()}
        here = cp.cuda.Device().id
        with self.lock:
            with self._theirs(ocean) as stream:
                card, made = cp.cuda.Device().id, dict(self._frame(part.fields["xland"]))
                stream.synchronize()    # the ocean above may step before these are read
            # Each row keeps its place, as those of an ocean of the domain's own do.
            for name, fine in made.items():
                if name not in self.shown:
                    self.shown[name] = cp.empty(self.shape, cp.float32)
                self.shown[name][...] = fine if card == here else cp.asarray(cp.asnumpy(fine))
        return dict(self.shown)

    def checkpoint(self):
        """The domain above keeps its ocean in its own checkpoint."""


class OceanPart:
    """The ocean as one part of the domain sees it; stands where the coupler stands on a driver.

    A nest over the sea of its parent has one too where it runs whole."""

    checkpoint_target = None

    def __init__(self, domain, fields, place=None):
        import cupy as cp
        self.domain, self.fields = domain, fields
        self.shape = tuple(fields["psfc"].shape)
        self.roughness = cp.zeros(self.shape, cp.float32)
        self.zero = cp.zeros(self.shape, cp.float32)
        self.place, self.places, self.made = None, {}, False
        if place is not None:
            self.stand(place)

    def __getattr__(self, name):
        if name.startswith("__") or name == "domain":
            raise AttributeError(name)
        return getattr(self.domain, name)

    def of_the_whole_domain(self):
        """What the host view of a domain in windows gives out for it (gpuwm.core.streamed_state)."""
        return self.domain

    def stand(self, place):
        """The part is now this one."""
        if (place.cny, place.cnx) != self.shape:
            raise ValueError(f"a part of {self.shape} columns cannot stand at {place.key}")
        self.place = place

    def _where(self):
        """The wave cells over each row and column of the part."""
        import cupy as cp
        key = (self.domain.placement(), self.place.key)
        held = self.places.get(key)
        if held is None:
            if any(known[0] != key[0] for known in self.places):
                self.places.clear()     # the nest has moved
            held = self.places[key] = tuple(cp.asarray(cells) for cells in self.domain.wave_cells(self.place))
        return held

    @property
    def feedback_z0(self):
        return self.roughness if self.domain.feedback else None

    @property
    def z0(self):
        return self.roughness

    def surface_roughness(self, znt, ustar, *, ice=None):
        import cupy as cp
        import numpy as np
        if not self.domain.feedback:
            return
        rows, columns = self._where()
        over = [cp.take(cp.take(plane, rows, axis=0), columns, axis=1) for plane in self.domain.coarse()]
        prolong, apply = _kernels(cp.cuda.Device().id)
        land, ice = self.fields["xland"], self.zero if ice is None else ice
        ny, nx = self.shape
        blocks = ((ny * nx + 255) // 256,)
        # The wave cell over each column is laid out already, so one cell stands over one column here.
        prolong(blocks, (256,), (*over, land, ice, self.roughness, np.int32(nx), np.int32(ny), np.int32(nx),
                                 np.int32(1), np.int32(1)))
        apply(blocks, (256,), (self.roughness, land, ice, znt, np.int32(ny * nx)))
        self.made = True

    def atmosphere_step(self, fields, atmosphere, time_seconds, dt):
        self.domain.give(
            self.place, dict(u10=fields["u10"], v10=fields["v10"], psfc=atmosphere["p_interface"][0], ust=fields["ust"],
                             temperature=atmosphere["temperature"][0], qv=atmosphere["qv"][0], xland=fields["xland"]),
            self.roughness if self.made else None, time_seconds, dt)
        self.made = False

    def history_fields(self):
        """The rows by name; of a window or a slab only for planning a frame, whose values the domain makes."""
        return self.domain.part_rows(self)


def card_bytes(cfg):
    """Card memory of the domain's ocean beside its windows, not less than it holds: every wave cell counted as water."""
    from .settings import couples, resolve
    if not couples(cfg):
        return 0
    from .door import has_own_ocean
    if not has_own_ocean(cfg, (int(cfg.ny), int(cfg.nx))):
        # The nest reads its parent's sea: two small planes there, and each history row as a frame is made.
        return 4 * 8 * int(cfg.ny) * int(cfg.nx)
    enabled, chosen = resolve(cfg)
    if enabled:
        solvers, factor, nf, nd, batch = ("waves",), chosen["coarsening"], chosen["nf"], chosen["nd"], 1024
    else:
        from .door import read_config
        from .waves.model import SpectralGrid
        config = read_config(cfg.ocean_config)
        waves = config.get("options", {}).get("waves", {})
        spectral = SpectralGrid(**waves.get("spectral", {}))
        solvers, factor = config["solvers"], int(config.get("coarsening", 1))
        nf, nd, batch = spectral.frequencies, spectral.directions, int(waves.get("source_batch_cells", 1024))
    ny, nx = int(cfg.ny), int(cfg.nx)
    wy, wx = (ny + factor - 1) // factor, (nx + factor - 1) // factor
    bins, cells = nf * nd, wy * wx
    # On the atmosphere's grid: the joined planes, the exchange's own and one history row at a time.
    words = (len(PLANES) + 9) * ny * nx
    if "waves" in solvers:
        # The spectrum, three work copies and the budget; two slopes and up to four faces of six frequencies; the rest
        # per cell; three spectra for each cell of the open edge; one batch of the sources' work.
        words += cells * (5 * bins + 36 * nd + 6 * nf + 160) + 6 * (wy + wx) * bins
        words += min(cells, batch) * (6 * bins + 30 * nd + (7 * bins if bins > 1600 else 0))
    if "surge" in solvers:
        words += cells * (3 * 4 + 2 * 10 + 24)
    return 4 * (words + 40 * cells)


def awaited(cfg, where=None):
    """The ocean of a domain that is about to come up in row slabs, to be made from its store; None without one.

    ``where``: gives the latitudes and longitudes of the domain's columns."""
    from .door import has_own_ocean
    from .settings import couples
    if not couples(cfg):
        return None
    shape = int(cfg.ny), int(cfg.nx)
    return DomainOcean(shape) if has_own_ocean(cfg, shape, where) else ParentSea(cfg, shape)


def parent_sea(cfg):
    """The reader of its parent's sea for a nest that moves, None without an ocean. It never has one of its own."""
    from .settings import couples
    return ParentSea(cfg, (int(cfg.ny), int(cfg.nx))) if couples(cfg) else None


def begun_again(domain):
    """The ocean of a domain whose physics starts again behind a pass of the digital filter.

    It is to be made from the store by ``domain.remake`` once every row slab stands there. The sea a nest reads is its
    parent's, and stays."""
    return DomainOcean(domain.shape) if isinstance(domain, DomainOcean) else domain


def made_from_store(domain, cfg, grid, store, geography, *, latitude, longitude, start_time):
    """The ocean of a domain that came up in row slabs, made once its fields stand in the store."""
    if isinstance(domain, ParentSea):
        return
    if getattr(cfg, "dfi_opt", 0):
        domain.remake = lambda fresh: made_from_store(fresh, cfg, grid, store, geography, latitude=latitude,
                                                      longitude=longitude, start_time=start_time)
    from types import SimpleNamespace
    import cupy as cp
    from .door import attach_atmosphere
    fields = {name: cp.asarray(store["fields/" + name]) for name in ("psfc", "xland", "xice")
              if "fields/" + name in store}
    driver = SimpleNamespace(fields=fields, hydro_parent_geometry=grid)
    state = SimpleNamespace(**{name: cp.asarray(geography["setup/" + name]) for name in ("msft", "ht")
                               if "setup/" + name in geography})
    attach_atmosphere(driver, cfg, latitude=latitude, longitude=longitude, state=state, start_time=start_time)
    domain.take(driver.ocean, fields["xland"])

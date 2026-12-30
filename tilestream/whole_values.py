"""Values a scheme takes over the whole domain, for a domain that runs in windows.

A few settings ask a question no window can answer: the strongest updraft of the domain, the cloud a hundred
kilometres toward the sun, the mean depth of the boundary layer, the point that left for the next window. Each is an
*owner* here, bound around every window's step, and the driver gives it three places in a sweep:

    begin(sweep)            before the first window is brought up for the step: what a step needs before it can start.
                            ``sweep.rehearse(owner)`` brings every window up and steps it only as far as the owner
                            wants (it raises :class:`Rehearsed`); nothing goes back to the store.
    window(itile, spec, tile)   a context around the window's step.
    finish(sweep)           after the last window; the device is quiet. What a step leaves for the end.

Sums, maxima and counts are put together in the order of the plan's windows, so an answer does not depend on which
window ran beside which. A run without such a setting has no owners and passes none of this.

Where several cards sweep the windows of one domain (:mod:`tilestream.cards`), each has its own owners over its own
windows (:class:`OverCards`). What a step needs before it starts the cards exchange in ``begin``
(:mod:`tilestream.meeting`); what it leaves for the end the first card's owner puts together out of all of them.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager, nullcontext

import numpy as np


class Rehearsed(BaseException):
    """An owner has what it wanted of this window; the rest of the step is not taken.

    Not an ``Exception``: a scheme's own ``except Exception`` must not take it for a failure."""


def wanted(cfg) -> tuple:
    """The settings of ``cfg`` that need an owner, by name."""
    names = []
    if int(getattr(cfg, "lightning_option", 0) or 0) in (1, 2):
        names.append("lightning")
    if int(getattr(cfg, "cloud_shadow_3d", 0) or 0) == 1:
        names.append("cloud_shadow")
    if _wind_farm(cfg):
        names.append("wind_farm")
    from gpuwm.core.trajectory_contract import follows_points
    if follows_points(cfg):
        names.append("points")
    if _ocean(cfg):
        names.append("ocean")
    from tilestream import closure_sums
    if closure_sums.wanted(cfg):
        names.append("closure")
    if int(getattr(cfg, "obs_nudge_opt", 0) or 0):
        # The last: its first pass runs through the places of the others.
        names.append("observations")
    return tuple(names)


#: Whose parts may stand on several cards; the others put their value together on one.
OVER_CARDS = frozenset({"ocean", "closure", "lightning", "cloud_shadow", "wind_farm", "points"})


def settings(cfg) -> tuple:
    """The same, as the configuration writes them."""
    written = {"lightning": "lightning_option", "cloud_shadow": "cloud_shadow_3d", "wind_farm": "wind_farm_scheme",
               "points": "traj_opt", "ocean": "ocean_config" if getattr(cfg, "ocean_config", "") else "waves",
               "closure": "bl_pbl_physics", "observations": "obs_nudge_opt"}
    return tuple(f"{written[name]} = {getattr(cfg, written[name])}" for name in wanted(cfg))


def _ocean(cfg) -> bool:
    from gpuwm.ocean.settings import couples
    return couples(cfg)


def _wind_farm(cfg) -> bool:
    scheme = getattr(cfg, "wind_farm_scheme", "off")
    if scheme == "auto":
        from gpuwm.wind_table import automatic_farm_stays_off
        return automatic_farm_stays_off(cfg) is None
    return scheme != "off"


def without_lists(cfg):
    """Why no list of what each step moves is made for ``cfg`` (:mod:`tilestream.step_record`), or None."""
    if "ocean" in wanted(cfg):
        return "the coupled ocean reads the wind and the land mask of every step"
    if "observations" in wanted(cfg):
        return "the reports of obs_nudge_opt = 1 lie at cells of the domain, which a small one has not"
    # Such a run never asks for its list (nudging_windows.leased); recording one cost it 100 to 250 s for nothing.
    if any(int(getattr(cfg, name, 0) or 0) for name in ("spp_conv", "spp_pbl", "spp_lsm")):
        return "a step with the random patterns of spp_conv, spp_pbl or spp_lsm moves every field"
    from gpuwm.hydro.windows import reads_beyond_the_land_surface
    return reads_beyond_the_land_surface(cfg)


def card_bytes(cfg, nwindows=64, window_cells=None) -> int:
    """What the owners of ``cfg`` and its hydrology hold on the card beside the windows. ``nwindows``: a plan does not
    know them yet, and a window's share is kilobytes. The closure's solve needs the size of a window; without it the
    caller adds it (:func:`tilestream.closure_sums.work_bytes`)."""
    from gpuwm.hydro.windows import card_bytes as rivers
    total = rivers(cfg)
    from tilestream.chem_windows import inventory_card_bytes
    total += inventory_card_bytes(cfg)
    if "closure" in wanted(cfg) and window_cells is not None:
        from tilestream.closure_sums import work_bytes
        total += work_bytes((int(cfg.nz), int(cfg.ny), int(cfg.nx)), window_cells)
    if "lightning" in wanted(cfg):
        from gpuwm.core.lightning import WindowFlashes
        total += WindowFlashes.card_bytes(cfg, nwindows)
    if "cloud_shadow" in wanted(cfg):
        from gpuwm.core.cloud_shadow3d import domain_gather_bytes
        total += domain_gather_bytes(cfg.nz, cfg.ny, cfg.nx)
    if "wind_farm" in wanted(cfg):
        # The windows' own columns of the farm; its tables are small beside them.
        total += 4 * int(cfg.ny) * int(cfg.nx)
    if "points" in wanted(cfg):
        from gpuwm.core.trajectory import PointWindows
        total += PointWindows.card_bytes(cfg, nwindows)
    if "ocean" in wanted(cfg):
        from gpuwm.ocean.windows import card_bytes as ocean_bytes
        total += ocean_bytes(cfg)
    return total


def for_run(run, cfg, specs, *, whole_plan=True):
    """The owners of one tiled run, or None."""
    names = wanted(cfg)
    if not names:
        return None
    alone = [name for name in names if name not in OVER_CARDS]
    if not whole_plan and alone:
        from tilestream.driver import TiledRunError
        raise TiledRunError(f"{', '.join(alone)}: its value over the whole domain is put together on one card; "
                            "stream this domain on one card")
    # A card that sweeps a share of the windows learns of the domain's farm from its own (WindFarms.over_cards).
    made = [WindFarms(cfg, specs, None) if name == "wind_farm" and not whole_plan else _MAKERS[name](cfg, specs, run)
            for name in names]
    made = [owner for owner in made if owner is not None]
    for number, owner in enumerate(made):
        owner.before = tuple(made[:number])
    return Owners(made)


@contextmanager
def untouched(tile):
    """What a step rebinds on a window's state and driver (its held rates, its flags) is bound again as it was."""
    held = [(owner, dict(vars(owner))) for owner in (tile, getattr(tile, "physics", None)) if owner is not None]
    try:
        yield
    finally:
        for owner, before in held:
            now = vars(owner)
            for name, value in before.items():
                if now.get(name, now) is not value:
                    now[name] = value


class Sweep:
    """What the driver lends an owner for one step."""

    def __init__(self, store, clock, tile=None, tile_cfg=None, rehearse=None, queue=None, copies=None):
        self.store, self.clock, self.rehearse = store, clock, rehearse
        self.tile, self.tile_cfg = tile, tile_cfg
        self.queue, self.copies = queue, copies

    def _clock_on_the_tile(self):
        """The domain's clock on ``tile``, in that buffer's queue and behind the copies that still read it: CAM
        radiation writes the clock on the card too (the driver's sweep has the same order)."""
        from tilestream import physics_inventory
        with nullcontext() if self.queue is None else self.queue:
            if self.copies is not None:
                self.queue.wait_event(self.copies.record())
            physics_inventory.set_carrier_scalars(self.tile, self.clock)

    def radiation_due(self) -> bool:
        """Whether this step calls radiation, asked of a window's driver under the domain's clock."""
        from gpuwm.core.domain_step import domain_itimestep
        self._clock_on_the_tile()
        driver = self.tile.physics
        eclipse = getattr(driver, "eclipse", None)
        return ((eclipse is not None and not eclipse.ready())
                or driver.radiation_is_due(self.tile_cfg, domain_itimestep(self.tile, self.tile_cfg.dt)))

    def boundary_layer_seconds(self) -> float:
        """The interval of this step's call of the boundary layer; 0 on a step without one."""
        from gpuwm.core.domain_step import domain_itimestep
        from gpuwm.core.multirate import pbl_step_ahead
        from gpuwm.core.physics import _surface_pbl_step_due
        self._clock_on_the_tile()
        ahead = pbl_step_ahead(self.tile.physics, float(self.tile_cfg.dt))
        if ahead is not None:
            return ahead
        return float(self.tile.physics.bldt_seconds) * _surface_pbl_step_due(domain_itimestep(self.tile, self.tile_cfg.dt), self.tile.physics.stepbl,
                                     float(self.tile_cfg.bldt), getattr(self.tile.physics, "surface_pbl_due_override", None))

    def read(self, name):
        import cupy as cp
        return cp.asarray(self.store[name])

    def write(self, name, value):
        import cupy as cp
        held = self.store[name]
        if isinstance(held, cp.ndarray):
            held[...] = value
        else:
            np.copyto(held, cp.asnumpy(value))


class Owners:
    def __init__(self, owners):
        self.owners = tuple(owners)
        #: History rows the store does not carry, by "wind/<row>"; :meth:`settle` keeps them up to date.
        self.rows = {}
        #: One of several cards' owners: :class:`OverCards` settles them together.
        self.shared = False

    def settle(self, store):
        """The device is quiet and somebody outside reads the store: what is kept beside it goes in."""
        if self.shared:
            return
        for owner in self.owners:
            owner.settle(store, self.rows)

    def store_written(self):
        """Somebody outside may have written to the store (a checkpoint that is read back)."""
        for owner in self.owners:
            owner.store_written()

    def meet(self, domain, card):
        """Several cards stream this domain; what the closure takes from it they put together."""
        for owner in self.owners:
            if isinstance(owner, Closure):
                owner.domain, owner.card = domain, card

    def begin(self, sweep):
        for owner in self.owners:
            owner.begin(sweep)

    @contextmanager
    def window(self, itile, spec, tile):
        opened = []
        try:
            for owner in self.owners:
                bound = owner.window(itile, spec, tile)
                bound.__enter__()
                opened.append(bound)
            yield
        finally:
            for bound in reversed(opened):
                bound.__exit__(None, None, None)

    def after(self):
        """Every window's step is on the card, in order, and may still be computing."""
        for owner in self.owners:
            owner.after()

    def waits(self):
        """Whether an owner has something to do once every window is through."""
        return any(owner.waits() for owner in self.owners)

    def finish(self, sweep):
        for owner in self.owners:
            owner.finish(sweep)


class OverCards:
    """The owners of one domain whose windows several cards sweep. A step's failure on one card lets the others go."""

    @classmethod
    def of(cls, runs, shares):
        """``runs``: each card's own; ``shares``: which windows of the plan it sweeps. None without a setting."""
        return None if runs[0]._whole_values is None else cls(runs, shares)

    def __init__(self, runs, shares):
        from tilestream.meeting import Meeting
        self.meeting = Meeting(len(runs))
        self.rows = {}
        #: One tuple a setting: the owner of every card, in the order of the cards.
        self.each = tuple(zip(*(run._whole_values.owners for run in runs)))
        windows = sum(len(share) for share in shares)
        for card, (run, share) in enumerate(zip(runs, shares)):
            run._whole_values.shared = True
            for owner in run._whole_values.owners:
                owner.over_cards(self.meeting, card, share[0], windows, run)

    def finish(self, sweep):
        """Every card is through and quiet, the store holds the new step, and the first card is in use."""
        for cards in self.each:
            cards[0].finish_together(cards[1:], sweep)

    def settle(self, store):
        for cards in self.each:
            cards[0].settle_together(cards[1:], store, self.rows)


class Owner:
    """One setting. Every place is optional."""

    #: The owners that begin a step ahead of this one; what they put together stands when its first pass runs.
    before = ()
    #: Where the cards that share the domain's windows meet (:class:`OverCards`); None on one card.
    meeting, card, first = None, 0, 0

    def over_cards(self, meeting, card, first, windows, run):
        """This owner has the windows of the ``card``-th card alone, from window ``first`` of the domain's ``windows``."""
        self.meeting, self.card, self.first = meeting, int(card), int(first)

    def finish_together(self, others, sweep):
        """The first card's owner, after the step of all: ``others`` are those of the other cards."""

    def settle_together(self, others, store, rows):
        pass

    def begin(self, sweep):
        pass

    @contextmanager
    def window(self, itile, spec, tile):
        yield

    def rehearsing(self, itile, spec, tile):
        """A context around a window's step in the first pass (``sweep.rehearse``)."""
        raise NotImplementedError

    def after(self):
        pass

    def waits(self):
        return False

    def finish(self, sweep):
        pass

    def settle(self, store, rows):
        pass

    def store_written(self):
        pass


class Lightning(Owner):
    """``lightning_option`` 1 and 2 (:class:`gpuwm.core.lightning.WindowFlashes`)."""

    def __init__(self, cfg, specs, run):
        from gpuwm.core.lightning import WindowFlashes
        self.cfg, self.specs = cfg, tuple(specs)
        self.flashes = WindowFlashes(cfg, len(specs))

    def over_cards(self, meeting, card, first, windows, run):
        super().over_cards(meeting, card, first, windows, run)
        if not card:        # it takes the others' in
            from gpuwm.core.lightning import WindowFlashes
            self.flashes = WindowFlashes(self.cfg, windows)

    def finish_together(self, others, sweep):
        if self.flashes.kept:
            for owner in others:
                self.flashes.take(owner.flashes, owner.specs, owner.first)
            self._finish(sweep)

    @contextmanager
    def window(self, itile, spec, tile):
        from gpuwm.core.lightning import _WINDOWS
        self.flashes.place = (itile, spec)
        token = _WINDOWS.set(self.flashes)
        try:
            yield
        finally:
            _WINDOWS.reset(token)

    def waits(self):
        return self.meeting is None and bool(self.flashes.kept)

    def finish(self, sweep):
        if self.meeting is None:
            self._finish(sweep)

    def _finish(self, sweep):
        # The clock is one of the domain's words (tilestream.domain_words).
        self.flashes.finish(lambda name: sweep.read("scratch/" + name),
                            lambda name, value: sweep.write("scratch/" + name, value))


class CloudShadow(Owner):
    """``cloud_shadow_3d = 1``: the slanted ray to the sun reads the cloud of the whole domain.

    A window stands where a rank of a split run stands (:mod:`tilestream.cloud_shadow_gather`). In the first pass each
    gives its own columns of the optical depth, the side light's source, the heights and the sun; the ray and the side
    light then run once over the domain, and in the sweep each window takes its part of the two planes."""

    FIELDS = ("tau", "source", "zw", "cosz", "east", "north", "cells")

    def __init__(self, cfg, specs, run):
        self.cfg, self.specs = cfg, specs
        self.whole, self.planes, self.taken = {}, None, set()
        self.place = None

    def begin(self, sweep):
        self.planes = None
        if not sweep.radiation_due():
            return
        sweep.rehearse(self)
        from gpuwm.core.cloud_shadow3d import across_the_domain
        whole, self.whole = self.whole, {}
        if self.meeting is not None:
            self._from_the_others(whole)
        self.planes = across_the_domain(whole, self.wrap)
        if self.meeting is not None:
            import cupy as cp
            cp.cuda.get_current_stream().synchronize()

    def _from_the_others(self, whole):
        """Every card holds the domain's cloud for the ray; this one brings its windows' columns and takes the rest."""
        import cupy as cp
        mine = []
        for spec in self.specs:
            box = (Ellipsis, slice(int(spec.j0), int(spec.j1)), slice(int(spec.i0), int(spec.i1)))
            mine.append((box, {name: cp.asnumpy(cp.ascontiguousarray(value[box])) for name, value in whole.items()}))
        for card, parts in enumerate(self.meeting.share(self.card, mine)):
            if card != self.card:
                for box, fields in parts:
                    for name, value in fields.items():
                        whole[name][box] = cp.asarray(value)

    @contextmanager
    def rehearsing(self, itile, spec, tile):
        with self._bound(itile, spec, tile, giving=True):
            yield

    @contextmanager
    def window(self, itile, spec, tile):
        with self._bound(itile, spec, tile, giving=False):
            yield

    @contextmanager
    def _bound(self, itile, spec, tile, giving):
        from gpuwm.core.cloud_shadow3d import rank_side
        self.place, self.giving = (spec, tile), giving
        with rank_side(self):
            yield

    def owns(self, shadow):
        return shadow is getattr(getattr(self.place[1], "physics", None), "cloud_shadow3d", None)

    def moved(self, arrays, wrap):
        """``(through, arriving)`` of this window; the first pass ends here."""
        import cupy as cp
        spec, _tile = self.place
        if self.giving:
            self.wrap = wrap
            own = (Ellipsis, slice(int(spec.halo_south), int(spec.halo_south) + int(spec.interior_ny)),
                   slice(int(spec.halo_left), int(spec.halo_left) + int(spec.interior_nx)))
            for name, value in arrays.items():
                whole = self.whole.get(name)
                if whole is None:
                    whole = self.whole[name] = cp.empty(
                        (*value.shape[:-2], int(self.cfg.ny), int(self.cfg.nx)), dtype=value.dtype)
                whole[..., int(spec.j0):int(spec.j1), int(spec.i0):int(spec.i1)] = value[own]
            raise Rehearsed
        if self.planes is None:
            raise ValueError("cloud_shadow_3d = 1: a window called radiation on a step whose first pass was left out, "
                             "so the cloud beyond its rim is not known")
        rows = np.arange(int(spec.cj0), int(spec.cj0) + int(spec.cny))
        columns = np.arange(int(spec.ci0), int(spec.ci0) + int(spec.cnx))
        at = (cp.asarray(rows % int(self.cfg.ny) if spec.periodic_y else rows)[:, None],
              cp.asarray(columns % int(self.cfg.nx) if spec.periodic_x else columns)[None, :])
        return tuple(cp.ascontiguousarray(plane[at]) for plane in self.planes)


class WindFarms(Owner):
    """``wind_farm_scheme``: every window works the turbines on its own columns and its rim
    (:mod:`gpuwm.core.wind_windows`); wakes that cross the rim take a first look at the wind."""

    def __init__(self, cfg, specs, domain):
        from gpuwm.core.wind_windows import Place
        self.cfg = cfg
        self.places = [Place.window(spec) for spec in specs]
        self._stand(domain)

    def _stand(self, domain):
        self.domain = domain
        self.lookers = frozenset(k for k, place in enumerate(self.places)
                                 if domain is not None and domain.looks and domain.looks_at(place))

    def over_cards(self, meeting, card, first, windows, run):
        super().over_cards(meeting, card, first, windows, run)
        farm = getattr(getattr(run.tiles[0], "physics", None), "wind_farm", None)
        self._stand(None if farm is None else farm.domain)

    @classmethod
    def of(cls, cfg, specs, run):
        domain = getattr(run, "wind_farm", None)
        return None if domain is None else cls(cfg, specs, domain)

    def begin(self, sweep):
        # A card without a turbine takes part all the same: a wake may reach its windows.
        looks = bool(self.lookers) if self.meeting is None else (
            self.domain is not None and self.domain.looks and self.domain.centres.size > 0)
        seconds = sweep.boundary_layer_seconds() if looks else 0
        if looks and (self.domain.farm.scheme == "gad" or seconds):
            if self.lookers:
                sweep.rehearse(self, self.lookers)
            if self.meeting is not None:
                self.domain.take_columns(self.meeting.share(self.card, self.domain.columns_given(self.places)))
            self.domain.work_out(seconds or sweep.tile.physics.bldt_seconds)
            if self.meeting is not None:
                import cupy as cp
                cp.cuda.get_current_stream().synchronize()

    @contextmanager
    def rehearsing(self, itile, spec, tile):
        farm = tile.physics.wind_farm
        farm.stand(self.places[itile])
        farm.giving = True
        try:
            yield
        finally:
            farm.giving = False

    @contextmanager
    def window(self, itile, spec, tile):
        if self.domain is not None:
            tile.physics.wind_farm.stand(self.places[itile])
        yield

    def settle(self, store, rows):
        self.domain.settle(store, rows)

    def settle_together(self, others, store, rows):
        if self.domain is not None:
            self.domain.join([(owner.domain, owner.places) for owner in others])
            self.domain.settle(store, rows)


class Points(Owner):
    """``traj_opt = 1``: a point is moved by the window that owns its cell (:class:`gpuwm.core.trajectory.PointWindows`)."""

    def __init__(self, cfg, specs, run):
        if any(spec.periodic_x or spec.periodic_y for spec in specs):
            raise ValueError("traj_opt = 1 follows points on a map; a domain that wraps around runs whole")
        self.run, self.specs, self.windows, self.stepped = run, specs, None, False

    @property
    def trajectory(self):
        if self.run.domain_state is None:
            raise ValueError("traj_opt = 1: these windows do not know the domain's points and would leave them where they "
                             "started; Trajectories.attach_output tells them")
        held = getattr(self.run.domain_state, "_trajectory", None)
        return held if held is not None and getattr(held, "_prepared", False) and held.count else None

    def begin(self, sweep):
        trajectory = self.trajectory
        if trajectory is None:
            return
        if self.windows is None or self.windows.trajectory is not trajectory:
            from gpuwm.core.trajectory import PointWindows
            self.windows = PointWindows(trajectory, self.specs, first=self.first, beside=self.card > 0)
        self.windows.bring()

    @contextmanager
    def window(self, itile, spec, tile):
        if self.trajectory is None:
            yield
            return
        tile._trajectory = self.windows.part(itile, tile)
        try:
            yield
        finally:
            del tile._trajectory

    def after(self):
        if self.trajectory is not None and self.meeting is None:
            self.windows.finish()
            self.stepped = True

    def finish_together(self, others, sweep):
        if self.trajectory is not None:
            self.windows.finish([owner.windows for owner in others])
            self.stepped = True
            import cupy as cp
            # The next step's windows of the other cards read them from their own threads.
            cp.cuda.get_current_stream().synchronize()

    def settle_together(self, others, store, rows):
        self.settle(store, rows)

    def settle(self, store, rows):
        if self.stepped:
            import cupy as cp
            state, self.stepped = self.run.domain_state, False
            for name in ("traj_coordinates", "traj_status"):
                store["state/" + name][...] = cp.asnumpy(getattr(state, name))


class Ocean(Owner):
    """``ocean_config`` and ``waves``: one ocean under all windows (:mod:`gpuwm.ocean.windows`)."""

    def __init__(self, cfg, specs, domain):
        from gpuwm.core.wind_windows import Place
        self.domain, self.places = domain, [Place.window(spec) for spec in specs]
        # Beside other cards' windows the run over all of them takes the ocean's step.
        self.alone = sum(int(s.interior_ny) * int(s.interior_nx) for s in specs) == int(cfg.ny) * int(cfg.nx)

    @classmethod
    def of(cls, cfg, specs, run):
        domain = getattr(run, "ocean", None)
        return None if domain is None else cls(cfg, specs, domain)

    @contextmanager
    def window(self, itile, spec, tile):
        tile.physics.ocean.stand(self.places[itile])
        yield

    def after(self):
        if self.alone:
            self.domain.step()


class Closure(Owner):
    """``bl_pbl_physics = 900`` (SASE): the closure's constants are taken from sums over the whole domain.

    Before a step that calls the scheme every window goes as far as those sums and gives its own columns of what they are
    made of (:mod:`tilestream.closure_sums`); in the sweep each takes the domain's constants and makes none."""

    def __init__(self, cfg, specs, run):
        from tilestream.closure_sums import Domain, Rim
        self.cfg, self.specs = cfg, tuple(specs)
        #: The domain's rim, from which windows beside an edge borrow the opposite one; it is given in the first pass.
        self.rim = Rim(cfg, specs)
        #: Which card of several this is (:meth:`Owners.meet`); they share one domain.
        self.domain, self.card = Domain(cfg), 0
        self.room = int(cfg.nz) * int(specs[0].cny) * int(specs[0].cnx)
        self.place, self.giving, self.values = None, False, None

    def begin(self, sweep):
        self.values = None
        if not sweep.boundary_layer_seconds():
            return
        self.giving = True
        try:
            sweep.rehearse(self)
        finally:
            self.giving = False
        # In the first window's queue, whose memory of the scheme's workspace stands free.
        with nullcontext() if sweep.queue is None else sweep.queue:
            self.values = self.domain.solve(self.card, self.room, self.rim)

    @contextmanager
    def _bound(self, itile, tile):
        from gpuwm.core.sase import part_of_domain
        self.place = itile, tile
        with part_of_domain(self):
            yield

    @contextmanager
    def rehearsing(self, itile, spec, tile):
        # The step goes through the radiation and the surface layer to the scheme, so it reads what the others hold.
        with ExitStack() as places:
            for owner in (*self.before, self):
                places.enter_context(owner.window(itile, spec, tile))
            yield

    def window(self, itile, spec, tile):
        return self._bound(itile, tile)

    # -- what the scheme asks (gpuwm.core.sase.PART) --------------------------

    def owns(self, driver):
        return driver is getattr(self.place[1], "physics", None)

    def outer_rows(self, width):
        from tilestream.closure_sums import outer_rows
        return outer_rows(self.cfg, self.specs[self.place[0]], width)

    @contextmanager
    def beyond(self, driver, atmosphere):
        """The scheme's call of this window, with the opposite edge where its array ends inside the domain."""
        if not self.rim.lacking:
            yield
            return
        from gpuwm.core.sase import rim_fields
        fields, window = rim_fields(driver, atmosphere), self.place[0]
        if self.giving:
            self.rim.give(window, fields, self.domain)
            yield
            return
        with self.rim.lent(window, fields):
            yield

    def constants(self, u, v, w, theta, e, n2, dz_col, **asked):
        if self.giving:
            from gpuwm.core.sase import launch_bulk_richardson_zi
            self.domain.give(self.specs[self.place[0]], (u, v, w, e, n2), dz_col,
                             launch_bulk_richardson_zi(u, v, theta, dz_col=dz_col), **asked)
            raise Rehearsed
        if self.values is None:
            raise ValueError("bl_pbl_physics = 900: a window called the scheme on a step whose first pass was left out, so the "
                             "sums over the domain are not known")
        return self.values


def _observations(cfg, specs, run):
    """``obs_nudge_opt = 1``: the errors of all reports are taken before a column is nudged."""
    from tilestream.observation_windows import Observations
    return Observations(cfg, specs, run)


_MAKERS = {"points": Points, "lightning": Lightning, "cloud_shadow": CloudShadow, "wind_farm": WindFarms.of,
           "ocean": Ocean.of, "closure": Closure, "observations": _observations}

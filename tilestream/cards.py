"""One domain streamed through several cards from one host store.

``[tiles]`` streams a domain larger than its card through that card, tile by
tile, out of a pinned host store.  ``[devices]`` splits a domain over several
cards, each holding its slab whole.  A domain larger than all its cards
together fitted neither: one card could stream it while the others stood idle,
and several cards could not hold it.

Each worker has its own copy-in, compute and copy-out streams. The common
ring (tilestream.card_ring) protects old-time neighbours on either side of a
cut. Only a consumer of another card's band or interior waits for its event.
A full shadow remains available for explicit requests and schemes with
domain-wide passes. Both modes write only disjoint interiors.

What is the domain's and not a tile's (the random patterns of a stochastic
member, the increment of an analysis, the analyses a forecast is nudged to) has
one owner for all cards.  Its step begins before the first card and ends behind
the last one, and every tile asks it by its plan index
(:class:`_OneCardOf`, :mod:`tilestream.nudging_windows`,
:mod:`tilestream.surface_windows`).

Each card has its own :class:`tilestream.driver.TiledRun`: its own buffers,
streams, geography and lateral-forcing bindings, built on that card from the
same factory.  Every hook, observer and fold is handed the PLAN index of a
tile, so tile k's lateral tables, stability rows and ozone window are tile k's
whichever card stepped it.  The cards step at once on one thread each.
"""
from __future__ import annotations

import contextvars
import time as _time
from concurrent.futures import ThreadPoolExecutor

from tilestream import card_ring
from tilestream import driver as _driver
from tilestream import spec as _spec


class CardsRefused(_driver.TiledRunError):
    """A domain this road cannot stream over several cards, named."""


def share_tiles(ntiles: int, ncards: int) -> list[tuple[int, ...]]:
    """Plan indices per card: contiguous runs, as even as the count allows."""
    ntiles, ncards = int(ntiles), int(ncards)
    if ncards < 1:
        raise CardsRefused("several cards need at least one card")
    if ntiles < ncards:
        raise CardsRefused(
            f"the plan has {ntiles} tiles for {ncards} cards; each card must "
            "sweep at least one tile")
    base, extra = divmod(ntiles, ncards)
    shares, start = [], 0
    for card in range(ncards):
        count = base + (1 if card < extra else 0)
        shares.append(tuple(range(start, start + count)))
        start += count
    return shares


#: The chemistry whose windows were shared by several cards and compared with the whole domain (tests/test_ranked_smoke_gpu.py).
CHEMISTRY = frozenset({("smoke",), ("dust",), ("gocart_primary",), ("cams_aq",)})


def refuse_unsupported(cfg) -> None:
    """What has not been compared with the whole domain when several cards stream it."""
    grid = int(getattr(cfg, "grid_id", 0) or 0)
    if getattr(cfg, "chem_sets", ""):
        from gpuwm.chem_table import chem_names
        if tuple(chem_names(cfg.chem_sets, "chem_sets")) not in CHEMISTRY:
            raise CardsRefused(
                f"grid_id = {grid} sets chem_sets = {cfg.chem_sets!r}: this chemistry runs in tiles on one card.  Stream it "
                "there ([devices] count = 1), or give each card its own part of the domain ([tiles] mode = \"off\").")
    if int(getattr(cfg, "ifire", 0) or 0) and int(getattr(cfg, "fs_firebrand_gen_lim", 0) or 0):
        raise CardsRefused(
            f"grid_id = {grid} follows firebrands (fs_firebrand_gen_lim = {cfg.fs_firebrand_gen_lim}), which one card moves "
            "for the whole domain.  Stream it on that card ([devices] count = 1), or give each card its own part of the "
            "domain ([tiles] mode = \"off\").")


def can_ring(cfg) -> bool:
    """Whole-domain passes and fire's separate grid still require a full snapshot."""
    from tilestream import whole_values
    return not (getattr(cfg, "ifire", 0) or getattr(cfg, "chem_sets", "")
                or getattr(cfg, "grid_fdda", 0) or whole_values.wanted(cfg))


def cards_that_share(cfg, cards) -> tuple:
    """The cards one sweep of the domain can be shared over: the first alone where something is worked for all of it."""
    from tilestream import whole_values

    alone = any(name not in whole_values.OVER_CARDS for name in whole_values.wanted(cfg))
    try:
        refuse_unsupported(cfg)
    except CardsRefused:
        alone = True
    return tuple(cards)[:1] if alone else tuple(cards)


def _same_clock(a, b) -> bool:
    """Two cards' scalar clocks are one clock (array-valued entries included)."""
    import numpy as np

    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same_clock(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same_clock(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)
    try:
        return bool(a == b)
    except (TypeError, ValueError):
        return a is b


class _OneCardOf:
    """What one card's sweep asks of an owner that serves the tiles of all cards
    (:class:`gpuwm.ensemble.stochastic_streaming.StochasticSweepLease`,
    :class:`gpuwm.da.iau.IauSweepLease`): the tiles by their plan index.  The
    domain's step is begun and ended once, by :class:`CardsTiledRun`."""

    def __init__(self, owner, first: int):
        self.owner, self.first = owner, int(first)

    def begin(self, *_args, **_kwargs) -> None:
        pass

    finish = begin

    def bind_window(self, *args, **kwargs) -> None:
        *window, index = args
        self.owner.bind_window(*window, self.first + int(index), **kwargs)

    def after_window(self, state, spec, index, *, stream=None) -> None:
        self.owner.after_window(state, spec, self.first + int(index), stream=stream)

    def receipt(self):
        return self.owner.receipt()


class CardsTiledRun:
    """A :class:`tilestream.driver.TiledRun` spread over several cards.

    Presents the TiledRun surface :class:`gpuwm.core.streaming.StreamedDomain`
    and the forecast's writers read: ``cfg``, ``store`` (drained), ``drain``,
    ``sweep``, ``close``, ``tiles``, ``specs`` (the whole plan, in plan
    order), ``reseed_clock`` and the restart-only members.
    """

    ranked = False

    def __init__(self, store, cfg, tile_nx, tile_ny, halo, nbuffers, *,
                 devices, tile_state_factory, periodic_x, periodic_y,
                 inventory_fn=None, nz=None, scalars=None, geography=None,
                 check_geography=True, tile_hook=None, post_step_hook=None,
                 global_keys=(), boundaries=None, boundary_clock=None,
                 balance_edges: bool = False, poison: bool = True,
                 align_writeback: bool = False, ocean=None, write_mode=None,
                 host_duplex=False, workspace_factory=None):
        import cupy as cp

        from gpuwm.core import wind_windows
        from gpuwm.core.dycore import _wrf_cfl_recording_enabled

        refuse_unsupported(cfg)
        devices = [int(d) for d in devices]
        if len(devices) < 2:
            raise CardsRefused("CardsTiledRun is for two or more cards")
        if _wrf_cfl_recording_enabled():
            raise CardsRefused(
                "strict numerics records WRF's Courant numbers per tile on the "
                "card that stepped it, and several streaming cards would fold "
                "them out of order; run strict numerics resident or on one "
                "streaming card")
        self.cfg = cfg
        self.devices = devices
        self._shared_scalars = scalars
        self._boundaries = boundaries
        self._boundary_clock = boundary_clock
        self._closed = False
        #: The coupled ocean under the whole domain, on one card: every card's windows give and take, and it steps here.
        self.ocean = ocean
        nx, ny = int(cfg.nx), int(cfg.ny)
        plan = _spec.plan_tiles(nx, ny, int(tile_nx), int(tile_ny), int(halo),
                                True, periodic_x=periodic_x, periodic_y=periodic_y,
                                align_writeback=align_writeback, balance_edges=balance_edges)
        _spec.validate_plan(plan, ny, nx)
        self.specs = plan
        self.plan_size = len(plan)
        if write_mode not in (None, "ring", "shadow"):
            raise CardsRefused(f"unknown write mode {write_mode!r} for streaming over cards")
        use_ring = write_mode != "shadow" and can_ring(cfg)
        self.write_mode = "ring" if use_ring else "shadow"
        shares = share_tiles(len(plan), len(devices))
        if use_ring:
            shares = card_ring.shares_for(plan, len(devices))
        self.shares = shares
        #: Plan index -> the card that sweeps it.
        self.tile_devices = {}
        for dev, share in zip(devices, shares):
            for index in share:
                self.tile_devices[index] = dev
        home = _driver._arrays_of(store, None, inventory_fn)
        keys = tuple(global_keys)
        fields = {name: arr for name, arr in home.items() if name not in keys}
        self._exchange = (card_ring.Exchange(plan, shares, nbuffers, fields, nz or cfg.nz)
                          if use_ring else None)
        shadow = None if use_ring else _driver._empty_like_store(fields, poison=poison)
        self._home = home
        self._shadow = shadow
        self.runs = []
        try:
            for dev, share in zip(devices, shares):
                with cp.cuda.Device(dev), wind_windows.building_on(len(self.runs)):
                    shared = workspace_factory() if workspace_factory is not None else None
                    factory = tile_state_factory
                    if shared is not None:
                        def factory(tc, workspace=shared):
                            return tile_state_factory(tc, shared=workspace)
                    take = inventory_fn
                    if hasattr(take, "worker_inventory"):
                        take = take.worker_inventory()
                    run = _driver.TiledRun(
                        store, cfg, int(tile_nx), int(tile_ny), int(halo),
                        int(nbuffers), periodic_x=periodic_x,
                        periodic_y=periodic_y, write_mode=self.write_mode,
                        card_ring=self._exchange.worker(share) if use_ring else None,
                        host_duplex=host_duplex and use_ring, shared=shared,
                        shadow=shadow, tile_state_factory=factory,
                        inventory_fn=take, nz=nz,
                        scalars=None if scalars is None else dict(scalars),
                        geography=geography,
                        check_geography=check_geography and not self.runs,
                        tile_hook=tile_hook, post_step_hook=post_step_hook,
                        global_keys=keys, tile_indices=share,
                        align_writeback=align_writeback, balance_edges=balance_edges,
                        copy_back=use_ring, outer_domain_step=True, ocean=ocean)
                if use_ring and host_duplex:
                    # Only a detached child has a rollback record for
                    # deferred errors. Start the next gather while the
                    # current step's checks finish, as a single root does.
                    run._defer_check = False
                    run._may_gather_ahead = len(share) >= 2
                self.runs.append(run)
        except BaseException:
            for run in self.runs:
                try:
                    run.close()
                except BaseException:
                    pass
            raise
        # SASE's constants over the domain are put together between the cards (tilestream.closure_sums).
        from tilestream import closure_sums
        self._closure = closure_sums.Domain(cfg, len(self.runs)) if closure_sums.wanted(cfg) else None
        for card, run in enumerate(self.runs):
            if self._closure is not None:
                run.meet_for_closure(self._closure, card)
        # What is taken over the whole domain and put together between the cards (None without such a setting).
        from tilestream.whole_values import OverCards
        self._whole_values = OverCards.of(self.runs, shares)
        #: The owner of the chemistry's mass ledger, on the first card (tilestream.chem_windows); None without chemistry.
        self.smoke_ledger = self.runs[0].smoke_ledger
        if self.smoke_ledger is not None:
            self.smoke_ledger.with_others([run.smoke_ledger for run in self.runs[1:]])
        # One legacy RRTMG ozone grid for the domain, joined from every card's
        # windows: each run built its own holder sized to the whole plan.
        ozone = self.runs[0]._retained_ozone
        for run in self.runs[1:]:
            run._retained_ozone = ozone
        self.nz = self.runs[0].nz
        self.setup_seconds = max(run.setup_seconds for run in self.runs)
        self.factory_seconds = max(run.factory_seconds for run in self.runs)
        self._ledgers = {}
        # Bind one persistent submission thread to each card. Driver caches
        # and thread-local staging never migrate to another CUDA context.
        self._workers = [ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"tiles-card-{i}")
                         for i in range(len(devices))]
        print(f"[tiles] {len(plan)} tiles over cards {devices} "
              f"({', '.join(str(len(s)) for s in shares)} each), one host store "
              f"and {self.write_mode}, {self.runs[0].nbuffers} buffer(s) per card", flush=True)

    # -- the TiledRun surface ------------------------------------------------

    @property
    def tiles(self):
        return [tile for run in self.runs for tile in run.tiles]

    @property
    def observer(self):
        return self.runs[0].observer

    @observer.setter
    def observer(self, value):
        for run in self.runs:
            run.observer = value

    @property
    def graph_steppers(self):
        """The recorded steps of every card, or None where they are launched one by one."""
        return [graph for run in self.runs for graph in run.graph_steppers or ()] or None

    @property
    def post_step_hook(self):
        return self.runs[0].post_step_hook

    @post_step_hook.setter
    def post_step_hook(self, value):
        for run in self.runs:
            run.post_step_hook = value

    @property
    def pre_step_hook(self):
        return self.runs[0].pre_step_hook

    @pre_step_hook.setter
    def pre_step_hook(self, value):
        for run in self.runs:
            run.pre_step_hook = value

    @property
    def health(self):
        return None

    @property
    def tile_cfg(self):
        return self.runs[0].tile_cfg

    @property
    def domain_state(self):
        """The domain's own state, for an owner that keeps something there (the points of traj_opt = 1)."""
        return self.runs[0].domain_state

    @domain_state.setter
    def domain_state(self, value):
        for run in self.runs:
            run.domain_state = value

    @property
    def compute_streams(self):
        return [stream for run in self.runs for stream in run._streams]

    @property
    def scalars(self):
        return self._shared_scalars

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def store(self):
        home = self.read_store()
        self.store_written()
        return home

    def read_store(self):
        self._require_open()
        self.drain()
        return self._home

    def store_keys(self):
        return self._home.keys()

    def store_written(self):
        # History resets and checkpoint restores invalidate windows that
        # may already be on the way up for the next step.
        for run in self.runs:
            run.store_written()

    def _require_open(self):
        if self._exchange is not None and self._exchange.failed:
            raise _driver.TiledRunError("a failed worker left a partial sweep; restore a checkpoint before reuse")
        if self._closed:
            raise _driver.TiledRunError(
                "this several-card run is closed; rebuild its owner before reuse")

    def drain(self) -> None:
        if self._closed:
            return
        for run in self.runs:
            run.drain()
        if self._whole_values is not None:
            import cupy as cp
            with cp.cuda.Device(self.devices[0]):
                self._whole_values.settle(self._home)

    def sync_compute(self) -> None:
        self._require_open()
        for run in self.runs:
            run.sync_compute()

    def close(self) -> None:
        if self._closed:
            return
        failure = None
        for run in self.runs:
            try:
                run.close()
            except BaseException as exc:
                failure = failure or exc
        self._forget_ledgers()
        for worker in self._workers:
            worker.shutdown(wait=True)
        self._exchange = None
        self._closed = True
        if failure is not None:
            raise failure

    def reseed_clock(self, scalars) -> None:
        self._require_open()
        if self._shared_scalars is not None and scalars is not self._shared_scalars:
            self._shared_scalars.clear()
            self._shared_scalars.update(scalars)
        for run in self.runs:
            run.reseed_clock(dict(scalars))

    def buffers_lent(self) -> None:
        for run in self.runs:
            run.buffers_lent()

    def restart_only_slots(self):
        return self.runs[0].restart_only_slots()

    def restart_only_members(self):
        self.drain()
        return self.runs[0].restart_only_members()

    def install_restart_only_members(self, stored):
        self.runs[0].install_restart_only_members(stored)

    # -- the sweep -------------------------------------------------------------

    def _run_ledgers(self):
        """One health ledger per card, drained with the caller's.

        The caller's ledger lives on its own card and stream; a scheme on
        another card cannot record into it.  As on the ranked road
        (tilestream.ranks.RankedRun._rank_health_ledgers).
        """
        import cupy as cp

        from gpuwm.core import health_ledger
        parent = health_ledger.active()
        if parent is None:
            return [None] * len(self.runs)
        held = self._ledgers.get(id(parent))
        if held is not None and held[0] is parent:
            return held[1]
        self._forget_ledgers()
        ledgers = []
        for run, dev in zip(self.runs, self.devices):
            with cp.cuda.Device(dev):
                stream = cp.cuda.Stream(non_blocking=True)
                with stream:
                    ledger = health_ledger.HealthLedger(
                        label=f"tiles card {dev}", stream=stream)
            parent.attach(ledger)
            ledgers.append(ledger)
        self._ledgers[id(parent)] = (parent, ledgers)
        return ledgers

    def _forget_ledgers(self):
        for parent, ledgers in self._ledgers.values():
            for ledger in ledgers:
                parent.detach(ledger)
                ledger.discard()
        self._ledgers = {}

    def _copy_home(self):
        """The shadow, every card's interiors in it, back into the store."""
        import numpy as np

        names = [name for name in self._home if name in self._shadow
                 and self._shadow[name] is not self._home[name]]

        def copy(name):
            dst, src = self._home[name], self._shadow[name]
            if _driver._gather.is_device_array(dst) or _driver._gather.is_device_array(src):
                _driver._copy_into({name: dst}, {name: src})
            else:
                np.copyto(dst, src)

        def part(subset):
            for name in subset:
                copy(name)

        futures = [worker.submit(part, names[i::len(self._workers)])
                   for i, worker in enumerate(self._workers)]
        for future in futures:
            future.result()

    def _owners_of_the_domain(self) -> list:
        """The owners that serve every card's tiles, each run with its view of them."""
        owners = []
        for name in ("_ensemble_stochastic_lease", "_iau_sweep_lease"):
            owner = getattr(self, name, None)
            for run, share in zip(self.runs, self.shares):
                if owner is None:
                    setattr(run, name, None)
                elif getattr(getattr(run, name, None), "owner", None) is not owner:
                    setattr(run, name, _OneCardOf(owner, share[0]))
            owners.append(owner)
        return owners

    def sweep(self, nsteps: int = 1, *, step_kwargs=None, report=None,
              progress=None, live_config=None, physics_control=None,
              step_function=None) -> None:
        self._require_open()
        from gpuwm.core import dycore, health_ledger

        if live_config is not None and live_config != self.cfg:
            self.cfg = live_config
        stochastic, iau = self._owners_of_the_domain()
        nudging = getattr(self, "_nudging_lease", None)
        for _ in range(int(nsteps)):
            boundaries = self._boundaries
            if (boundaries is not None
                    and getattr(boundaries.intervals, "bounds", None) is not None):
                # Seal the interval every card is about to window, on this
                # thread, before any card reads it (as tilestream.ranks does).
                clock = self._boundary_clock
                elapsed = (self._shared_scalars or {}).get("elapsed_seconds", 0.0)
                boundaries.interval_at(float(elapsed if clock is None
                                             else clock.elapsed_seconds))
            for run in self.runs:
                if run.scalars is not None and self._shared_scalars is not None:
                    run.scalars.clear()
                    run.scalars.update(self._shared_scalars)
            ledgers = self._run_ledgers()
            if stochastic is not None:
                stochastic.begin(self.cfg, windows=self.plan_size)
            if iau is not None:
                iau.begin(windows=self.plan_size)
            if nudging is not None:
                nudging.windows.step_begins()
            reports = [None if report is None else {} for _ in self.runs]
            dycore.begin_wrf_cfl_domain_step(self.cfg, devices=self.devices)
            if self._exchange is not None:
                self._exchange.begin()
            if self._closure is not None:
                self._closure.reset()
            if self._whole_values is not None:
                self._whole_values.meeting.reset()
            try:
                def one(index):
                    run, ledger = self.runs[index], ledgers[index]
                    try:
                        with health_ledger.deferring(ledger):
                            run.sweep(1, step_kwargs=step_kwargs, report=reports[index],
                                      progress=progress, live_config=live_config,
                                      physics_control=physics_control,
                                      step_function=step_function)
                    except BaseException:
                        if self._exchange is not None:
                            self._exchange.abort()
                        if nudging is not None:
                            # The other cards may be waiting for this one's part of the waves.
                            nudging.windows.abort()
                        if self._closure is not None:
                            # The other cards may wait for this one's columns.
                            self._closure.abort()
                        if self._whole_values is not None:
                            self._whole_values.meeting.abort()
                        raise
                futures = [worker.submit(contextvars.copy_context().run, one, i)
                           for i, worker in enumerate(self._workers)]
                errors = []
                for index, future in enumerate(futures):
                    try:
                        future.result()
                    except BaseException as exc:
                        errors.append((index, exc))
                if errors:
                    from tilestream.closure_sums import ClosureAborted
                    # A card let go from the meeting reports that; the failure is the other's.
                    for run in self.runs:
                        try:
                            run.drain()
                        except BaseException:
                            pass
                    # A card that waited for another reports only that; the other's error is the one to read.
                    from tilestream.nudging_windows import MeetingAborted
                    index, exc = min(errors, key=lambda row: (
                        isinstance(row[1], (MeetingAborted, ClosureAborted, card_ring.PeerFailed))
                        or isinstance(row[1].__cause__, MeetingAborted), row[0]))
                    raise _driver.TiledRunError(
                        f"card {self.devices[index]} failed its share of the "
                        f"sweep: {exc}") from exc
                if self.ocean is not None:
                    self.ocean.step()
                # The ring orders the next sweep by neighbour events. A
                # domain consumer or a shadow copy does need the full store.
                if self._exchange is None or self.ocean is not None:
                    for run in self.runs:
                        run.drain()
                dycore.finish_wrf_cfl_domain_step(self.cfg.grid_id)
                if stochastic is not None:
                    stochastic.finish()
                if iau is not None:
                    iau.finish()
            finally:
                dycore.finish_wrf_cfl_domain_step(self.cfg.grid_id, commit=False)
            copy_seconds = 0.0
            if self._shadow is not None:
                copy_started = _time.perf_counter()
                self._copy_home()
                copy_seconds = _time.perf_counter() - copy_started
            if self._whole_values is not None:
                import cupy as cp

                from tilestream.whole_values import Sweep
                with cp.cuda.Device(self.devices[0]):
                    self._whole_values.finish(Sweep(self._home, self._shared_scalars))
            if self.smoke_ledger is not None:
                import cupy as cp
                with cp.cuda.Device(self.devices[0]):
                    self.smoke_ledger.put_together([run.smoke_ledger for run in self.runs[1:]])
            clocks = [run.scalars for run in self.runs]
            if clocks[0] is not None:
                if int(getattr(self.cfg, "ifire", 0) or 0):
                    # Each card has the fire's figures of its own windows: the domain's are the least, any, and the sums.
                    from tilestream.sfire import GRID_DIAGNOSTICS, fold_diagnostics
                    figures = [{key: clock["fire_header"]["fire"]["grid"][key] for key in GRID_DIAGNOSTICS} for clock in clocks]
                    for clock in clocks:
                        fold_diagnostics(figures, clock)
                for dev, clock in zip(self.devices[1:], clocks[1:]):
                    if not _same_clock(clock, clocks[0]):
                        raise _driver.TiledRunError(
                            f"card {dev} ended the sweep on clock {clock}, card "
                            f"{self.devices[0]} on {clocks[0]}; one domain has one "
                            "clock")
                if self._shared_scalars is not None:
                    self._shared_scalars.clear()
                    self._shared_scalars.update(clocks[0])
            if report is not None:
                # Plain numbers only: a split run's step report goes into the
                # forecast's JSON receipt.
                report.update(
                    tiles=self.plan_size, cards=list(self.devices),
                    tiles_per_card=[len(run.specs) for run in self.runs],
                    nbuffers=int(reports[0].get("nbuffers", 0)),
                    halo=int(reports[0].get("halo", 0)), write_mode=self.write_mode,
                    overlap=[r.get("overlap") for r in reports],
                    duplex=[run._duplex_on for run in self.runs],
                    prefetched=[run._gathered_ahead is not None for run in self.runs],
                    recorded_transfers=[hasattr(run.inventory_fn, "before_step") for run in self.runs],
                    ring_bytes=int(reports[0].get("ring_bytes", 0)),
                    second_store_bytes=int(reports[0].get("second_store_bytes", 0)),
                    steps=1,
                    gathered_bytes=sum(int(r.get("gathered_bytes", 0)) for r in reports),
                    scattered_bytes=sum(int(r.get("scattered_bytes", 0)) for r in reports),
                    card_sweep_seconds=[round(float(r.get("loop_seconds", 0.0)), 6)
                                        for r in reports],
                    copy_home_seconds=round(copy_seconds, 6))
                if stochastic is not None:
                    report["ensemble_stochastic"] = stochastic.receipt()

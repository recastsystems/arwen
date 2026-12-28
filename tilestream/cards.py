"""One domain streamed through several cards from one host store.

``[tiles]`` streams a domain larger than its card through that card, tile by
tile, out of a pinned host store.  ``[devices]`` splits a domain over several
cards, each holding its slab whole.  A domain larger than all its cards
together fitted neither: one card could stream it while the others stood idle,
and several cards could not hold it.

Here each card sweeps its own share of ONE tile plan out of the same host
store.  The tiles of a sweep are independent by construction (each reads the
store at time t and writes only its own interior), so sharing them out across
cards changes no arithmetic: every tile is stepped exactly as the one-card
sweep steps it, from the same window, with the same buffer contents.  What
cards share is the time-t store and a whole second (shadow) store each card
writes its interiors into; a ring arena cannot serve here, because it keeps
time t only for the bands its OWN run overwrites, and a card's tiles read the
other cards' bands.  After every card has scattered, the shadow is copied home
once, so the store the forecast's writers and checkpoints read is the store it
always was.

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


def refuse_unsupported(cfg) -> None:
    """What one card's sweep keeps on the domain and several cannot share."""
    grid = int(getattr(cfg, "grid_id", 0) or 0)
    if getattr(cfg, "chem_sets", ""):
        raise CardsRefused(
            f"grid_id = {grid} carries chemistry: its smoke ledger is closed "
            "over the whole domain once per sweep, on one card.  Stream it on "
            "one card ([devices] count = 1), or split it resident over the "
            "cards ([tiles] mode = \"off\").")
    if int(getattr(cfg, "ifire", 0) or 0):
        raise CardsRefused(
            f"grid_id = {grid} runs the fire model: its old-time fire plane "
            "and spotting are kept per sweep on one card.  Stream it on one "
            "card, or split it resident over the cards.")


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
                 balance_edges: bool = False, poison: bool = True):
        import cupy as cp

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
        nx, ny = int(cfg.nx), int(cfg.ny)
        plan = _spec.plan_tiles(nx, ny, int(tile_nx), int(tile_ny), int(halo),
                                True, periodic_x=periodic_x, periodic_y=periodic_y,
                                balance_edges=balance_edges)
        _spec.validate_plan(plan, ny, nx)
        self.specs = plan
        self.plan_size = len(plan)
        shares = share_tiles(len(plan), len(devices))
        #: Plan index -> the card that sweeps it.
        self.tile_devices = {}
        for dev, share in zip(devices, shares):
            for index in share:
                self.tile_devices[index] = dev
        home = _driver._arrays_of(store, None, inventory_fn)
        keys = tuple(global_keys)
        shadow = _driver._empty_like_store(
            {name: arr for name, arr in home.items() if name not in keys},
            poison=poison)
        self._home = home
        self._shadow = shadow
        self.runs = []
        try:
            for dev, share in zip(devices, shares):
                with cp.cuda.Device(dev):
                    run = _driver.TiledRun(
                        store, cfg, int(tile_nx), int(tile_ny), int(halo),
                        int(nbuffers), periodic_x=periodic_x,
                        periodic_y=periodic_y, write_mode="shadow",
                        shadow=shadow, tile_state_factory=tile_state_factory,
                        inventory_fn=inventory_fn, nz=nz,
                        scalars=None if scalars is None else dict(scalars),
                        geography=geography,
                        check_geography=check_geography and not self.runs,
                        tile_hook=tile_hook, post_step_hook=post_step_hook,
                        global_keys=keys, tile_indices=share,
                        balance_edges=balance_edges,
                        copy_back=False, outer_domain_step=True)
                self.runs.append(run)
        except BaseException:
            for run in self.runs:
                try:
                    run.close()
                except BaseException:
                    pass
            raise
        # One legacy RRTMG ozone grid for the domain, joined from every card's
        # windows: each run built its own holder sized to the whole plan.
        ozone = self.runs[0]._retained_ozone
        for run in self.runs[1:]:
            run._retained_ozone = ozone
        self.nz = self.runs[0].nz
        self.setup_seconds = max(run.setup_seconds for run in self.runs)
        self.factory_seconds = max(run.factory_seconds for run in self.runs)
        self._ledgers = {}
        self._pool = ThreadPoolExecutor(max_workers=len(devices),
                                        thread_name_prefix="tiles-card")
        print(f"[tiles] {len(plan)} tiles over cards {devices} "
              f"({', '.join(str(len(s)) for s in shares)} each), one host store "
              "and its shadow", flush=True)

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
        # Read by the station series (gpuwm.core.tslist) as it binds itself to
        # the tiles; nothing else asks a run made here.
        raise CardsRefused(
            "station time series (tslist) are sampled on one card's stream; "
            "several streaming cards do not carry them.  Run this domain on "
            "one streaming card, or without tslist.")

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
        self._require_open()
        self.drain()
        return self._home

    def _require_open(self):
        if self._closed:
            raise _driver.TiledRunError(
                "this several-card run is closed; rebuild its owner before reuse")

    def drain(self) -> None:
        if self._closed:
            return
        for run in self.runs:
            run.drain()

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
        self._pool.shutdown(wait=True)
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

        list(self._pool.map(copy, names))

    def sweep(self, nsteps: int = 1, *, step_kwargs=None, report=None,
              progress=None, live_config=None, physics_control=None,
              step_function=None) -> None:
        self._require_open()
        from gpuwm.core import dycore, health_ledger

        for lease in ("_ensemble_stochastic_lease", "_iau_sweep_lease"):
            if getattr(self, lease, None) is not None:
                raise CardsRefused(
                    "a stochastic pattern or an IAU forcing is served window by "
                    "window from one sweep; several streaming cards do not carry "
                    "it.  Run this domain on one streaming card.")
        if live_config is not None and live_config != self.cfg:
            self.cfg = live_config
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
            reports = [None if report is None else {} for _ in self.runs]
            dycore.begin_wrf_cfl_domain_step(self.cfg, devices=self.devices)
            try:
                def one(index):
                    run, ledger = self.runs[index], ledgers[index]
                    with health_ledger.deferring(ledger):
                        run.sweep(1, step_kwargs=step_kwargs, report=reports[index],
                                  progress=progress, live_config=live_config,
                                  physics_control=physics_control,
                                  step_function=step_function)
                futures = [self._pool.submit(contextvars.copy_context().run, one, i)
                           for i in range(len(self.runs))]
                errors = []
                for index, future in enumerate(futures):
                    try:
                        future.result()
                    except BaseException as exc:
                        errors.append((index, exc))
                if errors:
                    for run in self.runs:
                        try:
                            run.drain()
                        except BaseException:
                            pass
                    index, exc = errors[0]
                    raise _driver.TiledRunError(
                        f"card {self.devices[index]} failed its share of the "
                        f"sweep: {exc}") from exc
                for run in self.runs:
                    run.drain()
                dycore.finish_wrf_cfl_domain_step(self.cfg.grid_id)
            finally:
                dycore.finish_wrf_cfl_domain_step(self.cfg.grid_id, commit=False)
            copy_started = _time.perf_counter()
            self._copy_home()
            copy_seconds = _time.perf_counter() - copy_started
            clocks = [run.scalars for run in self.runs]
            if clocks[0] is not None:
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
                    halo=int(reports[0].get("halo", 0)), write_mode="shadow",
                    steps=1,
                    gathered_bytes=sum(int(r.get("gathered_bytes", 0)) for r in reports),
                    scattered_bytes=sum(int(r.get("scattered_bytes", 0)) for r in reports),
                    card_sweep_seconds=[round(float(r.get("loop_seconds", 0.0)), 6)
                                        for r in reports],
                    copy_home_seconds=round(copy_seconds, 6))

"""The digital filter of a domain that lives in main memory and is stepped in tiles.

The whole-domain filter (:mod:`gpuwm.core.dfi_initialization`) keeps the model
state, about forty work fields and a second physics driver on the card.  Here
the passes run through the ordinary tile stepper.  The filter's weighted sums
are fields of the store like any other: a window brings its part of them up,
adds its sample to them on the card, takes its step and sends them home.

What the filter does BETWEEN its passes (the base state, the surface it keeps,
the division by the sum of the weights, a new physics driver) works on single
columns.  It runs on row slabs with the whole-domain filter's own code
(:class:`gpuwm.core.dfi_model.ModelDfiState`,
:class:`gpuwm.core.dfi_model.DfiPhysicsInitialization`), so a column gets the
words it gets on a whole domain.  The slabs are those the store was filled
from; they are built from the prepared input again, because the physics
initializer needs its original inputs at every phase.
"""
from __future__ import annotations

import gc
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

#: The store name of a sum starts with this; the rest is the native field name.
SUM_PREFIX = "dfi/"

#: Sums that reach the filtered state: native name and the model array it samples.
_SAMPLED = (("mu_2", "mup"), ("u_2", "u"), ("v_2", "v"), ("w_2", "w"), ("t_2", "thp"), ("ph_2", "php"))


def sampled_fields(state, cfg, *, save_hydrometeors):
    """``{native name: (model array name, flag)}`` of every sum the filtered state is made from.

    WRF sums eleven more fields (ww, php, ph0, phb, pb, p, al, alt and three
    effective radii).  The next phase works all of them out again from the
    base state before anything reads them, so they are not summed here.  With
    ``dfi_savehydmeteors = 1`` the pressure and its base are read once more,
    by the rebalance that ends the pass, and are summed for it.  Flag 1 keeps
    a filtered species from falling below zero, as in WRF.
    """
    from gpuwm.core.dfi_model import MOIST_NAMES, SCALAR_NAMES
    from gpuwm.ingest.wrfinput import active_moisture_map
    rows = {native: (name, 0) for native, name in _SAMPLED}
    if getattr(state, "tke", None) is not None:
        rows["tke_2"] = ("tke", 0)
    active = dict(active_moisture_map(cfg))
    if save_hydrometeors:
        rows.update(p=("p", 0), pb=("pb", 0), phb=("phb", 0), QVAPOR=(active["QVAPOR"], 1))
    else:
        rows.update({name: (active[name], 1) for name in MOIST_NAMES + SCALAR_NAMES if name in active})
    return rows


class SameRoadAsWhole:
    """Takes the place of :class:`gpuwm.core.dfi.DfiModelDiagnostics` on a window.

    ``dycore.step`` takes its plain road where a state carries these
    diagnostics.  A window must take the same one, or its words would be those
    of another road.  The fields behind them (ww, php, ph0) are among the sums
    nothing reads, so a window keeps none.
    """

    def prepare_stage(self):
        pass

    def finish_stage(self, reference):
        pass


def inventory_with_sums(base):
    """The store's inventory rule with the sums a window holds, and what its nudging reads in a backward pass."""
    def inventory(obj, names=None):
        live = dict(base(obj, names))
        for name, array in {**(getattr(obj, "_dfi_sums", None) or {}), **(getattr(obj, "_dfi_held", None) or {})}.items():
            if names is None or name in names:
                live[name] = array
        return live

    # Transfer lists are made for a step without the sums (gpuwm.core.streaming.attach).
    inventory.every_field = True
    return inventory


class WindowSampler:
    """Adds each window's sample to its sums, on the card, before the window's step.

    The kernel is the whole-domain filter's ``dfi_accumulate_fields``.  A
    multiply-add on the host rounds twice where the card's rounds once.
    """

    def __init__(self, cfg, weights, *, save_hydrometeors):
        from gpuwm.wrf_exact import DIAGNOSTICS_ENABLED, ENABLED
        self.cfg, self.weights = cfg, np.asarray(weights, np.float32)
        self.save_hydrometeors = bool(save_hydrometeors)
        self.copy_t, self.copy_p = not ENABLED, bool(save_hydrometeors) and not DIAGNOSTICS_ENABLED
        self.index = 0
        #: Samples a window adds before its step: two where a nest's call ended at this very state.
        self.times = 1
        self._cards = {}

    def _card(self):
        """This card's weights, sample numbers and kernels, made once."""
        import cupy as cp
        from gpuwm.core.dfi import filter_module
        from gpuwm.core.kernels import get_kernel
        device = int(cp.cuda.Device().id)
        if device not in self._cards:
            self._cards[device] = SimpleNamespace(
                weights=cp.asarray(self.weights), samples=cp.arange(self.weights.size, dtype=cp.uint32),
                error=cp.zeros(1, cp.uint32),
                accumulate=filter_module("dfi").get_function("dfi_accumulate_fields"),
                export=get_kernel("dfi", "dfi_export_thermodynamics"))
            # The windows read these on streams of their own.
            cp.cuda.get_current_stream().synchronize()
        return self._cards[device]

    def allocate(self, tile):
        """The sums of one window, and the two fields WRF holds in another form than the model."""
        import cupy as cp
        rows = sampled_fields(tile, self.cfg, save_hydrometeors=self.save_hydrometeors)
        tile._dfi_sums = {SUM_PREFIX + native: cp.zeros_like(getattr(tile, name)) for native, (name, _) in rows.items()}
        tile._dfi_native = SimpleNamespace(
            rows=rows, t_2=cp.empty_like(tile.thp) if self.copy_t else None,
            p=cp.empty_like(tile.p) if self.copy_p else None, table=None, key=None)

    def _table(self, tile):
        import cupy as cp
        native = tile._dfi_native
        rows = []
        for name, (model, flag) in native.rows.items():
            source = getattr(native, name, None) if name in ("t_2", "p") else None
            if source is None:
                source = tile.p_perturbation if name == "p" else getattr(tile, model)
            target = tile._dfi_sums[SUM_PREFIX + name]
            rows.append((source.data.ptr, target.data.ptr, source.size, flag))
        key = tuple(rows)
        if native.key != key:
            native.table, native.key = cp.asarray(np.asarray(rows, np.uint64)), key
        return native.table, ((max(row[2] for row in rows) + 255) // 256, len(rows))

    def add(self, tile):
        card, native = self._card(), tile._dfi_native
        if self.copy_t or self.copy_p:
            card.export(((tile.p.size + 255) // 256,), (256,), (
                tile.thp, tile.thb, tile.p, tile.pb, tile.thp if native.t_2 is None else native.t_2,
                tile.p if native.p is None else native.p, np.uint64(tile.p.size), np.uint32(tile.mup.size),
                np.int32(tile.thb.ndim == 3), np.int32(self.copy_t), np.int32(self.copy_p)))
        table, grid = self._table(tile)
        card.accumulate(grid, (256,), (table, card.weights, card.samples[self.index:self.index + 1],
                                       np.uint32(self.weights.size), card.error))

    def before_step(self, tile, tspec, itile, stream):
        """``TiledRun.pre_step_hook``: after the window came up, on its own stream."""
        with stream:
            for _ in range(self.times):
                self.add(tile)

    def require_no_error(self):
        import cupy as cp
        for device, card in self._cards.items():
            with cp.cuda.Device(device):
                error = int(card.error.get()[0])
            if error:
                raise FloatingPointError(f"DFI device filter failed ({error})")


#: What fddaobs_driver reads of the boundary layer where no surface layer runs: its height and its top level.
_NUDGING_READS = ("fields/pblh", "fields/kpbl")


class _OneForTheDomain:
    """What a domain has once and all its row slabs share, begun anew at the start of a pass or of the forecast.

    A slab that starts its physics asks for its part of it: the reports of
    the nudging, the wind farm, the rivers and the coupled ocean.  A slab
    that is not told takes itself for a whole domain: it would set up all
    the turbines on its own rows and rivers of its own.  ``physics`` is false
    for a backward pass, which runs with the reports alone.
    """

    def __init__(self, owner, cfg, start, *, physics):
        from gpuwm.ocean.windows import begun_again
        self.cfg, self.start, self.book, self.physics = cfg, float(start), None, physics
        self.rivers, self.came_with = owner.rivers, owner.ocean
        self.farm = owner.farm.anew() if physics and owner.farm is not None else None
        self.ocean = begun_again(owner.ocean) if physics else None

    @contextmanager
    def within(self, state, first, rows):
        from gpuwm.core import wind_windows
        from gpuwm.fddaobs import forecast as observations
        from gpuwm.hydro import windows as hydro_windows
        from gpuwm.ocean import windows as ocean_windows
        place = wind_windows.Place.rows(first, int(rows), int(self.cfg.nx))
        if self.cfg.obs_nudge_opt and self.book is None:
            self.book = observations.reports_of(state).again(self.cfg, self.start)
        with observations.within(self.book, place):
            if not self.physics:
                yield
                return
            with (wind_windows.within(self.farm, place), hydro_windows.rows_of(self.rivers),
                  ocean_windows.within(self.ocean, place)):
                yield

    def make_ocean(self):
        """Every slab stands in the store: the ocean is made from it, as at the start."""
        if self.ocean is not self.came_with:
            self.came_with.remake(self.ocean)


def _rows(array, j0, rows, ny):
    """The domain's rows ``[j0, j0 + rows)`` of a host field, with the closing face of a y-staggered one."""
    return array[..., j0:j0 + rows + int(array.shape[-2]) - ny, :]


class StreamedFilter:
    """The filter's work between its passes, and the passes, of one store-built domain.

    ``bundle`` is the domain's :class:`gpuwm.ingest.prepared_store.PreparedStore`.
    ``walk(visit)`` builds its row slabs from the prepared input again and
    calls ``visit(state, index, j0, rows)`` with each, the bundle's own
    template last.  A slab that was built with rows around its own has
    ``height`` of them, its own from ``south`` on, and ``halo`` on a side
    away from the domain's ends; every row takes part and only its own are
    kept.  It returns what lays the domain's fire over the finished rows
    (:mod:`gpuwm.core.fire_rows`), ``None`` without a fire.  ``decision`` is
    the forecast's tiling.
    """

    def __init__(self, bundle, walk, decision, *, options=None, log=print):
        self.bundle, self.walk, self.log = bundle, walk, log
        if decision.store != "host":
            # The store the loader filled is in main memory, whatever the forecast steps from.
            decision = replace(decision, store="host", detail={
                name: value for name, value in decision.detail.items() if name != "compact_device"})
        self.decision, self.options = decision, options
        self.sums, self.kept = {}, {}
        self._shared = {}
        #: The farm, the map of the rivers and the ocean the domain came up with (:class:`_OneForTheDomain`).
        driver = getattr(getattr(bundle, "template", None), "physics", None)
        self.farm = self.rivers = self.ocean = None
        if driver is not None:
            from gpuwm.core import wind_windows
            from gpuwm.ocean import windows as ocean_windows
            self.farm, self.ocean = wind_windows.domain_of(driver), ocean_windows.domain_of(driver)
            self.rivers = getattr(getattr(driver, "hydro", None), "grid", None)
        #: The filtered start's history fields, when the caller asks for them (``frame``).
        self.frame = None
        #: The domain's node in a tree (:meth:`join_tree`); ``None`` for a domain alone.
        self.node = self.owner = self.finished = None

    @classmethod
    def of_case(cls, prepared, bundle, slabs, decision):
        """The filter of a domain ``gpuwm run`` built in host memory; ``slabs`` is
        :func:`gpuwm.ingest.case_store.case_slabs` of its case, whose temporary files stay until the passes are done."""
        from gpuwm.ingest.prepared_store import walk_prepared_slabs
        path, options = slabs
        return cls(bundle, lambda visit: walk_prepared_slabs(path, bundle, visit, **options), decision)

    # -- rows of the store, up and down ------------------------------------

    def _load(self, state, j0, rows, *, following=None):
        """The store's rows of a slab in place of the analysis the slab was built from.

        ``following`` is ``(the row the next slab begins at, the row after this
        one's own)`` in a turn, which writes each slab back before the next is
        read.  Two slabs share the face of a y-staggered field and the rows
        around them, so the next one takes those from here, as the pass left
        them: the last sample of a face was taken from the filtered wind.
        """
        import cupy as cp
        from gpuwm.ingest.host_arrays import contiguous
        from gpuwm.core.streaming import streamed_store_inventory
        ny = int(self.cfg.ny)
        held, self._shared = self._shared, {}
        named = [(name, target, self.bundle.store.get(name), name not in self._fill.domain_carriers)
                 for name, target in streamed_store_inventory()(state, None).items()]
        if self.node is not None:
            # A nest that gives back to its parent has changed the ground of it as well, at the start.
            from tilestream.driver import geography_inventory
            named += [(name, target, self.bundle.geography.get(name), True)
                      for name, target in geography_inventory(state).items() if getattr(target, "ndim", 0) >= 2]
        for name, target, source, by_rows in named:
            if source is None or name.startswith("fire/"):      # a fire begins again with the physics
                continue
            if by_rows:
                source = _rows(source, j0, rows, ny)
            if tuple(source.shape) != tuple(target.shape):
                raise ValueError(f"the filter's slab holds {name} as {target.shape}, the store has {source.shape}")
            source = contiguous(source, source.dtype)
            if following is not None:
                before = held.get(name)
                if before is not None:
                    source = np.array(source)
                    source[(..., slice(before.shape[-2]), slice(None)) if by_rows else ...] = before
                if not by_rows:
                    self._shared[name] = np.array(source)
                else:
                    first, end = following[0] - j0, following[1] - j0 + int(source.shape[-2]) - rows
                    if first < end:
                        self._shared[name] = np.array(source[..., first:end, :])
            # The older radiation keeps its latitudes in main memory, on every slab too.
            target[...] = source if isinstance(target, np.ndarray) else cp.asarray(source)

    def _open(self, state, rows):
        """The writer the loader filled this store with, on the arrays that are there."""
        from gpuwm.core.streaming import streamed_store_inventory
        from gpuwm.ingest.prepared_store import _StoreFill
        from tilestream import hoststore
        from tilestream.host_rows import enabled
        cfg, rule = self.cfg, streamed_store_inventory()
        self._fill = fill = _StoreFill(cfg.nz, cfg.ny, cfg.nx, inventory_fn=rule, budget_bytes=None, log=self.log,
                                       direct=True, padded=enabled(cfg))
        fill.store, fill.geography, fill.allocated = self.bundle.store, self.bundle.geography, True
        fill.domain_carriers = {spec.name for spec in hoststore.manifest_from_arrays(
            rule(state, None), int(cfg.nz), int(rows), int(cfg.nx), square_slab=True) if spec.fixed_shape is not None}

    def _host(self, shape, dtype):
        from tilestream import gather
        from tilestream.host_rows import allocator
        return allocator(self.cfg, gather.pinned_empty)(tuple(shape), dtype)

    def _keep(self, book, name, array, j0, rows, south, height):
        """A slab's own rows of a field in main memory, for the slab of the next turn."""
        import cupy as cp
        ny, face = int(self.cfg.ny), int(array.shape[-2]) - int(height)
        if name not in book:
            book[name] = np.empty((*array.shape[:-2], ny + face, array.shape[-1]), array.dtype)
        _rows(book[name], j0, rows, ny)[...] = cp.asnumpy(array[..., south:south + int(rows) + face, :])

    # -- a turn: the end of one pass, the start of the next -------------------

    def turn(self, finished, begins, *, epoch=None):
        """End ``finished`` and begin ``begins`` (or the forecast at ``epoch``) on every row slab."""
        import cupy as cp
        from gpuwm.config import piece_of
        from gpuwm.core.dfi_initialization import _require_finite_pass
        from gpuwm.core.dfi_model import ModelDfiState
        from gpuwm.core.streaming import prime_lazy_carriers
        from gpuwm.ocean.seaice import refuse_ice_from_the_filter
        from tilestream import physics_inventory
        agreed, kept = {}, {}
        self._shared = {}
        shared = _OneForTheDomain(self, self.pass_cfg(begins) if begins is not None else self.cfg,
                                  begins.phase.start if begins is not None else epoch,
                                  physics=begins is None or not begins.phase.backward)

        def visit(state, index, j0, rows, *, south=0, height=None, halo=0):
            height = int(rows if height is None else height)
            first, cfg = j0 - south, piece_of(self.cfg, ny=height)
            factory = state._dfi_physics_initialization
            if index == 0:
                self._open(state, height)
            if finished is not None or self.node is not None:
                # In a tree the start of a nest acts on the stores, so the first pass begins from them too.
                self._load(state, first, height, following=(max(0, j0 + rows - halo), j0 + rows))
                if self.node is not None:
                    factory.retain_base()       # the slab was built with the domain's own, before a nest gave its ground
                clocks = self.bundle.scalars if finished is None else finished.scalars
                physics_inventory.set_carrier_scalars(state, {
                    name: value for name, value in clocks.items() if not name.startswith("fire_")})
            binding = ModelDfiState(state, cfg, save_hydrometeors=self.save_hydrometeors)
            cp.cuda.get_current_stream().synchronize()
            native = binding.native
            for name, source in self.kept.items():
                native.saved[name][...] = cp.asarray(np.ascontiguousarray(
                    _rows(source, first, height, int(self.cfg.ny))))
            if finished is not None:
                self._finish(state, binding, finished, first, height)
                _require_finite_pass(state, finished.phase, self.selector)
            if begins is not None:
                with shared.within(state, first, height):
                    self._begin(state, factory, binding, cfg, begins)
                for name in self._kept_names(native):
                    self._keep(kept, name, native.saved[name], j0, rows, south, height)
            else:
                state.elapsed_seconds = float(epoch)
                with shared.within(state, first, height):
                    factory.reinitialize(cfg, epoch=epoch)
                state._dfi_filtered = True
            del state._dfi_diagnostics
            if state.physics is not None:
                refuse_ice_from_the_filter(state.physics.fields, self.bundle.store,
                                           1 if self.node is None else self.node.cfg.grid_id)
                prime_lazy_carriers(state, cfg)
            self._fill.take(state, index, j0, rows, **({"south": south, "height": height} if height != rows else {}))
            if begins is None and self.frame is not None:
                self._frame_rows(state, self.frame, j0, rows, south, height)
            scalars = physics_inventory.carrier_scalars(state)
            if agreed.setdefault("scalars", scalars) != scalars:
                raise ValueError(f"row slab {index} left the filter with another clock than slab 0: {scalars} "
                                 f"against {agreed['scalars']}")
            if state.physics is None:       # the next turn reads the surface of the driver the pass set aside
                agreed["keys"] = self._keys(state)
                state.physics = factory.driver
            else:
                agreed["keys"] = self._keys(state)

        lay_fire = self.walk(visit)
        self.kept = kept
        if shared.physics:
            shared.make_ocean()
        if lay_fire is not None and self.bundle.template.physics.fire is None:
            # A new physics driver has a new fire, as on a whole domain.
            self._fill.scalars = dict(agreed["scalars"])
            lay_fire(self._fill, self.bundle.template, self.log,
                     of_a_pass=None if begins is None or begins.phase.backward else self.pass_cfg(begins))
            agreed.update(scalars=self._fill.scalars, keys=self._keys(self.bundle.template))
        if begins is None and self.frame is not None:
            self._whole_gusts(self.frame)
            self._add_fire(self.frame, agreed["scalars"])
            self._add_ocean(self.frame)
        self._fill.require_agreeing_seams()
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
        return agreed["scalars"], agreed["keys"]

    @staticmethod
    def _keys(state):
        from gpuwm.core.streaming import streamed_store_inventory
        from tilestream.driver import geography_inventory
        return (tuple(streamed_store_inventory()(state, None)), tuple(geography_inventory(state)))

    def _finish(self, state, binding, finished, j0, rows):
        """The last sample of a pass and WRF's ``dfi_array_reset``, on one slab."""
        import cupy as cp
        native = binding.native
        state.elapsed_seconds = float(finished.phase.stop)
        slots = {name: i for i, name in enumerate(binding.moist_names, 1)}
        scalars = {name: i for i, name in enumerate(binding.scalar_names, 1)}
        from gpuwm.core.dfi import DYNAMICS
        for name, source in self.sums.items():
            name = name[len(SUM_PREFIX):]
            if name in DYNAMICS:
                target = native.saved[DYNAMICS[name]]
            elif name in slots:
                target = native.saved["dfi_moist"][slots[name]]
            else:
                target = native.saved["dfi_scalar"][scalars[name]]
            target[...] = cp.asarray(np.ascontiguousarray(
                _rows(source, j0, rows, int(self.cfg.ny)))).reshape(target.shape)
        weights = cp.asarray(finished.weights)
        again = set(getattr(finished, "sampled_again", ()))
        for index in range(finished.interval.steps):        # the sum of the weights, one addition a sample
            if index in again:
                native.kernels["add_coefficient"]((1,), (1,), (
                    weights, native.cursor, np.uint32(weights.size), native.total, native.error))
            native.kernels["advance_coefficient"]((1,), (1,), (
                weights, native.cursor, np.uint32(weights.size), native.total, native.error))
        binding.accumulate(weights)
        if finished.phase.reset:
            native.reset(backward=bool(finished.phase.backward))
            binding.import_filtered()
        error = int(native.error.get()[0])
        if error:
            raise FloatingPointError(f"DFI device filter failed ({error})")

    def _kept_names(self, native):
        """What the whole-domain filter keeps from one phase to the next beside the model state."""
        from gpuwm.core.dfi import SURFACE_WATER
        names = ["dfi_" + name for name in SURFACE_WATER + native.soil]
        return names + (["dfi_moist", "dfi_scalar", "dfi_rh"] if self.save_hydrometeors else [])

    def pass_cfg(self, begins):
        from gpuwm.core.dfi_model import pass_configuration
        return pass_configuration(self.cfg, begins.phase, begins.dt, self.moist_adv_opt)

    def _begin(self, state, factory, binding, cfg, begins):
        """What :func:`gpuwm.core.dfi_initialization.initialize_domain` does before a pass, on one slab."""
        from gpuwm.core.dfi_model import begin_backward, pass_configuration
        phase, native = begins.phase, binding.native
        phase_cfg = pass_configuration(cfg, phase, begins.dt, self.moist_adv_opt)
        state.elapsed_seconds = float(phase.start)
        state.domain_start_offset = float(phase.start)
        if phase.backward:
            factory.restore_base(phase_cfg)
            binding.export()
            native.save(backward=True)
            begin_backward(state, phase_cfg, factory.driver)
        elif self.selector == 1:
            binding.export()
            native.save(backward=False)
        native.clear()
        if not phase.backward:
            factory.reinitialize(phase_cfg, epoch=phase.start)
            binding.rebind_physics()
            binding.export()
            native.restore_hydrometeors()
            binding.import_filtered()

    # -- a pass ----------------------------------------------------------------

    def _pass_decision(self, phase_cfg):
        """The forecast's tiling with the halo this pass needs."""
        from gpuwm.core.streaming import _halo_for
        need = _halo_for(phase_cfg)
        if need <= int(self.decision.halo):
            return self.decision
        return replace(self.decision, halo=need, detail={
            name: value for name, value in self.decision.detail.items() if name != "balanced_window"})

    def attach_pass(self, begins, scalars, keys, clock, sampler):
        """The ordinary tile stepper on the store, with the sums among its fields."""
        from gpuwm.core import streaming
        from tilestream.harness import tile_config
        bundle, phase = self.bundle, begins.phase
        carriers, geography = keys
        run_cfg = self.pass_cfg(begins)
        # A window is built with the forecast's own schemes: a backward pass moves the state of the forecast,
        # with every species it carries, and only steps it without them.
        build_cfg = (replace(self.cfg, use_adaptive_time_step=False) if phase.backward else run_cfg)
        decision = self._pass_decision(run_cfg)
        tables = None
        if bundle.boundaries is not None:
            tables = tuple(streaming.tile_boundary_tables(
                bundle.boundaries, streaming.tile_specs(run_cfg, decision), seam="zeros"))
        make = streaming.prepared_tile_state_factory(
            bundle.template, build_cfg, tables0=None if tables is None else tables[0])

        def window(tile_cfg, **options):
            tile = make(tile_config(build_cfg, int(tile_cfg.nx), int(tile_cfg.ny)), **options)
            tile._dfi_boundary_start = self.boundary_start
            tile._dfi_diagnostics = SameRoadAsWhole()
            if phase.backward:
                nudging = getattr(tile, "_fddaobs_owner", None)
                if nudging is not None:
                    nudging.cfg = tile_config(run_cfg, int(tile_cfg.nx), int(tile_cfg.ny))
                    tile._dfi_held = {name: nudging.driver.fields[name[len("fields/"):]] for name in held}
                tile.physics = None
            sampler.allocate(tile)
            return tile

        nested = self.node is not None and self.node.parent is not None
        if nested:
            from gpuwm.core.nest_stream import make_nest_tile_hook
        rule = inventory_with_sums(streaming.streamed_store_inventory())
        store = {name: bundle.store[name] for name in carriers}
        # The boundary layer the nudging toward reports looks at, which no pass without physics moves.
        held = _NUDGING_READS if phase.backward and run_cfg.obs_nudge_opt else ()
        store.update({name: bundle.store[name] for name in held})
        for name, (like, _) in sampled_fields(bundle.template, self.cfg,
                                              save_hydrometeors=self.save_hydrometeors).items():
            key = SUM_PREFIX + name
            if key not in self.sums:
                source = bundle.store.get("state/" + like, bundle.geography.get("setup/" + like))
                self.sums[key] = self._host(source.shape, source.dtype)
            self.sums[key][...] = 0
        store.update(self.sums)
        owner = streaming.attach(
            None, run_cfg, decision, tile_state_factory=window, store=store, scalars=dict(scalars),
            geography={name: bundle.geography[name] for name in geography}, boundary_tables=tables,
            template=bundle.template, external_clock=clock, inventory_fn=rule, observe_stability=False,
            **({"tile_hook": make_nest_tile_hook(self.node)} if nested else {}))
        owner._run.pre_step_hook = sampler.before_step
        return owner

    def run_pass(self, begins, scalars, keys, *, history=None):
        """Every step of one pass, tile by tile; returns the clock it leaves and its seconds."""
        import time
        import cupy as cp
        from gpuwm.core.dfi_graph import DfiBoundaryClock, _prepare_external_clock
        from gpuwm.core.health_ledger import HealthLedger, deferring
        started = time.perf_counter()
        phase, interval = begins.phase, begins.interval
        clock = DfiBoundaryClock(interval, begins.dt)
        sampler = WindowSampler(self.cfg, begins.weights, save_hydrometeors=self.save_hydrometeors)
        owner = self.attach_pass(begins, scalars, keys, clock, sampler)
        forced = SimpleNamespace(lateral_boundaries=self.bundle.boundaries)
        driven = SimpleNamespace(physics=None if phase.backward else self.bundle.template.physics)
        cfg = owner._run.cfg
        if history is not None:
            history.begin((*interval.times(), phase.stop), phase)
        try:
            ledger = HealthLedger(label="digital filter pass")
            for index, elapsed in enumerate(interval.times()):
                if history is not None and history.due(elapsed, phase):
                    owner._run.drain()
                    history.take(elapsed, phase, self.frame_of_store(owner.scalars))
                sampler.index = index
                clock.ticks = interval.start_ticks + index * interval.step_ticks
                _prepare_external_clock(forced, clock)
                clock.prepare(index)
                owner.impose_clock(elapsed, start_offset=float(phase.start))
                with deferring(ledger):
                    owner(driven, cfg)
                if index % 16 == 15:
                    ledger.drain()
            owner._run.drain()
            ledger.drain()
            sampler.require_no_error()
            left = dict(owner.scalars)
            tiling = owner.decision.tiling_text()
        finally:
            owner._run.close()
        del owner, sampler
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
        return left, tiling, time.perf_counter() - started

    # -- a pass beside the other domains of a tree -------------------------------

    def join_tree(self, node, *, selector, backward_stop, save_hydrometeors, history):
        """This domain is one of a tree: :func:`gpuwm.core.dfi_initialization.initialize_nested_tree` leads."""
        self.node, self.cfg, self.selector = node, node.cfg.run, int(selector)
        self.save_hydrometeors, self.moist_adv_opt = bool(save_hydrometeors), self.cfg.moist_adv_dfi_opt
        self.boundary_start = min(0, backward_stop)
        self.history = history if self.cfg.dfi_write_dfi_history else None
        self.finished, self.frame = None, None

    def _view(self, *, physics):
        """The node's state again: a turn gives the template another driver, whose arrays the old view does not know.

        ``physics`` is False in a backward pass, where a domain on the card has no driver either.
        """
        from gpuwm.core.streaming import STAYS_WITH_THE_WHOLE_DOMAIN, host_store_view
        node, before = self.node, self.node.state
        view = host_store_view(self.bundle, self.cfg)
        for name, value in vars(before).items():
            if name not in STAYS_WITH_THE_WHOLE_DOMAIN and name not in vars(view):
                setattr(view, name, value)
        if not physics:
            view.physics = None
        node.state = view
        for coupler in (node.coupler, *(child.coupler for child in node.children)):
            if coupler is not None:
                coupler.rebind_state()

    def begin_in_tree(self, phase, dt, interval, weights):
        """End the pass before and begin this one on the row slabs; :meth:`cut_windows` comes next."""
        begins = SimpleNamespace(phase=phase, dt=dt, interval=interval, weights=np.asarray(weights, np.float32),
                                 sampled_again=[])
        begins.start = self.turn(self.finished, begins)
        self.finished = begins
        self._view(physics=not phase.backward)
        self.node.state.elapsed_seconds = float(phase.start)

    def cut_windows(self):
        from gpuwm.core.health_ledger import HealthLedger
        from gpuwm.core.streaming import STREAMED_SCRATCH_ATTR, publish_store
        begins, node = self.finished, self.node
        self.sampler = WindowSampler(self.cfg, begins.weights, save_hydrometeors=self.save_hydrometeors)
        self.owner = self.attach_pass(begins, *begins.start, node.clock, self.sampler)
        node.state._streamed_domain = self.owner
        publish_store(node.state, self.owner)
        setattr(node.state, STREAMED_SCRATCH_ATTR, {
            name[len("scratch/"):]: value for name, value in self.owner.store.items() if name.startswith("scratch/")})
        self.driven = SimpleNamespace(
            physics=None if begins.phase.backward else self.bundle.template.physics)
        self.ledger = HealthLedger(label=f"digital filter pass d{int(node.cfg.grid_id):02d}")
        self.seconds = 0.
        if self.history is not None:
            self.history.begin((*begins.interval.times(), begins.phase.stop), begins.phase)

    def step(self):
        """One step of the domain, each window with its sample first; the walk has set the clock."""
        import time
        from gpuwm.core.health_ledger import deferring
        from gpuwm.wrf_exact import ENABLED
        began, clock, phase = time.perf_counter(), self.node.clock, self.finished.phase
        self.sampler.index = clock.step_count
        self.sampler.times = 1 + (not ENABLED and self.finished.sampled_again[-1:] == [clock.step_count])
        self.node.state.elapsed_seconds = float(clock.elapsed_seconds_fp32)
        self.owner.impose_clock(self.node.state.elapsed_seconds, start_offset=float(phase.start))
        with deferring(self.ledger):
            self.owner(self.driven, self.owner._run.cfg)
        if clock.step_count % 16 == 15:
            self.ledger.drain()
        self.seconds += time.perf_counter() - began

    def sample_again(self):
        """The sample a call of WRF's walk ends with.

        A nest is called once for every step of its parent, and the next call
        begins with a sample of the same state.  The windows take both in one
        visit, before that step; the last one of a pass is the turn's.  Where
        the forcing between the two writes the coupled fields back (strict
        numerics), the first is taken here.
        """
        index = self.node.clock.step_count
        if index == self.finished.interval.steps:
            return
        from gpuwm.wrf_exact import ENABLED
        if ENABLED:
            self._sample_store(index)
        self.finished.sampled_again.append(index)

    def _sample_store(self, index):
        """One sample of the whole domain between two steps, a few levels at a time on the card."""
        import cupy as cp
        self.owner._run.drain()
        card, store = self.sampler._card(), self.owner.store
        for native, (model, flag) in sampled_fields(self.bundle.template, self.cfg,
                                                    save_hydrometeors=self.save_hydrometeors).items():
            source = store["state/" + ("p_perturbation" if native == "p" else model)]
            total = store[SUM_PREFIX + native]
            levels = int(source.shape[0]) if source.ndim == 3 else 1
            for first in range(0, levels, 8):
                part = slice(first, first + 8) if source.ndim == 3 else slice(None)
                held = cp.asarray(np.ascontiguousarray(source[part]))
                added = cp.asarray(np.ascontiguousarray(total[part]))
                row = cp.asarray(np.asarray([(held.data.ptr, added.data.ptr, held.size, flag)], np.uint64))
                card.accumulate(((held.size + 255) // 256, 1), (256,), (
                    row, card.weights, card.samples[index:index + 1], np.uint32(self.sampler.weights.size),
                    card.error))
                total[part] = cp.asnumpy(added)

    def frame_if_due(self):
        elapsed, phase = self.node.clock.elapsed_seconds, self.finished.phase
        if self.history is not None and self.history.due(elapsed, phase):
            self.owner._run.drain()
            self.history.take(elapsed, phase, self.frame_of_store(self.owner.scalars))

    def end_in_tree(self):
        import cupy as cp
        owner, node = self.owner, self.node
        try:
            owner._run.drain()
            self.ledger.drain()
            self.sampler.require_no_error()
            self.finished.scalars = dict(owner.scalars)
        finally:
            owner._run.close()
        held = sum(int(array.nbytes) for array in self.sums.values())
        phase, tiling = self.finished.phase, owner.decision.tiling_text()
        self.receipt = dict(coefficients=int(self.finished.weights.size), tiles=tiling, sum_bytes=held,
                            seconds=self.seconds)
        self.log(f"digital filter: d{int(node.cfg.grid_id):02d} {'backward' if phase.backward else 'forward'} pass "
                 f"{phase.start} s to {phase.stop} s in tiles ({tiling}): {self.finished.interval.steps} steps in "
                 f"{self.seconds:.1f} s, {held / 2**30:.2f} GiB of sums in main memory")
        del node.state._streamed_domain, owner
        self.owner = self.sampler = self.driven = self.ledger = None
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()

    def leave_tree(self, epoch, *, frame):
        """The filtered start in the store; the caller cuts the forecast's windows from it."""
        self.frame = {} if frame else None
        scalars, _ = self.turn(self.finished, None, epoch=epoch)
        self.bundle.scalars.clear()
        self.bundle.scalars.update(scalars)
        self.sums.clear()
        self.kept.clear()
        self.finished = None
        self._view(physics=True)
        self.node.state._dfi_filtered = True

    # -- history of the filter and the filtered input --------------------------

    def _frame_rows(self, state, book, j0, rows, south, height):
        import cupy as cp
        from gpuwm.core.severe_diagnostics import at_start
        from gpuwm.core.start_surface import fill
        from gpuwm.io.wrfout import _device_state_frame
        self._first_frame = at_start(state)
        # A row slab knows the names of the ocean's rows and not their values (_add_ocean).
        ocean = getattr(state.physics, "ocean", None)
        if ocean is not None:
            state.physics.ocean = None
        try:
            fields = fill(_device_state_frame(state, start_surface=False), state)
        finally:
            if ocean is not None:
                state.physics.ocean = ocean
        for name, value in fields.items():
            if getattr(value, "ndim", 0) >= 2 and int(value.shape[-2]) in (height, height + 1):
                self._keep(book, name, value, j0, rows, south, height)
            else:
                book.setdefault(name, cp.asnumpy(value))

    def _whole_gusts(self, book):
        """The gusts of a first frame, made on the whole frame: they read the wind of the next row,
        and a frame that brings gusts of the pass before keeps all of them."""
        if "GUST10" in book and self._first_frame:
            from gpuwm.core.severe_diagnostics import fill_start
            from gpuwm.core.start_surface import config
            book.update(fill_start(book, config(self.bundle.template.physics)))
        return book

    def frame_of_store(self, scalars):
        """The history fields of the domain as the store stands, for the filter's own history."""
        from tilestream import physics_inventory
        book = {}

        def visit(state, index, j0, rows, *, south=0, height=None, halo=0):
            height = int(rows if height is None else height)
            if index == 0:
                self._open(state, height)
            self._load(state, j0 - south, height)
            # A row slab holds no fire: its grid lies whole in the store (_add_fire).
            physics_inventory.set_carrier_scalars(state, {
                name: value for name, value in scalars.items() if not name.startswith("fire_")})
            self._frame_rows(state, book, j0, rows, south, height)

        self.walk(visit)
        self._add_fire(book, scalars)
        self._add_ocean(book)
        return self._whole_gusts(book)

    def _add_ocean(self, book):
        """The coupled ocean's rows of a history frame, which the ocean of the whole domain makes."""
        from gpuwm.ocean import windows
        ocean = windows.domain_of(self.bundle.template.physics)
        if ocean is not None:
            book.update({name[len(windows.ROWS):]: np.array(value)
                         for name, value in ocean.frame_rows(self.bundle.store.get("fields/xland")).items()})

    def _add_fire(self, book, scalars):
        """The fire's fields of a history frame: its grid lies whole in the store, and no row slab holds it."""
        template, store = self.bundle.template, self.bundle.store
        if getattr(template.physics, "fire", None) is None:
            return
        from gpuwm.io.sfire_schema import sfire_history_shapes
        from tilestream import output
        names = sfire_history_shapes(self.cfg)
        plan = output.store_frame_plan(template, store, self.cfg, extra_available=store.keys())
        plan = replace(plan, order=tuple(name for name in plan.order if name in names))
        # A backward pass steps no physics: its frames show the fire the domain was built with.
        clocks = scalars if "fire_clocks" in scalars else self.bundle.scalars
        frame = output.StoreFrame(plan, store, SimpleNamespace(
            output_statics=lambda *shape: {}, thb=(), pb=(), phb=()), self.cfg, scalars=clocks)
        book.update({name: np.array(value) for name, value in frame.fields().items()})


def filter_tree(model, legs, steppers, passes, cut):
    """Run ``passes``, the digital filter of ``model``, with the domains of ``legs`` (``{grid id: StreamedFilter}``) in tiles.

    The windows of a pass carry the sums of the filter, and a pass leaves every domain another physics driver.  So the
    windows ``steppers`` holds for the forecast are closed first, and ``cut(node, bundle)`` makes them again from the
    stores behind the filter.  The run keeps the steppers it has.
    """
    import cupy as cp
    from gpuwm.core.streaming import publish_store
    if not legs:
        return passes()
    for grid_id in legs:
        steppers[grid_id].tiled_run.close()
    cp.get_default_memory_pool().free_all_blocks()
    model._streamed_filters = legs
    try:
        passes()
    finally:
        del model._streamed_filters
    for node in model.walk_parent_first():
        leg = legs.get(int(node.cfg.grid_id))
        if leg is None:
            continue
        owner = steppers[int(node.cfg.grid_id)]
        kept = {name: getattr(owner, name) for name in (
            "_reconstruction_reservation", "_reconstruction_host_budget_bytes") if hasattr(owner, name)}
        owner.rebind_after_reconstruction(cut(node, leg.bundle), state=node.state)
        vars(owner).update(kept)
        if not getattr(owner, "ranked", False):
            publish_store(node.state, owner)


def initialize_streamed_domain(streamed, cfg, *, selector, backward_stop, forward_stop, cutoff=3600.,
                               filter_selector=7, save_hydrometeors=False, time_step=-1., moist_adv_opt=0,
                               history=None, pass_complete=None):
    """:func:`gpuwm.core.dfi_initialization.initialize_domain` for a domain in main memory.

    The same phases in the same order.  Leaves the filtered start in the
    bundle's store, geography, clock scalars and template, and returns the
    forecast's epoch and one receipt a pass.
    """
    from gpuwm.core.dfi_initialization import _interval
    from gpuwm.core.dfi_runtime import lifecycle, weights

    plan, forecast_start = lifecycle(selector, backward_stop, forward_stop)
    if not plan:
        return 0, ()
    if cfg.nested:
        raise ValueError("a nested DFI domain must be initialized with its coupled tree")
    streamed.cfg, streamed.selector = cfg, int(selector)
    streamed.save_hydrometeors, streamed.moist_adv_opt = bool(save_hydrometeors), moist_adv_opt
    streamed.boundary_start = min(0, backward_stop)
    positive_dt = float(time_step if time_step > 0 else cfg.dt)
    receipts, finished = [], None
    for phase in plan:
        dt = -positive_dt if phase.backward else positive_dt
        begins = SimpleNamespace(phase=phase, dt=dt, interval=_interval(phase.start, phase.stop, dt),
                                 weights=weights(abs(phase.stop - phase.start), dt, cutoff, filter_selector))
        scalars, keys = streamed.turn(finished, begins)
        begins.scalars, tiling, seconds = streamed.run_pass(begins, scalars, keys, history=history)
        if history is not None and history.due(phase.stop, phase):
            history.take(phase.stop, phase, streamed.frame_of_store(begins.scalars))
        if pass_complete is not None:
            pass_complete()
        held = sum(int(array.nbytes) for array in streamed.sums.values())
        streamed.log(f"digital filter: {'backward' if phase.backward else 'forward'} pass {phase.start} s to "
                     f"{phase.stop} s in tiles ({tiling}): {begins.interval.steps} steps in {seconds:.1f} s, "
                     f"{held / 2**30:.2f} GiB of sums in main memory")
        receipts.append(dict(
            backward=bool(phase.backward), start=phase.start, stop=phase.stop, dt=dt, steps=begins.interval.steps,
            reset=bool(phase.reset), coefficient_count=int(begins.weights.size), tiles=tiling,
            sum_bytes=held, seconds=seconds))
        finished = begins
    scalars, _ = streamed.turn(finished, None, epoch=forecast_start)
    bundle = streamed.bundle
    bundle.scalars.clear()
    bundle.scalars.update(scalars)
    streamed.sums.clear()
    streamed.kept.clear()
    bundle.template._dfi_receipts = receipts
    return forecast_start, tuple(receipts)

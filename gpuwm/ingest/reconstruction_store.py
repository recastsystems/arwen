"""Reserve device scratch, reconstruct windows, and publish a canonical host store.

This is a reconstruction operation, not executor admission. The route supplies
the existing initializer and physics/continuation preparer. No forecast step,
source selection, or physics selector is chosen here.
"""
from dataclasses import replace
import gc
import sys
from types import MappingProxyType

import numpy as np

from gpuwm.ocean.seaice import built_in_parts, same_in_every_part


class ReconstructionRefused(RuntimeError):
    pass


class ReconstructionReservation:
    """One private device reservation reused through reconstruction phases.

    A count can come out short. What it did not count is then taken from the card beside it, up to ``most_bytes``: what
    a limit of the user leaves it. Without such a limit the card itself is the end.
    """
    #: A nest steps in it until its next move: nothing for the rest of the run is made here (gpuwm.core.kept_on_card).
    left_at_a_move = True

    def __init__(self, budget_bytes, *, most_bytes=None):
        import cupy as cp
        if (isinstance(budget_bytes, bool) or not isinstance(budget_bytes, int)
                or budget_bytes <= 0 or budget_bytes % 512):
            raise ValueError("device reconstruction budget must be positive and 512-byte aligned")
        self.budget_bytes = budget_bytes
        self.most_bytes, self.grown_bytes = most_bytes, 0
        self.pool = cp.cuda.MemoryPool()
        self.pool.set_limit(size=budget_bytes)
        with cp.cuda.Stream.null:
            seed = self.pool.malloc(budget_bytes)
        self._pieces = [(int(seed.ptr), budget_bytes)]
        del seed

    def malloc(self, size):
        import cupy as cp
        # CuPy keeps independent free lists for each allocation stream. Route
        # every suballocation through the seeded arena. A returned block may
        # last have been used by any worker, so drain before allowing reuse.
        # This conservative path trades overlap for a strict fixed reservation.
        cp.cuda.runtime.deviceSynchronize()
        with cp.cuda.Stream.null:
            try:
                return self.pool.malloc(size)
            except cp.cuda.memory.OutOfMemoryError:
                if not self._grow(size):
                    raise
                piece = self.pool.malloc(size)
                self._pieces.append((int(piece.ptr), int(size)))
                return piece

    def _grow(self, size):
        """Whether the pool may take ``size`` bytes more than it holds; the card has the last word."""
        needed = int(self.pool.total_bytes()) + int(size) + 511
        if needed <= self.pool.get_limit() or (self.most_bytes is not None and needed > self.most_bytes):
            return False
        self.pool.set_limit(size=needed)
        if not self.grown_bytes:
            print(f"tiles: the nest that moves needs more card memory than its plan has ({self.budget_bytes / 2**30:.2f} "
                  "GiB); it goes on with what the card has free", file=sys.stderr, flush=True)
        self.grown_bytes = needed - self.budget_bytes
        return True

    def activate(self):
        import cupy as cp
        return cp.cuda.using_allocator(self.malloc)

    @property
    def pieces(self):
        """``(address, bytes)`` of the card memory this block is."""
        return tuple(self._pieces)

    def left(self):
        """Bytes of what lives in this block now: nothing once a nest has left the placement built in it."""
        return int(self.pool.used_bytes())

    def owners(self):
        """Who holds what lives in this block, by class and attribute.  It goes through every object of the process:
        for a test, or a run that is told to look (:data:`gpuwm.core.streamed_relocation.OWNERS_ENV`)."""
        return _owners(self._pieces) if self.left() else ()

    def give_back(self):
        """Return the block to the card. False while something still lives in it: ask again when that has gone.

        THE BREAKAGE: a CuPy pool that is only dropped does not free what it holds, used or not. Whoever makes a block
        for one move keeps hold of it until this has said True.
        """
        import cupy as cp
        cp.cuda.runtime.deviceSynchronize()
        self.pool.free_all_blocks()
        return not self.pool.total_bytes()


def _owners(pieces):
    """Who holds the device arrays that lie in ``pieces`` of card memory: class and attribute, nearest first."""
    import cupy as cp
    everything = gc.get_objects()
    arrays = [thing for thing in everything if issubclass(type(thing), cp.ndarray)
              and any(start <= int(thing.data.ptr) < start+size for start, size in pieces)]
    del everything
    return _holders(arrays) or ("no array that Python knows of",)


def _holders(things, reach=9, named=2):
    """The ways from ``things`` up to the ``named`` nearest objects of this package, or to a module's own table.

    One pass over the objects of the process for each step up, whatever the number of ``things``.

    THE BREAKAGE: a pass for each thing on the way, 400 at a time for every array. A nest of 105 x 90 that moved stood
    still for 76 s, and four moves took 89 to 245 s each, for one line of the log.
    """
    import types
    ours, names = ("gpuwm", "tilestream"), []
    ways, seen = {id(thing): ((), 0) for thing in things}, {id(thing) for thing in things}

    def name(steps):
        if steps not in names:
            names.append(steps)

    for _ in range(reach):
        if not things:
            break
        above, above_ways, carried = [], {}, set()
        hidden = {id(things), id(above), id(names), id(ways), id(above_ways)}
        for holder in gc.get_referrers(*things):
            if id(holder) in seen or id(holder) in hidden or isinstance(holder, types.FrameType):
                continue
            seen.add(id(holder))
            kind, key = type(holder), ""
            if isinstance(holder, dict):
                key, held = next(((str(k)[:48], v) for k, v in list(holder.items()) if id(v) in ways), ("", None))
            else:
                held = next((thing for thing in gc.get_referents(holder) if id(thing) in ways), None)
            way, count = ways.get(id(held), ((), 0))
            carried.add(id(held))
            if isinstance(holder, dict):
                if "__name__" in holder and "__spec__" in holder:
                    name(" < ".join((*way, f"{holder['__name__']}.{key}")))
                    continue
                way = (*way, f"[{key}]") if key else way
            elif isinstance(holder, types.FunctionType) and str(holder.__module__).split(".")[0] in ours:
                name(" < ".join((*way, f"{holder.__module__}.{holder.__qualname__}")))
                continue
            elif kind.__module__.split(".")[0] in ours:
                fields = getattr(holder, "__dict__", {})
                if fields is held and way:
                    way, key = way[:-1], way[-1][1:-1]
                else:
                    key = next((k for k, value in list(fields.items()) if value is held), "")
                way, count = (*way, f"{kind.__name__}.{key}" if key else kind.__name__), count+1
                if count == named:
                    name(" < ".join(way))
                    continue
            above.append(holder)
            above_ways[id(holder)] = way, count
        for thing, (way, count) in ways.items():
            if count and thing not in carried:
                name(" < ".join(way))
        things, ways = above, above_ways
    for way, count in ways.values():
        if count:
            name(" < ".join(way))
    # A way that another one goes on from is not a second holder.
    names = [one for one in names if not any(other.startswith(one + " < ") for other in names)]
    return tuple(names) or (("an object without a name in this package",) if seen else ())


def allocate_store(inventories, cfg, *, ny, nx, host_budget_bytes):
    """Empty ``(carriers, geography)`` arrays of the whole domain in main memory.

    ``inventories`` are the two inventories of one ``ny`` by ``nx`` piece of it.
    """
    from tilestream import hoststore
    from tilestream.gather import transfer_empty
    from tilestream.host_rows import backing_shape, enabled, logical

    padded = enabled(cfg)

    def physical(spec, carriers):
        shape = spec.shape(cfg.nz, cfg.ny, cfg.nx)
        if (not padded or not carriers or spec.fixed_shape is not None
                or spec.name.startswith("fire/")):
            return shape
        return backing_shape(shape, spec.dtype, cfg.ny, cfg.nx)

    manifests = [hoststore.manifest_from_arrays(inventory, cfg.nz, ny, nx, square_slab=True)
                 for inventory in inventories]
    planned = sum(int(np.prod(physical(spec, index == 0))) * np.dtype(spec.dtype).itemsize
                  for index, entries in enumerate(manifests) for spec in entries)
    mixed = hoststore.check_allocatable(
        planned, budget_bytes=host_budget_bytes, allow_pageable=True)
    allocate = transfer_empty if mixed else hoststore.alloc_pinned_array
    return tuple({
        spec.name: logical(allocate(physical(spec, index == 0), spec.dtype),
                           spec.shape(cfg.nz, cfg.ny, cfg.nx))
        for spec in entries} for index, entries in enumerate(manifests))


@built_in_parts
def store_from_reconstruction(initializer, domain, parent, *, rows_per_slab,
                              device_budget_bytes, host_budget_bytes,
                              prepare=None, inventory_fn=None, reservation=None):
    """Build the ordinary streaming store without a full child device state.

    Reserve the entire device working budget before calling the initializer.
    CuPy default-allocator array construction uses this private bounded pool.
    Explicit scheme-owned pools and preallocated shared workspaces are outside
    this reservation and remain the route planner's separate obligation.
    Exceeding this reservation fails before a store is returned; no live node
    or old canonical store is mutated here.

    ``prepare(initialized, slab_domain, window)`` must attach the route's real
    physics and continuation data before harvesting. It receives the original
    domain-coordinate window; it must not derive global decisions (e.g. season)
    from a slab center. A caller preparing only atmospheric state may omit it,
    but that does not make the result a physics-ready forecast.
    """
    import cupy as cp
    from tilestream import hoststore
    from tilestream.driver import geography_inventory
    from tilestream.host_rows import storage_bytes
    from tilestream.physics_inventory import carrier_scalars
    from gpuwm.config import piece_of
    from gpuwm.core.grid import BaseState
    from gpuwm.core.streaming import prime_lazy_carriers, streamed_store_inventory
    from gpuwm.ingest.prepared_store import (
        PreparedStore, _hold_domain_carrier, _plan_slabs, _scatter_rows, _seam_disagreement)

    cfg = domain.run
    reservation = (ReconstructionReservation(device_budget_bytes)
                   if reservation is None else reservation)
    if not isinstance(reservation, ReconstructionReservation) or reservation.budget_bytes != device_budget_bytes:
        raise ValueError("reconstruction reservation must match the declared device budget")
    slabs = _plan_slabs(int(cfg.ny), int(rows_per_slab))
    from gpuwm.core.wind_windows import Place
    from gpuwm.fddaobs import forecast as observations
    reports = observations.ComingInParts.of(cfg)   # read once, with the domain's corner in the first slab
    # A nest that moves over a coupled ocean reads its parent's: one reader for the domain, not one for each slab.
    from gpuwm.ocean import windows as ocean_windows
    sea = ocean_windows.parent_sea(cfg)
    pool = reservation.pool
    inventory_fn = inventory_fn or streamed_store_inventory()
    stores = ({}, {})
    manifest = None
    scalars = None
    template = None
    last = None
    peak_live = 0
    try:
        with reservation.activate():
            for index, (j0, rows) in enumerate(slabs):
                window = (slice(j0, j0+rows), slice(0, int(cfg.nx)))
                slab_domain = replace(domain, run=piece_of(cfg, ny=rows))
                place = Place.rows(j0, rows, int(cfg.nx))
                with observations.within(reports, place), ocean_windows.within(sea, place):
                    initialized = initializer(domain, parent, window=window)
                    if prepare is not None:
                        prepare(initialized, slab_domain, window)
                state = initialized.state
                prime_lazy_carriers(state, slab_domain.run)
                current_scalars = carrier_scalars(state)
                if scalars is None:
                    scalars = current_scalars
                elif current_scalars != scalars:
                    raise ReconstructionRefused("reconstruction scalar carriers differ between slabs")
                inventories = (inventory_fn(state, None), geography_inventory(state))
                if manifest is None:
                    manifest = [hoststore.manifest_from_arrays(inv, cfg.nz, rows, cfg.nx, square_slab=True)
                                for inv in inventories]
                    stores = allocate_store(inventories, cfg, ny=rows, nx=int(cfg.nx),
                                            host_budget_bytes=host_budget_bytes)
                for store, inv, entries in zip(stores, inventories, manifest):
                    same_in_every_part(store, inv, f"slab {index}")
                    if set(store) != set(inv):
                        raise ReconstructionRefused("reconstruction carrier manifest changed between slabs: "
                                                    + ", ".join(sorted(set(store) ^ set(inv))[:12]))
                    for spec in entries:
                        name = spec.name
                        value = inv[name]
                        if spec.fixed_shape is not None:
                            _hold_domain_carrier(store[name], value, name, index)
                            continue
                        host = cp.asnumpy(value) if isinstance(value, cp.ndarray) else np.asarray(value)
                        if _seam_disagreement(store[name], host, j0, rows):
                            raise ReconstructionRefused(f"reconstruction shared-face mismatch: {name}")
                        _scatter_rows(store[name], host, j0)
                cp.cuda.runtime.deviceSynchronize()
                peak_live = max(peak_live, int(pool.used_bytes()))
                if index == len(slabs)-1:
                    template, last = state, initialized
                del inventories, inv, state, initialized, value
                gc.collect()
        geo = stores[1]
        def setup(name):
            value = geo.get("setup/"+name)
            if value is not None:
                return value
            value = getattr(template, name)
            return cp.asnumpy(value) if isinstance(value, cp.ndarray) else value
        base = BaseState(mub=setup("mub2d") if cfg.terrain_opt else float(template.mub),
                         p_top=float(template.p_top), pb=setup("pb"), alb=setup("alb"),
                         thb=setup("thb"), phb=setup("phb"),
                         terrain_z=setup("ht") if cfg.terrain_opt else None)
        return PreparedStore(
            store=stores[0], geography=geo, scalars=scalars, template=template,
            coord=last.coord, base=base, boundaries=None, missing=(),
            receipt=MappingProxyType({
                "schema": "gpuwm-reconstruction-store-v1", "slabs": len(slabs),
                "rows_per_slab": int(rows_per_slab),
                "device_reservation_bytes": device_budget_bytes,
                "retained_pool_bytes": int(pool.total_bytes()),
                "observed_live_bytes_at_slab_boundaries": peak_live,
                "store_bytes": sum(storage_bytes(a) for a in stores[0].values()),
                "geography_bytes": sum(a.nbytes for a in geo.values()),
                "physics_preparer_supplied": prepare is not None,
                "reservation_scope": "default-allocator reconstruction; shared and independent scheme pools excluded",
            }))
    except BaseException as error:
        try:
            cp.cuda.runtime.deviceSynchronize()
        except BaseException as cleanup_error:
            error.add_note(f"reconstruction drain also failed: {cleanup_error}")
        raise


def rederive_reconstructed_store(bundle, cfg, *, reservation, tile_nx, tile_ny):
    """Apply the existing post-transplant EOS/RK/held-rate operations in tiles.

    A one-cell halo serves the ordinary A-grid-to-face rate coupling. This
    operation advances no forecast clock and invokes no physics producer.
    Prognostics and raw held rates are unchanged, so completed diagnostic
    writes cannot contaminate the next tile's reconstruction inputs.
    """
    import cupy as cp
    from gpuwm.core.diagnostics import update_diagnostics
    from gpuwm.core.streaming import prepared_tile_state_factory, streamed_store_inventory
    from gpuwm.ingest.nest_init import seed_rk_time_t_copies
    from tilestream import gather, harness, spec
    from tilestream.driver import geography_inventory, geography_scalars, _pin_scheme_geography
    from tilestream.global_inventory import global_keys
    from tilestream.physics_inventory import set_carrier_scalars

    if not isinstance(reservation, ReconstructionReservation):
        raise TypeError("post-transplant reconstruction requires its device reservation")
    plans = spec.plan_tiles(nx=cfg.nx, ny=cfg.ny, tile_nx=tile_nx,
                           tile_ny=tile_ny, halo=1, periodic=False)
    take = streamed_store_inventory()
    # Recoupling updates spatial fields only. Keep domain clocks in the store.
    domain_keys = global_keys(bundle.store)
    factory = prepared_tile_state_factory(bundle.template, cfg, warmup=0)
    tile_cfg = harness.tile_config(cfg, plans[0].cnx, plans[0].cny)
    peak = 0
    try:
        with reservation.activate():
            tile = factory(tile_cfg)
            _pin_scheme_geography(tile)
            for name, value in geography_scalars(bundle.geography).items():
                setattr(tile, name, value)
            for window in plans:
                gather.gather_tile(bundle.store, tile, window, inventory_fn=take, nz=cfg.nz,
                                   global_keys=domain_keys)
                gather.gather_tile(bundle.geography, tile, window,
                                   inventory_fn=geography_inventory, nz=cfg.nz)
                set_carrier_scalars(tile, bundle.scalars)
                update_diagnostics(tile, cfg.hypsometric_opt)
                seeded = seed_rk_time_t_copies(tile, preserve_thermal=True)
                driver = getattr(tile, "physics", None)
                if driver is not None:
                    driver.recouple_after_relocation(tile, tile_cfg)
                if set(take(tile)) != set(bundle.store):
                    raise ReconstructionRefused("post-transplant recoupling changed the canonical carrier set")
                gather.scatter_tile(tile, bundle.store, window, inventory_fn=take, nz=cfg.nz,
                                    global_keys=domain_keys)
                cp.cuda.runtime.deviceSynchronize()
                peak = max(peak, int(reservation.pool.used_bytes()))
            del tile
            gc.collect()
        return {"operation": "bounded existing EOS, RK reseed, and held-physics recoupling",
                "tiles": len(plans), "halo": 1, "rk_seeded": list(seeded),
                "forecast_steps": 0, "device_reservation_bytes": reservation.budget_bytes,
                "observed_live_bytes_at_tile_boundaries": peak}
    except BaseException as error:
        try:
            cp.cuda.runtime.deviceSynchronize()
        except BaseException as cleanup_error:
            error.add_note(f"post-transplant reconstruction drain also failed: {cleanup_error}")
        raise

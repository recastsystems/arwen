"""Bounded allocation lifecycle for the common child-relocation primitive.

This supplies construction/ownership operations. Placement admissibility,
alignment, overlap transplant, relocation records and subtree ordering remain
owned by nest_relocation.relocate_child.
"""
from copy import copy
from types import SimpleNamespace
import gc

import numpy as np

#: Set to 1, a move that leaves something behind names who holds it: seconds a move, for looking into a fault.
OWNERS_ENV = "GPUWM_MOVE_OWNERS"


def mark_reconstruction_nodes(nodes, exp):
    """Give reporting and execution the same moving-subtree capacity scope.

    The moving-subtree ROOTS are not recomputed here.  They are the union
    :func:`gpuwm.static.corridor.moving_grid_ids` already answers for the
    corridor authority -- per-domain ``[[domain]].follow`` movers, the
    tree-level ``[relocation]`` follower when it has a follow source, and
    the ``[relocation.containment]`` ancestor that slides to keep the
    mover inside.  ONE set: the capacity scope and the statics corridor
    must agree about which children move, and two unions that happen to
    match today are two unions that stop matching the first time one of
    them learns about a new kind of mover.
    """
    if exp is None:
        return
    from gpuwm.static.corridor import moving_grid_ids

    roots = moving_grid_ids(exp)
    for node in nodes:
        ancestor, node._tile_ledger_exp = node, exp
        while ancestor is not None:
            if int(ancestor.cfg.grid_id) in roots:
                node._streamed_reconstruction_required = True
                node._reconstruction_p_top = float(exp.vertical.p_top)
                break
            ancestor = getattr(ancestor, "parent", None)
    # A nest that waits for its birth is built the same way when it runs in
    # windows (gpuwm.ingest.streamed_spawn), whether or not it moves later.
    from gpuwm.experiment import dormant_domain_ids
    waiting = set(dormant_domain_ids(exp))
    for node in nodes:
        if int(node.cfg.grid_id) in waiting:
            node._born_in_windows = True
            node._reconstruction_p_top = float(exp.vertical.p_top)


def reconstruction_claim(node, decision, options):
    """The tile owner plus its one retained reconstruction slab, in bytes."""
    from gpuwm.core.streaming import radiation_footprint, window_cells
    cfg = node.cfg.run
    cells = window_cells(cfg, decision) * int(cfg.nz)
    fp = radiation_footprint(cfg, options)
    transient = _radiation_transient(cfg, fp, cells//int(cfg.nz), node._reconstruction_p_top)
    # A slab contains no more horizontal cells than one compute window.
    # Its full inventory remains as metadata beside the live tile owner.
    cap = int(np.ceil((fp.marginal_bytes(cells, int(decision.nbuffers)+1)+transient)/512))*512
    live = _live_bytes(node, decision, cells//int(cfg.nz))
    if live is not None:
        cap = min(cap, int(np.ceil(live/512))*512)
    decision.detail["reconstruction_default_allocator_bytes"] = cap
    decision.detail["reconstruction_radiation_call_bytes"] = transient
    return cap


def _ledger(node):
    """The ledger of blocks of one domain as a main domain in tiles, or None where it does not cover the suite."""
    exp = getattr(node, "_tile_ledger_exp", None)
    if exp is None:
        return None
    held = getattr(node, "_tile_ledger", None)
    if held is None or held[0] is not exp:
        from dataclasses import replace
        from gpuwm.core.preflight import MEASURED_LOCAL_MEMORY_PROFILE
        from gpuwm.core.prepared_tile_memory import PreparedTileMemory
        from gpuwm.core.streaming import StreamingOptions
        dc, options = node.cfg, StreamingOptions(mode="on")
        # Its windows take the steps of a main domain's; its edges come with the corridor, which is priced beside this.
        alone = replace(dc, grid_id=1, parent_id=0, spawn=None, retire=None, rearm=None, follow=None,
                        run=replace(dc.run, specified=True, nested=False))
        held = node._tile_ledger = exp, PreparedTileMemory(
            replace(exp, domains=(alone,), tiles=options), MEASURED_LOCAL_MEMORY_PROFILE, 1, options=options), {}
    return held[1] if held[1].root_route else None


def _windows(model, dc, decision):
    """(x, y) cells of a window, and what the windows of a domain hold in the pool with all that is kept beside them."""
    nx, ny, nz = int(dc.run.nx), int(dc.run.ny), int(dc.run.nz)
    window = (min(nx, int(decision.tile_nx)+2*int(decision.halo)), min(ny, int(decision.tile_ny)+2*int(decision.halo)))
    terms = model.terms(window[0]*window[1]*nz, int(decision.nbuffers), window)
    return window, terms["buffers_bytes"] + sum(size for name, size in terms.items() if name in LIVE_ROWS)


def windows_at_rest_bytes(node, decision):
    """What the windows of a domain that stands still hold at most, block by block, or None where no ledger covers it."""
    from gpuwm.core.root_tile_price import held_bytes
    model = _ledger(node)
    return None if model is None else held_bytes(model, _windows(model, node.cfg, decision)[1], int(decision.nbuffers))


def _live_bytes(node, decision, columns):
    """What the windows of a moving nest and the one slab it keeps hold at most, block by block, or None.

    THE BREAKAGE: every window, and the slab as one more, was charged what a whole domain of as many cells takes, with a
    radiation call on top. A nest of 150 x 132 x 49 with one window of 86 x 80 on the card reserved 5,472 MiB and used
    856, so a card of 10 GiB refused the nest. None where the ledger of a main domain in tiles does not cover the suite.
    """
    model, dc = _ledger(node), node.cfg
    if model is None:
        return None
    # Kept beside the ledger: a plan asks for the same windows again and again, and this is half of the time it takes.
    known, windows = node._tile_ledger[2], (decision.tile_nx, decision.tile_ny, decision.halo, decision.nbuffers, columns)
    if windows not in known:
        known[windows] = _priced_live_bytes(node, model, dc, decision, columns)
    return known[windows]


def _priced_live_bytes(node, model, dc, decision, columns):
    from gpuwm.core import root_tile_price as ledger
    from gpuwm.core.uh_diag import declared_tracker_slots
    nx, ny, nbuffers = int(dc.run.nx), int(dc.run.ny), int(decision.nbuffers)
    window, own = _windows(model, dc, decision)
    slab = sum(item.nbytes for item in ledger.itemize(model, nx, max(8, min(ny, columns//nx))).items
               if item.category in ("state", "physics", "lbc"))
    followers = len(declared_tracker_slots(node._tile_ledger_exp).get(int(dc.grid_id), ()))
    return ledger.held_bytes(model, own + slab
                             + 4*followers*(nbuffers*window[0]*window[1] + columns), nbuffers)


#: What a domain in tiles has in the pool beside its buffers. Context, kernels and their stack are not in the reservation.
LIVE_ROWS = frozenset("fixed/%s_bytes" % name for name in (
    "template_resident", "forcing_bank", "packed_forcing", "neighbour_strips", "window_bands", "pbl_tendency", "k_tables",
    "second_k_tables", "physics_tables", "single_tables", "packing"))


def _radiation_transient(cfg, footprint, columns, p_top):
    """What one radiation call takes on top of a slab of that many columns."""
    from gpuwm.config import radiation_scheme_ids
    from gpuwm.physics_compat import rrtmg_variant, RRTMG_VARIANT_LEGACY
    lw, sw = radiation_scheme_ids(cfg)
    if 4 in (lw, sw) and rrtmg_variant(cfg) == RRTMG_VARIANT_LEGACY:
        from gpuwm.core.rrtmg_legacy import legacy_radiation_vram_bytes
        return legacy_radiation_vram_bytes(ncol=columns, nz=cfg.nz, p_top=p_top, column_chunk=None,
                                           longwave=lw == 4, shortwave=sw == 4)
    return int(footprint.radiation_transient_bytes)


def wire_reconstruction_runner(runner):
    """Use the allocation reservation admitted with each live moving store."""
    def factory(node, *, initializer, preparer):
        from gpuwm.core.streaming import StreamingRefused
        stream = getattr(node.state, "_streamed_domain", None)
        if getattr(stream, "ranked", False):
            return RankedChildReconstruction(stream, node, initializer=initializer, preparer=preparer)
        reservation = getattr(stream, "_reconstruction_reservation", None)
        if reservation is None:
            raise StreamingRefused("moving host store has no admitted reconstruction reservation")
        return StreamedChildReconstruction(
            stream, initializer=initializer, preparer=preparer,
            device_budget_bytes=reservation.budget_bytes,
            host_budget_bytes=int(stream._reconstruction_host_budget_bytes))
    runner.streamed_reconstruction_factory = factory
    reground = getattr(runner, "reground_descendant", None)
    if reground is not None:
        reground.streamed_reconstruction_factory = factory
    return runner


def canonical_parent_node(parent_node):
    """``parent_node`` as a nest may be interpolated from, streamed or resident.

    A resident parent is itself.  A streamed parent's live state is its host
    store, so a copy of the node carries a full-domain host view of it
    (:class:`gpuwm.core.streamed_state.CanonicalStoreState`): the SINT stages
    only the donors a window reads.  A relocated nest and a met_em nest born
    mid-run both read their parent through this.
    """
    parent_stream = getattr(parent_node.state, "_streamed_domain", None)
    if parent_stream is None:
        return parent_node
    parent = copy(parent_node)
    template = parent_stream.template if parent_stream.template is not None else parent_node.state
    parent.state = StreamedChildReconstruction._facade(
        template, parent_node.cfg.run, parent_stream.read_store(),
        parent_stream._geography, parent_stream.scalars)
    return parent


class StreamedChildReconstruction:
    def __init__(self, stream, *, initializer, preparer, device_budget_bytes,
                 host_budget_bytes, rows_per_slab=None):
        from gpuwm.core.streaming import StreamingRefused
        if not callable(getattr(initializer, "prepare_footprint", None)):
            raise StreamingRefused("streamed relocation requires footprint-aware real reconstruction")
        if not callable(getattr(preparer, "prepare_windows", None)):
            raise StreamingRefused("streamed relocation requires global continuation window preparation")
        if stream.decision.store != "host":
            raise StreamingRefused("bounded relocation requires a canonical host store")
        self.stream, self.initializer, self.preparer = stream, initializer, preparer
        self.device_budget_bytes = int(device_budget_bytes)
        self.host_budget_bytes = int(host_budget_bytes)
        self.rows_per_slab = rows_per_slab
        self.bundle = self._outgoing = None
        # Read here, while the outgoing owner is open: closing it drops its
        # store.  The planning view names a split domain's planes without
        # gathering them.
        from gpuwm.core.signal_looks import FILE_ECHO_SLOT
        from gpuwm.core.uh_diag import UH_FOLLOW_WINDOW_PREFIX
        planned = getattr(stream, "_planning_store", None)
        held = planned() if callable(planned) else getattr(stream, "store", None)
        self.follower_windows = tuple(sorted(
            name[len("scratch/"):] for name in held or ()
            if name.startswith("scratch/" + UH_FOLLOW_WINDOW_PREFIX) or name == "scratch/" + FILE_ECHO_SLOT))
        self.reservation = getattr(stream, "_reconstruction_reservation", None)
        if self.reservation is not None and self.reservation.budget_bytes != self.device_budget_bytes:
            raise StreamingRefused("repeated relocation must reuse its admitted device reservation")
        self.rk_seeds = ()

    @staticmethod
    def state_digest(state):
        from gpuwm.ensemble.state_sha import hash_state_arrays, live_state_sha256, serialized_state_attrs
        stream = getattr(state, "_streamed_domain", None)
        if stream is None:
            return live_state_sha256(state)
        store = stream.read_store()
        return hash_state_arrays((name, store[f"state/{name}"])
                                 for name in serialized_state_attrs() if f"state/{name}" in store)

    @staticmethod
    def _facade(template, cfg, store, geography, scalars, *, scratch_allocator=None):
        from gpuwm.core.streamed_state import CanonicalStoreState
        from gpuwm.core.streaming import streamed_store_inventory
        from tilestream.driver import geography_inventory
        return CanonicalStoreState(template, cfg, store=store, geography=geography,
            scalars=scalars, inventory=streamed_store_inventory()(template),
            geography_inventory=geography_inventory(template), scratch_allocator=scratch_allocator)

    def capture_source(self, node):
        from gpuwm.core.nest_relocation import HostStateSnapshot, relocatable_attrs, _DONOR_ALIGNMENT_FIELDS
        template = self.stream.template if self.stream.template is not None else node.state
        facade = self._facade(template, node.cfg.run, self.stream.store,
                              self.stream._geography, self.stream.scalars)
        # With moist theta the outgoing nest's t_1 (thp0) moves too, as for a
        # nest held whole: the next step converts its physics heating with it.
        thermal = SimpleNamespace(use_theta_m=getattr(node.cfg.run, "use_theta_m", 0))
        fields = {name: getattr(facade, name) for name in tuple(relocatable_attrs(thermal))+_DONOR_ALIGNMENT_FIELDS
                  if getattr(facade, name, None) is not None}
        # Borrow the immutable outgoing host arrays. This object outlives the
        # closed tile owner, and no operation writes its carrier store.
        return HostStateSnapshot(fields, pinned=True, prepared_base=getattr(
            node.state, "_setup_feedback_base", None))

    def release_outgoing(self, node):
        from gpuwm.core.kept_on_card import leave
        from gpuwm.core.nest_relocation import release_state_arrays
        from gpuwm.core.streamed_state import CanonicalStoreState
        from gpuwm.core.streaming import release_stability
        ledger = getattr(self.stream.tiled_run, "step_ledger", None)
        if ledger is not None:
            # THE BREAKAGE: with one buffer the windows tell their checks to the domain's own ledger. It is read one
            # step later and goes on after this place, so it kept the arrays of the last step, and with them the block.
            ledger.drain()
        self.stream.tiled_run.close()
        self._outgoing = node.state
        if isinstance(node.state, CanonicalStoreState):
            node.state._scratch.clear()
            node.state._view_cache.clear()
            node.state._template_metadata = None
            node.state._scratch_allocator = None
            released = {"canonical_host_state": True}
        else:
            released = release_state_arrays(node.state)
            node.state._scratch.clear()
        for name in ("_lateral_boundary_device", "_lateral_boundary_binding"):
            if name in vars(node.state):
                setattr(node.state, name, None)
        self.stream._template = None
        record = self.stream._start_record
        if getattr(record, "template", None) is not None:
            # The run's record of this nest gets the new slab in move_start_record. THE BREAKAGE: until then it held the one
            # before, 164 MiB for a nest of 300 x 300, and with it the whole block the last move was built in.
            vars(record)["template"] = None
        self.stream._frame = self.stream._setup = self.stream._statics_setup = None
        release_stability(self.stream)
        # Retire donor-device bindings as well as rolling tables. Geometry is
        # rebuilt by the common commit after the new placement is installed.
        node.coupler.let_tables_go()
        node.coupler.registrations = node.coupler._build_registrations()
        node.coupler._geometry_bound = False
        node.coupler._last_tables = None
        node.coupler._prepared_feedback = None
        gc.collect()
        leave([piece for block in self._blocks_left() for piece in block.pieces])
        self._tell_what_is_left(node)
        return {"tile_owner_closed": True, "state": released}

    def _tell_what_is_left(self, node):
        """One line where something of the placement the nest has left still lives in the block it was built in.

        The least of it keeps the whole block: a run in which it grows at each move ends for want of memory, moves
        after the one that began it.  Who holds it is looked for only where :data:`OWNERS_ENV` asks.
        """
        import os
        blocks = self._blocks_left()
        left = [block.left() for block in blocks]
        self.left_behind, self.left_owners = sum(left), ()
        if self.left_behind:
            import sys
            held = ""
            if os.environ.get(OWNERS_ENV, "").strip().lower() in ("1", "true", "yes", "on"):
                self.left_owners = tuple(dict.fromkeys(name for block in blocks for name in block.owners()))
                held = f", held by {'; '.join(self.left_owners)}"
            kept = sum(block.pool.total_bytes() for block, size in zip(blocks, left) if size)
            print(f"nest move: {self.left_behind/1024:.0f} KiB of a place d{int(node.cfg.grid_id):02d} has left stay on "
                  f"the card{held}, and with them the {kept/2**30:.2f} GiB they lie in", file=sys.stderr, flush=True)

    def _blocks_left(self):
        return [] if self.reservation is None else [self.reservation]

    def _scratch_home(self):
        """Where the tables and strips of the new place's coupler are kept: a context to allocate them in."""
        return self.reservation.activate

    def initialize(self, new_dc, parent_node, *, new_placement=False):
        import cupy as cp
        from gpuwm.core.nest_relocation import new_placement_initializer
        from gpuwm.ingest.reconstruction_store import ReconstructionReservation, store_from_reconstruction
        parent = canonical_parent_node(parent_node)
        footprint = self.initializer.prepare_footprint(new_dc, parent)
        prepare = self.preparer.prepare_windows(new_dc, parent, footprint)
        # The windows of the followers nested on this domain, as at its first
        # build: a store's planes are fixed by what its slabs carry.
        windows = self.follower_windows

        def prepare_slab(initialized, slab_domain, window):
            prepare(initialized, slab_domain, window)
            for slot in windows:
                initialized.state.scratch(
                    (int(slab_domain.run.ny), int(slab_domain.run.nx)), slot)
        # A move with no overlap builds each slab by the initializer's
        # nest-birth form (relocate_child's new placement).
        build = (new_placement_initializer(self.initializer) if new_placement
                 else self.initializer)
        if self.reservation is None:
            self.reservation = ReconstructionReservation(self.device_budget_bytes)
        decision = self.stream.decision
        from gpuwm.core.streaming import window_cells
        cells = window_cells(new_dc.run, decision)
        rows = (max(1, min(int(new_dc.run.ny), cells//int(new_dc.run.nx)))
                if self.rows_per_slab is None else int(self.rows_per_slab))
        self.bundle = store_from_reconstruction(
            lambda dc, node, **kw: build(dc, node, footprint=footprint, **kw),
            new_dc, parent, rows_per_slab=rows,
            device_budget_bytes=self.device_budget_bytes, host_budget_bytes=self.host_budget_bytes,
            prepare=prepare_slab, reservation=self.reservation)
        from gpuwm.core.nest_accumulation import install
        install(self.bundle.template, prepare.precipitation_archive)
        home = self._scratch_home()
        def scratch(shape, slot, dtype=None):
            with home():
                return cp.zeros(shape, dtype=np.float32 if dtype is None else dtype)
        state = self._facade(self.bundle.template, new_dc.run, self.bundle.store,
                             self.bundle.geography, self.bundle.scalars, scratch_allocator=scratch)
        self.new_dc = new_dc
        return SimpleNamespace(state=state, grid=footprint.grid, static_fields=footprint.static_fields,
                               preprocess_receipt=dict(self.bundle.receipt))

    def post_transplant(self, *, source_state, target_state, plan):
        from gpuwm.ingest.reconstruction_store import rederive_reconstructed_store
        from gpuwm.ingest.relocation_init import relocation_base_changed_cells
        changed = relocation_base_changed_cells(source_state, target_state, plan)
        cfg = self.new_dc.run
        tile_nx, tile_ny = self._rederive_tile(cfg)
        receipt = rederive_reconstructed_store(self.bundle, cfg, reservation=self.reservation,
                                               tile_nx=tile_nx, tile_ny=tile_ny)
        self.rk_seeds = tuple(receipt["rk_seeded"])
        target_state._relocation_held_physics_recoupled = True
        return {**receipt, "base_changed_cells": changed, "diagnostics_rederived": True,
                "perturbation_carry": "bitwise; totals resplit against the rebuilt base"}

    def _rederive_tile(self, cfg):
        decision = self.stream.decision
        return min(int(decision.tile_nx), cfg.nx-2), min(int(decision.tile_ny), cfg.ny-2)

    def commit(self, node):
        from gpuwm.core.streaming import store_domain_builder
        record = self._release_first()
        with self.reservation.activate():
            replacement = store_domain_builder(self.bundle, node=node, clock=node.clock)(
                None, node.cfg.run, self.stream.decision)
        self._install(replacement, node, record)
        self.stream._reconstruction_reservation = self.reservation
        self.bundle = None

    def _release_first(self):
        """The old placement's store goes before the new windows are made; the run's record of the nest comes back."""
        from gpuwm.core.streaming import release_outgoing_store, release_store_view
        record = self.stream._start_record
        release_outgoing_store(self.stream)
        release_store_view(self._outgoing)
        self._outgoing = None
        return record

    def _install(self, replacement, node, record):
        from gpuwm.core.streaming import move_start_record
        self.stream.rebind_after_reconstruction(replacement, state=node.state)
        if record is not None:
            move_start_record(record, self.bundle)
            self.stream._start_record = record


#: The fewest rows a split nest's move builds at a time.
LEAST_ROWS = 8
#: Constants and one-dimensional columns beside the slabs of a move.
MOVE_BLOCK_FIXED_BYTES = 32 * 2**20


def ranked_reconstruction_price(cfg, window_columns, *, rows=None):
    """``(rows per slab, bytes)`` of the block a split nest is built again in on the first card, asked for in one piece.

    The nest is built again in row slabs of a quarter of one rank's window, and of no more than 65536 columns.  The
    last slab stays as the domain's template until the next move: the block holds that one, the slab or the tile in
    work, and as much again for what the interpolation works in.  ``rows`` prices thinner slabs.

    THE BREAKAGE: the slabs were priced as buffers that step, a GiB of step memory each, with a radiation call on top.
    A move steps nothing and calls no radiation.  A nest of 150 x 132 x 49 asked for 5.06 GiB and used 0.05.
    """
    from gpuwm.core.streaming import radiation_footprint
    nx, ny, nz = int(cfg.nx), int(cfg.ny), int(cfg.nz)
    if rows is None:
        rows = max(min(LEAST_ROWS, ny), min(ny, int(window_columns)//4//nx, 65536//nx))
    slab = float(radiation_footprint(cfg).store_bytes_per_cell) * (nx+2) * (rows+2) * nz
    return rows, int(np.ceil((3*slab + MOVE_BLOCK_FIXED_BYTES)/512))*512


def move_table_bytes(dc, parent):
    """The nest coupler's tables and boundary strips on the first card, which outlive the block of a move."""
    from gpuwm.core.preflight import nest_slot_shapes
    return 4*sum(int(np.prod(shape)) for shape in nest_slot_shapes(dc, int(dc.run.spec_bdy_width), parent).values())


class RankedChildReconstruction(StreamedChildReconstruction):
    """The move of a nest split over cards: its slabs are cut again from the store built at the new placement.

    BREAKAGE THIS PREVENTS: a move that rebuilt the nest and left its ranks alone kept them stepping the old
    position, so a split run refused every moving or following nest.
    """

    def __init__(self, stream, node, *, initializer, preparer):
        import cupy as cp
        self._window_columns = max(spec.cnx*spec.cny for spec in stream.tiled_run.specs)
        self._allocator = cp.cuda.get_allocator()
        rows, budget = ranked_reconstruction_price(node.cfg.run, self._window_columns)
        held = (*stream._planning_store().values(), *(stream._geography or {}).values())
        super().__init__(stream, initializer=initializer, preparer=preparer, device_budget_bytes=budget,
                         host_budget_bytes=2*sum(int(getattr(value, "nbytes", 0)) for value in held),
                         rows_per_slab=rows)
        run = stream.tiled_run
        self.options = run.options
        self.limits = dict(snapshot_limits=run._snapshot_limits, mynn_column_chunks=run._mynn_column_chunks)
        self.cards = tuple(dict.fromkeys(run.devices))

    def release_outgoing(self, node):
        released = super().release_outgoing(node)
        self.stream._move_blocks = [block for block in self._blocks_left() if not block.give_back()]
        self.reservation = None
        self._free_cards()
        self._cut_to_free(node)
        return released

    def _blocks_left(self):
        return [*getattr(self.stream, "_move_blocks", ()), *super()._blocks_left()]

    def _scratch_home(self):
        import cupy as cp
        from functools import partial
        return partial(cp.cuda.using_allocator, self._allocator)

    def _cut_to_free(self, node):
        """Thinner slabs where the first card has less in one piece than the block asks for; no word depends on them."""
        from gpuwm.core.streaming import StreamingRefused
        cfg = node.cfg.run
        least, free = min(LEAST_ROWS, int(cfg.ny)), self._free_on_first_card()
        while self.device_budget_bytes > free and self.rows_per_slab > least:
            self.rows_per_slab, self.device_budget_bytes = ranked_reconstruction_price(
                cfg, self._window_columns, rows=max(least, self.rows_per_slab//2))
        if self.device_budget_bytes > free:
            raise StreamingRefused(
                f"d{int(node.cfg.grid_id):02d} cannot move: building it again takes {self.device_budget_bytes/2**30:.2f} GiB "
                f"in one piece on card {self.cards[0]}, and the card has {free/2**30:.2f} GiB free")

    def _free_on_first_card(self):
        import cupy as cp
        with cp.cuda.Device(self.cards[0]):
            return int(cp.cuda.runtime.memGetInfo()[0])

    def _free_cards(self):
        """Hand each card's idle pool back: the arena here and the new ranks are allocated from the driver."""
        import cupy as cp
        gc.collect()
        for card in self.cards:
            with cp.cuda.Device(card):
                cp.cuda.runtime.deviceSynchronize()
                cp.get_default_memory_pool().free_all_blocks()

    def _rederive_tile(self, cfg):
        return min(int(self.stream.decision.tile_nx), cfg.nx-2), min(int(self.rows_per_slab), cfg.ny-2)

    def commit(self, node):
        from gpuwm.core import streaming
        from gpuwm.core.adaptive_clock import maximum_map_factor
        # The new ground has map factors of its own, and the halo follows them.
        decision = streaming.ranked_decision(
            node.cfg.run, self.options, max_map_factor=maximum_map_factor(geography=self.bundle.geography))
        record = self._release_first()
        replacement = streaming.ranked_domain_builder(
            self.bundle, node=node, clock=node.clock, options=self.options, **self.limits)(
                None, node.cfg.run, decision)
        self._install(replacement, node, record)
        # The next move asks this block what still lives in it, and gives it back.
        self.stream._move_blocks = [*getattr(self.stream, "_move_blocks", ()), self.reservation]
        self.bundle = self.reservation = None

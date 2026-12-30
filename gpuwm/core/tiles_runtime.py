"""The domains of a tree that step in tiles out of host memory, from their build to their stepper.

``gpuwm run`` computes the start of such a domain in host memory and its physics a few rows at a
time on the card (:meth:`RuntimeTiles.case_in_host_memory`), so no array of the domain's own size is
ever there.  A domain whose start needs all of it at once (:meth:`RuntimeTiles.starts_in_rows`) is
built by the calls that build one which stays on the card, and is moved to host memory before the
next is built (:func:`gpuwm.core.streaming.move_domain_to_host`).  Either way the node holds a view
of the host store, as the nodes of ``gpuwm go`` do, and the card is free for the windows.  They are
cut from the stores when all domains are built, or before a two-way nest first gives its state to
its parent.  The WRF-input and analysis doors move the domains they restore whole when all that acts
on whole domains before the first step has run (:func:`tree_to_host`).
"""
from __future__ import annotations

from contextlib import ExitStack, nullcontext
from types import SimpleNamespace


#: Settings whose start works on the whole domain at once, and what they are called.
WHOLE_STARTS = {"ifire": "a fire",
                "aercu_opt": "the monthly aerosol of the cumulus scheme"}


def whole_start_words(run, names=tuple(WHOLE_STARTS)) -> str:
    """The first of these settings that has the whole of its domain on the card for the start; ``""`` for none."""
    from gpuwm.core.fire_rows import starts_after_the_rows

    return next((f"{WHOLE_STARTS[name]} ({name})" for name in names if getattr(run, name, 0)
                 and not (name == "ifire" and starts_after_the_rows(run))), "")


def admit_whole_starts(exp, starts, resident_ids, *, machine, source=None, together=False, fires=None,
                       log=print) -> None:
    """Refuse, before anything is read, a start the card cannot hold; say what the others take.

    ``starts`` is ``{grid_id: why it starts whole}`` for the domains in tiles that are whole on the card until they
    are moved to host memory, all at once (``together``) or one after another; ``resident_ids`` stay there. Model
    state, physics and boundary tables are held at the same time in any case, so less than their sum is refused.
    ``fires`` is ``{grid_id: bytes}`` of the fire grids that are started whole after the rows of their domains.

    THE BREAKAGE: the plan priced the windows alone. A run whose tiles fit was prepared, and stopped in a CUDA
    out-of-memory where its start needed a domain whole.
    """
    fires = fires or {}
    if not (starts or fires) or machine is None:
        return
    from gpuwm.core import preflight
    from gpuwm.core.resident_admission import GIB, admit

    estimate = preflight.admission_estimate(exp, machine=machine, source=source)
    by_id = {int(domain.grid_id): domain for domain in estimate.domains}
    limit = getattr(getattr(exp, "tiles", None), "vram_budget_bytes", None)
    free = int(machine.vram_bytes) if limit is None else min(int(limit), int(machine.vram_bytes))
    where = (f"the card has {free / GIB:.2f} GiB free" if free != limit else
             f"the limit for tiles leaves {free / GIB:.2f} GiB")

    def held(grid_ids):
        return {name: sum(by_id[grid_id].category_bytes(kind) for grid_id in grid_ids)
                for name, kind in (("model state", "state"), ("physics", "physics"), ("lateral boundary tables", "lbc"))}

    order = [int(domain.grid_id) for domain in exp.domains]
    groups = [list(starts)] if together and starts else [[grid_id] for grid_id in order if grid_id in starts]
    for group in (*groups, *([grid_id] for grid_id in order if grid_id in fires)):
        beside = [grid_id for grid_id in order if grid_id in resident_ids
                  and (together or order.index(grid_id) < order.index(group[0]))]
        fire = group[0] in fires
        terms = {"fire grid": fires[group[0]]} if fire else held(group)
        terms["domains that stay on the card"] = sum(held(beside).values())
        terms["shared radiation workspace"] = int(estimate.workspace_bytes) if len(order) > 1 else 0
        terms = {name: size for name, size in terms.items() if size}
        names = " and ".join(f"d{grid_id:02d}" for grid_id in group)
        why = "a fire (ifire)" if fire else " and ".join(dict.fromkeys(starts[grid_id] for grid_id in group))
        what = (f"{names} in tiles, its fire grid whole on the card for the start" if fire else
                f"{names} in tiles, whole on the card for the start because of {why}")
        smaller = "a smaller domain, a coarser fire grid (sr_x, sr_y)," if fire else "a smaller domain,"
        admit(what, terms, free_bytes=free, card=where, stage="during the start",
              remedy=f"a card with more free memory, {smaller} or a run without {why}")
        log(f"note: {what}: {sum(terms.values()) / GIB:.2f} GiB, and {where}", flush=True)


class RuntimeTiles:
    """The host-store domains of one run and the steppers they are given."""

    def __init__(self, exp, decisions, *, alone=False, outdir=None, split=None, filtered=False):
        self.exp = exp
        #: ``{grid_id: attach(node, bundle) -> stepper}`` of the grids divided over cards
        #: that a tree with a digital filter builds whole on the first one.
        self.split = dict(split or {})
        #: Where a start in host memory keeps its temporary files; ``None`` for a route that restores whole domains.
        self.outdir = outdir
        #: One domain with nothing beside it (gpuwm.core.streaming.store_windows).
        self.alone = alone
        self.decisions = decisions
        self.grid_ids = host_store_grids(decisions) | frozenset(self.split)
        #: The tree has a digital filter and a domain in tiles that is built whole for another reason: they all stay
        #: on the card until the filter has run.
        self.whole_first = bool(split or filtered and any(
            int(dc.grid_id) in self.grid_ids and self.starts_whole_for(dc) for dc in exp.domains))
        #: ``{grid_id: the digital filter of a domain}`` whose start was computed in host memory, until the passes have
        #: run; ``None`` where there is none to run.
        self.filters = {} if filtered and not self.whole_first else None
        #: The temporary files those filters build their row slabs from.
        self._staged = ExitStack()
        #: ``{grid_id: stepper}``, for the run loop.
        self.steppers = {}
        #: ``{grid_id: bundle}`` of the domains moved and not yet given their windows.
        self._stores = {}
        self._reservations = {}

    def __contains__(self, grid_id) -> bool:
        return int(grid_id) in self.grid_ids

    def starts_in_rows(self, dc) -> bool:
        """Whether the start of this domain in tiles is computed in host memory, its physics a few rows at a time."""
        return self.outdir is not None and int(dc.grid_id) in self.grid_ids and not self.starts_whole_for(dc)

    def starts_whole_for(self, dc) -> str:
        """What has this domain in tiles built whole on the card and then moved; ``""`` for nothing.

        A monthly cumulus aerosol and nudging are bound to the whole domain,
        and a member of an ensemble is changed in its whole state: their
        domains are built whole on the card and moved.
        """
        from gpuwm import runtime
        from gpuwm.ensemble.posted_preparation import current_posted_preparation

        if words := whole_start_words(dc.run):
            return words
        if getattr(self.exp, "nudging", None) is not None:
            return "nudging to an analysis ([nudging])"
        if runtime._runtime_preparation_source() is not None or current_posted_preparation() is not None:
            return "the changes of an ensemble member"
        return ""

    def admit_whole_starts(self, *, machine, source=None) -> None:
        """:func:`admit_whole_starts` of ``gpuwm run``, which builds its domains one after another."""
        from gpuwm.core.fire_rows import fires_after_rows
        from gpuwm.experiment import dormant_domain_ids

        # A nest that waits for its birth is built in windows then, whatever it switches on.
        here = self.grid_ids - {int(grid_id) for grid_id in dormant_domain_ids(self.exp)}
        starts = {int(dc.grid_id): words for dc in self.exp.domains
                  if int(dc.grid_id) in here and (words := self.starts_whole_for(dc))}
        admit_whole_starts(self.exp, starts, {int(dc.grid_id) for dc in self.exp.domains} - self.grid_ids,
                           machine=machine, source=source,
                           fires=fires_after_rows(self.exp, here - set(starts)))

    def case_in_host_memory(self, dc, seal, *, valid_time, radiation_workspace=None):
        """The case of a domain whose start is computed in host memory; its state is the view of its store.

        ``seal(request)`` prepares it and writes it to the request's
        temporary files.  The store is filled from them a few rows at a time,
        each with the physics a domain held on the card is given.
        """
        from dataclasses import replace
        from pathlib import Path
        from tempfile import TemporaryDirectory

        import cupy as cp

        from gpuwm.core.streaming import host_store_view, options_for_domain
        from gpuwm.ingest.case_store import CaseStoreRequest, build_case_store, case_slabs, initialization_resources
        from gpuwm.ingest.grib import clear_forcing_caches

        grid_id = int(dc.grid_id)
        options = options_for_domain(dc, getattr(self.exp, "tiles", None))
        with ExitStack() as files:
            staging = files.enter_context(TemporaryDirectory(prefix="initialization-", dir=self.outdir))
            prepared = seal(CaseStoreRequest(
                Path(staging) / f"d{grid_id:02d}", single_domain_pbl_cadence=False,
                resources=initialization_resources(options, device_id=int(cp.cuda.runtime.getDevice()))))
            clear_forcing_caches()
            prepared = replace(prepared, store_input=replace(prepared.store_input, physics=self._physics_of_rows(
                grid_id, prepared.store_input.physics, radiation_workspace)))
            slabs = case_slabs(prepared, valid_time=valid_time, decision=self.decisions[grid_id])
            prepared, bundle = build_case_store(
                prepared, valid_time=valid_time, decision=self.decisions[grid_id], options=options, slabs=slabs)
            if self.filters is not None:
                from gpuwm.core.dfi_tiles import StreamedFilter
                self.filters[grid_id] = StreamedFilter.of_case(prepared, bundle, slabs, self.decisions[grid_id])
                self._staged.push(files.pop_all())
        self._stores[grid_id] = bundle
        view = host_store_view(bundle, prepared.cfg, scratch_scope=lambda: self._scope(grid_id))
        view._dfi_input_snapshot = getattr(prepared.initial_result, "dfi_input_snapshot", None)
        return replace(prepared, streamed_store=None, initial_result=_with(prepared.initial_result, state=view),
                       initialization_receipt={**prepared.initialization_receipt, "forcing_clock": "DomainClock"})

    def child_case(self, initialized, dc, *, data, forcing_times, radiation_parent, radiation_workspace=None):
        """The case of a nest whose state ``initialized`` was built in host memory."""
        from gpuwm.ingest.case_store import seal_child_case

        return self.case_in_host_memory(
            dc, lambda request: seal_child_case(
                request, initialized, dc, exp=self.exp, data=data, forcing_times=forcing_times,
                radiation_parent=radiation_parent),
            valid_time=self.exp.domain_start_time(dc.grid_id), radiation_workspace=radiation_workspace)

    def filter_tree(self, model, passes) -> None:
        """Run the digital filter of the tree with its domains in tiles, and cut their windows behind it."""
        from gpuwm.core.dfi_tiles import filter_tree
        from gpuwm.core.streaming import store_windows

        def cut(node, bundle):
            grid_id = int(node.cfg.grid_id)
            with self._scope(grid_id):
                return store_windows(node, bundle, self.decisions[grid_id], alone=self.alone)

        legs, self.filters = self.filters or {}, None       # a nest that starts later is built without one
        with self._staged:
            filter_tree(model, legs, self.steppers, passes, cut)

    @staticmethod
    def without_state(prepared):
        """The case the run keeps for a domain: its state is the node's alone."""
        return _with(prepared, initial_result=_with(prepared.initial_result, state=None))

    def _physics_of_rows(self, grid_id, physics, radiation_workspace):
        """The case's own physics of some rows, with what the tree adds to a domain held whole."""
        from gpuwm.core.radiation_composition import attach_modern_workspace
        from gpuwm.core.uh_diag import declared_tracker_slots

        slots = declared_tracker_slots(self.exp).get(grid_id, ())

        def initialize(result, cfg, *args, **kwargs):
            physics(result, cfg, *args, **kwargs)
            attach_modern_workspace(result.state.physics.radiation_callable, radiation_workspace)
            for slot in slots:
                result.state.scratch((int(cfg.ny), int(cfg.nx)), slot)
        return initialize

    def _scope(self, grid_id):
        reservation = self._reservation(grid_id)
        return nullcontext() if reservation is None else reservation.activate()

    def move_to_host(self, node, prepared):
        """Move the node's domain to host memory; the case the run keeps for it."""
        from gpuwm.core.streaming import move_domain_to_host
        from gpuwm.core.uh_diag import reserve_follower_windows

        grid_id = int(node.cfg.grid_id)
        # The planes the nests that follow a storm in this domain read are
        # fixed when its store is made.
        reserve_follower_windows(self.exp, node)
        if node.parent is not None and getattr(node.state, "_dfi_filtered", False):
            # The tables of the filter's last pass; the first force of the forecast makes new ones.
            node.state.lateral_boundaries = node.state._lateral_boundary_device = None
        self._stores[grid_id], node.state = move_domain_to_host(
            node.state, node.cfg.run, scratch_scope=lambda: self._scope(grid_id))
        return self.without_state(prepared)

    def attach(self, node) -> None:
        """Give a moved domain its windows, if it has none yet."""
        from gpuwm.core.streamed_relocation import mark_reconstruction_nodes
        from gpuwm.core.streaming import attach_from_store

        grid_id = int(node.cfg.grid_id)
        bundle = self._stores.pop(grid_id, None)
        if bundle is None:
            return
        mark_reconstruction_nodes([node], self.exp)
        if grid_id in self.split:
            owner = self.steppers[grid_id] = self.split[grid_id](node, bundle)
            if getattr(bundle, "setup_thb", None) is not None:
                owner._original_setup_thb = bundle.setup_thb
            return
        self.steppers[grid_id] = attach_from_store(
            node, bundle, self.decisions[grid_id], reservation=self._reservation(grid_id), alone=self.alone)

    def keep_time(self, node) -> None:
        """Give the store of a nest that starts now the nest's clock: its windows are cut from it."""
        self._stores[int(node.cfg.grid_id)].scalars["elapsed_seconds"] = float(node.state.elapsed_seconds)

    def restart(self, node, owner) -> None:
        """Cut a late nest's windows from the store of its start; the run keeps the stepper it holds."""
        from gpuwm.core.streaming import publish_store, store_windows

        grid_id = int(node.cfg.grid_id)
        bundle = self._stores.pop(grid_id)
        with owner.allocation_scope():
            replacement = store_windows(node, bundle, self.decisions[grid_id])
        owner.rebind_after_reconstruction(replacement, state=node.state)
        publish_store(node.state, owner)

    def _reservation(self, grid_id):
        """The one device reservation of a nest that moves, taken when it is first needed."""
        if grid_id in self.split:
            return None
        if grid_id not in self._reservations:
            from gpuwm.core.streaming import reconstruction_reservation
            self._reservations[grid_id] = reconstruction_reservation(self.decisions[grid_id])
        return self._reservations[grid_id]

    def reservations(self) -> dict:
        """``{grid_id: reservation}`` of the nests that hold one."""
        return {gid: held for gid, held in self._reservations.items() if held is not None}


def _with(record, **changes):
    """``record`` with these fields changed: a dataclass, or a plain namespace."""
    from dataclasses import is_dataclass, replace

    if is_dataclass(record):
        return replace(record, **changes)
    return SimpleNamespace(**{**vars(record), **changes})


def tree_to_host(tiles, model, prepared, *, moved=None) -> dict:
    """Move the tree's domains in tiles to host memory and cut their windows; their steppers.

    For a route whose domains are all whole on the card until its last act
    before the first step.  ``prepared`` is the run's ``{grid_id: case}``;
    ``moved(grid_id, state)`` tells the route's initialization that a
    domain's state is the view from now on.  A nest's coupler builds its
    donor tables again on the new state; its boundary tables come from the
    first force, as after every start.
    """
    nodes = list(model.walk_parent_first())
    for node in nodes:
        grid_id = int(node.cfg.grid_id)
        if grid_id not in tiles:
            continue
        prepared[grid_id] = tiles.move_to_host(node, prepared[grid_id])
        if moved is not None:
            moved(grid_id, node.state)
        if node.coupler is not None:
            node.coupler.rebind_state()
    for node in nodes:
        tiles.attach(node)
    return tiles.steppers


def host_store_grids(decisions) -> frozenset:
    """The grids that step in tiles out of host memory."""
    return frozenset(int(grid_id) for grid_id, decision in decisions.items()
                     if decision.stream and decision.store == "host")


def runtime_tiles(exp, decisions, *, alone=False, outdir=None, split=None, filtered=False):
    """The run's :class:`RuntimeTiles`, or ``None`` when no domain steps in tiles out of host memory
    or is divided over cards after a start as a whole (``split``).  ``filtered``: its digital filter runs."""
    return (RuntimeTiles(exp, decisions, alone=alone, outdir=outdir, split=split, filtered=filtered)
            if split or host_store_grids(decisions) else None)


def parent_on_the_card(parent):
    """``parent`` as a nest's start reads it: a parent held in host memory lends the fields of the terrain blend.

    They are put on the card for the call, so the blend is computed where a
    parent held on the card has it computed, with the same words.
    """
    from gpuwm.core.streamed_state import CanonicalStoreState

    if not isinstance(parent.state, CanonicalStoreState):
        return parent
    import cupy as cp

    from gpuwm.ingest.nest_init import ParentInitView

    stream = getattr(parent.state, "_streamed_domain", None)
    if stream is not None:
        stream.tiled_run.drain()
    return ParentInitView(cfg=parent.cfg, grid=parent.grid, state=SimpleNamespace(
        **{name: cp.asarray(getattr(parent.state, name)) for name in ("ht", "mub2d", "phb")}))

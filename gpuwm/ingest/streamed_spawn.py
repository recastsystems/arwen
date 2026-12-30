"""Birth of a nest that runs in windows from main memory.

A nest born during a run was built whole on the card, so one that is too big
for the memory its parents leave was refused before the first step.  Here it
is built window by window from the live parent, each window straight into the
nest's store in main memory, by the calls a whole birth makes
(:mod:`gpuwm.ingest.nest_spawn_init`) and in their order.  The nest never
stands whole on the card, and it steps in the windows the plan chose for it.

Two things of a whole birth look at the whole nest and are therefore taken
over all windows first: the largest value of each particle number, which sets
how much of an undershoot of the interpolation is rounding, and the day and
latitude the surface tables are read for (``center_lat``).  Everything else is
decided cell by cell or column by column, with a few cells of overlap for the
terrain slopes.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
import gc
import time

import numpy as np

#: Cells a birth window reads beyond the cells it owns.
BIRTH_HALO = 4
#: Rows of the small piece that stays on the card as the pattern of the nest's
#: windows (its schemes and its levels); the windows themselves are built from it.
TEMPLATE_ROWS = 8
#: Where a nest built in windows waits for its stepper (:func:`attach_newborn`).
BIRTH_ATTR = "_streamed_birth"
#: Card memory a birth in windows leaves free when it is planned for what is free now.
BIRTH_SPARE_BYTES = 256 * 1024 ** 2


def plan_birth_windows(exp, child_dc, parent_node, *, room_bytes):
    """The windows a nest can be born in where it fires, with ``room_bytes`` of the card left to it.

    The plan of the start, made again for this one nest: ``room_bytes`` holds
    its tiles, the piece being built, its forcing tables and one radiation
    call.  What the process holds already (the context, the radiation tables)
    is not counted again.  Raises ``streaming.StreamingRefused`` or the
    planner's ``CannotPlan`` when no windows fit.
    """
    from gpuwm.core import streaming
    from gpuwm.core.streamed_relocation import mark_reconstruction_nodes
    from tilestream.autoplan import Machine

    options = streaming.options_for_domain(child_dc, exp.tiles)
    options = replace(
        options, mode="on", store="host", write_mode="ring", vram_budget_bytes=None)
    node = SimpleNamespace(cfg=replace(child_dc, tiles=None), parent=parent_node,
                           state=_map_factors(child_dc, parent_node))
    mark_reconstruction_nodes([node], exp)
    node._born_in_windows = True
    node._reconstruction_p_top = float(exp.vertical.p_top)
    # Planned for the room of this birth, not for what the card has free: no context is counted in either.
    machine = replace(Machine.detect(host_bytes=options.host_budget_bytes), vram_beside_context_bytes=None)
    from gpuwm.core.nested_run_price import for_a_birth
    planned = for_a_birth(node, streaming._options_with_map_factor(options, node.state, child_dc.run), exp=exp,
                          machine=streaming._store_machine(machine, options), room=int(room_bytes))
    if planned is not None:
        return planned
    # The plan counts the process and one radiation call of a whole run beside
    # the windows; the reservation of a birth has its own radiation call and
    # nothing of the process.  So it starts with all three and comes down to
    # the windows whose reservation the room holds.
    allowed = (int(room_bytes) + streaming._tree_process_overhead_bytes([node])
               + streaming._tree_radiation_transient_bytes([node]))
    while True:
        decisions: dict = {}
        streaming.decide_tree([node], options, decisions=decisions,
                              machine=replace(machine, vram_headroom=0.0, vram_bytes=allowed))
        decision = decisions[int(child_dc.grid_id)]
        over = windows_device_bytes(decision) - int(room_bytes)
        if over <= 0:
            return decision
        allowed -= max(over, 64 << 20)


def _map_factors(child_dc, parent_node):
    """The map factors of the ground the nest is born on, as its state will hold them."""
    from gpuwm.ingest.nest_init import _child_grid

    grid = _child_grid(child_dc, parent_node)
    return SimpleNamespace(msfu=np.asarray(grid.mapfac_u(), dtype=np.float32),
                           msfv=np.asarray(grid.mapfac_v(), dtype=np.float32))


def windows_device_bytes(decision) -> int:
    """The reservation a nest in these windows takes on the card (streaming.reconstruction_reservation)."""
    return (int(decision.detail["reconstruction_default_allocator_bytes"])
            + int(decision.detail.get("corridor_claim_bytes", 0)))


def admit_windows(child_dc, decision, *, keep_bytes=0) -> dict:
    """Refuse a birth in windows the card cannot hold now, before any of it is allocated.

    The windows and the pieces they are built from are one block of the
    driver's memory, so blocks the run holds without using them are given
    back first where the block would not fit beside them.
    ``keep_bytes`` of them the run takes again for its next step.
    """
    from gpuwm.core.preflight import device_free_and_total_bytes
    from gpuwm.ingest.nest_spawn_init import SpawnMemoryShort, size_text

    need = windows_device_bytes(decision)
    free, _total = device_free_and_total_bytes()
    if free < need:
        give_back_unused()
        free = max(0, device_free_and_total_bytes()[0] - int(keep_bytes))
    if free < need:
        raise SpawnMemoryShort(
            f"d{int(child_dc.grid_id):02d} is born in windows from main memory and needs "
            f"{size_text(need)} on the card for them, which can give {size_text(free)} now. "
            "The plan at the start left it that much, so another program on the card, or the "
            "run itself, has taken it since",
            plain=f"its windows need {size_text(need)} on the card, which can give "
                  f"{size_text(free)} now")
    return {"need_bytes": need, "card_free_bytes": int(free), "fits": True, "road": "windows"}


def give_back_unused() -> None:
    """Hand the card the blocks this process holds and does not use."""
    import cupy as cp

    gc.collect()
    cp.cuda.runtime.deviceSynchronize()
    cp.get_default_memory_pool().free_all_blocks()


def memory_short(error) -> bool:
    """Is this the card saying it has no room, and not a defect of the birth?"""
    import cupy as cp

    from gpuwm.ingest.nest_spawn_init import SpawnMemoryShort
    return isinstance(error, (SpawnMemoryShort, cp.cuda.memory.OutOfMemoryError))


def birth_room_bytes(keep_bytes=0) -> int:
    """What a birth in windows can take on this card now, unused blocks given back first.

    ``keep_bytes`` are left for the next step of the domains that are whole on the card.
    """
    import cupy as cp

    from gpuwm.core.preflight import device_free_and_total_bytes

    give_back_unused()
    free, _total = device_free_and_total_bytes()
    pool = cp.get_default_memory_pool()
    limit = int(pool.get_limit())
    if limit:
        # A run with a declared memory budget stays inside it.
        free = min(int(free), limit - int(pool.total_bytes()))
    return max(0, int(free) - BIRTH_SPARE_BYTES - int(keep_bytes))


def birth_that_fits(child_dc, *, planned, whole, windows, replan, room=birth_room_bytes,
                    give_back=give_back_unused, short=memory_short, log=print):
    """Build one fired nest on the first road the card has room for; ``(receipt, decision)``.

    As the plan of the start has it (``whole()`` or ``windows(planned)``);
    again after the run has given back what it does not use; in windows cut
    for the memory that is free now (``replan(room)``).  ``decision`` is
    ``None`` for a nest that is whole on the card.  Raises
    ``SpawnMemoryShort`` when none of them fits: the nest waits, the run does
    not end.
    """
    from gpuwm.core.streaming import StreamingRefused
    from gpuwm.ingest.nest_spawn_init import SpawnMemoryShort, size_text
    from tilestream.autoplan import CannotPlan

    name = f"d{int(child_dc.grid_id):02d}"
    streams = bool(getattr(planned, "stream", False))
    reason, detail = None, ""

    def tried(build):
        nonlocal reason
        try:
            return build()
        except Exception as error:
            if not short(error):
                raise
            reason = getattr(error, "plain", "the card ran out of memory while it was built")
        # Outside the handler: what the attempt had built goes with its frames.
        give_back()
        return None

    for _turn in range(2):
        receipt = tried((lambda: windows(planned)) if streams else whole)
        if receipt is not None:
            return receipt, (planned if streams else None)
    free = int(room())
    try:
        decision = replan(free) if free > 0 else None
    except (StreamingRefused, CannotPlan) as refused:
        decision, detail = None, f"; in windows: {refused}"
    if decision is not None:
        log(f"{name}: {reason}. It is born in windows from main memory instead "
            f"({int(decision.tile_nx)} x {int(decision.tile_ny)} cells each, "
            f"{size_text(windows_device_bytes(decision))} on the card), with the same result.")
        receipt = tried(lambda: windows(decision))
        if receipt is not None:
            return receipt, decision
    plain = (f"{reason}, and {size_text(free)} is too little for it in windows from main memory")
    raise SpawnMemoryShort(plain + detail, plain=plain)


def birth_decision(exp, child_dc, parent_node, planned):
    """The plan's windows for this nest, or as many bytes in other windows where the place needs a wider halo.

    An adaptive step takes more sound steps where the map factor is larger, so
    a nest that fires far from the place the plan was made for can need more
    halo than its windows have; stepping it in them would be wrong at the
    seams.
    """
    from gpuwm.core import streaming

    options = streaming._options_with_map_factor(
        replace(streaming.options_for_domain(child_dc, exp.tiles), mode="on"),
        _map_factors(child_dc, parent_node), child_dc.run)
    if streaming._halo_for(child_dc.run, options) <= int(planned.halo):
        return planned
    return plan_birth_windows(
        exp, child_dc, parent_node, room_bytes=windows_device_bytes(planned))


def birth_windows(cfg, decision) -> list:
    """The pieces the nest is built in: none holds more cells than one of its compute windows."""
    from tilestream.multigpu import plan_split

    def parts(cells: int, tile: int) -> int:
        window = int(tile) + 2 * int(decision.halo)
        if cells <= window:
            return 1
        return -(-cells // max(BIRTH_HALO + 1, window - 2 * BIRTH_HALO))

    nx, ny = int(cfg.nx), int(cfg.ny)
    return plan_split(nx, ny, BIRTH_HALO, gx=parts(nx, decision.tile_nx),
                      gy=parts(ny, decision.tile_ny), periodic=False)


def _window(spec) -> tuple[slice, slice]:
    return (slice(spec.cj0, spec.cj0 + spec.cny), slice(spec.ci0, spec.ci0 + spec.cnx))


def _moment_bounds(states) -> dict[str, tuple[float, float]]:
    """``{name: (smallest, largest magnitude)}`` of each particle number over all windows."""
    from gpuwm.ingest.nest_init import POSITIVE_DEFINITE_MOMENTS

    bounds: dict[str, tuple[float, float]] = {}
    for make in states:
        state = make()
        for name in POSITIVE_DEFINITE_MOMENTS:
            value = getattr(state, name, None)
            if value is None:
                continue
            low, peak = float(value.min()), float(abs(value).max())
            if name in bounds:
                low, peak = min(low, bounds[name][0]), max(peak, bounds[name][1])
            bounds[name] = (low, peak)
        # One window at a time on the card.
        del state
        value = None
        gc.collect()
        if not bounds:
            break
    return bounds


def _clamp_moments(state, owned, bounds, report) -> None:
    """What a whole birth sets to zero, by the whole nest's peak; ``report`` counts owned cells once."""
    from gpuwm.ingest.nest_init import positive_definite_clamp_tolerance

    for name, (low, peak) in bounds.items():
        if low >= 0.0:
            continue
        value = getattr(state, name)
        tolerance = positive_definite_clamp_tolerance(peak)
        mask = (value < 0.0) & (value >= -tolerance)
        cells = int(mask[(...,) + owned].sum())
        value[mask] = 0.0
        entry = report.setdefault(name, dict(
            cells=0, tolerance=tolerance, peak=peak, reference_peak=peak, most_negative=low))
        entry["cells"] += cells


def _merged_terrain(rows) -> dict:
    out = dict(rows[0])
    for key in ("terrain_max_abs_shift_m", "mub_max_abs_shift_pa"):
        out[key] = max(float(row[key]) for row in rows)
    return out


def materialize_streamed_spawn(child_dc, parent_node, *, static_fields, decision,
                               preparer, blend_width=5, trigger_receipt=None,
                               vertical=None, exp=None,
                               radiation_workspace=None, keep_bytes=0) -> dict:
    """Build one fired nest window by window into its store in main memory.

    The counterpart of :func:`gpuwm.ingest.nest_spawn_init
    .spawn_child_from_parent` for a nest whose ``decision`` steps it in
    windows; the receipt and ``child_result`` have the same meaning.  The
    device memory of the birth and of the windows after it is one
    reservation, taken before anything is built: a card that cannot give it
    raises here, with the tree as it was.
    """
    import cupy as cp

    from gpuwm.core import streaming
    from gpuwm.core.radiation_composition import attach_modern_workspace
    from gpuwm.core.state_tree_digest import METHOD, digest_for
    from gpuwm.core.streamed_relocation import (
        StreamedChildReconstruction, canonical_parent_node)
    from gpuwm.ingest.nest_init import _child_grid, parent_only_init, seed_rk_time_t_copies
    from gpuwm.ingest.nest_spawn_init import (
        SPAWN_INIT_CONTRACT, SpawnInitRefusal, _adopt_own_terrain)
    from gpuwm.ingest.ranked_spawn import _scatter_birth, _static_window
    from gpuwm.core.uh_diag import reserve_follower_windows
    from gpuwm.core.wind_windows import Place
    from gpuwm.fddaobs import forecast as observations
    from gpuwm.ingest.reconstruction_store import allocate_store
    from gpuwm.ocean import windows as ocean_windows
    from gpuwm.ocean.seaice import DOMAIN_OCEAN_ICE
    from tilestream.driver import geography_inventory
    from tilestream.harness import tile_config
    from tilestream.physics_inventory import carrier_scalars

    started = time.perf_counter()
    cfg = child_dc.run
    gid = int(child_dc.grid_id)
    fields = (static_fields or {}).get("static_fields")
    if fields is None:
        raise SpawnInitRefusal(
            f"d{gid:02d} is born in windows from main memory, which needs the "
            "ground of its own grid, and this run holds none for it")
    parent_node = canonical_parent_node(parent_node)
    grid = _child_grid(child_dc, parent_node)
    digest, method = digest_for(parent_node.state)
    parent_sha = digest(parent_node.state)
    specs = birth_windows(cfg, decision)
    admission = admit_windows(child_dc, decision, keep_bytes=keep_bytes)
    reservation = streaming.reconstruction_reservation(decision)
    take = streaming.streamed_store_inventory()

    def interpolated(window):
        return parent_only_init(child_dc, parent_node, grid=grid, window=window,
                                clamp_undershoot=False, base_follows=True)

    seeded = ()
    # One set of reports and one coupled ocean for the nest, not one for each window.
    reports = observations.ComingInParts.of(cfg)
    ocean = ocean_windows.awaited(cfg, grid.latlon_mass)

    def built(window, owned, bounds, report, place):
        """One finished window of the newborn, as a whole birth leaves its cells."""
        nonlocal seeded
        slab = replace(interpolated(window), static_fields=_static_window(fields, cfg, window))
        state = slab.state
        ny, nx = state.ht.shape
        slab_dc = replace(child_dc, run=tile_config(cfg, nx, ny))
        _clamp_moments(state, owned, bounds, report)
        terrain = _adopt_own_terrain(slab, child_dc, slab.static_fields,
                                     blend_width=blend_width, vertical=vertical, window=window,
                                     base_at=static_fields.get("base_at"))
        with observations.within(reports, place), ocean_windows.within(ocean, place):
            land = preparer.prepare(slab, slab_dc, parent_node, full_domain=child_dc,
                                    full_statics=fields, window=window, center_lat=grid.cen_lat)
        attach_modern_workspace(
            getattr(getattr(state, "physics", None), "radiation_callable", None),
            radiation_workspace)
        if exp is not None:
            reserve_follower_windows(exp, SimpleNamespace(cfg=slab_dc, state=state))
        seeded = seed_rk_time_t_copies(state)
        streaming.prime_lazy_carriers(state, slab_dc.run)
        if getattr(state, "_wrf_mass_carriers_cold", False):
            state._wrf_mass_carriers_ready = False
        return slab, terrain, land

    def every_window():
        """The newborn from all its windows; ``None`` where only some of them hold ocean ice."""
        store = geography = scalars = setup_thb = None
        terrain_rows, land_rows, clamped = [], [], {}
        with reservation.activate():
            for rank, spec in enumerate(specs):
                slab, terrain, land = built(
                    _window(spec), spec.interior_in_tile("mass"), bounds, clamped, Place.window(spec))
                terrain_rows.append(terrain)
                land_rows.append(land)
                state = slab.state
                inventories = (take(state), geography_inventory(state))
                ice = "fields/ice_volume" in inventories[0]
                if store is not None and ice != ("fields/ice_volume" in store):
                    return None
                here = carrier_scalars(state)
                if store is None:
                    scalars = here
                    store, geography = allocate_store(
                        inventories, cfg, ny=spec.cny, nx=spec.cnx,
                        host_budget_bytes=int(decision.detail["host_claim_bytes"]))
                elif here != scalars:
                    raise SpawnInitRefusal(
                        f"d{gid:02d}: the windows of the newborn disagree on "
                        f"{sorted(k for k in here.keys() | scalars.keys() if here.get(k) != scalars.get(k))}")
                for inventory, destination in zip(inventories, (store, geography)):
                    _scatter_birth(inventory, destination, cfg, spec, rank)
                base = getattr(state, "_setup_thb", None)
                if base is not None:
                    base = np.asarray(base, dtype=np.float32)
                    if base.ndim < 3:
                        setup_thb = base
                    else:
                        if setup_thb is None:
                            setup_thb = np.empty((int(cfg.nz), int(cfg.ny), int(cfg.nx)), np.float32)
                        setup_thb[:, spec.j0:spec.j1, spec.i0:spec.i1] = (
                            base[(slice(None),) + spec.interior_in_tile("mass")])
                cp.cuda.runtime.deviceSynchronize()
                del slab, state, inventories, inventory, base
                gc.collect()
            rows = min(TEMPLATE_ROWS, int(cfg.ny))
            whole = (slice(0, rows), slice(0, int(cfg.nx)))
            pattern, _terrain, _land = built(whole, whole, bounds, {}, Place.rows(0, rows, int(cfg.nx)))
            if ("fields/ice_volume" in take(pattern.state)) != ("fields/ice_volume" in store):
                return None
        return store, geography, scalars, setup_thb, terrain_rows, land_rows, clamped, pattern

    with reservation.activate():
        bounds = _moment_bounds(
            (lambda spec=spec: interpolated(_window(spec)).state) for spec in specs)
    made = every_window()
    if made is None:
        # The sea-ice model is on for the whole nest or off for the whole nest,
        # as on a nest born whole: ice in one window turns it on in all.
        gc.collect()
        token = DOMAIN_OCEAN_ICE.set(True)
        try:
            made = every_window()
        finally:
            DOMAIN_OCEAN_ICE.reset(token)
    store, geography, scalars, setup_thb, terrain_rows, land_rows, clamped, pattern = made
    del made
    if ocean is not None:
        latitude, longitude = grid.latlon_mass()
        ocean_windows.made_from_store(ocean, cfg, grid, store, geography, latitude=latitude, longitude=longitude,
                                      start_time=None)
    template = pattern.state

    def scratch(shape, slot, dtype=None):
        with reservation.activate():
            return cp.zeros(shape, dtype=np.float32 if dtype is None else dtype)

    state = StreamedChildReconstruction._facade(
        template, cfg, store, geography, scalars, scratch_allocator=scratch)
    state.lateral_boundaries = None
    parent_after = digest(parent_node.state)
    if parent_after != parent_sha:
        raise SpawnInitRefusal(
            f"d{gid:02d}: the parent state changed across a birth, which only reads it "
            f"({parent_sha} -> {parent_after})")
    child_sha = digest_for(state)[0](state)
    clamped = {name: entry for name, entry in clamped.items() if entry["cells"]}
    child = replace(pattern, state=state, grid=grid, domain=child_dc,
                    static_fields=fields, positive_definite_clamp=clamped)
    preparer.publish(child, child_dc, parent_node)
    # The windows need the nest's node, which the run makes next; until then
    # the newborn carries what they are cut from.
    setattr(state, BIRTH_ATTR, (SimpleNamespace(
        store=store, geography=geography, scalars=scalars, template=template,
        coord=child.coord, base=None, boundaries=None, setup_thb=setup_thb),
        decision, reservation))
    return {
        "contract": SPAWN_INIT_CONTRACT,
        "grid_id": gid,
        "parent_grid_id": int(parent_node.cfg.grid_id),
        "placement": [int(child_dc.i_parent_start), int(child_dc.j_parent_start)],
        "trigger": trigger_receipt,
        "device_admission": admission,
        "statics": static_fields.get("receipt"),
        "terrain": _merged_terrain(terrain_rows),
        "land_surface_by_window": land_rows,
        "atmosphere_source": {
            "kind": "parent-sint", "windowed": True,
            "parent_state_sha256": parent_sha, "positive_definite_clamp": clamped},
        "rk_seeds_refreshed": list(seeded),
        "parent_state_sha256_before": parent_sha,
        "parent_state_sha256_after": parent_after,
        "parent_bitwise_unchanged": True,
        "child_state_sha256": child_sha,
        **({"state_digest_method": method} if method == METHOD else {}),
        "windows": {
            "built_in": len(specs), "largest": max((s.cnx, s.cny) for s in specs),
            "tile": [int(decision.tile_nx), int(decision.tile_ny)],
            "buffers": int(decision.nbuffers), "halo": int(decision.halo),
            "device_reservation_bytes": int(reservation.budget_bytes),
            "store_bytes": sum(int(a.nbytes) for a in (*store.values(), *geography.values())),
            "seconds": time.perf_counter() - started},
        "child_result": child,
    }


def step_work_on_the_card(exp, nodes) -> int:
    """The largest work room of a step of the domains that are whole on the card."""
    from gpuwm.core.preflight import forecast_pool_headroom
    from gpuwm.ingest.nest_spawn_init import step_work_bytes

    return int(max((forecast_pool_headroom((node.cfg.run,)) * step_work_bytes(
        node.cfg, p_top=exp.vertical.p_top, column_chunk=exp.column_chunk) for node in nodes
        if getattr(node.state, "_streamed_domain", None) is None), default=0))


def birth_materializer(exp, decisions, *, nodes, radiation_workspace=None):
    """The ``child_materializer`` of a spawn runner: each nest on the first road the card has room for.

    ``decisions`` is the plan of the start; the windows a nest is born in stand
    in it from its birth on, for the stepper that follows
    (:func:`attach_newborn`).  ``nodes()`` gives the domains that run now: a
    birth leaves room for the work of their steps (:func:`birth_that_fits`).
    """
    # The plan each birth starts from: one that found less memory than the plan
    # had changes ``decisions``, not this.
    first = dict(decisions)
    planned = {int(dc.grid_id): decisions[int(dc.grid_id)] for dc in exp.domains
               if getattr(dc, "spawn", None) is not None
               and getattr(decisions.get(int(dc.grid_id)), "stream", False)}

    def materialize(child_dc, parent_node, **kwargs):
        from gpuwm.core.streaming import StreamingRefused
        from gpuwm.ingest.nest_spawn_init import spawn_child_from_parent

        grid_id = int(child_dc.grid_id)

        def work():
            return step_work_on_the_card(exp, nodes())

        def replan(room):
            return plan_birth_windows(exp, child_dc, parent_node, room_bytes=room)

        def windows(decision):
            return materialize_streamed_spawn(
                child_dc, parent_node, static_fields=kwargs["static_fields"], decision=decision,
                preparer=kwargs["on_child_built"], blend_width=kwargs["blend_width"],
                trigger_receipt=kwargs.get("trigger_receipt"), vertical=kwargs["vertical"],
                radiation_workspace=radiation_workspace, exp=exp, keep_bytes=work())

        plan = planned.get(grid_id)
        receipt, decision = birth_that_fits(
            child_dc, planned=None if plan is None else birth_decision(exp, child_dc, parent_node, plan),
            whole=lambda: spawn_child_from_parent(child_dc, parent_node, tree_work_bytes=work(), **kwargs),
            windows=windows, replan=replan, room=lambda: birth_room_bytes(work()),
            log=lambda line: print(line, flush=True))
        if decision is not None:
            decisions[grid_id] = decision
        elif grid_id in first:
            decisions[grid_id] = first[grid_id]
        else:
            decisions.pop(grid_id, None)
        return receipt
    return materialize


def attach_newborn(node):
    """The stepper of a nest that was built in windows; ``None`` for a nest that is whole on the card."""
    from gpuwm.core import streaming

    birth = vars(node.state).pop(BIRTH_ATTR, None)
    if birth is None:
        return getattr(node.state, "_streamed_domain", None)
    bundle, decision, reservation = birth
    bundle.scalars["elapsed_seconds"] = float(node.clock.elapsed_seconds)
    return streaming.attach_from_store(node, bundle, decision, reservation=reservation)


__all__ = [
    "BIRTH_HALO", "TEMPLATE_ROWS", "admit_windows", "attach_newborn", "birth_decision",
    "birth_materializer", "birth_that_fits", "birth_windows", "materialize_streamed_spawn",
    "plan_birth_windows", "step_work_on_the_card", "windows_device_bytes",
]

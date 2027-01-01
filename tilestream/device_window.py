"""Plan one reusable compute window over the offline child's device arrays.

The device store aliases the live restart and geography inventories. Only
the window executes a step. The full-domain RK temporaries and NSSL binding
are needed during initialization but can be retired before making the window.
"""
from __future__ import annotations

import math

from tilestream import spec


def eligible(cfg, options):
    from gpuwm.core import regional_speed
    return (bool(getattr(options, "resident_snapshot_bytes", 0))
            and getattr(cfg, "mp_physics", 0) == 18
            and cfg.nssl_2moment_on and cfg.specified and not cfg.nested
            and not cfg.ifire and not cfg.chem_sets and not cfg.use_adaptive_time_step
            and options.write_mode == "ring"
            and regional_speed.fast_defaults_active()
            and not regional_speed._adjoint_attached())


def price(fp, specs):
    """Both peaks, priced separately. No second copy of the live store."""
    from tilestream.rings import build_ring_plan
    from gpuwm.downscale_pricing import STEP_WORKSPACES, SNAPSHOT_RESIDUAL

    model = fp.prepared_memory
    fixed = model.fixed_terms()
    cfg = model.cfg
    nx, ny = cfg.nx, cfg.ny
    domain = model._domain(nx, ny)
    snapshot = fixed["resident_snapshot_bytes"]
    if not model.snapshot_released:
        # The retained snapshot price includes RUC work allocated on
        # the first step. Only a window ever takes that step.
        snapshot -= int(SNAPSHOT_RESIDUAL * sum(
            x.nbytes for x in domain.items if x.name in STEP_WORKSPACES))
    nssl = sum(x.nbytes for x in domain.items if x.name == "nssl2_driver_state")
    kept = max(snapshot - domain.rebuilt_state_bytes - nssl,
               math.ceil(fp.store_bytes(nx * ny * cfg.nz)))
    ring = build_ring_plan(specs)
    # Upper bound by the largest staggered area applied to all carriers.
    band = math.ceil(kept * max(ring.plane_cells.values()) / (nx * ny))
    x, y = specs[0].cnx, specs[0].cny
    window = model.buffer_bytes(x*y*cfg.nz, (x, y))
    common = sum(fixed[k] for k in ("cuda_context_bytes", "unmodelled_bytes",
                                     "k_tables_bytes", "physics_tables_bytes"))
    common += model.snapshot_local_bytes
    # A large-eddy nest is built with arrays its windows do not keep. The windows alone were priced, and 340 x 340 x 64
    # held 165 MiB more than its price before the first step.
    build = max(snapshot + common, model.offline_build_bytes)
    sweep = kept + band + window + common
    return dict(build_bytes=build, store_bytes=kept, ring_bytes=band,
                window_bytes=window, fixed_bytes=common, sweep_bytes=sweep,
                outside_pool_bytes=(fixed["cuda_context_bytes"] + fixed["unmodelled_bytes"]
                                    + model.snapshot_local_bytes),
                vram_bytes=max(build, sweep), window=(x, y))


def choose(cfg, options, machine, fp, halo):
    """Try the fewest windows, then the least repeated halo work."""
    from tilestream import autoplan
    if fp.prepared_memory is None or not fp.prepared_memory.snapshot_road:
        return None
    nx, ny = int(cfg.nx), int(cfg.ny)
    budget = int(autoplan.budget_for(machine, fp))
    if fp.prepared_memory.offline_build_bytes and machine.vram_headroom in (autoplan.VRAM_HEADROOM, 0.0):
        # The build and the outside of the pool are measured, first use included, so nothing general is kept free beside
        # them but as much as the program's own CUDA context: what is free beside it, for a price that holds it. The
        # review and the run ask here with the same reading.
        budget = int(machine.vram_bytes if machine.vram_free_bytes is None else machine.vram_free_bytes)
        if machine.vram_beside_context_bytes is not None:
            budget = min(budget, int(machine.vram_beside_context_bytes))
    band = max(1, autoplan.edge_band(cfg, halo))
    limit = options.max_redundancy
    if limit is None:
        limit = autoplan.MAX_REDUNDANCY
    if nx <= 2 * halo or ny <= 2 * halo:
        return None
    # Only tile counts expressible by the public (tile_nx, tile_ny)
    # parameters. The first internal window must start outside the
    # physical boundary forcing band, even after halo extension.
    def choices(n):
        for count in range(1, (n - 2 * halo) // band + 1):
            size = -(-n // count)
            if -(-n // size) == count:
                yield count, size, spec.balanced_window(n, count, halo)

    candidates = []
    for ax, width, wx in choices(nx):
        for ay, height, wy in choices(ny):
            count = ax * ay
            if count == 1:
                continue
            red = count * wx * wy / (nx * ny)
            if limit is not False and red > limit:
                continue
            candidates.append((count, red, width, height))
    for count, red, width, height in sorted(candidates):
        windows = spec.plan_tiles(nx, ny, width, height, halo,
                                  False, balance_edges=True)
        terms = price(fp, windows)
        if terms["build_bytes"] > budget or terms["store_bytes"] > budget:
            return None
        if terms["vram_bytes"] <= budget:
            return width, height, count, red, budget, terms
    return None


def retire(state, cfg):
    """The outer state remains the history and restart owner, never a solver."""
    import cupy as cp
    from gpuwm.core.preflight import shared_dycore_state_symbols, scratch_slot_uses_arena
    from gpuwm.core.device_inventory import state_array_shapes

    # The setup/restore stream may still be reading the rebuildable rows.
    cp.cuda.runtime.deviceSynchronize()
    for name in shared_dycore_state_symbols(cfg) & state_array_shapes(cfg).keys():
        if isinstance(getattr(state, name, None), cp.ndarray):
            setattr(state, name, None)
    _rejoin_zeros(state.physics, cfg, cp)
    state.physics.nssl2_binding = None
    for slot in tuple(state._scratch):
        if slot.startswith(("nssl2_", "hail_")) and scratch_slot_uses_arena(slot):
            del state._scratch[slot]
    cp.get_default_memory_pool().free_all_blocks()


def _rejoin_zeros(driver, cfg, xp):
    """Retain the held-tendency zero backing across a child restart.

    PhysicsTendencies.zeros constructs views, but restore_restart restores
    every component separately. On this road the child has already been
    restored before we attach the store. Only merge the components with
    no producer, verifying every bit first (including the sign of zero).
    No logical member is removed from the checkpoint or tile inventory.
    """
    from gpuwm.core.physics_inventory import held_zero_cumulus_components

    members = []
    for rates, keys in (
        (driver.cumulus_tendencies, held_zero_cumulus_components(cfg)),
        (driver.radiation_tendencies, ("ru", "rv", "rqv", "rqc")),
    ):
        for name in keys:
            a = getattr(rates, name, None)
            if isinstance(a, xp.ndarray) and a.dtype == xp.float32 and a.flags.c_contiguous:
                members.append((rates, name, a))
    if len(members) < 2:
        return
    if bool(xp.stack([xp.any(a.view(xp.uint32)) for _, _, a in members]).any()):
        return
    flat = max((a for _, _, a in members), key=lambda a: a.size).reshape(-1)
    for rates, name, a in members:
        setattr(rates, name, flat[:a.size].reshape(a.shape))

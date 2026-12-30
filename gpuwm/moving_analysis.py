"""Prepare a single future analysis and its boundaries beside a resident child."""

from dataclasses import fields, is_dataclass, replace
from concurrent.futures import Future, TimeoutError
from contextvars import ContextVar
from queue import Empty, SimpleQueue
from types import MappingProxyType
from pathlib import Path


def _identity(contract, placement, cfg, backend, origin):
    binding = contract.physics_binding
    # The output alarm does not enter the spatial or vertical operators.
    # The runner validates its new cadence before reaching this handoff.
    settings = (tuple((f.name, repr(getattr(cfg, f.name))) for f in fields(cfg)
                      if f.name != "output_interval_s")
                if is_dataclass(cfg) else repr(cfg))
    return (placement, settings, backend, origin, binding.evidence_sha256,
            binding.domain_id, binding.mp_physics, binding.morr_rimed_ice, binding.hail_opt,
            contract.geometry_sha256, contract.interval_seconds,
            tuple((frame.path.name, frame.valid_time) for frame in contract.frames))


def _build(slot, folder, pending, contract, cfg, backend, placement, origin):
    """The worker never accepts inputs or publishes a frame for the runner."""
    from gpuwm import offline_child as child
    from gpuwm.moving_publication import holding
    from gpuwm.moving_window import window_scope

    cut, staged = pending
    segment = cut[0]
    ground = staged[1]
    paths = [folder / f.path.name for f in segment.frames]
    next_contract = child.validate_parent_history(
        paths, max_boundary_interval_seconds=contract.max_boundary_interval_seconds,
        physics_binding=contract.physics_binding)
    if contract.interval_seconds > next_contract.interval_seconds:
        # The chain's longest interval, as the next runner takes it.
        next_contract = replace(next_contract, interval_seconds=contract.interval_seconds)
    place = replace(placement, parent_nx=segment.window_nx, parent_ny=segment.window_ny,
                    i_parent_start=segment.child_i - segment.window_i + 1,
                    j_parent_start=segment.child_j - segment.window_j + 1)
    if slot.stop.is_set() or place != placement:
        return None
    if origin is not None:
        # A continuous child counts from the original forecast start.
        # Match the next runner's segment length plus carried seconds,
        # including a shortened final segment. Keep the full settings
        # check in take(), and build the state with those same settings.
        cfg = replace(cfg, run_seconds=(next_contract.end_time - origin).total_seconds())
    identity = _identity(next_contract, place, cfg, backend, origin)
    here = slot.here
    slot.kept = kept = None if origin is None or here is None else _kept(cfg, (
        (segment.child_i - here.child_i) * placement.parent_grid_ratio,
        (segment.child_j - here.child_j) * placement.parent_grid_ratio))
    options = dict(backend=backend, target_mp_physics=cfg.mp_physics,
                   child_cfg=cfg, child_eta_levels=cfg.eta_levels, geography=ground,
                   batch_levels=slot.levels)
    with window_scope(True), holding() as notices:
        initial = child.interpolate_parent_initial_state(
            paths[0], place, physics_binding=contract.physics_binding, _kept=kept, **options)
        if slot.stop.is_set():
            return None
        boundaries = child.build_offline_lateral_boundaries(
            next_contract, place, spec_bdy_width=cfg.spec_bdy_width,
            spec_zone=cfg.spec_zone, relax_zone=cfg.relax_zone,
            initial_state=initial, **options, **({} if origin is None else {"clock_origin": origin}))
        if notices:
            return None  # Preserve any unusual diagnostics on the ordinary route.
        result = identity, ground, cut[2], initial, boundaries
        if (origin is not None and getattr(cfg, "sf_surface_physics", 0) == 3
                and not slot.stop.is_set()):
            surface = _prepare_surface(paths[0], place, ground, cfg, origin, initial)
            if surface is not None and not notices:
                return (*result, surface)
    return result


def _kept(cfg, shift):
    """The ground whose start the carry replaces, or None for a start of every column: after a move too far, and for a
    child that stays where it is, whose arrays go on without a merge."""
    from gpuwm.core.regional_speed import fast_defaults_active
    from gpuwm.moving_start import kept_ground

    wanted = any(shift) and cfg.eta_levels is not None and fast_defaults_active()
    return kept_ground(cfg, shift) if wanted else None


def _prepare_surface(frame, placement, ground, cfg, origin, initial):
    """Private RUC state on the exact cut and terrain that will be checked by take."""
    import os
    from gpuwm.config import soil_layer_count
    from gpuwm.core.build_spill import available_host_bytes
    from gpuwm.core.regional_speed import strict_requested
    from gpuwm.offline_child import GROUND_WATER_FIELDS
    from gpuwm.offline_child_geography import surface_on_child_geography

    if strict_requested() or os.environ.get("GPUWM_FAST_DEFAULTS", "").strip() == "0":
        return None
    try:
        layers = soil_layer_count(cfg)
        # Keep room for one parent read, remap work and the retained output.
        if available_host_bytes() <= (1 << 30) + (256 + 64 * layers) * cfg.nx * cfg.ny:
            return None
        surface = surface_on_child_geography(
            frame, placement=placement, geography=ground, num_soil_layers=layers,
            valid_time=origin, terrain_child=initial.fields["HGT"],
            psfc=initial.fields["PSFC"], ground_water=GROUND_WATER_FIELDS)
        return (layers, True), surface
    except Exception:
        # A failed speculative operation still receives its ordinary
        # diagnostic on the foreground path, at the original address.
        return None


_worker = ContextVar("preparing_next_window", default=None)


class _DeviceWork:
    """Run device calls between steps, never during CUDA graph capture.

    The worker requests just the horizontal interpolation. Once it has
    the host arrays it can perform the full vertical balance independently.
    Nothing device-resident leaves the stepping thread.
    """

    def __init__(self, stop, limit):
        self.stop = stop
        self.limit = limit
        self.queue = SimpleQueue()
        self.pool = None

    def request(self, function):
        result = Future()
        self.queue.put((function, result))
        while not result.done():
            if self.stop.is_set():
                raise RuntimeError("moving child stopped")
            try:
                return result.result(timeout=0.05)
            except TimeoutError:
                pass
        return result.result()

    def _execute(self, function):
        import cupy as cp

        if self.pool is None:
            self.pool = cp.cuda.MemoryPool()
            self.pool.set_limit(size=self.limit)
        with cp.cuda.using_allocator(self.pool.malloc):
            return function()

    def service(self, timeout=0):
        try:
            function, result = self.queue.get(timeout=timeout)
        except Empty:
            return
        try:
            result.set_result(self._execute(function))
        except Exception:
            # Do not send a traceback holding GPU fields to another thread.
            result.set_exception(RuntimeError("prepare on the admitted segment instead"))
        del function
        if self.pool is not None:       # the child under way has the card between two jobs
            self.pool.free_all_blocks()


def horizontal(function):
    """Marshal only speculative CUDA work onto the solver thread."""
    slot = _worker.get()
    if slot is None:
        return function()
    if slot.stop.is_set():
        raise RuntimeError("moving child stopped")
    return function() if slot.jobs is None else slot.jobs.request(function)


def copy_to_host():
    return _worker.get() is not None


def service():
    from gpuwm.moving_window import _current

    slot = _current.get()
    if slot is not None and slot.jobs is not None:
        slot.jobs.service()


def _prepare(slot, folder, pending, contract, cfg, backend, placement, origin):
    result = pending.result()
    if result is None or result[1] is None or slot.stop.is_set():
        return None
    token = _worker.set(slot)
    try:
        return _build(slot, folder, result, contract, cfg, backend, placement, origin)
    finally:
        _worker.reset(token)


def _beside(contract, placement, cfg, room):
    """Price the interpolation beside the running child: whole, else in level batches.

    ``(bytes, levels)``, or ``None`` when one level at a time has no room
    either.  The batches start as the runner's own do, and give the same words.
    The price is a fresh process's: the context in it is already the running
    child's, and what is free was read beside it.
    """
    from gpuwm.offline_child_run import _interpolation_price

    largest = max(placement.parent_nx * placement.parent_ny, cfg.nx * cfg.ny)
    levels = None
    while True:
        price = _interpolation_price(contract, placement, cfg, own_terrain=True,
                                     batch_levels=levels)
        need = price.need_bytes - price.terms["cuda_context"]
        if need < room:
            return need, levels
        if levels == 1:
            return None
        levels = min(8, max(1, (8 << 20) // largest)) if levels is None else levels // 2


def begin(contract, placement, cfg, backend, edge, peak, clock_origin=None, *, card_free=None):
    """After first step, with an admitted live solver and its actual backend.

    ``peak`` is what the running child was admitted at, whole or in tiles
    that keep its fields on the card, and ``card_free`` what the card had for
    it: a declared card can be smaller than the one the run is on.

    ``clock_origin`` is what this segment's clock counts from.  The next one
    counts from there as well when the chain goes on whole (``one_ground``),
    and from its own first frame otherwise.
    """
    from gpuwm.moving_window import _current

    slot = _current.get()
    if (slot is None or slot.pending is None or slot.analysis is not None
            or slot.build is None or edge.policy not in ("linear", "fixed")
            or cfg.mp_physics != contract.source_mp_physics or cfg.eta_levels is None
            or backend not in ("cpu", "cuda")):
        return
    from gpuwm.core.build_spill import available_host_bytes
    from gpuwm.downscale_pricing import analysis_host_bytes
    from gpuwm.io.history_layout import history_frame_bytes

    try:
        # The previous simulation and its writer are live, including
        # potentially two pinned output frames and the encoder's copies.
        if available_host_bytes() <= analysis_host_bytes(cfg) + 4 * history_frame_bytes(cfg):
            return
        if backend == "cuda":
            import cupy as cp
            from gpuwm.core.preflight import EXTERNAL_MARGIN_BYTES
            if not peak:
                return
            # The child is resident: what its pool holds is no longer free, so
            # only the rest of its price is kept back for it, and what the
            # admission keeps back for other programs.
            free, _ = cp.cuda.runtime.memGetInfo()
            held = cp.get_default_memory_pool().total_bytes()
            if card_free is not None:
                free = min(free, card_free - held)
            fits = _beside(contract, placement, cfg,
                           free - max(0, peak - held) - EXTERNAL_MARGIN_BYTES)
            if fits is None:
                return
            limit, slot.levels = fits
            slot.jobs = _DeviceWork(slot.stop, limit)
        slot.analysis = slot.executor.submit(
            _prepare, slot, Path(slot.staging.name) / "window", slot.pending,
            contract, cfg, backend, placement, clock_origin if slot.one_ground else None)
    except (ValueError, OSError, RuntimeError, MemoryError):
        return  # Foreground preparation still owns every refusal.


def take(contract, placement, cfg, backend, geography, edge, clock_origin=None, *, surface_for=None, shift=None):
    """Consume once, only after actual input, terrain, pricing and memory checks.

    ``shift``: the move of the carry that will replace the start on shared ground.  A start that left that ground out
    serves this very move and no other.
    """
    from gpuwm.moving_window import _current, _stamp

    slot = _current.get()
    if slot is None or slot.ready is None:
        return None
    ready, slot.ready = slot.ready, None
    identity, ground, cuts, initial, boundaries, *extra = ready
    if slot.kept is not None and (shift is None or slot.kept != _kept(cfg, shift)):
        return None
    if (ground is not geography or edge.policy not in ("linear", "fixed")
            or identity != _identity(contract, placement, cfg, backend, clock_origin)):
        return None
    try:
        if tuple(_stamp(frame.path) for frame in contract.frames) != cuts:
            return None
    except OSError:
        return None

    def rebase(receipt, frame):
        row = dict(receipt)
        row["path"] = str(frame.path.resolve())
        if "source_physics_binding" in row:
            row["source_physics_binding"] = dict(contract.physics_binding.receipt())
        return MappingProxyType(row)

    initial = replace(initial, receipt=rebase(initial.receipt, contract.frames[0]))
    receipts = tuple(rebase(row, f) for row, f in zip(
        boundaries.frame_receipts, contract.frames, strict=True))
    slot.used["start"] = True
    pair = initial, replace(boundaries, frame_receipts=receipts)
    if surface_for is None:
        return pair
    surface = None
    if extra and extra[0][0] == surface_for:
        path = contract.frames[0].path.resolve()
        original = extra[0][1]
        receipt = MappingProxyType(dict(original.receipt, path=str(path)))
        surface = replace(original, path=path, receipt=receipt)
    return (*pair, surface)

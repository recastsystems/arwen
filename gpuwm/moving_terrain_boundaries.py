"""Compute the lateral columns of later moving frames on the child's own terrain."""

from types import SimpleNamespace


def _cold_les(contract, placement, cfg):
    """The single-piece TKE runner has no moving publication context.

    The analysis still needs the complete grid. Only the linear later
    frame goes through the same paired windows as the moving child.
    """
    if (contract.source_mp_physics != 18 or getattr(cfg, "mp_physics", None) != 18
            or getattr(cfg, "km_opt", None) != 2 or getattr(cfg, "bl_pbl_physics", None) != 0
            or getattr(cfg, "nz", None) != 64 or len(contract.frames) != 2
            or placement.parent_grid_ratio != 3):
        return False
    from gpuwm.core import regional_speed
    return (regional_speed.fast_defaults_active() and not regional_speed.strict_requested()
            and not regional_speed.wrf_exact_requested() and not regional_speed._adjoint_attached())


def eligible(contract, placement, target_mp, cfg, width):
    from gpuwm.moving_publication import active

    return ((active() or _cold_les(contract, placement, cfg))
            and target_mp in (None, contract.source_mp_physics)
            and 0 < width == getattr(cfg, "spec_bdy_width", None)
            and 2 * width < min(placement.child_nx, placement.child_ny))


def _number_reference(moisture, placement, backend, batch_levels=None):
    """Keep the full child peak for the eight-ULP particle-number tolerance."""
    from gpuwm import offline_child as child
    from gpuwm.ingest.nest_init import POSITIVE_DEFINITE_MOMENTS

    from gpuwm.moving_analysis import copy_to_host

    # The clamp runs inside horizontal(), including on the solver thread
    # when preparing the next segment. Never carry a device array or an
    # interpolation table across that call. The second pair of sides can
    # reuse the single scalar, even if the first pair did not need it.
    owned = copy_to_host()

    def reference(field):
        peak = None

        def read(reduce_peak):
            nonlocal peak
            if peak is None:
                registration = placement.registration("", wrapper="interp")
                full = child._sint_parent(field, registration, backend, batch_levels)
                peak = reduce_peak(child._to_host(full) if owned else full)
            return peak

        return read

    return {name: reference(field) for name, field in moisture.items()
            if name in POSITIVE_DEFINITE_MOMENTS}


def terrain_sides(frame, contract, placement, *, width, reader=None, **options):
    """Read once and retain only the two correctly oriented sides of each pair.

    The first frame still takes the full blend. On every later frame the
    specified and relaxation rows retain the interpolated parent terrain.
    The parent strip reader already implements that rebalance. Its packed
    wind grids have one unused face between the two halves, so every face
    we keep uses the original adjacent masses.
    """
    import time
    from gpuwm import offline_child as child
    from gpuwm.parent_strip import _Window

    if isinstance(reader, _BoundaryReads):
        ready = reader.prepared(frame)
        if ready is not None:
            return ready
    started = time.perf_counter()
    mp = contract.source_mp_physics
    cfg = options["child_cfg"]
    info = child.inspect_parent_history_frame(frame.path, source_mp_physics=mp)
    ready = None if reader is None else reader.take(frame)
    if ready is None:
        ready = child._initial_parent_fields(frame.path, mp, int(getattr(cfg, "use_theta_m", 0)))
    raw, moisture, vertical = ready
    if reader is not None:
        reader.start()
    donors = SimpleNamespace(
        raw=raw, moisture=moisture, vertical=vertical, info=info,
        number_reference=_number_reference(moisture, placement, options["backend"],
                                           options.get("batch_levels")))

    sides = {}
    for axis, pair in enumerate((("west", "east"), ("south", "north"))):
        state = child.interpolate_parent_initial_state(
            frame.path, _Window(placement, width, axis), _donors=donors,
            source_mp_physics=mp, physics_binding=contract.physics_binding, **options)
        held, receipt = child._own_geography_boundary_sides(
            state, path=frame.path, child_cfg=cfg, spec_bdy_width=width,
            started=started, _donors=donors)
        sides.update((side, held[side]) for side in pair)
        del state, held
    return info.valid_time, receipt, sides


class _BoundaryReads:
    """At most one later parent decoded beside foreground preparation."""

    def __init__(self, contract, cfg, reserve):
        self.contract = contract
        self.sides = {}
        self.frames = iter(contract.frames[1:])
        self.source = contract.source_mp_physics
        self.moist = int(cfg.use_theta_m)
        self.reserve = reserve
        self.pending = None

    def prepared(self, frame):
        from gpuwm.moving_publication import _stamp

        ready = self.sides.pop(id(frame), None)
        if ready is not None:
            version, result = ready
            try:
                if _stamp(frame.path) == version:
                    return result
            except OSError:
                pass
        return None

    def during_remap(self, remap, placement, ground, cfg, backend, levels):
        """The host owns all initial arrays now. Only the solver issues CUDA work."""
        from contextvars import copy_context
        from gpuwm.child_inputs import read_beside, _settled
        from gpuwm.core import portable_math, regional_speed
        from gpuwm.core.build_spill import available_host_bytes
        from gpuwm.ingest.cpu_backend import automatic_workers
        from gpuwm.ingest.preparation_workers import cpu_budget
        from gpuwm.moving_publication import active, holding, _stamp

        contract = self.contract
        if (not active() or not regional_speed.fast_defaults_active()
                or regional_speed.strict_requested() or cfg.mp_physics != 18
                or cfg.nx > 512 or cfg.ny > 512 or cfg.nz > 80
                or levels is not None or ground is None):
            return remap()
        workers = automatic_workers()
        free = cpu_budget()["available_cpus"] - workers
        # Keep the admitted solver's entire allowance, including one
        # foreground read, plus space for the later parent and the sides.
        if free < 1 or available_host_bytes() <= self.reserve + (2 << 30):
            return remap()

        # Give the small paired edge kernels a single coordinator. Use
        # the remaining native workers on the full remap. The reader has
        # its own bounded slot and no device calls.
        def run():
            with portable_math.worker_limit(max(1, workers - 1)):
                return remap()

        task = read_beside(copy_context().run, run)
        if task is None:
            return remap()
        try:
            with portable_math.worker_limit(1):
                for frame in contract.frames[1:6]:
                    if task.done() or available_host_bytes() <= self.reserve + (1 << 30):
                        break
                    if not _settled(frame.path.stat()):
                        break
                    version = _stamp(frame.path)
                    with holding() as events:
                        result = terrain_sides(
                            frame, contract, placement, width=cfg.spec_bdy_width, reader=self,
                            target_mp_physics=cfg.mp_physics, morr_rimed_ice=None,
                            backend=backend, child_eta_levels=cfg.eta_levels,
                            child_cfg=cfg, geography=ground, batch_levels=levels)
                    if events or _stamp(frame.path) != version:
                        break
                    self.sides[id(frame)] = version, result
        except Exception:
            # Do not move any refusal forward. The ordinary boundary
            # builder rereads the failed frame in the original order.
            pass
        return task.result()

    def start(self):
        from gpuwm.core.build_spill import available_host_bytes
        from gpuwm.offline_child import InitialDonors

        frame = next(self.frames, None)
        if frame is not None and available_host_bytes() > self.reserve:
            donors = InitialDonors(frame.path)
            donors.start(frame.path, self.source, self.moist)
            self.pending = (frame, donors)

    def take(self, frame):
        pending, self.pending = self.pending, None
        if pending is not None and pending[0] is frame:
            # Includes the regular settled-file and post-read identity checks.
            # A changed input or failed read goes through the foreground reader.
            return pending[1].ready(frame.path)
        return None


def start_reads(contract, placement, cfg, *, backend="cpu"):
    """After admission only. Reuse the invocation's bounded input pool."""
    from gpuwm import downscale_pricing

    if len(contract.frames) < 2 or not eligible(
            contract, placement, cfg.mp_physics, cfg, cfg.spec_bdy_width):
        return None
    from gpuwm.ingest.cpu_backend import automatic_workers
    from gpuwm.ingest.preparation_workers import cpu_budget

    cpus = cpu_budget()["available_cpus"]
    if cpus < 2 or (backend == "cpu" and automatic_workers() >= cpus):
        return None
    levels = contract.frames[0].dimensions["bottom_top"]
    cells = placement.parent_nx * placement.parent_ny * levels
    reserve = (downscale_pricing.analysis_host_bytes(cfg)
               + cells * downscale_pricing.ANALYSIS_BYTES_PER_CELL)
    reader = _BoundaryReads(contract, cfg, reserve)
    reader.start()
    return reader

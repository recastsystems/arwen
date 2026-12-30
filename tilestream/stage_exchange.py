"""Per-RK-stage seam exchange for a split (ranked) run.

THE HALO A SPLIT RUN PAYS.  A rank's window carries a halo of cells it does
not own, recomputed every step so the owned cells see the same neighbours they
would on one card.  When the ranks exchange only after the whole step, the
halo must cover the whole step's dependency cone:
:func:`tilestream.harness.halo_radius`, ``(3 + 1) + (3 + ns // 2) + (3 + ns)``
cells, 25 at the acoustic ceiling ``ns = 10`` of a 6 km run whose adaptive
step may reach 72 s.  Every one of those cells is computed twice, once by its
owner and once by its neighbour, on every field and in every scheme.

This module refreshes the halo between RK stages instead.  At each exchange
every rank's stage-advanced fields (the dry prognostics, every
transported scalar and the few stage-carried work arrays, :func:`stage_arrays`)
are exchanged across the seams, so the next stage starts from a halo that is
exact again and the halo only has to cover ONE stage's cone:
:func:`tilestream.harness.stage_halo_radius`, ``3 + ns`` and one cell for a
limited transport, 14 at ``ns = 10``.
When the allocated halo covers the first two RK3 stages at the live
sound-step count, the ranks can wait until after stage 2 to exchange
(:func:`tilestream.harness.first_stages_halo_radius`).
The whole-step exchange still moves every seam carrier, including the
winds and geopotential it can send during microphysics.

What a stage reads, and why the list is complete:

* the stage-advanced fields of the previous stage -- exchanged here or
  still exact within the next stage's reach;
* the time-t copies and the held once-per-step tendencies (Smagorinsky,
  sixth-order filter, the held lateral-boundary scalar tendency), built at
  the step's start from fields the post-step exchange made exact across the
  whole window, with a reach no wider than the advection stencil the stage
  radius already pays;
* diagnostics the stage rebuilds from the above at its start (p, al, alt,
  the coupled fluxes, the acoustic perturbations) -- column-local or within
  the same stencil;
* the emdiv mass-divergence tendency the acoustic loop of stage k leaves for
  stage k+1 (WRF zeroes MUDF on the first stage only) and, in strict
  numerics, WRF's carried stage mass ``muts`` -- exchanged here as
  ``scratch/`` members.

Chemistry species and the SFIRE fire grid also advance inside the step and
are not listed; :func:`refusal` keeps the whole-step halo for them.
"""
from __future__ import annotations

import threading

#: Dry prognostics every RK stage advances (gpuwm.core.state.DomainState).
DRY_STAGE_FIELDS = ("u", "v", "w", "php", "thp", "mup")

#: Work arrays one stage leaves for the next (gpuwm.core.dycore.step): the
#: emdiv filter's MUDF, and strict numerics' carried stage masses.
STAGE_SCRATCH = ("acoustic_mudf", "wrf_exact_muts", "acoustic_wrf_muts")


def refusal(cfg):
    """Why ``cfg``'s split run keeps the whole-step halo, or None.

    Each reason names a field that advances inside the step but is not in
    :func:`stage_arrays`: a stage-wide halo would leave its halo cells stale
    inside the next stage's reach, and the owned cells next to a seam would
    read them.
    """
    if getattr(cfg, "chem_sets", ""):
        return ("chem_sets is on: chemistry species advance every RK stage "
                "(gpuwm.core.chem_transport.advance_chem_stage) and are not "
                "in the stage seam list")
    if int(getattr(cfg, "ifire", 0) or 0) == 2:
        return ("ifire = 2: the fire grid and its atmosphere coupling are "
                "joined through the host store after the step, not between "
                "RK stages")
    return None


def stage_arrays(state) -> dict:
    """``{carrier key: device array}`` the next RK stage reads from this one.

    Taken from the live state at each exchange: the moist registry
    (:func:`gpuwm.core.moist.moist_species`, the list the stage's scalar
    update itself loops over: every microphysics mass and number, QKE, the
    PBL scalars, passive tracers, the lightning scalars, prognostic ozone),
    prognostic TKE, and the stage-carried scratch slots that exist.
    """
    from gpuwm.core.moist import moist_species

    out = {}
    names = DRY_STAGE_FIELDS
    if getattr(state, "qv", None) is not None:
        names = names + tuple(moist_species(state))
    names = names + ("tke",)
    for name in dict.fromkeys(names):
        value = getattr(state, name, None)
        if value is not None:
            out[f"state/{name}"] = value
    scratch = getattr(state, "_scratch", None) or {}
    for slot in STAGE_SCRATCH:
        value = scratch.get(slot)
        if value is not None:
            out[f"scratch/{slot}"] = value
    return out


EARLY = frozenset(("state/u", "state/v", "state/w", "state/php"))
DRY = EARLY | {"state/thp"}
_LATE = {
    8: {"state/nr", "state/ni"},
    18: {f"state/{name}" for name in (
        "qndrop", "qnr", "qni", "qns", "qng", "qnh", "qnn", "qvolg", "qvolh")},
}


def stage_groups(cfg, names):
    """Partition the actual stage inventory in copy-stream order.

    DRY is final after small_step_finish. Both scalar routes use mean
    ru_m/rv_m/ww_m, time-t and new column masses, scalar arrays and held
    sources. Even the flow-dependent rings use the mean fluxes. Open
    zero-gradient boundaries could still rewrite dry cells, so stay whole
    there. No scalar launch touches the five live dry arrays.

    MASS follows the scalar updates, including their halo writes and the
    rolling buffer rotation. Stage 3 needs mup, MUDF and all water masses
    for fluxes, EOS, calc_cq, buoyancy and the acoustic solve. Keep every
    unclassified carrier here. Nothing intervenes before the compute wait.

    LATE contains only number and volume fields. The joined stage unit
    and the acoustic kernels use masses or their cq coefficients. Dry
    lateral forcing never accesses scalar frames. Scalar sources are set
    up before the loop and scalar_pack._lateral captures on stage 1, then
    reuses the frame inside transport. Wait before the entire last scalar
    call, including preparation, edge writes and restoration of live
    buffers, for both incoming halos and outgoing reads of owned cells.
    """
    names = set(names)
    dry = names & DRY
    late = names.intersection(_LATE.get(getattr(cfg, "mp_physics", 0), ()))
    return dry, names - dry - late, late


def can_group(run, *, strict):
    """Common eligibility, decided for the entire domain before dispatch."""
    cfg = run.cfg
    return (not strict and not getattr(run, "hosts", None)
            and getattr(run, "step_mode", "threads") == "threads"
            and getattr(cfg, "rk_ord", 3) == 3
            and not any(getattr(cfg, key, False) for key in (
                "open_x", "open_y", "polar", "ifire", "chem_sets", "dfi_opt"))
            and getattr(cfg, "dt", 1) > 0
            and all(getattr(tile, "qv", None) is not None
                    and getattr(tile, "tke", None) is None
                    and getattr(tile, "chem", None) is None
                    and getattr(tile, "_dfi_diagnostics", None) is None
                    for tile in run.tiles))


def can_send_early(run, *, strict):
    """Only forced edges and a known read-only tail can release EARLY."""
    cfg = run.cfg
    if (not can_group(run, strict=strict)
            or not (getattr(cfg, "specified", False) or getattr(cfg, "nested", False))
            or any(getattr(cfg, key, False) for key in (
                "obs_nudge_opt", "madwrf_opt", "traj_opt", "dm_has_traj",
                "spp_conv", "spp_lsm", "spp_pbl"))
            or getattr(run, "post_step_hook", None) is not getattr(run, "_history_hook", None)
            or getattr(run, "_ensemble_stochastic_lease", None) is not None
            or getattr(run, "_iau_sweep_lease", None) is not None):
        return False
    owners = ("_ensemble_stochastic", "_iau_forcing", "_iau_after_step", "radar_tten_forcing",
              "_surface_fdda_owner", "_fddaobs_graph", "_px_inputs_owner",
              "_spectral_nudging_graph", "_spectral_nudging_owner", "_trajectory")
    return all(getattr(getattr(tile, "physics", None), "fire", None) is None
               and all(getattr(tile, key, None) is None for key in owners)
               for tile in run.tiles)


class _StageBatch:
    """One packet per seam with its own events for both rounds."""

    def __init__(self, run):
        import cupy as cp

        self.run = run
        self.ngpu = len(run.devices)
        self.channels = None
        self.phases = None
        self.remote = None
        self.stepped, self.packed, self.unpacked = [], [], []
        for dev in run.devices:
            with cp.cuda.Device(dev):
                self.stepped.append(cp.cuda.Event(disable_timing=True))
                self.packed.append(cp.cuda.Event(disable_timing=True))
                self.unpacked.append(cp.cuda.Event(disable_timing=True))

    def bind(self, channels, phase_ids=None, *, split=False):
        import cupy as cp
        from tilestream import multigpu

        self.phases = multigpu._channel_phases(channels, phase_ids)
        self.arrived = []
        for ch in channels:
            with cp.cuda.Device(ch.src_dev):
                self.arrived.append(cp.cuda.Event(disable_timing=True))
        self.x_sent = {}
        if split and len(self.phases) == 2:
            # Last send on each local copy stream. An x pack spans even
            # the y halo, so finish those reads before the y unpack.
            self.x_sent = {ch.seam.src_gpu: self.arrived[k] for k, ch in self.phases[0]}
        self.round_done = []
        for _ in self.phases[1:]:
            row = []
            for dev in self.run.devices:
                with cp.cuda.Device(dev):
                    row.append(cp.cuda.Event(disable_timing=True))
            self.round_done.append(row)
        self.channels = channels

    def record(self, rank):
        import cupy as cp

        with cp.cuda.Device(self.run.devices[rank]):
            self.stepped[rank].record(self.run.compute_streams[rank])

    def issue(self, arrays):
        import cupy as cp

        run = self.run
        batched = run.batched_seam_copies
        for p, group in enumerate(self.phases):
            for k, ch in group:
                s = ch.seam.src_gpu
                gate = self.stepped[s] if p == 0 else self.round_done[p - 1][s]
                with cp.cuda.Device(ch.src_dev):
                    stream = run.copy_streams[s]
                    stream.wait_event(gate)
                    if batched:
                        ch.pack_batched(arrays[s], stream)
                    else:
                        ch.pack(arrays[s], stream.ptr)
                    ch.transfer(stream.ptr)
                    self.arrived[k].record(stream)
            for k, ch in group:
                d = ch.seam.dst_gpu
                gate = self.stepped[d] if p == 0 else self.round_done[p - 1][d]
                with cp.cuda.Device(ch.dst_dev):
                    stream = run.unpack_streams[d]
                    stream.wait_event(self.arrived[k])
                    stream.wait_event(gate)
                    ch.transfer_finish(stream.ptr)
                    if batched:
                        ch.unpack_batched(arrays[d], stream)
                    else:
                        ch.unpack(arrays[d], stream.ptr)
            if self.remote is not None:
                self.remote.issue(
                    p, gate=lambda g, p=p: (self.stepped[g] if p == 0
                                            else self.round_done[p - 1][g]),
                    arrays=arrays, copy_streams=run.copy_streams,
                    unpack_streams=run.unpack_streams)
            if p < len(self.phases) - 1:
                for g, dev in enumerate(run.devices):
                    with cp.cuda.Device(dev):
                        if g in self.x_sent:
                            run.unpack_streams[g].wait_event(self.x_sent[g])
                        self.round_done[p][g].record(run.unpack_streams[g])
        for g, dev in enumerate(run.devices):
            with cp.cuda.Device(dev):
                self.unpacked[g].record(run.unpack_streams[g])
                self.packed[g].record(run.copy_streams[g])

    def wait(self, rank):
        """Protect local sources and all receive buffers before reuse."""
        import cupy as cp

        with cp.cuda.Device(self.run.devices[rank]):
            compute = self.run.compute_streams[rank]
            compute.wait_event(self.packed[rank])
            for event in self.unpacked:
                compute.wait_event(event)


class StageExchange(_StageBatch):
    """Rank 0 issues copies after all compute gates have been recorded.

    The ordinary boundary has two meetings. The first gathers producer
    events, the second publishes the waits for MASS and all LATE events.
    MASS ends on the same two streams behind DRY, so its waits cover both.
    Each rank can wait for LATE at its own last scalar call without meeting
    again. DRY needs only the producer meeting once the buffers are built.
    The other ranks can queue scalar work while rank 0 issues DRY, and
    cannot pass the next boundary without it. EARLY uses both meetings so
    even the first returning rank finds its receives queued.

    A failed worker aborts both barriers. The sweep resets them before
    dispatching another step. No host wait for device completion is needed
    after the initial allocation.
    """

    grouped = False
    early = None

    def __init__(self, run):
        super().__init__(run)
        self._pre = threading.Barrier(self.ngpu)
        self._post = threading.Barrier(self.ngpu)
        self.names = None
        self.exchanges = 0
        self.exchanges_skipped = 0
        self.skip_first = False
        self.seam_bytes = 0
        self.dry = self.mass = self.late = None

    def abort(self) -> None:
        self._pre.abort()
        self._post.abort()

    def reset(self, *, strict: bool, overlap=True, early=None, timing=None) -> None:
        """Re-arm the barriers and decide once, before dispatching any rank."""
        from tilestream.harness import first_stages_halo_radius

        # The adaptive clock can change the reach every step.  A rank
        # deciding alone could leave the others waiting at the barrier.
        # Keep both exchanges across hosts and for WRF's carried stage
        # masses or prognostic TKE, whose combined reach is unproven.
        # RK2 has just one exchange and its second stage takes all ns substeps.
        run = self.run
        self.skip_first = (not strict and not getattr(run, "hosts", None)
                           and getattr(run.cfg, "rk_ord", 3) == 3
                           and all(getattr(tile, "tke", None) is None for tile in run.tiles)
                           and run.halo >= first_stages_halo_radius(run.cfg))
        self.early = early
        self.timing = timing
        self.grouped = overlap and self.ngpu > 1 and can_group(run, strict=strict)
        if self.grouped and self.dry is None:
            self.dry, self.mass, self.late = (_StageBatch(run) for _ in range(3))
            if self.channels is not None:
                self._partition(self.channels, self.names)
                from tilestream import multigpu
                multigpu.settle_new_buffers(run.devices)
        if self._pre.broken:
            self._pre.reset()
        if self._post.broken:
            self._post.reset()

    def _partition(self, channels, names):
        from tilestream import multigpu

        groups = stage_groups(self.run.cfg, names)
        for batch, packet in zip((self.dry, self.mass, self.late),
                                 multigpu._split_channels(channels, *groups)):
            batch.bind(packet, split=True)
        self.dry_names = groups[0]

    def _build(self, arrays) -> None:
        from tilestream import multigpu

        run = self.run
        names = sorted(arrays[0])
        for rank, rank_arrays in enumerate(arrays[1:], start=1):
            if sorted(rank_arrays) != names:
                raise multigpu.MultiGPUError(
                    f"rank {rank} stage fields {sorted(rank_arrays)} differ from "
                    f"rank 0's {names}; a seam band needs the field on both ends")
        channels = []
        for seam in run.seams:
            src, dst = seam.src_gpu, seam.dst_gpu
            bands, size = multigpu._bands(seam, arrays[src], arrays[dst], run.nz,
                                          run.specs[src], run.specs[dst], names)
            channels.append(multigpu._SeamChannel(
                seam, run.devices[src], run.devices[dst], bands, size,
                run._paths[(run.devices[src], run.devices[dst])]))
        hosts = getattr(run, "hosts", None)
        # On several hosts the rounds are the domain's (a host may hold no
        # seam of its own in a round), and the seams to other hosts take
        # NCCL legs of the same bands (tilestream.crosshost).
        if hosts:
            from tilestream.crosshost import CrossHostSeams
            self.remote = CrossHostSeams(run, "stage")
            self.remote.build(arrays, names, "sweep")
        if self.dry is not None:
            self._partition(channels, names)
        self.bind(channels, run.phase_ids if hosts else None)
        # Built inside rank 0's step, with every rank at the barrier.
        multigpu.settle_new_buffers(run.devices)
        self.names = names
        self.seam_bytes = sum(ch.nbytes for ch in channels) + (
            0 if self.remote is None else
            sum(h.nbytes for h in self.remote.halves if h.role == "send"))

    def exchanges_after(self, istage: int) -> bool:
        """Use the decision made by reset for every rank in this step."""
        return istage != 0 or not self.skip_first

    def for_rank(self, rank: int):
        """Bind the callback and its exchange schedule to the same step."""
        def boundary(state, istage):
            self.exchange(rank, istage)

        boundary.exchanges_after = self.exchanges_after
        if self.grouped:
            def dry_ready(state, istage):
                if istage == 1:
                    self._dry_ready(rank)

            def before_final_scalars(state):
                if self.late.channels:
                    self.late.wait(rank)

            boundary.dry_ready = dry_ready
            boundary.before_final_scalars = before_final_scalars
        if self.early is not None:
            def winds_ready(state):
                self.early.record(self.run, rank, state)
                self._meet(rank, lambda: self.early.issue(self.run, self.timing))

            boundary.winds_ready = winds_ready
        return boundary

    def _meet(self, rank, issue, *, publish=True):
        self._pre.wait()
        if rank == 0:
            try:
                issue()
            except BaseException:
                self.abort()
                raise
        if publish:
            self._post.wait()

    def _dry_ready(self, rank):
        building = self.channels is None
        self.dry.record(rank)

        def issue():
            if building:
                self._build([stage_arrays(tile) for tile in self.run.tiles])
            # Other ranks may already be rotating scalar attributes. Only
            # inspect dry pointers until the next meeting.
            self.dry.issue([{key: getattr(tile, key.removeprefix("state/")) for key in self.dry_names}
                            for tile in self.run.tiles])

        self._meet(rank, issue, publish=building)

    def exchange(self, rank: int, istage: int) -> None:
        # The dycore numbers stages from zero.  Count once for the domain,
        # just as rank 0 counts each exchange it issues.
        if not self.exchanges_after(istage):
            if rank == 0:
                self.exchanges_skipped += 1
            return

        split = self.grouped and istage == 1
        batch = self.mass if split else self
        batch.record(rank)
        if split and self.late.channels:
            self.late.record(rank)

        def issue():
            arrays = [stage_arrays(tile) for tile in self.run.tiles]
            if self.channels is None:
                self._build(arrays)
            batch.issue(arrays)
            for g in range(self.ngpu):
                batch.wait(g)
            if split and self.late.channels:
                self.late.issue(arrays)
            self.exchanges += 1

        self._meet(rank, issue)

    def report(self) -> dict:
        out = dict(fields=list(self.names or ()), seam_bytes_per_exchange=self.seam_bytes,
                   exchanges=self.exchanges, exchanges_skipped=self.exchanges_skipped)
        if getattr(self, "remote", None) is not None:
            out["cross_host"] = self.remote.report()
        return out


def required_halo(cfg, *, stage_exchange: bool) -> int:
    """The halo ``cfg`` needs at its own ``time_step_sound``: the stage or
    whole-step radius, plus the seam fiction a specified or nested window
    carries (:func:`tilestream.realcase.seam_fiction_width`)."""
    from tilestream import harness
    from tilestream.realcase import seam_fiction_width

    radius = harness.stage_halo_radius if stage_exchange else harness.halo_radius
    forced = bool(getattr(cfg, "specified", False)) or bool(getattr(cfg, "nested", False))
    return int(radius(cfg)) + (seam_fiction_width(cfg) if forced else 0)

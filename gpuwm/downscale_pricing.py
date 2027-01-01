"""One price and one ``[tiles]`` decision for a standalone offline child.

``gpuwm downscale`` reviews a child before it runs and the child runner
integrates it.  Both used to answer the memory question on their own:
the plan review priced the configured envelope with the itemized
estimator and said ``fits: true``; the runner, minutes later and after it
had already filled the card with the interpolated initial state, the
boundary tables and the physics driver, asked the tile planner with no
estimate and no machine.  The planner then measured the card the process
had just spent on, charged the whole rung's fixed cost against what was
left and refused a child the review had admitted.  Measured on a 10 GiB
card: 7.32 GiB free at review, ``fits true`` at 2.90 GiB of envelope, then
"no tile fits in 3.49 GiB of VRAM" after preprocessing.

This module is the one function both doors call.  Given the child
RunConfig, its ``[tiles]`` options and a planning machine captured before
any device allocation, it builds the experiment, prices it once, stamps
the resident-admission context onto the options the way
:class:`gpuwm.experiment.ExperimentConfig` does for its own tree, and asks
:func:`gpuwm.core.streaming.decide` with that machine and that estimate.
The review writes the answer into the plan; the runner hands the same
answer to ``make_stepper``.  A refusal, when the card is genuinely too
small, is raised here with the measured figure and the way out, before
anything is interpolated or allocated on the device.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from functools import lru_cache

from gpuwm.core import streaming
from gpuwm.core.preflight import ExperimentMemoryEstimate
from gpuwm.core.child_price_terms import price_checked

#: The memory model is start-time independent; the experiment wrapper needs
#: A datetime and the child's real clock comes from the parent frames.
PRICING_EPOCH = datetime(2000, 1, 1, tzinfo=timezone.utc)

#: The basis a plan or a receipt names for the card the decision was taken
#: on: a card this process measured, or a capacity somebody declared.
MEASURED_BASIS = "measured-local"
DECLARED_BASIS = "declared"

#: Stable phrase in ``gpuwm downscale --help`` that says the streamed
#: child's tile price counts the whole-domain snapshot it keeps on the card.
#: A runner that used to shrink ``[tiles] vram_budget_bytes`` because the
#: price missed it looks for this phrase; keep it stable.
CHILD_SNAPSHOT_HELP_PHRASE = "priced with the whole-domain snapshot"

#: Stable phrase in ``gpuwm downscale --help`` that says a host-store
#: streamed child gives the card back to its tile buffers once its store is
#: filled. A runner may look for it.
CHILD_STREAM_HELP_PHRASE = "frees the whole-domain snapshot before its tiles"

#: The estimator categories, at the WHOLE child grid, that the snapshot
#: holds on the card: see :func:`resident_snapshot_bytes`.
SNAPSHOT_CATEGORIES = ("state", "physics", "lbc", "nest", "diagnostic")

#: Scratch items the snapshot's physics driver allocates when it is built
#: (a microphysics scheme's own driver state), matched by name suffix.
SNAPSHOT_SCRATCH_SUFFIXES = ("_driver_state",)

#: Measured over the itemization.  2026-12-10, RTX 5070 Ti,
#: 735x696x49 child (NSSL 2-moment, Shin-Hong, Noah, RTE+RRTMGP): the
#: snapshot reachable from the stepper held 12,260,538,880 B of device
#: arrays; the itemized categories above came to 11,739 MB.  The rest is
#: the NSSL binding's arrays beyond its priced driver state (+0.31 GB) and
#: the boundary tables at the run's own interval count (+0.13 GB).
SNAPSHOT_RESIDUAL = 1.05

#: Priced as physics arrays of the whole domain, but made by the first STEP,
#: at the size of a tile, so a child that is given back before its tiles
#: never holds them.  699x630x49 with RUC on nine levels, RTX 4090: the built
#: child held 11.32 GB and was priced at 12.39 GB, 1.18 GB of it these two.
STEP_WORKSPACES = ("ruc/sfctmp_workspace", "ruc/driver_workspace")


#: Ordinary host memory at its peak, per child cell, while the parent is
#: interpolated and put on the child's terrain: 12.8 GiB for a 699x630x49
#: child and 25.5 GiB for a 999x900x49 one, both from a 396x360x49 parent.
ANALYSIS_BYTES_PER_CELL = 640


def analysis_host_bytes(cfg) -> int:
    """Host memory the parent analysis takes before the child is built.

    NOT PINNED, AND SO NOT IN THE HOST BUDGET.  That budget is the part of
    the computer's RAM that may be page-locked (:mod:`tilestream.host_limit`),
    and the store and a build's host share are checked against it.
    The plan states this beside them, and a run that finds less memory free
    says so.
    """
    return ANALYSIS_BYTES_PER_CELL * int(cfg.nx) * int(cfg.ny) * int(cfg.nz)


def analysis_host_note(cfg) -> str:
    """The interpolation comes before the pinned store and has its own price."""
    return (f"Before filling the store, the conservative upper estimate for child interpolation is "
            f"{analysis_host_bytes(cfg) / (1 << 30):.2f} GiB of ordinary host RAM.")


def resident_snapshot_bytes(exp, estimate, *, released: bool = False) -> int:
    """Whole-grid bytes at initialization before copying into the tile store.

    The estimate includes the physics driver, retained boundary intervals
    and diagnostic arrays. The host store releases these before stepping:
    ``released`` leaves out what only a step makes (:data:`STEP_WORKSPACES`).
    """
    from gpuwm.core import preflight as pf

    if estimate is None:
        return 0
    dc = exp.domains[0]
    domain = pf.estimate_domain(
        dc, spec_bdy_width=exp.spec_bdy_width,
        n_lbc_intervals=int(getattr(estimate, "retained_forcing_intervals", 0) or 0),
        p_top=exp.vertical.p_top, column_chunk=exp.column_chunk)
    # DomainState initializes the severe output and filter planes before
    # the store is filled. Only enabled slots occur in the itemized list.
    from gpuwm.core.severe_diagnostics import PERSISTENT_SET
    initial = set(PERSISTENT_SET)
    if getattr(estimate, "offline_workspace", False):
        from gpuwm.core.output_diagnostics import scratch_shapes
        from gpuwm.core.prepared_tile_memory import with_child_forcing
        from gpuwm.core.uh_diag import TRACKER_WINDOW_SLOTS, UP_HELI_MAX_SLOT

        # Count the union once. The work planes in scratch_shapes are
        # allocated by output_diagnostics.initialize, before the first step.
        initial |= {*scratch_shapes(dc.run), UP_HELI_MAX_SLOT, *TRACKER_WINDOW_SLOTS}
        domain = with_child_forcing(domain, dc.run)
    itemized = sum(item.nbytes for item in domain.items
                   if item.category in SNAPSHOT_CATEGORIES
                   or (item.category == "scratch"
                       and (item.name in initial
                            or item.name.endswith(SNAPSHOT_SCRATCH_SUFFIXES))))
    if released:
        itemized -= sum(item.nbytes for item in domain.items if item.name in STEP_WORKSPACES)
    return int(itemized * SNAPSHOT_RESIDUAL)


@dataclass(frozen=True)
class ChildPricing:
    """The estimate, the decision and the budget it was judged on."""

    #: The decision ``make_stepper`` runs with; ``None`` only when the
    #: options needed a card and none could be planned against.
    decision: streaming.StreamingDecision | None
    #: The itemized estimate, ``None`` when the estimator refused this
    #: configuration (``pricing_error`` then says why).
    estimate: object | None
    #: The ``[tiles]`` options the decision was taken on, with the
    #: resident-admission context stamped so a later ``decide`` on them
    #: answers from the same envelope.
    options: streaming.StreamingOptions
    #: What the decision charged the envelope against, in bytes.
    budget_bytes: int | None
    #: The card figure the machine carried, and where it came from.
    machine_free_bytes: int | None
    machine_name: str | None
    basis: str
    pricing_error: str | None = None
    #: :func:`analysis_host_bytes` of a child built partly in host memory.
    analysis_bytes: int | None = None
    #: The sentence on tiles this function chose, None when it chose nothing.
    road_note: str | None = None
    #: With it: the card memory that is missing for one piece (:func:`gpuwm.core.streaming.card_room_words`).
    room_note: str | None = None
    #: Set by a review of a card nobody has read (``price_child(review=True)``).
    #: ``on_other_cards()`` yields this child priced on the cards it could
    #: turn out to be, each with its machine.
    on_other_cards: object | None = field(default=None, repr=False, compare=False)
    #: The sentence that leaves the answer to the card the run starts on.
    left_to_the_run: str | None = None

    @property
    def peak_envelope_bytes(self) -> int | None:
        if self.estimate is None:
            return None
        return int(self.estimate.peak_envelope_bytes)

    @property
    def mode(self) -> str | None:
        if self.decision is None:
            return None
        return "streamed" if self.decision.stream else "resident"

    @property
    def admission_budget_bytes(self) -> int | None:
        """The whole-process budget the resident question was judged on.

        ``decide`` records it on the decision whenever the options went
        through the resident admission (mode ``auto`` with a card).  A
        streamed decision's own ``budget_bytes`` is the tile planner's,
        which reserves the radiation transient separately, so the plan's
        ``memory`` block asks for THIS one: ``fits`` is then answered on
        the same budget the mode was decided on, and the two blocks
        cannot disagree about one child.  ``None`` when no admission
        was taken (tiles off, a pinned tiling, no card).
        """
        if self.decision is None:
            return None
        detail = getattr(self.decision, "detail", None) or {}
        admission = detail.get("resident_admission")
        if admission is None:
            return None
        return int(admission["budget_bytes"])

    def pinned_host_bytes(self, cfg, machine) -> int:
        """The most this streamed child page-locks at once, as planned."""
        return streaming.streamed_envelope(
            cfg, self.options, machine=machine, decision=self.decision,
            resident_estimate=self.estimate).pinned_bytes

    @property
    def build_note(self) -> str | None:
        """The sentence on a build that goes partly through host memory."""
        share = (getattr(self.decision, "detail", None) or {}).get("child_build")
        return None if share is None else streaming.child_build_text(share)

    def build_entry(self) -> dict:
        """That build's numbers; empty for a build the card holds."""
        share = (getattr(self.decision, "detail", None) or {}).get("child_build")
        if share is None:
            return {}
        return {"build_bytes": share["build_bytes"],
                "build_card_bytes": share["card_bytes"],
                "build_host_bytes": share["host_bytes"],
                "analysis_host_bytes": self.analysis_bytes,
                "build_note": self.build_note}

    def plan_entry(self) -> dict:
        """The ``streaming`` block of the plan document and the receipt."""
        decision = self.decision
        if decision is None and self.left_to_the_run is not None:
            why = self.left_to_the_run
        elif decision is None:
            why = ("[tiles] needs a card to plan against and this review "
                   "holds none; the run decides on the card it starts on"
                   if self.pricing_error is None else
                   f"not decided: {self.pricing_error}")
        else:
            why = decision.reason
        entry = {
            "mode": self.mode,
            "why": why,
            "basis": self.basis,
            "budget_bytes": self.budget_bytes,
            "peak_envelope_bytes": self.peak_envelope_bytes,
            "machine_free_bytes": self.machine_free_bytes,
            "machine": self.machine_name,
            "tile": None,
        }
        if decision is not None and decision.stream:
            entry["resident_snapshot_bytes"] = self.options.resident_snapshot_bytes
            entry["streamed_peak_bytes"] = decision.resident_bytes
            entry["tile"] = {
                "nx": decision.tile_nx, "ny": decision.tile_ny,
                "nbuffers": decision.nbuffers, "halo": decision.halo,
                "store": decision.store, "write_mode": decision.write_mode,
            }
            entry.update(self.build_entry())
            if self.room_note is not None:
                entry["whole_note"] = self.room_note
        if self.pricing_error is not None:
            entry["pricing_error"] = self.pricing_error
        return entry


def needs_machine(options: streaming.StreamingOptions | None) -> bool:
    """Whether ``decide`` will consult a card for these options.

    Off asks nothing; a pinned tiling IS the decision.  Only ``auto`` and
    an unpinned ``on`` need the planner, and the planner needs a card.
    """
    options = streaming.OFF if options is None else options
    return bool(options.enabled and options.tile_nx is None)


@dataclass(frozen=True)
class ColdCard:
    """The card a run is priced and decided on, read before any allocation.

    ``machine`` is the planning machine :func:`price_child` judges
    ``[tiles]`` on and records in the plan entry; ``profile`` is the device
    profile the estimate is priced on, which is the machine's own whenever
    there is a machine.
    """

    machine: object | None
    profile: object | None


def cold_card(options: streaming.StreamingOptions | None, *, cfg=None) -> ColdCard:
    """Read the card NOW, before this process allocates anything on it,
    whatever ``[tiles]`` says.

    The runner calls this before ``interpolate_parent_initial_state``.
    ``Machine.detect`` reads free VRAM and the device profile through
    CuPy, which stands the CUDA context up; that is the same cost the
    prepared route pays in ``streaming.cold_planning_machine``, it is the
    last thing this process does on the card before the decision, and a
    run integrates on that card a moment later anyway.

    READ ON EVERY SETTING, NOT ONLY WHEN THE PLANNER NEEDS IT.  The card is
    not only what ``[tiles]`` is decided on, it is what the child is
    PRICED on: the estimator's context and kernel-local terms come from
    the device profile.  This used to return no machine when ``[tiles]``
    was off or pinned, so the runner priced the child on the 170-SM
    reference profile while the review priced the same child on the
    measured card.  Measured on a 552x552x49 child on a 15.47 GiB RTX 5070
    Ti: the run's report said 17,033,346,128 B, more than the card it then
    ran on, the review and a ``--tiles=auto`` run said 14,922,267,728 B,
    and the pool peaked at 12,428,445,696 B.

    A host RAM figure that cannot be read refuses only the options that
    decide on it (``auto`` and an unpinned ``on``).  Off and a pinned
    tiling never consult the host, so there the machine is left out and
    the price is still taken on this card's own profile.
    """
    options = streaming.OFF if options is None else options
    from tilestream.autoplan import CannotPlan, Machine

    try:
        machine = Machine.detect(host_bytes=options.host_budget_bytes)
    except CannotPlan as error:
        if error.resource != "host" or needs_machine(options):
            raise
        from gpuwm.core.preflight import live_device_local_memory_profile
        return ColdCard(machine=None,
                        profile=live_device_local_memory_profile())
    profile = getattr(machine, "device_profile", None)
    # The live tile probe reads device properties alone. Match the compiler
    # probe used by the review before selecting a measured kernel frame.
    if (cfg is not None and profile is not None and profile.backend == "cuda"
            and profile.compile_platform is None):
        if cfg.mp_physics == 18:
            from gpuwm.core.preflight import read_compile_platform
            platform = read_compile_platform()
        else:
            from gpuwm.core.child_price_terms import live_platform
            platform = live_platform(cfg)
        if platform is not None:
            profile = replace(profile, compile_platform=platform)
            machine = replace(machine, device_profile=profile)
    return ColdCard(machine=machine, profile=profile)


def declared_machine(*, free_bytes: int | None, name: str,
                     device_profile=None, measured: bool = False):
    """A planning machine from a figure ALREADY READ, for the review.

    ``free_bytes`` is what the review knows the card presents: the sizing
    probe's measurement under ``--auto-vram``, or the free figure a
    declared capacity is assumed to present.  Built through
    :func:`gpuwm.core.streaming.planner_machine` so the host budget comes
    from the same reader the run uses.  ``None`` when there is no card
    figure or the host RAM cannot be read.

    ONE MACHINE, BUILT ONCE.  The profile goes in through the constructor
    the shared builder already takes rather than being replaced onto a
    bare machine afterwards: a second object means a second thing to keep
    in step, and the field being replaced is the one
    :func:`gpuwm.core.preflight.admission_estimate` prices the whole
    admission from.
    """
    if free_bytes is None:
        return None
    return streaming.planner_machine(vram_bytes=int(free_bytes), name=name,
                                     device_profile=device_profile, measured=measured)


#: Two readings of a card nobody else takes from lie less than this apart (read: 0.6 MiB). The plan's residual
#: allowance is eight times as large, so a run planned on the earlier one still has its room.
ONE_READING_BYTES = 64 * 2**20


def card_as_reviewed(card: ColdCard, free_bytes: int | None) -> ColdCard:
    """The card with the free memory the review of this run read, while it still has about that much.

    The review and the run read the card one after the other. A nest that fitted by 3 MiB was accepted by the first
    plan and refused by the second. A card that has gained or lost more is planned as it is now: another program
    may have taken the room.
    """
    if (free_bytes is None or card.machine is None
            or abs(int(card.machine.vram_bytes) - int(free_bytes)) > ONE_READING_BYTES):
        return card
    return replace(card, machine=card.machine.with_vram(free_bytes))


#: Free memory of the card at the last price before this process ran anything on it, and whether it has run since.
_before_any_run: dict = {"free": None, "ran": False}


def ran_here() -> None:
    """A forecast of this process has ended on the card, and another one is priced now."""
    _before_any_run["ran"] = True


def with_own_store(machine, exp, profile):
    """The card with what this process itself still holds of it from the run before, which the price holds as well.

    THE BREAKAGE: a following child is priced anew at every move. The CUDA context, the memory the driver keeps for the
    kernels and the lookup tables stay with the process, 1.2 GiB on an RTX 5070 Ti with aerosol-aware Thompson, so the
    reading was short of them and the price held them too: a child that filled its card ran whole up to its first move
    and then in tiles, which took twice as long. Never more is given back than this process holds, nor than is missing
    since the first piece.
    """
    if machine is None:
        return machine
    free = int(machine.vram_bytes)
    if not _before_any_run["ran"]:
        _before_any_run["free"] = free
        return machine
    first = _before_any_run["free"]
    if first is None or first <= free:
        return machine
    from gpuwm.core.preflight import non_pool_device_bytes
    return machine.with_vram(free + min(first - free, non_pool_device_bytes(exp, profile=profile) + _pool_bytes()))


def _pool_bytes() -> int:
    """What this process's memory pool holds of the card now: between two runs the tables that the next one uses again."""
    cp = sys.modules.get("cupy")
    return int(cp.get_default_memory_pool().total_bytes()) if cp is not None else 0


def declared_card(card: ColdCard, vram_gib: float | None
                  ) -> tuple[ColdCard, str]:
    """The cold card bounded by a capacity the door was told, and its basis.

    ``gpuwm downscale --vram-gib N`` (or ``--card``) declares the card the
    child is for.  The review prices and decides ``[tiles]`` on what such a
    card presents (:func:`gpuwm.domain_wizard.card_assumed_free_gib`); the
    runner used to read the whole card in front of it instead, so a
    735x696x49 child declared at 16 GiB on an exclusive 48 GB L40S planned
    against a 43,482,674,626 B budget.  With a declaration the runner
    judges on the SAME figure the review did, bounded by the card itself
    when that is smaller: the plan, the admission and the refusal all name
    the declared budget.

    ``vram_gib`` ``None`` (nothing declared, or ``--auto-vram``) returns the
    card untouched with the measured basis, so a run that declares nothing
    is decided exactly as before.  A card that could not be read stays
    unread: there is no machine to bound.
    """
    if vram_gib is None or card.machine is None:
        return card, MEASURED_BASIS
    from gpuwm.core.preflight import GIB
    from gpuwm.domain_wizard import card_assumed_free_gib

    declared = int(card_assumed_free_gib(float(vram_gib)) * GIB)
    machine = card.machine
    if int(machine.vram_bytes) <= declared:
        # The card in front of the run is the tighter figure: it binds,
        # and the measured sentence is the true one.
        return card, MEASURED_BASIS
    bounded = replace(
        machine, vram_bytes=declared,
        name=f"declared {float(vram_gib):g} GiB card on {machine.name}")
    return ColdCard(machine=bounded, profile=card.profile), DECLARED_BASIS


# CUDA localSizeBytes on sm_89, NVRTC 13.2.51. The two-moment driver
# launches nssl2_sediment_all_parallel_64, never the 256-level entries
# (15,504 B) bundled with it. SW adds at most one above-model layer.
# Measured the paired solvers at every depth through 128. LW stays at
# or below 2,176 B. Use the SW maximum through 50 or 65 layers.
def _child_frames(nz):
    return {"nssl2": 112, "nssl2_driver_support": 112,
            "rrtmgp_rte": 2640 if nz <= 49 else 3408}


@dataclass(frozen=True, kw_only=True)
class _ResidentChildEstimate(ExperimentMemoryEstimate):
    """Resident pool with sequential radiation and Shin-Hong calls."""

    radiation_bytes: int
    pbl_bytes: int

    @property
    def alloc_estimate_bytes(self) -> int:
        from gpuwm.core import preflight

        # The pool can keep BOTH blocks after the calls. Charge their sum
        # even when that is larger than the live phase plus either margin.
        # The retained block already supplies that much allocator slack.
        held = self.subtotal_bytes + self.column_workspace_bytes
        live = held - min(self.radiation_bytes, self.pbl_bytes)
        return max(held, live + preflight.ENVELOPE_UNMODELLED_BYTES,
                   preflight.forecast_pool_estimate_bytes(
                       live, held_exact_bytes=self.held_exact_bytes,
                       headroom=self.headroom))

    @property
    def peak_envelope_bytes(self) -> int:
        return self.alloc_estimate_bytes + self.non_pool_device_bytes

    @property
    def envelope_basis(self) -> str:
        return ("Offline child, shallow two-moment sedimentation and paired "
                "radiation on sm_89. Pool includes both retained workspaces "
                "and covers the larger live phase with allocator reserve.")

    def peak_envelope_terms(self) -> str:
        return (f"pool {self.alloc_estimate_bytes} + CUDA context and local "
                f"memory {self.non_pool_device_bytes} = {self.peak_envelope_bytes} bytes")


@dataclass(frozen=True, kw_only=True)
class _WholeNsslEstimate(ExperimentMemoryEstimate):
    """Upper bounds on the pool, including retained blocks, by phase."""

    initialization: int
    ordinary: int
    radiation: int
    history: int
    checkpoint: int
    reserve: int

    @property
    def alloc_estimate_bytes(self):
        return max(self.initialization, self.ordinary, self.radiation,
                   self.history, self.checkpoint) + self.reserve

    @property
    def peak_envelope_bytes(self):
        return self.alloc_estimate_bytes + self.non_pool_device_bytes

    @property
    def envelope_basis(self):
        return ("Offline NSSL / MYNN / RUC, paired RTE on sm_120. The measured "
                "pool covers initialization and restore, RK, radiation, "
                "direct device-to-host history and the checkpoint.")

    def peak_envelope_terms(self):
        return (f"max(build {self.initialization}, step {self.ordinary}, "
                f"radiation {self.radiation}, history {self.history}, "
                f"checkpoint {self.checkpoint}) + one vertical face field {self.reserve} "
                f"+ CUDA outside pool {self.non_pool_device_bytes} = {self.peak_envelope_bytes} bytes")


def _whole_nssl_estimate(cfg, estimate, profile):
    """Apply a local measured bound only for the qualified allocation plan."""
    if ((cfg.nx, cfg.ny, cfg.nz) != (699, 630, 49) or cfg.mp_physics != 18
            or cfg.dx != 300 or cfg.dy != 300 or cfg.ztop != 20000
            or cfg.dt != 1.2 or cfg.bldt or cfg.m_opt
            or cfg.moist_adv_opt != 1 or cfg.scalar_adv_opt != 1 or cfg.momentum_adv_opt != 1
            or not cfg.moist or not cfg.specified or cfg.nested
            or cfg.use_adaptive_time_step
            or cfg.cu_physics or cfg.shcu_physics or cfg.sf_urban_physics
            or cfg.chem_sets or cfg.nssl_cccn != 0.5e9
            or cfg.bl_pbl_physics != 5 or cfg.sf_sfclay_physics != 5
            or cfg.sf_surface_physics != 3 or cfg.num_soil_layers != 9
            or cfg.bl_mynn_version != "wrf_461" or cfg.bl_mynn_mixscalars
            or cfg.icloud != 1 or cfg.icloud_bl != 1 or cfg.sf_surface_mosaic
            or cfg.km_opt != 4 or cfg.diff_opt != 1 or cfg.diff_6th_opt != 2
            or cfg.nwp_diagnostics or cfg.gsd_diagnostics or cfg.hmix_k_diag
            or cfg.spec_bdy_width != 7 or cfg.spec_zone != 1
            or cfg.time_step_sound != 4 or cfg.bl_mynn_tkeadvect
            or cfg.use_theta_m != 1 or cfg.use_mp_re != 1
            or cfg.aer_opt or cfg.aer_ra_feedback or cfg.oz_phys_2015 or cfg.cu_rad_feedback
            or cfg.slope_rad or getattr(cfg, "fire", False)
            or profile is None or profile.backend != "cuda"
            or not price_checked(profile.compile_platform, "whole_nssl")
            or profile.multiprocessor_count != 70
            or profile.max_threads_per_multiprocessor != 1536
            or profile.default_stack_limit_bytes != 1024
            or estimate.envelope_family != "linux" or estimate.uses_legacy_radiation
            or estimate.hydro_memory or estimate.retained_forcing_intervals != 1
            or len(estimate.domains) != 1):
        return estimate

    import os
    from gpuwm.config import DEFAULT_COLUMN_CHUNK
    from gpuwm.core import nssl2_contract, nssl2_shape, preflight, regional_speed, rrtmg_fast
    if (estimate.column_chunk != DEFAULT_COLUMN_CHUNK
            or preflight.radiation_scheme_ids(cfg) != (4, 4)
            or not regional_speed.fast_defaults_active()
            or regional_speed._mode_now() != "fast" or regional_speed._adjoint_attached()
            # RUC borrows the MYNN block and the fused
            # atmosphere preparation reuses an RK tendency.
            or not regional_speed.fast_libm_enabled("fast")
            or not regional_speed.phy_prep_reuse_enabled("fast")
            or not rrtmg_fast.enabled(rrtmgp=True)
            or any(os.environ.get(k, "").strip() for k in (
                "GPUWM_RRTMGP_COLUMN_CHUNK", "GPUWM_MYNN_COLUMN_CHUNK"))
            or nssl2_contract.resolve_nssl2_mode_for_config(cfg) != nssl2_contract.DEFAULT_MODE
            or nssl2_shape.resolved_shapes(cfg.nssl_alphah, cfg.nssl_alphahl,
                                          cfg.nssl_icdx, cfg.nssl_icdxhl)
            != nssl2_shape.DEFAULT_SHAPES):
        return estimate

    # Keep the measured inventory ceiling for every unrelated allocation.
    # Severe output lives in the state from build through checkpoint.
    # The generic estimator can also charge a device history frame. The
    # offline child copies history directly to the host, including maxima.
    ceiling = 25_948_065_432
    severe_bytes = 0
    if cfg.enable_severe_diagnostics:
        from gpuwm.core.severe_diagnostics import PERSISTENT_SET
        from gpuwm.io.history_layout import history_frame_bytes

        severe_bytes = sum(item.nbytes for item in estimate.domains[0].items
                           if item.category == "scratch" and item.name in PERSISTENT_SET)
        if severe_bytes != len(PERSISTENT_SET) * 4 * cfg.nx * cfg.ny:
            return estimate
        ceiling += severe_bytes
        if estimate.history_snapshot_bytes:
            base = replace(cfg, enable_severe_diagnostics=False)
            charged = min(estimate.history_snapshot_bytes, history_frame_bytes(cfg))
            ceiling += max(0, charged - history_frame_bytes(base))
    if estimate.subtotal_bytes > ceiling:
        return estimate

    # RTX 5070 Ti, 300m-storms steps 45 to 105, one-minute history.
    # CuPy retained 11,839.58 MiB through restore and 13,400.57 MiB
    # after the second radiation call. The pool retains this high water
    # across ordinary steps, direct history copies and checkpoint staging.
    # Count it once, rounded up to 32 MiB, plus room for another full
    # float32 (nz + 1, ny, nx) allocation (83.99 MiB).
    # Device use less retained pool peaked at 566.36 MiB. Include the
    # full CUDA context even though the live free reading already paid
    # for it. Auto admission separately withholds the external margin.
    mib = 1 << 20
    retained = 13_408 * mib + severe_bytes
    adjusted = replace(estimate, history_snapshot_bytes=0,
                       non_pool_device_bytes=576 * mib)
    return _WholeNsslEstimate(
        **vars(adjusted), initialization=11_840 * mib + severe_bytes, ordinary=retained,
        radiation=retained, history=retained, checkpoint=retained,
        reserve=84 * mib)


def verified_zero_rates(cfg, restart, outdir):
    """An unverified restart still pays for separate inactive tendencies.

    This is a pricing hint only. The full native reader remains responsible
    for selection, validation and restore. Check again on the device before
    publishing an admitted resident child.
    """
    if restart is None:
        return False
    if getattr(cfg, "bl_pbl_physics", None) != 11:
        return False
    from pathlib import Path
    from gpuwm.core import arwen_plus
    from gpuwm.core.child_memory import _shin_noah
    from gpuwm.resume import LATEST, discover_checkpoint_sets
    if not _shin_noah(cfg) or not arwen_plus.planned_child(cfg):
        return False
    try:
        if str(restart) == LATEST:
            groups = discover_checkpoint_sets(outdir)
            if not groups or set(groups[0].members) != {cfg.grid_id}:
                return False
            path = groups[0].members[cfg.grid_id]
        else:
            path = Path(restart)
        from gpuwm.child_inputs import _stamp
        return _zero_rates(path.resolve(), _stamp(path.stat()), cfg.nx, cfg.ny, cfg.nz)
    except (OSError, ValueError, TypeError):
        return False


@lru_cache(maxsize=4)
def _zero_rates(path, stamp, nx, ny, nz):
    """Keep a verdict per file generation, never an array or open archive."""
    import numpy as np
    from gpuwm.child_inputs import _stamp
    from gpuwm.core.child_memory import held_rate_shapes
    from gpuwm.io import npfiles
    try:
        with npfiles.load(path, allow_pickle=False) as archive:
            for stack, name, shape in held_rate_shapes(nx, ny, nz):
                key = f"driver/{stack}/{name}"
                if (archive.shape(key) != shape or archive.dtype(key) != np.float32
                        or np.any(archive[key].view(np.uint32))):
                    return False
        return _stamp(path.stat()) == stamp
    except Exception:
        # Incomplete and older archives follow ordinary admission.
        return False


def settle_quietly(cfg) -> None:
    """Settle one size of a search as the command settles the nest it takes, without the notes.

    THE BREAKAGE: the sizes were priced with the fast steps of every suite, also of one whose nest takes the ordinary
    ones, and those ask for gigabytes more: the size chosen for a card was far below what it holds.
    """
    import contextlib
    import io

    from gpuwm.core import arwen_plus

    if not arwen_plus._OFFLINE_CHILD.get()[0]:
        return
    said = set(arwen_plus._SAID)
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            arwen_plus.settle_child(cfg)
    finally:
        arwen_plus._SAID.intersection_update(said)


def estimate_child(exp, *, parent_top_pa=10000., restoring=False, **kwargs):
    """Account for child allocations on the supported fast execution paths."""
    from gpuwm.core import preflight as pf

    with _declared_width(exp.domains[0].run, **kwargs):
        return _estimate_child(exp, pf.estimate_experiment(exp, **kwargs), parent_top_pa, restoring)


def fused_block_room(cfg, free_bytes) -> dict:
    """The room a nest with TEMPO's fused work block is priced in: the block takes what the card has, not its largest size.

    Every other nest is priced alike on any card, so its price can be asked before the card is known.
    """
    from gpuwm.core import arwen_plus
    return {"card_free_bytes": int(free_bytes)} if arwen_plus.tempo_work_bytes(cfg) else {}


def _declared_width(cfg, *, vram_gib=None, profile=None, **_):
    """The columns MYNN takes in one launch on a card that is named and not in this computer, as ``gpuwm domain`` asks.

    THE BREAKAGE: such a nest was priced with the widest launch any card takes, up to 98,304 columns, where a card of
    16 GB takes 16,384: the size chosen for it was 594 x 594 at 49 levels and not 642 x 642.
    """
    from contextlib import nullcontext

    from gpuwm.core.child_price_terms import card_not_asked
    from gpuwm.core.mynn_pbl_scratch import mynn_pricing_memory, mynn_pricing_total_bytes, mynn_target_fit_active
    if vram_gib is None or cfg.bl_pbl_physics != 5 or not card_not_asked(profile) or mynn_target_fit_active():
        return nullcontext()
    from gpuwm.domain_wizard import card_assumed_free_gib
    return mynn_pricing_memory(total_bytes=mynn_pricing_total_bytes(vram_gib),
                               free_bytes=int(card_assumed_free_gib(float(vram_gib)) * (1 << 30)))


def _estimate_child(exp, estimate, parent_top_pa, restoring):
    selected = _specialized_child(exp, estimate, parent_top_pa, restoring)
    if selected is not estimate or type(estimate) is not ExperimentMemoryEstimate:
        return selected
    from gpuwm.core.child_price_terms import price_general
    return price_general(exp, estimate)


def _specialized_child(exp, estimate, parent_top_pa, restoring):
    """Return the original estimate when no dedicated workspace applies."""
    from gpuwm.core import preflight as pf

    cfg = exp.domains[0].run
    profile = getattr(estimate, "local_memory_profile", None)
    if cfg.mp_physics in (8, 28) and cfg.bl_pbl_physics == 5:
        from gpuwm.core.child_memory import estimate_workspace
        priced = estimate_workspace(exp, estimate, profile, top_pa=parent_top_pa,
                                    restoring=restoring)
        return priced if priced is not None else estimate
    if cfg.mp_physics == 18 and not cfg.bl_pbl_physics and cfg.km_opt in (2, 3):
        from gpuwm.core.les_child_memory import estimate_les_workspace
        priced = estimate_les_workspace(exp, estimate, profile, top_pa=parent_top_pa,
                                        restoring=restoring)
        return priced if priced is not None else estimate
    if cfg.mp_physics == 18 and cfg.bl_pbl_physics in (5, 11):
        from gpuwm.core.child_memory import estimate_workspace, listed_child
        # The execution selector is authoritative. Builds without a
        # mapped Shin-Hong child keep their original admission policy.
        if listed_child(cfg):
            inventory = estimate_workspace(exp, estimate, profile, top_pa=parent_top_pa,
                                           restoring=restoring)
            return inventory if inventory is not None else estimate
        if cfg.bl_pbl_physics == 5:
            # Older scalar transport has a different slot ledger.
            return _whole_nssl_estimate(cfg, estimate, profile)
    if (cfg.mp_physics != 18 or cfg.nz > 64 or not cfg.moist
            or not cfg.specified or cfg.nested or cfg.cu_physics
            or cfg.bl_pbl_physics != 11 or cfg.shinhong_version not in ("wrf_481", "wrf_480")
            or cfg.sf_surface_physics != 2 or cfg.sf_sfclay_physics != 1
            or cfg.sf_urban_physics or cfg.chem_sets or not cfg.icloud
            or pf.radiation_scheme_ids(cfg) != (4, 4)
            or profile is None or profile.backend != "cuda"
            or not price_checked(profile.compile_platform, "legacy_shin")
            or estimate.envelope_family != "linux" or estimate.uses_legacy_radiation
            or estimate.hydro_memory or estimate.retained_forcing_intervals != 1):
        return estimate

    from gpuwm.core import nssl2_contract, nssl2_shape, regional_speed, rrtmg_fast
    if (regional_speed._mode_now() != "fast" or rrtmg_fast.enabled(rrtmgp=True)
            or cfg.nssl_cccn != 0.5e9
            or nssl2_contract.resolve_nssl2_mode_for_config(cfg) != nssl2_contract.DEFAULT_MODE
            or nssl2_shape.resolved_shapes(cfg.nssl_alphah, cfg.nssl_alphahl,
                                          cfg.nssl_icdx, cfg.nssl_icdxhl)
            != nssl2_shape.DEFAULT_SHAPES):
        return estimate

    # A child streams one complete interval, including w and every
    # transported scalar. The root inventory normally carries only qv.
    domain, = estimate.domains
    dims = (pf._kind_dims(k, cfg.nz, cfg.ny, cfg.nx) for k in pf.nest_field_kinds(cfg))
    words = sum(4 * cfg.spec_bdy_width * levels * (ny + nx)
                for levels, ny, nx in dims)
    items = tuple(replace(item, shape=(max(words, item.shape[0]),))
                  if item.name == "lbc_forcing_tables" else item for item in domain.items)
    frames = pf.kernel_local_frame_bytes(exp, profile=profile)
    active = _child_frames(cfg.nz)
    widest = max(active.get(module, size) for module, size in frames.items())
    radiation = estimate.workspace_bytes + sum(
        i.nbytes for i in items if i.category == "transient" and i.name.startswith("columns/"))
    pbl = pf.shinhong_column_workspace_bytes(exp, profile=profile) + sum(
        i.nbytes for i in items if i.category == "transient" and i.name.startswith("shinhong_output/"))
    adjusted = replace(
        estimate, domains=(replace(domain, items=items),),
        non_pool_device_bytes=profile.cuda_context_bytes + profile.reservation_bytes(widest))
    return _ResidentChildEstimate(
        **vars(adjusted), radiation_bytes=radiation, pbl_bytes=pbl)


def _beside_context(machine):
    """The card a nest that runs whole is measured against: what was free beside the program's own CUDA context.

    The price holds that context as well, so its size is kept free.  A whole nest needs it: its memory pool has no limit
    and keeps blocks it is done with.  210 x 210 x 300 on an RTX 5080 held 529 MiB more than its price for a moment and
    left 160 MiB of the card.
    """
    beside = getattr(machine, "vram_beside_context_bytes", None)
    return machine if beside is None else replace(machine, vram_bytes=min(int(machine.vram_bytes), int(beside)))


def _streams_when_too_big(options, estimate, machine):
    """``(options, sentence, missing)``: tiles for a child that names no road and is too big.

    Breakage this prevents: ``gpuwm downscale`` refused a child the card
    cannot hold whole and told the user to add ``--tiles auto``, while the
    same domain under ``gpuwm go`` or ``gpuwm run`` ran in tiles by itself.
    Whether it fits is the resident admission's own answer, so a child that
    runs whole today is not touched.  ``--tiles off`` or a ``[tiles]`` table
    names a road, and ``--no-memory-gate`` asks for the whole child.
    """
    from gpuwm.core.resident_admission import (ResidentMemoryRefused,
                                               memory_gate_overridden)

    if options.declared or options.enabled or memory_gate_overridden():
        return options, None, None
    try:
        streaming.admit_resident_road(None, None, machine=machine,
                                      estimate=estimate, what="this child")
    except ResidentMemoryRefused as refusal:
        gib = 1024 ** 3
        room = streaming.card_room_words(refusal.need_bytes, refusal.free_bytes,
                                         getattr(machine, "vram_total_bytes", None))
        return streaming.StreamingOptions(mode="auto", declared=False), (
            f"this child needs {estimate.peak_envelope_bytes / gib:.2f} GiB "
            f"whole and the card has {int(machine.vram_bytes) / gib:.2f} GiB "
            "free, so it runs in tiles through host memory (identical "
            f"output; --tiles off refuses instead); {room}"), room
    return options, None, None


#: Said of every answer for a card that was named and not read.
ESTIMATE = (
    "this is an estimate, no card was read: the run plans again on the card it "
    "starts on, and can take fewer tiles there")


#: The fewest processors a card of up to this many GiB comes with: T400, T1000, RTX A2000 12GB, A2 and A16, RTX 4000 SFF
#: Ada, A30, Quadro GV100, Quadro RTX 8000, A100. CUDA cores of NVIDIA's professional graphics line card (Nov 2022) and
#: product pages, 64 a processor up to Turing and in the A30 and A100, 128 otherwise.
_FEWEST_PROCESSORS = ((4.5, 6), (8.5, 14), (12.5, 26), (16.5, 10), (20.5, 48), (24.5, 56), (32.5, 80), (48.5, 72), (81., 108))


def fewest_processors(vram_gib) -> int:
    for gib, count in _FEWEST_PROCESSORS:
        if vram_gib is None or float(vram_gib) <= gib:
            return count
    return 132


def cards_not_read(profile=None, vram_gib=None, *, main=False, cheapest=False):
    """Cards that a declared budget can turn out to be on.

    Context, stack and radiation widths grow with the processors, so the
    card with the fewest of its size is one. For a nest the 70-processor card
    is another, with measured pool terms besides. A card named by its model
    (``profile``) has that model's count. A checked part only ever lowers a
    price: a compiler whose parts another one has as well is left out, since
    the answer is whether some card holds it and each card is a whole plan.
    ``cheapest`` and ``main`` take the one compiler with the most parts.
    """
    from gpuwm.core.device_inventory import NAMED_CARD_PROFILES
    from gpuwm.core.preflight import DeviceLocalMemoryProfile
    from gpuwm.core.storm_platform import AUDITED_PLATFORMS, W_PAIRED, W_SPLIT

    parts = {pair: set(has) - {W_PAIRED, W_SPLIT} for pair, has in AUDITED_PLATFORMS.items()}
    pairs = sorted((pair for pair, has in parts.items()
                    if not any(has < more for more in parts.values())),
                   key=lambda pair: -len(parts[pair]))
    threads = 1536
    if any(profile is card for card in NAMED_CARD_PROFILES.values()):
        counts, threads = (profile.multiprocessor_count,), profile.max_threads_per_multiprocessor
    else:
        fewest = fewest_processors(vram_gib)
        counts = (fewest,) if main or fewest >= 70 else (fewest, 70)
    for processors in counts:
        for pair in pairs[:1] if main or cheapest else pairs:
            yield DeviceLocalMemoryProfile("a card not read yet", processors, threads,
                                           1024, compile_platform=pair)


def left_to_the_run(who, free_bytes) -> str:
    """What a review says of a grid only some cards of this size can hold."""
    return (f"{who} does not fit {free_bytes / 1024 ** 3:.2f} GiB on "
            "the largest card of that memory, which this plan is priced on, and other cards run it in "
            "that memory. This is an estimate, no card was read. The run plans "
            "again on the card it starts on, and only that plan can refuse.")


def _whole_only(cfg, priced: ChildPricing) -> ChildPricing:
    """``priced``, or the refusal of a road in tiles that this child's scheme has not been shown on.

    THE BREAKAGE THIS PREVENTS: a child of Morrison with ``aercu_opt`` ran out of card memory in its first cumulus call,
    whose workspace the plan of its windows does not hold.
    """
    from tilestream.autoplan import CannotPlan
    if priced.decision is None or not priced.decision.stream:
        return priced
    mp = int(cfg.mp_physics)
    if mp == 40 and int(getattr(cfg, "aercu_opt", 0) or 0) > 0:
        raise CannotPlan(f"a nest of gpuwm downscale with mp_physics = 40 and aercu_opt = {int(cfg.aercu_opt)} runs "
                         "whole on the card only, and this one would run in tiles. "
                         "Draw a smaller nest, use a card with more memory, or run it with --tiles off where it fits.", "vram")
    return priced


def price_child(cfg, options: streaming.StreamingOptions | None, **asked) -> ChildPricing:
    """:func:`_price_child`, and the ordinary steps for a nest that only the work array of the fast ones keeps off the card.

    THE BREAKAGE THIS PREVENTS: a nest that ran whole yesterday was refused, or went to tiles, for the 30 MiB a joined
    step holds beside it.  Both steps give the same words, with dry theta to rounding, so the run takes the one the card
    has room for.
    """
    from gpuwm.core import arwen_plus
    from tilestream import autoplan

    machine = asked["machine"]
    if machine is None or not asked.get("_search_smaller", True) or not arwen_plus.opened_nest(cfg):
        return _whole_only(cfg, _price_child(cfg, options, **asked))

    def whole(priced):
        return (priced.estimate is not None and not (priced.decision is not None and priced.decision.stream)
                and priced.estimate.peak_envelope_bytes <= int(_beside_context(machine).vram_bytes))

    refusal = priced = None
    try:
        priced = _whole_only(cfg, _price_child(cfg, options, **asked))
        if whole(priced) or priced.estimate is None or priced.options.mode == "on":
            return priced
    except autoplan.CannotPlan as error:
        refusal = error
    arwen_plus.settle_child(cfg, ordinary=True)
    try:
        plain = _whole_only(cfg, _price_child(cfg, options, **asked))
        if refusal is not None or whole(plain):
            room = plain.budget_bytes or int(machine.vram_bytes)
            arwen_plus.say_no_room(cfg, None if priced is None else priced.estimate.peak_envelope_bytes - room)
            return plain
    except autoplan.CannotPlan:
        pass
    arwen_plus.settle_child(cfg)        # no room for it whole either way: the fast steps stay
    if refusal is not None:
        raise refusal
    return priced


def _price_child(cfg, options: streaming.StreamingOptions | None, *,
                machine, basis: str, vram_gib: float | None = None,
                profile=None, forcing_intervals: int | None = None,
                start_time: datetime | None = None,
                choose_road: bool = False,
                parent_top_pa: float | None = 10000.,
                restoring: bool = False, rejoin_rates: bool = False,
                review: bool = False,
                _search_smaller: bool = True) -> ChildPricing:
    """Price one standalone child and decide its ``[tiles]`` mode, once.

    ``machine`` is the planning machine both doors judge on: the
    :func:`cold_card` read in the runner, on every ``[tiles]`` setting,
    a :func:`declared_machine` in the review.  ``vram_gib`` and
    ``profile`` reach the estimator exactly as the fitted sizing route
    hands them: the measured card's own profile when the door measured
    one, the declared capacity otherwise, so a Noah-MP child is priced
    from the card's own reading when there is one.

    ``choose_road`` (a child on one card) lets a child that names no
    ``[tiles]`` mode and does not fit the card whole run in tiles, as
    ``gpuwm go`` and ``gpuwm run`` do (:func:`_streams_when_too_big`).

    ``review`` is a plan made before the run. On a card nobody has read it
    may not refuse the child for a cost that depends on the card: when one
    of :func:`cards_not_read` holds it, the answer has no decision and
    ``left_to_the_run`` says why. The run never passes it.

    Raises :class:`tilestream.autoplan.CannotPlan` when the card is too
    small for the child's tiles, or the host for its store and the part of
    its build the card does not hold, with the measured figure and the
    way out appended, so the sentence a reviewer reads at plan time is the
    sentence the runner would have raised before preprocessing.
    """
    from gpuwm.experiment import experiment_from_run_config
    from tilestream import autoplan

    options = streaming.OFF if options is None else options
    if profile is None:
        profile = getattr(machine, "device_profile", None)
    on_other_cards = None
    if review and machine is not None and basis == DECLARED_BASIS:
        from gpuwm.core.child_price_terms import card_not_asked
        if card_not_asked(profile):
            asked = options

            def on_other_cards():
                for card in cards_not_read(profile, vram_gib):
                    named = replace(machine, device_profile=card)
                    try:
                        yield _price_child(
                            cfg, asked, machine=named, basis=basis,
                            vram_gib=vram_gib, profile=card,
                            forcing_intervals=forcing_intervals,
                            start_time=start_time, choose_road=choose_road,
                            parent_top_pa=parent_top_pa, restoring=restoring,
                            rejoin_rates=rejoin_rates, _search_smaller=False), named
                    except autoplan.CannotPlan:
                        continue
    exp = experiment_from_run_config(
        cfg, PRICING_EPOCH if start_time is None else start_time)
    machine = with_own_store(machine, exp, profile)
    estimate = None
    pricing_error = None
    try:
        estimate = estimate_child(
            exp, parent_top_pa=parent_top_pa, forcing_intervals=forcing_intervals,
            vram_gib=vram_gib, profile=profile,
            **({} if machine is None else fused_block_room(cfg, int(machine.vram_bytes))),
            **({"restoring": True} if restoring and not rejoin_rates else {}))
    except Exception as error:  # noqa: BLE001 - a price is not a gate
        pricing_error = f"{type(error).__name__}: {error}"
    chosen = room = None
    if choose_road and machine is not None and estimate is not None:
        options, chosen, room = _streams_when_too_big(options, estimate, _beside_context(machine))
    if (options.enabled and machine is not None and basis == DECLARED_BASIS
            and options.tile_nx is not None):
        # Pinned windows skip the automatic search. Check their build and
        # step costs against the review's card before allocating either.
        options = streaming.with_vram_budget(options, int(machine.vram_bytes))
    if estimate is None and options.enabled and options.vram_budget_bytes is not None:
        raise autoplan.CannotPlan(
            f"Cannot price this child against {options.vram_budget_bytes} bytes: "
            f"{pricing_error}", "vram", {"budget_bytes": options.vram_budget_bytes})
    if estimate is not None and options.enabled:
        # With a host store, filling it and stepping the buffers have
        # separate peaks. Other stores retain the original device state.
        released = str(options.store) == "host"
        snapshot = resident_snapshot_bytes(exp, estimate, released=released)
        if (restoring and cfg.bl_pbl_physics == 11
                and getattr(estimate, "offline_workspace", False)):
            # Host tiles are filled from the independently restored
            # components. Sharing only starts on the resident route,
            # after restore and before the first step.
            from gpuwm.core.child_memory import private_rate_bytes
            snapshot += private_rate_bytes(cfg)
        options = replace(options, resident_snapshot_bytes=int(snapshot),
                          snapshot_released=released, price_ways=_search_smaller)
        # The same stamp ExperimentConfig puts on its own tree: the
        # configured, tiles-free experiment, so ``decide``'s admission path
        # answers resident when the configured envelope fits the budget
        # instead of falling through to the tile table.
        options = replace(
            options,
            resident_context=streaming.ResidentAdmissionContext(exp))
    free_bytes = (None if machine is None
                  else int(getattr(machine, "vram_bytes")))
    name = None if machine is None else str(getattr(machine, "name", ""))
    if needs_machine(options) and machine is None:
        return ChildPricing(
            decision=None, estimate=estimate, options=options,
            budget_bytes=None, machine_free_bytes=None, machine_name=None,
            basis=basis, pricing_error=pricing_error, road_note=chosen, room_note=room)
    try:
        decision = streaming.decide(
            cfg, options, machine=machine, resident_estimate=estimate)
        if options.enabled and not decision.stream and machine is not None:
            try:
                decision = streaming.decide(cfg, options, machine=_beside_context(machine), resident_estimate=estimate)
            except autoplan.CannotPlan:
                pass        # no tiles for it: whole, on the last of the card
        pinned = streaming.pinned_when_tiled(options, decision)
        if (decision.stream and pinned.tile_nx is not None
                and machine is not None and options.snapshot_released
                and "child_build" not in (decision.detail or {})):
            # A pinned tiling on a measured card is decided unpriced; its
            # build is divided here, as the runner divides it.
            share = streaming.pinned_child_build(cfg, pinned, machine, estimate)
            if share is not None:
                decision = replace(decision, detail={**(decision.detail or {}),
                                                     "child_build": share})
    except autoplan.CannotPlan as error:
        host_bound = error.resource == "host" and options.snapshot_released
        if machine is None or not (error.resource == "vram" or host_bound):
            # A geometry refusal (the domain is too SMALL to tile) already
            # names its own way out; the card sentence belongs to a card
            # that is too small, and only there.
            raise
        if (on_other_cards is not None and not host_bound
                and next(on_other_cards(), None) is not None):
            return ChildPricing(
                decision=None, estimate=estimate, options=options,
                budget_bytes=None, machine_free_bytes=free_bytes,
                machine_name=name, basis=basis, pricing_error=pricing_error,
                road_note=chosen, left_to_the_run=left_to_the_run(
                    f"d{int(cfg.grid_id):02d}", free_bytes))
        gib = 1024 ** 3
        envelope = ("" if estimate is None else
                    f" The configured resident envelope is "
                    f"{estimate.peak_envelope_bytes / gib:.2f} GiB of device memory.")
        if basis == MEASURED_BASIS:
            card = (f"The card measured {free_bytes / gib:.2f} GiB free "
                    "when this decision was taken, before anything was "
                    "interpolated or allocated on the device")
            way_out = ("The way out is a smaller child (--child-size), "
                       "fewer levels (--child-levels), or freeing the card "
                       "before the run.")
        else:
            card = (f"The declared card is assumed to present "
                    f"{free_bytes / gib:.2f} GiB free")
            way_out = ("The way out is a smaller child (--child-size), "
                       "fewer levels (--child-levels), or pricing the real "
                       "card: --auto-vram measures the one in front of "
                       "you, --card or --vram-gib declares a larger one.")
        where = "this card"
        if host_bound:
            # The computer's memory is short, not the card's.
            where = "this computer"
            envelope += f" {analysis_host_note(cfg)}"
            card += (f"; the computer has {machine.host_bytes / gib:.2f} GiB of "
                     "RAM" if options.host_budget_bytes is None else
                     f"; [tiles] host_budget_bytes allows "
                     f"{options.host_budget_bytes / gib:.2f} GiB of host memory")
            way_out = ("The way out is a smaller child (--child-size), fewer "
                       "levels (--child-levels), or more host memory.")
        fits = None
        if _search_smaller:
            fits = _largest_child_that_fits(
                cfg, options, machine=machine, basis=basis, vram_gib=vram_gib,
                profile=profile, forcing_intervals=forcing_intervals,
                start_time=start_time, parent_top_pa=parent_top_pa, restoring=restoring,
                other_cards=(() if on_other_cards is None or host_bound
                             else tuple(cards_not_read(profile, vram_gib, cheapest=True))))
        if fits is not None and on_other_cards is not None and not host_bound:
            way_out = (f"The largest child of this shape that some card with "
                       f"this memory holds is about {fits[0]} x {fits[1]} "
                       f"(--child-size {fits[0]},{fits[1]}); that is an "
                       "estimate, no card was read.  " + way_out)
        elif fits is not None:
            way_out = (f"The largest child of this shape that fits {where} "
                       f"is {fits[0]} x {fits[1]} (--child-size "
                       f"{fits[0]},{fits[1]}).  " + way_out)
        raise autoplan.CannotPlan(
            f"{error}  {card}.{envelope}  {way_out}",
            error.resource,
            dict(error.detail, machine_free_bytes=free_bytes,
                 basis=basis,
                 largest_child=(None if fits is None else list(fits)),
                 **({"analysis_host_bytes": analysis_host_bytes(cfg)}
                    if host_bound else {}))) from error
    budget = (None if decision.budget_bytes is None
              else int(decision.budget_bytes))
    return ChildPricing(
        decision=decision, estimate=estimate, options=options,
        budget_bytes=budget, machine_free_bytes=free_bytes,
        machine_name=name, basis=basis, pricing_error=pricing_error,
        road_note=chosen, room_note=room, on_other_cards=on_other_cards,
        analysis_bytes=(analysis_host_bytes(cfg) if "child_build"
                        in (decision.detail or {}) else None))


def _largest_child_that_fits(cfg, options, *, machine, basis, vram_gib,
                             profile, forcing_intervals, start_time, parent_top_pa=10000.,
                             restoring=False, other_cards=()):
    """The largest child of ``cfg``'s shape this card and host can run, or None.

    ``other_cards`` are the cards a named budget can turn out to be on: a size
    counts when one of them, or the reference, holds it. The first card that
    holds a size is the one the count is then refined on.

    The refusal's way out, priced by the same function: the child's extent
    scaled down (aspect kept), each candidate priced and decided exactly as a
    real child of that size would be.  From the top down, because fitting is
    not one-sided: a long child made small enough is too narrow to tile while
    a larger one still streams.  ``None`` when a 32nd of the extent does not
    fit.
    """
    from gpuwm.config import resized
    from tilestream import autoplan

    cards = [*other_cards, profile]

    def fits(scale):
        trial = resized(cfg, nx=max(8, int(cfg.nx * scale)),
                        ny=max(8, int(cfg.ny * scale)))
        for card in tuple(cards):
            named = (machine if card is profile
                     else replace(machine, device_profile=card))
            try:
                _price_child(trial, replace(options, resident_context=None,
                                            resident_snapshot_bytes=0),
                             machine=named, basis=basis, vram_gib=vram_gib,
                             profile=card, forcing_intervals=forcing_intervals,
                             start_time=start_time, parent_top_pa=parent_top_pa,
                             restoring=restoring, _search_smaller=False)
            except autoplan.CannotPlan:
                continue
            cards[:] = [card]
            return (int(trial.nx), int(trial.ny))
        return None

    hi, best = 1.0, None
    while best is None:
        lo = hi * 2 ** -0.25
        if lo < 1 / 32:
            return None
        best = fits(lo)
        if best is None:
            hi = lo
    for _ in range(5):
        mid = (lo + hi) / 2
        found = fits(mid)
        if found is None:
            hi = mid
        else:
            lo, best = mid, found
    return best


__all__ = ["ChildPricing", "ColdCard", "DECLARED_BASIS", "MEASURED_BASIS",
           "PRICING_EPOCH", "cold_card", "declared_card",
           "declared_machine",
           "needs_machine", "price_child"]

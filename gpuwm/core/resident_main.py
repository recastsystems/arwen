"""Phase accounting for a single, mapped MYNN/RUC main domain.

Share the phase inventory with offline forecasts while retaining the
native boundary tables and the independent restart rates of the root.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import wraps
from types import SimpleNamespace
from weakref import ref

from gpuwm.core.child_memory import ChildWorkspaceEstimate


@dataclass(frozen=True, kw_only=True)
class MainEstimate(ChildWorkspaceEstimate):
    offline_workspace = False
    fit_width: int | None = None
    #: The user's cap on the card, for the radiation call's unused blocks.
    budget_bytes: int | None = None
    #: The most the history writer may keep on the card beside the peak, and only while that much is free: one frame,
    #: and the work memory that packs it there. The peak is what the domain needs and has no frame in it.
    frame_copy_bytes: int = 0

    @property
    def envelope_basis(self):
        return "Resident main with phase storage, native boundary tables and direct history."


_PLAIN = ContextVar("ordinary_main_price", default=False)


@contextmanager
def ordinary_price():
    """Every price asked in here is the ordinary storage's: for a door that cannot take the plan."""
    token = _PLAIN.set(True)
    try:
        yield
    finally:
        _PLAIN.reset(token)
#: Launch blocks a processor that the physics block has room for in Grell-Freitas' call. One is the least the plan
#: prices; :func:`fit_auto` takes three or two where the card has the room (gpuwm.core.gfl_lanes.block_bytes).
LAUNCH_BLOCKS = ContextVar("cumulus_launch_blocks", default=1)


def price(exp, estimate):
    """The shared solver gate and inventory also verify the late views."""
    if _PLAIN.get():
        return estimate
    from gpuwm.experiment import ExperimentConfig
    from gpuwm.core import child_memory

    if (not isinstance(exp, ExperimentConfig) or exp.projection is None
            or len(exp.domains) != 1 or exp.root.grid_id != 1
            or exp.nudging is not None or getattr(exp.relocation, "enabled", False)
            or getattr(exp.devices, "enabled", False)
            or exp.root.run.mp_physics not in (8, 18, 28)
            or exp.root.run.bl_pbl_physics != 5
            or exp.root.run.sf_surface_physics != 3):
        return estimate
    from contextlib import nullcontext
    from gpuwm.core import arwen_plus
    # The dry form is asked about the fused parts the run will take, which
    # a price before the start has not settled yet.
    with nullcontext() if exp.root.run.use_theta_m else arwen_plus.priced_for(exp):
        priced = child_memory.estimate_workspace(
            exp, estimate, estimate.local_memory_profile,
            top_pa=exp.vertical.p_top, main=True)
    if priced is None or priced.peak_envelope_bytes >= estimate.peak_envelope_bytes:
        return estimate
    from gpuwm.io.history_deflate import SCRATCH_BYTES
    from gpuwm.io.history_layout import history_frame_bytes
    return MainEstimate(**vars(replace(priced, workspace_bytes=0)),
                        frame_copy_bytes=int(history_frame_bytes(exp.root.run)) + SCRATCH_BYTES)


def frame_room(plan, free, cap=None) -> int:
    """What the start of a run says of the frame on the card: the writer's own rule, asked before the first frame.

    THE BREAKAGE: the start line and the record gave the peak alone. 449 x 369 x 49 with Thompson held 6,898 MiB where
    they said 6,834: the steps held 5,969, and the first frame put 930 more beside them.
    """
    from gpuwm.io.wrfout import _HISTORY_SNAPSHOT_HEADROOM
    peak = int(plan.peak_envelope_bytes)
    room = int(free) - peak - _HISTORY_SNAPSHOT_HEADROOM
    if cap is not None:
        room = min(room, int(cap) - peak)
    return max(0, min(int(getattr(plan, "frame_copy_bytes", 0) or 0), room))


def ordinary_storage_estimate(exp, **pricing):
    """The price of ``exp`` for a run that builds the ordinary storage and the shared workspaces: an ensemble member's.

    :func:`price` and :func:`gpuwm.core.root_tile_price.whole_estimate` lower the price of a lone main domain to that of
    the storage a single forecast builds.  A card filled at that price with members of the ordinary storage would hold
    too many of them.

    THE BREAKAGE: only the first of the two was taken back.  The second one's total is not the sum of its named parts,
    so an ensemble with Thompson or NSSL members that needed a second wave or a second card stopped at its plan.
    """
    from gpuwm.core.preflight import estimate_experiment
    return estimate_experiment(exp, allow_main_workspace=False, **pricing)


# Keep the staging policy out of the restart manifest. State objects
# are mutable and unhashable, so index by identity and hold them weakly.
# Each entry also keeps the priced process peak of the run.
_direct = {}


#: What the first step of this run bound, for its report; empty while the plan has not acted.
_ACTED: dict = {}


def record() -> dict:
    """The plan as the run took it: ``{}`` for a run that kept the ordinary storage."""
    return dict(_ACTED)


def direct_history(state):
    held = None if state is None else _direct.get(id(state))
    return held is not None and held[0]() is state


def peak_beside_frames(plan):
    """The priced peak of a main domain without its history frame, or None where nothing priced it block by block.

    A phase-priced domain has no frame in its price. The price of an ordinary fast suite kept whole
    (:func:`gpuwm.core.root_tile_price.whole_estimate`) states the frame as a term of its own.
    """
    if isinstance(plan, MainEstimate):
        return int(plan.peak_envelope_bytes)
    if getattr(plan, "whole_pool_bytes", 0):
        return int(plan.whole_pool_bytes + getattr(plan, "wider_radiation_bytes", 0) + plan.whole_outside_bytes)
    return None


def priced_whole(exp, machine, source, *, urban_columns=None):
    """The price of the domain as it will run, asked after its MYNN walk is settled: what its frames must leave free.

    The general envelope counts every slot beside the others, so a frame that takes the free memory fits under it. The
    block-by-block price has no such slack: before the pool has grown, the first frame would take the steps' room.
    """
    if machine is None or getattr(machine, "device_profile", None) is None:
        return None
    from gpuwm.core.preflight import admission_estimate, fit_aerosol_radiation
    plan = admission_estimate(exp, machine=machine, source=source, urban_columns=urban_columns)
    if getattr(machine, "vram_bytes", None) is not None:        # with the pieces the radiation has by now
        plan = fit_aerosol_radiation(plan, exp, int(machine.vram_bytes))
    return plan if getattr(plan, "whole_pool_bytes", 0) else None


def users_cap(options):
    """The most card memory the user lets this run hold, or None for all of it."""
    return options.vram_budget_bytes if options is not None and options.enabled else None


def attach_history(state, plan, *, budget_bytes=None):
    """A full device snapshot could overlap the charged compute workspace.

    ``budget_bytes`` is the user's cap on the card; a plan with phase storage brings its own.
    """
    peak = peak_beside_frames(plan)
    if peak is None:
        return
    key = id(state)

    def gone(dead):
        if key in _direct and _direct[key][0] is dead:
            del _direct[key]
    outside = getattr(plan, "whole_outside_bytes", 0) or getattr(plan, "non_pool_device_bytes", 0)
    _direct[key] = (ref(state, gone), peak, getattr(plan, "budget_bytes", None) or budget_bytes, int(outside),
                    getattr(plan, "frame_copy_bytes", None))


def cap_on_the_pool(state):
    """What the user's cap leaves for the memory pool and what is borrowed beside it, or None without a cap."""
    if not direct_history(state):
        return None
    _, _, budget, outside, _ = _direct[id(state)]
    return None if budget is None else int(budget) - outside


def snapshot_room(state, *, free, pool, held, live, reserve):
    """Device bytes one history frame may freeze beside the next steps.

    The price has no term for such a frame. The room is what the card has
    left once the run has grown to its priced peak and the usual reserve
    is kept: free memory alone says too much, because the first frame
    comes before the pool has reached that peak. ``pool`` is what the
    memory pool holds, ``held`` the part of it the history stream has kept
    for frames and ``live`` what earlier frames still occupy there. The
    pool is less than the process holds, so growth is never understated.

    A cap of the user holds for the frames as for the steps: beside the
    priced peak they get what the cap leaves, however empty the card is.
    A run capped at 6,861 MiB took 7,200 before, a checkpoint included (450 x 369 x 49).

    A plan with phase storage counts one frame (``frame_copy_bytes``), and the copies stay within it: a writer that is
    behind had one frame after the other on the card, and no number the run gave covered them.
    """
    _, peak, budget, _, frames = _direct[id(state)]
    growth = max(0, peak - max(0, pool - held))
    room = free - growth - reserve + max(0, held - live)
    if budget is not None:
        room = min(room, budget - peak - live)
    if frames is not None:
        room = min(room, frames - live)
    return max(0, room)


#: What :func:`needed` weighed last, for the one line :func:`admitted` prints.
_WEIGHED: dict = {}


def needed(exp, options, estimate, pricing):
    """The plan only for a domain that does not fit whole without it.

    The plan saves memory and pays for it at every radiation call, so a
    domain with room keeps the storage it has without the plan: the same
    radiation call, the same pool, the same history copies. The ordinary
    price is asked through the same admission, and its history frame is
    first cut to the room the card has, as the writer does it.
    """
    from gpuwm.core import preflight

    machine = pricing["machine"]
    if (not isinstance(estimate, MainEstimate) or getattr(machine, "vram_bytes", None) is None
            or (options is not None and options.mode != "auto")):
        return estimate
    budget = _budget(options, machine)
    with ordinary_price():
        ordinary = preflight.admission_estimate(exp, **pricing)
    if ordinary.history_snapshot_bytes:
        ordinary = preflight.fit_history_snapshot(
            ordinary, budget + preflight.EXTERNAL_MARGIN_BYTES)
    _WEIGHED.update(ordinary=int(ordinary.peak_envelope_bytes), budget=budget, free=int(machine.vram_bytes),
                    cap=None if options is None else options.vram_budget_bytes)
    return ordinary if ordinary.peak_envelope_bytes <= budget else estimate


def _budget(options, machine):
    """Free memory less the usual margin, or the smaller cap of the user."""
    from gpuwm.core.preflight import EXTERNAL_MARGIN_BYTES
    free = int(machine.vram_bytes)
    if options is not None and options.vram_budget_bytes is not None:
        return min(free, options.vram_budget_bytes)
    return free - EXTERNAL_MARGIN_BYTES


def _line(plan):
    """What :func:`needed` weighed last, in one plain line, or None where it weighed nothing."""
    if not _WEIGHED:
        return None
    gib = lambda n: f"{n / 2**30:.1f}"
    ordinary, budget = gib(_WEIGHED["ordinary"]), gib(_WEIGHED["budget"])
    frame = 0 if plan is None else frame_room(plan, _WEIGHED["free"], _WEIGHED["cap"])
    _WEIGHED.clear()
    if plan is None:
        return f"main domain: fits without sharing memory between arrays, needs {ordinary} of {budget} GiB"
    return (f"main domain: arrays share memory, needs {gib(plan.peak_envelope_bytes)} instead of {ordinary} GiB, "
            f"because the card has {budget} GiB for it"
            + (f", and up to {gib(frame)} GiB more for a copy of a history frame while that is free"
               if frame >= 2**30 // 20 else ""))


def _say(plan):
    """One line at the start of a run whose domain the plan could hold."""
    line = _line(plan)
    if line is not None:
        print(line, flush=True)


def storage_price(exp, machine, source, *, urban_columns=None):
    """The price of the storage :func:`storage` names: the plan's or the ordinary one's; None where it is not asked."""
    if (machine is None or getattr(machine, "device_profile", None) is None
            or exp.root.run.mp_physics not in (8, 18, 28)):
        return None
    from gpuwm.core.preflight import admission_estimate
    pricing = dict(machine=machine, source=source, urban_columns=urban_columns)
    return needed(exp, None, admission_estimate(exp, **pricing), pricing)


def storage(exp, machine, source, *, urban_columns=None):
    """The storage of a main domain without a ``[tiles]`` table on this card: the plan, or None for the ordinary one.

    THE ONE ANSWER. The start of a run takes it, ``gpuwm check`` and
    ``gpuwm domain`` say it (:func:`said`). They priced the plan alone
    before, and so named less than a run holds on a card with room.
    """
    plan = storage_price(exp, machine, source, urban_columns=urban_columns)
    return plan if isinstance(plan, MainEstimate) else None


def said(exp, machine, source, *, urban_columns=None):
    """The line the start of a run will print on this card, or None where it prints none: a tree, windows, no fit."""
    from gpuwm.core import streaming
    if machine is None or getattr(machine, "vram_bytes", None) is None or len(exp.domains) != 1:
        return None
    _WEIGHED.clear()
    options = streaming.options_for_domain(exp.domains[0], getattr(exp, "tiles", None) or streaming.OFF)
    if options.enabled:
        plan = streaming.cold_single_domain_admission(
            exp, machine=machine, options=options, source=source, urban_columns=urban_columns)
        if streaming.cold_single_domain_decision(exp, machine=machine, options=options, estimate=plan).stream:
            _WEIGHED.clear()
            return None
        plan = plan if isinstance(plan, MainEstimate) else None
    else:
        plan = storage(exp, machine, source, urban_columns=urban_columns)
    if plan is not None and plan.peak_envelope_bytes > _budget(options if options.enabled else None, machine):
        _WEIGHED.clear()
        return None
    return _line(plan)


def fit_auto(exp, options, estimate, pricing):
    """The widest walk of MYNN that fits, then the most launch blocks for cumulus that fit beside it."""
    plan = _fit_walk(exp, options, estimate, pricing)
    if (not isinstance(plan, MainEstimate) or not exp.root.run.cu_physics or options is None
            or options.mode != "auto" or pricing["machine"] is None):
        return plan
    from gpuwm.core import preflight
    budget = _budget(options, pricing["machine"])
    width = {} if plan.fit_width is None else {"mynn_column_chunk": plan.fit_width}
    for blocks in (3, 2):
        token = LAUNCH_BLOCKS.set(blocks)
        try:
            wider = preflight.admission_estimate(exp, **pricing, **width)
        finally:
            LAUNCH_BLOCKS.reset(token)
        if isinstance(wider, MainEstimate) and wider.peak_envelope_bytes <= budget:
            return replace(wider, fit_width=plan.fit_width, budget_bytes=plan.budget_bytes)
    return plan


def _fit_walk(exp, options, estimate, pricing):
    """Use the resident MYNN ladder on auto, leaving the planner read-only."""
    from gpuwm.core import preflight
    from gpuwm.core.mynn_pbl_scratch import SLOT_ZERO_FACE, mynn_rank_chunk_candidates

    machine = pricing["machine"]
    estimate = needed(exp, options, estimate, pricing)
    if (isinstance(estimate, MainEstimate)
            and getattr(options, "vram_budget_bytes", None) is not None):
        estimate = replace(estimate, budget_bytes=int(options.vram_budget_bytes))
    if (not isinstance(estimate, MainEstimate) or options is None
            or options.mode != "auto" or machine is None):
        return estimate
    budget = _budget(options, machine)
    if estimate.peak_envelope_bytes <= budget or not preflight.mynn_width_adjustable(exp):
        return estimate
    nz = exp.root.run.nz
    own = next(item.shape[0] // (nz + 1) for item in estimate.domains[0].items
               if item.name == SLOT_ZERO_FACE)
    ladder = [width for width in mynn_rank_chunk_candidates(nz) if width < own]
    if not ladder:
        return estimate

    def try_width(index):
        width = ladder[index]
        plan = preflight.admission_estimate(exp, **pricing, mynn_column_chunk=width)
        if isinstance(plan, MainEstimate) and plan.peak_envelope_bytes <= budget:
            return replace(plan, fit_width=width, budget_bytes=estimate.budget_bytes)
        return None

    best = try_width(0)
    if best is None:
        return estimate
    low, high = 0, len(ladder) - 1
    while low < high:
        mid = (low + high + 1) // 2
        priced = try_width(mid)
        if priced is None:
            high = mid - 1
        else:
            best, low = priced, mid
    return best


def admitted(exp, machine, source, estimate, *, urban_columns=None):
    """Resolve the plan on the cold profile, after any resident width fit.

    Bare resident mode skips the automatic estimate. Admission in this
    mode may have pinned a smaller MYNN walk. Resolve that walk before
    creating the state. Boundary species change table bytes only.
    """
    if estimate is not None:
        _say(estimate if isinstance(estimate, MainEstimate) else None)
        if not isinstance(estimate, MainEstimate):
            return None
        if estimate.fit_width is not None:
            from gpuwm.core.mynn_pbl_scratch import (
                mynn_rank_chunk_candidates, pin_mynn_column_chunk)
            if estimate.fit_width not in mynn_rank_chunk_candidates(exp.root.run.nz):
                raise ValueError("resident MYNN width changed after automatic admission")
            pin_mynn_column_chunk(estimate.fit_width)
        return estimate
    plan = storage(exp, machine, source, urban_columns=urban_columns)
    _say(plan)
    return plan


def whole_road(exp, machine, source, estimate, *, urban_columns=None, log=print):
    """How a main domain that stays whole on this card is stored: ``(plan, price)``, one of them or neither.

    EVERY DOOR ASKS IT HERE, once its admission has let the domain stay whole: ``gpuwm run``, the prepared forecast,
    and the met_em and WRF-input doors through the prepared tree. Each had its own copy of these lines, and the doors
    without one were priced at a plan nobody had taken. ``plan`` is the storage in phases, for a domain that needs it
    to fit. ``price`` is the block-by-block price of the ordinary storage, after its MYNN walk was widened to what the
    card has room for. ``estimate`` is what an automatic ``[tiles]`` admission was judged from, or None.
    """
    plan = admitted(exp, machine, source, estimate, urban_columns=urban_columns)
    if plan is not None or machine is None:
        return plan, None
    from gpuwm.core import streaming
    streaming.widen_resident_mynn(exp, machine=machine, source=source, urban_columns=urban_columns, log=log)
    return None, priced_whole(exp, machine, source, urban_columns=urban_columns)


def hold(state, plan, whole_price, *, model=None, options=None):
    """Bind :func:`whole_road`'s answer to the run, before its first history frame is written.

    ``options`` is the ``[tiles]`` table the domain runs under: its cap on the card holds for the frames too.
    """
    if plan is not None and model is not None:
        model._resident_main = plan
    attach_history(state, whole_price if plan is None else plan, budget_bytes=users_cap(options))


def fixed_step(original, plan):
    """Keep the driver signature and observer hooks on a fixed-step run."""
    if plan is None:
        return original
    from gpuwm.core.dycore import step
    if original is not step:
        raise ValueError("resident main storage requires the ordinary stepper")
    return wrap(SimpleNamespace(), original, plan)


def scheduled_step(model, original):
    # Prepared single-domain runs have no tree memory ledger.
    estimate = getattr(model, "_resident_main", None)
    if estimate is None:
        estimate = getattr(getattr(model, "memory_ledger", None), "estimate", None)
    if not isinstance(estimate, MainEstimate):
        return original
    attach_history(model.root.state, estimate)
    return wrap(model, original, estimate)


def wrap(model, original, estimate):
    """Bind at the first physical step after restoring and writing frame zero."""
    from gpuwm.core import resident_workspace as ws
    from gpuwm.core.rrtmgp import card_budget

    @wraps(original)
    def advance(state, cfg, **kw):
        cached = getattr(model, "_main_air", None)
        if cached is None:
            if not ws.supported(cfg):
                raise ValueError("resident main settings changed after admission")
            if hasattr(state, "p"):
                # A checkpoint brings each held rate without a producer as
                # an array of its own, seven volumes more than a cold start
                # holds: put them back on one zero array, every bit read.
                import cupy as cp
                from tilestream.device_window import _rejoin_zeros
                _rejoin_zeros(state.physics, cfg, cp)
            air = ws.bind(state, estimate.mynn_layout)
            if hasattr(state, "p"):
                cp.get_default_memory_pool().free_all_blocks()
            cached = model._main_air = (state, air)
            _ACTED.update(planned_bytes=int(getattr(estimate, "peak_envelope_bytes", 0) or 0),
                          direct_history=direct_history(state))
            frame = int(getattr(estimate, "frame_copy_bytes", 0) or 0)
            if frame:
                _ACTED["frame_copy_bytes"] = frame
        if cached[0] is not state:
            raise ValueError("resident main workspace belongs to another state")
        with card_budget(getattr(estimate, "budget_bytes", None)), ws.step(state, air=cached[1]):
            return original(state, cfg, **kw)
    return advance

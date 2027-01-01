"""The kernels' stack, on the card before the first step.

The driver keeps one block of card memory in each process for what the kernels hold in their own frames: the bytes a
thread needs beyond the default stack, for every thread the card can hold. It grows at the first launch that needs
more and stays (CUDA Driver API, CU_CTX_LMEM_RESIZE_TO_MAX: the default, and it cannot be turned off). All streams and
threads of the process share it. Every plan counts it from the start
(:func:`gpuwm.core.preflight.kernel_local_memory_bytes`).

THE BREAKAGE THIS PREVENTS. The first radiation call of 200 x 160 x 129 took what looked free on 12,000 MiB, the memory
pool kept it, and Thompson's kernels, the next with a larger stack, did not start: the pool does not give way to a
launch. With the stack on the card, what looks free is free.

ONE SETTING FOR THE CARD. A change of it frees the block and makes another, and a kernel that runs meanwhile, or is
launched for the block that is gone, stops the process. So it changes only while nothing runs: the card finishes its work
first, and forecasts that run side by side in one process never touch it, neither at their start nor at their end. Whoever
starts them puts the largest of all on the card before the first and takes it off after the last (:func:`for_all`).
"""
from __future__ import annotations

from contextlib import contextmanager
import sys
import threading

#: ``cudaLimitStackSize``.
STACK_LIMIT = 0
#: The cards whose stack is set for all of several forecasts, and by how many such runs.
_FOR_ALL: dict[int, int] = {}
_FOR_ALL_LOCK = threading.Lock()


def widest_frame(cfgs, profile) -> int:
    """Bytes a thread of the largest kernel frame these domains launch, as the plan counts them; 0 within the default."""
    from datetime import datetime
    from gpuwm.core.gfl_lanes import stack_bytes
    from gpuwm.core.preflight import kernel_local_memory_bytes
    from gpuwm.experiment import experiment_from_run_config
    stack = max((kernel_local_memory_bytes(experiment_from_run_config(cfg, datetime(2000, 1, 1)), profile=profile)
                 for cfg in cfgs), default=0)
    frame = profile.default_stack_limit_bytes + -(-stack // profile.resident_thread_capacity) if stack else 0
    # Grell-Freitas in lanes has its stack in a row of its own (gpuwm.core.root_tile_price.card_terms).
    lanes = any(3 in (cfg.cu_physics, cfg.shcu_physics) and getattr(cfg, "cu_gf_version", "") == "gfl_873b414"
                for cfg in cfgs)
    return max(frame, stack_bytes(profile)) if lanes else frame


def _side_by_side(card) -> bool:
    """Whether several forecasts of this process may be running on ``card``."""
    members = sys.modules.get("gpuwm.ensemble.member_stream")
    return bool(_FOR_ALL.get(card) or (members is not None and members._RUNNING.get(card)))


@contextmanager
def for_all(cards, cfgs, *, array_module=None):
    """The largest stack of all these domains on each of ``cards``, while the forecasts that hold them run side by side.

    THE BREAKAGE THIS PREVENTS (31 Dec 2026). Every member of an ensemble put its own stack on the card at its start and
    took it off at its end, 4,528 to 9,232 bytes a thread by its physics, while the others stepped. With 16 members of
    48 x 48 x 49 on a card of 16 GB the card stopped the process in 2 of 3 runs, once at the start of a member and once at
    the end of one.
    """
    import cupy as cp
    cards = list(dict.fromkeys(int(card) for card in cards))
    cfgs = tuple(cfgs)
    if not cards or not cfgs or array_module not in (None, cp):
        yield
        return
    from gpuwm.core.card_room import spill_heap_bytes
    given, heap = [], spill_heap_bytes(cfgs)
    for card in cards:
        with cp.cuda.Device(card):
            place(cfgs, at_exit=given.append)
            if heap:                    # the heap of Grell-Freitas is one setting of the whole card too
                from gpuwm.core.gfl_873b414 import _spill_heap
                _spill_heap()
    with _FOR_ALL_LOCK:
        for card in cards:
            _FOR_ALL[card] = _FOR_ALL.get(card, 0) + 1
    try:
        yield
    finally:
        with _FOR_ALL_LOCK:
            for card in cards:
                _FOR_ALL[card] -= 1
        for give_back in reversed(given):
            give_back()


def place(cfgs, *, at_exit=None) -> int:
    """Put the largest stack of these domains on the current card. Returns the bytes a thread it is set to, else 0.

    It never ends a run: where the card has no room for it, the launch that truly needs it says so. ``at_exit`` takes
    the callback that gives it back when the run is over, so a later run in this process reads a whole card.
    """
    import cupy as cp
    from gpuwm.core import preflight
    runtime = cp.cuda.runtime
    if getattr(runtime, "is_hip", False):
        return 0
    try:
        before, card = int(runtime.deviceGetLimit(STACK_LIMIT)), int(runtime.getDevice())
    except runtime.CUDARuntimeError:
        return 0                        # no card in this process
    if _side_by_side(card):
        return 0                        # for_all() has set it, or the driver grows it at the launch that needs more
    profile = preflight.live_device_local_memory_profile()
    frame = 0 if profile is None else widest_frame(cfgs, profile)
    if frame <= before:
        return 0
    if not _set(cp, frame):
        return 0
    if at_exit is not None:
        now = int(runtime.deviceGetLimit(STACK_LIMIT))                      # the driver rounds: 3,528 reads 3,536

        def give_back():
            with cp.cuda.Device(card):
                # Not what another run here set since, and not under forecasts that began since.
                if int(runtime.deviceGetLimit(STACK_LIMIT)) == now and not _side_by_side(card):
                    runtime.deviceSynchronize()
                    runtime.deviceSetLimit(STACK_LIMIT, before)
        at_exit(give_back)
    return frame


def _set(cp, frame) -> bool:
    """Set the stack of the current card, at need after the pool's unused blocks went back; whether it has the room."""
    runtime = cp.cuda.runtime
    for again in (False, True):
        if again:
            cp.get_default_memory_pool().free_all_blocks()
        try:
            runtime.deviceSynchronize()
            runtime.deviceSetLimit(STACK_LIMIT, frame)
            return True
        except runtime.CUDARuntimeError as error:
            if error.status != runtime.errorMemoryAllocation:
                raise
    return False


@contextmanager
def lent():
    """The stack off the card while another process of this run works on it, and back afterwards.

    A nest whose step is not on record yet records it once, in a process of its own that has a stack of its own
    (:func:`tilestream.step_record.make`). This process launches nothing meanwhile. With both on the card a recording on
    a tight card would lack up to 1.8 GB, and the run would move every field in every step.
    """
    import cupy as cp
    from gpuwm.core.preflight import live_device_local_memory_profile
    held = held_bytes()
    if held and _side_by_side(int(cp.cuda.runtime.getDevice())):
        held = 0                        # the others of this process go on launching
    now = int(cp.cuda.runtime.deviceGetLimit(STACK_LIMIT)) if held else 0
    if held:
        cp.cuda.runtime.deviceSynchronize()
        cp.cuda.runtime.deviceSetLimit(STACK_LIMIT, int(live_device_local_memory_profile().default_stack_limit_bytes))
    try:
        yield
    finally:
        if held:
            _set(cp, now)


def held_bytes() -> int:
    """What the stack that is set on the current card takes of it, 0 where nothing beyond the default is set."""
    import cupy as cp
    from gpuwm.core.preflight import live_device_local_memory_profile
    runtime = cp.cuda.runtime
    if getattr(runtime, "is_hip", False):
        return 0
    profile = live_device_local_memory_profile()
    return 0 if profile is None else profile.reservation_bytes(int(runtime.deviceGetLimit(STACK_LIMIT)))

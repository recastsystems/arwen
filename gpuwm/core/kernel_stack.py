"""The kernels' stack, on the card before the first step.

The driver keeps one block of card memory in each process for what the kernels hold in their own frames: the bytes a
thread needs beyond the default stack, for every thread the card can hold. It grows at the first launch that needs
more and stays (CUDA Driver API, CU_CTX_LMEM_RESIZE_TO_MAX: the default, and it cannot be turned off). All streams and
threads of the process share it. Every plan counts it from the start
(:func:`gpuwm.core.preflight.kernel_local_memory_bytes`).

THE BREAKAGE THIS PREVENTS. The first radiation call of 200 x 160 x 129 took what looked free on 12,000 MiB, the memory
pool kept it, and Thompson's kernels, the next with a larger stack, did not start: the pool does not give way to a
launch. With the stack on the card, what looks free is free.
"""
from __future__ import annotations

from contextlib import contextmanager

#: ``cudaLimitStackSize``.
STACK_LIMIT = 0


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
                if int(runtime.deviceGetLimit(STACK_LIMIT)) == now:         # not what another run here set since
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
    now = int(cp.cuda.runtime.deviceGetLimit(STACK_LIMIT)) if held else 0
    if held:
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

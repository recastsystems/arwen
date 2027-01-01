"""The door for a program that runs the engine itself: what the ``gpuwm`` command switches on, by two calls.

A forecast started by ``gpuwm run`` takes the fast binary32 kernels (docs/regional-fast.md), decides about ArWen+ for its
configuration (docs/arwen-plus.md) and compiles its missing kernels on all cores beside its start.  A program that imports
the engine gets none of that by itself, on purpose: its numbers must not change under a new engine with nothing asked
(:func:`gpuwm.core.regional_speed.arwen_door_scope`).  This module is how it asks::

    import gpuwm.library
    gpuwm.library.enter()                       # first, before any kernel is loaded
    ...                                         # build an ExperimentConfig
    gpuwm.library.enter(experiment)             # what depends on the configuration: ArWen+, domain by domain
    gpuwm.library.warm(experiment, wait=True)   # optional: compile now, on all cores, what the pack does not hold
    ...                                         # build the model, execute_experiment(...)

A game, a notebook and a service then run the same kernels as the command, and get the same numbers.
"""
from __future__ import annotations

import os
import time


def enter(experiment=None, *, fast: bool = True) -> dict:
    """Enter ArWen's door for this process and return what is on.

    Call it before anything of the engine runs: a kernel that is loaded keeps the form it was loaded in.  Without
    ``experiment`` it turns on the fast numerics defaults, for the whole process and the processes it starts; with one it
    also decides about ArWen+ for that configuration, as the command does before it prepares a run.  Both may be called
    again, for another configuration too.

    ``fast=False`` keeps the ordinary kernels for the whole process, also where the environment asks for the fast ones.
    ``GPUWM_FAST_DEFAULTS=0`` set by the user does the same and is kept, as is every switch set by name.  A switch strict
    numerics refuses raises ValueError.

    Returns ``{"fast_defaults": [...], "arwen_plus": {...}, "switches": {...}}``.
    """
    from gpuwm.core import arwen_plus, regional_speed

    if not fast:
        os.environ[regional_speed.FAST_DEFAULTS_ENV] = "0"
    regional_speed.door()
    if experiment is not None:
        from gpuwm.kernel_prewarm import take_forecast_decision
        take_forecast_decision(experiment)
    return {"fast_defaults": list(regional_speed.fast_defaults_on()), "arwen_plus": arwen_plus.default_record(),
            "switches": regional_speed.record()}


def warm(experiment, *, wait: bool = False, timeout_s: float | None = None, progress=None) -> dict | None:
    """Compile the kernels of ``experiment`` that no ready-made pack and no cache holds, on all cores.

    Returns at once unless ``wait``; the model may be built meanwhile, and a kernel it asks for early is waited for and not
    compiled twice.  With ``wait`` it returns when all are done, or after ``timeout_s`` seconds; ``progress(done, total)`` is
    then called about twice a second.  It enters the door for ``experiment`` first (:func:`enter`), because what has to be
    compiled depends on it.

    Returns the plan's record, with ``finished`` and ``seconds`` added, or None where there is nothing to compile for (no
    card, ``GPUWM_KERNEL_PLAN=off``); the run then compiles each kernel when it first needs it.
    """
    from gpuwm import kernel_plan
    from gpuwm.kernel_prewarm import start_plan

    started = time.monotonic()
    enter(experiment)
    record = start_plan(experiment)
    if record is None:
        return None
    while True:
        done, total = kernel_plan.jobs_done()
        if wait and progress is not None:
            progress(done, total)
        passed = time.monotonic() - started
        if not wait or done == total or (timeout_s is not None and passed >= timeout_s):
            return {**record, "finished": done == total, "jobs": total, "seconds": round(passed, 2)}
        time.sleep(0.5 if timeout_s is None else min(0.5, max(0.01, timeout_s - passed)))


__all__ = ["enter", "warm"]

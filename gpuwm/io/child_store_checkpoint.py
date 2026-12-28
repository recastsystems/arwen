"""Freeze independent host runs before handing off to the normal streamed writer."""
from __future__ import annotations

import numpy as np

from gpuwm.io.child_store_frame import copy_rows


def _members(store):
    from tilestream.physics_inventory import carrier_inventory, checkpointed_carriers
    return checkpointed_carriers(carrier_inventory(store))


def reservation_size(stepper):
    """Only ordinary single-GPU host sweeps have no other state to freeze."""
    from gpuwm.core.nest_accumulation import capture

    if (not stepper.host_store or getattr(stepper, "ranked", False)
            or callable(getattr(stepper._run, "checkpoint_store", None))
            or stepper._ensemble_stochastic_binding() is not None
            or stepper._restart_only_members()):
        return 0
    owner = stepper._nest_archive_state()
    if capture(owner):
        return 0
    # StreamedDomain may keep feedback on a distinct resident state.
    # The ordinary store copy is incomplete if either carries feedback.
    for state in (owner, getattr(stepper, "_state", None)):
        if (getattr(state, "_setup_feedback_base", None) is not None
                or getattr(state, "_setup_feedback_geography", None) is not None):
            return 0
    fields = _members(stepper.store)
    if not all(isinstance(a, np.ndarray) for a in fields.values()):
        return 0
    return sum((a.nbytes + 255) & ~255 for a in fields.values())


def prepare(stepper, path, cfg, header, storage):
    """Copy post-reset store bytes before the next sweep starts.

    No pinned transfer uses this private, ordinary RAM copy. The writer
    validates the manifest and freezes scalar metadata on this thread.
    """
    from tilestream.restart_stream import prepare_streamed_restart

    stepper._run.drain()
    if not reservation_size(stepper):
        return None
    try:
        owns = copy_rows(_members(stepper.store), storage)
    except MemoryError:
        return None
    if owns is None:
        return None
    return prepare_streamed_restart(
        path, owns, cfg, scalars=stepper.scalars, tree_header=header,
        setup=stepper.restart_setup(), template_state=stepper.template_state,
        archive_state=stepper._nest_archive_state(), check_pinned=False)

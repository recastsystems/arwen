"""Freeze independent host runs before handing off to the normal streamed writer."""
from __future__ import annotations

import numpy as np

from gpuwm.io.child_store_frame import copy_rows


def _members(store):
    from tilestream.physics_inventory import carrier_inventory, checkpointed_carriers
    return checkpointed_carriers(carrier_inventory(store))


def reservation_size(stepper):
    """Only ordinary single-GPU host sweeps have no other state to freeze."""
    if stepper._restart_only_members():
        return 0
    return _own_size(stepper, _members(stepper.store))


def _own_size(stepper, fields):
    """Bytes of an own copy of ``fields``, 0 where a checkpoint holds more than a copy of the store."""
    from gpuwm.core.nest_accumulation import capture

    if (not stepper.host_store or getattr(stepper, "ranked", False)
            or callable(getattr(stepper._run, "checkpoint_store", None))
            or stepper._ensemble_stochastic_binding() is not None):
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
        path, owns, cfg, scalars=stepper.scalars, tree_header=header, maxima_since=getattr(stepper, "maxima_since", None),
        stepper=stepper,
        setup=stepper.restart_setup(), template_state=stepper.template_state,
        archive_state=stepper._nest_archive_state(), check_pinned=False)


def own_copy(stepper, extra_scratch_slots=()):
    """The store's checkpoint members in memory of their own, so the forecast goes on while they are written.

    A tiled 12 km domain stood still for 7 s at each checkpoint, until its 5 GB file was on the disk.  None where the
    copy does not fit beside the run in system memory, or where the store is not all a checkpoint holds: the file is
    then written before the next step, as before.
    """
    from tilestream import hoststore
    from tilestream.restart_stream import _checkpoint_carriers, _store_arrays

    stepper._run.drain()
    fields = _checkpoint_carriers(_store_arrays(stepper.store), extra_scratch_slots)
    size = _own_size(stepper, fields)
    if not size:
        return None

    def short():
        return size - hoststore.spare_room()

    missing = short()
    if missing > 0 and not (hoststore.release_spare(missing) and short() <= 0):
        return None
    try:
        return copy_rows(fields, np.empty(size, np.uint8))
    except MemoryError:
        return None

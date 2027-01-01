"""What a module's own tables keep on the card from one call to the next, and when each of it goes.

After its first move a nest in tiles is built, and steps, in one block of card memory (:class:`gpuwm.ingest
.reconstruction_store.ReconstructionReservation`), and the next place is built in the same block. What a step puts into a
module's table lies in that block too. THE BREAKAGE: it stayed there when the nest left the place, 12 to 26 MiB more at
every move, because the tables are keyed by streams and addresses of a tile owner that has closed and is not coming back.

A table that holds card memory is one of three kinds, and ``tests/test_kept_on_card.py`` refuses one that is none:

* work memory of one stream, in :data:`OF_A_STREAM`: it goes when the owner of the stream closes (:func:`retire_stream`);
* work memory or a list of addresses that is made again when it is missing, in :data:`MADE_AGAIN`: what of it lies in the
  block goes when a nest leaves it (:func:`leave`);
* a value for the rest of the run (coefficients, the ring of Courant numbers): it is made in :func:`for_the_run`, which is
  never such a block. A graph or another domain may read it for as long as the run lasts.
"""
from __future__ import annotations

from contextlib import nullcontext
import sys

#: ``(module, function)``: a scheme's own way to let go of a finished stream's memory, called with ``device_id`` and
#: ``stream`` on that card.
RELEASERS = (
    ("gpuwm.core.ruc_fused", "release_ruc_driver_stream_scratch"),
    ("gpuwm.core.ruc_gpu", "release_ruc_stream_scratch"),
    ("gpuwm.core.rrtmgp", "release_rrtmgp_stream_scratch"),
    ("gpuwm.core.mynn_pbl_runtime", "release_mynn_stream_scratch"),
    ("gpuwm.core.gfl_873b414", "release_gfl_stream_scratch"),
)

#: ``(module, table, where the card stands in its keys, where the address of the stream stands)``.
OF_A_STREAM = (
    ("gpuwm.core.ysu", "_YSU_WORKSPACE_CACHE", 0, 2),
    ("gpuwm.core.column_lanes", "_HELD", 0, 2),
    ("gpuwm.core.mynn_pbl_gpu", "_DMP_AUX_SCRATCH", 0, 1),
    ("gpuwm.core.satmedmf", "_PTR_TABLES", 0, 1),
    ("gpuwm.core.wsm6", "_WSM6_DT_CACHE", 0, 1),
    ("gpuwm.core.rrtmg_legacy_prep", "_XP_TABLES", 1, 2),
    ("gpuwm.core.urban_ucm", "_PTR_CACHE", 0, 1),
    ("gpuwm.core.ruc_8c9f1a8_gpu", "_STATIC_CACHE", 0, 1),
)

#: ``(module, table)``.  Every reader looks here at each call and makes what is missing; a recorded graph names what it
#: read by address in its own key.
MADE_AGAIN = (
    ("gpuwm.core.column_scratch", "_ARENA"),
    ("gpuwm.core.wsm6", "_WSM6_WS_CACHE"),
    ("gpuwm.core.mynn471_gpu", "_PACK_TABLES"),
    ("gpuwm.core.mynn471_gpu", "_COPY_TABLES"),
    ("gpuwm.core.urban_ucm", "_STATUS"),
    ("gpuwm.core.urban_ucm", "_MASKS"),
    ("gpuwm.core.rad_shade", "_GLOBAL_CACHE"),
)


def for_the_run():
    """Where to make what a module keeps for the rest of the run: ``with for_the_run(): table = cp.asarray(...)``.

    Outside the block of a nest that moves; anywhere else it changes nothing.
    """
    import cupy as cp

    asked = getattr(getattr(cp, "cuda", None), "get_allocator", None)     # a stand-in for CuPy on the host has none
    block = getattr(asked() if asked is not None else None, "__self__", None)
    if not getattr(block, "left_at_a_move", False):
        return nullcontext()
    from gpuwm.core.build_spill import shared_allocator
    return cp.cuda.using_allocator(shared_allocator())


def _table(module, name):
    """The table of a module that this process has loaded, or an empty one: nothing is imported to be emptied."""
    return getattr(sys.modules.get(module), name, None) or {}


def retire_stream(device_id, stream):
    """Let go of all that the modules keep for ``stream``, which has ended its work and gets no more.

    The caller owns the stream and has selected its card.
    """
    device_id, address = int(device_id), int(stream.ptr)
    for module, name in RELEASERS:
        release = getattr(sys.modules.get(module), name, None)
        if release is not None:
            release(device_id=device_id, stream=stream)
    for module, name, card, place in OF_A_STREAM:
        table = _table(module, name)
        for key in list(table):
            if isinstance(key, tuple) and len(key) > place and key[card] == device_id and key[place] == address:
                table.pop(key, None)


def leave(pieces):
    """Let go of what the :data:`MADE_AGAIN` tables hold in ``pieces``, ``(address, bytes)`` of card memory; how many
    entries that were.  Nothing may be running in them: the caller has closed the owner that stepped there."""
    gone = 0
    for module, name in MADE_AGAIN:
        table = _table(module, name)
        for key, value in list(table.items()):
            if any(start <= address < start + size for address in _addresses(value) for start, size in pieces):
                table.pop(key, None)
                gone += 1
    return gone


def _addresses(value):
    """The card addresses of the arrays in ``value``: an array, or a tuple, list or dictionary of them."""
    if isinstance(value, (tuple, list)):
        for item in value:
            yield from _addresses(item)
    elif isinstance(value, dict):
        yield from _addresses(tuple(value.values()))
    elif hasattr(value, "__cuda_array_interface__"):
        yield int(value.data.ptr)

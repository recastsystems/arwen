"""The copies of one window and one direction as a prepared table that one call of the library hands to the driver.

:func:`tilestream.overlap.issue_parts` sends a window's fields in up to seventeen groups, each with an event to wait for
or to record.  The descriptors of a group are worked out once and kept (``gather._HostBatch``), but every step asked for
the address of every field again, group by group, and then made some thirty calls to the driver, each of which gave the
interpreter's lock away and took it back.  Here the whole list is kept as rows, and
``gpuwm_card_rows_issue`` (tools/rustwx/crates/rw-cu99-launch/src/card_rows.rs) issues them without the lock.

A table is found by the identity of the host arrays (it holds them), the stream, the events and the staging buffer.  The
card's arrays are compared by address: a step makes the boundary layer's tendencies anew, so a few names lie somewhere
else each time, and only their descriptors are moved.  Where more has changed, another table is made.  Whatever a table cannot
hold goes the old way, group by group: ordinary (pageable) memory, a copy from card to card, a driver without the
batched call, a library without this call.
"""
from __future__ import annotations

import ctypes
import threading

import numpy as np

from tilestream import gather, host_rows

ROW = np.dtype([("kind", "<u4"), ("count", "<u4"), ("stream", "<u8"), ("what", "<u8")])
WAIT, RECORD, COPIES = 1, 2, 3
_CALLS = {WAIT: "cuStreamWaitEvent", RECORD: "cuEventRecord", COPIES: "cuMemcpy3DBatchAsync_v2"}
#: Tables kept for one plan's groups: one for each buffer that serves the window, and a few to spare.
KEPT = 8
#: More names than this at a new address are another buffer, not a few new arrays in the same one.
MOVED = 24

_ISSUE = None
_ISSUE_LOCK = threading.Lock()


class _Driver(ctypes.Structure):
    _fields_ = [("wait", ctypes.c_void_p), ("record", ctypes.c_void_p), ("copies", ctypes.c_void_p)]


def _issue_call():
    """``(function, driver entries)``, or ``()`` where the library or the driver has no such call."""
    global _ISSUE
    if _ISSUE is not None:
        return _ISSUE
    with _ISSUE_LOCK:
        if _ISSUE is not None:
            return _ISSUE
        try:
            from gpuwm.core import cu99_launch
            function = cu99_launch.load().gpuwm_card_rows_issue
            function.argtypes = (ctypes.POINTER(_Driver), ctypes.c_void_p, ctypes.c_size_t,
                                 ctypes.POINTER(ctypes.c_size_t))
            function.restype = ctypes.c_int32
            driver = cu99_launch._cuda_driver()
            _ISSUE = function, _Driver(*(ctypes.cast(getattr(driver, _CALLS[kind]), ctypes.c_void_p)
                                         for kind in (WAIT, RECORD, COPIES)))
        except (OSError, AttributeError, RuntimeError):
            _ISSUE = ()
    return _ISSUE


class Parts(tuple):
    """The groups of one plan (``overlap.host_parts``) with the tables made from them."""

    def __new__(cls, parts):
        self = super().__new__(cls, parts)
        self.tables = {}
        self.names = tuple(dict.fromkeys(name for part in self if part is not None for name in part.field_names))
        groups = [part for part in self if part is not None]
        kinds = {copy.memkind for part in groups for copy in part.copies}
        rt, call = gather._runtime(), gather._batch_memcpy3d_fn()
        #: Every group goes between the host and the card, all the same way, and the driver has the batched call.
        self.batched = (bool(groups) and call is not None and len(kinds) == 1
                        and kinds <= {rt.memcpyHostToDevice, rt.memcpyDeviceToHost}
                        and all(part._device_windows is None for part in groups))
        self.device = rt.getDevice() if self.batched else None
        self.to_card = self.batched and kinds == {rt.memcpyHostToDevice}
        #: A group of one copy has no batch of its own (``_HostBatch.build``): here it is a batch of one.
        self.batches = tuple(None if part is None else part._host_batch or gather._HostBatch(call, part.copies)
                             for part in self) if self.batched else ()
        self.tail = any(batch is not None and batch._tail for batch in self.batches)
        return self


def issue(parts, src, dst, stream, wait, signal) -> bool:
    """Issue the groups from their table; False: nothing was issued, and the caller goes group by group."""
    if not getattr(parts, "batched", False) or gather._has_pageable_fallback:
        return False
    call = _issue_call()
    pointer = getattr(stream, "ptr", 0)
    if not call or not pointer:
        return False
    device = gather._runtime().getDevice()
    if device != parts.device:
        return False
    stage = 0
    if parts.tail and not parts.to_card:
        # What _HostBatch.issue asks for too: the staging buffer that rounds the last bytes of a row up.
        buffer = gather._HostBatch.stage(stream)
        stage = 0 if buffer is None else int(buffer.data.ptr)
    host, card = (src, dst) if parts.to_card else (dst, src)
    names = parts.names
    held = [host[name] for name in names]
    address = gather.array_pointer
    at = np.array([address(card[name]) for name in names], dtype=np.uint64)
    key = (int(pointer), stage, id(wait), id(signal), tuple(map(id, held)))
    table = None
    for kept in parts.tables.get(key, ()):
        changed = np.flatnonzero(kept.at != at)
        # What a table cannot hold lies with the host arrays, which the key names: no other address mends it.
        if kept.rows is None or len(changed) == 0 or len(changed) <= MOVED and kept.move(changed, at, card, names):
            table = kept
            break
    if table is None:
        if sum(map(len, parts.tables.values())) >= KEPT:
            parts.tables.clear()
        table = _Table(parts, src, dst, stream, wait, signal, at, held)
        parts.tables.setdefault(key, []).append(table)
    rows = table.rows
    if rows is None:
        return False
    function, driver = call
    issued = ctypes.c_size_t()
    code = function(driver, table.address, len(rows), issued)
    if code:
        kind = int(rows["kind"][min(issued.value, len(rows) - 1)])
        raise RuntimeError(f"{_CALLS[kind]} failed: {code}")
    return True


class _Table:
    """The rows of one window, one direction and one buffer; ``rows`` is None where the driver's batches cannot hold it."""

    def __init__(self, parts, src, dst, stream, wait, signal, at, held):
        # The host arrays and the events stay alive with the rows that name them.
        self.held = held, wait, signal
        self.at, self.rows, self.address = at, None, 0
        rows, batches = [], []
        if not self._collect(rows, batches, parts, src, dst, stream, wait, signal):
            return
        # One array of its own for all descriptors: a group's batch keeps the original under the addresses it was made for.
        self.descriptors = np.concatenate(batches)
        self.rows = np.array(rows, dtype=ROW)
        copies = self.rows["kind"] == COPIES
        ends = np.cumsum(self.rows["count"][copies], dtype=np.uint64)
        self.rows["what"][copies] = (self.descriptors.ctypes.data + (ends - self.rows["count"][copies])
                                     * np.uint64(self.descriptors.itemsize))
        self.address = int(self.rows.ctypes.data)
        # Which of the card's arrays each descriptor goes to or comes from, and how far into it.
        card = dst if parts.to_card else src
        self.shapes = [_shape(card[name]) for name in parts.names]
        self.sizes = np.array([card[name].nbytes for name in parts.names], dtype=np.uint64)
        self.shared = _sharing(np.arange(len(at)), at, self.sizes)
        self.pointers = self.descriptors["dst_ptr" if parts.to_card else "src_ptr"]
        inside = (self.pointers[:, None] >= at) & (self.pointers[:, None] < at + self.sizes)
        self.owned = np.flatnonzero(inside.any(axis=1))  # the rest starts from the staging buffer
        self.owner = inside[self.owned].argmax(axis=1)
        self.offset = self.pointers[self.owned] - at[self.owner]

    @staticmethod
    def _collect(rows, batches, parts, src, dst, stream, wait, signal) -> bool:
        pointer = int(stream.ptr)
        host = src if parts.to_card else dst

        def copies(descriptors, count):
            batches.append(descriptors[:count])
            rows.append((COPIES, count, pointer, 0))

        for q, batch in enumerate(parts.batches):
            if batch is not None:
                if wait is not None:
                    rows.append((WAIT, 0, pointer, int(wait[q].ptr)))
                commands, ordered = batch.resolve(src, dst, stream)
                for descriptors, _address, count in commands:
                    copies(descriptors, count)
                # Copies onto one another's bytes keep their order: each is a batch of its own on the stream.
                for copy in ordered:
                    if not gather.is_pinned(host[copy.name]):
                        return False
                    descriptors, _address, count, left = gather._HostBatch(batch._fn, [copy])._prepare(src, dst)
                    if left:
                        return False
                    copies(descriptors, count)
            if signal is not None:
                rows.append((RECORD, 0, pointer, int(signal[q].ptr)))
        return True

    def move(self, changed, at, card, names) -> bool:
        """The arrays ``changed`` lie at ``at`` now; False, with nothing touched, where that needs a new table.

        An array that shares bytes with another, before or after, is not moved: which descriptors are its own, or their
        order, could change with it.
        """
        if (self.shared[changed].any() or _sharing(changed, at, self.sizes).any()
                or any(_shape(card[names[i]]) != self.shapes[i] for i in changed)):
            return False
        self.pointers[self.owned] = at[self.owner] + self.offset
        self.at = at
        return True


def _sharing(which, at, sizes):
    """Which of the arrays ``which`` share bytes with any other of them all."""
    low = at[which, None]
    return np.count_nonzero((at < low + sizes[which, None]) & (low < at + sizes), axis=1) != 1


def _shape(array):
    return array.shape, array.strides, array.dtype

"""Interpolate independent parent snapshots ahead of a resident child.

The producer of an interval still builds it in order, from two complete
verified frames. Bound its outstanding work to one following snapshot and
keep a single live device forcing table. No device pointer depends on the
interval number.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import copy

import numpy as np


def _clone(source):
    """Give an independent reader its own scatter destinations and SINT tables."""
    other = copy(source)
    other.windows = [copy(w) for w in source.windows]
    for w in other.windows:
        w.tables = {}
    other.raw = dict(source.raw)
    other.moisture = dict(source.moisture)
    other.arrays = {}
    for name, array in source.arrays.items():
        for group in (other.raw, other.moisture):
            key = next((k for k, v in group.items() if np.shares_memory(array, v)), None)
            if key is not None:
                value = group[key]
                if not value.flags.c_contiguous or value.size != array.size:
                    return None
                group[key] = value.copy()
                other.arrays[name] = group[key].reshape(array.shape)
                break
        else:
            return None
    if source.forms_moist:                      # Formed from each record, so it lies in no record of its own.
        other.raw["THM"] = source.raw["THM"].copy()
    return other


class _Reader:
    def __init__(self, source, device):
        self.source = source
        self.device = device
        self.stream = None
        # In addition to the solver and its one interval packer, at most
        # two interpolation threads. Each scatter target has a sole owner.
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="strip")

    def read(self, index):
        if self.device is None:
            return self.source.sides(index)
        import cupy as cp
        with cp.cuda.Device(self.device):
            if self.stream is None:
                self.stream = cp.cuda.Stream(non_blocking=True)
            with self.stream:
                return self.source.sides(index)


class _Lookahead:
    def __init__(self, source, other, device, last):
        self.strip, self.options, self.identity = source.strip, source.options, source.identity
        self.source = source
        self.readers = (_Reader(source, device), _Reader(other, device))
        self.last = last
        self.pending = None

    def close(self):
        for lane in self.readers:
            lane.pool.shutdown(wait=True, cancel_futures=True)
        self.pending = None
        self.readers = ()

    def _submit(self, i):
        lane = self.readers[i % 2]
        return lane.pool.submit(lane.read, i)

    def sides(self, i):
        """Seeks drop the stale speculative result, never advancing the clock."""
        if not self.readers:
            return self.source.sides(i)
        try:
            return self._parallel(i)
        except Exception as exc:
            if not _memory_refused(exc):
                raise
            # Both lanes can scatter into their own scratch. Join before
            # re-reading the requested record into the original donor.
            self.close()
            _warn_reader()
        return self.source.sides(i)

    def _parallel(self, i):
        if self.pending is not None and self.pending[0] == i:
            work = self.pending[1]
        else:
            if self.pending is not None:
                self.pending[1].cancel()
            work = self._submit(i)
        self.pending = (i + 1, self._submit(i + 1)) if i < self.last else None
        return work.result()


def _memory_refused(exc):
    import sys
    from gpuwm.io.checkpoint_staging import allocation_refused
    return allocation_refused(exc, sys.modules.get("cupy"))


def _warn_reader():
    from gpuwm.io.checkpoint_staging import warn_fallback
    warn_fallback("Not enough memory for the extra parent-strip reader. "
                  "Reading one record at a time may slow boundary updates.")


def _start_readers(series, cfg):
    """On a short forcing cadence hide the next interpolation behind this one."""
    from gpuwm import parent_strip
    from gpuwm.core import arwen_plus
    owner = parent_strip._CLEANUP.get()
    if (owner is None or type(series) is not parent_strip._Intervals
            or not arwen_plus.on("ARWEN_PLUS_ACOUSTIC", cfg)
            or not arwen_plus.moist_coordinates(cfg)):
        return
    source = series.donors
    if (type(source) is not parent_strip._Donors or not source.anchored
            or source.options["backend"] != "cuda" or source.strip.interval > 4 * cfg.dt
            or source.options["source_mp_physics"] != cfg.mp_physics):
        return
    from math import ceil
    last = min(source.strip.count, ceil(cfg.run_seconds / source.strip.interval))
    if last < 3:
        return
    try:
        other = _clone(source)
    except MemoryError:
        _warn_reader()
        return
    if other is None:
        return
    import cupy as cp
    reader = _Lookahead(source, other, cp.cuda.Device().id, last)
    # Register first: strip_scope joins the interval worker before the
    # workers whose results it consumes, including a stop or exception.
    owner.callback(setattr, series, "donors", source)
    owner.callback(reader.close)
    series.donors = reader


_SIDES = ("west", "east", "south", "north")


def _pack(job, layout, host):
    """CPU only. Never access a GPU object from the packing task."""
    interval = job.result()
    if tuple(interval.fields) != tuple(layout):
        return None
    offset = 0
    for name, sides in layout.items():
        field = interval.fields[name]
        for side, expected in zip(_SIDES, sides):
            items = tuple(getattr(field, side).array_items())
            if len(items) != len(expected):
                return None
            for (key, array), (key0, shape) in zip(items, expected):
                if (key != key0 or array.shape != shape or array.dtype != np.float32
                        or array.flags.writeable):
                    return None
                np.copyto(host[offset:offset + array.size].reshape(shape), array)
                offset += array.size
    return interval if offset == host.size else None


def _layout(slot):
    """Check the device view order, including both optional rational terms."""
    layout = {}
    packed = slot.packed_forcing
    offset = packed.data.ptr
    for name, field in slot.intervals[0].fields.items():
        sides = []
        for side in _SIDES:
            term = getattr(field, side)
            items = []
            for key in ("value", "tendency", "quadratic", "denominator_rate"):
                owner = term if key in ("value", "tendency") else term.time_law
                if owner is None:
                    break
                arr = getattr(owner, key)
                if arr.data.ptr != offset or arr.dtype != np.float32 or not arr.flags.c_contiguous:
                    return None
                offset += arr.nbytes
                items.append((key, arr.shape))
            sides.append(items)
        layout[name] = sides
    return layout if offset == packed.data.ptr + packed.nbytes else None


def _prepare_upload(state, cfg):
    """Resident, streaming external strip only. Other owners keep demand loading."""
    from gpuwm.core import arwen_plus
    from gpuwm.parent_strip import _Intervals
    slot = getattr(state, "_lateral_boundary_device", None)
    if (slot is None or not slot.streaming_external or slot.packed_forcing is None
            or not arwen_plus.on("ARWEN_PLUS_ACOUSTIC", cfg)
            or not arwen_plus.moist_coordinates(cfg)
            or getattr(state, "_spectral_nudging_interval", None) is not None
            or getattr(state, "_host_setup_state", False)
            or getattr(state, "_dfi_boundary_start", None) is not None):
        return None
    series = state.lateral_boundaries.intervals
    if not isinstance(series, _Intervals) or series.pool is None or series.pending is None:
        return None
    import cupy as cp
    packed = slot.packed_forcing
    if (not isinstance(packed, cp.ndarray) or packed.dtype != np.float32
            or packed.ndim != 1 or not packed.flags.c_contiguous):
        return None
    layout = _layout(slot)
    if layout is None:
        return None
    from gpuwm.core.optional_pinned import try_pinned
    raw = try_pinned(cp, packed.nbytes, _UPLOAD_WARNING)
    if raw is None:
        return None
    return _Upload(series, slot, layout, np.frombuffer(raw, np.float32, count=packed.size))


_UPLOAD_WARNING = ("Could not reserve parent-strip upload memory. "
                   "Loading boundaries on demand may pause stepping.")


class _Upload:
    def __init__(self, series, slot, layout, host):
        self.series, self.slot = series, slot
        self.layout, self.host = layout, host
        self.future = self.job = self.sent = None
        self.schedule()

    def schedule(self):
        """After a step's launches; the buffer is filled again only when its last copy to the card has ended."""
        if self.host is None:
            return
        pending = self.series.pending
        if pending is not None and self.job is not pending[1]:
            self.index, self.job = pending
            if self.sent is not None:
                self.sent.synchronize()
                self.sent = None
            try:
                self.future = self.series.pool.submit(_pack, self.job, self.layout, self.host)
            except MemoryError:
                self._disable()

    def _disable(self):
        from gpuwm.io.checkpoint_staging import warn_fallback
        self.future = self.job = self.host = None
        warn_fallback(_UPLOAD_WARNING)

    def enter(self, state, elapsed):
        """Use a ready pack only at its start. A late pack never blocks the caller."""
        if (self.future is None or not self.future.done()
                or self.series.bounds[self.index][0] != float(elapsed)
                or state._lateral_boundary_device is not self.slot):
            return
        # Let the owning series promote and validate its candidate, start
        # the next bracket, and surface all normal validation errors.
        interval = state.lateral_boundaries.interval_at(elapsed)
        try:
            packed = self.future.result()
        except MemoryError:
            # The interval owner already promoted and validated the record.
            # Keep its normal on-demand upload and abandon this optional copy.
            self._disable()
            return
        from gpuwm.ingest.lateral_bc import holds_tables_of, note_tables_of
        if packed is not interval or holds_tables_of(self.slot, interval):
            return
        import cupy as cp
        self.slot.packed_forcing.set(self.host, stream=cp.cuda.get_current_stream())
        self.sent = cp.cuda.get_current_stream().record()
        note_tables_of(self.slot, interval)
        self.slot.external_reload_count += 1


def start(state, series, cfg):
    """Start strip preparation, with optional lookahead for resident children.

    The strip producer remains the sole owner of the clock and cache. A
    streamed domain uses its normal producer and tile-specific upload.
    """
    if state is not None:
        _start_readers(series, cfg)
    series.start_prefetch()
    return None if state is None else _prepare_upload(state, cfg)

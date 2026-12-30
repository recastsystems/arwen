"""The whole domain's edge data once on the card, for the windows of a domain in tiles."""
from __future__ import annotations

SIDES = ("west", "east", "south", "north")


def _named(interval, sides=SIDES):
    """``((field, side, item), array)`` of every table on the given sides."""
    for name, field in interval.fields.items():
        for side in sides:
            for item, array in getattr(field, side).array_items():
                yield (name, side, item), array


class DomainEdges:
    """One interval of the domain's own tables, as the windows are served them: every hydrometeor ring held.

    A window's visit copies its part into the buffer's usual slot, so each kernel reads the addresses and the words it
    read when the part came from the computer's memory. A new interval is loaded once, by the first window that asks,
    and a new piece of a moved ring rewrites the ring's tables alone. Two buffers work on two streams: a load waits for
    the copies the other stream still makes, and a copy for the load.
    """

    def __init__(self, cp, interval):
        from gpuwm.ingest.lateral_bc import device_interval_on

        self.cp = cp
        self.packed = cp.empty(sum(array.size for _, array in _named(interval)), dtype=cp.float32)
        self.device = device_interval_on(self.packed, interval)
        self.arrays = dict(_named(self.device))
        self.source = self.signature = self.writer = None
        self.ring = frozenset()
        self.written = cp.cuda.Event(disable_timing=True)
        self.read = {}
        self.parts = {}

    def _load(self, source, signature, ring, stream):
        from gpuwm.ingest.lateral_bc import _upload_field_sides

        for ptr, event in self.read.items():
            if ptr != stream.ptr:
                stream.wait_event(event)
        ring = {key: table for key, table in ring.items() if key in self.arrays}
        # A load that fails leaves nothing a later window could take for its own.
        fresh, self.source = self.source is not source or not self.ring <= ring.keys(), None
        if fresh:
            _upload_field_sides(self.cp, self.device, source)
        for key, table in ring.items():
            if table.shape != self.arrays[key].shape:
                raise RuntimeError(f"held hydrometeor ring table {key[0]}/{key[1]} is {table.shape}, "
                                   f"the served one {self.arrays[key].shape}")
            self.arrays[key][...] = self.cp.asarray(table)
        self.written.record(stream)
        self.source, self.signature, self.ring, self.writer = source, signature, frozenset(ring), stream.ptr

    def _part(self, owned, target):
        """The rectangles of one window, prepared at its first visit."""
        from tilestream import gather

        key = tuple(sorted((side, tuple((s.start, s.stop) for s in index)) for side, index in owned.items()))
        part = self.parts.get(key)
        if part is None:
            copies, places = [], {}
            for name, view in target.items():
                whole = self.arrays[name]
                # The window's place on the mass grid; a staggered table is one longer from the same start.
                start = [s.indices(n)[0] for s, n in zip(owned[name[1]], whole.shape)]
                if start[0] or view.ndim != 3 or any(s + n > full for s, n, full in zip(start, view.shape, whole.shape)):
                    raise RuntimeError(f"streaming lateral interval layout changed for {name[0]}/{name[1]}")
                nz, ny, nx = view.shape
                copies.append(gather._FieldCopy(
                    name, "field", 4, self.cp.cuda.runtime.memcpyDeviceToDevice, whole.shape, view.shape,
                    start[1], start[2], 0, 0, ny, nx, nz))
                places[name] = tuple(slice(s, s + n) for s, n in zip(start, view.shape))
            part = self.parts[key] = copies, gather._DeviceWindows.build(copies), places
        return part

    def serve(self, live, window, signature, ring, stream):
        """Copy ``window``'s part into ``live``, the buffer's slot; ``ring``: the held tables of the whole edge."""
        source, owned = window.ring_window
        if self.source is not source or self.signature != signature:
            self._load(source, signature, ring, stream)
        elif self.writer != stream.ptr:
            stream.wait_event(self.written)
        target = dict(_named(live, [side for side in SIDES if side not in live.zero_seams]))
        if not target:
            return
        copies, batch, places = self._part(owned, target)
        for copy in copies if batch is None else batch.issue(self.arrays, target, stream):
            target[copy.name][...] = self.arrays[copy.name][places[copy.name]]
        event = self.read.get(stream.ptr)
        if event is None:
            event = self.read[stream.ptr] = self.cp.cuda.Event(disable_timing=True)
        event.record(stream)


def forget(bank):
    """Let every entry of ``bank`` load its edge data again: a restored forecast stands in another interval."""
    for entry in bank:
        if isinstance(entry, DomainEdges):
            entry.source = entry.signature = None
        else:
            entry[1:3] = [None, None]       # one window's own row: its words, source, signature and stream

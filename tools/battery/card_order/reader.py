"""Read a record (recorder.cpp, hook.py): which card memory one stream uses with no order behind another stream's use.

Every stream has a clock.  An event carries the clock of the stream that recorded it, a wait takes it over, and so does
the host when it synchronizes: what is launched later is behind it.  Two uses of one block are ordered when the later
one's clock holds the earlier one's tick.  Calls made while a stream records a graph run when the graph is launched, on
the stream that launches it.  Copies are judged by their rectangles, other kernels by whole blocks.  Constant memory a
program asked its module for is a block of its own, read by every launch of that module.

What this cannot see: module memory that a kernel fills, and what a kernel writes; both uses of one block count where
the program may have parted it.  An order that rests on CuPy asking its own transfer events depends
on how fast the card was, and is left out.

A finding is one of
  A  used before its fill was through: filled by a copy, or first used by a kernel, on another stream
  B  read although its only fill lies in a graph that has not run
  C  given on by the pool while another stream may use it
  D  a graph uses a block that was given on
  E  used after it was given back
  F  written over by a copy while another stream may use it
  G  copied out while a kernel of another stream may still write it
  H  used by kernels of two streams, never filled by a copy (work space, or a table made by a kernel)

A store is an array that a module keeps for the whole card.  Where one stream fills it and another reads it, the order
between the two is one of ``event``, ``stop after the fill``, ``other host stop`` and ``none``.  A stop of the host that
is there for another purpose is no order to rest on: it goes when that purpose does.
"""
from __future__ import annotations

import bisect
import collections
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

#: In the order of recorder.cpp's enum.
KINDS = ("", "LAUNCH", "H2D", "H2DSYNC", "COPY", "SET", "RECORD", "WAIT", "EVSYNC", "STSYNC", "CTXSYNC", "EVQUERY",
         "STQUERY", "D2H", "D2HSYNC", "COPY3D", "BEGINCAP", "ENDCAP", "GRAPH", "INST", "BATCH", "STREAM", "SETSYNC",
         "COPYSYNC", "CUALLOC", "CUFREE", "EVNEW", "EXDESTROY", "BATCHOP", "GLOBAL", "UNLOAD")
FILLS = ("H2D", "H2DSYNC", "COPY", "COPYSYNC", "SET", "SETSYNC", "COPY3D", "BATCHOP")
SOURCES = ("COPY", "COPYSYNC", "COPY3D", "BATCHOP")
WORK = (*FILLS, "LAUNCH", "D2H", "D2HSYNC", "GRAPH")
#: Calls without a stream of their own run on the default stream; of these only copies to and from the host hold the
#: host.  A copy from card to card and a fill do not, whatever their names say.
HOLD_THE_HOST = ("H2DSYNC", "D2HSYNC")
EVENT, AFTER_FILL, OTHER_STOP, NONE = ORDERS = ("event", "stop after the fill", "other host stop", "none")
FINDINGS = {row[2]: row[5:] for row in __doc__.splitlines() if row[:2] == "  " and row[3:5] == "  "}
#: Driver calls that may touch card memory, and those of them the recorder writes down.
_TOUCHING = re.compile(r"cu(Launch|Memcpy|Memset|GraphLaunch|MemFree|MemAlloc|ModuleGetGlobal|StreamBatchMemOp"
                       r"|StreamWrite)")
_RECORDED = re.compile(r"cu(LaunchKernel(Ex)?|Memcpy((HtoD|DtoD|DtoH)(Async)?_v2|Async|3DAsync_v2|3DBatchAsync_v2)"
                       r"|MemsetD8(Async|_v2)|GraphLaunch|MemFree_v2|MemAlloc_v2|ModuleGetGlobal_v2"
                       r"|Mem(AllocHost|FreeHost).*)(_ptsz|_ptds)?")
NO_TIMING = 2                                      # an event without timing is one the program made to be asked


class Clock:
    """What a stream, an event or the host is behind, ``{stream: tick}``: by any order, by events alone, on purpose."""
    __slots__ = ("known", "event", "meant")

    def __init__(self, other=None):
        self.known, self.event, self.meant = ({}, {}, {}) if other is None else (
            dict(other.known), dict(other.event), dict(other.meant))

    def join(self, other, *parts):
        for part in parts or self.__slots__:
            mine = getattr(self, part)
            for stream, tick in getattr(other, part).items():
                if mine.get(stream, 0) < tick:
                    mine[stream] = tick

    def tick(self, stream):
        now = self.known.get(stream, 0) + 1
        self.known[stream] = self.event[stream] = self.meant[stream] = now
        return now


@dataclass(eq=False, slots=True)
class Use:
    tick: int
    what: str
    place: int
    first_kernel: bool = False


@dataclass(eq=False, slots=True)
class Block:
    address: int
    size: int
    stream: object
    place: int
    stack: int
    uses: dict = field(default_factory=dict)       # (stream, how, rectangle): Use
    before: dict = field(default_factory=dict)     # stream: Use of what lay here earlier
    points_to: tuple = ()
    alive: bool = True
    given_back: tuple | None = None
    graph_fill: tuple | None = None
    filled: bool = False
    first: tuple | None = None                     # (stream, Use)
    stopped: bool = False                          # its stream was synchronized directly after its fill
    elsewhere: dict = field(default_factory=dict)  # stream: [Use, order, unordered uses]
    stores: set = field(default_factory=set)
    constant: bool = False                         # memory of a module: without a copy, the image brought its words


@dataclass
class Finding:
    kind: str
    block: Block
    stack: list
    stores: list
    first: tuple                                   # (what, stream, place)
    second: tuple
    places: set
    times: int = 1

    def key(self):
        """What an exception names: kind, the lines that made the block, and the second use."""
        return f"{self.kind} {function_of(self.stack[0] if self.stack else '?')} {self.second[0]}"


@dataclass
class Store:
    name: str
    arrays: int
    bytes: int
    filled_by: str
    filled_at: int | None
    filled_on: str
    read_by: str
    read_at: int | None
    read_on: str
    order: str | None                              # None: never read on another stream
    made_at: str


@dataclass
class Result:
    findings: list
    stores: list
    counts: dict
    skipped: list
    unseen: list                                   # driver calls that touch card memory and are not in the record


def function_of(row):
    """``path:line:function`` without the line, which moves."""
    path, _, function = row.rsplit(":", 2) if row.count(":") >= 2 else (row, "", "")
    return f"{path}:{function}".rstrip(":")


def where(place):
    return f"step {place >> 32} window call {place & 0xffffffff}" if place >> 32 else "before the steps"


def _box(block, rectangle):
    start, width, height, depth, pitch, rows = rectangle
    offset, slab = start - block.address, pitch * max(rows, 1)
    layer, offset = divmod(offset, slab) if rows else (0, offset)
    row, column = divmod(offset, pitch)
    return (column, column + width), (row, row + height), (layer, layer + depth)


def meet(block, one, other):
    """Whether two rectangles ``(address, width, height, depth, pitch, rows)`` of a block may share a word."""
    if one is None or other is None:
        return True

    def hull(r):
        return r[0], r[0] + (r[3] - 1) * r[4] * r[5] + (r[2] - 1) * r[4] + r[1]
    a, b = hull(one), hull(other)
    if a[1] <= b[0] or b[1] <= a[0]:
        return False
    same = (one[4] == other[4] and one[4] and (one[5] == other[5] or one[3] == other[3] == 1)
            and one[1] <= one[4] and other[1] <= other[4])
    if not same:
        return True
    return all(p[0] < q[1] and q[0] < p[1] for p, q in zip(_box(block, one), _box(block, other)))


class Reader:
    def __init__(self, folder):
        folder = Path(folder)
        self.words = np.fromfile(folder / "calls", "<u8")
        side = json.loads((folder / "blocks.json").read_text(encoding="utf-8"))
        self.stacks, self.skipped = side["stacks"], side["skipped"]
        self.pool = collections.deque(side["blocks"])
        self.held = collections.deque(sorted(side["held"], key=lambda row: row[2]))
        self.names, self.modules, self.symbols, self.unseen = {}, {}, {}, []
        for line in (folder / "calls.names").read_text(encoding="utf-8").splitlines():
            row = line.split()
            if row[0] == "@":
                self.symbols[int(row[1])] = row[2]
            elif row[0] == "#":
                if _TOUCHING.match(row[1]) and not _RECORDED.fullmatch(row[1]):
                    self.unseen.append(f"{row[1]} {row[2]} times")
            else:
                self.names[int(row[0])], self.modules[int(row[0])] = row[1], int(row[2])
        self.live, self.starts, self.exact, self.chunks = {}, [], {}, {}
        self.constants = collections.defaultdict(list)
        self.clocks, self.events, self.asked = collections.defaultdict(Clock), {}, set()
        self.host = Clock()
        self.streams, self.made, self.blocking = {}, collections.Counter(), {0: True}
        self.recording, self.graphs, self.launched = {}, {}, {}
        self.just_filled = collections.defaultdict(list)
        self.counts, self.findings, self.meets, self.labels = collections.Counter(), {}, {}, {}

    # ---- blocks --------------------------------------------------------------------------------------------------
    def _overlapping(self, start, end):
        row, rows = max(bisect.bisect_right(self.starts, start) - 1, 0), []
        while row < len(self.starts) and self.starts[row] < end:
            block = self.live[self.starts[row]]
            if block.address + block.size > start:
                rows.append(row)
            row += 1
        return rows

    def _drop(self, row):
        block = self.live.pop(self.starts[row])
        del self.starts[row]
        block.alive = False
        return block

    def _new(self, address, size, stream, place, stack):
        block = Block(address, max(size, 1), stream, place, stack)
        for row in reversed(self._overlapping(address, address + block.size)):
            old = self._drop(row)
            for stream_of, use in [*old.before.items(), *((key[0], use) for key, use in old.uses.items())]:
                last = block.before.get(stream_of)
                if last is None or use.tick > last.tick:
                    block.before[stream_of] = use
        self.live[address] = block
        bisect.insort(self.starts, address)
        return block

    def find(self, address):
        block = self.exact.get(address)
        if block is not None and block.alive:
            return block
        row = bisect.bisect_right(self.starts, address) - 1
        if row >= 0:
            block = self.live[self.starts[row]]
            if address < block.address + block.size:
                self.exact[address] = block
                return block
        return None

    def _pool_until(self, sequence):
        while self.pool and self.pool[0][0] < sequence:
            _, address, size, stream, step, call, stack = self.pool.popleft()
            place = (step << 32) | call
            if size:
                self._new(address, size, self._stream(stream), place, stack)
            elif address in self.live:
                self.live[address].given_back = (self._stream(stream), place, stack)
        while self.held and self.held[0][2] < sequence:
            self._name(self.held.popleft())

    def _name(self, row):
        """A store held this address then: the name goes to the block that lies there now."""
        block = self.find(row[0])
        if block is not None:
            block.stores.add(row[1])

    def _stream(self, handle):
        return self.streams.setdefault(handle, handle)

    def label(self, stream):
        if stream == 0:
            return "default stream"
        return self.labels.setdefault(stream, f"stream {len(self.labels) + 1}")

    # ---- what a call touches ---------------------------------------------------------------------------------------
    def touched(self, kind, a, b, c, words):
        """``[(block, what, how, rectangle)]``; how: ``kernel``, ``write`` or ``read`` (by a copy)."""
        if kind == "LAUNCH":
            return self._touched_by_kernel(a, c, words)
        rows = []
        box = len(words) == 7 and kind in ("COPY3D", "BATCHOP")
        plain = kind not in ("COPY3D", "BATCHOP")
        if kind in FILLS and a:
            block = self.find(a)
            if block is not None:
                rows.append((block, kind, "write", (a, *words[:5]) if box else (a, b, 1, 1, b, 1) if plain else None))
        if kind in SOURCES and c:
            block = self.find(c)
            if block is not None:
                shape = (c, *words[:3], *words[5:7]) if box else (c, b, 1, 1, b, 1) if plain else None
                rows.append((block, kind + " source", "read", shape))
        if kind.startswith("D2H"):
            block = self.find(a)
            if block is not None:
                rows.append((block, kind, "read", (a, b, 1, 1, b, 1)))
        return rows

    def _touched_by_kernel(self, function, tail, words):
        what, rows, done = self.names.get(function, "?"), [], set()
        if tail == 7:                              # address pairs, then count, width, height, pitches and rows in words
            count, width, height, source_pitch, source_rows, pitch, height_rows = words[-7:]
            depth = max(count // max(width * height, 1), 1)
            for source, target in zip(words[:-7:2], words[1:-7:2]):
                for address, how, wide, high in ((source, "read", source_pitch, source_rows),
                                                 (target, "write", pitch, height_rows)):
                    block = self.find(address)
                    if block is not None:
                        rows.append((block, what, how, (address, 4 * width, height, depth, 4 * wide, high)))
            return rows

        def add(block, name):
            if block is not None and block.alive and id(block) not in done:
                done.add(id(block))
                rows.append((block, name, "kernel", None))
        for word in words:
            if not word & 0xffffffff:              # a 32-bit number and a 32-bit nought side by side
                continue
            block = self.find(word)
            add(block, what)
            for address in block.points_to if block is not None else ():
                add(self.find(address), what + " (by address table)")
        for block in self.constants.get(self.modules.get(function), ()):
            add(block, what + " (constants of its module)")
        return rows

    def _note_addresses(self, kind, a, words):
        """A small upload whose words are addresses of blocks is a table of them."""
        if kind.startswith("H2D"):
            block = self.find(a)
            if block is not None:
                block.points_to = tuple(w for w in words if w >> 32 and self.find(w) is not None)

    # ---- uses ------------------------------------------------------------------------------------------------------
    def _report(self, kind, block, first, second, place):
        key = (kind, block.stack, block.size, second[0], first[0])
        found = self.findings.get(key)
        if found is None:
            self.findings[key] = [block, first, (*second, place), {place}, 1]
        else:
            found[3].add(place)
            found[4] += 1

    def _meet(self, block, one, other):
        key = (block.address, one, other)
        if key not in self.meets:
            self.meets[key] = meet(block, one, other)
        return self.meets[key]

    def _order(self, block, stream, clock):
        maker, use = block.first
        if clock.event.get(maker, 0) >= use.tick:
            return EVENT
        if block.stopped or clock.meant.get(maker, 0) >= use.tick:
            return AFTER_FILL
        return OTHER_STOP if clock.known.get(maker, 0) >= use.tick else NONE

    def use(self, block, clock, stream, tick, what, place, how, rectangle):
        if block.constant and not block.filled and how == "kernel":
            return
        now = Use(tick, what, place)
        if block.first is None:
            block.first = (stream, now)
        elif stream != block.first[0]:
            seen = block.elsewhere.setdefault(stream, [now, self._order(block, stream, clock), 0])
            seen[2] += clock.known.get(block.first[0], 0) < block.first[1].tick
        if block.given_back is not None:
            self._report("E", block, ("given back", block.given_back[0], block.given_back[1]), (what, stream), place)
        if not block.uses:
            now.first_kernel = how == "kernel"
            if block.graph_fill is not None and how != "write":
                self._report("B", block, block.graph_fill, (what, stream), place)
            for other, use in block.before.items():
                if other != stream and clock.known.get(other, 0) < use.tick:
                    self._report("C", block, (use.what, other, use.place), (what, stream), place)
        for (other, earlier, shape), use in block.uses.items():
            if other == stream or clock.known.get(other, 0) >= use.tick:
                continue
            kind = ("A" if earlier == "write" or use.first_kernel else
                    "F" if how == "write" else
                    "G" if how == "read" and earlier == "kernel" and not block.filled else
                    "H" if how == earlier == "kernel" and not block.filled else None)
            if kind and self._meet(block, shape, rectangle):
                self._report(kind, block, (use.what, other, use.place), (what, stream), place)
        block.filled |= how == "write"
        block.uses[(stream, how, rectangle)] = now

    def _launch_graph(self, graph, clock, stream, tick, place):
        rows, own = self.launched.get(graph, ()), set()

        def every(rows):
            for part in rows:
                for row in part:
                    if row[0] == "graph":
                        yield from every(self.launched.get(row[1], ()))
                    else:
                        yield row
        rows = list(every(rows))
        own = {id(row[0]) for row in rows}
        for block, what, how, rectangle in rows:
            if block.alive:
                if block.given_back is None:       # given back but not given on: the graph's own pool keeps it
                    self.use(block, clock, stream, tick, "graph: " + what, place, how, rectangle)
            elif id(self.find(block.address)) not in own:
                # A temporary may follow another at its address inside one recording: that order is the graph's own.
                self._report("D", block, ("given on", block.stream, block.place), ("graph: " + what, stream), place)

    # ---- the record ------------------------------------------------------------------------------------------------
    def read(self):
        words, at, size = self.words, 0, len(self.words)
        while at + 7 <= size:
            head, sequence, place, handle, a, b, c = words[at:at + 7].tolist()
            count, kind = head & 0xffffffff, KINDS[head >> 32]
            tail = words[at + 7:at + 7 + count].tolist() if count else []
            at += 7 + count
            self._pool_until(sequence)
            self.counts[kind] += 1
            self._row(kind, handle, self._stream(handle), place, a, b, c, tail)
        while self.held:
            self._name(self.held.popleft())
        return self._result()

    def _row(self, kind, handle, stream, place, a, b, c, words):
        if stream in self.recording and kind not in ("ENDCAP", "BEGINCAP"):
            if kind in WORK:
                self._recorded(kind, stream, place, a, b, c, words)
        elif kind in WORK:
            self._work(kind, stream, place, a, b, c, words)
        elif kind == "STREAM":
            self.made[handle] += 1
            stream = self.streams[handle] = (handle, self.made[handle])
            self.blocking[stream] = not a & 1
        elif kind == "BEGINCAP":
            self.recording[stream] = []
        elif kind == "ENDCAP":
            self.graphs[a] = self.recording.pop(stream, [])
        elif kind == "INST":
            self.launched[a] = self.graphs.get(b, [])
        elif kind == "EXDESTROY":
            self.launched.pop(a, None)
        elif kind == "EVNEW":
            self.events.pop(a, None)
            (self.asked.add if b & NO_TIMING else self.asked.discard)(a)
        elif kind == "RECORD":
            self.clocks[stream].join(self.host)
            self.events[a] = Clock(self.clocks[stream])
        elif kind == "WAIT":
            self.clocks[stream].join(self.host)
            if a in self.events:
                self.clocks[stream].join(self.events[a])
        elif kind == "EVSYNC":
            if a in self.events:
                self.host.join(self.events[a], "known")
        elif kind == "EVQUERY":
            if a in self.asked and a in self.events:
                self.host.join(self.events[a])
        elif kind in ("STSYNC", "STQUERY"):
            self.host.join(self.clocks[stream], "known")
            if kind == "STSYNC":
                for block in self.just_filled.pop(stream, ()):
                    block.stopped = True
        elif kind == "CTXSYNC":
            for clock in list(self.clocks.values()):
                self.host.join(clock, "known", "meant")
        elif kind == "CUALLOC":
            self.chunks[a] = b
        elif kind == "CUFREE":                     # the driver waits for the card before it takes memory back
            for row in reversed(self._overlapping(a, a + self.chunks.pop(a, 1))):
                self._drop(row)
        elif kind == "GLOBAL":
            if a not in self.live or self.live[a].size != max(b, 1):
                name = self.symbols.get(a, "?")
                self.stacks.append([f"constant memory {name}"])
                block = self._new(a, b, 0, place, len(self.stacks) - 1)
                block.stores.add(f"constant memory {name}")
                block.constant = True
                self.constants[c].append(block)
        elif kind == "UNLOAD":
            for block in self.constants.pop(a, ()):
                if self.live.get(block.address) is block:
                    self._drop(bisect.bisect_left(self.starts, block.address))

    def _recorded(self, kind, stream, place, a, b, c, words):
        rows = [("graph", a)] if kind == "GRAPH" else self.touched(kind, a, b, c, words)
        self._note_addresses(kind, a, words)
        for row in rows:
            if row[0] != "graph" and not row[0].uses and row[0].graph_fill is None:
                row[0].graph_fill = ("recorded " + row[1], stream, place)
        self.recording[stream].append(rows)

    def _work(self, kind, stream, place, a, b, c, words):
        clock = self.clocks[stream]
        clock.join(self.host)
        if stream == 0:                            # the default stream waits for every stream made blocking
            for other in list(self.clocks):
                if self.blocking.get(other):
                    clock.join(self.clocks[other], "known")
        elif self.blocking.get(stream):
            clock.join(self.clocks[0], "known")
        tick = clock.tick(stream)
        if kind == "GRAPH":
            self._launch_graph(a, clock, stream, tick, place)
            self.just_filled.pop(stream, None)
            return
        rows = self.touched(kind, a, b, c, words)
        for block, what, how, rectangle in rows:
            self.use(block, clock, stream, tick, what, place, how, rectangle)
        self._note_addresses(kind, a, words)
        if kind in ("H2D", "SET", "COPY"):
            self.just_filled[stream].extend(block for block, _, how, _ in rows if how == "write")
        else:
            self.just_filled.pop(stream, None)
        if kind in HOLD_THE_HOST:
            self.host.join(clock, *(("known", "meant") if kind == "H2DSYNC" else ("known",)))

    # ---- the answer ------------------------------------------------------------------------------------------------
    def _result(self):
        findings = [Finding(kind=key[0], block=block, stack=self.stacks[block.stack], stores=sorted(block.stores),
                            first=(first[0], self.label(first[1]), first[2]),
                            second=(second[0], self.label(second[1]), second[2]), places=places, times=times)
                    for key, (block, first, second, places, times) in self.findings.items()]
        findings.sort(key=lambda found: (found.kind, not found.stores, found.block.size))
        kept = collections.defaultdict(list)
        for block in self.live.values():
            for name in block.stores:
                kept[name].append(block)
        return Result(findings, [self._store(name, blocks) for name, blocks in sorted(kept.items())], dict(self.counts),
                      self.skipped, self.unseen)

    def _store(self, name, blocks):
        def worst(block):
            return max((ORDERS.index(row[1]) for row in block.elsewhere.values()), default=-1)
        block = max(blocks, key=worst)
        order = worst(block)
        stream, use = block.first or (None, None)
        read_on, read = next(((s, row[0]) for s, row in block.elsewhere.items() if ORDERS.index(row[1]) == order),
                             (None, None))
        stack = self.stacks[block.stack]
        return Store(name=name, arrays=len(blocks), bytes=sum(b.size for b in blocks),
                     filled_by=use.what if use else "", filled_at=use.place if use else None,
                     filled_on=self.label(stream) if use else "", read_by=read.what if read else "",
                     read_at=read.place if read else None, read_on=self.label(read_on) if read else "",
                     order=ORDERS[order] if order >= 0 else None, made_at=stack[0] if stack else "?")


def read(folder):
    return Reader(folder).read()

"""SoilGrids windows cut by ISRIC's own window service (WCS), four layers at a time.

THE BREAKAGE (28 Dec 2026): the file server gives whole rows of whole tiles,
47 MB for a domain of 207 x 270 km, and took 158 and 270 s for them as the
line had it.  The service cuts the window itself: 16 MB in 15 requests, 97 and
117 s, the same values.

It also answered HTTP 400 to every request on 29 and 30 Nov 2026.  So it is
asked only while it answers.  The first request of a run goes out alone; when
it is answered as it should be, four go at once.  The first thing that goes
wrong ends the service for the run: a refusal, an answer that is not the window
asked for, no connection within :data:`OPEN_WITHIN_S`, an answer that stands
still.  One line says so, no layer asks again, and the next source gives what
is still missing.  What a run learned is kept in its memory alone; the next run
asks anew.

An answer is checked (type, length, size and place of the grid, decoding, some
soil in it) and then written by the step that writes the file server's windows,
so the same pixels are the same file, whichever source gave them.
"""

from __future__ import annotations

import collections
import http.client
import os
import ssl
import struct
import sys
import threading
import urllib.error
import urllib.parse
from pathlib import Path

from . import highres_fetch as hf
from . import kept_connections

LAYERS_AT_ONCE = 4
#: The seconds a connection may take to open, name and TLS included.
OPEN_WITHIN_S = 8.0
#: The seconds an answer may stand still.
ANSWER_WITHIN_S = 60.0


class _NotServed(RuntimeError):
    """What the service did in place of giving the window."""


class _Run:
    """What one run knows of the service."""

    def __init__(self):
        self.changed = threading.Condition()
        self.answered = False
        self.refused: str | None = None
        self.busy = 0
        #: The sockets answers are coming over now.
        self.lines: set = set()


_RUNS: dict[tuple, _Run] = {}
_RUNS_LOCK = threading.Lock()


def _run_of(source) -> _Run:
    with _RUNS_LOCK:
        return _RUNS.setdefault((os.getpid(), urllib.parse.urlsplit(source.url).netloc), _Run())


def forget() -> None:
    """A new run begins in this process (:mod:`gpuwm.leg_server`)."""
    with _RUNS_LOCK:
        _RUNS.clear()


def refused_this_run(source) -> bool:
    return _run_of(source).refused is not None


def open_window(url: str, on_open):
    return kept_connections.open_range(url, 0, None, connect_timeout=OPEN_WITHIN_S,
                                       timeout=ANSWER_WITHIN_S, on_open=on_open)


def _grid_fault(path: Path, window_m) -> str | None:
    """What is wrong with the GeoTIFF's own statement of its grid."""
    x0, x1, y0, y1 = window_m
    pixel = hf.SOILGRIDS_PIXEL_M
    expected = (round((x1 - x0) / pixel), round((y1 - y0) / pixel))
    data = path.read_bytes()
    order = {b"II*\0": "<", b"MM\0*": ">"}.get(data[:4])
    if order is None:
        return "it sent something that is not a GeoTIFF"
    try:
        at, = struct.unpack_from(order + "I", data, 4)
        count, = struct.unpack_from(order + "H", data, at)
        tags = {}
        for n in range(count):
            tag, kind, many = struct.unpack_from(order + "HHI", data, at + 2 + 12 * n)
            form = {3: "H", 4: "I", 12: "d"}.get(kind)
            if tag in (256, 257, 258, 339, 33550, 33922) and form:
                place = at + 10 + 12 * n
                if many * struct.calcsize(form) > 4:
                    place, = struct.unpack_from(order + "I", data, place)
                tags[tag] = struct.unpack_from(f"{order}{many}{form}", data, place)
        size, step, tie = (tags[256][0], tags[257][0]), tags[33550], tags[33922]
        kind = (tags[258], tags.get(339, (1,)))
    except (struct.error, KeyError, IndexError):
        return "it sent a GeoTIFF without its grid"
    if size != expected:
        return f"it sent {size[0]} x {size[1]} pixels for {expected[0]} x {expected[1]}"
    west, north = tie[3] - tie[0] * step[0], tie[4] + tie[1] * step[1]
    if (max(abs(west - x0), abs(north - y1)) > 1.0
            or max(abs(step[0] - pixel), abs(step[1] - pixel)) > 1e-3):
        return "it sent the pixels of another place"
    if kind != ((16,), (2,)):
        return "it sent another kind of number"
    return None


class WindowService:
    """The layers one set of soil windows asks the service for."""

    def __init__(self, source, window_m, path_of, *, opener, windows, instead: str | None):
        self.source, self.window_m, self.path_of = source, tuple(window_m), path_of
        self.windows, self.instead = windows, instead
        self.host = urllib.parse.urlsplit(source.url).netloc
        #: An opener handed in is its own small world, remembered for this call.
        real = getattr(opener, "window", None)
        self.opener = real or (lambda url, on_open: (on_open(None), opener(url, 0))[1])
        self.run = _run_of(source) if real is not None else _Run()
        self.bridge = hf._static_rust("SoilGrids window service")
        self._line: collections.deque = collections.deque()
        self._ended: dict[tuple, threading.Event] = {}
        self._have: dict = {}
        #: Layers whose answer passed and is being written.
        self._passed: set = set()
        self._absent: tuple | None = None
        self._local: BaseException | None = None

    def want(self, layers) -> None:
        """Put ``layers`` in line, those that are not in it yet."""
        new = [layer for layer in layers if layer not in self._ended]
        for layer in new:
            self._ended[layer] = threading.Event()
        with self.run.changed:
            self._line.extend(new)
        for _ in range(min(LAYERS_AT_ONCE, len(new))):
            threading.Thread(target=self._work, daemon=True, name="soil-window").start()

    def finished(self, layer):
        """``layer``'s window once it is here; None when this service was not
        asked for it or did not give it."""
        ended = self._ended.get(layer)
        if ended is None:
            return None
        ended.wait()
        if self._local is not None and layer not in self._have:
            raise self._local
        return self._have.get(layer)

    def gives(self, layer) -> bool:
        """Whether ``layer`` is here or passed already: nobody else is asked."""
        with self.run.changed:
            return layer in self._have or layer in self._passed

    def take(self, layer):
        self.want([layer])
        item = self.finished(layer)
        if item is not None:
            return item
        if layer == self._absent:
            raise hf.SourceAbsent(self.run.refused)
        raise hf.HighresFetchRefusal(f"{self.run.refused} (it is asked once in a run)")

    def close(self) -> None:
        with self.run.changed:
            self._line.clear()
            self.run.changed.notify_all()

    # -- the threads -------------------------------------------------------

    def _work(self) -> None:
        run = self.run
        while True:
            with run.changed:
                while run.refused is None and self._line and (
                        run.busy >= LAYERS_AT_ONCE or (run.busy and not run.answered)):
                    run.changed.wait()
                if run.refused is not None or not self._line:
                    break
                layer = self._line.popleft()
                run.busy += 1
            try:
                self._have[layer] = self._fetch(layer)
            except BaseException as error:  # noqa: BLE001 - told by take()
                self._failed(layer, error)
            finally:
                with run.changed:
                    run.busy -= 1
                    run.changed.notify_all()
                self._ended[layer].set()
        if run.refused is not None:
            self._release()

    def _release(self) -> None:
        with self.run.changed:
            waiting = [ended for layer, ended in self._ended.items() if layer not in self._passed]
        for ended in waiting:
            ended.set()

    def _failed(self, layer, error: BaseException) -> None:
        if isinstance(error, (_NotServed, hf.SourceAbsent)):
            self._refuse(layer, str(error), absent=isinstance(error, hf.SourceAbsent))
        elif isinstance(error, (*hf._NETWORK_FAULTS, ssl.SSLError)):
            self._refuse(layer, hf._network_reason(error))
        else:               # this computer's own: a full disk, a cache that takes no files
            self._local = error
            self.close()
            self._release()

    def _refuse(self, layer, why: str, *, absent: bool = False) -> None:
        run = self.run
        with run.changed:
            first = run.refused is None
            if first:
                run.refused = why
                if absent:
                    self._absent = layer
            still_open = list(run.lines)
            run.changed.notify_all()
        if first:
            for line in still_open:     # wakes whoever still waits for a byte
                kept_connections.cut(line)
            if self.instead:
                print(f"[static.highres] soil: {self.host} does not give the soil now ({why}); "
                      f"{self.instead} is used for the rest of this run", file=sys.stderr, flush=True)
        self._release()

    def _fetch(self, layer):
        path = self.path_of(layer)
        component, depth = layer
        x0, x1, y0, y1 = self.window_m
        url = self.source.url.format(component=component, depth=depth, x0=x0, x1=x1, y0=y0, y1=y1)
        with hf._derivation_writer(path) as partial:
            cached = hf._cache_hit(path, "")
            if cached is not None:      # another preparation loaded it meanwhile
                return cached
            answer = partial.with_name(partial.name + ".answer")
            try:
                self._receive(layer, url, answer)
                fault = _grid_fault(answer, self.window_m)
                if fault is not None:
                    raise _NotServed(fault)
                if self.bridge is None:
                    os.replace(answer, partial)
                else:
                    try:
                        audit = hf._paint_from_window(self.bridge, answer, self.window_m, self.window_m, partial)
                    except (RuntimeError, ValueError) as error:
                        raise _NotServed("it sent a GeoTIFF that cannot be read") from error
                    if audit["nodata_pixels"] >= audit["output_shape"][0] * audit["output_shape"][1]:
                        # Open water, or a service that lost its data: the
                        # next source knows which.
                        raise _NotServed("it sent a window with no soil in it")
                with self.run.changed:
                    if self.run.refused is not None:
                        raise _NotServed(self.run.refused)
                    self._passed.add(layer)
                return hf._publish_partial(partial, path, url=url)
            finally:
                answer.unlink(missing_ok=True)

    def _receive(self, layer, url: str, path: Path) -> None:
        run, mine = self.run, []

        def opened(line) -> None:
            watch.cancel()
            if line is not None:
                with run.changed:
                    mine.append(line)
                    run.lines.add(line)
                    late = run.refused is not None
                if late:        # nothing more is sent to it
                    kept_connections.cut(line)

        watch = threading.Timer(OPEN_WITHIN_S, self._refuse,
                                (layer, f"no connection within {OPEN_WITHIN_S:g} s"))
        watch.daemon = True
        watch.start()
        got = 0
        x0, x1, y0, y1 = self.window_m
        most = 4 * round((x1 - x0) * (y1 - y0) / hf.SOILGRIDS_PIXEL_M ** 2) + (1 << 20)
        try:
            with self.opener(url, opened) as response:
                status = int(getattr(response, "status", 200) or 200)
                sort = str((getattr(response, "headers", None) or {}).get("Content-Type") or "")
                if status != 200:
                    raise _NotServed(f"HTTP {status}")
                if sort and not sort.lower().startswith(("image/", "application/octet-stream")):
                    raise _NotServed(f"it answered with {sort.split(';')[0].strip()} in place of a GeoTIFF")
                with run.changed:
                    if run.refused is not None:
                        raise _NotServed(run.refused)
                    run.answered = True
                    run.changed.notify_all()
                declared = hf._declared_length(response)
                with path.open("wb") as stream:
                    while block := response.read(hf._CHUNK):
                        stream.write(block)
                        got += len(block)
                        if got > most:
                            raise _NotServed("it sent more than the window can hold")
                if declared is not None and got != declared:
                    raise http.client.IncompleteRead(b"", declared - got)
        except urllib.error.HTTPError as error:
            if error.code in (403, 404):
                raise hf.SourceAbsent(f"HTTP {error.code}") from error
            raise
        finally:
            watch.cancel()
            with run.changed:
                run.lines.difference_update(mine)
            self.windows.moved(self.source.source_id, requests=1, bytes_=got)


__all__ = ["ANSWER_WITHIN_S", "LAYERS_AT_ONCE", "OPEN_WITHIN_S", "WindowService", "forget",
           "open_window", "refused_this_run"]

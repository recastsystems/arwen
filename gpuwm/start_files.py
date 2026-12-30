"""The files a start reads beside its forcing: said, resumed, and fetched once.

THE BREAKAGE (the domain wizard's 12 km GFS start, 29 Dec 2026).  Four things
that are not in the forcing reach a start over the United States: the HRRR soil
of its hour for the RUC land model (27.9 MB), the day's snow analysis (22.8 MB),
the HRRR hours that carry that snow to the start (15 MB) and the day's ice map
(3.1 MB).  The preparation fetched them one after the other, in the middle of
its work and without a word.  On a line that brought 10 to 29 kB/s the soil
alone stood for 18 to 31 minutes with no processor time and was taken for a
deadlock, twice.  Each run that was ended began again at the first byte, and
runs side by side each fetched their own copy.

:func:`wanted` says which files a start will ask for, without any network, and
:func:`fetch` brings one (:class:`StartFile`):

* it says what is fetched, how much, why and where it is kept before the first
  request, then how far it is, and tells the preparation's progress file
  (:func:`watch`);
* received bytes stay in the cache folder, so a stopped run goes on from them;
* one process fetches a file and the others wait for it
  (:func:`gpuwm.fetch_guard.hold`, a lock that ends with its holder);
* :data:`STALL_S` without a byte ends a CONNECTION, not the fetch: the rest is
  asked for on a new one.  A slow line that delivers is never given up;
* where a file is published at several places, a place measured slower than
  :data:`SLOW_BYTES_PER_S` is left for the next one, each is tried once, and the
  fastest is kept;
* a file is only used whole: every GRIB2 message is checked for its start mark,
  its own length, its end mark and its place in the index;
* an archive of one connection (:data:`ONE_CONNECTION_HOSTS`) that does not
  serve a file is asked for it once, and what it said counts for the next hour
  (:func:`_refusal`).  Only a busy answer and a cut connection get one second
  question, :data:`AGAIN_AFTER_S` later and beside the start, which never waits
  for it (:func:`fetch`).

``GPUWM_OFFLINE=1`` asks no network.  What a start does without a file is its
reader's, and does not change here.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import contextlib
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
import errno
from http.client import HTTPException, IncompleteRead
import json
import os
from pathlib import Path
import shutil
import socket
import ssl
import sys
import threading
import time
from typing import Callable, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request
import weakref

from gpuwm import fetch_endpoints, fetch_guard

KINDS = ("soil", "snow", "snow-hours", "ice")

#: Seconds without one byte after which a connection is replaced.
STALL_S = 30.0
#: A place slower than this, measured over SLOW_AFTER_S while more than
#: SLOW_LEFT_BYTES are missing, is left for a place not tried yet.
SLOW_BYTES_PER_S = 200_000
SLOW_AFTER_S = 20.0
SLOW_LEFT_BYTES = 5_000_000
#: Connections in a row that bring nothing before the fetch ends.
ATTEMPTS = fetch_endpoints.TRANSIENT_ATTEMPTS
#: Received bytes are put on the disk for good this often.
KEEP_EVERY_S = 2.0
STREAMS = 8
#: Archives that are asked over one connection at a time, by all processes of this computer together.
ONE_CONNECTION_HOSTS = frozenset({"noaadata.apps.nsidc.org"})
#: How long what such an archive answered instead of a file counts, for that file (a date) alone.  The breakage it prevents:
#: NSIDC's server refused connections on 29 Dec 2026; a start asked for one day's snow three times ahead and three times again
#: in its place, then three times for the day before, and spent 79 s of its 137 on it.  No longer than an hour: a day's snow is
#: posted at about 14 UTC, and a server comes back.
REFUSAL_KEPT = timedelta(hours=1)
#: How long after a busy answer (HTTP 429 or 5xx) or a cut connection such an archive gets its one second question: a single
#: HTTP 500 must not cost a winter start the day's snow, and two questions in a row are what the archive does not want.
AGAIN_AFTER_S = 20.0
#: How long another download from such an archive is waited for (it ends by itself: STALL_S).
HOST_WAIT_S = 7200.0
TAG = "[start files]"
_BLOCK = 64 * 1024
_AGENT = {"User-Agent": "gpuwm-start-files", "Accept-Encoding": "identity"}
#: What a connection, or an index that is not what was expected, can fail with.
_FAULTS = (OSError, ValueError, LookupError, HTTPException)

_sleep = time.sleep


class StartFileUnavailable(OSError):
    """The file is not here and could not be fetched.  ``str()`` is one sentence, ``reasons`` is ``{url: why}``.

    ``until`` is the time before which no start asks for it again (:func:`_refusal`), None where the next one does;
    ``again`` is that time where it is a second question's.
    """

    def __init__(self, message: str, reasons: dict[str, str] | None = None, *, until: datetime | None = None,
                 again: datetime | None = None):
        super().__init__(message)
        self.reasons, self.until, self.again = dict(reasons or {}), until, again

    @property
    def no_network(self) -> bool:
        """No place answered at all, or no network is to be asked: a further file would end the same way."""
        return isinstance(self, ConnectionError)


class StartFileUnreachable(StartFileUnavailable, ConnectionError):
    """:attr:`StartFileUnavailable.no_network`."""


def told(error: BaseException) -> str:
    """An error for a warning line: this module's sentences as they are, any other with its type."""
    return str(error) if isinstance(error, StartFileUnavailable) else f"{type(error).__name__}: {error}"


# --- GRIB2 messages --------------------------------------------------------

def messages(path: Path) -> list[tuple[int, int]] | None:
    """``(offset, length)`` of every GRIB2 message, or None when the file is not whole messages end to end."""
    out, at = [], 0
    try:
        size = path.stat().st_size
        with path.open("rb") as stream:
            while at < size:
                stream.seek(at)
                head = stream.read(16)
                length = int.from_bytes(head[8:16], "big")
                if len(head) < 16 or head[:4] != b"GRIB" or head[7] != 2 or length < 20 or at + length > size:
                    return None
                stream.seek(at + length - 4)
                if stream.read(4) != b"7777":
                    return None
                out.append((at, length))
                at += length
    except OSError:
        return None
    return out or None


def whole_grib2(path: Path) -> bool:
    return messages(path) is not None


# --- What is fetched -------------------------------------------------------

@dataclass(frozen=True)
class Records:
    """Some records of a published GRIB2 file, found by its index."""

    #: The rows of the index, from its bytes and the size of the published file.
    parse: Callable[[bytes, int], Sequence]
    #: The wanted rows' positions; raises when the index lacks one.
    select: Callable[[Sequence], Sequence[int]]
    index_url: Callable[[str], str]


@dataclass(frozen=True)
class StartFile:
    """One file a start reads beside its forcing, and where it is kept."""

    kind: str
    what: str
    why: str
    #: The same file at each public place, in the order they are asked.
    urls: tuple[str, ...]
    path: Path
    #: What the table says about the size.
    about_bytes: int | None = None
    #: Which records of the published file are kept; None keeps the file itself.
    records: Records | None = field(default=None, repr=False)
    #: Whether what lies at a path is this file, whole.
    good: Callable[[Path], bool] = field(default=whole_grib2, repr=False)
    #: Puts the same bytes at a path from a folder of this computer, or returns False.
    local: Callable[[Path], bool] | None = field(default=None, repr=False)
    #: Earlier editions that may stand in, newest first.
    older: tuple["StartFile", ...] = field(default=(), repr=False)
    #: Rounds of asking before the first answer.
    tries: int = field(default=ATTEMPTS, repr=False)
    opener: object = field(default=None, repr=False)

    def cached(self) -> bool:
        return self.path.is_file() and self.good(self.path)

    def listing(self) -> dict[str, object]:
        """What will be fetched, for a person or a program: no network is asked."""
        cached = self.cached()
        return {"kind": self.kind, "name": self.what, "why": self.why, "url": self.urls[0],
                "mirrors": list(self.urls[1:]), "bytes": self.path.stat().st_size if cached else self.about_bytes,
                "path": str(self.path), "cached": cached}


def folders(paths) -> tuple[Path, ...]:
    """The folders of some files or folders, each once."""
    found = (Path(path) for path in ((paths,) if isinstance(paths, (str, Path)) else paths))
    return tuple(dict.fromkeys(path if path.is_dir() else path.parent for path in found))


def wanted(grid, valid_time, *, sf_surface_physics, source=None, forcing=(), kinds=KINDS) -> tuple[StartFile, ...]:
    """The files a start on ``grid`` at ``valid_time`` will ask for beside its forcing.  No network is asked.

    ``source`` is the forcing's name (``gfs``, or its mapping's).  ``forcing`` names folders, or files in them, where
    the same bytes are looked for first.  The opt-outs, the land model and each source's coverage decide what is
    named; the ice map is named without knowing whether the domain has lakes.  ``snow-hours`` go from the snow
    analysis that lies in the cache, or else from the newest day.
    """
    from gpuwm.ingest import lake_ice, land_state, snow_analysis

    unknown = [kind for kind in kinds if kind not in KINDS]
    if unknown:
        raise ValueError(f"a start reads {', '.join(KINDS)} beside its forcing; not {', '.join(map(repr, unknown))}")
    context = land_state.land_state_context(grid, valid_time, forcing=folders(forcing))
    if context is None:
        return ()
    named = {"soil": lambda: land_state.wanted_files(context, sf_surface_physics=sf_surface_physics, source=source),
             "snow": lambda: snow_analysis.wanted_files(context), "snow-hours": lambda: snow_analysis.wanted_hours(context),
             "ice": lambda: lake_ice.wanted_files(context.valid_time, source=source, forcing=context.forcing)}
    return tuple(file for kind in kinds for file in named[kind]())


def offline() -> bool:
    from gpuwm.table_assets import OFFLINE_ENV

    return os.environ.get(OFFLINE_ENV, "").strip().lower() in ("1", "on", "true", "yes")


# --- What a person sees ----------------------------------------------------

_WATCHER: weakref.WeakMethod | None = None
_ACTIVE: dict[Path, str] = {}
_ACTIVE_LOCK = threading.Lock()


def watch(method) -> None:
    """``method(text)`` hears how far the fetches are, and ``None`` when the last ends (the preparation's progress file)."""
    global _WATCHER
    _WATCHER = weakref.WeakMethod(method)


def _tell(file: StartFile, text: str | None) -> None:
    with _ACTIVE_LOCK:
        if text is None:
            if _ACTIVE.pop(file.path, None) is None:
                return
        else:
            _ACTIVE[file.path] = text
        method = _WATCHER() if _WATCHER is not None else None
        if method is not None:
            method("; ".join(_ACTIVE.values()) or None)


def _say(text: str) -> None:
    print(f"{TAG} {text}", file=sys.stderr, flush=True)


def _mb(count: float) -> str:
    return f"{count / 1e6:,.0f} MB" if count >= 9.5e6 else f"{count / 1e6:.1f} MB"


def _host(url: str) -> str:
    return urlsplit(url).netloc


class _Meter:
    """The progress lines of :mod:`gpuwm.static.highres_fetch`, for several connections, and the progress file."""

    def __init__(self, file: StartFile, url: str, total: int | None, have: int):
        from gpuwm.static.highres_fetch import _Progress

        self._lock, self._file, self._total, self._told = threading.Lock(), file, total, float("-inf")
        self._lines = None if total is None else _Progress(file.path.name, url, total, have, tag=TAG, always=True,
                                                           opening=False)
        self.add(0)

    def add(self, count: int) -> None:
        if self._lines is None:
            return
        with self._lock:
            self._lines.add(count)
            now = time.monotonic()
            if now - self._told >= 5.0:
                self._told = now
                _tell(self._file, f"fetching {self._file.what}: "
                                  f"{self._lines.have / 1e6:,.1f} of {self._total / 1e6:,.1f} MB")


# --- The places a file is published at -------------------------------------

class _Moved(Exception):
    """This connection's place was left for another one."""


class _Stopped(Exception):
    """Another piece of the same file failed."""


class _Places:
    """Which place is asked now.  Each is tried once for its rate; then the fastest stays for the rest of the file."""

    def __init__(self, file: StartFile, missing: int):
        self._lock = threading.Lock()
        self._file, self._missing = file, missing
        self._untried = list(file.urls)
        self._rates: dict[str, float] = {}
        self._settled = False
        self.refused: dict[str, str] = {}
        self._turn, self._url = 0, self._untried.pop(0)
        self._got, self._since = 0, time.monotonic()

    def now(self) -> tuple[int, str]:
        with self._lock:
            return self._turn, self._url

    def received(self, count: int, turn: int) -> None:
        with self._lock:
            self._missing -= count
            if turn == self._turn:
                self._got += count

    def _rate(self) -> tuple[float, float]:
        age = max(time.monotonic() - self._since, 1e-3)
        return self._got / age, age

    def slow(self, turn: int) -> bool:
        """This place has had its time, and another one is worth asking."""
        with self._lock:
            if self._settled or turn != self._turn or self._missing <= SLOW_LEFT_BYTES:
                return False
            rate, age = self._rate()
            if age < SLOW_AFTER_S:
                return False
            return rate < SLOW_BYTES_PER_S if self._untried else any(other > rate for other in self._rates.values())

    def leave(self, turn: int, why: str, *, refused: bool = False) -> bool:
        """Go on from another place.  False: this one stays, or it was left already."""
        with self._lock:
            if turn != self._turn:
                return False
            here = self._url
            if refused:
                self.refused[here] = why
                self._rates.pop(here, None)
            elif self._settled:
                return False
            else:
                self._rates[here] = self._rate()[0]
            if self._untried:
                chosen = self._untried.pop(0)
            elif self._rates:
                chosen, self._settled = max(self._rates, key=self._rates.get), True
            else:
                return False
            if chosen == here:
                return False
            self._turn, self._url, missing = self._turn + 1, chosen, self._missing
            self._got, self._since = 0, time.monotonic()
        _say(f"{self._file.path.name}: {_host(here)}: {why}; asking {_host(chosen)} for the {_mb(missing)} still missing")
        return True


def _ask(file: StartFile, url: str, *, method: str = "GET", first: int | None = None, last: int | None = None):
    from gpuwm.nomads_governor import paced_urlopen

    headers, opener = dict(_AGENT) if first is None else {**_AGENT, "Range": f"bytes={first}-{last}"}, file.opener
    if opener is None and _host(url) in ONE_CONNECTION_HOSTS:
        from gpuwm.ingest.lake_state import urlopen as opener       # a connection has 8 s to open, not STALL_S
    return paced_urlopen(Request(url, method=method, headers=headers), timeout=STALL_S, opener=opener)


def _header(response, name: str) -> str:
    return (getattr(response, "headers", None) or {}).get(name) or ""


def _pieces_at(file: StartFile, url: str, heads: dict | None = None):
    """``(size of the published file, byte ranges, offsets of the wanted records, edition)`` as this place has it.

    The size is None for a whole file from a place that serves no byte ranges.  ``heads`` keeps what was answered.
    """
    heads = {} if heads is None else heads
    if url not in heads:
        with _ask(file, url, method="HEAD") as response:
            heads[url] = (int(_header(response, "Content-Length") or 0),
                          _header(response, "Accept-Ranges").lower() == "bytes",
                          _header(response, "ETag") or _header(response, "Last-Modified"))
    size, ranged, edition = heads[url]
    if file.records is None:
        return (size, ((0, size - 1),), (), edition) if ranged and size > 0 else (None, (), (), "")
    if size <= 0 or not ranged:
        raise ValueError(f"{url} does not offer byte ranges")
    from tools import download_hrrr_native_subset as transport

    with _ask(file, file.records.index_url(url)) as response:
        rows = file.records.parse(response.read(), size)
    selected = tuple(file.records.select(rows))
    ranges = tuple((piece.start, piece.end) for piece in transport._coalesce(rows, selected, size))
    return size, ranges, tuple(sorted({rows[index].offset for index in selected})), ""


def _reason(error: BaseException) -> str:
    from gpuwm.ingest import lake_state

    if isinstance(getattr(error, "reason", None), lake_state._NotOpened):
        return f"no connection within {lake_state._connection()['open_within_s']:g} s"
    if isinstance(error, TimeoutError) or isinstance(getattr(error, "reason", None), TimeoutError):
        return f"no byte for {STALL_S:g} s"
    if isinstance(error, IncompleteRead):
        return "the connection ended early"
    if isinstance(error, HTTPError):
        return f"HTTP {error.code}"
    return fetch_endpoints.fault_reason(error) or f"{type(error).__name__}: {error}"


def _unanswered(error: BaseException) -> bool:
    return isinstance(error, (URLError, TimeoutError, ConnectionError)) and not isinstance(error, HTTPError)


def _passing(error: BaseException) -> bool:
    """A busy answer or a cut connection, which may be over in a moment; not one that was refused, not opened or silent."""
    if isinstance(error, HTTPError):
        return error.code in (408, 429, 500, 502, 503, 504)
    cause = error.reason if isinstance(error, URLError) else error
    return isinstance(cause, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, HTTPException, ssl.SSLEOFError))


def _unavailable(file: StartFile, reasons: dict[str, str], unanswered: bool, **when) -> StartFileUnavailable:
    said = "; ".join(f"{_host(url)}: {why}" for url, why in reasons.items())
    kind = StartFileUnreachable if unanswered else StartFileUnavailable
    return kind(f"{file.what} could not be fetched ({said})", reasons, **when)


def _one_connection(file: StartFile) -> str | None:
    """The archive of :data:`ONE_CONNECTION_HOSTS` the file is published at, or None."""
    return next((host for host in map(_host, file.urls) if host in ONE_CONNECTION_HOSTS), None)


def _refusal_note(file: StartFile) -> Path:
    return file.path.with_name(f"{file.path.name}.refused.json")


def _keep(file: StartFile, note: dict) -> bool:
    try:
        fetch_guard.atomic_write_text(_refusal_note(file), json.dumps(note, indent=1))
    except (OSError, fetch_guard.FetchLockRootRefused):
        return False                # the next start asks, as without a note
    return True


def _remember(file: StartFile, error: StartFileUnavailable, cause: BaseException | None, *, second: bool) -> StartFileUnavailable:
    """``error``, written down with the time until it counts: :data:`REFUSAL_KEPT`, or up to the ``second`` question a
    passing ``cause`` gets.  Nothing is written where this computer has no way to the archive: that is over as soon as it
    has one, and is found out at once."""
    reason, asked = getattr(cause, "reason", cause), datetime.now(timezone.utc)
    if isinstance(reason, socket.gaierror) or getattr(reason, "errno", None) in (errno.ENETUNREACH, errno.EHOSTUNREACH):
        return error
    wait = None if second or cause is None or not _passing(cause) else fetch_endpoints.retry_delay(
        cause, 1, wait_limit_s=fetch_endpoints.TRANSIENT_WAIT_LIMIT_S)      # None: it asks for more time than that
    again = None if wait is None else asked + timedelta(seconds=max(wait, AGAIN_AFTER_S))
    if _keep(file, {"asked": asked.isoformat(), "reasons": error.reasons, "unanswered": error.no_network,
                    "again": again and again.isoformat()}):
        error.until, error.again = again or asked + REFUSAL_KEPT, again
    return error


def _noted(file: StartFile) -> dict | None:
    """What the archive said to this file less than :data:`REFUSAL_KEPT` ago, to any process with this cache, or None.

    It is kept beside the file's own place, one for each date.  A note that cannot be read, is of another address or comes
    from a clock an hour ahead of this one counts for nothing; without it (delete it) the archive is asked at once.
    """
    try:
        note = json.loads(_refusal_note(file).read_text(encoding="utf-8"))
        asked = datetime.fromisoformat(note["asked"])
        if (set(dict(note["reasons"])) == set(file.urls)
                and abs(datetime.now(timezone.utc) - asked) < REFUSAL_KEPT):       # a clock is set back by seconds too
            return {**note, "until": asked + REFUSAL_KEPT, "again": note["again"] and datetime.fromisoformat(note["again"])}
    except (OSError, ValueError, LookupError, TypeError):
        pass
    return None


def _refusal(file: StartFile, ahead: bool) -> StartFileUnavailable | None:
    """The archive's refusal where it still counts, or None where it is to be asked.

    A refusal with a second question to come counts for whoever asks ``ahead`` until that question is due.  A start in its
    place takes it as it stands for as long as the second question may be under way, and so never waits for it.
    """
    note = _noted(file)
    if note is None:
        return None
    again = note["again"]
    if again is not None and datetime.now(timezone.utc) >= again + timedelta(seconds=0 if ahead else STALL_S + 10.0):
        return None
    return _unavailable(file, note["reasons"], note["unanswered"] is True, until=again or note["until"], again=again)


def _first_place(file: StartFile):
    """The first place that has the file: ``(url, size, ranges, offsets, edition)``."""
    heads, one = {}, _one_connection(file)
    rounds = 1 if one else file.tries           # such an archive gets no quick second question
    for attempt in range(1, rounds + 1):
        reasons, waits, unanswered = {}, [], True
        for url in file.urls:
            try:
                return url, *_pieces_at(file, url, heads)
            except _FAULTS as error:
                reasons[url], last = _reason(error), error
                unanswered = unanswered and _unanswered(error) and not (one and _passing(error))
                delay = fetch_endpoints.retry_delay(error, attempt, wait_limit_s=fetch_endpoints.TRANSIENT_WAIT_LIMIT_S)
                if delay is not None:
                    waits.append(delay)
        if not waits or attempt == rounds:
            error = _unavailable(file, reasons, unanswered)
            raise (_remember(file, error, last, second=_noted(file) is not None) if one else error) from last
        _wait(max(waits))
    raise AssertionError("unreachable")


def _wait(seconds: float) -> None:
    from gpuwm.fetch_pool import sleep_unless_stopped

    sleep_unless_stopped(seconds, sleep=_sleep)


# --- The bytes -------------------------------------------------------------

class _Piece:
    """One byte range on the disk: ``first-last.part`` and how much of it was put there for good."""

    def __init__(self, folder: Path, first: int, last: int):
        self.first, self.last, self.size = first, last, last - first + 1
        self.path = folder / f"{first}-{last}.part"
        self._mark = self.path.with_suffix(".kept")
        try:
            kept = min(int(self._mark.read_text(encoding="utf-8")), self.path.stat().st_size, self.size)
        except (OSError, ValueError):
            kept = 0
        self.have = max(kept, 0)

    def open(self):
        stream = self.path.open("r+b" if self.path.exists() else "w+b")
        stream.truncate(self.have)      # bytes past the mark may not have reached the disk
        stream.seek(self.have)
        return stream

    def keep(self, stream) -> None:
        stream.flush()
        os.fsync(stream.fileno())
        fetch_guard.atomic_write_text(self._mark, str(self.have))

    def clear(self) -> None:
        self._mark.unlink(missing_ok=True)
        self.path.unlink(missing_ok=True)
        self.have = 0


def _kept(folder: Path) -> int:
    total = 0
    for mark in folder.glob("*.kept"):
        with contextlib.suppress(OSError, ValueError):
            total += int(mark.read_text(encoding="utf-8"))
    return total


def _reader(response):
    """Reads what has arrived, so that every byte counts against the stall limit."""
    return getattr(response, "read1", None) or response.read


def _receive(file: StartFile, piece: _Piece, places: _Places, meter: _Meter, size: int, ranges, checked: set, stop) -> None:
    """Fill one piece, over as many connections as it takes."""
    from gpuwm.fetch_pool import raise_if_stopped

    # An archive of one connection that answered and broke off is asked for the rest later; a question that brings nothing
    # is the last one.
    one, empty = _one_connection(file) is not None, 0
    with piece.open() as stream:
        while piece.have < piece.size:
            (turn, url), before = places.now(), piece.have
            try:
                if url not in checked:
                    if _pieces_at(file, url)[:2] != (size, ranges):
                        raise ValueError("it has another edition of the file than the first place")
                    checked.add(url)
                first = piece.first + piece.have
                with _ask(file, url, first=first, last=piece.last) as response:
                    want, got = f"bytes {first}-{piece.last}/{size}", _header(response, "Content-Range")
                    if response.status != 206 or got != want:
                        raise ValueError(f"it answered HTTP {response.status} {got!r}, not {want!r}")
                    read, kept_at = _reader(response), time.monotonic()
                    while piece.have < piece.size:
                        block = read(min(_BLOCK, piece.size - piece.have))
                        if not block:
                            raise IncompleteRead(b"", piece.size - piece.have)
                        stream.write(block)
                        piece.have += len(block)
                        places.received(len(block), turn)
                        meter.add(len(block))
                        if time.monotonic() - kept_at >= KEEP_EVERY_S:
                            piece.keep(stream)
                            kept_at = time.monotonic()
                        raise_if_stopped()
                        if stop.is_set():
                            raise _Stopped
                        if places.now()[0] != turn:
                            raise _Moved
                        if places.slow(turn) and places.leave(
                                turn, f"slower than {SLOW_BYTES_PER_S / 1000:.0f} kB/s for {SLOW_AFTER_S:g} s"):
                            raise _Moved
            except _Moved:
                continue
            except _FAULTS as error:
                why, wait = _reason(error), fetch_endpoints.retry_delay(
                    error, max(empty, 1), wait_limit_s=fetch_endpoints.TRANSIENT_WAIT_LIMIT_S)
                if wait is None and not isinstance(error, (ValueError, LookupError, HTTPException, URLError)):
                    raise           # this computer's fault (a full disk), not the network's
                empty = int(one) if piece.have > before else empty + 1
                if one and wait is not None:
                    wait = max(wait, AGAIN_AFTER_S)
                if places.leave(turn, why, refused=wait is None) or places.now()[0] != turn:
                    continue
                if wait is None or empty >= (2 if one else ATTEMPTS):
                    raise _unavailable(file, {**places.refused, url: why}, _unanswered(error)) from error
                _say(f"{file.path.name}: {_host(url)}: {why}; going on from byte {piece.have:,} of {piece.size:,} "
                     "on a new connection" + (f" in {wait:.0f} s" if one else ""))
                if empty:
                    _wait(wait)
            finally:
                if piece.have > before:
                    piece.keep(stream)


def _receive_plain(file: StartFile, url: str, destination: Path) -> None:
    """A whole file from a place without byte ranges: nothing can be kept of a transfer that ends early."""
    from gpuwm.fetch_pool import raise_if_stopped

    one = _one_connection(file) is not None
    tries = 2 if one else file.tries
    for attempt in range(1, tries + 1):
        try:
            with _ask(file, url) as response, destination.open("wb") as output:
                declared, read = int(_header(response, "Content-Length") or 0), _reader(response)
                while block := read(_BLOCK):
                    output.write(block)
                    raise_if_stopped()
                if declared and output.tell() != declared:
                    raise IncompleteRead(b"", declared - output.tell())
                output.flush()
                os.fsync(output.fileno())
                return
        except _FAULTS as error:
            wait = fetch_endpoints.retry_delay(error, attempt, wait_limit_s=fetch_endpoints.TRANSIENT_WAIT_LIMIT_S)
            if wait is None and not isinstance(error, (ValueError, HTTPException, URLError)):
                raise
            if wait is None or attempt == tries:
                raise _unavailable(file, {url: _reason(error)}, _unanswered(error)) from error
            if one:
                wait = max(wait, AGAIN_AFTER_S)
            _say(f"{file.path.name}: {_host(url)}: {_reason(error)}; once more from the start, as it serves no byte ranges")
            _wait(wait)


def _bad_pieces(file: StartFile, pieces, offsets) -> list[_Piece]:
    """The pieces whose GRIB2 messages are not whole, or do not begin where the index says."""
    if file.records is None:
        return []
    bad = []
    for piece in pieces:
        found = messages(piece.path)
        starts = {piece.first + at for at, _ in found or ()}
        if found is None or not starts >= {offset for offset in offsets if piece.first <= offset <= piece.last}:
            bad.append(piece)
    return bad


def _transfer(file: StartFile, folder: Path) -> None:
    from gpuwm.fetch_pool import current_job, working_for

    url, size, ranges, offsets, edition = _first_place(file)
    _refusal_note(file).unlink(missing_ok=True)     # it serves the file: a start that comes to its place waits for it
    note, said = folder / "pieces.json", json.dumps({"bytes": size, "ranges": ranges, "edition": edition}, sort_keys=True)
    try:
        same = note.read_text(encoding="utf-8") == said
    except OSError:
        same = False
    if not same:                    # begun for another edition of the file
        shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True, exist_ok=True)
    fetch_guard.atomic_write_text(note, said)
    pieces, assembled = [_Piece(folder, first, last) for first, last in ranges], folder / "assembled"
    ordered = replace(file, urls=(url, *(other for other in file.urls if other != url)))
    job = current_job()             # taken here: the threads below do not carry the fetch pool's job
    for again in (False, True):
        have, total = sum(piece.have for piece in pieces), None if size is None else sum(piece.size for piece in pieces)
        meter = _Meter(file, url, total, have)
        if size is None:
            _receive_plain(file, url, assembled)
        else:
            places, checked, stop = _Places(ordered, total - have), {url}, threading.Event()

            def run(piece):
                with working_for(job):
                    _receive(ordered, piece, places, meter, size, ranges, checked, stop)

            waiting = [piece for piece in pieces if piece.have < piece.size]
            if waiting:
                with ThreadPoolExecutor(max_workers=min(STREAMS, len(waiting))) as pool:
                    runs = [pool.submit(run, piece) for piece in waiting]
                    try:
                        _first_fault(runs)
                    except BaseException:
                        stop.set()
                        raise
        bad = _bad_pieces(file, pieces, offsets)
        if not bad and size is not None:
            with assembled.open("wb") as output:
                for piece in pieces:
                    with piece.path.open("rb") as stream:
                        shutil.copyfileobj(stream, output, 1024 * 1024)
                output.flush()
                os.fsync(output.fileno())
        if not bad and file.good(assembled):
            os.replace(assembled, file.path)
            fetch_guard._fsync_dir(file.path.parent)
            return
        for piece in bad or pieces:
            piece.clear()
        assembled.unlink(missing_ok=True)
        if again:
            raise _unavailable(file, {url: "it came twice, and is not a whole file of its kind"}, False)
        _say(f"{file.path.name}: what came is not whole; fetching it once more")
        if _one_connection(file):
            _wait(AGAIN_AFTER_S)


def _first_fault(runs) -> None:
    from concurrent.futures import FIRST_EXCEPTION, wait

    done, _ = wait(runs, return_when=FIRST_EXCEPTION)
    for future in done:
        future.result()


def _staged(folder: Path) -> tuple:
    try:
        return tuple(sorted((entry.name, entry.stat().st_size) for entry in folder.iterdir()))
    except OSError:
        return ()


def _host_turn(file: StartFile):
    """The one connection of an archive that wants no more than one."""
    host = _one_connection(file)
    if host is None or offline():
        return contextlib.nullcontext()
    return fetch_guard.hold("start-file-host", fetch_guard.lock_root() / host, timeout_s=HOST_WAIT_S, progress=_say)


def _settled(file: StartFile, ahead: bool) -> Path | None:
    """The file where it is here already, None where it is to be fetched; raises where nobody is to be asked."""
    if file.cached():       # another preparation fetched it while this one waited
        return file.path
    if file.local is not None and file.local(file.path) and file.cached():
        return file.path
    if offline():
        raise _not_asked(file)
    refused = _refusal(file, ahead)
    if refused is None:
        return None
    if refused.again is not None and not ahead:     # the start goes on: a second question would come too late for it
        with contextlib.suppress(OSError, ValueError):
            _keep(file, {**json.loads(_refusal_note(file).read_text(encoding="utf-8")), "gone": True})
    raise refused


def _fetch(file: StartFile, ahead: bool = False) -> Path:
    folder, began = file.path.with_name(f".{file.path.name}.pieces"), time.monotonic()
    try:
        file.path.parent.mkdir(parents=True, exist_ok=True)
        # Known before the lock is taken: whoever holds it may be at its second question.
        if _refusal(file, ahead) is not None and (path := _settled(file, ahead)) is not None:
            return path
        # The archive's turn first: whoever waits for this file then sees its bytes arrive.
        with _host_turn(file), fetch_guard.hold("start-file", file.path, progress=_say,
                                                holder_progress=lambda: _staged(folder)):
            if (path := _settled(file, ahead)) is not None:
                return path
            here = _kept(folder)
            _say(f"fetching {file.what}" + (f" (about {_mb(file.about_bytes)}" + (f", {_mb(here)} of it here already" if here
                 else "") + ")" if file.about_bytes else "") + f" from {_host(file.urls[0])}: {file.why}; kept as {file.path}")
            _tell(file, f"fetching {file.what}")
            try:
                _transfer(file, folder)
            except StartFileUnavailable as error:
                here = _kept(folder)
                if here:
                    _say(f"{file.path.name}: {_mb(here)} stay in {folder} and are not fetched again")
                else:
                    shutil.rmtree(folder, ignore_errors=True)
                if _one_connection(file) and error.until is None:       # it broke off, and the second question brought nothing
                    _remember(file, error, error.__cause__, second=True)
                raise
            shutil.rmtree(folder, ignore_errors=True)
            size, seconds = file.path.stat().st_size, time.monotonic() - began
            if size > SLOW_LEFT_BYTES or seconds > 5.0:
                _say(f"{file.path.name}: {_mb(size)} here after {seconds:.0f} s")
            return file.path
    except fetch_guard.FetchLockBusy as error:
        raise StartFileUnavailable(f"{file.what} is being fetched by another process that no longer gets on "
                                   f"({error.holder or 'unidentified'})") from error
    except (OSError, fetch_guard.FetchLockRootRefused) as error:
        if isinstance(error, StartFileUnavailable):
            raise
        raise StartFileUnavailable(f"{file.what} could not be kept as {file.path} ({error})") from error
    finally:
        _tell(file, None)


def _not_asked(file: StartFile) -> StartFileUnavailable:
    from gpuwm.table_assets import OFFLINE_ENV

    return StartFileUnreachable(
        f"{file.what} is not in {file.path.parent} and {OFFLINE_ENV} is set, so it is not fetched; with a connection, "
        "`gpuwm fetch --prefetch CONFIG` fetches it beforehand", {url: f"{OFFLINE_ENV} is set" for url in file.urls})


def _once_more(file: StartFile, refused: StartFileUnavailable) -> Path:
    """The second question, when it is due.  No lock is held until then, and none is asked for a start that went on."""
    due = (refused.again - datetime.now(timezone.utc)).total_seconds()      # of two dates: the clock may be set meanwhile
    _wait(min(max(due, 0.0), fetch_endpoints.TRANSIENT_WAIT_LIMIT_S) + 0.05)
    if (_noted(file) or {}).get("gone"):
        raise refused
    return _fetch(file, True)


def fetch(file: StartFile, *, older: bool = False) -> Path:
    """``file.path``, fetched when it is not there.  ``older`` is for asking ahead of the start: it lets an earlier edition
    stand in for one not published, and gives an archive that was busy its second question.

    Raises :class:`StartFileUnavailable`, whose text says in one sentence why not.
    """
    if file.cached():
        return file.path
    try:
        return _fetch(file, older)
    except StartFileUnavailable as refused:
        error, stands_in, busy = refused, None, [(file, refused)]
        for edition in file.older if older else ():
            if edition.cached():
                stands_in = edition.path
            elif not error.no_network:      # else every further address would fail the same way
                try:
                    stands_in = _fetch(edition, older)
                except StartFileUnavailable as another:
                    error = another
                    busy.append((edition, another))
            if stands_in is not None:
                busy = busy[:1]             # only the newest is better than what is here
                break
        for asked, answer in busy if older else ():
            if answer.again is not None:
                with contextlib.suppress(StartFileUnavailable):
                    return _once_more(asked, answer)
        if stands_in is None:
            raise
        return stands_in


# --- The same bytes in a folder of this computer ---------------------------

def _kind(stream, at: int, length: int):
    """``(year, month, day, hour, minute, second, discipline, category, parameter, forecast time, first surface)``."""
    stream.seek(at)
    message = stream.read(min(length, 4096))
    where, reference = 16, None
    while where + 5 <= len(message):
        size, number = int.from_bytes(message[where:where + 4], "big"), message[where + 4]
        section = message[where:where + size]
        if size < 5:
            return None
        if number == 1 and len(section) >= 19:
            reference = (int.from_bytes(section[12:14], "big"), *section[14:19])
        elif number == 4 and len(section) >= 28:
            return None if reference is None else (
                *reference, message[6], section[9], section[10], int.from_bytes(section[18:22], "big"), section[22])
        where += size
    return None


def _put(destination: Path, write) -> None:
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.{threading.get_ident()}.copy")
    try:
        with temporary.open("wb") as output:
            write(output)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def copy_records(source: Path, destination: Path, cycle, kinds, count: int) -> bool:
    """Write the analysis records of ``kinds`` (discipline, category, parameter, surface) valid at ``cycle``, in the
    order they have in ``source``.  False, and nothing written, unless ``source`` holds exactly ``count`` of them."""
    found = messages(source)
    if found is None:
        return False
    when, chosen = (cycle.year, cycle.month, cycle.day, cycle.hour, cycle.minute, cycle.second), []
    with source.open("rb") as stream:
        for at, length in found:
            kind = _kind(stream, at, length)
            if kind is not None and kind[:6] == when and kind[9] == 0 and (*kind[6:9], kind[10]) in kinds:
                chosen.append((at, length))
        if len(chosen) != count:
            return False

        def write(output):
            for at, length in chosen:
                stream.seek(at)
                output.write(stream.read(length))
        _put(destination, write)
    _say(f"{destination.name}: {len(chosen)} records taken from {source}, nothing to fetch; kept as {destination}")
    return True


def records_from(folders_, names, cycle, kinds, count: int):
    """A :attr:`StartFile.local`: the records out of the first of ``names`` in ``folders_`` that holds them all."""
    if not folders_:
        return None
    return lambda destination: any(
        (folder / name).is_file() and copy_records(folder / name, destination, cycle, kinds, count)
        for folder in folders_ for name in names)


def copy_from(folders_, name: str, good):
    """A :attr:`StartFile.local`: the file ``name`` itself, out of the first of ``folders_`` that has it whole."""
    if not folders_:
        return None

    def take(destination: Path) -> bool:
        for folder in folders_:
            source = folder / name
            if source.is_file() and good(source):
                with source.open("rb") as stream:
                    _put(destination, lambda output: shutil.copyfileobj(stream, output, 1024 * 1024))
                _say(f"{name}: taken from {source}, nothing to fetch; kept as {destination}")
                return True
        return False
    return take


__all__ = ["KINDS", "Records", "StartFile", "StartFileUnavailable", "fetch", "offline", "wanted", "watch"]

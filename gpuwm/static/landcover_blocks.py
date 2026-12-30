"""Land cover by window: a domain loads its own blocks, not the whole file.

THE BREAKAGE (28 Dec 2026): the first nest at 600 m or finer on a computer
waited 20 to 30 minutes for the 2.28 GB land-cover file, of which a domain of
207 x 270 km uses 182 blocks, 2.4 MB.

The file is a tiled GeoTIFF: blocks of 256 x 256 cells, and an index that
says where each block lies.  The publisher answers requests for parts of the
file, so this module asks for the index rows and the blocks one footprint
needs and keeps both in the cache; the next domain in the region asks only
for what is missing.  The window itself is cut by the same step that cuts it
from the whole file (:func:`gpuwm.static.highres_fetch.derive_landcover_window`),
out of a small file with the same grid that holds these blocks alone, so the
model gets the same words.

What takes the place of the whole file's checksum:

* the index rows are checked against SHA-256 sums taken from the pinned file
  (``landcover-blocks.v1.json``), so the place and length of every block are
  the pinned file's;
* every answer must name the pinned file's size and exactly the bytes that
  were asked for, and hold all of them; the MD5 the publisher states for the
  file, where it states one, must be the pinned one;
* every block must be the pinned file's: the first two bytes of its SHA-256
  are compared with those taken from the pinned file
  (``landcover-block-sums.v1.json``).  LZW carries no sum of its own, so a
  block changed on the way could decode to other classes.  One that differs
  is asked for once more, then its address is given up;
* every block must decode to 65,536 cells of the source's own classes before
  a window is kept.  Blocks that do not are thrown away and read once more.

A child that follows something (``gpuwm downscale --follow``) says where it
will go (:func:`gpuwm.static.highres_fetch.soil_areas`): its first segment
loads the blocks of all its places, and the later ones ask for nothing.

The receipt says which bytes came from where and that the file as a whole was
not checked.  Whatever stops this road (no partial answers, another file at
the address) leaves the whole file, as before, and one line says its size.
Two cases stop with a refusal that names what is missing: hosts that leave
every request without an answer, which would not send 2.28 GB either, and a
following child whose forecast has begun, which does not wait for them.  A
complete file already in the cache (``gpuwm fetch --prefetch CONFIG`` puts it there),
a copy named in ``GPUWM_STATIC_MIRRORS`` and
``GPUWM_LANDCOVER_WHOLE=1`` (a computer that will prepare new regions without
a connection) use the whole file too.
"""

from __future__ import annotations

import base64
import hashlib
import http.client
import json
import math
import os
import re
import secrets
import shutil
import sys
import threading
import time
import urllib.parse
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from gpuwm import fetch_endpoints, fetch_guard
from gpuwm.moving_publication import foreground_only

from . import highres_fetch as hf
from . import kept_connections

TABLE_PATH = (Path(__file__).resolve().parents[1] / "data" / "static_sources"
              / "landcover-blocks.v1.json")
TABLE_SCHEMA = "gpuwm-landcover-blocks-v1"
SUMS_PATH = TABLE_PATH.with_name("landcover-block-sums.v1.json")
SUMS_SCHEMA = "gpuwm-landcover-block-sums-v1"
#: The bytes kept of each block's SHA-256: 0.6 MB in the wheel for 941,166
#: blocks.  A changed block passes them once in 65,536 times.
SUM_BYTES = 2

#: Set to 1 to load the whole file as before.
WHOLE_ENV = "GPUWM_LANDCOVER_WHOLE"

#: Requests at once.  The publisher refused a 16-stream fetch and serves
#: four (``pinned-files.v1.toml``).
READS_AT_ONCE = 4
#: What a block over land takes, for a sentence before the index is read.
LAND_BLOCK_BYTES = 13_000
#: Times one part is asked for before its address is given up.
READ_ATTEMPTS = 3
#: The seconds an answer may stand still, try by try, before the next host is
#: asked.  With 60 s, three tries and then the whole file from the same hosts,
#: a line that never answered stopped a run after 13.6 minutes (29 Dec 2026).
STILL_S = (15.0, 40.0)
#: The seconds each host that stood still gets once more when no other is
#: left: a slow line that lives does not end a run.
LAST_STILL_S = 100.0
#: The same for the headers alone, which are asked for once.
HEAD_STILL_S = 60.0
#: The seconds a connection may take to open, at most.
CONNECT_S = 20.0
#: The longest pause a publisher may ask for and get.  Zenodo counts requests
#: by the minute and asks for up to 60 s.
READ_WAIT_LIMIT_S = 90.0
#: Above this many requests, or half the file, the whole file is loaded.
MOST_READS = 400

#: The first code of an LZW block clears the decoder's table: nine bits,
#: 256.  Every one of the pinned file's 941,166 blocks begins so.
_BLOCK_START = 0x80

_PIECE_NAME = re.compile(r"r(\d{4})_c(\d{4})-(\d{4})\.bin$")


@dataclass(frozen=True)
class BlockTable:
    """Where the blocks of one pinned GeoTIFF lie."""

    id: str
    bytes: int
    sha256: str
    md5: str
    width: int
    height: int
    block: int
    across: int
    down: int
    west: float
    north: float
    step_lon: float
    step_lat: float
    counts_at: int
    offsets_at: int
    #: The bytes before the index (header and tags) and those after it (the
    #: grid's place on the globe), as they stand in the file.
    head: bytes
    tail: bytes
    index_row_sha256: tuple[str, ...]

    def spans(self, bbox) -> list[tuple[int, int, int]]:
        """``(row, first column, last column)`` of the blocks a window over
        ``bbox`` touches, one cell wider than the window step reads."""
        margin_lon, margin_lat = hf.margin_degrees(bbox.lat_min, bbox.lat_max, 2000.0)
        left = math.floor((bbox.lon_min - margin_lon - self.west) / self.step_lon) - 1
        right = math.ceil((bbox.lon_max + margin_lon - self.west) / self.step_lon) + 1
        top = math.floor((self.north - bbox.lat_max - margin_lat) / self.step_lat) - 1
        bottom = math.ceil((self.north - bbox.lat_min + margin_lat) / self.step_lat) + 1
        left, right = max(left, 0), min(right, self.width)
        top, bottom = max(top, 0), min(bottom, self.height)
        if left >= right or top >= bottom:
            return []       # the window step says that it lies outside
        return [(row, left // self.block, (right - 1) // self.block)
                for row in range(top // self.block, (bottom - 1) // self.block + 1)]


@lru_cache(maxsize=None)
def block_tables(path: Path = TABLE_PATH) -> dict[str, BlockTable]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if raw.get("schema") != TABLE_SCHEMA:
        raise ValueError(f"{path}: schema is {raw.get('schema')!r}, expected {TABLE_SCHEMA!r}")
    tables = {}
    for row in raw["files"]:
        row = dict(row)
        table = BlockTable(
            head=base64.b64decode(row.pop("head_base64")),
            tail=base64.b64decode(row.pop("tail_base64")),
            index_row_sha256=tuple(row.pop("index_row_sha256")), **row)
        if (len(table.index_row_sha256) != table.down or len(table.head) != table.counts_at
                or table.counts_at + 4 * table.across * table.down != table.offsets_at):
            raise ValueError(f"{path}: the row {table.id!r} does not fit together")
        tables[table.id] = table
    return tables


@lru_cache(maxsize=None)
def block_sums(table: BlockTable) -> bytes:
    """:data:`SUM_BYTES` of the SHA-256 of every block of ``table``'s file,
    in the order of its index."""
    raw = json.loads(SUMS_PATH.read_text(encoding="utf-8"))
    if raw.get("schema") != SUMS_SCHEMA:
        raise ValueError(f"{SUMS_PATH}: schema is {raw.get('schema')!r}, expected {SUMS_SCHEMA!r}")
    for row in raw["files"]:
        if row["sha256"] == table.sha256:
            sums = zlib.decompress(base64.b64decode("".join(row["sums"])))
            if row["sum_bytes"] != SUM_BYTES or len(sums) != SUM_BYTES * table.across * table.down:
                raise ValueError(f"{SUMS_PATH}: the row {row['id']!r} does not fit {table.id!r}")
            return sums
    raise ValueError(f"{SUMS_PATH}: no sums for the file with SHA-256 {table.sha256}")


def _wrong_block(table: BlockTable, row: int, first: int, body: bytes, lengths) -> int | None:
    """The first column whose block in ``body`` (neighbours from column
    ``first`` on) is not the pinned file's."""
    sums, at, view = block_sums(table), 0, memoryview(body)
    for column, length in enumerate(lengths, first):
        place = SUM_BYTES * (row * table.across + column)
        told = hashlib.sha256(view[at:at + int(length)]).digest()[:SUM_BYTES]
        if told != sums[place:place + SUM_BYTES]:
            return column
        at += int(length)
    return None


def block_table_for(source) -> BlockTable | None:
    """The table of ``source``'s file, or None when none was written for
    exactly the bytes its row pins."""
    if source.fetch != "whole-geotiff":
        return None
    table = block_tables().get(source.source_id)
    if table is None or (table.bytes, table.sha256, table.md5) != (
            source.pinned_bytes, source.pinned_sha256, source.pinned_md5):
        return None
    return table


class NotByWindow(RuntimeError):
    """The file cannot be read in parts here; the text says why."""


class _Refused(RuntimeError):
    """One address does not serve parts of the pinned file."""


@dataclass
class LandcoverRead:
    """One footprint's window and where its blocks came from."""

    window: "hf.FetchedFile | None"
    #: Why the footprint has no window (it lies outside the raster).
    outside: str | None
    downloads: list[dict] = field(default_factory=list)
    raster: dict = field(default_factory=dict)
    bytes_moved: int = 0
    requests: int = 0


def _say(text: str) -> None:
    print(f"[static.highres] land cover: {text}", file=sys.stderr, flush=True)


def _stood_still(error: BaseException) -> bool:
    return isinstance(getattr(error, "reason", error), TimeoutError)


def _open_part(url: str, offset: int, length: int, still: float, *, method: str = "GET"):
    return kept_connections.open_range(url, offset, length, method=method, timeout=still,
                                       connect_timeout=min(still, CONNECT_S))


class _Publisher:
    """The file at the first of its addresses that serves parts of it."""

    def __init__(self, source, table: BlockTable, urlopen):
        self.table = table
        self.addresses = [item.url for item in hf._pinned_row_of(source).sources]
        # An opener handed in answers for parts and keeps its own time; whether
        # it can be asked for headers alone is its own business.
        self.opener = _open_part if urlopen is None else (
            lambda url, offset, length, _still: urlopen(url, offset, length))
        self.head = (lambda url: _open_part(url, 0, 0, HEAD_STILL_S, method="HEAD")
                     ) if urlopen is None else getattr(urlopen, "head", None)
        self.version: dict = {}
        self.said: dict[str, str] = {}
        #: What the blocks not here yet are, for a refusal.
        self.lacking = ""
        #: Whether the last round is on, for the addresses that stood still.
        self.last = False
        self._slow: list[str] = []
        self._answered = False
        self.requests = self.bytes = 0
        self._not_before = 0.0
        self._lock = threading.RLock()

    def _address(self) -> str:
        return self._turn()[0]

    def _turn(self) -> tuple[str, bool]:
        """The address to ask, and whether this is the last round."""
        with self._lock:
            if not self.addresses:
                raise NotByWindow("; ".join(f"{host}: {why}" for host, why in self.said.items())
                                  or "no address is known")
            return self.addresses[0], self.last

    def serves(self, url: str) -> bool:
        with self._lock:
            return url in self.addresses

    @property
    def silent(self) -> bool:
        """Whether the addresses were given up for want of an answer, and one
        of them after standing still for as long as it may: the whole file
        from the same hosts would only take longer to fail."""
        with self._lock:
            return bool(self._slow) and not self._answered and not self.addresses

    def drop(self, url: str, error: BaseException, last: bool | None = None) -> None:
        """Stop asking ``url`` (and, when the host could not be reached at
        all, its other addresses on that host).  ``last``: the round it was
        asked in, when it did not answer."""
        with self._lock:
            if url not in self.addresses or last not in (None, self.last):
                return
            host = urllib.parse.urlsplit(url).netloc
            answered = isinstance(error, (_Refused, hf.SourceAbsent)) or hasattr(error, "code")
            self._answered |= answered or isinstance(error, http.client.IncompleteRead)
            if _stood_still(error) and not self.last:
                self._slow.append(url)
            self.addresses = [other for other in self.addresses if other != url and (
                answered or urllib.parse.urlsplit(other).netloc != host)]
            reason = (str(error) if isinstance(error, (_Refused, hf.SourceAbsent))
                      else hf._network_reason(error))
            self.said[host] = reason
            if not self.addresses and self._slow and not self.last:
                self.addresses, self.last = list(self._slow), True
                _say(f"no answer within {STILL_S[-1]:.0f} s; the line may be slow: waiting up to "
                     f"{LAST_STILL_S:.0f} s for " + " and then for ".join(
                         urllib.parse.urlsplit(one).netloc for one in self.addresses) + " before giving up")

    def _pace(self) -> None:
        with self._lock:
            pause = self._not_before - time.monotonic()
        if pause > 0:
            hf._sleep(min(pause, READ_WAIT_LIMIT_S))

    def _heed(self, headers) -> None:
        """Wait out the minute of a host that counts requests when nearly
        all of them are used, rather than be refused for the next."""
        try:
            left = int(headers.get("X-RateLimit-Remaining"))
            pause = float(headers.get("Retry-After"))
        except (AttributeError, TypeError, ValueError):
            return
        if left <= READS_AT_ONCE and 0 < pause <= READ_WAIT_LIMIT_S:
            with self._lock:
                if self._not_before <= time.monotonic():
                    _say(f"the publisher asks for a pause of {pause:.0f} s")
                self._not_before = max(self._not_before, time.monotonic() + pause)

    def _body(self, url: str, offset: int, length: int, still: float) -> bytes:
        with self._lock:
            self.requests += 1
        response = self.opener(url, offset, length, still)
        with response:
            status = int(getattr(response, "status", 200) or 200)
            headers = getattr(response, "headers", None) or {}
            if status != 206:
                # The body would be all 2.28 GB: it is not read.
                raise _Refused(f"it answers a request for part of the file with HTTP {status}")
            told = str(headers.get("Content-Range", "") or "")
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", told)
            if match is not None and int(match.group(3)) != self.table.bytes:
                raise _Refused(f"the file there holds {int(match.group(3)):,} bytes, the "
                               f"pinned one {self.table.bytes:,}")
            if match is None or (int(match.group(1)), int(match.group(2))) != (
                    offset, offset + length - 1):
                raise _Refused(f"it answered bytes {offset}-{offset + length - 1} with "
                               f"Content-Range {told!r}")
            parts, got = [], 0
            while got <= length:
                part = response.read(hf._CHUNK)
                if not part:
                    break
                parts.append(part)
                got += len(part)
        with self._lock:
            self.bytes += got
        if got < length:
            raise http.client.IncompleteRead(b"", length - got)
        if got > length:
            raise _Refused(f"it sent more than the {length} bytes asked for")
        self._heed(headers)
        return b"".join(parts)

    def read(self, offset: int, length: int) -> tuple[str, bytes]:
        """``(address, bytes)`` of one part, from the first address that
        gives it."""
        while True:
            url, last = self._turn()
            for attempt in range(1, READ_ATTEMPTS + 1):
                self._pace()
                still = LAST_STILL_S if last else STILL_S[min(attempt, len(STILL_S)) - 1]
                try:
                    return url, self._body(url, offset, length, still)
                except Exception as error:  # noqa: BLE001 - the whole file is the way out
                    delay = None if isinstance(error, _Refused) else fetch_endpoints.retry_delay(
                        error, attempt, wait_limit_s=READ_WAIT_LIMIT_S)
                    tries = READ_ATTEMPTS if not _stood_still(error) else 1 if last else len(STILL_S)
                    if delay is None or attempt >= tries:
                        self.drop(url, error, last)
                        break
                    _say(f"{hf._network_reason(error)}; asking again in {delay:g} s "
                         f"(attempt {attempt + 1} of {tries})")
                    hf._sleep(delay)

    def check_version(self) -> None:
        """Ask what file the address holds now.  Another MD5 or size than
        the pin's gives the address up; no statement decides nothing."""
        if self.head is None:
            return
        url = self._address()
        try:
            with self.head(url) as answer:
                headers = answer.headers
                etag = str(headers.get("ETag") or "")
                stated = re.search(r"(?<![0-9a-f])[0-9a-f]{32}(?![0-9a-f])",
                                   f"{etag} {headers.get('Content-MD5') or ''}")
                size = int(headers.get("Content-Length") or 0)
        except Exception:  # noqa: BLE001 - a host may refuse HEAD and serve parts
            return
        with self._lock:
            self.version = {
                "url": url, "etag": etag or None, "bytes": size or None,
                "last_modified": headers.get("Last-Modified"),
                "md5": stated.group(0) if stated else None,
                "md5_is_the_pinned_one": (stated.group(0) == self.table.md5) if stated else None}
        if stated and stated.group(0) != self.table.md5:
            self.drop(url, _Refused(f"the file there has MD5 {stated.group(0)}, the pinned one "
                                    f"{self.table.md5}"))
        elif size and size != self.table.bytes:
            self.drop(url, _Refused(f"the file there holds {size:,} bytes, the pinned one "
                                    f"{self.table.bytes:,}"))


# ---------------------------------------------------------------------------
# The index
# ---------------------------------------------------------------------------

def _index_path(cache: Path, row: int) -> Path:
    return cache / "index" / f"r{row:04d}.bin"


def _index_row(table: BlockTable, cache: Path, row: int):
    """``(offsets, lengths)`` of one block row out of the cache, or None."""
    try:
        raw = _index_path(cache, row).read_bytes()
    except OSError:
        return None
    if hashlib.sha256(raw).hexdigest() != table.index_row_sha256[row]:
        return None         # cut off or damaged: read again
    return (np.frombuffer(raw, "<u8", table.across),
            np.frombuffer(raw, "<u4", table.across, 8 * table.across))


def _runs(values) -> list[tuple[int, int]]:
    """Ascending whole numbers as ``(first, last)`` stretches."""
    out: list[list[int]] = []
    for value in values:
        if out and value == out[-1][1] + 1:
            out[-1][1] = value
        else:
            out.append([value, value])
    return [(first, last) for first, last in out]


def _index_rows(table: BlockTable, rows, cache: Path, publisher: _Publisher, pool) -> dict:
    """The index of the block rows ``rows``, read where the cache lacks it."""
    have = {row: _index_row(table, cache, row) for row in rows}
    if all(entry is not None for entry in have.values()):
        return have
    with hf._one_writer(cache / "index" / "rows"):
        # Another preparation may have read them while this one waited.
        have = {row: entry if entry is not None else _index_row(table, cache, row)
                for row, entry in have.items()}
        while missing := [row for row, entry in have.items() if entry is None]:
            for first, last in _runs(missing):
                count = (last - first + 1) * table.across
                answers = list(pool.map(lambda ask: publisher.read(*ask), (
                    (table.offsets_at + 8 * first * table.across, 8 * count),
                    (table.counts_at + 4 * first * table.across, 4 * count))))
                offsets, lengths = (body for _, body in answers)
                for row in range(first, last + 1):
                    at = (row - first) * table.across
                    raw = (offsets[8 * at:8 * (at + table.across)]
                           + lengths[4 * at:4 * (at + table.across)])
                    if hashlib.sha256(raw).hexdigest() != table.index_row_sha256[row]:
                        for url in {url for url, _ in answers}:
                            publisher.drop(url, _Refused(
                                "its block index is not the pinned file's"))
                        break
                    path = _index_path(cache, row)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    fetch_guard.atomic_write_bytes(path, raw, tag="index")
                    have[row] = _index_row(table, cache, row)
    return have


# ---------------------------------------------------------------------------
# The blocks
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _Piece:
    """Neighbouring blocks of one row, one after another in one file."""

    row: int
    first: int
    last: int
    file: "hf.FetchedFile"

    def receipt(self) -> dict:
        return {**self.file.receipt(), "block_row": self.row,
                "block_columns": [self.first, self.last]}


def _pieces_on_disk(cache: Path) -> dict[int, list]:
    found: dict[int, list] = {}
    try:
        names = sorted(os.listdir(cache))
    except OSError:
        return found
    for name in names:
        match = _PIECE_NAME.fullmatch(name)
        if match is not None:
            row, first, last = (int(part) for part in match.groups())
            found.setdefault(row, []).append((first, last, cache / name))
    return found


def _piece_at(path: Path, row: int, first: int, last: int, lengths) -> _Piece | None:
    hit = hf._cache_hit(path, "")
    if hit is None or hit.bytes != int(lengths[first:last + 1].sum(dtype="u8")):
        return None
    return _Piece(row, first, last, hit)


def _plan(table: BlockTable, spans, index: dict, cache: Path):
    """``(pieces in the cache, stretches to read)`` for ``spans``."""
    on_disk, pieces, wanted = _pieces_on_disk(cache), [], []
    for row, first, last in spans:
        offsets, lengths = index[row]
        lacking = set(range(first, last + 1))
        for a, b, path in sorted(on_disk.get(row, ()), key=lambda item: item[0] - item[1]):
            if lacking.isdisjoint(range(a, b + 1)) or b >= table.across:
                continue
            piece = _piece_at(path, row, a, b, lengths)
            if piece is not None:
                pieces.append(piece)
                lacking.difference_update(range(a, b + 1))
        for a, b in _runs(sorted(lacking)):
            # One request takes blocks that follow each other in the file.
            start = a
            for column in range(a, b + 1):
                if column == b or offsets[column] + lengths[column] != offsets[column + 1]:
                    wanted.append((row, start, column))
                    start = column + 1
    return pieces, wanted


def _load_piece(table: BlockTable, stretch, index: dict, cache: Path,
                publisher: _Publisher, version) -> _Piece:
    row, first, last = stretch
    offsets, lengths = index[row]
    offset, length = int(offsets[first]), int(lengths[first:last + 1].sum(dtype="u8"))
    path = cache / f"r{row:04d}_c{first:04d}-{last:04d}.bin"
    with hf._one_writer(path):
        piece = _piece_at(path, row, first, last, lengths)
        if piece is not None:       # another preparation read it meanwhile
            return piece
        doubted = None
        while True:
            url, body = publisher.read(offset, length)
            version.result()        # asked beside the first parts
            if not publisher.serves(url):
                continue            # it holds another file now
            starts = (offsets[first:last + 1] - offsets[first]).astype("i8")
            data = np.frombuffer(body, "u1")
            if (data[starts] == _BLOCK_START).all():
                wrong = _wrong_block(table, row, first, body, lengths[first:last + 1])
                if wrong is None:
                    break
                if doubted != url:      # damaged on the way, it may be
                    doubted = url
                    _say(f"the block in row {row}, column {wrong} did not come as it was "
                         "published; asking for it once more")
                    continue
            publisher.drop(url, _Refused("it sent bytes that are not the file's blocks"))
        partial = hf._new_partial(path)
        try:
            partial.write_bytes(body)
            file = hf._publish_partial(partial, path, expected_bytes=length,
                                       url=f"{url}#bytes={offset}-{offset + length - 1}")
        finally:
            partial.unlink(missing_ok=True)
        return _Piece(row, first, last, file)


def _forget(pieces) -> None:
    for piece in pieces:
        hf._sidecar(piece.file.path).unlink(missing_ok=True)
        Path(piece.file.path).unlink(missing_ok=True)


def _write_small_file(table: BlockTable, spans, pieces, index: dict, path: Path) -> None:
    """A GeoTIFF with the published file's grid and only these blocks in it.

    A block it does not hold points past its end, so a read of one fails
    instead of passing for open sea.
    """
    total = table.across * table.down
    offsets = np.full(total, 1 << 40, "<u8")
    lengths = np.ones(total, "<u4")
    at = len(table.head) + 12 * total + len(table.tail)
    wanted = {row: (first, last) for row, first, last in spans}
    bodies = []
    for piece in pieces:
        first, last = wanted[piece.row]
        body = Path(piece.file.path).read_bytes()
        sizes = index[piece.row][1][piece.first:piece.last + 1].astype("u8")
        if len(body) != int(sizes.sum()):
            raise FileNotFoundError(f"{piece.file.path} changed while it was read")
        wrong = _wrong_block(table, piece.row, piece.first, body, sizes)
        if wrong is not None:
            raise ValueError(f"the block in row {piece.row}, column {wrong} is not the published one")
        here = slice(piece.row * table.across + piece.first,
                     piece.row * table.across + piece.last + 1)
        offsets[here] = at + np.concatenate(([0], np.cumsum(sizes[:-1]))).astype("u8")
        lengths[here] = sizes
        bodies.append(body)
        at += len(body)
    with path.open("xb") as stream:
        for part in (table.head, lengths.tobytes(), offsets.tobytes(), table.tail, *bodies):
            stream.write(part)


# ---------------------------------------------------------------------------
# The road
# ---------------------------------------------------------------------------

def _whole_file_instead(source, table, cache_root: Path) -> bool:
    if table is None or os.environ.get(WHOLE_ENV, "").strip() not in ("", "0"):
        return True
    from gpuwm import pinned_fetch
    if pinned_fetch.mirror_sources(source.file_name):
        return True
    try:
        path = Path(cache_root) / source.cache_dir / source.file_name
        return path.stat().st_size == source.pinned_bytes
    except OSError:
        return False


def _raster_receipt(source, table: BlockTable, cache: Path, audit: dict | None,
                    cache_hit: bool) -> dict:
    """What stands where the whole raster's receipt stood: its SHA-256 was
    not computed, and the receipt does not say it was."""
    return {"path": str(cache.resolve()), "url": source.url, "sha256": None,
            "bytes": table.bytes, "fetched_utc": "", "cache_hit": cache_hit,
            "read": "blocks", "published_sha256": table.sha256,
            "published_md5": table.md5, "whole_file_checked": False,
            "blocks": (audit or {}).get("read_by_blocks")}


def _all_spans(table: BlockTable, boxes) -> list[tuple[int, int, int]]:
    """The blocks windows over all of ``boxes`` touch, each once."""
    columns: dict[int, set] = {}
    for box in boxes:
        for row, first, last in table.spans(box):
            columns.setdefault(row, set()).update(range(first, last + 1))
    return [(row, first, last) for row in sorted(columns) for first, last in _runs(sorted(columns[row]))]


def _all_here(table: BlockTable, spans, cache: Path) -> bool:
    index = {row: _index_row(table, cache, row) for row, _, _ in spans}
    return all(entry is not None for entry in index.values()) and not _plan(table, spans, index, cache)[1]


def _load_path(source, table: BlockTable, bbox, cache: Path, publisher: _Publisher) -> None:
    """Every block a following child will need, before its forecast begins:
    after that a slow line is a wait in the middle of it, and a broken one
    its end.

    Asked for with some spare ground, and only when the places themselves
    lack a block: a path prepared before runs without a connection.
    """
    places = [] if hf.forecast_begun() else hf.places_to_come()
    if not places or _all_here(table, _all_spans(table, [needed for needed, _ in places]), cache):
        return
    _load_blocks(source, table, _all_spans(table, [bbox, *(wide for _, wide in places)]), cache, publisher,
                 "the path of this nest")


def _load_blocks(source, table: BlockTable, spans, cache: Path, publisher: _Publisher,
                 whose: str = "this domain"):
    """``(pieces, index)`` that hold every block of ``spans``."""
    if not spans:
        return [], {}
    blocks = sum(b - a + 1 for _, a, b in spans)
    publisher.lacking = f"about {blocks * LAND_BLOCK_BYTES / 1e6:.1f} MB (the {blocks} blocks {whose} covers)"
    with ThreadPoolExecutor(READS_AT_ONCE, thread_name_prefix="landcover-blocks") as pool:
        rows = [row for row, _, _ in spans]
        version = None
        if any(_index_row(table, cache, row) is None for row in rows):
            foreground_only()
            version = pool.submit(publisher.check_version)
        index = _index_rows(table, rows, cache, publisher, pool)
        pieces, wanted = _plan(table, spans, index, cache)
        if not wanted:
            return pieces, index
        foreground_only()   # before it says that it downloads
        size = sum(int(index[row][1][a:b + 1].sum(dtype="u8")) for row, a, b in wanted)
        blocks = sum(b - a + 1 for _, a, b in wanted)
        lacks = "covers" if not pieces else "still lacks"
        publisher.lacking = f"{size / 1e6:.1f} MB (the {blocks} blocks {whose} {lacks})"
        if len(wanted) > MOST_READS or 2 * size > table.bytes:
            raise NotByWindow(f"this area needs {size / 1e6:,.0f} MB of it in "
                              f"{len(wanted)} requests")
        _say(f"downloading {size / 1e6:.1f} MB, the {blocks} blocks of {source.file_name} "
             f"({table.bytes / 1e6:,.0f} MB) {whose} {lacks}, in {len(wanted)} requests "
             f"from {urllib.parse.urlsplit(publisher._address()).netloc}"
             "; kept for later runs")
        version = version or pool.submit(publisher.check_version)
        futures = [pool.submit(_load_piece, table, stretch, index, cache, publisher, version)
                   for stretch in wanted]
        try:
            return pieces + [future.result() for future in futures], index
        except BaseException:
            for future in futures:
                future.cancel()
            raise


def read_landcover_window(source, bbox, cache_root: Path, *, urlopen=None
                          ) -> LandcoverRead | None:
    """``bbox``'s land-cover window out of the blocks it covers.

    None means that the whole file is the way: it is here already, it was
    asked for, no block table was written for this source, or the publisher
    does not serve parts of the pinned file now (said in one line).

    :class:`~gpuwm.static.highres_fetch.HighresFetchRefusal` where the whole
    file is no way out: no host answers, or a following child's forecast has
    begun and would stand still for it.
    """
    table = block_table_for(source)
    if _whole_file_instead(source, table, cache_root):
        return None
    publisher = _Publisher(source, table, urlopen)
    try:
        return _read(source, table, bbox, Path(cache_root), publisher)
    except fetch_guard.FetchLockBusy as busy:
        raise hf._lock_refusal(Path(cache_root) / source.cache_dir / "blocks", busy) from busy
    except NotByWindow as why:
        reason = str(why)
    except Exception as error:  # noqa: BLE001 - never worse than the whole file
        if isinstance(error, OSError) and not isinstance(error, hf._NETWORK_FAULTS):
            raise       # a cache that takes no small file takes no 2.28 GB one
        reason = f"{type(error).__name__}: {error}"
    foreground_only()   # a segment prepared ahead loads nothing: the segment itself reads by window
    size = f"{table.bytes / 1e9:.2f} GB"
    if not (hf.forecast_begun() or publisher.silent):
        _say(f"{source.file_name} is not read by window ({reason}); the whole file is loaded instead: "
             f"{size}, once, kept for later runs")
        return None
    folder = Path(cache_root) / source.cache_dir / "blocks"
    raise hf.HighresFetchRefusal(
        f"[static.highres] land cover: {publisher.lacking or 'a part'} of {source.file_name} did not come "
        f"({reason}).  The whole file, {size}, " + (
            "is not loaded in the middle of a forecast" if hf.forecast_begun() else
            "was not asked for: it comes from the same hosts"),
        remedy=("remedy: check this computer's connection to the hosts named above; the blocks already here "
                f"stay in {folder} and are read from there"),
        folders=(folder,))


def _read(source, table: BlockTable, bbox, cache_root: Path, publisher: _Publisher) -> LandcoverRead:
    cache = cache_root / source.cache_dir / "blocks"
    _load_path(source, table, bbox, cache, publisher)
    # The window carries the whole file's identity: the same words come out
    # of either road, and a domain prepared on one is found by the other.
    raster = hf.FetchedFile(path=cache / source.file_name, url=source.url, sha256=table.sha256,
                            bytes=table.bytes, fetched_utc="", cache_hit=True)
    window_path = hf.landcover_window_path(raster, bbox, cache_root)
    window = hf._cache_hit(window_path, "")
    if window is not None and hf._landcover_audit_path(window_path).is_file():
        audit = hf.landcover_window_audit(window)
        return LandcoverRead(window, None,
                             raster=_raster_receipt(source, table, cache, audit, True),
                             bytes_moved=publisher.bytes, requests=publisher.requests)

    spans = table.spans(bbox)
    classes = {int(value) for value in source.crosswalk}
    if source.nodata is not None:
        classes.add(int(source.nodata))
    damaged = ""
    for _ in range(2):
        pieces, index = _load_blocks(source, table, spans, cache, publisher)
        staging = cache_root / "derived" / f"blocks.partial-{os.getpid()}-{secrets.token_hex(6)}"
        staging.mkdir(parents=True)
        try:
            small = staging / source.file_name
            _write_small_file(table, spans, pieces, index, small)
            moved = [piece for piece in pieces if not piece.file.cache_hit]
            record = {
                "file": source.file_name, "file_bytes": table.bytes,
                "published_sha256": table.sha256, "whole_file_checked": False,
                "checked": ["index rows against sums taken from the pinned file",
                            "size of the file at the address", "length of every answer",
                            "two bytes of the SHA-256 of every block against the pinned file's",
                            "decoding of every block", "classes of every cell"],
                "publisher": publisher.version or None,
                "blocks": sum(last - first + 1 for _, first, last in spans),
                "pieces": [{"block_row": piece.row, "block_columns": [piece.first, piece.last],
                            "url": piece.file.url, "sha256": piece.file.sha256,
                            "fetched_utc": piece.file.fetched_utc} for piece in pieces]}
            result = LandcoverRead(
                None, None, downloads=[piece.receipt() for piece in pieces],
                raster=_raster_receipt(source, table, cache, {"read_by_blocks": record}, not moved),
                bytes_moved=publisher.bytes, requests=publisher.requests)
            try:
                result.window = hf.derive_landcover_window(
                    replace(raster, path=small), bbox, cache_root,
                    read_by_blocks=record, classes=classes)
            except hf.CoverageError as outside:
                result.outside = str(outside).replace(str(small), source.file_name)
            return result
        except FileNotFoundError:
            continue        # another preparation threw a damaged piece away
        except ValueError as error:
            # A block that does not decode, or that holds what the source
            # never publishes, is not kept.
            damaged = f"{type(error).__name__}: {error}"
            _say(f"the blocks read for this domain are damaged ({damaged}); they are thrown away")
            _forget(pieces)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
    raise NotByWindow(f"its blocks were damaged twice: {damaged or 'they went away'}")


__all__ = ["BlockTable", "LandcoverRead", "NotByWindow", "READS_AT_ONCE", "SUMS_PATH", "TABLE_PATH",
           "WHOLE_ENV", "block_sums", "block_table_for", "block_tables", "read_landcover_window"]

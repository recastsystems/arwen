"""Land cover from a map service: a domain asks for its own window.

THE BREAKAGE (29 Dec 2026): ``landcover_source = "annual-nlcd"`` loaded the
whole United States for one year, 1.4 GB and as much again unpacked, over one
connection that carried 0.1 MB/s: hours, for a nest that covers 11 MB of it.
The published file is one zip, so its blocks cannot be read one by one as
:mod:`gpuwm.static.landcover_blocks` reads the world map's.

The publisher also runs a map service (WCS) over the same maps.  This module
asks it for the cells under one footprint, keeps the answers as they came,
and hands them to the step that cuts the window from the whole file
(:func:`gpuwm.static.highres_fetch.derive_landcover_window`).  Asked for on
the map's own 30 m cells, the service sends the published cells: nothing is
resampled, and the model gets the same words as from the whole file.

* The answer is a plain GeoTIFF.  Its own coordinates are the request's,
  a projection on another ellipsoid that is off by less than a millimetre a
  cell; the file the window is cut from says where the cells lie in the
  published file's own words instead.  The cells are copied, never read, here.
* An answer is used only when it is a GeoTIFF of exactly the cells that were
  asked for, at the place that was asked for, and holds the collection's own
  classes.  The service states no checksum; the receipt says so, and gives the
  request and the SHA-256 of what came.
* One request at a time, over all preparations that share a cache, and a
  pause between two of them.
* A domain too large for one request gets its cells in several.  A
  preparation that was stopped finds the windows it had, and asks for the
  rest.
* Windows in the cache serve every domain that lies in them, in one or in
  several together, and a child that follows something asks for the ground of
  its whole path at once (:func:`gpuwm.static.highres_fetch.soil_areas`).
* A service that refuses or stalls ends the preparation with a plain
  sentence.  No other map is put in its place.

The whole map is loaded only when somebody asks for it
(``GPUWM_LANDCOVER_WHOLE=1``), when it lies in the cache already, or when a
domain's windows would come to more than it.
"""

from __future__ import annotations

import hashlib
import http.client
import math
import os
import re
import secrets
import shutil
import struct
import sys
import time
import urllib.parse
from dataclasses import replace
from itertools import accumulate, groupby
from pathlib import Path

import numpy as np

from gpuwm import fetch_endpoints, fetch_guard
from gpuwm.moving_publication import foreground_only

from . import highres_fetch as hf
from .landcover_blocks import WHOLE_ENV, LandcoverRead

# What is asked of the service.  Its capabilities state no fees and no access
# constraints; neither they nor the publisher's page say anything about size,
# rate or automatic use (29 Dec 2026), so these three limits are this
# program's own.
#: The most cells one request asks for: 300 x 300 km at 30 m, 100 MB.
MOST_CELLS = 100_000_000
#: Seconds between one answer and the next request.
PAUSE_S = 2.0
#: Windows that come to as many bytes as this (one a cell) are not asked for;
#: it is what the whole map of one year takes as the publisher's zip.
WHOLE_MAP_BYTES = 1_400_000_000

#: Windows start and end on multiples of this many cells (7.7 km), so that a
#: nest moved a little finds the window of its last place, and windows can be
#: joined: it is the block size of the step that cuts windows.
ROUND_CELLS = 256
#: Cells added around what the cutting step reads.
SPARE_CELLS = 2
#: A window that is not here after this long, all attempts together, is given
#: up.
ANSWER_LIMIT_S = 1800.0

_NAME = re.compile(r"_c(\d+)-(\d+)_r(\d+)-(\d+)\.tif$")


class _Unusable(RuntimeError):
    """The service answered, and not with the window: worth asking again."""

    transient = True


class _TooSlow(RuntimeError):
    """The service answers, and too slowly to wait for."""


def _say(text: str) -> None:
    print(f"[static.highres] land cover: {text}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# Which cells
# ---------------------------------------------------------------------------

def albers(service, lon, lat):
    """``(x, y)`` in metres on the map's own Albers equal-area projection."""
    e2 = (2.0 - 1.0 / service.inverse_flattening) / service.inverse_flattening
    e = math.sqrt(e2)

    def q(sin):
        return (1.0 - e2) * (sin / (1.0 - e2 * sin * sin)
                             + np.arctanh(e * sin) / e)

    def m2(sin):
        return (1.0 - sin * sin) / (1.0 - e2 * sin * sin)

    south, north, middle = (math.sin(math.radians(value)) for value in
                            (*service.standard_parallels, service.origin_lat))
    n = (m2(south) - m2(north)) / (q(north) - q(south))
    c = m2(south) + n * q(south)

    def radius(sin):
        return service.semi_major_m * np.sqrt(c - n * q(sin)) / n

    rho = radius(np.sin(np.radians(np.asarray(lat, dtype=np.float64))))
    theta = n * np.radians(np.asarray(lon, dtype=np.float64) - service.origin_lon)
    return rho * np.sin(theta), radius(middle) - rho * np.cos(theta)


def _cells(service, bbox) -> tuple[int, int, int, int] | None:
    """``(first column, end column, first row, end row)`` that the cutting
    step may read for ``bbox``; None when the map has none of them."""
    lon, lat = np.meshgrid(np.linspace(bbox.lon_min, bbox.lon_max, 41),
                           np.linspace(bbox.lat_min, bbox.lat_max, 41))
    x, y = albers(service, lon, lat)
    margin = 2000.0     # metres; what derive_landcover_window adds
    edges = (math.floor((x.min() - margin - service.west) / service.cell_m) - SPARE_CELLS,
             math.ceil((x.max() + margin - service.west) / service.cell_m) + SPARE_CELLS,
             math.floor((service.north - y.max() - margin) / service.cell_m) - SPARE_CELLS,
             math.ceil((service.north - y.min() + margin) / service.cell_m) + SPARE_CELLS)
    return _on_the_map(service, edges)


def _on_the_map(service, cells):
    left, right, top, bottom = cells
    left, right = max(left, 0), min(right, service.columns)
    top, bottom = max(top, 0), min(bottom, service.rows)
    return None if left >= right or top >= bottom else (left, right, top, bottom)


def _rounded(service, cells):
    left, right, top, bottom = cells
    step = ROUND_CELLS
    return _on_the_map(service, (left // step * step, -(-right // step) * step,
                                 top // step * step, -(-bottom // step) * step))


def _size(cells) -> int:
    left, right, top, bottom = cells
    return (right - left) * (bottom - top)


def _holds(outer, inner) -> bool:
    return (outer[0] <= inner[0] and inner[1] <= outer[1]
            and outer[2] <= inner[2] and inner[3] <= outer[3])


def request_url(service, year: int, cells) -> str:
    left, right, top, bottom = cells
    return service.url.format(
        year=int(year), width=right - left, height=bottom - top,
        west=f"{service.west + left * service.cell_m:.0f}",
        east=f"{service.west + right * service.cell_m:.0f}",
        north=f"{service.north - top * service.cell_m:.0f}",
        south=f"{service.north - bottom * service.cell_m:.0f}")


# ---------------------------------------------------------------------------
# The answer
# ---------------------------------------------------------------------------

_TAG_TYPES = {1: "B", 2: "B", 3: "H", 4: "L", 12: "d"}


def _answer_tags(path: Path) -> dict[int, tuple]:
    """The tags of the first image of a classic TIFF, unread types left out."""
    with path.open("rb") as stream:
        head = stream.read(8)
        order = {b"II": "<", b"MM": ">"}.get(head[:2])
        if order is None or len(head) < 8 or struct.unpack(order + "H", head[2:4])[0] != 42:
            raise _Unusable("its answer is not a GeoTIFF")
        try:
            stream.seek(struct.unpack(order + "L", head[4:])[0])
            count, = struct.unpack(order + "H", stream.read(2))
            entries, tags = stream.read(12 * count), {}
            for at in range(0, 12 * count, 12):
                tag, kind, number = struct.unpack(order + "HHL", entries[at:at + 8])
                code = _TAG_TYPES.get(kind)
                if code is None:
                    continue
                size = number * struct.calcsize("=" + code)
                raw = entries[at + 8:at + 12]
                if size > 4:
                    stream.seek(struct.unpack(order + "L", raw)[0])
                    raw = stream.read(size)
                tags[tag] = struct.unpack(f"{order}{number}{code}", raw[:size])
        except struct.error as error:
            raise _Unusable("its GeoTIFF is cut off") from error
    return tags


def _check_answer(service, path: Path, cells) -> tuple[int, int, tuple, tuple]:
    """``(block width, block height, places, lengths)`` of an answer that
    holds exactly ``cells``."""
    left, right, top, bottom = cells
    width, height, tags = right - left, bottom - top, _answer_tags(path)

    def one(tag, default=None):
        return tags.get(tag, (default,))[0]

    if (one(256), one(257)) != (width, height):
        raise _Unusable(f"it sent {one(256)} x {one(257)} cells for {width} x {height}")
    if (one(258), one(259, 1), one(277, 1), one(284, 1)) != (8, 1, 1, 1):
        raise _Unusable("its GeoTIFF is not one plain band of 8 bits")
    across, down = one(322), one(323)
    places, lengths = tags.get(324, ()), tags.get(325, ())
    if not across or not down:
        raise _Unusable("its GeoTIFF is not laid out in blocks")
    count = -(-width // across) * -(-height // down)
    if (len(places) != count or len(lengths) != count or set(lengths) != {across * down}
            or min(places) < 8 or max(places) + across * down > path.stat().st_size):
        raise _Unusable("its GeoTIFF is cut off")
    # Where it says its cells lie: a corner and a step, in one of two forms.
    if len(tags.get(34264, ())) == 16:
        matrix = tags[34264]
        place = (matrix[0], -matrix[5], matrix[3], matrix[7])
    elif len(tags.get(33550, ())) >= 2 and len(tags.get(33922, ())) >= 6:
        step, tie = tags[33550], tags[33922]
        place = (step[0], step[1], tie[3] - tie[0] * step[0], tie[4] + tie[1] * step[1])
    else:
        raise _Unusable("its GeoTIFF does not say where it lies")
    wanted = (service.cell_m, service.cell_m, service.west + left * service.cell_m,
              service.north - top * service.cell_m)
    if any(abs(told - asked) > slack for told, asked, slack
           in zip(place, wanted, (1e-6, 1e-6, 1.0, 1.0), strict=True)):
        raise _Unusable(f"it sent the cells at {place[2]:.1f}, {place[3]:.1f} for those at "
                        f"{wanted[2]:.1f}, {wanted[3]:.1f}")
    return across, down, places, lengths


def _write_published_file(service, answer: Path, cells, target: Path) -> None:
    """One answer as a file of the published map."""
    across, down, places, lengths = _check_answer(service, answer, cells)
    _write_file(service, cells, (across, down),
                [(answer, *block) for block in zip(places, lengths, strict=True)], target)


def _write_file(service, cells, block, sources, target: Path, *, compression: int = 1,
                predictor: int = 1) -> None:
    """Blocks of ``cells``, each ``(file, place, length)`` and copied byte for
    byte, behind a header that gives their place as the published file does."""
    left, right, top, bottom = cells
    across, down = block
    lengths = tuple(length for _, _, length in sources)
    corner = (service.west + left * service.cell_m, service.north - top * service.cell_m)
    tags = [(256, "L", (right - left,)), (257, "L", (bottom - top,)), (258, "H", (8,)),
            (259, "H", (compression,)), (262, "H", (1,)), (277, "H", (1,)), (284, "H", (1,)),
            (317, "H", (predictor,)),
            (322, "H", (across,)), (323, "H", (down,)), (324, "L", (0,) * len(lengths)),
            (325, "L", lengths), (339, "H", (1,)),
            (33550, "d", (service.cell_m, service.cell_m, 0.0)),
            (33922, "d", (0.0, 0.0, 0.0, *corner, 0.0)),
            (34735, "H", service.geo_keys), (34736, "d", service.geo_doubles),
            (34737, "B", tuple(service.geo_text.encode("ascii") + b"\0")),
            (42113, "B", tuple(f"{service.nodata:g}".encode("ascii") + b"\0"))]
    kinds = {"B": 2, "H": 3, "L": 4, "d": 12}

    def header(first: int) -> bytes:
        entries, behind = b"", b""
        start = 8 + 2 + 12 * len(tags) + 4
        for tag, code, values in tags:
            if tag == 324:
                values = tuple(accumulate(lengths[:-1], initial=first))
            raw = struct.pack(f"<{len(values)}{code}", *values)
            if len(raw) > 4:
                place = struct.pack("<L", start + len(behind))
                behind += raw + b"\0" * (-len(raw) % 8)
            else:
                place = raw.ljust(4, b"\0")
            entries += struct.pack("<HHL", tag, kinds[code], len(values)) + place
        return (struct.pack("<2sHLH", b"II", 42, 8, len(tags)) + entries + b"\0" * 4 + behind)

    head = header(len(header(0)))
    with target.open("xb") as stream:
        stream.write(head)
        for path, blocks in groupby(sources, key=lambda source: source[0]):
            with path.open("rb") as source:
                for _, place, length in blocks:
                    source.seek(place)
                    stream.write(source.read(length))


def _said(body: bytes) -> str:
    """The sentence in a service's error page."""
    text = " ".join(re.sub(r"<[^>]*>", " ", body.decode("utf-8", "replace")).split())
    return text[:200] or "nothing"


def _receive(opener, url: str, partial: Path, expected: int, give_up_at: float) -> None:
    """One request; ``partial`` holds the answer afterwards."""
    begun = said = time.monotonic()
    response = opener(url, 0)
    with response, partial.open("wb") as stream:
        headers = getattr(response, "headers", None) or {}
        kind = str(headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if kind not in ("image/tiff", "image/geotiff"):
            # The service reports its errors with HTTP 200 and an XML page.
            raise _Unusable(f"it answered: {_said(response.read(4096))}")
        got = 0
        while block := response.read(256 * 1024):
            stream.write(block)
            got += len(block)
            now = time.monotonic()
            if got > 4 * expected + 1_000_000:
                raise _Unusable(f"it sent more than {got / 1e6:.0f} MB for {expected / 1e6:.0f}")
            if now > give_up_at:
                raise _TooSlow(f"after {ANSWER_LIMIT_S / 60:.0f} min it had sent "
                               f"{got / 1e6:.0f} of about {expected / 1e6:.0f} MB")
            if now - said >= hf.PROGRESS_EVERY_S:
                said = now
                _say(f"{got / 1e6:.0f} of about {expected / 1e6:.0f} MB, "
                     f"{got / 1e6 / (now - begun):.1f} MB/s")
        declared = hf._declared_length(response)
        if declared is not None and got != declared:
            raise http.client.IncompleteRead(b"", max(declared - got, 0))


def _refusal(source, year: int, folder: Path, reason: str) -> hf.HighresFetchRefusal:
    host = urllib.parse.urlsplit(source.window_service.url).netloc
    return hf.HighresFetchRefusal(
        f"[static.highres] {source.label} {year}, the land cover asked for, could not be had "
        f"from {host}: {reason}.  No other map was put in its place",
        remedy=(
            "remedy: prepare again later; the windows already downloaded stay in "
            f"{folder} and are read from there.  To go on now, choose one: {WHOLE_ENV}=1 for "
            "this preparation loads the whole map of that year from the same publisher "
            "(about 1.4 GB, and as much again unpacked), or landcover_source = \"auto\" in "
            "[static.highres] uses the 100 m world map of 2018."),
        folders=(folder,))


# ---------------------------------------------------------------------------
# Windows in the cache, and what is missing
# ---------------------------------------------------------------------------

def _whole_map_instead(source, year: int, cache_root: Path) -> bool:
    return (os.environ.get(WHOLE_ENV, "").strip() not in ("", "0")
            or hf.yearly_bundle_path(source, year, cache_root).is_file())


def _squares(cells) -> tuple[int, int, int, int]:
    left, right, top, bottom = cells
    step = ROUND_CELLS
    return left // step, -(-right // step), top // step, -(-bottom // step)


def _missing(cells, held) -> np.ndarray:
    """The squares of ``cells`` that no window of ``held`` holds, as rows of
    truth values."""
    left, right, top, bottom = _squares(cells)
    missing = np.ones((bottom - top, right - left), dtype=bool)
    for window in held:
        a, b, c, d = _squares(window)
        missing[max(c - top, 0):max(d - top, 0), max(a - left, 0):max(b - left, 0)] = False
    return missing


def _kept(service, folder: Path, year: int, cells):
    """``[(cells, file), ...]`` of the undamaged windows in the cache that
    share cells with ``cells``."""
    found = []
    for path in sorted(folder.glob(f"{year}_c*.tif")):
        match = _NAME.search(path.name)
        held = None if match is None else tuple(int(part) for part in match.groups())
        if (held is None or _rounded(service, held) != held
                or held[0] >= cells[1] or cells[0] >= held[1]
                or held[2] >= cells[3] or cells[2] >= held[3]):
            continue
        hit = hf._cache_hit(path, "")
        if hit is not None:
            found.append((held, hit))
    return found


def _cover(service, kept, cells):
    """Those of ``kept`` that hold ``cells``: the smallest that does alone,
    else as few together as it takes; empty when they do not."""
    alone = [item for item in kept if _holds(item[0], cells)]
    if alone:
        return [min(alone, key=lambda item: _size(item[0]))]
    wanted, chosen = _rounded(service, cells), []
    missing = _missing(wanted, ())
    while missing.any():
        gains = [int((missing & ~_missing(wanted, [held])).sum()) for held, _ in kept]
        if not any(gains):
            return []
        chosen.append(kept[gains.index(max(gains))])
        missing &= _missing(wanted, [chosen[-1][0]])
    return chosen


def _split(service, cells):
    """``cells`` in as few windows as :data:`MOST_CELLS` allows, side by side
    and as near to squares as that gives."""
    left, right, top, bottom = _squares(cells)
    width, height, most = right - left, bottom - top, max(MOST_CELLS // ROUND_CELLS ** 2, 1)
    layouts = []
    for across in range(-(-width // most), width + 1):
        widest = -(-width // across)
        down = -(-height // (most // widest))
        layouts.append((across * down, widest + -(-height // down), across, down))
    _, _, across, down = min(layouts)
    step = ROUND_CELLS
    return [_on_the_map(service, ((left + i * width // across) * step,
                                  (left + (i + 1) * width // across) * step,
                                  (top + j * height // down) * step,
                                  (top + (j + 1) * height // down) * step))
            for j in range(down) for i in range(across)]


def _to_ask(service, asked, kept):
    """The windows still to ask for so that ``asked`` is in the cache."""
    windows, step = [], ROUND_CELLS
    for piece in _split(service, asked):
        missing = _missing(piece, [held for held, _ in kept])
        if missing.any():
            left, _, top, _ = _squares(piece)
            rows, columns = (np.flatnonzero(missing.any(axis=axis)) for axis in (1, 0))
            windows.append(_on_the_map(service, (
                (left + int(columns[0])) * step, (left + int(columns[-1]) + 1) * step,
                (top + int(rows[0])) * step, (top + int(rows[-1]) + 1) * step)))
    return windows


def _wanted(service, bbox, cells):
    """The cells to have in the cache: those of the announced area around
    ``bbox`` where one request takes them, else ``bbox``'s own."""
    around = [own for area in hf._SOIL_AREAS if area.contains(bbox)
              and (own := _cells(service, area)) is not None and _holds(own, cells)]
    for area in sorted(around, key=_size):
        asked = _rounded(service, area)
        if _size(asked) <= MOST_CELLS:
            return asked, True
    return _rounded(service, cells), False


# ---------------------------------------------------------------------------
# The road
# ---------------------------------------------------------------------------

#: When this process had its last answer.
_LAST_ANSWER = [-math.inf]


def _km(service, cells) -> str:
    left, right, top, bottom = cells
    return (f"{(right - left) * service.cell_m / 1000:,.0f} x "
            f"{(bottom - top) * service.cell_m / 1000:,.0f} km")


def _megabytes(count: int) -> str:
    return f"{max(count / 1e6, 0.1):,.{0 if count >= 1e8 else 1}f} MB"


def _ask(source, year: int, asked, folder: Path, turn: Path, urlopen):
    """``(file, requests)``: one window asked for, checked and kept."""
    service = source.window_service
    url, partial = request_url(service, year, asked), hf._new_partial(turn)
    pause = PAUSE_S - (time.monotonic() - _LAST_ANSWER[0])
    if pause > 0:
        hf._sleep(pause)
    waited, give_up_at = 0.0, time.monotonic() + ANSWER_LIMIT_S
    try:
        for attempt in range(1, hf.FETCH_ATTEMPTS + 1):
            try:
                _receive(hf._default_urlopen if urlopen is None else urlopen,
                         url, partial, _size(asked), give_up_at)
                _check_answer(service, partial, asked)
                break
            except (hf.SourceAbsent, _Unusable, _TooSlow, *hf._NETWORK_FAULTS) as error:
                reason = (str(error) if isinstance(error, (_Unusable, _TooSlow, hf.SourceAbsent))
                          else hf._network_reason(error))
                delay = fetch_endpoints.retry_delay(
                    error, attempt, wait_limit_s=hf.FETCH_RETRY_WAIT_LIMIT_S)
                if delay is None or attempt == hf.FETCH_ATTEMPTS:
                    tried = "" if attempt == 1 else (
                        f" (the last of {attempt} attempts, {waited:g} s apart in total)")
                    raise _refusal(source, year, folder, reason + tried) from error
                _say(f"{reason}; asking again in {delay:g} s "
                     f"(attempt {attempt + 1} of {hf.FETCH_ATTEMPTS})")
                waited += delay
                hf._sleep(delay)
        left, right, top, bottom = asked
        path = folder / f"{year}_c{left:06d}-{right:06d}_r{top:06d}-{bottom:06d}.tif"
        return hf._publish_partial(partial, path, url=url), attempt
    finally:
        _LAST_ANSWER[0] = time.monotonic()
        partial.unlink(missing_ok=True)


def _fetch(source, year: int, bbox, cells, folder: Path, urlopen):
    """``(files, requests)`` after which the cache holds ``cells``; None when
    the windows would come to more than the whole map."""
    service, turn = source.window_service, folder / "one-request-at-a-time.tif"
    foreground_only()       # a segment prepared ahead asks for nothing
    asked, whole_path = _wanted(service, bbox, cells)
    folder.mkdir(parents=True, exist_ok=True)
    files, requests, tried = [], 0, set()
    while True:
        try:
            with hf._one_writer(turn):
                # Looked up in every turn: another preparation may have asked
                # meanwhile, and a stopped one left what it had.
                if _cover(service, _kept(service, folder, year, cells), cells):
                    return files, requests
                windows = _to_ask(service, asked, _kept(service, folder, year, asked))
                total = sum(_size(window) for window in windows)
                if not tried:
                    if total >= WHOLE_MAP_BYTES:
                        return None
                    host = urllib.parse.urlsplit(service.url).netloc
                    _say(f"asking {host} for {source.label} {year} under "
                         + ("every position of this child" if whole_path else "this domain")
                         + f": {_km(service, asked)}, "
                         + ("" if total == _size(asked) else "partly here already, ")
                         + f"about {_megabytes(total)} in "
                         + ("one request" if len(windows) == 1
                            else f"{len(windows)} requests, one after the other")
                         + "; kept for later runs")
                window = windows[0]
                if window in tried:
                    raise _refusal(source, year, folder,
                                   "its answer was stored and could not be read back")
                if len(tried) + len(windows) > 1:
                    _say(f"request {len(tried) + 1} of {len(tried) + len(windows)}: "
                         f"{_km(service, window)}, about {_megabytes(_size(window))}")
                tried.add(window)
                file, attempts = _ask(source, year, window, folder, turn, urlopen)
                files.append(file)
                requests += attempts
        except fetch_guard.FetchLockBusy as busy:
            raise hf._lock_refusal(turn, busy) from busy


def load_window(source, year: int, needed, wide, cache_root: Path, *, urlopen=None) -> int:
    """Bytes loaded so that ``needed``, a later place of a child that follows
    something, finds its cells in the cache: those of ``wide``, and none when
    they are here or this source has no service."""
    service = source.window_service
    if service is None or _whole_map_instead(source, year, cache_root):
        return 0
    folder, cells = Path(cache_root) / source.cache_dir / "windows", _cells(service, needed)
    if cells is None or _cover(service, _kept(service, folder, year, cells), cells):
        return 0
    answers = _fetch(source, year, wide, _cells(service, wide), folder, urlopen)
    return 0 if answers is None else sum(file.bytes for file in answers[0])


# ---------------------------------------------------------------------------
# The window of one footprint
# ---------------------------------------------------------------------------

#: More than any of these maps, for the step that lays a whole answer out anew.
_EVERYWHERE = hf.FootprintBBox(lat_min=10.0, lat_max=65.0, lon_min=-150.0, lon_max=-42.0)


class _Damaged(RuntimeError):
    """A window in the cache does not hold what it should: ``file``."""

    def __init__(self, file, reason):
        super().__init__(str(reason))
        self.file = file


def _join(service, raster, name: str, windows, cells, classes, staging: Path) -> Path:
    """One file of ``cells`` out of several windows of the map.

    The answers come in blocks of the service's own sizes, which do not fit
    each other.  So the step that cuts windows lays each answer out in its
    own blocks of :data:`ROUND_CELLS` cells first; those are whole squares of
    the map, and go into one file as they are.
    """
    tiles = {}
    for number, (held, answer) in enumerate(windows):
        folder = staging / str(number)
        folder.mkdir()
        single = folder / name
        try:
            _write_published_file(service, answer.path, held, single)
            laid = hf.derive_landcover_window(
                replace(raster, path=single, sha256=answer.sha256), _EVERYWHERE, folder,
                read_by_blocks={}, classes=classes).path
        except (ValueError, _Unusable) as error:
            raise _Damaged(answer, error) from error
        single.unlink()
        tags = _answer_tags(laid)
        left, right, top, bottom = _squares(held)
        coding = (tags[259], tags.get(317, (1,)))
        if (tags[256] + tags[257], tags[322] + tags[323], len(tags[324])) != (
                (held[1] - held[0], held[3] - held[2]), (ROUND_CELLS, ROUND_CELLS),
                (right - left) * (bottom - top)):
            raise RuntimeError(f"{laid} is not laid out in blocks of {ROUND_CELLS} cells")
        for at, (place, length) in enumerate(zip(tags[324], tags[325], strict=True)):
            row, column = divmod(at, right - left)
            tiles.setdefault((top + row, left + column), (coding, laid, place, length))
    left, right, top, bottom = _squares(cells)
    chosen = [tiles[row, column] for row in range(top, bottom) for column in range(left, right)]
    (compression, predictor), = {coding for coding, *_ in chosen}
    joined = staging / name
    _write_file(service, cells, (ROUND_CELLS, ROUND_CELLS), [tile[1:] for tile in chosen], joined,
                compression=compression[0], predictor=predictor[0])
    return joined


def _place(service, cells) -> dict:
    left, right, top, bottom = cells
    return {"first_column": left, "first_row": top, "columns": right - left,
            "rows": bottom - top, "map_columns": service.columns, "map_rows": service.rows}


def _record(service, folder: Path, windows, cells) -> dict:
    """Where a window's cells came from, for the audit kept beside it."""
    records = []
    for held, answer in windows:
        record = {**answer.receipt(), "request": answer.url, "window_cells": _place(service, held)}
        record.pop("cache_hit")
        records.append(record)
    if len(records) == 1:
        record, = records
    else:
        record = {
            "path": str(folder), "url": service.url, "request": service.url,
            "sha256": hashlib.sha256("".join(item["sha256"] for item in records).encode()).hexdigest(),
            "sha256_of": "the windows' SHA-256 in their order here",
            "bytes": sum(item["bytes"] for item in records),
            "fetched_utc": max(item["fetched_utc"] for item in records),
            "window_cells": _place(service, cells), "windows": records}
    return {**record, "whole_file_checked": False,
            "checked": ["type, size and place of every answer", "classes of every cell"]}


def _raster_receipt(record: dict, cache_hit: bool) -> dict:
    return {"path": record["path"], "url": record["request"], "sha256": record["sha256"],
            "bytes": record["bytes"], "fetched_utc": record["fetched_utc"],
            "cache_hit": cache_hit, "read": "window-service", "whole_file_checked": False,
            "window_cells": record["window_cells"],
            **({"windows": len(record["windows"])} if "windows" in record else {})}


def read_service_window(source, year: int, bbox, cache_root: Path, *, urlopen=None
                        ) -> LandcoverRead | None:
    """``bbox``'s land-cover window out of the publisher's map service.

    None means that the whole map is the way: this source has no service,
    the whole map was asked for or is here already, or the windows would come
    to more than it.
    """
    service = source.window_service
    if service is None or _whole_map_instead(source, year, cache_root):
        return None
    cache_root = Path(cache_root)
    folder = cache_root / source.cache_dir / "windows"
    # The cut window is named after the map and the year, not after the
    # answers it came from: any answers give the same cells.
    identity = hashlib.sha256(f"{service.url} {int(year)}".encode()).hexdigest()
    name = f"{source.cache_dir}_{int(year)}.tif"
    raster = hf.FetchedFile(path=folder / name, url=service.url, sha256=identity, bytes=0,
                            fetched_utc="", cache_hit=True)
    window_path = hf.landcover_window_path(raster, bbox, cache_root)
    window = hf._cache_hit(window_path, "")
    if window is not None and hf._landcover_audit_path(window_path).is_file():
        audit = hf.landcover_window_audit(window)
        return LandcoverRead(window, None, raster=_raster_receipt(audit["read_by_blocks"], True))

    cells = _cells(service, bbox)
    if cells is None:
        return LandcoverRead(None, (
            f"footprint {bbox.as_dict()} lies outside the extent of {source.label}"))
    classes = {int(value) for value in source.crosswalk} | {int(service.nodata)}
    fetched, requests, damaged = {}, 0, ""
    for _ in range(2):
        windows = _cover(service, _kept(service, folder, year, cells), cells)
        if not windows:
            answers = _fetch(source, year, bbox, cells, folder, urlopen)
            if answers is None:
                size = _size(_rounded(service, cells))
                _say(f"this domain covers {_km(service, cells)} of {source.label} {year}, "
                     f"{_megabytes(size)} in windows: the whole map is loaded instead, about "
                     f"{WHOLE_MAP_BYTES / 1e9:.1f} GB and as much again unpacked.  If you have "
                     f"that zip already, stop this and put it at "
                     f"{hf.yearly_bundle_path(source, year, cache_root)}")
                return None
            fetched.update((file.path, file) for file in answers[0])
            requests += answers[1]
            windows = _cover(service, _kept(service, folder, year, cells), cells)
        windows = [(held, fetched.get(answer.path, answer)) for held, answer in windows]
        if not windows:
            continue        # another preparation threw a damaged answer away
        held = windows[0][0] if len(windows) == 1 else _rounded(service, cells)
        record = _record(service, folder, windows, held)
        read = LandcoverRead(
            None, None, downloads=[answer.receipt() for _, answer in windows],
            raster=_raster_receipt(record, not requests),
            bytes_moved=sum(file.bytes for file in fetched.values()), requests=requests)
        staging = cache_root / "derived" / f"service.partial-{os.getpid()}-{secrets.token_hex(6)}"
        staging.mkdir(parents=True)
        try:
            if len(windows) == 1:
                small = staging / name
                try:
                    _write_published_file(service, windows[0][1].path, held, small)
                except _Unusable as error:
                    raise _Damaged(windows[0][1], error) from error
            else:
                small = _join(service, raster, name, windows, held, classes, staging)
            try:
                read.window = hf.derive_landcover_window(
                    replace(raster, path=small), bbox, cache_root,
                    read_by_blocks=record, classes=classes)
            except hf.CoverageError as outside:
                read.outside = str(outside).replace(str(small), source.label)
            except ValueError as error:
                if len(windows) > 1:
                    raise       # each of them was looked through already
                raise _Damaged(windows[0][1], error) from error
            return read
        except FileNotFoundError:
            continue        # another preparation threw a damaged answer away
        except _Damaged as error:
            damaged = str(error)
            _say(f"the window {error.file.path.name} is damaged ({damaged}); it is thrown away")
            hf._sidecar(error.file.path).unlink(missing_ok=True)
            error.file.path.unlink(missing_ok=True)
            fetched.pop(error.file.path, None)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
    raise _refusal(source, year, folder, f"its answer was damaged twice ({damaged or 'it went away'})")


__all__ = ["ANSWER_LIMIT_S", "MOST_CELLS", "PAUSE_S", "ROUND_CELLS", "WHOLE_MAP_BYTES", "albers",
           "load_window", "read_service_window", "request_url"]

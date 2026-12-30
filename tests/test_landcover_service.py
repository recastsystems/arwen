"""Annual NLCD comes by window from the publisher's map service.

THE BREAKAGE (29 Dec 2026): ``landcover_source = "annual-nlcd"`` loaded the
map of the whole United States, 1.4 GB, for a nest that covers 11 MB of it.

Network-free: a small map with a service in memory that answers as the real
one does (big-endian GeoTIFF, blocks of its own size, coordinates a fraction
of a millimetre off, errors as HTTP 200 with an XML page), and one recorded
answer of the real service.
"""
from __future__ import annotations

import gzip
import hashlib
import http.client
import json
import re
import struct
import threading
import time
import urllib.error
import zipfile
from dataclasses import replace
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.static import highres_fetch as hf
from gpuwm.static import highres_production as production
from gpuwm.static import landcover_blocks as lb, landcover_service as ls, rust_bridge

ROW = hf.LANDCOVER_SOURCES["annual-nlcd"]
COLUMNS, ROWS = 1200, 1000
SERVICE = replace(ROW.window_service, west=-60000.0, north=1400010.0, columns=COLUMNS, rows=ROWS,
                  url="https://maps.example/wcs?bbox={west},{south},{east},{north}"
                      "&width={width}&height={height}&time={year}-01-01")
SOURCE = replace(ROW, window_service=SERVICE, url="https://maps.example/whole_{year}.zip", later_urls={})
RECORDED = Path(__file__).parent / "fixtures" / "landcover" / "annual_nlcd_2024_service_answer.tif.gz"
ERROR_PAGE = (b'<?xml version="1.0" encoding="UTF-8"?><ServiceExceptionReport version="1.2.0" >'
              b"<ServiceException>\n java.io.IOException: No raster data found in the request"
              b"</ServiceException></ServiceExceptionReport>")


def _map():
    random = np.random.default_rng(5)
    coarse = np.array([11, 21, 22, 41, 43, 52, 71, 81, 82, 90, 95], "u1")[
        random.integers(0, 11, (ROWS // 4, COLUMNS // 4))]
    cells = np.kron(coarse, np.ones((4, 4), "u1"))
    cells[:, :60] = 250     # no data along one border, as in Mexico
    return cells


MAP = _map()


def _geotiff(cells, block, order, place) -> bytes:
    """An uncompressed GeoTIFF in blocks of ``block`` cells."""
    height, width = cells.shape
    across, down = -(-width // block), -(-height // block)
    full = np.zeros((down * block, across * block), "u1")
    full[:height, :width] = cells
    bodies = [full[j * block:(j + 1) * block, i * block:(i + 1) * block].tobytes()
              for j in range(down) for i in range(across)]
    tags = [(256, "L", (width,)), (257, "L", (height,)), (258, "H", (8,)), (259, "H", (1,)),
            (262, "H", (1,)), (277, "H", (1,)), (322, "H", (block,)), (323, "H", (block,)),
            (324, "L", (0,) * len(bodies)), (325, "L", (block * block,) * len(bodies)), *place]
    kinds = {"B": 2, "H": 3, "L": 4, "d": 12}

    def head(first):
        entries, behind, start = b"", b"", 10 + 12 * len(tags) + 4
        for tag, code, values in tags:
            if tag == 324:
                values = tuple(first + n * block * block for n in range(len(bodies)))
            raw = struct.pack(f"{order}{len(values)}{code}", *values)
            if len(raw) > 4:
                value = struct.pack(order + "L", start + len(behind))
                behind += raw + b"\0" * (-len(raw) % 8)
            else:
                value = raw.ljust(4, b"\0")
            entries += struct.pack(order + "HHL", tag, kinds[code], len(values)) + value
        return ({"<": b"II", ">": b"MM"}[order] + struct.pack(order + "HLH", 42, 8, len(tags))
                + entries + b"\0" * 4 + behind)
    return head(len(head(0))) + b"".join(bodies)


def _whole_file(folder: Path) -> hf.FetchedFile:
    path = folder / "whole.tif"
    if not path.is_file():
        folder.mkdir(parents=True, exist_ok=True)
        path.write_bytes(_geotiff(MAP, 512, "<", [
            (33550, "d", (30.0, 30.0, 0.0)),
            (33922, "d", (0.0, 0.0, 0.0, SERVICE.west, SERVICE.north, 0.0)),
            (34735, "H", SERVICE.geo_keys), (34736, "d", SERVICE.geo_doubles),
            (34737, "B", tuple(SERVICE.geo_text.encode() + b"\0")), (42113, "B", tuple(b"250\0"))]))
    return hf.FetchedFile(path=path, url="whole", sha256="e" * 64, bytes=path.stat().st_size,
                          fetched_utc="", cache_hit=True)


class _Answer:
    status = 200

    def __init__(self, body, kind, *, length=None, breaks=None):
        self.body, self.breaks = body, breaks
        self.headers = {"Content-Type": kind, **({} if length is None else {"Content-Length": str(length)})}

    def read(self, size=-1):
        size = len(self.body) if size is None or size < 0 else size
        part, self.body = self.body[:size], self.body[size:]
        if not part and self.breaks is not None:
            raise self.breaks
        return part

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def close(self):
        pass


class _Service:
    """The map service.  ``bad`` are its answers before it behaves."""

    def __init__(self, *bad, forever=False, block=240):
        self.bad, self.forever, self.block = list(bad), forever, block
        self.asked, self.now, self.most = [], 0, 0
        self.lock = threading.Lock()

    def __call__(self, url, offset, length=None):
        assert offset == 0 and length is None
        with self.lock:
            self.asked.append(url)
            self.now += 1
            self.most = max(self.most, self.now)
            bad = (self.bad[0] if self.forever else self.bad.pop(0)) if self.bad else None
        time.sleep(0.01)
        with self.lock:
            self.now -= 1
        cells = self.window(url)
        west, north = cells.pop("west"), cells.pop("north")
        if bad == "shifted":
            west += 30.0
        body = _geotiff(cells["cells"], self.block, ">", [
            (34264, "d", (29.999999965961464, 0.0, 0.0, west - 7.5e-5, 0.0, -30.00000003104459, 0.0,
                          north + 9.2e-3, *(0.0,) * 7, 1.0)),
            (34735, "H", (1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 5070)),
            (42113, "B", tuple(b"250.0\0"))])
        if isinstance(bad, BaseException):
            raise bad
        if bad == "xml":
            return _Answer(ERROR_PAGE, "application/vnd.ogc.se_xml;charset=UTF-8")
        if bad == "html":
            return _Answer(b"<html><body>Down for maintenance</body></html>", "text/html")
        if bad == "half":
            return _Answer(body[:len(body) // 2], "image/tiff")
        if bad == "closed":
            return _Answer(body[:len(body) // 2], "image/tiff", breaks=http.client.IncompleteRead(b""))
        if bad == "small":
            return _Answer(_geotiff(cells["cells"][:-1], self.block, ">", []), "image/tiff")
        if bad == "short":
            return _Answer(body, "image/tiff", length=len(body) + 5)
        if bad == "class":
            return _Answer(body[:-self.block * self.block] + b"\7" * self.block * self.block, "image/tiff")
        assert bad in (None, "shifted")
        return _Answer(body, "image/tiff")

    @staticmethod
    def window(url):
        west, south, east, north, width, height, year = map(int, re.fullmatch(
            r"https://maps\.example/wcs\?bbox=(-?\d+),(-?\d+),(-?\d+),(-?\d+)"
            r"&width=(\d+)&height=(\d+)&time=(\d{4})-01-01", url).groups())
        # On the map's own cells, or the service would send neighbours.
        left, top = (west - SERVICE.west) / 30, (SERVICE.north - north) / 30
        assert left == int(left) >= 0 and top == int(top) >= 0
        assert (east - west, north - south) == (30 * width, 30 * height)
        cells = MAP[int(top):int(top) + height, int(left):int(left) + width]
        assert cells.shape == (height, width), "it was asked for cells past the map's edge"
        return {"cells": cells, "west": west, "north": north}


def _box(left, right, top, bottom):
    """A footprint about over these cells of the small map."""
    rho = 6371000.0
    lat0, lon0 = 35.6522, -96.6685      # its upper left corner
    step_lat = np.degrees(30.0 / rho)
    step_lon = step_lat / np.cos(np.radians(35.5))
    return hf.FootprintBBox(lat_min=lat0 - bottom * step_lat, lat_max=lat0 - top * step_lat,
                            lon_min=lon0 + left * step_lon, lon_max=lon0 + right * step_lon)


BOX = _box(420, 620, 380, 560)
INSIDE = _box(450, 560, 400, 500)


@pytest.fixture(autouse=True)
def _quiet(monkeypatch):
    if rust_bridge.unavailable_reason() is not None:
        pytest.fail("the Rust static-fields bridge is not loadable: "
                    f"{rust_bridge.unavailable_reason()}")
    monkeypatch.setattr(hf, "_sleep", lambda _seconds: None)
    monkeypatch.delenv(lb.WHOLE_ENV, raising=False)
    monkeypatch.delenv("GPUWM_STATIC_MIRRORS", raising=False)


def _same_as_from_the_whole_map(read, box, folder):
    whole = hf.derive_landcover_window(_whole_file(folder / "whole"), box, folder / "whole")
    assert read.window.path.read_bytes() == whole.path.read_bytes()
    audit = hf.landcover_window_audit(read.window)
    record = audit.pop("read_by_blocks")
    assert audit == hf.landcover_window_audit(whole)
    return record


def test_the_window_is_the_whole_maps_window_byte_for_byte(tmp_path, capsys):
    service = _Service()
    read = production._read_landcover(SOURCE, 2024, BOX, tmp_path, urlopen=service)
    record = _same_as_from_the_whole_map(read, BOX, tmp_path)
    url, = service.asked
    assert "time=2024-01-01" in url and read.requests == 1
    # The receipt names the request and what came, and claims no more.
    answer, = (tmp_path / "annual_nlcd" / "windows").glob("2024_*.tif")
    digest = hashlib.sha256(answer.read_bytes()).hexdigest()
    assert record["request"] == url == read.raster["url"] == read.downloads[0]["url"]
    assert record["sha256"] == digest == read.raster["sha256"] == read.downloads[0]["sha256"]
    assert record["whole_file_checked"] is False and read.raster["whole_file_checked"] is False
    assert read.bytes_moved == answer.stat().st_size == read.raster["bytes"]
    # Said before the request: from whom, for what and how much.
    said = capsys.readouterr().err.splitlines()
    assert re.search(r"asking maps\.example for Annual NLCD 2024 under this domain: \d+ x \d+ km, "
                     r"about \d+\.\d MB in one request; kept for later runs", said[0])


@pytest.mark.parametrize("cells", [
    (420, 620, 380, 560), (-150, 200, 300, 500), (1000, 1400, 300, 500), (400, 600, -200, 150),
    (400, 600, 850, 1200), (-150, 1400, -200, 1200), (1090, 1100, 890, 900)])
@pytest.mark.parametrize("block", [240, 304, 512])
def test_every_part_and_edge_of_the_map_comes_out_as_from_the_whole(tmp_path, cells, block):
    box = _box(*cells)
    read = ls.read_service_window(SOURCE, 2024, box, tmp_path, urlopen=_Service(block=block))
    _same_as_from_the_whole_map(read, box, tmp_path)


def test_a_recorded_answer_of_the_real_service_gives_the_published_cells(tmp_path):
    """The numbers are those of the window cut from the published file of
    2024 (1,458,109,464 bytes, CRC-32 e35b31ab in the publisher's bundle)."""
    asked = []

    def service(url, offset):
        asked.append(url)
        return _Answer(gzip.decompress(RECORDED.read_bytes()), "image/tiff")
    box = hf.FootprintBBox(lat_min=41.5985, lat_max=41.6065, lon_min=-95.0794, lon_max=-95.0694)
    read = production._read_landcover(ROW, 2024, box, tmp_path, urlopen=service)
    assert asked == [
        "https://www.mrlc.gov/geoserver/mrlc_Land-Cover-Native_conus_year_data/wcs?service=WCS"
        "&version=1.0.0&request=GetCoverage&coverage=Land-Cover-Native_conus_year_data"
        "&crs=EPSG:5070&bbox=72735,2062965,80415,2070645&width=256&height=256"
        "&time=2024-01-01T00:00:00.000Z&format=GeoTIFF"]
    audit = hf.landcover_window_audit(read.window)
    assert audit["window"] == audit["requested_window"] == [82991, 41518, 162, 164]
    assert audit["category_pixels"] == {
        "11": 72, "21": 923, "22": 1211, "23": 213, "24": 42, "41": 141, "43": 1, "71": 284,
        "81": 2316, "82": 21356, "95": 9}


def test_the_projection_is_the_published_files():
    # From PROJ, +proj=aea on WGS84.
    for (lon, lat), expected in (((-96.0, 23.0), (0.0, 0.0)), ((-80.1, 25.8), (1602548.375, 440157.550)),
                                 ((-124.7, 48.4), (-2113745.484, 3143861.960)),
                                 ((-97.5, 35.2), (-135416.896, 1350248.844))):
        assert np.allclose(ls.albers(ROW.window_service, lon, lat), expected, rtol=0, atol=2e-3)


def test_a_window_in_the_cache_serves_what_lies_in_it(tmp_path):
    service = _Service()
    first = ls.read_service_window(SOURCE, 2024, BOX, tmp_path, urlopen=service)
    again = ls.read_service_window(SOURCE, 2024, BOX, tmp_path, urlopen=service)
    inner = ls.read_service_window(SOURCE, 2024, INSIDE, tmp_path, urlopen=service)
    assert len(service.asked) == 1
    assert again.window.sha256 == first.window.sha256 and again.bytes_moved == inner.bytes_moved == 0
    assert again.raster["sha256"] == inner.raster["sha256"] == first.raster["sha256"]
    _same_as_from_the_whole_map(inner, INSIDE, tmp_path)
    # Another year is another map.
    ls.read_service_window(SOURCE, 2023, INSIDE, tmp_path, urlopen=service)
    assert len(service.asked) == 2 and "time=2023" in service.asked[-1]


def test_a_child_that_moves_asks_once_for_its_whole_path(tmp_path, capsys):
    places = [_box(300 + 90 * n, 400 + 90 * n, 380, 480) for n in range(5)]
    path = hf.FootprintBBox(places[0].lat_min, places[0].lat_max, places[0].lon_min, places[-1].lon_max)
    service = _Service()
    with hf.soil_areas([path]):
        reads = [ls.read_service_window(SOURCE, 2024, box, tmp_path, urlopen=service) for box in places]
    assert len(service.asked) == 1 and "under every position of this child" in capsys.readouterr().err
    for read, box in zip(reads, places):
        _same_as_from_the_whole_map(read, box, tmp_path)


def test_a_later_place_that_stands_alone_is_loaded_with_the_first(tmp_path, monkeypatch):
    """It was asked for at the move, in the middle of the forecast."""
    monkeypatch.setattr(production, "fetch_copernicus_dem_tiles", lambda *args, **more: ((), ()))
    here, later = _box(100, 160, 100, 160), _box(700, 760, 700, 760)
    config = SimpleNamespace(fields="auto", terrain_source="copernicus-dem-glo30", landcover_source="annual-nlcd",
                             soil_source="wps-geog", cache_root=tmp_path)
    service, places = _Service(), lambda: [(here, here.padded(0.005)), (later, later.padded(0.005))]
    for requests in (1, 1):
        with hf.soil_areas([], places=places):
            production._load_path_ahead(config, here, SOURCE, date(2024, 5, 1), urlopen=service)
        assert len(service.asked) == requests
    with hf.soil_areas([], places=places, begun=True):
        read = ls.read_service_window(SOURCE, 2024, later, tmp_path, urlopen=service)
    assert read.window is not None and len(service.asked) == 1


def test_a_path_too_long_for_one_request_is_asked_place_by_place(tmp_path, monkeypatch):
    places = [_box(300, 400, 380, 480), _box(800, 900, 380, 480)]
    path = hf.FootprintBBox(places[0].lat_min, places[0].lat_max, places[0].lon_min, places[-1].lon_max)
    monkeypatch.setattr(ls, "MOST_CELLS", 512 * 768)
    service = _Service()
    with hf.soil_areas([path]):
        for box in places:
            ls.read_service_window(SOURCE, 2024, box, tmp_path, urlopen=service)
    assert len(service.asked) == 2


@pytest.mark.parametrize("bad, reason", [
    ("xml", "No raster data found in the request"), ("html", "Down for maintenance"),
    ("half", "cut off"), ("closed", "the response ended early"), ("short", "5 bytes early"),
    ("small", "it sent"), ("shifted", "it sent the cells at"),
    (TimeoutError("timed out"), "timed out"),
    (urllib.error.HTTPError("u", 503, "busy", {}, None), "503")])
def test_a_bad_answer_is_asked_again_and_then_refused_in_plain_words(tmp_path, capsys, bad, reason):
    service = _Service(bad)
    read = ls.read_service_window(SOURCE, 2024, BOX, tmp_path / "once", urlopen=service)
    assert len(service.asked) == 2
    _same_as_from_the_whole_map(read, BOX, tmp_path / "once")
    said = capsys.readouterr().err
    assert reason in said and "asking again in 2 s (attempt 2 of 5)" in said

    service = _Service(bad, forever=True)
    with pytest.raises(hf.HighresFetchRefusal) as refusal:
        ls.read_service_window(SOURCE, 2024, BOX, tmp_path / "always", urlopen=service)
    message = str(refusal.value)
    assert "Annual NLCD 2024, the land cover asked for, could not be had from maps.example" in message
    assert reason in message and "the last of 5 attempts" in message
    assert "No other map was put in its place" in message
    assert "GPUWM_LANDCOVER_WHOLE=1" in refusal.value.remedy and "1.4 GB" in refusal.value.remedy
    # Never the whole map unasked, and nothing half-done in the cache.
    assert len(service.asked) == 5 and not any("whole_" in url for url in service.asked)
    assert [path.name for path in (tmp_path / "always").rglob("*.tif*")] == []


@pytest.mark.parametrize("error", [urllib.error.HTTPError("u", 400, "no", {}, None),
                                   hf.SourceAbsent("https://maps.example/wcs -> HTTP 404")])
def test_an_answer_that_will_not_change_is_not_asked_for_again(tmp_path, error):
    service = _Service(error, forever=True)
    with pytest.raises(hf.HighresFetchRefusal, match=r"HTTP 40\d.*No other map was put in its place"):
        ls.read_service_window(SOURCE, 2024, BOX, tmp_path, urlopen=service)
    assert len(service.asked) == 1


def test_cells_of_a_class_the_collection_does_not_have_are_not_used(tmp_path, capsys):
    box = _box(330, 690, 300, 690)      # into the last block of its window
    service = _Service("class")
    read = ls.read_service_window(SOURCE, 2024, box, tmp_path / "once", urlopen=service)
    assert len(service.asked) == 2 and "it is thrown away" in capsys.readouterr().err
    _same_as_from_the_whole_map(read, box, tmp_path / "once")
    with pytest.raises(hf.HighresFetchRefusal, match=r"damaged twice.*the classes \[7\]"):
        ls.read_service_window(SOURCE, 2024, box, tmp_path / "always",
                               urlopen=_Service("class", forever=True))


def test_an_answer_that_never_ends_is_given_up(tmp_path, monkeypatch):
    monkeypatch.setattr(ls, "ANSWER_LIMIT_S", -1.0)
    service = _Service()
    with pytest.raises(hf.HighresFetchRefusal, match="it had sent .* of about"):
        ls.read_service_window(SOURCE, 2024, BOX, tmp_path, urlopen=service)
    assert len(service.asked) == 1      # not five times as long


def test_a_damaged_window_in_the_cache_is_asked_for_again(tmp_path):
    service = _Service()
    ls.read_service_window(SOURCE, 2024, BOX, tmp_path, urlopen=service)
    answer, = (tmp_path / "annual_nlcd" / "windows").glob("2024_*.tif")
    answer.write_bytes(answer.read_bytes()[:-9])
    read = ls.read_service_window(SOURCE, 2024, INSIDE, tmp_path, urlopen=service)
    assert len(service.asked) == 2
    _same_as_from_the_whole_map(read, INSIDE, tmp_path)


def test_the_whole_map_only_when_asked_for_or_here(tmp_path, monkeypatch):
    seen = []

    def bundle(source, year, cache_root, *, urlopen=None):
        seen.append(source.url_of(year))
        return _whole_file(tmp_path / "whole"), _whole_file(tmp_path / "whole")
    monkeypatch.setattr(hf, "_fetch_yearly_zip_bundle", bundle)
    service = _Service()
    monkeypatch.setenv(lb.WHOLE_ENV, "1")
    whole = production._read_landcover(SOURCE, 2024, BOX, tmp_path / "a", urlopen=service)
    monkeypatch.delenv(lb.WHOLE_ENV)
    kept = tmp_path / "b" / "annual_nlcd" / "whole_2024.zip"
    kept.parent.mkdir(parents=True)
    kept.write_bytes(b"zip")
    hf.record_local_artifact(kept, url="x")
    production._read_landcover(SOURCE, 2024, BOX, tmp_path / "b", urlopen=service)
    assert seen == ["https://maps.example/whole_2024.zip"] * 2 and service.asked == []
    window = production._read_landcover(SOURCE, 2023, BOX, tmp_path / "b", urlopen=service)
    assert len(service.asked) == 1 and window.window.path.read_bytes() == whole.window.path.read_bytes()


def _zip_of(path, member):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(_whole_file(path.parent / "made").path, member)


def test_a_zip_put_into_the_cache_by_hand_is_used(tmp_path):
    kept = tmp_path / "annual_nlcd" / "whole_2024.zip"
    _zip_of(kept, "whole_2024.tif")

    def nobody(url, offset, length=None):
        raise AssertionError(f"asked for {url}")
    read = production._read_landcover(SOURCE, 2024, BOX, tmp_path, urlopen=nobody)
    whole = hf.derive_landcover_window(_whole_file(tmp_path / "whole"), BOX, tmp_path / "whole")
    assert read.window.path.read_bytes() == whole.path.read_bytes()
    assert "put here by hand" in read.downloads[0]["url"]


@pytest.mark.parametrize("bad, words", [
    ("year", "it holds"), ("cut", "not a whole zip file"), ("bytes", "it is damaged")])
def test_a_wrong_zip_put_there_by_hand_is_refused(tmp_path, bad, words):
    kept = tmp_path / "annual_nlcd" / "whole_2024.zip"
    _zip_of(kept, "whole_2011.tif" if bad == "year" else "whole_2024.tif")
    if bad != "year":
        body = bytearray(kept.read_bytes())
        body[5000:5040] = b"\0" * 40
        kept.write_bytes(body[:-100] if bad == "cut" else body)
    with pytest.raises(hf.HighresFetchRefusal, match=words) as refusal:
        production._read_landcover(SOURCE, 2024, BOX, tmp_path, urlopen=_Service())
    assert "whole_2024.zip" in str(refusal.value) and "remove the file" in refusal.value.remedy


# ---------------------------------------------------------------------------
# A domain that takes several requests
# ---------------------------------------------------------------------------

LARGE = _box(100, 1080, 90, 900)


@pytest.fixture
def small_requests(monkeypatch):
    """One request takes 512 x 512 cells."""
    monkeypatch.setattr(ls, "MOST_CELLS", 512 * 512)


@pytest.mark.parametrize("cells", [(100, 1080, 90, 900), (-150, 1400, -200, 1200), (500, 1400, 300, 1100),
                                   (560, 640, 60, 960)])
@pytest.mark.parametrize("block", [240, 304, 512])
def test_several_windows_give_the_cells_of_the_whole_map(tmp_path, capsys, small_requests, cells, block):
    box, service = _box(*cells), _Service(block=block)
    read = production._read_landcover(SOURCE, 2024, box, tmp_path, urlopen=service)
    record = _same_as_from_the_whole_map(read, box, tmp_path)
    count = len(service.asked)
    assert count == read.requests == len(record["windows"]) == read.raster["windows"] > 1
    assert service.most == 1
    # The receipt names every request and what came for it.
    assert [item["request"] for item in record["windows"]] == [item["url"] for item in read.downloads]
    assert set(service.asked) == {item["request"] for item in record["windows"]}
    for item in record["windows"]:
        assert hashlib.sha256(Path(item["path"]).read_bytes()).hexdigest() == item["sha256"]
    assert read.bytes_moved == record["bytes"] == sum(item["bytes"] for item in record["windows"])
    said = capsys.readouterr().err.splitlines()
    assert f"in {count} requests, one after the other; kept for later runs" in said[0]
    assert [f"request {n} of {count}" in line for n, line in enumerate(said[1:], 1)] == [True] * count
    # And again without a request.
    again = ls.read_service_window(SOURCE, 2024, box, tmp_path, urlopen=service)
    assert len(service.asked) == count and again.raster["windows"] == count and again.bytes_moved == 0


def test_a_stopped_preparation_goes_on_with_the_windows_it_has(tmp_path, capsys, small_requests):
    first = _Service()

    def stopped(url, offset, length=None):
        if len(first.asked) == 2:
            raise KeyboardInterrupt
        return first(url, offset, length)
    with pytest.raises(KeyboardInterrupt):
        ls.read_service_window(SOURCE, 2024, LARGE, tmp_path, urlopen=stopped)
    folder = tmp_path / "annual_nlcd" / "windows"
    kept = {path.name: path.stat().st_mtime_ns for path in folder.glob("2024_*.tif")}
    assert len(kept) == 2 and not list(folder.glob("*partial*"))
    capsys.readouterr()
    second = _Service()
    read = ls.read_service_window(SOURCE, 2024, LARGE, tmp_path, urlopen=second)
    record = _same_as_from_the_whole_map(read, LARGE, tmp_path)
    assert not set(first.asked) & set(second.asked)
    assert len(record["windows"]) == 2 + len(second.asked)
    assert {name: (folder / name).stat().st_mtime_ns for name in kept} == kept
    assert "partly here already" in capsys.readouterr().err


def test_a_service_that_stops_answering_leaves_the_windows_it_sent(tmp_path, small_requests):
    service = _Service(None, None, *["xml"] * 5)
    with pytest.raises(hf.HighresFetchRefusal, match="No raster data found") as refusal:
        ls.read_service_window(SOURCE, 2024, LARGE, tmp_path, urlopen=service)
    assert "the windows already downloaded stay in" in refusal.value.remedy
    later = _Service()
    read = ls.read_service_window(SOURCE, 2024, LARGE, tmp_path, urlopen=later)
    assert len(later.asked) == len(hf.landcover_window_audit(read.window)["read_by_blocks"]["windows"]) - 2


def test_a_nest_over_the_seam_of_two_windows_asks_for_nothing(tmp_path, small_requests):
    service = _Service()
    ls.read_service_window(SOURCE, 2024, _box(100, 930, 90, 900), tmp_path, urlopen=service)
    asked = len(service.asked)
    held = [tuple(map(int, ls._NAME.search(path.name).groups()))
            for path in (tmp_path / "annual_nlcd" / "windows").glob("2024_*.tif")]
    column = min(right for _, right, _, _ in held)
    row = min(bottom for _, _, _, bottom in held)
    nest = _box(column - 60, column + 60, row - 60, row + 60)
    read = ls.read_service_window(SOURCE, 2024, nest, tmp_path, urlopen=service)
    record = _same_as_from_the_whole_map(read, nest, tmp_path)
    assert len(service.asked) == asked and len(record["windows"]) == 4


def test_a_neighbour_asks_for_the_part_that_is_missing(tmp_path, capsys):
    service = _Service()
    ls.read_service_window(SOURCE, 2024, BOX, tmp_path, urlopen=service)
    neighbour = _box(620, 900, 380, 560)
    read = ls.read_service_window(SOURCE, 2024, neighbour, tmp_path, urlopen=service)
    record = _same_as_from_the_whole_map(read, neighbour, tmp_path)
    assert len(service.asked) == 2 and len(record["windows"]) == 2 and read.requests == 1
    here, new = (item["window_cells"] for item in sorted(
        record["windows"], key=lambda item: item["window_cells"]["first_column"]))
    assert here["first_column"] + here["columns"] == new["first_column"]
    assert "partly here already" in capsys.readouterr().err


def test_a_damaged_window_among_several_is_asked_for_again(tmp_path, capsys, small_requests):
    service = _Service(None, "class")
    read = ls.read_service_window(SOURCE, 2024, LARGE, tmp_path, urlopen=service)
    record = _same_as_from_the_whole_map(read, LARGE, tmp_path)
    assert len(service.asked) == len(record["windows"]) + 1 == read.requests
    assert "it is thrown away" in capsys.readouterr().err


def test_there_is_a_pause_between_two_requests(tmp_path, monkeypatch, small_requests):
    clock, slept, answered = [1000.0], [], []

    def sleep(seconds):
        slept.append(seconds)
        clock[0] += seconds
    monkeypatch.setattr(ls.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(hf, "_sleep", sleep)
    monkeypatch.setattr(ls, "_LAST_ANSWER", [-float("inf")])
    service = _Service()

    def timed(url, offset, length=None):
        answered.append(clock[0])
        return service(url, offset, length)
    ls.read_service_window(SOURCE, 2024, LARGE, tmp_path, urlopen=timed)
    assert len(answered) > 2 and slept == [ls.PAUSE_S] * (len(answered) - 1)
    # A nest prepared next waits as well; one that finds its window does not.
    ls.read_service_window(SOURCE, 2024, INSIDE, tmp_path, urlopen=timed)
    ls.read_service_window(SOURCE, 2023, INSIDE, tmp_path, urlopen=timed)
    assert slept == [ls.PAUSE_S] * (len(answered) - 1)


def test_windows_that_come_to_more_than_the_whole_map_are_not_asked_for(
        tmp_path, monkeypatch, capsys, small_requests):
    service, seen = _Service(), []

    def bundle(source, year, cache_root, *, urlopen=None):
        seen.append(year)
        return _whole_file(tmp_path / "whole"), _whole_file(tmp_path / "whole")
    monkeypatch.setattr(hf, "_fetch_yearly_zip_bundle", bundle)
    monkeypatch.setattr(ls, "WHOLE_MAP_BYTES", 900_000)
    read = production._read_landcover(SOURCE, 2024, LARGE, tmp_path, urlopen=service)
    assert read.window is not None and seen == [2024] and service.asked == []
    said, = capsys.readouterr().err.splitlines()
    assert "the whole map is loaded instead, about 0.0 GB and as much again unpacked" in said
    assert "in windows" in said and str(tmp_path / "annual_nlcd" / "whole_2024.zip") in said
    # A little below it the windows are.
    monkeypatch.setattr(ls, "WHOLE_MAP_BYTES", 1_300_000)
    ls.read_service_window(SOURCE, 2024, LARGE, tmp_path, urlopen=service)
    assert seen == [2024] and len(service.asked) > 1


def test_the_windows_of_a_large_domain_fit_the_request_and_each_other():
    shipped = ROW.window_service
    for width, height in ((39, 39), (60, 60), (100, 20), (1, 300), (77, 91), (200, 110)):
        cells = (256 * 100, 256 * (100 + width), 256 * 50, 256 * (50 + height))
        pieces = ls._split(shipped, cells)
        assert all(ls._size(piece) <= ls.MOST_CELLS and ls._rounded(shipped, piece) == piece
                   for piece in pieces)
        assert sum(ls._size(piece) for piece in pieces) == ls._size(cells)
        assert not ls._missing(cells, pieces).any()
        assert len(pieces) <= 1.5 * ls._size(cells) / ls.MOST_CELLS + 1


def test_the_user_can_name_the_year(tmp_path):
    from datetime import date

    def config(**keys):
        return production.parse_static_table(
            {"highres": {"enabled": True, "cache_root": str(tmp_path), **keys}},
            source="case.toml", base_dir=tmp_path)
    named = config(landcover_source="annual-nlcd", landcover_year=2016)
    row = production._select_landcover(named)
    assert row.year_for(date(2026, 5, 1)) == (2016, 10) and row.echo()["named_year"] == 2016
    assert named.echo()["landcover_year"] == 2016
    # A stopped run that is carried on reads its record back.
    assert production.parse_sealed_static_highres(
        production.static_highres_identity(named), source="record", base_dir=tmp_path) == named
    plain = config(landcover_source="annual-nlcd")
    assert production._select_landcover(plain) is ROW and "landcover_year" not in plain.echo()
    assert "named_year" not in ROW.echo() and ROW.year_for(date(2026, 5, 1)) == (2025, 1)
    for keys in ({"landcover_source": "annual-nlcd", "landcover_year": 2031},
                 {"landcover_source": "annual-nlcd", "landcover_year": "2016"},
                 {"landcover_year": 2016}):
        with pytest.raises(ValueError, match="landcover_year in .*case.toml"):
            config(**keys)


def test_a_domain_off_the_map_asks_for_nothing(tmp_path):
    service = _Service()
    far = hf.FootprintBBox(lat_min=35.0, lat_max=35.3, lon_min=-90.0, lon_max=-89.6)
    read = ls.read_service_window(SOURCE, 2024, far, tmp_path, urlopen=service)
    assert read.window is None and "outside the extent of Annual NLCD" in read.outside
    assert service.asked == []


def test_one_request_at_a_time(tmp_path):
    service, reads = _Service(), {}
    boxes = [_box(100 + 270 * n, 180 + 270 * n, 100 + 200 * n, 180 + 200 * n) for n in range(4)]

    def read(n):
        reads[n] = ls.read_service_window(SOURCE, 2024, boxes[n], tmp_path, urlopen=service)
    threads = [threading.Thread(target=read, args=(n,)) for n in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert service.most == 1 and len(reads) == 4
    for n, box in enumerate(boxes):
        _same_as_from_the_whole_map(reads[n], box, tmp_path)


def test_a_segment_prepared_ahead_asks_for_nothing(tmp_path, capsys):
    from gpuwm.moving_publication import holding

    service = _Service()
    with holding(), pytest.raises(RuntimeError, match="the actual segment"):
        ls.read_service_window(SOURCE, 2024, BOX, tmp_path, urlopen=service)
    assert service.asked == [] and capsys.readouterr().err == ""
    ls.read_service_window(SOURCE, 2024, BOX, tmp_path, urlopen=service)
    with holding():
        ls.read_service_window(SOURCE, 2024, INSIDE, tmp_path, urlopen=service)
    assert len(service.asked) == 1


def test_the_shipped_row():
    assert ROW.url_of(2024).endswith("/Annual_NLCD_LndCov_2024_CU_C1V1.zip")
    assert ROW.url_of(2025).endswith("/Annual_NLCD_LndCov_2025_CU_C1V2.zip")
    assert (ROW.first_year, ROW.last_year) == (1985, 2025)
    assert json.loads(json.dumps(ROW.echo()))["window_service"] == ROW.window_service.url
    # The default map has no such service, and its record is what it was.
    default = hf.LANDCOVER_SOURCES[hf.DEFAULT_LANDCOVER_SOURCE]
    assert default.source_id == "cglc-modis-lcz" and "window_service" not in default.echo()
    assert ls.read_service_window(default, 2018, BOX, Path("nowhere")) is None

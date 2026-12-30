"""A nest that follows something has all its ground before its forecast begins,
and a line that never answers ends in minutes, not in ten.

Network-free: servers on this computer's loopback address, and stand-ins for
the sources.
"""
from __future__ import annotations

import http.server
import socket
import threading
import time
import urllib.error
from datetime import date
from types import SimpleNamespace

import pytest

from gpuwm.static import highres_fetch as hf
from gpuwm.static import highres_production as production
from gpuwm.static import kept_connections

HERE = hf.FootprintBBox(lat_min=35.2, lat_max=35.4, lon_min=-99.45, lon_max=-99.25)
#: 60 km and more east, in the next one-degree square, sharing no ground.
LATER = hf.FootprintBBox(lat_min=35.2, lat_max=35.4, lon_min=-98.70, lon_max=-98.50)
CONFIG = dict(fields="auto", terrain_source="copernicus-dem-glo30", landcover_source="auto",
              soil_source="soilgrids")
WORLD, DAY = hf.LANDCOVER_SOURCES[hf.DEFAULT_LANDCOVER_SOURCE], date(2023, 3, 31)


def _path(*boxes):
    return lambda: [(box, box.padded(0.02)) for box in boxes]


@pytest.fixture(autouse=True)
def _quiet(monkeypatch):
    monkeypatch.setattr(hf, "_sleep", lambda _seconds: None)
    monkeypatch.setattr(kept_connections.urllib.request, "getproxies", dict)
    yield
    kept_connections.close_waiting()


# --- the ground of the later places ---------------------------------------------------------------

@pytest.fixture
def sources(monkeypatch, tmp_path):
    """The sources as counters; what was asked for lies in ``asked``."""
    asked, soil, broken = [], [], set()

    def tiles(bbox, cache_root, *, urlopen=None):
        asked.append(hf.copernicus_dem_tile_ids(bbox))
        if "terrain" in broken or "rim" in broken and len(asked[-1]) > 1:
            raise hf.HighresFetchRefusal("the tile did not come")
        return (SimpleNamespace(bytes=40_000_000, cache_hit=False),), ()

    def windows(bbox, cache_root, *, urlopen=None):
        if "soil" in broken:
            raise hf.HighresFetchRefusal("the soil did not come")
        soil.append(bbox)
        return SimpleNamespace(bytes_moved=3_000_000)

    monkeypatch.setattr(production, "fetch_copernicus_dem_tiles", tiles)
    monkeypatch.setattr(production, "fetch_soilgrids", windows)
    monkeypatch.setattr(production, "soil_is_here", lambda bbox, root: any(area.contains(bbox) for area in soil))
    config = SimpleNamespace(**CONFIG, cache_root=tmp_path)
    return SimpleNamespace(asked=asked, soil=soil, broken=broken, config=config,
                           load=lambda: production._load_path_ahead(config, HERE, WORLD, DAY))


def test_the_first_place_loads_the_tiles_and_the_soil_of_the_others(sources, capsys):
    with hf.soil_areas([], places=_path(HERE, LATER, LATER.padded(-0.01))):
        sources.load()
    assert sources.asked == [("N35_00_W099_00",)] and sources.soil == [LATER.padded(0.02)]
    assert "43 MB for the ground of its other places loaded before its forecast begins" in capsys.readouterr().err


def test_nothing_is_loaded_ahead_once_the_forecast_has_begun_or_without_a_path(sources, capsys):
    with hf.soil_areas([], places=_path(HERE, LATER), begun=True):
        sources.load()
    sources.load()
    with hf.soil_areas([], places=_path(HERE)):
        sources.load()
    assert sources.asked == sources.soil == [] and capsys.readouterr().err == ""


def test_terrain_alone_asks_for_no_soil(sources):
    sources.config.fields = "terrain"
    with hf.soil_areas([], places=_path(HERE, LATER)):
        sources.load()
    assert len(sources.asked) == 1 and sources.soil == []


def test_a_tile_that_does_not_come_stops_before_the_forecast(sources):
    sources.broken.add("terrain")
    with hf.soil_areas([], places=_path(HERE, LATER)), pytest.raises(hf.HighresFetchRefusal):
        sources.load()


def test_soil_that_does_not_come_stops_before_the_forecast(sources):
    sources.broken.add("soil")
    with hf.soil_areas([], places=_path(HERE, LATER)), pytest.raises(hf.HighresFetchRefusal):
        sources.load()


def test_a_path_prepared_before_needs_no_connection_though_its_rim_is_missing(sources):
    """The segment's own cut and the place in the plan differ by a hair."""
    square = hf.FootprintBBox(lat_min=34.998, lat_max=35.2, lon_min=-98.70, lon_max=-98.50)
    sources.soil.append(square.padded(-0.004))
    sources.broken.update({"rim", "soil"})
    with hf.soil_areas([], places=_path(HERE, square)):
        sources.load()
    assert sources.asked == [("N34_00_W099_00", "N35_00_W099_00"), ("N35_00_W099_00",)]


def test_the_later_place_asks_for_no_tile(tmp_path):
    asked = []

    def server(url, offset, length=None):
        asked.append(url)
        return _Body(b"tile")

    config = SimpleNamespace(**{**CONFIG, "fields": "terrain"}, cache_root=tmp_path)
    with hf.soil_areas([], places=_path(HERE, LATER)):
        production._load_path_ahead(config, HERE, WORLD, DAY, urlopen=server)
    assert len(asked) == 1
    with hf.soil_areas([], places=_path(HERE, LATER), begun=True):
        tiles, absent = hf.fetch_copernicus_dem_tiles(LATER, tmp_path, urlopen=server)
    assert len(asked) == 1 and [tile.cache_hit for tile in tiles] == [True] and absent == ()


class _Body:
    status = 200

    def __init__(self, body):
        self._body, self.headers = body, {"Content-Length": str(len(body))}

    def read(self, size=-1):
        block, self._body = self._body, b""
        return block

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass


# --- how long a host may stand still --------------------------------------------------------------

class _Host:
    """A real server that answers after ``slow`` seconds, or never."""

    def __init__(self, slow=None):
        self.asked, owner = [], self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_GET(self):
                owner.asked.append((self.command, self.path))
                owner.gone.wait(slow)
                body = b"x" * 1000
                told = self.headers.get("Range")
                self.send_response(206 if told else 200)
                if told:
                    first, last = map(int, told.split("=")[1].split("-"))
                    body = body[first:last + 1]
                    self.send_header("Content-Range", f"bytes {first}-{last}/1000")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if self.command == "GET":
                    self.wfile.write(body)

            do_HEAD = do_GET

        self.gone = threading.Event()
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads, self.server.handle_error = True, lambda *args: None
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.gone.set()
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def quick(monkeypatch):
    assert sum(hf.QUICK_S) + hf.WHOLE_FILE_S < 180 and hf.WHOLE_FILE_S == 120.0
    monkeypatch.setattr(hf, "QUICK_S", (0.1, 0.2))
    monkeypatch.setattr(hf, "WHOLE_FILE_S", 0.6)
    monkeypatch.setattr(kept_connections, "TIMEOUT_S", 0.6)


def test_a_host_that_never_answers_is_given_up_by_all_its_requests_together(quick, tmp_path, capsys):
    """Five times 120 s for the tiles of one domain."""
    with _Host() as host:
        began = time.monotonic()
        with pytest.raises(hf.HighresFetchRefusal, match="did not answer|timed out"):
            hf._fetch_tile_set("abcd", lambda tile: host.url + tile, lambda tile: tmp_path / tile)
        assert time.monotonic() - began < 5.0 and len(host.asked) <= 4 * 3
    assert capsys.readouterr().err.count("the line may be slow: waiting up to") == 1


def test_a_host_that_answers_late_does_not_end_a_run_and_is_hurried_once(quick, tmp_path):
    with _Host(slow=0.35) as host:
        tiles, absent = hf._fetch_tile_set("a", lambda tile: host.url + tile, lambda tile: tmp_path / tile)
        assert [tile.bytes for tile in tiles] == [1000] and absent == () and len(host.asked) == 3
        ask = hf._Patience()
        assert hf._range_get(ask, host.url + "part", 10, 20) == (10, b"x" * 20, 1000)
        assert hf._range_get(ask, host.url + "part", 40, 5) == (40, b"x" * 5, 1000)
        with ask.head(host.url + "head") as answer:
            assert answer.headers["Content-Length"] == "1000"
        assert len(host.asked) == 3 + 3 + 1 + 1


def test_a_try_that_was_cut_short_is_not_counted(monkeypatch, tmp_path):
    tries = []

    def server(url, offset, length=None):
        tries.append(offset)
        error = TimeoutError("timed out")
        error.hurried = len(tries) <= 2
        raise error

    with pytest.raises(hf.HighresFetchRefusal, match=f"the last of {hf.FETCH_ATTEMPTS} attempts"):
        hf.fetch_file("https://any.example/file", tmp_path / "file", urlopen=server)
    assert len(tries) == hf.FETCH_ATTEMPTS + 2


def test_a_refused_connection_is_asked_as_often_as_before(tmp_path):
    line = socket.create_server(("127.0.0.1", 0))
    port = line.getsockname()[1]
    line.close()
    ask = hf._Patience()
    for _ in range(hf.FETCH_ATTEMPTS):
        with pytest.raises(urllib.error.URLError):
            ask(f"http://127.0.0.1:{port}/file", 0)

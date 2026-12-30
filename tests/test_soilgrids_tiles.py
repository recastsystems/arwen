"""The soil of a first domain: ISRIC's tile table out of the package, and the
tiles of all layers a few requests at a time.

THE BREAKAGE (28 Dec 2026): 159 MB and 494 s for one domain of 207 x 270 km,
of which 89 MB and 302 s were fifteen copies of one table (the layers' VRT
files), and the tiles came one layer after another.

Network-free: the recorded ranges of ``tests/data/soilgrids_files`` (see
``test_soilgrids_file_server.py``) and servers on the loopback address.
"""
from __future__ import annotations

import collections
import hashlib
import http.client
import http.server
import json
import multiprocessing
import threading
import time
import urllib.error
import urllib.parse
from dataclasses import replace

import numpy as np
import pytest

import test_soilgrids_file_server as recorded
from gpuwm.static import highres_fetch as hf
from gpuwm.static import kept_connections


#: The window service, asked before it, has its own tests.
FILES = tuple(row for row in hf.SOILGRIDS_SOURCES if row.source_id == "isric-files")


@pytest.fixture(autouse=True)
def _quick(monkeypatch):
    recorded._bridge_or_fail()
    monkeypatch.setattr(hf, "_sleep", lambda _seconds: None)


class _Isric(recorded._Host):
    """The file server with the headers it gives for its fifteen VRTs."""

    def __init__(self, fixture, *, moved_on=(), head_up=True):
        super().__init__(fixture)
        self.heads, self.moved_on, self.head_up = [], set(moved_on), head_up
        self.busy = self.most = 0
        self.lock = threading.Lock()

    def head(self, url):
        self.heads.append(url)
        if not self.head_up:
            raise urllib.error.URLError(ConnectionRefusedError(111, "Connection refused"))
        layer = url.rsplit("/", 1)[-1].removesuffix("_Q0.5.vrt")
        row = hf._soilgrids_layout()["layers"][layer]
        dated = "Fri, 01 Jan 2027 00:00:00 GMT" if layer in self.moved_on else row["last_modified"]
        return recorded._Response(b"", 200, {"Content-Length": str(row["bytes"]),
                                             "Last-Modified": dated})

    def __call__(self, url, offset, length=None):
        with self.lock:
            self.busy += 1
            self.most = max(self.most, self.busy)
        try:
            time.sleep(0.002)
            return super().__call__(url, offset, length)
        finally:
            with self.lock:
                self.busy -= 1

    @property
    def vrts(self):
        return [url for url, _, _ in self.calls if url.endswith(".vrt")]


def _values(windows):
    return [recorded._read_window(item.path) for item in windows.values()]


def test_the_packaged_layout_is_each_published_file_byte_for_byte():
    layers = hf._soilgrids_layout()["layers"]
    assert set(layers) == {f"{c}_{d}" for c in hf.SOILGRIDS_COMPONENTS for d in hf.SOILGRIDS_DEPTHS}
    for layer, row in layers.items():
        body = hf.soilgrids_layer_index(layer)
        assert (len(body), hashlib.sha256(body).hexdigest()) == (row["bytes"], row["sha256"]), layer


def test_the_tile_tables_are_not_downloaded_while_the_server_holds_the_same(tmp_path):
    fixture = recorded._fixture()
    host = _Isric(fixture)
    windows = hf.fetch_soilgrids(fixture["bbox"], tmp_path, urlopen=host, sources=FILES)
    assert len(windows) == 15 and host.vrts == [] and len(host.heads) == 15
    for values in _values(windows):
        np.testing.assert_array_equal(values, fixture["wcs"])
    # In the cache they are the files a download leaves there, and say so.
    for path in (tmp_path / "soilgrids_v2" / "vrt").glob("*.vrt"):
        side = json.loads(path.with_name(path.name + ".sha256.json").read_text())
        assert side["url"].endswith(path.name)
        assert side["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    receipt = windows.receipt()
    assert receipt["transfer"]["isric-files"]["requests"] == len(host.calls) + len(host.heads)
    assert all("packaged layout" in row["read"] for row in windows.indexes.values())


@pytest.mark.parametrize("why", ["newer", "no headers"])
def test_a_table_that_moved_on_is_downloaded_as_before(tmp_path, why):
    fixture = recorded._fixture()
    host = (_Isric(fixture, moved_on={"clay_0-5cm", "silt_60-100cm"}) if why == "newer"
            else _Isric(fixture, head_up=False))
    windows = hf.fetch_soilgrids(fixture["bbox"], tmp_path, urlopen=host, sources=FILES)
    names = {url.rsplit("/", 1)[-1] for url in host.vrts}
    assert (names == {"clay_0-5cm_Q0.5.vrt", "silt_60-100cm_Q0.5.vrt"} if why == "newer"
            else len(names) == 15 and len(host.heads) <= hf.SOIL_READS_AT_ONCE)
    for values in _values(windows):
        np.testing.assert_array_equal(values, fixture["wcs"])


def test_the_tiles_of_all_layers_share_a_few_requests_at_once(tmp_path, monkeypatch):
    monkeypatch.setattr(hf, "SOIL_PART_BYTES", 20_000)
    fixture = recorded._fixture()
    host = _Isric(fixture)
    windows = hf.fetch_soilgrids(fixture["bbox"], tmp_path, urlopen=host, sources=FILES)
    assert len(windows) == 15
    assert 1 < host.most <= hf.SOIL_READS_AT_ONCE <= 6
    assert max(length for _, _, length in host.calls) <= 20_000
    # No byte of a tile is asked for twice.
    seen = {}
    for url, offset, length in host.calls:
        seen.setdefault(url, []).append((offset, offset + length))
    for parts in seen.values():
        data = sorted(part for part in parts if part[0] >= 1511)
        assert all(a[1] <= b[0] for a, b in zip(data, data[1:]))
    assert list((tmp_path / "soilgrids_v2").glob("*.partial*")) == []


def test_a_cut_off_tile_is_asked_for_again(tmp_path):
    fixture = recorded._fixture()

    class Cutting(_Isric):
        cut = 5

        def __call__(self, url, offset, length=None):
            answer = super().__call__(url, offset, length)
            with self.lock:
                now, self.cut = self.cut > 0, self.cut - 1
            if now:         # as http.client says that the line closed early
                whole = answer.read()

                def cut_off(*_size):
                    raise http.client.IncompleteRead(whole[:-7], 7)
                answer.read = cut_off
            return answer

    host = Cutting(fixture)
    windows = hf.fetch_soilgrids(fixture["bbox"], tmp_path, urlopen=host, sources=FILES)
    assert host.cut < 0
    for values in _values(windows):
        np.testing.assert_array_equal(values, fixture["wcs"])


def test_a_layer_that_cannot_be_had_keeps_those_before_it(tmp_path):
    fixture = recorded._fixture()

    class Half(_Isric):
        def __call__(self, url, offset, length=None):
            if "sand_0-5cm" in url and "isric.org/soilgrids" in url:
                self.calls.append((url, offset, length))
                raise recorded._http_error(url, 503)
            return super().__call__(url, offset, length)

    with pytest.raises(hf.HighresFetchRefusal) as refused:
        hf.fetch_soilgrids(fixture["bbox"], tmp_path, urlopen=Half(fixture), sources=FILES)
    assert "files.isric.org" in str(refused.value) and "503" in str(refused.value)
    cache = tmp_path / "soilgrids_v2"
    held = {path.name.split("_Q0.5")[0] for path in cache.glob("*_Q0.5_x*.tif")}
    assert {f"clay_{depth}" for depth in hf.SOILGRIDS_DEPTHS} <= held
    assert "sand_0-5cm" not in held
    assert list(cache.glob("tiles.partial*")) == []
    # The next preparation loads the rest alone.
    host = _Isric(fixture)
    assert len(hf.fetch_soilgrids(fixture["bbox"], tmp_path, urlopen=host, sources=FILES)) == 15
    assert host.calls and not any("/clay_" in url for url, _, _ in host.calls)


# --------------------------------------------------------------------------
# Over real connections
# --------------------------------------------------------------------------

class _Web:
    """The recorded ranges behind a real server; ``tired``: the seconds a
    large answer waits on a connection that has carried one, ``stiff``: on
    one that has not."""

    def __init__(self, fixture, *, tired=0.0, stiff=0.0):
        self.asked, self.over, owner, lock = [], [], self, threading.Lock()

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            carried = 0

            def log_message(self, *args):
                pass

            def do_GET(self):
                told = self.headers.get("Range")
                first, last = map(int, told.split("=")[1].split("-")) if told else (0, None)
                with lock:
                    owner.asked.append((self.path, told))
                name = self.path.rsplit("/", 1)[-1]
                if name == "blob":
                    body, total = b"x" * (last - first + 1), 10**9
                elif name.endswith(".vrt"):
                    body = fixture["vrt"][first:]
                    total = len(fixture["vrt"])
                else:
                    answer = recorded._Host(fixture)(f"https://files.isric.org{self.path}", first,
                                                     last - first + 1)
                    body, total = answer.read(), answer.headers["Content-Range"].split("/")[1]
                if len(body) >= kept_connections.LARGE_BYTES:
                    time.sleep(tired if self.carried else stiff)
                    self.carried += 1
                    with lock:
                        owner.over.append(self.carried)
                self.send_response(206 if told else 200)
                if told:
                    self.send_header("Content-Range", f"bytes {first}-{first + len(body) - 1}/{total}")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        kept_connections.close_waiting()
        self.server.shutdown()
        self.server.server_close()


def _read(url, times):
    for n in range(times):
        with kept_connections.open_range(url, n * 40_000, 40_000) as answer:
            assert len(answer.read()) == 40_000


def test_large_parts_go_over_the_quicker_kind_of_connection(monkeypatch):
    monkeypatch.setattr(kept_connections.urllib.request, "getproxies", dict)
    monkeypatch.setattr(kept_connections, "WATCHED", 3)
    monkeypatch.setattr(kept_connections, "ROUND", 12)
    held, most, lock = set(), [0], threading.Lock()

    class Counted(http.client.HTTPConnection):
        def connect(self):
            super().connect()
            with lock:
                held.add(self)
                most[0] = max(most[0], len(held))

        def close(self):
            super().close()
            with lock:
                held.discard(self)

    monkeypatch.setattr(kept_connections.http.client, "HTTPConnection", Counted)
    with _Web(recorded._fixture(), tired=0.3) as web:
        _read(web.base + "/blob", 14)
        # Three over one connection, three over a fresh one each; those were
        # quicker, so the rest of the round too.  Then it is watched again.
        assert web.over == [1, 2, 3] + [1] * 9 + [2, 3]
        # Several at once: never more connections than requests.
        kept_connections.close_waiting()
        assert not held
        most[0] = 0
        workers = [threading.Thread(target=_read, args=(web.base + "/blob", 12)) for _ in range(4)]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join()
        assert 1 < most[0] <= 4
    with _Web(recorded._fixture(), stiff=0.3) as web:
        _read(web.base + "/blob", 14)
        assert web.over == [1, 2, 3] + [1, 1, 1] + list(range(2, 10))


def _prepare(base, bbox, cache, gate, answers):
    kept_connections.urllib.request.getproxies = dict
    row = replace(FILES[0],
                  url=hf.SOILGRIDS_FILES_VRT_URL.replace("https://files.isric.org", base))
    gate.wait()
    windows = hf.fetch_soilgrids(hf.FootprintBBox(**bbox), cache, sources=(row,))
    answers.put((sorted(item.sha256 for item in windows.values()), windows.bytes_moved))


def test_two_processes_download_a_domains_soil_once(tmp_path):
    fixture = recorded._fixture()
    bbox = json.loads((recorded.FIXTURE / "footprint.json").read_text())["bbox"]
    context = multiprocessing.get_context("spawn")
    with _Web(fixture) as web:
        gate, answers = context.Barrier(2), context.Queue()
        both = [context.Process(target=_prepare, args=(web.base, bbox, tmp_path, gate, answers))
                for _ in range(2)]
        for one in both:
            one.start()
        told = [answers.get(timeout=120) for _ in both]
        for one in both:
            one.join(60)
            assert one.exitcode == 0
        assert told[0][0] == told[1][0] and len(told[0][0]) == 15
        # Every layer is the recorded one here, one address for the five
        # depths: each part is asked for once a depth, by one of the two.
        assert set(collections.Counter([
            ask for ask in web.asked if not ask[0].endswith(".vrt")]).values()) == {len(hf.SOILGRIDS_DEPTHS)}
        assert sorted(moved > 0 for _, moved in told) == [False, True]

"""The soil from ISRIC's window service first, and from its file server as soon
as the service does anything but answer.

THE BREAKAGE (28 Dec 2026): 158 and 270 s for the soil of a first base domain
from the file server; the service cuts the same pixels in 97 and 117 s.  It
also answered HTTP 400 to everything on 29 and 30 Nov 2026.

Network-free: two servers on the loopback address stand in for the two hosts.
"""
from __future__ import annotations

import http.server
import multiprocessing
import socket
import struct
import threading
import time
import urllib.parse
from dataclasses import replace

import numpy as np
import pytest

import test_soilgrids_file_server as recorded
import test_soilgrids_tiles as tiles
from gpuwm.static import highres_fetch as hf
from gpuwm.static import kept_connections, soilgrids_service as service

ONE_LINE = "does not give the soil now"


@pytest.fixture(autouse=True)
def _quick(monkeypatch):
    recorded._bridge_or_fail()
    monkeypatch.setattr(hf, "_sleep", lambda _seconds: None)
    monkeypatch.setattr(kept_connections.urllib.request, "getproxies", dict)
    monkeypatch.delenv(hf.SOILGRIDS_COPY_ENV, raising=False)


def _geotiff(values: np.ndarray, west: float, north: float, *, packing=1) -> bytes:
    """A plain Int16 GeoTIFF in one strip, 250 m pixels."""
    height, width = values.shape
    body = values.astype("<i2").tobytes()
    tags = [(256, 4, 1, width), (257, 4, 1, height), (258, 3, 1, 16), (259, 3, 1, packing), (262, 3, 1, 1),
            (273, 4, 1, None), (277, 3, 1, 1), (278, 4, 1, height), (279, 4, 1, len(body)), (339, 3, 1, 2),
            (33550, 12, 3, None), (33922, 12, 6, None)]
    after = 8 + 2 + 12 * len(tags) + 4
    places = {33550: after, 33922: after + 24, 273: after + 72}
    head = struct.pack("<2sHIH", b"II", 42, 8, len(tags))
    for tag, kind, many, value in tags:
        head += struct.pack("<HHII", tag, kind, many, places.get(tag, value))
    return (head + struct.pack("<I", 0) + struct.pack("<3d", 250.0, 250.0, 0.0)
            + struct.pack("<6d", 0, 0, 0, west, north, 0) + body)


class _Service:
    """The window service.  ``does`` names its trouble, from the request
    after ``good`` ones on."""

    def __init__(self, fixture, does="answer", *, good=0, takes=0.0):
        self.asked, self.busy, self.most, owner = [], 0, 0, self
        self.lock = threading.Lock()
        values = fixture["wcs"]
        x0, _, _, y1 = fixture["window_m"]

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_GET(self):
                with owner.lock:
                    owner.asked.append(self.path)
                    trouble = does if len(owner.asked) > good else "answer"
                    owner.busy += 1
                    owner.most = max(owner.most, owner.busy)
                try:
                    time.sleep(takes)
                    self.answer(trouble)
                finally:
                    with owner.lock:
                        owner.busy -= 1

            def answer(self, trouble):
                if trouble.startswith("http "):
                    self.send_error(int(trouble.split()[1]))
                    return
                if trouble == "stands still":
                    time.sleep(3)
                    self.close_connection = True
                    return
                sort, body = "image/tiff", _geotiff(values, x0, y1)
                if trouble == "a page":
                    sort, body = "text/xml", b"<ows:ExceptionReport>msWCSGetCoverage</ows:ExceptionReport>"
                elif trouble == "a page called a picture":
                    body = b"<ows:ExceptionReport>msWCSGetCoverage</ows:ExceptionReport>"
                elif trouble == "fewer pixels":
                    body = _geotiff(values[::2, ::2], x0, y1)
                elif trouble == "another place":
                    body = _geotiff(values, x0 + 250.0, y1)
                elif trouble == "unreadable":
                    body = _geotiff(values, x0, y1, packing=8)
                elif trouble == "no soil":
                    body = _geotiff(np.zeros_like(values), x0, y1)
                elif trouble == "endless":
                    body = body + b"\0" * (3 << 20)
                self.send_response(200)
                self.send_header("Content-Type", sort)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if trouble == "cut off":
                    body = body[:len(body) // 2]
                    self.close_connection = True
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


def _rows(service_base: str, files_base: str):
    wcs, files = hf.SOILGRIDS_SOURCES
    assert (wcs.source_id, files.source_id) == ("isric-wcs", "isric-files")
    return (replace(wcs, url=wcs.url.replace("https://maps.isric.org", service_base)),
            replace(files, url=files.url.replace("https://files.isric.org", files_base)))


def _same_values(windows, fixture):
    assert list(windows) == [(c, d) for c in hf.SOILGRIDS_COMPONENTS for d in hf.SOILGRIDS_DEPTHS]
    for item in windows.values():
        np.testing.assert_array_equal(recorded._read_window(item.path), fixture["wcs"])


def test_the_service_alone_gives_the_file_servers_files(tmp_path, monkeypatch, capsys):
    fixture = recorded._fixture()
    with _Service(fixture, takes=0.05) as asked, tiles._Web(fixture) as files:
        rows = _rows(asked.base, files.base)
        monkeypatch.setattr(hf, "SOILGRIDS_SOURCES", rows)
        windows = hf.fetch_soilgrids(fixture["bbox"], tmp_path / "service")
        said = capsys.readouterr().err
        assert len(asked.asked) == len(set(asked.asked)) == 15 and files.asked == []
        assert 1 < asked.most <= service.LAYERS_AT_ONCE == 4
        assert urllib.parse.urlsplit(asked.base).netloc in said and ONE_LINE not in said
        _same_values(windows, fixture)
        assert set(windows.sources.values()) == {"isric-wcs"} and windows.refusals == {}
        assert windows.receipt()["transfer"]["isric-wcs"]["requests"] == 15
        assert not any(item.cache_hit for item in windows.values())
        # The same pixels are the same file, whichever source gave them.
        other = hf.fetch_soilgrids(fixture["bbox"], tmp_path / "files", sources=rows[1:])
        assert [item.sha256 for item in other.values()] == [item.sha256 for item in windows.values()]
        # A second preparation finds them and asks nobody.
        again = hf.fetch_soilgrids(fixture["bbox"], tmp_path / "service")
        assert len(asked.asked) == 15 and set(again.sources.values()) == {"isric-wcs"}


@pytest.mark.parametrize("does, said", [
    ("http 400", "HTTP 400"), ("http 503", "HTTP 503"), ("http 404", "HTTP 404"),
    ("a page", "text/xml in place of a GeoTIFF"), ("a page called a picture", "not a GeoTIFF"),
    ("fewer pixels", "pixels for"), ("another place", "another place"), ("unreadable", "cannot be read"),
    ("no soil", "no soil in it"), ("endless", "more than the window can hold"),
    ("cut off", "early"), ("stands still", "")])
def test_whatever_goes_wrong_is_tried_once_and_said_once(tmp_path, monkeypatch, capsys, does, said):
    monkeypatch.setattr(service, "ANSWER_WITHIN_S", 0.5)
    fixture = recorded._fixture()
    with _Service(fixture, does) as asked, tiles._Web(fixture) as files:
        monkeypatch.setattr(hf, "SOILGRIDS_SOURCES", _rows(asked.base, files.base))
        windows = hf.fetch_soilgrids(fixture["bbox"], tmp_path / "first")
        lines = [line for line in capsys.readouterr().err.splitlines() if ONE_LINE in line]
        # A good beginning lets others go before the trouble shows in the body.
        assert len(asked.asked) == 1 or (
            does not in ("http 400", "http 503", "http 404", "a page", "stands still")
            and len(asked.asked) <= service.LAYERS_AT_ONCE)
        assert len(lines) == 1 and said in lines[0]
        assert urllib.parse.urlsplit(files.base).netloc in lines[0]
        _same_values(windows, fixture)
        assert set(windows.sources.values()) == {"isric-files"}
        assert said in windows.refusals["isric-wcs"]
        assert not list((tmp_path / "first" / "soilgrids_v2").glob("*.answer*"))
        # The next domain of the same run: not asked, not said.
        count = len(asked.asked)
        _same_values(hf.fetch_soilgrids(fixture["bbox"], tmp_path / "second"), fixture)
        err = capsys.readouterr().err
        assert len(asked.asked) == count and ONE_LINE not in err
        assert "for this domain from " + urllib.parse.urlsplit(files.base).netloc in err


@pytest.mark.parametrize("how", ["nobody there", "never opens"])
def test_a_connection_that_does_not_open_costs_one_wait(tmp_path, monkeypatch, capsys, how):
    assert service.OPEN_WITHIN_S == 8.0
    monkeypatch.setattr(service, "OPEN_WITHIN_S", 0.6)
    fixture = recorded._fixture()
    shut, waiting = socket.socket(), []
    shut.bind(("127.0.0.1", 0))
    if how == "never opens":        # its line of callers is full: a new one gets no answer
        shut.listen(0)
        for _ in range(4):
            caller = socket.socket()
            caller.setblocking(False)
            caller.connect_ex(shut.getsockname())
            waiting.append(caller)
    try:
        with tiles._Web(fixture) as files:
            monkeypatch.setattr(hf, "SOILGRIDS_SOURCES", _rows(
                f"http://127.0.0.1:{shut.getsockname()[1]}", files.base))
            told = []
            refuse = service.WindowService._refuse
            monkeypatch.setattr(service.WindowService, "_refuse", lambda self, *a, **k: (
                told.append(time.monotonic() - began), refuse(self, *a, **k)))
            began = time.monotonic()
            _same_values(hf.fetch_soilgrids(fixture["bbox"], tmp_path / "one"), fixture)
            assert told[0] < 2.0
            _same_values(hf.fetch_soilgrids(fixture["bbox"], tmp_path / "two"), fixture)
            lines = [line for line in capsys.readouterr().err.splitlines() if ONE_LINE in line]
            assert len(lines) == 1
            if how == "never opens":
                assert "no connection within 0.6 s" in lines[0]
    finally:
        for one in (*waiting, shut):
            one.close()


def test_a_connection_that_opens_after_the_refusal_sends_nothing(tmp_path, monkeypatch):
    fixture = recorded._fixture()
    with _Service(fixture) as asked, tiles._Web(fixture) as files:
        rows = _rows(asked.base, files.base)
        monkeypatch.setattr(hf, "SOILGRIDS_SOURCES", rows)
        connect = kept_connections.http.client.HTTPConnection.connect

        def refused_meanwhile(self):
            connect(self)
            if asked.base.endswith(f":{self.port}"):
                service._run_of(rows[0]).refused = "HTTP 400"

        monkeypatch.setattr(kept_connections.http.client.HTTPConnection, "connect", refused_meanwhile)
        _same_values(hf.fetch_soilgrids(fixture["bbox"], tmp_path), fixture)
        assert asked.asked == []


def test_what_came_before_the_trouble_stays(tmp_path, monkeypatch, capsys):
    fixture = recorded._fixture()
    with _Service(fixture, "http 500", good=6) as asked, tiles._Web(fixture) as files:
        monkeypatch.setattr(hf, "SOILGRIDS_SOURCES", _rows(asked.base, files.base))
        windows = hf.fetch_soilgrids(fixture["bbox"], tmp_path)
        _same_values(windows, fixture)
        given = [layer for layer, source in windows.sources.items() if source == "isric-wcs"]
        assert 3 <= len(given) <= 6 and len(asked.asked) <= 6 + service.LAYERS_AT_ONCE
        assert set(windows.sources.values()) == {"isric-wcs", "isric-files"}
        # The file server is asked for the others alone.  (By their tables:
        # the recording has one table, so every layer names the same tiles.)
        tables = {path.rsplit("/", 1)[-1] for path, _ in files.asked if path.endswith(".vrt")}
        assert tables == {f"{layer}_Q0.5.vrt" for layer in windows.sources if layer not in given}
        assert capsys.readouterr().err.count(ONE_LINE) == 1


@pytest.mark.parametrize("does", ["answer", "http 400"])
def test_domains_side_by_side_share_the_four_and_the_refusal(tmp_path, monkeypatch, capsys, does):
    fixture = recorded._fixture()
    with _Service(fixture, does, takes=0.05) as asked, tiles._Web(fixture) as files:
        monkeypatch.setattr(hf, "SOILGRIDS_SOURCES", _rows(asked.base, files.base))
        got = {}
        both = [threading.Thread(target=lambda n=n: got.update({
            n: hf.fetch_soilgrids(fixture["bbox"], tmp_path / str(n))})) for n in range(2)]
        for one in both:
            one.start()
        for one in both:
            one.join()
        for windows in got.values():
            _same_values(windows, fixture)
        assert len(got) == 2 and asked.most <= service.LAYERS_AT_ONCE
        assert len(asked.asked) == (30 if does == "answer" else 1)
        assert capsys.readouterr().err.count(ONE_LINE) == (0 if does == "answer" else 1)


def _in_a_new_run(rows, bbox, cache, answers):
    kept_connections.urllib.request.getproxies = dict
    hf.SOILGRIDS_SOURCES = rows
    windows = hf.fetch_soilgrids(hf.FootprintBBox(**bbox), cache)
    answers.put(sorted(set(windows.sources.values())))


def test_the_next_run_asks_the_service_again(tmp_path, monkeypatch):
    fixture, box = recorded._fixture(), recorded._fixture()["bbox"]
    with _Service(fixture, "answer") as asked, tiles._Web(fixture) as files:
        rows = _rows(asked.base, files.base)
        monkeypatch.setattr(hf, "SOILGRIDS_SOURCES", rows)
        service._run_of(rows[0]).refused = "HTTP 400"
        windows = hf.fetch_soilgrids(box, tmp_path / "this")
        assert set(windows.sources.values()) == {"isric-files"} and asked.asked == []
        context = multiprocessing.get_context("spawn")
        answers = context.Queue()
        # Its cache holds the windows' folder of the run before, less the windows.
        for path in (tmp_path / "this" / "soilgrids_v2").glob("*_Q0.5_x*"):
            path.unlink()
        run = context.Process(target=_in_a_new_run, args=(rows, {
            name: getattr(box, name) for name in ("lat_min", "lat_max", "lon_min", "lon_max")},
            tmp_path / "this", answers))
        run.start()
        assert answers.get(timeout=120) == ["isric-wcs"] and len(asked.asked) == 15
        run.join(60)


def test_the_next_leg_in_one_process_asks_again(tmp_path, monkeypatch):
    from gpuwm import leg_server, wrfinput_forecast
    source, seen = hf.SOILGRIDS_SOURCES[0], []

    def leg(argv):
        seen.append(service.refused_this_run(source))
        service._run_of(source).refused = "HTTP 400"

    monkeypatch.setattr(wrfinput_forecast, "main", leg)
    monkeypatch.setattr(leg_server, "_start_beside", lambda argv: None)
    for _ in range(2):
        assert leg_server._run_leg(leg_server._InProcessWorker(), [], str(tmp_path / "leg.log")) == 0
    assert seen == [False, False]


def test_a_copy_that_refuses_hands_over_to_the_service(tmp_path, monkeypatch):
    fixture = recorded._fixture()
    with _Service(fixture) as asked, tiles._Web(fixture) as files:
        monkeypatch.setattr(hf, "SOILGRIDS_SOURCES", _rows(asked.base, files.base))
        monkeypatch.setenv(hf.SOILGRIDS_COPY_ENV, str(tmp_path / "no copy here"))
        windows = hf.fetch_soilgrids(fixture["bbox"], tmp_path / "cache")
        _same_values(windows, fixture)
        assert set(windows.sources.values()) == {"isric-wcs"} and files.asked == []


def test_a_full_disk_is_not_the_services_fault(tmp_path, monkeypatch, capsys):
    fixture = recorded._fixture()

    def full(partial, path, **_more):
        raise OSError(28, "No space left on device", str(path))

    with _Service(fixture) as asked, tiles._Web(fixture) as files:
        rows = _rows(asked.base, files.base)
        monkeypatch.setattr(hf, "SOILGRIDS_SOURCES", rows)
        with monkeypatch.context() as one:
            one.setattr(hf, "_publish_partial", full)
            with pytest.raises(OSError, match="No space left"):
                hf.fetch_soilgrids(fixture["bbox"], tmp_path)
        assert files.asked == [] and ONE_LINE not in capsys.readouterr().err
        assert not service.refused_this_run(rows[0])
        _same_values(hf.fetch_soilgrids(fixture["bbox"], tmp_path), fixture)

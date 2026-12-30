"""gpuwm/start_files.py: what a start reads beside its forcing is said, resumed and fetched once.

The breakage: on 29 Dec 2026 a 12 km GFS start stood for 18 to 31 minutes without a word while 27.9 MB of HRRR soil
came in at 10 to 29 kB/s, was taken for a deadlock twice, and began again at the first byte each time it was ended.
Every answer here comes from a server of this file; no network is asked.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tarfile
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm import start_files
from gpuwm.ingest import deep_soil_donor, lake_ice, land_state, snow_analysis

CYCLE = datetime(2023, 3, 31, 18)
_NAMES = ("AIR", "SOIL", "WATER", "ICE")


def message(name: str, size: int = 40_000, when: datetime = CYCLE) -> bytes:
    """A GRIB2 message as far as its frame goes: the date, the parameter (its place in _NAMES) and ``size`` bytes."""
    one = bytes([0, 0, 0, 21, 1, 0, 7, 0, 0, 2, 1, 1]) + when.year.to_bytes(2, "big") + bytes(
        [when.month, when.day, when.hour, when.minute, when.second, 0, 1])
    four = bytearray(34)
    four[:5] = (34).to_bytes(4, "big") + b"\4"
    four[9], four[10], four[22] = 0, _NAMES.index(name), 106
    room = size - 16 - len(one) - len(four) - 5 - 4
    data = (room + 5).to_bytes(4, "big") + b"\7" + bytes(k * (3 + _NAMES.index(name)) % 251 for k in range(room))
    return b"GRIB\0\0\2\2" + size.to_bytes(8, "big") + one + bytes(four) + data + b"7777"


PUBLISHED = b"".join(map(message, _NAMES))
WANTED = message("SOIL") + message("ICE")          # two pieces: WATER lies between them
INDEX = "".join(f"{k + 1}:{k * 40_000}:d=2023033118:{name}:surface:anl:\n" for k, name in enumerate(_NAMES)).encode()


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 0), Handler)
        self.files = {"/a.grib2": PUBLISHED, "/a.grib2.idx": INDEX, "/b.grib2": PUBLISHED, "/b.grib2.idx": INDEX,
                      "/c.grib2": PUBLISHED, "/c.grib2.idx": INDEX}
        self.status, self.edition = {}, '"1"'
        self.asked = []                             # (method, path, first byte or None)
        self.give = lambda path, first, body: [body]
        self.over = threading.Event()
        self.lock = threading.Lock()

    def url(self, name):
        return f"http://127.0.0.1:{self.server_address[1]}/{name}"

    def data(self):
        return [(path, first) for method, path, first in self.asked if method == "GET" and first is not None]

    def handle_error(self, *_):
        pass


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def answer(self, method):
        server, body = self.server, self.server.files.get(self.path)
        asked = self.headers.get("Range")
        first, last = (int(part) for part in asked[6:].split("-")) if asked else (None, None)
        with server.lock:
            server.asked.append((method, self.path, first))
        status = server.status.get(self.path, 200 if body is not None else 404)
        if status != 200:
            self.send_error(status)
            return
        self.send_response(206 if asked else 200)
        if asked:
            self.send_header("Content-Range", f"bytes {first}-{last}/{len(body)}")
            body = body[first:last + 1]
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("ETag", server.edition)
        self.end_headers()
        if method == "HEAD":
            return
        for part in server.give(self.path, first, body) if asked else [body]:
            if isinstance(part, bytes):
                self.wfile.write(part)
                self.wfile.flush()
            elif server.over.wait(part):            # a pause
                return

    def do_GET(self):
        self.answer("GET")

    def do_HEAD(self):
        self.answer("HEAD")


@pytest.fixture
def server():
    server = Server()
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    yield server
    server.over.set()
    server.shutdown()
    server.server_close()


@pytest.fixture(autouse=True)
def quick(monkeypatch, tmp_path):
    monkeypatch.delenv("GPUWM_OFFLINE", raising=False)
    monkeypatch.setenv("GPUWM_FETCH_LOCK_ROOT", str(tmp_path / "locks"))
    monkeypatch.setenv("GPUWM_FETCH_CONNECTION_DIR", str(tmp_path / "connections"))
    monkeypatch.setattr(start_files, "STALL_S", 0.5)
    monkeypatch.setattr(start_files, "_sleep", lambda seconds: None)


def _select(rows):
    found = tuple(k for k, row in enumerate(rows) if row.variable in ("SOIL", "ICE"))
    if len(found) != 2:
        raise ValueError(f"the index holds {len(found)} of 2 records")
    return found


def donor(path: Path, *urls: str, **more) -> start_files.StartFile:
    from tools.download_hrrr_native_subset import _parse_index

    return start_files.StartFile(kind="soil", what="the soil of the test", why="it is wanted", urls=urls, path=path,
                                 about_bytes=80_000,
                                 records=start_files.Records(_parse_index, _select, lambda url: url + ".idx"), **more)


def in_pieces(body: bytes, size: int, pause: float = 0.0):
    for at in range(0, len(body), size):
        yield body[at:at + size]
        if pause:
            yield pause


# --- Said, checked, kept -------------------------------------------------------------------------------------------------

def test_a_file_is_announced_before_the_first_request_and_kept_whole(server, tmp_path, capsys, monkeypatch):
    said, say = [], start_files._say
    monkeypatch.setattr(start_files, "_say", lambda text: (said.append((len(server.asked), text)), say(text)))
    file = donor(tmp_path / "cache" / "soil.grib2", server.url("a.grib2"))
    assert file.listing() == {"kind": "soil", "name": "the soil of the test", "why": "it is wanted",
                              "url": server.url("a.grib2"), "mirrors": [], "bytes": 80_000, "path": str(file.path),
                              "cached": False} and not server.asked
    assert start_files.fetch(file).read_bytes() == WANTED
    before, line = said[0]
    assert before == 0 and all(word in line for word in ("the soil of the test", "0.1 MB", "it is wanted", str(file.path)))
    assert [entry.name for entry in file.path.parent.iterdir()] == ["soil.grib2"]
    asked = len(server.asked)
    assert start_files.fetch(file) == file.path and len(server.asked) == asked and file.listing()["cached"]


def test_a_slow_line_that_delivers_is_never_given_up(server, tmp_path):
    server.give = lambda path, first, body: in_pieces(body, 2_000, 0.1)       # 2 s, four times the stall limit
    began = time.monotonic()
    assert start_files.fetch(donor(tmp_path / "soil.grib2", server.url("a.grib2"))).read_bytes() == WANTED
    assert time.monotonic() - began > 1.5
    assert len(server.data()) == 2                  # one connection for each piece


@pytest.mark.parametrize("how", ("stall", "cut"))
def test_a_broken_connection_goes_on_where_it_stopped(server, tmp_path, capsys, how):
    def give(path, first, body):
        if len([one for one in server.data() if one[1] >= 120_000]) == 1 and first == 120_000:
            return [body[:15_000], 30.0] if how == "stall" else [body[:15_000]]
        return [body]

    server.give = give
    assert start_files.fetch(donor(tmp_path / "soil.grib2", server.url("a.grib2"))).read_bytes() == WANTED
    assert sorted(first for _, first in server.data()) == [40_000, 120_000, 135_000]
    assert "going on from byte 15,000 of 40,000" in capsys.readouterr().err


def test_a_line_that_stays_dead_ends_and_the_next_run_goes_on(server, tmp_path, capsys):
    file = donor(tmp_path / "soil.grib2", server.url("a.grib2"))
    server.give = lambda path, first, body: [body[:9_000]] if first in (40_000, 120_000) else [30.0]
    began = time.monotonic()
    with pytest.raises(start_files.StartFileUnavailable, match="no byte for 0.5 s") as caught:
        start_files.fetch(file)
    assert time.monotonic() - began < 20 and caught.value.no_network and not file.path.exists()
    assert "are not fetched again" in capsys.readouterr().err
    server.asked.clear()
    server.give = lambda path, first, body: [body]
    assert start_files.fetch(file).read_bytes() == WANTED
    assert sorted(first for _, first in server.data()) == [49_000, 129_000]
    assert "of it here already" in capsys.readouterr().err


def test_a_record_that_is_not_whole_is_never_kept(server, tmp_path):
    broken = bytearray(PUBLISHED)
    broken[79_998:80_000] = b"xx"                   # the end mark of SOIL
    server.files["/a.grib2"] = bytes(broken)
    file = donor(tmp_path / "soil.grib2", server.url("a.grib2"))
    with pytest.raises(start_files.StartFileUnavailable, match="not a whole file"):
        start_files.fetch(file)
    assert not file.path.exists()
    assert sorted(first for _, first in server.data()) == [40_000, 40_000, 120_000]      # the good piece only once
    server.files["/a.grib2"] = PUBLISHED
    assert start_files.fetch(file).read_bytes() == WANTED


def test_a_damaged_file_in_the_cache_is_fetched_again(server, tmp_path):
    file = donor(tmp_path / "soil.grib2", server.url("a.grib2"))
    file.path.write_bytes(WANTED[:50_000])
    assert not file.cached() and start_files.fetch(file).read_bytes() == WANTED


# --- Not to be had ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("status", (403, 404))
def test_a_refused_file_ends_at_once_and_an_older_one_may_stand_in(server, tmp_path, status):
    server.status["/a.grib2"] = status
    older = donor(tmp_path / "older.grib2", server.url("b.grib2"))
    file = donor(tmp_path / "soil.grib2", server.url("a.grib2"), older=(older,))
    with pytest.raises(start_files.StartFileUnavailable) as caught:
        start_files.fetch(file)
    assert caught.value.reasons == {server.url("a.grib2"): f"HTTP {status}"} and not caught.value.no_network
    assert len(server.asked) == 1 and "\n" not in str(caught.value)
    assert start_files.fetch(file, older=True) == older.path and older.path.read_bytes() == WANTED


def test_a_busy_server_is_asked_again(server, tmp_path, monkeypatch):
    waited = []

    def sleep(seconds):
        waited.append(seconds)
        server.status.clear()

    monkeypatch.setattr(start_files, "_sleep", sleep)
    server.status["/a.grib2"] = 503
    assert start_files.fetch(donor(tmp_path / "soil.grib2", server.url("a.grib2"))).read_bytes() == WANTED
    assert len(waited) == 1


def test_without_a_connection_the_error_says_so(tmp_path):
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{taken.getsockname()[1]}/a.grib2"
    with pytest.raises(start_files.StartFileUnavailable, match="the connection failed") as caught:
        start_files.fetch(donor(tmp_path / "soil.grib2", url, tries=2))
    assert caught.value.no_network


def test_offline_asks_nothing_and_names_the_command(server, tmp_path, monkeypatch):
    monkeypatch.setenv("GPUWM_OFFLINE", "1")
    older = donor(tmp_path / "older.grib2", server.url("b.grib2"))
    file = donor(tmp_path / "soil.grib2", server.url("a.grib2"), older=(older,))
    with pytest.raises(start_files.StartFileUnavailable, match="gpuwm fetch --prefetch CONFIG") as caught:
        start_files.fetch(file, older=True)
    assert caught.value.no_network and not server.asked
    older.path.write_bytes(WANTED)
    assert start_files.fetch(file, older=True) == older.path and not server.asked
    # Nor does it wait for another download's turn at an archive of one connection.
    monkeypatch.setattr(start_files, "ONE_CONNECTION_HOSTS", {f"127.0.0.1:{server.server_address[1]}"})
    monkeypatch.setattr(start_files, "HOST_WAIT_S", 0.0)
    monkeypatch.delenv("GPUWM_OFFLINE")
    held, over = threading.Event(), threading.Event()

    def other():
        with start_files._host_turn(file):
            held.set()
            over.wait(60)

    thread = threading.Thread(target=other)
    thread.start()
    assert held.wait(60)
    try:
        with pytest.raises(start_files.StartFileUnavailable, match="another process"):
            start_files.fetch(file)
        monkeypatch.setenv("GPUWM_OFFLINE", "1")
        with pytest.raises(start_files.StartFileUnavailable, match="--prefetch CONFIG"):
            start_files.fetch(file)
    finally:
        over.set()
        thread.join(60)
    assert not server.asked


def test_a_cache_that_cannot_be_written_is_said_and_not_a_crash(server, tmp_path):
    (tmp_path / "cache").write_text("a file where the folder should be")
    with pytest.raises(start_files.StartFileUnavailable, match="could not be kept as") as caught:
        start_files.fetch(donor(tmp_path / "cache" / "soil.grib2", server.url("a.grib2")))
    assert not caught.value.no_network


# --- Several places ------------------------------------------------------------------------------------------------------

def test_each_place_is_tried_once_and_the_fastest_stays(server, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(start_files, "SLOW_AFTER_S", 0.4)
    monkeypatch.setattr(start_files, "SLOW_LEFT_BYTES", 1_000)
    pause = {"/a.grib2": 0.10, "/b.grib2": 0.04, "/c.grib2": 0.20}
    server.give = lambda path, first, body: in_pieces(body, 500, pause[path])
    file = donor(tmp_path / "soil.grib2", *(server.url(f"{name}.grib2") for name in "abc"))
    assert start_files.fetch(file).read_bytes() == WANTED
    order = [path for path, _ in server.data()]
    assert [path for k, path in enumerate(order) if k == 0 or path != order[k - 1]] == [
        "/a.grib2", "/b.grib2", "/c.grib2", "/b.grib2"]
    held = {}
    for _, first in server.data():                  # each connection goes on where the one before it stopped
        piece = 40_000 if first < 120_000 else 120_000
        assert first >= held.get(piece, 0)
        held[piece] = first
    assert "slower than 200 kB/s" in capsys.readouterr().err


def test_a_slow_place_stays_when_there_is_no_other(server, tmp_path, monkeypatch):
    monkeypatch.setattr(start_files, "SLOW_AFTER_S", 0.2)
    monkeypatch.setattr(start_files, "SLOW_LEFT_BYTES", 1_000)
    server.give = lambda path, first, body: in_pieces(body, 2_000, 0.03)
    assert start_files.fetch(donor(tmp_path / "soil.grib2", server.url("a.grib2"))).read_bytes() == WANTED
    assert len(server.data()) == 2


def test_the_next_place_answers_when_the_first_refuses_or_differs(server, tmp_path):
    server.status["/a.grib2"] = 404
    server.files["/b.grib2.idx"] = INDEX.replace(b"SOIL", b"SAND")
    file = donor(tmp_path / "soil.grib2", *(server.url(f"{name}.grib2") for name in "abc"))
    assert start_files.fetch(file).read_bytes() == WANTED
    assert {path for path, _ in server.data()} == {"/c.grib2"}


def test_another_edition_at_the_next_place_is_not_mixed_in(server, tmp_path):
    server.files["/b.grib2"] = message("AIR", 50_000) + PUBLISHED[40_000:]
    server.files["/b.grib2.idx"] = INDEX.replace(b":40000:", b":50000:").replace(b":80000:", b":90000:").replace(
        b":120000:", b":130000:")
    server.give = lambda path, first, body: [body[:9_000]] if server.data().count((path, first)) == 1 else [body]
    file = donor(tmp_path / "soil.grib2", server.url("a.grib2"), server.url("b.grib2"))
    assert start_files.fetch(file).read_bytes() == WANTED
    assert {path for path, _ in server.data()} == {"/a.grib2"}


def test_an_archive_of_one_connection_gets_one(server, tmp_path, monkeypatch):
    monkeypatch.setattr(start_files, "ONE_CONNECTION_HOSTS", {f"127.0.0.1:{server.server_address[1]}"})
    for k in range(3):
        server.files[f"/{k}.gz"] = b"\x1f\x8b" + bytes(range(1, 200)) * 50
    server.give = lambda path, first, body: in_pieces(body, 2_000, 0.02)
    at_once, most, transfer = [], [], start_files._transfer

    def counted(*given):
        at_once.append(1)
        most.append(len(at_once))
        try:
            transfer(*given)
        finally:
            at_once.pop()

    monkeypatch.setattr(start_files, "_transfer", counted)
    files = [start_files.StartFile("ice", f"map {k}", "it is wanted", (server.url(f"{k}.gz"),), tmp_path / f"{k}.gz",
                                   good=lake_ice._gzip) for k in range(3)]
    threads = [threading.Thread(target=start_files.fetch, args=(file,)) for file in files]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert all(file.cached() for file in files) and most == [1, 1, 1]


# --- Whole files -----------------------------------------------------------------------------------------------------

def test_a_whole_file_goes_on_and_a_new_edition_begins_again(server, tmp_path, monkeypatch):
    with tarfile.open(tmp_path / "snow.tar", "w") as archive:
        (tmp_path / "member").write_bytes(bytes(range(256)) * 400)
        archive.add(tmp_path / "member", "member")
    body = server.files["/snow.tar"] = (tmp_path / "snow.tar").read_bytes()
    file = start_files.StartFile("snow", "the snow", "it is wanted", (server.url("snow.tar"),), tmp_path / "kept.tar",
                                 good=snow_analysis._whole_tar)
    monkeypatch.setattr(start_files, "ATTEMPTS", 1)
    for edition, starts in (('"1"', [0, 9_000]), ('"2"', [0, 9_000])):
        server.asked.clear()
        server.edition, server.give = edition, lambda path, first, part: [part[:9_000]] if first == 0 else [0.0]
        with pytest.raises(start_files.StartFileUnavailable):
            start_files.fetch(file)
        assert [first for _, first in server.data()] == starts
    server.give = lambda path, first, part: [part]
    assert start_files.fetch(file).read_bytes() == body and server.data()[-1][1] == 9_000


# --- Several processes -----------------------------------------------------------------------------------------------

def child(url: str, path: str) -> None:
    start_files.STALL_S = 5.0
    start_files.fetch(donor(Path(path), url))
    print("DONE", flush=True)


def _start(url, path):
    return subprocess.Popen(
        [sys.executable, "-c", f"import test_start_files as t; t.child({url!r}, {str(path)!r})"],
        env={**os.environ, "PYTHONPATH": os.pathsep.join([str(Path(__file__).parent), *filter(None, sys.path)])},
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def _until(true, seconds=60.0):
    end = time.monotonic() + seconds
    while not true():
        assert time.monotonic() < end, "it did not come to pass"
        time.sleep(0.02)


def test_two_processes_fetch_it_once(server, tmp_path):
    server.give = lambda path, first, body: in_pieces(body, 4_000, 0.1)
    path = tmp_path / "soil.grib2"
    both = [_start(server.url("a.grib2"), path) for _ in range(2)]
    ends = [process.communicate(timeout=120) for process in both]
    assert [process.returncode for process in both] == [0, 0], ends
    assert path.read_bytes() == WANTED and sorted(first for _, first in server.data()) == [40_000, 120_000]


@pytest.mark.skipif(not hasattr(signal, "SIGKILL"), reason="needs a process that ends without a word")
def test_a_killed_holder_lets_go_and_its_bytes_are_used(server, tmp_path):
    path = tmp_path / "soil.grib2"
    folder = tmp_path / ".soil.grib2.pieces"
    server.give = lambda path, first, body: [*in_pieces(body[:20_000], 1_000, 0.15), 60.0]
    holder = _start(server.url("a.grib2"), path)
    _until(lambda: len(list(folder.glob("*.kept"))) == 2)
    waiting = _start(server.url("a.grib2"), path)
    time.sleep(1.5)
    assert waiting.poll() is None and len(server.data()) == 2       # it waits, and asks for nothing of its own
    server.give = lambda path, first, body: [body]
    holder.send_signal(signal.SIGKILL)
    holder.communicate(timeout=30)
    out, err = waiting.communicate(timeout=60)
    assert waiting.returncode == 0 and "DONE" in out, err
    assert path.read_bytes() == WANTED
    again = [first for _, first in server.data()][2:]
    assert len(again) == 2 and all(first not in (40_000, 120_000) for first in again), again


# --- The same bytes on this computer -----------------------------------------------------------------------------------

def test_the_forcing_folders_own_file_is_taken_first(server, tmp_path, capsys):
    forcing = tmp_path / "forcing"
    forcing.mkdir()
    kinds = {(2, 0, _NAMES.index(name), 106) for name in ("SOIL", "ICE")}
    local = start_files.records_from((forcing,), ("hrrr.t18z.grib2",), CYCLE, kinds, 2)
    (forcing / "hrrr.t18z.grib2").write_bytes(PUBLISHED)
    file = donor(tmp_path / "soil.grib2", server.url("a.grib2"), local=local)
    assert start_files.fetch(file).read_bytes() == WANTED and not server.asked
    assert "nothing to fetch" in capsys.readouterr().err
    # The same name of another day, and a file that ends early, are not the same bytes.
    for wrong in (b"".join(message(name, when=CYCLE - timedelta(days=1)) for name in _NAMES), PUBLISHED[:-9]):
        file.path.unlink()
        server.asked.clear()
        (forcing / "hrrr.t18z.grib2").write_bytes(wrong)
        assert start_files.fetch(file).read_bytes() == WANTED and server.asked


# --- What a start will ask for -----------------------------------------------------------------------------------------

@pytest.fixture
def caches(monkeypatch, tmp_path):
    for name in ("GPUWM_LAND_STATE_CACHE", "GPUWM_SNOW_ANALYSIS_CACHE", "GPUWM_SURFACE_OBS_CACHE"):
        monkeypatch.setenv(name, str(tmp_path / name))
    for name in ("GPUWM_SNOW_ANALYSIS", "GPUWM_SOIL_LAND_STATE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("gpuwm.nomads_governor.paced_urlopen", lambda *a, **k: pytest.fail("a listing asked the network"))
    return tmp_path


def _grid(south=38.0, west=-96.0):
    lat, lon = np.meshgrid(np.linspace(south, south + 4, 5), np.linspace(west, west + 4, 6), indexing="ij")
    return SimpleNamespace(latlon_mass=lambda: (lat, lon))


def test_the_settings_decide_what_is_wanted(caches, monkeypatch):
    def kinds(grid=None, **given):
        asked = {"sf_surface_physics": 3, "source": "gfs", **given}
        return [file.kind for file in start_files.wanted(grid or _grid(), CYCLE, **asked)]

    assert kinds() == ["soil", "snow", *["snow-hours"] * 5, "ice"]
    assert kinds(sf_surface_physics=2) == ["snow", *["snow-hours"] * 5, "ice"]
    assert "soil" not in kinds(source="hrrr") and "soil" not in kinds(source="noaa-hrrr-native-hybrid-grib2")
    assert "ice" not in kinds(source="hrrr")
    assert kinds(_grid(48.0, 5.0)) == ["ice"]       # outside the United States
    assert kinds(kinds=("ice", "soil")) == ["ice", "soil"]
    monkeypatch.setenv("GPUWM_SNOW_ANALYSIS", "off")
    monkeypatch.setenv("GPUWM_SOIL_LAND_STATE", "off")
    assert kinds() == ["ice"]
    with pytest.raises(ValueError, match="soil, snow, snow-hours, ice"):
        kinds(kinds=("terrain",))


def test_every_wanted_file_says_name_address_size_and_place(caches):
    for file in start_files.wanted(_grid(), CYCLE, sf_surface_physics=3, source="gfs"):
        row = json.loads(json.dumps(file.listing()))
        assert row["name"] and row["why"] and row["url"].startswith("https://") and row["bytes"] > 100_000
        assert Path(row["path"]).is_relative_to(caches) and row["cached"] is False


def test_the_hours_begin_at_the_snow_analysis_that_is_here(caches):
    def hours():
        return [file.path.name[:10] for file in start_files.wanted(
            _grid(), CYCLE, sf_surface_physics=3, source="gfs", kinds=("snow-hours",))]

    assert hours() == ["2023033106", "2023033109", "2023033112", "2023033115", "2023033118"]
    (snow,) = start_files.wanted(_grid(), CYCLE, sf_surface_physics=3, source="gfs", kinds=("snow",))
    assert [file.path.name for file in (snow, *snow.older)] == ["SNODAS_20230331.tar", "SNODAS_20230330.tar"]
    before = snow.older[0].path
    before.parent.mkdir(parents=True)
    with tarfile.open(before, "w") as archive:
        archive.add(__file__, "member")
    assert hours()[0] == "2023033006" and len(hours()) == 13


def test_the_files_a_start_reads_are_the_ones_named(caches, monkeypatch):
    """One place in the cache: what is fetched beforehand is what the preparation finds."""
    asked = []
    monkeypatch.setattr(start_files, "fetch", lambda file, **_: asked.append(file.path) or file.path)
    named = {file.path for file in start_files.wanted(_grid(), CYCLE, sf_surface_physics=3, source="gfs")}
    land_state._fetch_donor_file(land_state.load_rules()["donors"][0], CYCLE, land_state._cache_root(
        SimpleNamespace(cache_dir=None)))
    row = snow_analysis.load_rules()["analyses"][0]
    snow_analysis._fetch(row, datetime(2023, 3, 31, 6), snow_analysis._cache_root())
    monkeypatch.setattr(snow_analysis, "_carry_decode", lambda *_: 1 / 0)
    snow_analysis.carry_to_start(row, datetime(2023, 3, 31, 6), CYCLE, *(np.zeros((2, 2)),) * 4)
    monkeypatch.setattr(lake_ice, "_sha256", lambda path: "")
    lake_ice.acquire_observed_lake_ice(CYCLE)
    assert named <= set(asked)


# --- What it does to the start, and what the progress file says ---------------------------------------------------------

def test_without_the_soil_the_start_keeps_its_own_and_one_sentence_says_so(caches, monkeypatch, capsys):
    from test_land_state_in_rust import State

    def refuse(file, **_):
        raise start_files.StartFileUnreachable(f"{file.what} could not be fetched (host: no byte for 30 s)")

    monkeypatch.setattr(start_files, "fetch", refuse)
    state = State(*(np.full((9, 5, 6), 0.2, np.float32) for _ in range(2)), np.array([0, 1, 4, 10, 30, 60, 100, 160, 300]) / 100.0,
                  np.ones((5, 6), np.float32))
    kept, receipt = land_state.apply_land_state_donor(
        state, sf_surface_physics=3, context=land_state.land_state_context(_grid(), CYCLE), receipt={})
    said = [line for line in capsys.readouterr().err.splitlines() if "soil moisture" in line]
    assert kept is state and len(said) == 1 and "the index-remapped source moisture stays" in said[0]
    assert "no byte for 30 s" in said[0] and "no byte for 30 s" in receipt["donor"]


def test_the_progress_file_moves_while_a_file_comes(server, tmp_path):
    from gpuwm.gfs_direct import PREPARE_PHASES, _PreparePhases
    from gpuwm.go_cli import _progress_note

    note = tmp_path / "run.progress.json"
    phases = _PreparePhases(note)
    phases.enter(PREPARE_PHASES[1], files=3)
    before = json.loads(note.read_text())
    seen = []
    start_files.watch(phases.detail)
    try:
        def give(path, first, body):
            yield body[:20_000]
            _until(lambda: "detail" in json.loads(note.read_text()))
            seen.append((json.loads(note.read_text()), _progress_note(note)))
            yield body[20_000:]

        server.give = give
        start_files.fetch(donor(tmp_path / "soil.grib2", server.url("a.grib2")))
    finally:
        start_files._WATCHER = None
    during, line = seen[0]
    assert during["status"] == before["status"] and during["files"] == 3
    assert "the soil of the test" in during["detail"] and "the soil of the test" in line
    assert "detail" not in json.loads(note.read_text())


def test_the_deep_soil_takes_the_same_road(server, tmp_path):
    source = {"source_id": "deep", "transport": {"url": server.url("a.grib2") + "?{cycle:%H}{lead}", "index_suffix": ".idx",
                                                  "records": [["SOIL", "surface"], ["ICE", "surface"]],
                                                  "mirrors": [server.url("b.grib2")]}}
    path, receipt = deep_soil_donor._fetch(source, CYCLE, 6, tmp_path)
    assert path.read_bytes() == WANTED and receipt["records"] == 2 and receipt["cached"] is False
    asked = len(server.asked)
    assert deep_soil_donor._fetch(source, CYCLE, 6, tmp_path)[1]["cached"] and len(server.asked) == asked

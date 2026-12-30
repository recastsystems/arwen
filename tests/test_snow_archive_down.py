"""A start whose snow archive is down asks it once for each day, waits for no second try, and says in one line what it has.
A busy answer and a cut connection get one second question, later and beside the start.

Breakage it prevents: NSIDC's server refused connections on 29 Dec 2026.  A start asked it for one day's snow three times
ahead of its place and three times in it, then three times for the day before: 79 s of a 137 s forecast of a May day.
Every answer here comes from this computer; NSIDC is never asked.
"""

from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import socket
import sys
import threading
import time
from types import SimpleNamespace
from urllib.error import URLError

import numpy as np
import pytest

from gpuwm import start_beside, start_files
from gpuwm.ingest import lake_state, snow_analysis as sa
from test_snow_analysis import _grid, _tar

NEWEST, BEFORE, NEXT = ("SNODAS_20230427.tar", "SNODAS_20230426.tar", "SNODAS_20230428.tar")
START = datetime(2023, 4, 27, 6)        # the hour of the analysis: nothing is carried, no other archive is asked


@pytest.fixture
def archive(tmp_path, monkeypatch):
    """``archive(address)`` puts the snow archive there; ``.asked`` is what it was asked for since."""
    monkeypatch.delenv("GPUWM_SNOW_ANALYSIS", raising=False)
    monkeypatch.delenv("GPUWM_OFFLINE", raising=False)
    monkeypatch.setenv("GPUWM_SNOW_ANALYSIS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("GPUWM_FETCH_LOCK_ROOT", str(tmp_path / "locks"))
    monkeypatch.setenv("GPUWM_FETCH_CONNECTION_DIR", str(tmp_path / "connections"))
    monkeypatch.setattr(start_files, "STALL_S", 0.6)
    monkeypatch.setattr(start_files, "AGAIN_AFTER_S", 0.4)
    monkeypatch.setattr(lake_state, "_connection", lambda: dict(open_within_s=0.3, tries=2, pause_s=0.1, down_for_s=300))
    waited, asked, at_time, ask = [], [], [], start_files._ask

    def sleep(seconds):
        waited.append(seconds)
        time.sleep(seconds)

    monkeypatch.setattr(start_files, "_sleep", sleep)

    def counted(file, url, **how):
        if not url.startswith("http://127.0.0.1:"):         # the hours since the day before come from HRRR
            raise URLError(socket.gaierror(socket.EAI_NONAME, "this test asks no other computer"))
        asked.append(url.rsplit("/", 1)[1])
        at_time.append(time.monotonic())
        return ask(file, url, **how)

    monkeypatch.setattr(start_files, "_ask", counted)
    rules = copy.deepcopy(sa.load_rules())

    def at(address):
        rules["analyses"][0]["transport"]["url"] = f"http://{address}/SNODAS_{{date:%Y%m%d}}.tar"
        monkeypatch.setattr(sa, "_RULES", rules)
        monkeypatch.setattr(start_files, "ONE_CONNECTION_HOSTS", start_files.ONE_CONNECTION_HOSTS | {address})

    at.asked, at.waited, at.at_time, at.cache = asked, waited, at_time, tmp_path / "cache" / "snodas-conus"
    return at


@pytest.fixture
def served(tmp_path):
    """An archive that answers: ``.files`` are posted, ``.status`` is what it says to everything while it is set, ``.busy``
    the answers it gives first, one a question (a status, or "cut" for a connection that ends without one), and ``.breaks``
    the bytes after which it cuts each further transfer."""
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body, first = running.files.get(self.path[1:]), running.busy.pop(0) if running.busy else None
            if first == "cut":
                self.close_connection = True
                return
            status, asked = first or running.status or (404 if body is None else 200), self.headers.get("Range")
            if status == 200 and asked:
                start, end = (int(part) for part in asked[6:].split("-"))
                size, body, status = len(body), body[start:end + 1], 206
            self.send_response(status)
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(len(body) if status < 300 else 0))
            self.end_headers()
            if status < 300 and self.command == "GET":
                self.wfile.write(body[:running.breaks.pop(0)] if running.breaks else body)
                self.wfile.flush()
            self.close_connection = True

        do_HEAD = do_GET

        def log_message(self, *_):
            pass

    running = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    running.files, running.status, running.address = {}, None, f"127.0.0.1:{running.server_port}"
    running.busy, running.breaks = [], []
    threading.Thread(target=running.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    snow = np.full((30, 40), 500, np.int16)
    _tar(tmp_path / "day.tar", snow, snow * 2)
    running.day = (tmp_path / "day.tar").read_bytes()
    yield running
    running.shutdown()
    running.server_close()


@pytest.fixture
def silent():
    """An address that takes a connection and never answers."""
    listening = socket.create_server(("127.0.0.1", 0))
    yield f"127.0.0.1:{listening.getsockname()[1]}"
    listening.close()


@pytest.fixture
def full():
    """An address that opens no connection: its queue is full."""
    if not sys.platform.startswith("linux"):
        pytest.skip("a full queue refuses a connection here")
    listening = socket.create_server(("127.0.0.1", 0), backlog=0)
    waiting = [socket.socket() for _ in range(4)]
    for one in waiting:
        one.setblocking(False)
        one.connect_ex(listening.getsockname())
    yield f"127.0.0.1:{listening.getsockname()[1]}"
    for one in (*waiting, listening):
        one.close()


@pytest.fixture
def closed():
    """An address nobody listens at: it refuses."""
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        yield f"127.0.0.1:{taken.getsockname()[1]}"


def _context(when=START):
    lat, lon = _grid()
    return SimpleNamespace(valid_time=when, latitude=lat, longitude=lon, forcing=(),
                           grid=SimpleNamespace(latlon_mass=lambda: (lat, lon)))


def _start(when=START, waits=30.0):
    """What a start does: it asks beside its forcing, and lays the snow down ``waits`` seconds later at the latest.
    ``(forcing's fields, fields, receipt)``."""
    context = _context(when)
    ahead = [file for file in sa.wanted_files(context) if not file.cached()]
    _start.beside = start_beside.Beside(
        [(file.what, lambda file=file: [start_files.fetch(file, older=True)]) for file in ahead],
        lambda line: print(f"note: start: {line}", file=sys.stderr)).start()
    _start.beside.join(waits)
    fields = {"SNOW": np.full(context.latitude.shape, 7.0, np.float32),
              "SNOWH": np.full(context.latitude.shape, 0.035, np.float32)}
    return fields, *sa.apply_snow_analysis(fields, context=context, landmask=np.ones(context.latitude.shape))


def _age(archive, name, by):
    note = archive.cache / f"{name}.refused.json"
    held = json.loads(note.read_text(encoding="utf-8"))
    held["asked"] = (datetime.fromisoformat(held["asked"]) - by).isoformat()
    note.write_text(json.dumps(held), encoding="utf-8")


@pytest.mark.parametrize("how, why", [("closed", "Connection refused"), ("full", "no connection within 0.3 s"),
                                      ("silent", "no byte for 0.6 s")])
def test_an_archive_that_is_down_is_asked_once_and_the_forcings_snow_stays(how, why, archive, request, capfd):
    if how == "closed" and sys.platform == "win32":
        why = "refused"
    address = request.getfixturevalue(how)
    archive(address)
    fields, out, receipt = _start()
    assert out is fields                                    # the forcing's snow, untouched, as after the long wait
    assert archive.asked == [NEWEST] and archive.waited == []
    assert why in receipt["analysis"] and receipt["analysis"].startswith("none: snodas-conus")
    lines = capfd.readouterr().err.splitlines()
    told = [line for line in lines if not line.startswith(start_files.TAG)]
    assert len(told) == 1 and told[0].startswith(
        f"warning: snow: this start has the forcing's own snow, not the observed analysis snodas-conus: "
        f"2023-04-27 06Z {address}: ") and why in told[0]
    assert "2023-04-26 06Z not asked for, at the same server" in told[0] and "a start asks again from " in told[0]
    # Another start within the hour goes on at once and says the same.
    began = time.monotonic()
    fields, out, _ = _start()
    assert out is fields and archive.asked == [NEWEST] and time.monotonic() - began < 0.3
    assert capfd.readouterr().err.splitlines() == told


def test_the_next_days_start_asks_again(archive, closed, served):
    archive(closed)
    _start()
    served.files[NEXT] = served.day
    archive(served.address)
    rules = sa.load_rules()["analyses"][0]
    rules["members"] = {key: stem.replace("{date:%Y%m%d}", "20230427") for key, stem in rules["members"].items()}
    fields, out, receipt = _start(START + timedelta(days=1))
    assert receipt["analysis_time"] == "2023-04-28T06Z" and np.allclose(out["SNOW"], 500.0)


@pytest.mark.parametrize("first", [500, 503, 429, "cut"])
def test_one_busy_answer_does_not_cost_the_days_snow(first, archive, served, capfd):
    """A second question, not a quick one: AGAIN_AFTER_S or more after the first."""
    served.files[NEWEST], served.busy = served.day, [first]
    archive(served.address)
    fields, out, receipt = _start()
    assert receipt["analysis_time"] == "2023-04-27T06Z" and np.allclose(out["SNOW"], 500.0)
    assert archive.asked[:3] == [NEWEST, BEFORE, NEWEST]
    assert archive.at_time[2] - archive.at_time[0] >= start_files.AGAIN_AFTER_S
    assert "warning" not in capfd.readouterr().err and not (archive.cache / f"{NEWEST}.refused.json").exists()


def test_a_busy_archive_is_asked_twice_for_a_day_and_then_no_more(archive, served, capfd):
    served.status = 500
    archive(served.address)
    fields, out, receipt = _start()
    assert out is fields and archive.asked == [NEWEST, BEFORE, NEWEST, BEFORE]
    for first, second in ((0, 2), (1, 3)):
        assert archive.at_time[second] - archive.at_time[first] >= start_files.AGAIN_AFTER_S
    assert receipt["analysis"].count("HTTP 500") == 2 and capfd.readouterr().err.count("warning: snow:") == 1
    served.status, served.files[NEWEST] = None, served.day
    assert _start()[1]["SNOW"][0, 0] == 7.0 and len(archive.asked) == 4      # it counts for the hour
    _age(archive, NEWEST, start_files.REFUSAL_KEPT)
    assert np.allclose(_start()[1]["SNOW"], 500.0)


def test_no_start_waits_for_the_second_question(archive, served, monkeypatch):
    """It goes on with what it has, and then the question is not asked for it either; the next start asks it."""
    monkeypatch.setattr(start_files, "AGAIN_AFTER_S", 1.5)
    served.files[NEWEST], served.busy = served.day, [500]
    archive(served.address)
    began = time.monotonic()
    fields, out, receipt = _start(waits=0.5)
    assert out is fields and "HTTP 500" in receipt["analysis"] and time.monotonic() - began < 1.2
    _start.beside.join(10.0)
    assert archive.asked == [NEWEST, BEFORE]
    assert np.allclose(_start()[1]["SNOW"], 500.0) and archive.asked[2] == NEWEST


def test_a_day_before_that_is_here_is_kept_while_the_newest_is_asked_again(archive, served, monkeypatch):
    served.files[BEFORE], served.busy = served.day, [500]
    archive(served.address)
    members = sa.load_rules()["analyses"][0]["members"]     # the one tar of this test holds the 27th
    members.update({key: stem.replace("{date:%Y%m%d}", "20230427") for key, stem in members.items()})
    fields, out, receipt = _start()                         # the newest: HTTP 500, then not posted
    assert receipt["analysis_time"] == "2023-04-26T06Z" and (out["SNOW"] > 400.0).all()       # it melted for a day since
    assert archive.asked == [NEWEST, BEFORE, BEFORE, NEWEST]        # the size and the file of the day before


def test_a_transfer_that_breaks_goes_on_later_from_what_came(archive, served, capfd):
    served.files[NEWEST], served.breaks = served.day, [1000, 500]
    archive(served.address)
    assert np.allclose(_start()[1]["SNOW"], 500.0) and archive.asked == [NEWEST] * 4       # the size, then three pieces
    assert all(later - earlier >= start_files.AGAIN_AFTER_S for earlier, later in zip(archive.at_time[1:], archive.at_time[2:]))
    said = capfd.readouterr().err
    assert "going on from byte 1,000" in said and "going on from byte 1,500" in said


def test_a_transfer_that_breaks_and_brings_nothing_more_is_kept_as_a_refusal(archive, served, capfd):
    served.files[NEWEST], served.breaks = served.day, [1000, 0, 0]
    archive(served.address)
    fields, out, _ = _start()
    assert out is fields and archive.asked == [NEWEST] * 3 + [BEFORE]
    assert (archive.cache / f"{NEWEST}.refused.json").exists() and capfd.readouterr().err.count("warning: snow:") == 1
    asked = len(archive.asked)
    assert _start()[1]["SNOW"][0, 0] == 7.0 and len(archive.asked) == asked


def test_a_day_not_posted_yet_is_read_once_it_is(archive, served, capfd):
    archive(served.address)
    fields, out, receipt = _start()
    assert out is fields and archive.asked == [NEWEST, BEFORE] and receipt["analysis"].count("HTTP 404") == 2
    served.files[NEWEST] = served.day
    _age(archive, NEWEST, start_files.REFUSAL_KEPT - timedelta(minutes=5))
    assert _start()[1]["SNOW"][0, 0] == 7.0 and archive.asked == [NEWEST, BEFORE]
    _age(archive, NEWEST, timedelta(minutes=10))
    capfd.readouterr()
    fields, out, receipt = _start()
    assert receipt["analysis_time"] == "2023-04-27T06Z" and np.allclose(out["SNOW"], 500.0)
    assert archive.asked[2:] == [NEWEST, NEWEST] and "warning" not in capfd.readouterr().err      # its size, then itself
    assert [path.name for path in archive.cache.glob("*.refused.json")] == [f"{BEFORE}.refused.json"]


@pytest.mark.parametrize("spoil", ["unreadable", "another address", "a clock ahead"])
def test_a_note_that_says_nothing_about_this_file_counts_for_nothing(spoil, archive, served):
    archive(served.address)
    _start()
    served.files[NEWEST], note = served.day, archive.cache / f"{NEWEST}.refused.json"
    if spoil == "unreadable":
        note.write_bytes(b"{\0")
    elif spoil == "another address":
        note.write_text(note.read_text(encoding="utf-8").replace(served.address, "elsewhere.example"), encoding="utf-8")
    else:
        _age(archive, NEWEST, -timedelta(hours=2))
    assert np.allclose(_start()[1]["SNOW"], 500.0)


def test_a_refusal_holds_when_the_clock_is_set_back_after_it(archive, closed):
    """A rented computer's clock went back by up to 4.9 s every two minutes (30 Dec 2026)."""
    archive(closed)
    _start()
    asked = len(archive.asked)
    _age(archive, NEWEST, -timedelta(seconds=5))
    _start()
    assert len(archive.asked) == asked


def test_a_file_put_into_the_cache_is_read_whatever_was_said_before(archive, closed, served):
    archive(closed)
    _start()
    (archive.cache / NEWEST).write_bytes(served.day)
    assert np.allclose(_start()[1]["SNOW"], 500.0) and archive.asked == [NEWEST]


def test_no_way_to_the_archive_is_not_the_archives_answer(archive, closed, monkeypatch, capfd):
    """A computer without a network asks again as soon as it has one."""
    archive(closed)

    def nowhere(*_, **__):
        raise URLError(socket.gaierror(-2, "Name or service not known"))
    monkeypatch.setattr(lake_state, "urlopen", nowhere)
    fields, out, _ = _start()
    assert out is fields and archive.asked == [NEWEST, NEWEST] and not list(archive.cache.glob("*.refused.json"))
    said = capfd.readouterr().err
    assert "the start asks again" in said and "a start asks again from" not in said


def test_other_places_are_asked_as_often_as_before(archive, closed, monkeypatch):
    archive(closed)
    monkeypatch.setattr(start_files, "ONE_CONNECTION_HOSTS", {"elsewhere.example"})
    with pytest.raises(start_files.StartFileUnavailable) as caught:
        start_files.fetch(sa.wanted_files(_context())[0])
    assert archive.asked == [NEWEST] * 3 and caught.value.until is None and not list(archive.cache.glob("*.json"))


def test_a_refusal_counts_for_an_hour_of_utc_and_no_longer():
    assert start_files.REFUSAL_KEPT == timedelta(hours=1) and start_files.AGAIN_AFTER_S >= 20.0
    error = start_files.StartFileUnavailable("not here", {"https://a.example/x": "HTTP 500"},
                                             until=datetime(2026, 12, 30, 1, 5, tzinfo=timezone.utc))
    assert sa._why(error) == "a.example: HTTP 500 (a start asks again from 01:05 UTC on)"

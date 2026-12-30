"""A download that was cut off never stands under the file's own name.

``http.client`` ends a cut body that is read in blocks like a whole one: no error, only :attr:`length` says that bytes lack
(:func:`gpuwm.fetch_guard.whole`).  Every door here is asked through its own code, by a server on this computer that promises
a file and closes the connection before its end.
"""
import ast
import re
import threading
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

import gpuwm
from gpuwm.fetch_guard import whole

BODY = b"1,2,3\n" * 40000       # more than one block of every door


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 0), _Answers)
        self.cut, self.files, self.asked = True, {}, []
        self.base = f"http://127.0.0.1:{self.server_address[1]}"


class _Answers(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        body = self.server.files.get(self.path.rpartition("/")[2], BODY)
        self.server.asked.append(self.path)
        first, code = 0, 200
        if asked := re.fullmatch(r"bytes=(\d+)-(\d+)", self.headers.get("Range", "")):
            first, last, code = int(asked[1]), min(int(asked[2]), len(body) - 1), 206
        part = body[first:last + 1] if code == 206 else body
        self.send_response(code)
        self.send_header("Content-Length", str(len(part)))
        if code == 206:
            self.send_header("Content-Range", f"bytes {first}-{first + len(part) - 1}/{len(body)}")
        self.end_headers()
        if self.command == "HEAD":
            return
        cut = self.server.cut(first) if callable(self.server.cut) else self.server.cut
        self.wfile.write(part[:-7] if cut else part)
        self.close_connection = self.close_connection or cut

    do_HEAD = do_GET

    def log_message(self, *arguments):
        pass


@pytest.fixture
def server():
    with _Server() as serving:
        thread = threading.Thread(target=serving.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        yield serving
        serving.shutdown()
        thread.join()


def _day_of(network, folder):
    return SimpleNamespace(network=network, date="2020-05-01", directory="Bondville_IL", prefix="bon", out=folder)


def _solar(server, folder, monkeypatch):
    from gpuwm import solar
    row = {"id": "surfrad", "url": server.base + "/{directory}/{prefix}{yy}{doy}.dat"}
    solar._fetch(_day_of("surfrad", folder), {"observations": [row]})


def _wind(server, folder, monkeypatch):
    from gpuwm import hubwind
    monkeypatch.setattr(hubwind, "catalog", lambda: {"observations": [{"id": "tower", "url": server.base + "/{year}{doy}.dat"}]})
    hubwind._fetch(_day_of("tower", folder))


def _storm_catalogue(server, folder, monkeypatch):
    from gpuwm import cyclone_catalog
    cyclone_catalog._read(server.base + "/storms.csv", folder)


def _snow_deposition(server, folder, monkeypatch):
    from gpuwm import snow_lap_deposition
    snow_lap_deposition.fetch(server.base + "/dust.nc4", folder)


def _radar(server, folder, monkeypatch):
    import urllib.request

    from gpuwm.obs import radar_archives
    radar_archives._download(server.base + "/volume.h5", folder / "volume.h5", opener=urllib.request.urlopen)


def _archive_subset(server, folder, monkeypatch):
    from gpuwm import cf_archive_fetch
    monkeypatch.setenv(cf_archive_fetch.STATE_ENV, str(folder.parent / "state"))
    clock = iter(range(0, 10 ** 9, 600))
    cf_archive_fetch._download(server.base + "/subset.nc", folder / "subset.nc", {"wait_budget_seconds": 1800},
                               clock=lambda: next(clock), sleeper=lambda seconds: None)


@pytest.mark.parametrize("door", [_solar, _wind, _storm_catalogue, _snow_deposition, _radar, _archive_subset],
                         ids=lambda door: door.__name__.strip("_"))
def test_a_cut_download_is_not_kept_as_the_file(door, server, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    folder = tmp_path / "store"
    folder.mkdir()
    with pytest.raises((OSError, RuntimeError, ValueError)):
        door(server, folder, monkeypatch)
    assert server.asked
    kept = [path.name for path in folder.rglob("*") if path.is_file() and not re.search(r"\.(part|new)\b", path.name)]
    assert not kept
    server.cut = False              # the next run finds no file, asks again and has it whole
    door(server, folder, monkeypatch)
    assert [path for path in folder.rglob("*") if path.is_file() and path.read_bytes() == BODY]


def test_half_a_volume_of_a_day_zip_does_not_get_its_name(server, tmp_path):
    import io
    import urllib.request
    import zipfile
    from datetime import datetime, timezone

    from gpuwm.obs import radar_archives
    name = "2_20230331_180000.pvol.h5"
    day = io.BytesIO()
    with zipfile.ZipFile(day, "w") as archive:
        archive.writestr(name, BODY)
    server.files = {"day.zip": day.getvalue()}

    def fetch():
        return radar_archives.fetch(
            "bom-nci", site="2", valid_time=datetime(2023, 3, 31, 18, tzinfo=timezone.utc), out_dir=tmp_path,
            opener=lambda request, timeout=None: urllib.request.urlopen(
                urllib.request.Request(server.base + "/day.zip", headers=dict(request.header_items())), timeout=10))
    server.cut = lambda first: 65536 <= first < 200000      # its table of contents arrives, the volume does not
    with pytest.raises(Exception, match="IncompleteRead"):
        fetch()
    assert not (tmp_path / name).exists()
    server.cut = False
    assert fetch().files == [tmp_path / name] and (tmp_path / name).read_bytes() == BODY


def _grib(body: bytes) -> bytes:
    return b"GRIB\0\0\0\x02" + (len(body) + 20).to_bytes(8, "big") + body + b"7777"


def test_a_cut_index_does_not_make_a_file_with_fewer_records(server, tmp_path, monkeypatch):
    """Each pattern of the selection has a record in the index that was cut, so the levels behind the cut were left out."""
    from gpuwm import record_index
    from gpuwm.record_index import download_records
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    messages = [_grib(bytes([k]) * 60) for k in range(4)]
    lines = [f"{k + 1}:{k * len(messages[0])}:d=2024092600:TMP:{1000 - 25 * k} mb:anl:" for k in range(4)]
    index = "\n".join(lines).encode() + b"\n"
    server.files = {"analysis.grib2": b"".join(messages), "analysis.idx": index}
    ask = {"declaration": {"format": "ncep-idx", "select": [["TMP", ".* mb"]]}}
    # What a cut index did: its lines are whole ones, and the selection is content with them.
    short = "\n".join(lines[:3]).encode() + b"\n"
    assert len(record_index.select_ncep(short, ask["declaration"]["select"], 3 * len(messages[0]))[0]) == 3
    with pytest.raises(ConnectionError, match="before the end of the file"):
        download_records(server.base + "/analysis.grib2", server.base + "/analysis.idx", tmp_path / "records.grib2", **ask)
    assert not (tmp_path / "records.grib2").exists() and server.asked == ["/analysis.idx"]
    server.cut = False
    download_records(server.base + "/analysis.grib2", server.base + "/analysis.idx", tmp_path / "records.grib2", **ask)
    assert (tmp_path / "records.grib2").read_bytes() == b"".join(messages)


def test_a_cut_index_of_members_is_not_read(server, tmp_path, monkeypatch):
    from gpuwm.member_index import download_indexed_member
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    with pytest.raises(ConnectionError, match="before the end of the file"):
        download_indexed_member(server.base + "/members.grib2", server.base + "/members.index", tmp_path / "one.grib2",
                                declaration={"format": "wgrib2"}, member_ordinal=1, source="none", member="p01")
    assert server.asked == ["/members.index"] and not (tmp_path / "one.grib2").exists()


def test_a_cut_ocean_climatology_is_asked_for_again(server, tmp_path, monkeypatch):
    """It was never kept; but the server was counted as one with wrong bytes and not asked a second time."""
    from gpuwm.ocean.mixed_layer import climatology
    monkeypatch.setenv(climatology.URL_BASE_ENV, server.base)
    with pytest.raises(climatology.OceanClimatologyUnavailable, match="before the end of the file"):
        climatology.acquire(9, cache=tmp_path, backoff=(0, 0), sleeper=lambda seconds: None)
    assert len(server.asked) == 2 and not list(tmp_path.rglob("*.nc"))


def test_a_kept_connection_says_how_much_lacks(server):
    from gpuwm.probe_connections import StreamedResponse
    for cut in (False, True):
        server.cut = cut
        connection = HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
        connection.request("GET", "/a")
        with StreamedResponse(server.base + "/a", ("http", "127.0.0.1", 0), connection, connection.getresponse()) as answer:
            while answer.read(65536):
                pass
            if cut:
                with pytest.raises(ConnectionError, match="closed 7 bytes before"):
                    whole(answer)
            else:
                whole(answer)


def test_an_answer_that_does_not_name_its_size_is_whole():
    for length in (None, 0):
        whole(SimpleNamespace(length=length))
    whole(SimpleNamespace())


#: What tells a cut answer from a whole one in a function that reads it in blocks.
_TELLS = re.compile(r"\bwhole\(|\.length\b|[Cc]ontent-[Ll]ength|sha256|IncompleteRead|\breceive\(|7777"
                    r"|if not (chunk|block):\s+(raise|break)|if len\(data\) != count")
#: Functions that hold none of these, and why they need not.
_NEED_NOT = {
    "gpuwm/source_availability.py::published_stop": "a JSON document: a cut one is not read",
    "gpuwm/ingest/lake_state.py::_refused_as_well": "reads an answer to the end and keeps nothing",
    "gpuwm/ingest/lake_state.py::_error_text": "the words of an error",
    "gpuwm/fetch_endpoints.py::answer_code": "the words of an error",
    "gpuwm/obs/radar_archives.py::fetch": "a member of a zip archive, which carries its checksum, named after it has passed",
    "gpuwm/static/wetland.py::glwd_area_pct_window": "a member of a zip archive, which carries its checksum",
}
_ANSWERS = re.compile(r"(response|resp|reply|answer|body|payload|publisher|r|error|result)")
_OPENS = re.compile(r"urlopen|getresponse|opener|_open|open_range|error")


def test_every_place_that_reads_an_answer_in_blocks_can_tell_a_cut_one():
    """A new download that copies in blocks fails here until it asks ``whole`` or another check."""
    root, new, seen = Path(gpuwm.__file__).parent, [], 0
    for path in sorted(root.rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        if not re.search(r"urlopen|http\.client|getresponse", source):
            continue
        for node in ast.parse(source).body:
            for function in ast.walk(node):
                if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                calls = [call for call in ast.walk(function) if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)]
                blocks = [call for call in calls
                          if call.func.attr in ("read", "read1", "readinto") and call.args
                          and _ANSWERS.fullmatch(ast.unparse(call.func.value))
                          or call.func.attr == "copyfileobj" and _ANSWERS.fullmatch(ast.unparse(call.args[0]))
                          or call.func.attr == "urlretrieve"]
                text = ast.get_source_segment(source, function)
                place = f"{path.relative_to(root.parent).as_posix()}::{function.name}"
                if not blocks or not _OPENS.search(text):
                    continue
                seen += 1
                if not _TELLS.search(text) and place not in _NEED_NOT:
                    new.append(place)
    assert seen > 15 and not new, f"a cut answer is taken for a whole file here; call gpuwm.fetch_guard.whole after it: {new}"

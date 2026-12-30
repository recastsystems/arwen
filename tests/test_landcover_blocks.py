"""A domain loads the land-cover blocks it covers, not the 2.28 GB file.

THE BREAKAGE (28 Dec 2026): the first nest at 600 m or finer on a computer
waited 20 to 30 minutes for a file of which it uses 2.4 MB.

Network-free: a small land-cover GeoTIFF laid out like the published one
(BigTIFF, 256 x 256 LZW blocks, sizes, then places, then the grid's tags) and
a server for it, in memory or on this computer's loopback address.
"""
from __future__ import annotations

import hashlib
import http.client
import http.server
import json
import multiprocessing
import socket
import struct
import threading
import time
import urllib.error
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.static import highres_fetch as hf
from gpuwm.static import highres_production as production
from gpuwm.static import kept_connections, landcover_blocks as lb, rust_bridge

ACROSS, DOWN, BLOCK = 8, 6, 256
WEST, NORTH, STEP = -100.0, 36.0, 0.0009
URL = "https://zenodo.example/CGLC_MODIS_LCZ.tif?download=1"
CLASSES = np.array([1, 4, 5, 10, 12, 16, 17, 21, 51, 56, 0], "u1")
#: 45 km or so in the middle, touching four blocks.
BOX = hf.FootprintBBox(lat_min=35.2, lat_max=35.4, lon_min=-99.45, lon_max=-99.25)
#: The same moved east by one block.
MOVED = hf.FootprintBBox(lat_min=35.2, lat_max=35.4, lon_min=-99.22, lon_max=-99.02)
#: Ground no domain here covers.
EAST = hf.FootprintBBox(lat_min=35.6, lat_max=35.7, lon_min=-98.7, lon_max=-98.6)


@pytest.fixture(autouse=True)
def _quiet(monkeypatch):
    if rust_bridge.unavailable_reason() is not None:
        pytest.fail("the Rust static-fields bridge is not loadable: "
                    f"{rust_bridge.unavailable_reason()}")
    monkeypatch.setattr(hf, "_sleep", lambda _seconds: None)
    monkeypatch.delenv(lb.WHOLE_ENV, raising=False)
    monkeypatch.delenv("GPUWM_STATIC_MIRRORS", raising=False)


def _lzw(cells: bytes) -> bytes:
    """TIFF LZW that never leaves nine-bit codes: clear, 250 cells, clear."""
    codes = []
    for at in range(0, len(cells), 250):
        codes += [256, *cells[at:at + 250]]
    codes.append(257)
    bits = "".join(f"{code:09b}" for code in codes)
    bits += "0" * (-len(bits) % 8)
    return int(bits, 2).to_bytes(len(bits) // 8, "big")


def _published_file():
    """``(bytes, block table)`` of a small file laid out like the real one."""
    total = ACROSS * DOWN
    random = np.random.default_rng(7)
    blocks = []
    for number in range(total):
        coarse = CLASSES[random.integers(0, len(CLASSES), (16, 16))]
        blocks.append(_lzw(np.kron(coarse, np.ones((16, 16), "u1")).tobytes()))
    tags = [(256, 4, 1, ACROSS * BLOCK), (257, 4, 1, DOWN * BLOCK), (258, 3, 1, 8), (259, 3, 1, 5),
            (262, 3, 1, 1), (277, 3, 1, 1), (284, 3, 1, 1), (317, 3, 1, 1), (322, 3, 1, BLOCK),
            (323, 3, 1, BLOCK), (324, 16, total, None), (325, 4, total, None), (339, 3, 1, 1),
            (33550, 12, 3, None), (33922, 12, 6, None), (34735, 3, 16, None)]
    counts_at = 16 + 8 + 20 * len(tags) + 8
    offsets_at = counts_at + 4 * total
    tail_at = offsets_at + 8 * total
    keys = (1, 1, 0, 3, 1024, 0, 1, 2, 1025, 0, 1, 1, 2048, 0, 1, 4326)
    tail = (struct.pack("<3d", STEP, STEP, 0.0) + struct.pack("<6d", 0, 0, 0, WEST, NORTH, 0)
            + struct.pack("<16H", *keys))
    places = {325: counts_at, 324: offsets_at, 33550: tail_at, 33922: tail_at + 24, 34735: tail_at + 72}
    head = struct.pack("<2sHHHQ", b"II", 43, 8, 0, 16) + struct.pack("<Q", len(tags))
    for tag, kind, count, value in tags:
        head += struct.pack("<HHQQ", tag, kind, count, places.get(tag, value))
    head += struct.pack("<Q", 0)
    assert len(head) == counts_at
    lengths = np.array([len(block) for block in blocks], "<u4")
    # The third row lies at the end of the file, and one of its blocks apart:
    # the published file has such rows, so "neighbours" is not a given.
    order = [n for n in range(total) if n // ACROSS != 2] + [n for n in range(total) if n // ACROSS == 2]
    order.remove(2 * ACROSS + 3)
    order.append(2 * ACROSS + 3)
    offsets, at = np.zeros(total, "<u8"), tail_at + len(tail)
    for number in order:
        offsets[number] = at
        at += len(blocks[number])
    payload = head + lengths.tobytes() + offsets.tobytes() + tail + b"".join(blocks[n] for n in order)
    rows = tuple(hashlib.sha256(offsets[r * ACROSS:(r + 1) * ACROSS].tobytes()
                                + lengths[r * ACROSS:(r + 1) * ACROSS].tobytes()).hexdigest()
                 for r in range(DOWN))
    table = lb.BlockTable(
        id="cglc-modis-lcz", bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest(),
        md5=hashlib.md5(payload).hexdigest(), width=ACROSS * BLOCK, height=DOWN * BLOCK, block=BLOCK,
        across=ACROSS, down=DOWN, west=WEST, north=NORTH, step_lon=STEP, step_lat=STEP,
        counts_at=counts_at, offsets_at=offsets_at, head=head, tail=tail, index_row_sha256=rows)
    return payload, table


PAYLOAD, TABLE = _published_file()
LENGTHS = np.frombuffer(PAYLOAD, "<u4", ACROSS * DOWN, TABLE.counts_at).tolist()
OFFSETS = np.frombuffer(PAYLOAD, "<u8", ACROSS * DOWN, TABLE.offsets_at).tolist()


def _sums(payload: bytes) -> bytes:
    return b"".join(hashlib.sha256(payload[at:at + length]).digest()[:lb.SUM_BYTES]
                    for at, length in zip(OFFSETS, LENGTHS))


SUMS = _sums(PAYLOAD)


@pytest.fixture
def source(monkeypatch):
    monkeypatch.setattr(lb, "block_tables", lambda: {TABLE.id: TABLE})
    monkeypatch.setattr(lb, "block_sums", lambda table: SUMS)
    return replace(hf.LANDCOVER_SOURCES["cglc-modis-lcz"], url=URL, pinned_bytes=TABLE.bytes,
                   pinned_md5=TABLE.md5, pinned_sha256=TABLE.sha256)


class _Answer:
    def __init__(self, body: bytes, status: int, headers: dict, server):
        self._body, self.status, self.headers, self._server = body, status, headers, server

    def read(self, size=-1):
        block = self._body if size is None or size < 0 else self._body[:size]
        self._body = self._body[len(block):]
        self._server.sent += len(block)
        return block

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass


class _Server:
    """The publisher, with its bad days."""

    def __init__(self, payload: bytes = PAYLOAD, *, parts=True, md5=None, cut=0, size=None, down=()):
        self.payload, self.parts, self.md5 = payload, parts, md5 or hashlib.md5(payload).hexdigest()
        self.cut, self.size, self.down = cut, size or len(payload), set(down)
        self.asked, self.sent, self.heads = [], 0, 0
        self.lock = threading.Lock()

    def __call__(self, url, offset, length=None):
        with self.lock:
            self.asked.append((url, offset, length))
            cut = length is not None and self.cut > 0
            self.cut -= cut
        if "all" in self.down or url in self.down:
            raise urllib.error.URLError(ConnectionRefusedError(111, "Connection refused"))
        if length is None or not self.parts:
            return _Answer(self.payload, 200, {"Content-Length": str(len(self.payload))}, self)
        body = self.payload[offset:offset + length]
        headers = {"Content-Range": f"bytes {offset}-{offset + length - 1}/{self.size}"}
        return _Answer(body[:len(body) // 2] if cut else body, 206, headers, self)

    def head(self, url):
        self.heads += 1
        return _Answer(b"", 200, {"ETag": f'"md5:{self.md5}"', "Content-Length": str(self.size)}, self)

    @property
    def part_requests(self):
        return [ask for ask in self.asked if ask[2] is not None]


def _from_the_whole_file(source, box, root):
    raster = root / source.cache_dir / source.file_name
    raster.parent.mkdir(parents=True, exist_ok=True)
    if not raster.is_file():
        raster.write_bytes(PAYLOAD)
        hf.record_local_artifact(raster, url=source.url)
    read = production._read_landcover(source, 2018, box, root)
    assert read.raster["sha256"] == source.pinned_sha256 and "read" not in read.raster
    return read


def _blocks_folder(source, root):
    return root / source.cache_dir / "blocks"


def test_the_window_is_the_whole_files_window_byte_for_byte(source, tmp_path, capsys):
    server = _Server()
    read = lb.read_landcover_window(source, BOX, tmp_path / "blocks", urlopen=server)
    whole = _from_the_whole_file(source, BOX, tmp_path / "whole")
    assert read.window.path.name == whole.window.path.name
    assert read.window.path.read_bytes() == whole.window.path.read_bytes()
    audit, expected = hf.landcover_window_audit(read.window), hf.landcover_window_audit(whole.window)
    record = audit.pop("read_by_blocks")
    assert audit == expected and "read_by_blocks" not in expected
    # A fraction of the file, and no request for all of it.
    assert server.part_requests == server.asked and server.sent < len(PAYLOAD) / 3
    assert read.bytes_moved == server.sent and read.requests == len(server.asked)
    # The receipt says what was read and that the whole was not checked.
    assert record["whole_file_checked"] is False and record["published_sha256"] == TABLE.sha256
    assert record["publisher"]["md5_is_the_pinned_one"] is True
    assert read.raster["sha256"] is None and read.raster["published_sha256"] == TABLE.sha256
    for piece in record["pieces"]:
        first, last = map(int, piece["url"].rsplit("#bytes=", 1)[1].split("-"))
        assert hashlib.sha256(PAYLOAD[first:last + 1]).hexdigest() == piece["sha256"]
    said = capsys.readouterr().err
    assert "downloading" in said and "this domain covers" in said and "MB" in said


def test_every_part_of_the_grid_comes_out_as_from_the_whole_file(source, tmp_path):
    random = np.random.default_rng(3)
    server = _Server()
    for n in range(12):
        lat, lon = 34.7 + 1.2 * random.random(), -99.95 + 1.7 * random.random()
        box = hf.FootprintBBox(lat_min=lat, lat_max=lat + 0.3 * random.random() + 0.01,
                               lon_min=lon, lon_max=lon + 0.4 * random.random() + 0.01)
        read = lb.read_landcover_window(source, box, tmp_path / "blocks", urlopen=server)
        whole = _from_the_whole_file(source, box, tmp_path / "whole")
        assert read.window.path.read_bytes() == whole.window.path.read_bytes(), (n, box)


def test_a_moved_nest_loads_only_the_blocks_it_lacks(source, tmp_path, capsys):
    server = _Server()
    first = lb.read_landcover_window(source, BOX, tmp_path, urlopen=server)
    asked = len(server.asked)
    # The same nest again: nothing at all.
    again = lb.read_landcover_window(source, BOX, tmp_path, urlopen=server)
    assert len(server.asked) == asked and again.bytes_moved == 0
    assert again.window.sha256 == first.window.sha256
    capsys.readouterr()
    moved = lb.read_landcover_window(source, MOVED, tmp_path, urlopen=server)
    # Its rows' index is here; of its blocks only the new column is asked for.
    new = server.asked[asked:]
    index_end = TABLE.offsets_at + 8 * ACROSS * DOWN
    assert new and all(offset >= index_end for _, offset, _ in new)
    held = {n for piece in first.downloads for n in _numbers(piece)}
    came = {n for piece in moved.downloads if not piece["cache_hit"] for n in _numbers(piece)}
    needed = {row * ACROSS + column for row, a, b in TABLE.spans(MOVED) for column in range(a, b + 1)}
    assert came == needed - held and came and held & needed
    assert "still lacks" in capsys.readouterr().err
    whole = _from_the_whole_file(source, MOVED, tmp_path / "whole")
    assert moved.window.path.read_bytes() == whole.window.path.read_bytes()


def _numbers(piece):
    first, last = piece["block_columns"]
    return range(piece["block_row"] * ACROSS + first, piece["block_row"] * ACROSS + last + 1)


def test_a_server_that_serves_no_parts_gives_the_whole_file_as_before(source, tmp_path, capsys):
    server = _Server(parts=False)
    read = production._read_landcover(source, 2018, BOX, tmp_path, urlopen=server)
    assert read.raster["sha256"] == TABLE.sha256 and read.raster["bytes"] == len(PAYLOAD)
    assert read.bytes_moved == len(PAYLOAD)
    # The answer with the whole file to a request for a part was not read.
    assert server.sent == len(PAYLOAD)
    assert "HTTP 200" in capsys.readouterr().err
    assert (tmp_path / source.cache_dir / source.file_name).read_bytes() == PAYLOAD


def test_an_answer_cut_off_is_asked_for_again_and_never_kept(source, tmp_path, capsys):
    once = _Server(cut=1)
    read = lb.read_landcover_window(source, BOX, tmp_path / "once", urlopen=once)
    whole = _from_the_whole_file(source, BOX, tmp_path / "whole")
    assert read.window.path.read_bytes() == whole.window.path.read_bytes()
    assert "asking again" in capsys.readouterr().err

    always = _Server(cut=10_000)
    assert lb.read_landcover_window(source, BOX, tmp_path / "always", urlopen=always) is None
    left = [path for path in _blocks_folder(source, tmp_path / "always").rglob("*") if path.is_file()]
    assert left == []


@pytest.mark.parametrize("change", ["size", "md5", "index", "blocks", "classes",
                                    "blocks with fitting sums", "classes with fitting sums"])
def test_a_changed_file_is_never_kept_as_the_pinned_one(source, tmp_path, monkeypatch, change):
    index_end = TABLE.offsets_at + 8 * ACROSS * DOWN
    if change == "size":
        server = _Server(size=len(PAYLOAD) + 1)
    elif change == "md5":
        server = _Server(md5="0" * 32)
    elif change == "index":
        payload = bytearray(PAYLOAD)
        payload[TABLE.offsets_at + 8 * (2 * ACROSS)] ^= 1
        payload[TABLE.offsets_at + 8 * (3 * ACROSS)] ^= 1
        server = _Server(bytes(payload), md5=TABLE.md5)
    elif change.startswith("blocks"):       # starts as a block does, does not decode
        payload = bytearray(PAYLOAD)
        for at in range(index_end + 200, len(payload), 1000):
            payload[at:at + 60] = b"\xff" * 60
        server = _Server(bytes(payload), md5=TABLE.md5)
    else:                           # decodes to a class nobody publishes
        payload = bytearray(PAYLOAD)
        odd = _lzw(bytes([200]) * BLOCK * BLOCK)
        assert set(LENGTHS) == {len(odd)}
        for offset in OFFSETS:
            payload[offset:offset + len(odd)] = odd
        server = _Server(bytes(payload), md5=TABLE.md5)
    if change.endswith("fitting sums"):     # what stands behind the sums
        monkeypatch.setattr(lb, "block_sums", lambda table: _sums(bytes(payload)))
    assert lb.read_landcover_window(source, BOX, tmp_path, urlopen=server) is None
    assert list(_blocks_folder(source, tmp_path).glob("r*.bin*")) == []
    assert list((tmp_path / "derived").glob("landcover_*.tif*")) == []
    # Nor does the whole file at that address pass: it is refused as before.
    if change not in ("size", "md5"):
        with pytest.raises(hf.HighresFetchRefusal):
            production._read_landcover(source, 2018, BOX, tmp_path, urlopen=server)


def _with_a_neighbours_block() -> tuple[bytes, int]:
    """The file with one block of ``BOX`` in the place of another: same
    length, decodes, classes the source publishes."""
    (row, first, last), *_ = TABLE.spans(BOX)
    assert last > first
    here, other = row * ACROSS + first, row * ACROSS + last
    assert LENGTHS[here] == LENGTHS[other]
    payload = bytearray(PAYLOAD)
    payload[OFFSETS[here]:OFFSETS[here] + LENGTHS[here]] = PAYLOAD[
        OFFSETS[other]:OFFSETS[other] + LENGTHS[other]]
    assert payload != PAYLOAD
    return bytes(payload), OFFSETS[here]


def test_a_good_block_in_the_wrong_place_is_not_kept(source, tmp_path, capsys):
    """LZW has no sum of its own: every other check lets this one pass."""
    payload, place = _with_a_neighbours_block()
    server = _Server(payload, md5=TABLE.md5)
    assert lb.read_landcover_window(source, BOX, tmp_path, urlopen=server) is None
    assert [ask[1] for ask in server.part_requests].count(place) == 2       # once more, no oftener
    err = capsys.readouterr().err
    assert "asking for it once more" in err and "not the file's blocks" in err


def test_a_block_damaged_on_the_way_is_asked_for_once_more(source, tmp_path, capsys):
    payload, place = _with_a_neighbours_block()

    class Once(_Server):
        def __call__(self, url, offset, length=None):
            told = [ask[1] for ask in self.asked].count(place)
            self.payload = payload if offset == place and not told else PAYLOAD
            return super().__call__(url, offset, length)

    server = Once()
    read = lb.read_landcover_window(source, BOX, tmp_path / "blocks", urlopen=server)
    whole = _from_the_whole_file(source, BOX, tmp_path / "whole")
    assert read.window.path.read_bytes() == whole.window.path.read_bytes()
    assert [ask[1] for ask in server.part_requests].count(place) == 2
    assert capsys.readouterr().err.count("asking for it once more") == 1


def test_a_changed_block_in_the_cache_is_read_again(source, tmp_path):
    server = _Server()
    words = lb.read_landcover_window(source, BOX, tmp_path, urlopen=server).window.path.read_bytes()
    piece = sorted(_blocks_folder(source, tmp_path).glob("r*.bin"))[0]
    body = piece.read_bytes()
    half = len(body) // 2
    piece.write_bytes(body[half:] + body[:half])        # two good blocks, changed over
    assert piece.read_bytes() != body
    for path in (tmp_path / "derived").iterdir():
        path.unlink()
    assert lb.read_landcover_window(source, BOX, tmp_path, urlopen=server
                                    ).window.path.read_bytes() == words


def test_blocks_that_are_not_blocks_are_not_kept(source, tmp_path):
    """A page of text at the address, of the right length and range."""
    index_end = TABLE.offsets_at + 8 * ACROSS * DOWN + 104
    server = _Server(PAYLOAD[:index_end] + b"<" * (len(PAYLOAD) - index_end), md5=TABLE.md5)
    assert lb.read_landcover_window(source, BOX, tmp_path, urlopen=server) is None
    assert list(_blocks_folder(source, tmp_path).glob("r*.bin*")) == []


def test_damage_in_the_cache_is_read_again(source, tmp_path):
    server = _Server()
    first = lb.read_landcover_window(source, BOX, tmp_path, urlopen=server)
    words = first.window.path.read_bytes()
    folder = _blocks_folder(source, tmp_path)
    piece = sorted(folder.glob("r*.bin"))[0]
    piece.write_bytes(piece.read_bytes()[:-5])
    index = sorted((folder / "index").glob("*.bin"))[0]
    index.write_bytes(b"\0" * index.stat().st_size)
    for path in (tmp_path / "derived").iterdir():
        path.unlink()
    asked = len(server.asked)
    again = lb.read_landcover_window(source, BOX, tmp_path, urlopen=server)
    assert again.window.path.read_bytes() == words
    assert len(server.asked) - asked == 3       # one index row (two parts), one stretch of blocks


def test_a_complete_file_a_mirror_or_the_switch_keep_the_whole_file(source, tmp_path, monkeypatch):
    server = _Server()
    raster = tmp_path / "here" / source.cache_dir / source.file_name
    raster.parent.mkdir(parents=True)
    raster.write_bytes(PAYLOAD)
    hf.record_local_artifact(raster, url=source.url)
    read = production._read_landcover(source, 2018, BOX, tmp_path / "here", urlopen=server)
    assert server.asked == [] and read.raster["sha256"] == TABLE.sha256 and read.raster["cache_hit"]
    assert not _blocks_folder(source, tmp_path / "here").exists()

    monkeypatch.setenv(lb.WHOLE_ENV, "1")
    assert lb.read_landcover_window(source, BOX, tmp_path / "switch", urlopen=server) is None
    monkeypatch.delenv(lb.WHOLE_ENV)
    monkeypatch.setenv("GPUWM_STATIC_MIRRORS", str(tmp_path / "copies"))
    assert lb.read_landcover_window(source, BOX, tmp_path / "mirror", urlopen=server) is None
    assert server.asked == []


def test_a_source_whose_bytes_have_no_table_is_read_whole(source, tmp_path):
    other = replace(source, pinned_sha256="0" * 64)
    assert lb.read_landcover_window(other, BOX, tmp_path, urlopen=_Server()) is None
    nlcd = hf.LANDCOVER_SOURCES["annual-nlcd"]
    assert lb.read_landcover_window(nlcd, BOX, tmp_path, urlopen=_Server()) is None


def test_with_no_connection_a_prepared_domain_is_found_and_a_new_one_refused(source, tmp_path):
    lb.read_landcover_window(source, BOX, tmp_path, urlopen=_Server())
    dark = _Server(down={"all"})
    read = production._read_landcover(source, 2018, BOX, tmp_path, urlopen=dark)
    assert dark.asked == [] and read.window is not None
    with pytest.raises(hf.HighresFetchRefusal):
        production._read_landcover(source, 2018, MOVED, tmp_path, urlopen=dark)


def test_a_cache_that_takes_no_files_serves_what_it_has_and_fails_as_before(source, tmp_path, monkeypatch):
    lb.read_landcover_window(source, BOX, tmp_path, urlopen=_Server())
    before = sorted((path, path.stat().st_mtime_ns) for path in tmp_path.rglob("*"))

    def read_only(path, *_args, **_more):
        raise OSError(30, "Read-only file system", str(path))

    monkeypatch.setattr(hf, "_new_partial", read_only)
    server = _Server()
    assert production._read_landcover(source, 2018, BOX, tmp_path, urlopen=server).bytes_moved == 0
    with pytest.raises(OSError, match="Read-only file system"):
        production._read_landcover(source, 2018, MOVED, tmp_path, urlopen=server)
    assert server.sent < len(PAYLOAD) / 3           # and the whole file was not loaded for nothing
    assert before == sorted((path, path.stat().st_mtime_ns) for path in tmp_path.rglob("*"))


def test_the_next_address_serves_when_the_first_does_not(source, tmp_path, monkeypatch):
    from gpuwm import pinned_fetch
    urls = ("https://one.example/a", "https://two.example/b")
    monkeypatch.setattr(hf, "_pinned_row_of", lambda _source: SimpleNamespace(
        sources=tuple(pinned_fetch.Source(url=url) for url in urls)))
    server = _Server(down={urls[0]})
    read = lb.read_landcover_window(source, BOX, tmp_path, urlopen=server)
    assert read.window is not None
    assert {piece["url"].split("#")[0] for piece in read.downloads} == {urls[1]}


def test_a_footprint_outside_the_raster_asks_for_nothing(source, tmp_path):
    server = _Server()
    far = hf.FootprintBBox(lat_min=10.0, lat_max=10.2, lon_min=20.0, lon_max=20.2)
    read = production._read_landcover(source, 2018, far, tmp_path, urlopen=server)
    whole = _from_the_whole_file(source, far, tmp_path / "whole")
    assert server.asked == [] and read.window is None and whole.window is None
    name = source.file_name
    assert name in read.outside and read.outside == whole.outside.replace(
        str(tmp_path / "whole" / source.cache_dir / name), name)


def test_a_publisher_that_counts_requests_gets_its_pause(source, tmp_path, monkeypatch):
    pauses = []
    monkeypatch.setattr(hf, "_sleep", pauses.append)

    class Counting(_Server):
        def __call__(self, url, offset, length=None):
            answer = super().__call__(url, offset, length)
            answer.headers.update({"X-RateLimit-Remaining": "3", "Retry-After": "25"})
            return answer

    assert lb.read_landcover_window(source, BOX, tmp_path, urlopen=Counting()).window is not None
    assert pauses and max(pauses) <= 25


def test_the_preparation_and_its_receipt_take_the_blocks(source, tmp_path, monkeypatch):
    monkeypatch.setattr(production, "_fetch_terrain",
                        lambda *a, **k: (None, {"terrain_bytes_fetched": 0}))
    bound = {}
    monkeypatch.setattr(production, "_bound", lambda item, **k: bound.setdefault("window", item))
    server = _Server()
    _, landcover, _, manifest = production._fetch_and_bind(
        BOX, tmp_path, __import__("datetime").date(2026, 12, 28), coverage=SimpleNamespace(),
        urlopen=server, landcover_source=source, soil_source="wps-geog")
    assert landcover is bound["window"]
    assert manifest["bytes_fetched"] == server.sent > 0
    assert manifest["landcover_raster"]["read"] == "blocks"
    assert manifest["landcover_window_outside_raster"] is None
    assert manifest["landcover_window_audit"]["read_by_blocks"]["blocks"] > 0
    assert all(item["sha256"] and item["block_columns"] for item in manifest["landcover_downloads"])
    json.dumps(manifest)


# --------------------------------------------------------------------------
# Over a real connection
# --------------------------------------------------------------------------

class _Web:
    """The same file behind a real HTTP/1.1 server on this computer."""

    def __init__(self, *, parts=True, slow=0.0):
        self.asked, self.connections, self.sent = [], set(), 0
        owner, lock = self, threading.Lock()

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_HEAD(self):
                self.send_response(200)
                self.send_header("ETag", f'"md5:{TABLE.md5}"')
                self.send_header("Content-Length", str(len(PAYLOAD)))
                self.end_headers()

            def do_GET(self):
                told = self.headers.get("Range")
                with lock:
                    owner.asked.append((told, self.headers.get("User-Agent")))
                    owner.connections.add(self.client_address)
                if self.path.startswith("/refused"):
                    self.send_error(403)
                    return
                time.sleep(slow)
                if told and parts:
                    first, last = map(int, told.split("=")[1].split("-"))
                    body = PAYLOAD[first:last + 1]
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {first}-{last}/{len(PAYLOAD)}")
                else:
                    body = PAYLOAD
                    self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                with lock:
                    owner.sent += len(body)

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/land.tif"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        kept_connections.close_waiting()
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def no_proxy(monkeypatch):
    monkeypatch.setattr(kept_connections.urllib.request, "getproxies", dict)


def test_the_parts_share_a_few_connections(source, tmp_path, no_proxy):
    with _Web() as web:
        read = lb.read_landcover_window(replace(source, url=web.url), BOX, tmp_path)
        assert read.window is not None and len(web.asked) == read.requests
        assert len(web.connections) <= lb.READS_AT_ONCE
        # The program shows itself as it always did.
        import urllib.request
        assert {agent for _, agent in web.asked} == {dict(
            urllib.request.build_opener().addheaders)["User-agent"]}


def test_a_connection_the_server_closed_is_opened_again(no_proxy):
    with _Web() as web:
        for _ in range(2):
            with kept_connections.open_range(web.url, 10, 20) as answer:
                assert answer.read() == PAYLOAD[10:30]
            for group in kept_connections._IDLE.values():
                for connection in group:
                    connection.sock.shutdown(2)     # as a server's time-out leaves it
        # An answer left early is not followed by the next one on its connection.
        with kept_connections.open_range(web.url, 0, 5000) as answer:
            assert answer.read(10) == PAYLOAD[:10]
        with kept_connections.open_range(web.url, 40, 4) as answer:
            assert answer.read() == PAYLOAD[40:44]
        with pytest.raises(urllib.error.HTTPError) as refused:
            kept_connections.open_range(web.url.replace("/land.tif", "/refused"), 0, 4)
        assert refused.value.code == 403
    with pytest.raises((urllib.error.URLError, ConnectionError)):
        kept_connections.open_range("http://127.0.0.1:9/nobody", 0, 4)


def _prepare(url, cache, gate, answers):
    lb.block_tables = lambda: {TABLE.id: TABLE}
    lb.block_sums = lambda table: SUMS
    kept_connections.urllib.request.getproxies = dict
    row = replace(hf.LANDCOVER_SOURCES["cglc-modis-lcz"], url=url, pinned_bytes=TABLE.bytes,
                  pinned_md5=TABLE.md5, pinned_sha256=TABLE.sha256)
    gate.wait()
    read = lb.read_landcover_window(row, BOX, cache)
    answers.put((read.window.sha256, read.bytes_moved))


def test_two_processes_share_one_download(source, tmp_path):
    context = multiprocessing.get_context("spawn")
    with _Web() as web:
        gate, answers = context.Barrier(2), context.Queue()
        both = [context.Process(target=_prepare, args=(web.url, tmp_path, gate, answers))
                for _ in range(2)]
        for one in both:
            one.start()
        told = [answers.get(timeout=120) for _ in both]
        for one in both:
            one.join(60)
            assert one.exitcode == 0
        assert told[0][0] == told[1][0]
        # Each part crossed the line once, whoever asked for it.
        parts = [part for part, _ in web.asked]
        assert len(parts) == len(set(parts))
        assert sum(moved for _, moved in told) == web.sent
    whole = _from_the_whole_file(source, BOX, tmp_path / "whole")
    assert whole.window.sha256 == told[0][0]
    assert list(_blocks_folder(source, tmp_path).glob("*.partial*")) == []


# --------------------------------------------------------------------------
# The published file's own table, and the prefetch
# --------------------------------------------------------------------------

@pytest.mark.parametrize("cached", ["nothing", "the index and the blocks beside"])
def test_a_segment_prepared_ahead_does_not_say_what_it_does_not_do(source, tmp_path, capsys, cached):
    """A following child's next segment is prepared beside the running one and loads nothing (gpuwm.moving_window)."""
    from gpuwm.moving_publication import holding

    def refuse(*_args, **_kwargs):
        raise RuntimeError("uncached geography must be acquired by the foreground run")

    if cached != "nothing":
        lb.read_landcover_window(source, BOX, tmp_path, urlopen=_Server())
        capsys.readouterr()
    with holding(), pytest.raises(RuntimeError, match="the actual segment"):
        lb.read_landcover_window(source, MOVED, tmp_path, urlopen=refuse)
    assert capsys.readouterr().err == ""


def test_the_shipped_table_fits_the_pinned_row():
    source = hf.LANDCOVER_SOURCES["cglc-modis-lcz"]
    table = lb.block_table_for(source)
    assert table is not None and (table.across, table.down) == (1566, 601)
    assert table.across * table.block >= table.width and table.down * table.block >= table.height
    # A base domain of 207 x 270 km in Oklahoma: 14 x 13 blocks.
    spans = table.spans(hf.FootprintBBox(lat_min=33.2, lat_max=36.0, lon_min=-99.3, lon_max=-96.5))
    assert len(spans) == 13 and {b - a + 1 for _, a, b in spans} == {14}
    sums = lb.block_sums(table)
    assert len(sums) == 2 * 941_166
    # 283,021 of the file's blocks differ from each other; open sea is one of
    # them, so far fewer sums than places.
    assert 60_000 < len(set(zip(sums[::2], sums[1::2]))) <= 65_536
    with pytest.raises(ValueError, match="no sums"):
        lb.block_sums(replace(table, sha256="0" * 64))


@pytest.fixture
def two_domains(source, monkeypatch, tmp_path):
    """A configuration of two domains whose cache is ``tmp_path``, and its publisher."""
    from datetime import datetime
    from gpuwm import case_data
    from gpuwm.static import projection

    exp = SimpleNamespace(domains=[SimpleNamespace(grid_id=1), SimpleNamespace(grid_id=2)],
                          start_time=datetime(2026, 12, 28))
    monkeypatch.setattr(case_data, "load_experiment_case", lambda path, require_inputs: (
        exp, SimpleNamespace(static_highres=SimpleNamespace(enabled=True))))
    monkeypatch.setattr(projection, "grids_from_projection_config", lambda e: [BOX, MOVED])
    monkeypatch.setattr(production, "_scope_reaches", lambda config, grid: True)
    monkeypatch.setattr(production, "grid_highres_config", lambda config, grid: SimpleNamespace(
        cache_root=str(tmp_path), soil_source="wps-geog"))
    monkeypatch.setattr(hf, "domain_footprint", lambda grid, halo: grid)
    monkeypatch.setattr(production, "_resolve_plan", lambda cfg, bbox: (
        "all", SimpleNamespace(source_id="none")))
    monkeypatch.setattr(production, "_select_landcover", lambda cfg: source)
    server = _Server()
    monkeypatch.setattr(kept_connections, "open_range",
                        lambda url, offset, length, method="GET", **_limits: (
                            server.head(url) if method == "HEAD" else server(url, offset, length)))
    return server


def _landcover_job(tmp_path, only):
    from gpuwm import prefetch

    jobs = [job for job in prefetch.plan(tmp_path / "c.toml", gpuwm_argv0=["gpuwm"], only=only)
            if job.kind == "landcover"]
    assert [job.label for job in jobs] == ["land cover (cglc-modis-lcz 2018)"]
    return jobs


def _by_streams(monkeypatch, server, left=None):
    """The whole file's own downloader, against ``server``; with ``left`` it stops after that many bytes."""
    from gpuwm import pinned_fetch

    def transport(binary, item, row, dest, progress):
        dest.with_name(dest.name + ".rwpart").write_bytes(server.payload[:left or 0])
        if left is not None:
            raise RuntimeError("the connection went away")
        dest.write_bytes(server.payload)
        server.sent += len(server.payload)
        dest.with_name(dest.name + ".rwpart").unlink()
        return {"bytes": len(server.payload), "sha256": hashlib.sha256(server.payload).hexdigest()}

    monkeypatch.setattr(pinned_fetch, "_rust_backbone", lambda: "rw_fetch")
    monkeypatch.setattr(pinned_fetch, "_rust_transport", transport)


def test_the_plain_prefetch_leaves_the_published_file(source, two_domains, monkeypatch, tmp_path):
    """Programs look for this path after ``gpuwm fetch --prefetch CONFIG`` (3.0.10 to 3.1.3 left it there)."""
    _by_streams(monkeypatch, two_domains)
    whole = tmp_path / "cglc_modis_lcz" / "CGLC_MODIS_LCZ.tif"
    # Blocks that are there already do not stand for it.
    _landcover_job(tmp_path, ("landcover",))[0].run()
    assert not whole.exists() and list((tmp_path / "cglc_modis_lcz" / "blocks").glob("r*.bin"))
    moved, detail = _landcover_job(tmp_path, None)[0].run()
    assert whole.read_bytes() == two_domains.payload
    assert moved == len(two_domains.payload) and detail == str(whole)
    # From then on every road reads it and loads nothing.
    sent = two_domains.sent
    for only in (None, ("landcover",)):
        assert _landcover_job(tmp_path, only)[0].run()[0] == 0
    for box in (BOX, MOVED, EAST):
        assert production._read_landcover(source, 2018, box, tmp_path).bytes_moved == 0
    assert two_domains.sent == sent


def test_a_download_that_stops_leaves_nothing_under_the_files_name(source, two_domains, monkeypatch, tmp_path):
    _by_streams(monkeypatch, two_domains, left=100)
    whole = tmp_path / "cglc_modis_lcz" / "CGLC_MODIS_LCZ.tif"
    with pytest.raises(hf.HighresFetchRefusal, match="CGLC_MODIS_LCZ.tif"):
        _landcover_job(tmp_path, None)[0].run()
    assert not whole.exists() and list(whole.parent.glob(whole.name + ".*"))
    _by_streams(monkeypatch, two_domains)
    _landcover_job(tmp_path, None)[0].run()
    assert whole.read_bytes() == two_domains.payload


def test_prefetch_by_name_loads_each_domains_blocks_in_one_job(source, two_domains, tmp_path):
    server, jobs = two_domains, _landcover_job(tmp_path, ("landcover",))
    moved, detail = jobs[0].run()
    assert moved == server.sent > 0 and "2 domain window(s)" in detail
    # The run then finds both windows and asks for nothing.
    asked = len(server.asked)
    for box in (BOX, MOVED):
        assert production._read_landcover(source, 2018, box, tmp_path).bytes_moved == 0
    assert len(server.asked) == asked


# --------------------------------------------------------------------------
# A nest that follows something: its whole path, before its forecast begins
# --------------------------------------------------------------------------

#: 60 km east of ``BOX``: another block, and nothing shared.
LATER = hf.FootprintBBox(lat_min=35.2, lat_max=35.4, lon_min=-98.79, lon_max=-98.59)


def _path(*boxes):
    return lambda: [(box, box.padded(0.02)) for box in boxes]


def test_the_first_place_of_a_path_loads_the_blocks_of_all(source, tmp_path, capsys):
    """A nest that moved past its blocks waited for them in its forecast, and
    stopped there when the line was broken (29 Dec 2026)."""
    server = _Server()
    with hf.soil_areas([], places=_path(BOX, LATER)):
        first = lb.read_landcover_window(source, BOX, tmp_path / "blocks", urlopen=server)
    said = capsys.readouterr().err
    assert said.count("downloading") == 1 and "the path of this nest covers" in said
    asked, dark = len(server.asked), _Server(down={"all"})
    assert asked and first.bytes_moved == server.sent < len(PAYLOAD) / 2
    with hf.soil_areas([], places=_path(BOX, LATER), begun=True):
        second = lb.read_landcover_window(source, LATER, tmp_path / "blocks", urlopen=dark)
    assert dark.asked == [] and dark.heads == 0 and second.bytes_moved == second.requests == 0
    for read, box in ((first, BOX), (second, LATER)):
        whole = _from_the_whole_file(source, box, tmp_path / "whole")
        assert read.window.path.read_bytes() == whole.window.path.read_bytes()
        assert read.window.path.name == whole.window.path.name


def test_a_first_place_that_is_here_still_loads_the_rest_of_the_path(source, tmp_path):
    lb.read_landcover_window(source, BOX, tmp_path, urlopen=_Server())
    server = _Server()
    with hf.soil_areas([], places=_path(BOX, LATER)):
        read = lb.read_landcover_window(source, BOX, tmp_path, urlopen=server)
        assert server.sent and read.bytes_moved == server.sent
        assert lb.read_landcover_window(source, LATER, tmp_path, urlopen=_Server(down={"all"})).window


def test_a_path_prepared_before_needs_no_connection(source, tmp_path):
    """Though the spare ground around its places is not here."""
    for box in (BOX, LATER):
        lb.read_landcover_window(source, box, tmp_path, urlopen=_Server())
    dark = _Server(down={"all"})
    with hf.soil_areas([], places=lambda: [(box, box.padded(0.4)) for box in (BOX, LATER)]):
        assert lb.read_landcover_window(source, BOX, tmp_path, urlopen=dark).window is not None
    assert dark.asked == []


def test_a_path_that_cannot_be_loaded_stops_the_first_place(source, tmp_path):
    lb.read_landcover_window(source, BOX, tmp_path, urlopen=_Server())
    with hf.soil_areas([], places=_path(BOX, LATER)), pytest.raises(hf.HighresFetchRefusal):
        production._read_landcover(source, 2018, BOX, tmp_path, urlopen=_Server(down={"all"}))


@pytest.mark.parametrize("server", [_Server(down={"all"}), _Server(parts=False), _Server(cut=10_000)],
                         ids=["refused", "no parts", "cut off"])
def test_the_whole_file_is_never_loaded_once_the_forecast_has_begun(source, tmp_path, server):
    lb.read_landcover_window(source, BOX, tmp_path, urlopen=_Server())
    with hf.soil_areas([], places=_path(BOX, LATER), begun=True), pytest.raises(hf.HighresFetchRefusal) as stop:
        production._read_landcover(source, 2018, LATER, tmp_path, urlopen=server)
    assert server.asked and all(length is not None for _, _, length in server.asked)
    said = str(stop.value)
    assert f"MB (the {len(_needed(LATER) - _needed(BOX))} blocks this domain" in said
    assert source.file_name in said and "not loaded in the middle of a forecast" in said
    assert "zenodo.example" in said and str(_blocks_folder(source, tmp_path)) in stop.value.remedy
    # Before it, the same server gives the whole file, and its size is said.
    assert not (tmp_path / source.cache_dir / source.file_name).exists()


def _needed(box):
    return {(row, column) for row, first, last in TABLE.spans(box) for column in range(first, last + 1)}


def test_the_whole_file_before_a_forecast_says_its_size(source, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(lb, "block_tables", lambda: {TABLE.id: replace(TABLE, bytes=2_281_913_068)})
    row = replace(source, pinned_bytes=2_281_913_068)
    assert lb.read_landcover_window(row, BOX, tmp_path, urlopen=_Server(parts=False)) is None
    assert "the whole file is loaded instead: 2.28 GB, once" in capsys.readouterr().err


class _Mute:
    """Takes every connection and never says a word."""

    def __init__(self):
        self.line = socket.create_server(("127.0.0.1", 0))
        self.port, self.taken = self.line.getsockname()[1], []
        threading.Thread(target=self._take, daemon=True).start()

    def _take(self):
        while True:
            try:
                self.taken.append(self.line.accept()[0])
            except OSError:
                return

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.line.close()
        for one in self.taken:
            one.close()


@pytest.mark.parametrize("begun", [False, True])
def test_a_line_that_never_answers_ends(source, tmp_path, monkeypatch, no_proxy, begun):
    """It took 13.6 minutes: three times 60 s at two hosts, then the whole
    file from the same hosts."""
    from gpuwm import pinned_fetch
    hosts = 2
    assert hosts * (sum(lb.STILL_S) + 2 + lb.LAST_STILL_S) < 330
    monkeypatch.setattr(lb, "STILL_S", (0.2, 0.4))
    monkeypatch.setattr(lb, "LAST_STILL_S", 0.6)
    monkeypatch.setattr(lb, "HEAD_STILL_S", 0.6)
    monkeypatch.setattr(pinned_fetch, "fetch_pinned", lambda *a, **k: pytest.fail("the whole file was asked for"))
    with _Mute() as one, _Mute() as other:
        urls = [f"http://127.0.0.1:{mute.port}/{name}" for mute in (one, other) for name in ("land.tif", "again.tif")]
        monkeypatch.setattr(hf, "_pinned_row_of", lambda _source: SimpleNamespace(
            sources=tuple(pinned_fetch.Source(url=url) for url in urls)))
        began = time.monotonic()
        with hf.soil_areas([], begun=begun), pytest.raises(hf.HighresFetchRefusal) as stop:
            production._read_landcover(source, 2018, BOX, tmp_path)
        assert time.monotonic() - began < 5.0
        # Two at once, three times, and one that asks for the headers.
        assert len(one.taken) <= 7 and len(other.taken) <= 6
    said = str(stop.value)
    assert all(f"127.0.0.1:{mute.port}: the connection timed out" in said for mute in (one, other))
    assert "about 0.1 MB (the 4 blocks this domain covers)" in said
    assert ("in the middle of a forecast" in said) == begun and ("from the same hosts" in said) != begun


@pytest.mark.parametrize("begun", [False, True])
def test_a_slow_line_that_lives_does_not_end_a_run(source, tmp_path, monkeypatch, no_proxy, capsys, begun):
    """An answer after 50 s passed before the limits were cut; it must pass
    when no quicker host is left."""
    from gpuwm import pinned_fetch
    assert lb.LAST_STILL_S >= 60 and lb.CONNECT_S >= 20
    monkeypatch.setattr(lb, "STILL_S", (0.1, 0.2))
    monkeypatch.setattr(lb, "LAST_STILL_S", 20.0)
    with _Web(slow=0.5) as web, _Mute() as mute:
        urls = [web.url, f"http://127.0.0.1:{mute.port}/land.tif"]
        monkeypatch.setattr(hf, "_pinned_row_of", lambda _source: SimpleNamespace(
            sources=tuple(pinned_fetch.Source(url=url) for url in urls)))
        with hf.soil_areas([], begun=begun):
            read = production._read_landcover(source, 2018, BOX, tmp_path / "slow")
        # Once it has answered it is not asked in haste again: only the two parts of the index went to both.
        assert len(web.asked) == read.requests - 2 * len(lb.STILL_S)
    said = capsys.readouterr().err
    assert said.count("the line may be slow: waiting up to 20 s for") == 1 and "the whole file" not in said
    whole = _from_the_whole_file(source, BOX, tmp_path / "whole")
    assert read.window.path.read_bytes() == whole.window.path.read_bytes()


def test_a_line_that_falls_silent_after_the_index_ends_too(source, tmp_path, monkeypatch):
    index_end = TABLE.offsets_at + 8 * ACROSS * DOWN

    class Falling(_Server):
        def __call__(self, url, offset, length=None):
            answer = super().__call__(url, offset, length)
            if length is None or offset >= index_end:
                raise TimeoutError("timed out")
            return answer

    server = Falling()
    with pytest.raises(hf.HighresFetchRefusal, match=r"MB \(the 4 blocks this domain covers\)"):
        production._read_landcover(source, 2018, BOX, tmp_path, urlopen=server)
    assert all(length is not None for _, _, length in server.asked)

import hashlib
import json
import os
from types import SimpleNamespace

import pytest

from gpuwm import child_inputs as lookahead
from gpuwm.static import highres_fetch as hf


@pytest.fixture
def settled(monkeypatch):
    monkeypatch.setattr(lookahead, "_settled", lambda info: True)


def test_recent_file_is_always_read_in_place(tmp_path):
    path = tmp_path / "input"
    path.write_bytes(b"a")
    with lookahead.input_reads():
        lookahead.start_digest(path)
        assert lookahead.take_digest(path) is None


def test_read_once_and_only_during_startup(tmp_path, settled):
    path = tmp_path / "strip"
    path.write_bytes(b"x")
    with lookahead.input_reads():
        lookahead.start_digest(path)
        assert lookahead.take_digest(path) == hashlib.sha256(b"x").hexdigest()
        assert lookahead.take_digest(path) is None
        lookahead.start_digest(path)
    assert lookahead.take_digest(path) is None


@pytest.mark.parametrize("replace", [False, True])
def test_changed_during_read_is_a_miss(tmp_path, monkeypatch, replace, settled):
    path = tmp_path / "strip"
    path.write_bytes(b"a")
    old = path.stat()
    real = lookahead._digest

    def change(*args):
        result = real(*args)
        import time
        time.sleep(0.02)  # allow for the filesystem clock tick
        if replace:
            other = path.with_suffix(".new")
            other.write_bytes(b"b")
            other.replace(path)
        else:
            path.write_bytes(b"b")
        if replace:
            os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns))
        return result

    monkeypatch.setattr(lookahead, "_digest", change)
    with lookahead.input_reads():
        lookahead.start_digest(path)
        assert lookahead.take_digest(path) is None


def test_refusal_does_not_leave_a_worker(tmp_path, monkeypatch, settled):
    import threading
    arrived = threading.Event()
    stopped = threading.Event()

    def slow(path, stamp, alg, stop):
        arrived.set()
        if stop.wait(5):
            stopped.set()

    path = tmp_path / "raster"
    path.touch()
    monkeypatch.setattr(lookahead, "_digest", slow)
    with pytest.raises(KeyboardInterrupt), lookahead.input_reads():
        lookahead.start_digest(path)
        assert arrived.wait(5)
        raise KeyboardInterrupt
    assert stopped.is_set()


def test_landcover_both_pins_and_corruption(tmp_path, monkeypatch, settled):
    source = hf.landcover_source("auto")
    path = tmp_path / source.cache_dir / source.file_name
    path.parent.mkdir(parents=True)
    body = b"x" * 10000
    path.write_bytes(body)
    hf._sidecar(path).write_text(json.dumps({
        "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest(),
        "url": source.url}))
    cfg = SimpleNamespace(enabled=True, fields="auto", cache_root=tmp_path,
                          landcover_source="auto")
    with lookahead.input_reads(), monkeypatch.context() as m:
        m.setattr(hf, "_md5_stream", lambda path: pytest.fail("MD5 reread"))
        m.setattr(hf, "sha256_file", lambda path: pytest.fail("SHA reread"))
        hf.prefetch_landcover_digests(cfg, SimpleNamespace(dx=300))
        assert hf._read_sidecar(path) is not None
        assert hf._md5_file(path) == hashlib.md5(body, usedforsecurity=False).hexdigest()
    path.write_bytes(b"y" * len(body))
    assert hf._read_sidecar(path) is None


def test_parent_reads_use_independent_native_checks_and_survive_a_miss(tmp_path, settled, monkeypatch):
    from gpuwm.io import file_digest
    from gpuwm.offline_child_resume import _sha256
    from gpuwm.offline_child_run import _file_receipt

    path = tmp_path / "frame"
    body = bytes(range(256)) * 9001
    path.write_bytes(body)
    expected = hashlib.sha256(body).hexdigest()
    starts = []
    native = file_digest.start

    def begin(stream):
        starts.append(stream.name)
        return native(stream)

    monkeypatch.setattr(file_digest, "start", begin)
    with lookahead.input_reads():
        for final in (False, True):
            lookahead.start_digest(path, final=final)
            assert lookahead.take_digest(path, final=final) == expected
        assert len(starts) == 2
        monkeypatch.setattr(file_digest, "start", lambda stream: None)
        lookahead.start_digest(path)
        assert _file_receipt(path, initial=True)["sha256"] == expected
        assert _sha256(path) == expected


def test_parent_cancel_closes_native_reader_without_publishing_a_digest(tmp_path, settled, monkeypatch):
    from gpuwm.io import file_digest

    closed = []

    class Job:
        def result(self, stop):
            raise InterruptedError

        def close(self):
            closed.append(True)

    monkeypatch.setattr(file_digest, "start", lambda stream: Job())
    path = tmp_path / "parent"
    path.write_bytes(b"sample")
    with lookahead.input_reads():
        lookahead.start_digest(path)
        assert lookahead.take_digest(path) is None
    assert closed == [True]

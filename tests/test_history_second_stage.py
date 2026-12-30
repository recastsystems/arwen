"""The identity of one history frame is taken beside the write of the next one."""
import hashlib
from threading import Event

import numpy as np
import pytest

from gpuwm import output_identity
from gpuwm.io import file_digest, wrfout
from gpuwm.io.history_pacing import HistoryPace
from gpuwm.io.wrfout import AsyncDomainWrfoutWriter, WrfoutWriter
from test_wrfout import _manual_async_writer, _queue_cpu_ticket
# The whole contract of a frame's identity again, with the second stage on.
from test_wrfout_identity_overlap import *  # noqa: F401,F403

native = pytest.mark.skipif(file_digest._library() is None,
                            reason="this native library has no gpuwm_file_digest_start")


@pytest.fixture(autouse=True)
def two_stages(monkeypatch):
    # One pace per writer, as the constructor gives it.
    monkeypatch.setattr(AsyncDomainWrfoutWriter, "_pace", property(
        lambda self: self.__dict__.setdefault("_own_pace", HistoryPace())))


@pytest.fixture
def order(monkeypatch):
    """What happens to which frame, in order. The first write waits for ``order.go``."""
    class Order(list):
        go = Event()
        fail_write = fail_identity = None
    seen = Order()
    write, begin, record = (WrfoutWriter.write_frame, WrfoutWriter.begin_output_identity,
                            output_identity.completed_file_record)

    def name(writer):
        return writer._final_path.name

    def write_frame(self, *args, **kwargs):
        if not seen:
            assert seen.go.wait(60)
        seen.append(("write", name(self)))
        if seen.fail_write == name(self):
            raise OSError("injected write failure")
        return write(self, *args, **kwargs)

    def begin_output_identity(self):
        begun = begin(self)
        seen.append(("begin", name(self)))
        return begun

    def completed_file_record(path, **kwargs):
        output_identity._check_cancel(kwargs.get("cancel_event"))
        frame = next(n for kind, n in seen if kind == "begin" and n not in done)
        done.append(frame)
        seen.append(("identity", frame))
        assert "taken" in kwargs
        if seen.fail_identity == frame:
            raise OSError("injected checksum read failure")
        return record(path, **kwargs)
    done = []
    monkeypatch.setattr(WrfoutWriter, "write_frame", write_frame)
    monkeypatch.setattr(WrfoutWriter, "begin_output_identity", begin_output_identity)
    monkeypatch.setattr(output_identity, "completed_file_record", completed_file_record)
    return seen


def submit(tmp_path, order, frames):
    writer = _manual_async_writer(Event())
    writer.landings = []
    writer.landing_observer = lambda **kw: writer.landings.append(kw["path"])
    paths = [tmp_path / f"f{i}" for i in range(frames)]
    for i, path in enumerate(paths):
        _queue_cpu_ticket(writer, path, fields={"T": np.full((1, 1, 1), 1.+i, np.float32)})
    order.go.set()
    return writer, paths


@native
def test_next_frame_is_written_while_the_identity_runs(tmp_path, order):
    writer, paths = submit(tmp_path, order, 3)
    writer.close()
    assert order == [("write", "f0"), ("begin", "f0"),
                     ("write", "f1"), ("begin", "f1"), ("identity", "f0"),
                     ("write", "f2"), ("begin", "f2"), ("identity", "f1"), ("identity", "f2")]
    assert writer.landings == writer.paths == paths
    for path, proof in zip(paths, writer.completed_records, strict=True):
        raw = path.read_bytes()
        assert (proof.size, proof.sha256) == (len(raw), hashlib.sha256(raw).hexdigest())
    assert writer.pending == writer._identity_bytes == writer._pending_bytes == 0
    assert writer._identity_pending == 0 and writer._landed_total == 3


@native
def test_failed_identity_stops_the_frame_behind_it(tmp_path, order):
    order.fail_identity = "f0"
    writer, paths = submit(tmp_path, order, 2)
    with pytest.raises(RuntimeError, match="wrfout writer failed") as error:
        writer.close()
    assert "checksum read failure" in str(error.value.__cause__)
    assert not writer.landings and not writer.paths and writer.pending == 0
    assert not any(path.exists() for path in paths)


@native
def test_failed_write_keeps_the_whole_frame_before_it(tmp_path, order):
    order.fail_write = "f1"
    writer, paths = submit(tmp_path, order, 3)
    with pytest.raises(RuntimeError, match="wrfout writer failed") as error:
        writer.close()
    assert "injected write failure" in str(error.value.__cause__)
    assert writer.landings == writer.paths == paths[:1]
    assert [path.exists() for path in paths] == [True, False, False]
    assert writer.pending == 0


@native
def test_stop_leaves_no_half_file(tmp_path, order, monkeypatch):
    """Another domain's failure while the digest runs: the hidden file never gets its name."""
    writer, paths = submit(tmp_path, order, 1)
    result = file_digest.FileDigest.result

    def stopped(self, cancel_event=None):
        cancel_event.set()
        return result(self, cancel_event)
    monkeypatch.setattr(file_digest.FileDigest, "result", stopped)
    with pytest.raises(RuntimeError, match="wrfout writer failed"):
        writer.close()
    assert not paths[0].exists() and not writer.paths
    assert not [p for p in tmp_path.iterdir() if p.is_file() and p.name == paths[0].name]


@native
@pytest.mark.parametrize("size", [0, 1, (1 << 20) - 1, 1 << 20, (3 << 20) + 5])
def test_digest_is_the_same_as_before(tmp_path, size):
    path = tmp_path / "file"
    path.write_bytes(np.random.default_rng(3).bytes(size))
    with output_identity.open_publication_file(path) as handle:
        published = output_identity._revision(handle)
        digest = file_digest.start(handle)
        try:
            taken = output_identity.completed_file_record(
                path, published=published, handle=handle, taken=digest)
        finally:
            digest.close()
            digest.close()
        handle.seek(0)
        assert taken == output_identity.completed_file_record(path, published=published, handle=handle)


@native
def test_file_changed_after_its_digest_began_is_refused(tmp_path):
    path = tmp_path / "file"
    path.write_bytes(b"a" * 100)
    with output_identity.open_publication_file(path) as handle:
        published = output_identity._revision(handle)
        digest = file_digest.start(handle)
        digest.result()

        class Taken:
            def result(self, cancel_event=None):
                with path.open("ab") as other:
                    other.write(b"b")
                return 100, hashlib.sha256(b"a" * 100).hexdigest()
        with pytest.raises(output_identity.OutputChangedError):
            output_identity.completed_file_record(
                path, published=published, handle=handle, taken=Taken())
        digest.close()


def test_library_without_the_entry_reads_the_file_as_before(tmp_path, monkeypatch):
    monkeypatch.setattr(file_digest, "_library", lambda: None)
    writer = _manual_async_writer(Event())
    for name in ("f0", "f1"):
        _queue_cpu_ticket(writer, tmp_path / name)
    writer.close()
    assert writer.paths == [tmp_path / "f0", tmp_path / "f1"] and writer.paths[1].exists()


def test_protected_run_keeps_one_stage(tmp_path, monkeypatch):
    monkeypatch.setattr(AsyncDomainWrfoutWriter, "_pace", None)
    monkeypatch.setattr(wrfout.WrfoutWriter, "begin_output_identity",
                        lambda self: pytest.fail("a second stage without a pace"))
    writer = _manual_async_writer(Event())
    _queue_cpu_ticket(writer, tmp_path / "frame")
    writer.close()
    assert len(writer.paths) == 1


@native
def test_frame_with_its_digest_apart_holds_nobody(tmp_path, order, monkeypatch):
    """One frame writing, one with its digest apart: the next frame may be made."""
    from gpuwm.io import history_pacing

    monkeypatch.setattr(history_pacing, "second_fits", lambda size, budget: True)
    second = Event()
    write = WrfoutWriter.write_frame

    def held(self, *args, **kwargs):
        if self._final_path.name == "f1":
            assert second.wait(60)
        return write(self, *args, **kwargs)
    monkeypatch.setattr(WrfoutWriter, "write_frame", held)
    writer, paths = submit(tmp_path, order, 2)
    waited = Event()
    while not writer._apart:
        assert writer._thread.is_alive()
        waited.wait(.01)
    try:
        assert writer.pending == 2 and writer._pending == writer._identity_pending == 1
        writer._before_history()
        assert writer._capacity_wait_s == 0
        assert writer.pending_work_bytes == 3 * writer._apart_bytes > 0
    finally:
        second.set()
        writer.close()
    assert writer.paths == paths and writer.pending == writer._apart == writer._apart_bytes == 0

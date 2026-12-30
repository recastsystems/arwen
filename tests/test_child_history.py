"""Child publication keeps host ownership, insertion order and the stop boundary."""
from threading import Event, get_ident

import numpy as np
import pytest

from gpuwm.io.child_history import ChildHistory


def test_writer_holds_an_independent_frame_and_lands_on_the_caller():
    entered, finish = Event(), Event()
    published = []
    caller = get_ident()
    frame = {"Z": np.arange(20), "A": np.ones(3)}

    def write(owned):
        assert get_ident() != caller
        entered.set()
        assert finish.wait(5)
        assert list(owned) == ["Z", "A"]
        np.testing.assert_array_equal(owned["Z"], np.arange(20))

    with ChildHistory() as writer:
        writer.submit(frame, write, lambda: published.append(get_ident()))
        assert entered.wait(5)
        frame["Z"].fill(-1)
        writer.poll()
        assert not published
        finish.set()
        writer.wait()
        writer.poll()
    assert published == [caller]


def test_failure_propagates_without_a_ready_notice():
    def write(_):
        raise OSError("publication failed")

    with pytest.raises(OSError, match="publication failed"), ChildHistory() as writer:
        writer.submit({}, write, lambda: pytest.fail("published failed output"))


def test_stop_finishes_the_pending_write_before_unwind():
    events = []
    with pytest.raises(KeyboardInterrupt), ChildHistory() as writer:
        writer.submit({}, lambda _: events.append("written"),
                      lambda: events.append("reported"))
        raise KeyboardInterrupt
    assert events == ["written", "reported"]


def test_next_frame_waits_for_the_previous_one():
    events = []
    with ChildHistory() as writer:
        for i in range(3):
            writer.submit({}, lambda _, i=i: events.append(("written", i)),
                          lambda i=i: events.append(("reported", i)))
    assert events == [(action, i) for i in range(3) for action in ("written", "reported")]


def test_publication_failure_does_not_replace_a_stop():
    def write(_):
        raise OSError("no space")

    with pytest.raises(KeyboardInterrupt), ChildHistory() as writer:
        writer.submit({}, write, lambda: pytest.fail("published failed output"))
        raise KeyboardInterrupt


def test_interrupted_copy_fences_the_partial_batch(monkeypatch):
    from types import SimpleNamespace
    from gpuwm.io import checkpoint_staging

    calls = []

    class Array:
        size = 1
        dtype = np.dtype("f")
        nbytes = 4
        shape = (1,)
        device = SimpleNamespace(id=0)
        flags = SimpleNamespace(c_contiguous=True)

        def get(self, **kwargs):
            calls.append("copy")
            if len(calls) == 2:
                raise KeyboardInterrupt

    stream = SimpleNamespace(synchronize=lambda: calls.append("wait"))
    cuda = SimpleNamespace(Device=lambda: Array.device, alloc_pinned_memory=bytearray,
                           get_current_stream=lambda: stream)
    monkeypatch.setattr(checkpoint_staging, "_cupy",
                        lambda: SimpleNamespace(cuda=cuda, ndarray=Array))
    monkeypatch.setenv("GPUWM_CHECKPOINT_PINNED", "1")
    with pytest.raises(KeyboardInterrupt):
        checkpoint_staging.StagedSnapshot().stage({"x": Array(), "y": Array()}, None)
    assert calls == ["copy", "copy", "wait"]


def test_only_the_history_thread_lowers_its_priority(monkeypatch):
    import sys
    from gpuwm.io import child_history

    if sys.platform != "linux":
        pytest.skip("nice is per thread on Linux")
    calls = []
    caller = get_ident()

    def refuse(inc):
        calls.append((get_ident(), inc))
        raise PermissionError

    monkeypatch.setattr(child_history.os, "nice", refuse)
    published = []
    with ChildHistory() as writer:
        for _ in range(2):
            writer.submit({}, lambda _: None, lambda: published.append(True))
    assert len(calls) == 1
    assert calls[0][0] != caller and calls[0][1] > 0
    assert published == [True, True]


def test_publisher_writes_the_same_file_and_surfaces_failures(tmp_path):
    from gpuwm.io.child_history import HistoryFile

    field = np.arange(9 * 10, dtype=np.float32).reshape(9, 10)
    options = dict(nx=10, ny=9, nz=3, dx=3000., dy=3000.,
                   global_attrs={"START_DATE": "2024-01-01_00:00:00"})
    stamp = "2024-01-01_00:00:00"
    source = tmp_path / "source"
    target = tmp_path / "copy"
    HistoryFile(source, stamp, options)({"TSK": field})
    notices = []
    with pytest.raises(FileExistsError), ChildHistory() as writer:
        writer.submit({"TSK": field}, HistoryFile(target, stamp, options),
                      lambda: notices.append(target.is_file()))
        field.fill(-1)
        writer.wait()
        assert target.read_bytes() == source.read_bytes()
        writer.submit({"TSK": field}, HistoryFile(target / "impossible", stamp, options),
                      lambda: pytest.fail("failed output was announced"))
    assert notices == [True]
    assert target.read_bytes() == source.read_bytes()


@pytest.mark.parametrize("fail", [False, True])
def test_streamed_checkpoint_waits_for_history_acceptance(tmp_path, monkeypatch, fail):
    from gpuwm.io import child_history
    from gpuwm.io.child_history import HistoryFile

    inputs = {"T": np.arange(7)}
    final = tmp_path / "checkpoint.npz"
    final.write_bytes(b"previous")
    ready = []
    archive_written = Event()

    def consume(path, stamp, options, fields, *, consumed):
        assert fields["T"] is inputs["T"]
        frozen = fields["T"].copy()
        consumed.set_result(None)
        assert archive_written.wait(5)
        assert final.read_bytes() == b"previous"
        np.testing.assert_array_equal(frozen, np.arange(7))
        if fail:
            raise OSError("history validation")
        path.write_bytes(b"complete")

    def prepare(path):
        def publish():
            assert path != final and path.parent == final.parent
            path.write_bytes(b"next")
            archive_written.set()

        return publish, False

    monkeypatch.setattr(child_history, "write_file", consume)

    def run():
        with ChildHistory() as queue:
            queue.submit_store(inputs, HistoryFile(tmp_path / "frame", "", {}),
                               lambda: ready.append("history"))
            inputs["T"].fill(-1)
            publish, deferred = queue.beside_checkpoint(final, prepare)
            assert not deferred
            assert publish() == final
            queue.wait()
            ready.append("checkpoint")

    if fail:
        with pytest.raises(OSError, match="history validation"):
            run()
        assert final.read_bytes() == b"previous"
        assert not ready
    else:
        run()
        assert final.read_bytes() == b"next"
        assert ready == ["history", "checkpoint"]
    assert not list(tmp_path.glob(".checkpoint.npz.tmp.*"))


def test_store_error_before_consumption_wakes_the_caller(tmp_path, monkeypatch):
    from gpuwm.io import child_history
    from gpuwm.io.child_history import HistoryFile

    def refuse(*args, **kwargs):
        raise OSError("bad schema")

    monkeypatch.setattr(child_history, "write_file", refuse)
    with pytest.raises(OSError, match="bad schema"), ChildHistory() as queue:
        queue.submit_store({}, HistoryFile(tmp_path / "out", "", {}),
                           lambda: pytest.fail("published"))


@pytest.mark.parametrize("step", [45, 46])
def test_delayed_child_writer_uses_snapshot_time_and_step(tmp_path, monkeypatch, step):
    from datetime import datetime, timedelta
    from types import SimpleNamespace
    import netCDF4
    from gpuwm import offline_child_run as run
    from gpuwm.io import child_history
    from gpuwm.io.wrfout import wrfout_filename

    cfg = SimpleNamespace(dt=1.2, nx=10, ny=9, nz=3, dx=300., dy=300.,
                          grid_id=2, hybrid_opt=2, etac=0.2, sf_surface_physics=0,
                          num_soil_layers=4)
    lat, lon = np.meshgrid(np.linspace(35., 35.024, 9), np.linspace(-98., -97.973, 10), indexing="ij")
    initial = SimpleNamespace(valid_time=datetime(2011, 5, 24, 21, 45), fields={"XLAT": lat, "XLONG": lon})
    placement = SimpleNamespace(i_parent_start=71, j_parent_start=64, parent_grid_ratio=3)
    clock = run._child_boundary_clock(cfg, lbc_interval_seconds=36, steps=60,
                                      output_steps=5)
    for _ in range(step):
        clock.advance()
    field = np.arange(90, dtype=np.float32).reshape(9, 10)
    monkeypatch.setattr(run, "_output_fields", lambda *a, **kw: {"TSK": field})
    valid = initial.valid_time + timedelta(seconds=clock.elapsed_seconds)
    path = tmp_path / wrfout_filename(valid.replace(microsecond=0), domain_id=2)
    held = Event()
    writer = child_history.write_file

    def delayed(*args, **kwargs):
        assert held.wait(5)
        return writer(*args, **kwargs)

    monkeypatch.setattr(child_history, "write_file", delayed)
    notices = []
    with ChildHistory() as queue:
        run._write_frame(path, None, cfg, initial, valid, {}, placement,
                         history=queue, landed=lambda: notices.append(path.exists()),
                         snapshot_clock=(clock.elapsed_seconds, clock.step_count))
        clock.advance()
        field.fill(-1)
        assert not path.exists() and not notices
        held.set()
    assert notices == [True]
    with netCDF4.Dataset(path) as ds:
        assert int(ds["ITIMESTEP"][0]) == step
        assert ds["XTIME"][0] == np.float32((step * 6 / 5) / 60.0)
        assert ds["Times"][0].tobytes().decode() == valid.strftime("%Y-%m-%d_%H:%M:%S")
        assert ds["TSK"][0, -1, -1] == 89
        assert ds.getncattr("CEN_LAT") == np.float32(lat[4, 0])
        assert ds.getncattr("CEN_LON") == pytest.approx(lon[0, 4:6].mean(), abs=1e-5)


def test_child_history_tool_failure_keeps_its_reason_and_blocks_checkpoint(
        tmp_path, monkeypatch):
    from gpuwm.io import child_history
    from gpuwm.prep_output import ToolFailed

    def fail_after_copy(*args, consumed, **kwargs):
        consumed.set_result(None)
        raise ToolFailed(3, ["history-tool"], stderr="disk quota exceeded", about="frame")

    def prepare(path):
        return lambda: path.write_bytes(b"pending"), False

    monkeypatch.setattr(child_history, "write_file", fail_after_copy)
    checkpoint = tmp_path / "checkpoint.npz"
    with pytest.raises(ToolFailed, match="disk quota exceeded"), ChildHistory() as queue:
        queue.submit_store({}, child_history.HistoryFile(tmp_path / "frame", "", {}),
                           lambda: pytest.fail("reported failed history"))
        publish, deferred = queue.beside_checkpoint(checkpoint, prepare)
        assert not deferred
        publish()
    assert not checkpoint.exists()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("failure", ["alloc", "pool", "submit"])
def test_store_frame_survives_refused_owned_copy(monkeypatch, failure):
    from gpuwm.io import child_history as module
    import numpy as np

    def refuse(*a, **k):
        raise MemoryError("snapshot refused")

    frames = {"x": np.arange(80000, dtype=np.float32), "y": np.arange(80000)}
    written = []

    def write(data, *, consumed):
        written.append(tuple((name, field.tobytes()) for name, field in data.items()))
        consumed.set_result(None)

    original = tuple((k, v.tobytes()) for k, v in frames.items())
    monkeypatch.setattr(module, "_mem_available_bytes", lambda: 1 << 38)
    with module.ChildHistory() as q:
        with monkeypatch.context() as m:
            if failure == "alloc":
                m.setattr(module.np, "empty", refuse)
            elif failure == "pool":
                m.setattr(module, "ThreadPoolExecutor", refuse)
            else:
                m.setattr(module.ThreadPoolExecutor, "submit", refuse)
            assert not q.submit_host_snapshot(frames, write, lambda: None)
        q.submit_store(frames, write, lambda: written.append("ready"))
        frames["x"].fill(0)
    assert written == [original, "ready"]


def test_host_snapshot_submission_cannot_publish_twice(monkeypatch):
    from gpuwm.io import child_history as module
    import numpy as np

    late, events = [], []

    def failed_submit(call):
        late.append(call)
        raise RuntimeError("can't start new thread")

    with module.ChildHistory() as q:
        monkeypatch.setattr(q._pool, "submit", failed_submit)
        assert q.submit_host_snapshot({"v": np.array([3])},
                                      lambda x: events.append(x["v"][0]),
                                      lambda: events.append("ready"))
        late.pop()()
        q.wait()
    assert events == [3, "ready"]


def test_host_snapshot_does_not_retry_writer_errors(monkeypatch):
    from gpuwm.io import child_history as module

    def failed(_):
        raise OSError("history disk full")

    with pytest.raises(OSError, match="history disk full"), module.ChildHistory() as q:
        assert q.submit_host_snapshot({}, failed, lambda: pytest.fail("ready before success"))


def _two_frames(writer, tmp_path, first, last, dropped):
    """One file being written, the last one behind it, and a checkpoint beside both."""
    seen = []
    writer._enqueue(first, lambda: seen.append("first"))
    writer._accept_owned(last, lambda: seen.append("last"), lambda: dropped.append(True))
    assert writer._waiting is not None
    final = tmp_path / "checkpoint.npz"
    publish = writer.staged_checkpoint(
        final, lambda private: lambda: private.write_bytes(b"state"), drained_later=True)
    return seen, final, publish


def test_a_checkpoint_follows_the_last_frame_that_waits_behind_another(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    go, dropped = Event(), []
    with ThreadPoolExecutor(1) as pool, ChildHistory() as writer:
        seen, final, publish = _two_frames(
            writer, tmp_path, lambda: go.wait(10), lambda: (tmp_path / "last").write_bytes(b"x"), dropped)
        joined = pool.submit(publish)
        assert not final.exists() and not joined.done()
        go.set()
        writer.finish()
        assert joined.result(10) == final
    assert seen == ["first", "last"] and not dropped
    assert (tmp_path / "last").exists() and final.read_bytes() == b"state"


@pytest.mark.parametrize("failing", ["first", "last"])
def test_no_checkpoint_when_either_of_the_last_two_frames_failed(tmp_path, failing):
    from concurrent.futures import ThreadPoolExecutor

    go, dropped, wrote = Event(), [], []

    def first():
        go.wait(10)
        if failing == "first":
            raise OSError("disk full")

    def last():
        if failing == "last":
            raise OSError("disk full")
        wrote.append(True)

    with pytest.raises(OSError, match="disk full"), ThreadPoolExecutor(1) as pool, ChildHistory() as writer:
        seen, final, publish = _two_frames(writer, tmp_path, first, last, dropped)
        joined = pool.submit(publish)
        go.set()
        try:
            writer.finish()
        finally:
            with pytest.raises((OSError, RuntimeError)):    # told, never left waiting
                joined.result(10)
    assert not final.exists() and not list(tmp_path.glob(".checkpoint*"))
    assert bool(dropped) == (failing == "first") and not wrote


def test_an_error_between_the_checkpoint_and_the_hand_over_does_not_hang(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    error = RuntimeError("the model failed")
    with pytest.raises(RuntimeError, match="the model failed"), ThreadPoolExecutor(1) as pool, \
            ChildHistory() as writer:
        seen, final, publish = _two_frames(writer, tmp_path, lambda: None, lambda: None, [])
        joined = pool.submit(publish)
        writer.finish_followed(error)
        assert joined.result(10) == final
        raise error
    assert seen == ["first", "last"]

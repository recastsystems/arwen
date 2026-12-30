"""Host staging must work with a warm slab, smaller pins or no pins."""
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.io import checkpoint_staging as staging
from gpuwm.io import child_history


class _AllocationError(RuntimeError):
    def __init__(self, status):
        self.status = status


def _fake_cupy(monkeypatch, pin):
    calls = []
    device = SimpleNamespace(id=0)

    class Array:
        shape = (2, 2)
        size = 4
        dtype = np.dtype('i')
        nbytes = 16
        flags = SimpleNamespace(c_contiguous=True)

        def __init__(self, n):
            self.n = n
            self.device = device

        def get(self, *, out, stream, blocking):
            out.fill(self.n)
            calls.append(blocking)

    event = SimpleNamespace(record=lambda stream: None, synchronize=lambda: None)
    cuda = SimpleNamespace(Device=lambda: device, Event=lambda: event,
                           alloc_pinned_memory=pin,
                           runtime=SimpleNamespace(CUDARuntimeError=_AllocationError),
                           get_current_stream=lambda: SimpleNamespace(synchronize=lambda: None))
    monkeypatch.setattr(staging, '_cupy', lambda: SimpleNamespace(cuda=cuda, ndarray=Array))
    monkeypatch.setenv(staging.ENV, '1')
    return calls, {'second': Array(2), 'first': Array(1)}


@pytest.mark.parametrize('refuse', ['large', 'every', 'second', 'reserved', 'pageable'])
def test_staging_holds_the_same_frame_under_pressure(monkeypatch, refuse):
    pins = []

    def pin(n):
        pins.append(n)
        if refuse == 'every' or (refuse == 'second' and len(pins) == 3):
            raise _AllocationError(2)
        if n > 16:
            raise MemoryError
        return bytearray(n)

    calls, fields = _fake_cupy(monkeypatch, pin)
    reserved = None
    if refuse in ('reserved', 'pageable'):
        reserved = SimpleNamespace(size=512, data=np.empty(512, 'u1'),
                                   pinned=refuse == 'reserved')
    stage = staging.StagedSnapshot(reserved=reserved)
    result = stage.stage(fields, None)
    stage.wait()
    assert list(result) == ['first', 'second']
    assert calls == {'large': [False, False], 'every': [True, True],
                     'second': [False, True], 'reserved': [False, False],
                     'pageable': [True, True]}[refuse]
    if reserved is not None:
        assert not pins
    for name, value in fields.items():
        assert result[name].shape == value.shape
        assert result[name].dtype == value.dtype
        assert np.all(result[name] == value.n)
    stage.release()


def test_unrelated_cuda_failure_is_fatal(monkeypatch):
    def fail(n):
        raise _AllocationError(700)

    calls, fields = _fake_cupy(monkeypatch, fail)
    with pytest.raises(_AllocationError):
        staging.StagedSnapshot().stage(fields, None)
    assert not calls


def test_full_host_store_consumed_before_return(monkeypatch):
    def refuse(_):
        raise MemoryError

    monkeypatch.setattr(child_history, '_copy', refuse)
    monkeypatch.setattr(child_history, '_snapshot_host_fields', refuse)
    events = []
    fields = {'a': np.array([2])}
    with child_history.ChildHistory() as history:
        history.submit(fields, lambda f: events.append(f['a'].item()),
                       lambda: events.append('landed'))
        fields['a'].fill(-1)
        assert events == [2, 'landed']


def test_host_only_submission_never_touches_the_reserved_device_slab(monkeypatch):
    from threading import Event, get_ident

    monkeypatch.setenv("GPUWM_ASYNC_HOST_HISTORY", "1")
    original = np.arange(100000, dtype="f")
    entered, resume = Event(), Event()
    caller = get_ident()

    def write(fields):
        assert get_ident() != caller
        entered.set()
        assert resume.wait(5)
        assert np.array_equal(fields["X"], np.arange(100000, dtype="f"))

    with child_history.ChildHistory() as history:
        history._reserve = SimpleNamespace(result=lambda: pytest.fail("host asked for device slab"))
        try:
            history.submit({"X": original}, write, lambda: None)
            assert entered.wait(5)
            original.fill(-1)
        finally:
            history._reserve = None
            resume.set()


def test_borrowed_checkpoint_when_parallel_host_copy_is_refused(monkeypatch):
    def refuse(fields):
        raise MemoryError

    monkeypatch.setattr(child_history, "_snapshot_host_fields", refuse)
    with child_history.ChildHistory() as history:
        assert not history.submit_host_snapshot({"X": np.zeros(5)}, None, None)
        assert history._pending is None


@pytest.mark.parametrize("fail", [False, True])
def test_checkpoint_tracks_the_submitted_generation(fail):
    from concurrent.futures import Future, ThreadPoolExecutor
    from threading import Event

    frame, later = Future(), Future()
    started = Event()
    calls = []

    def publish():
        calls.append("published")
        return "done"

    publish.release = lambda: calls.append("released")
    with child_history.ChildHistory() as writer, ThreadPoolExecutor(1) as pool:
        assert writer.after_history(publish) is publish
        writer._pending = frame, lambda: None
        ordered = writer.after_history(publish)
        writer._pending = later, lambda: None
        later.set_result(None)
        writer.poll()

        def run():
            started.set()
            return ordered()
        job = pool.submit(run)
        assert started.wait(5)
        assert not job.done()
        if fail:
            frame.set_exception(OSError("failed frame"))
            with pytest.raises(OSError, match="failed frame"):
                job.result(timeout=5)
            assert calls == ["released"]
        else:
            frame.set_result(None)
            assert job.result(timeout=5) == "done"
            assert calls == ["published"]


def test_short_reservation_only_allocates_the_overflow(monkeypatch):
    requested = []

    def pin(n):
        requested.append(n)
        return bytearray(n)

    calls, fields = _fake_cupy(monkeypatch, pin)
    reserved = SimpleNamespace(size=256, data=np.empty(256, 'u1'), pinned=False)
    stage = staging.StagedSnapshot(reserved=reserved)
    out = stage.stage(fields, None)
    stage.wait()
    assert requested == [16]
    assert calls == [True, False]
    assert np.shares_memory(out['first'], reserved.data)
    assert np.all(out['second'] == 2)
    stage.release()


def test_drained_history_storage_belongs_to_last_checkpoint(monkeypatch):
    from concurrent.futures import Future

    requested = []

    def pin(n):
        requested.append(n)
        return bytearray(n)

    calls, fields = _fake_cupy(monkeypatch, pin)
    closed, order = [], []
    reserved = SimpleNamespace(data=np.empty(256, 'u1'), pinned=True,
                               close=lambda: closed.append("unpin"))
    with child_history.ChildHistory() as history:
        history._reserve = Future()
        history._reserve.set_result(reserved)
        previous = Future()
        previous.set_result(None)
        history._pending = previous, lambda: order.append("first")
        history._waiting = (lambda: order.append("write"),
                            lambda: order.append("last"), lambda: None)
        history.finish_downloads()
        assert order == ["first", "write", "last"]
        assert history._reserve is None and not closed
        stage = staging.StagedSnapshot(reserved=history.checkpoint_buffer())
        result = stage.stage(fields, None)
        stage.wait()
        assert np.shares_memory(result["first"], reserved.data)
        assert requested == [16]
        assert np.all(result["first"] == 1) and np.all(result["second"] == 2)
        assert calls == [False, False]
        stage.release()
    assert closed == ["unpin"]


def test_final_publication_failure_never_lends_the_download():
    from concurrent.futures import Future

    closed = []
    error = OSError("write failed")
    # The failed publication remains pending. The exit drain must
    # propagate that same refusal even if a caller caught it once.
    with pytest.raises(OSError) as exit_error, child_history.ChildHistory() as history:
        history._reserve = Future()
        history._reserve.set_result(SimpleNamespace(close=lambda: closed.append(True)))
        failed = Future()
        failed.set_exception(error)
        history._pending = failed, lambda: pytest.fail("announced a failed frame")
        with pytest.raises(OSError) as drain_error:
            history.finish_downloads()
        assert drain_error.value is error
        assert history.checkpoint_buffer() is None and not closed
    assert exit_error.value is error
    assert closed == [True]


def test_last_checkpoint_keeps_prior_independent_storage():
    from concurrent.futures import Future

    closed = []
    with child_history.ChildHistory() as history:
        for name in ("_reserve", "_restart"):
            ticket = Future()
            ticket.set_result(SimpleNamespace(close=lambda n=name: closed.append(n)))
            setattr(history, name, ticket)
        prior = history.checkpoint_buffer()
        history.finish_downloads()
        assert history.checkpoint_buffer() is prior and history._reserve is not None
    assert sorted(closed) == ["_reserve", "_restart"]

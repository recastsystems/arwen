"""A pinned-allocation failure cannot change the payload or acknowledge a failed write."""
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.io import checkpoint_staging as staging
from gpuwm.io.child_history import ChildHistory


class _CudaError(RuntimeError):
    def __init__(self, status):
        self.status = status


class _DeviceArray:
    device = SimpleNamespace(id=0)

    def __init__(self, data):
        self.data = data
        self.shape, self.dtype, self.flags = data.shape, data.dtype, data.flags
        self.size, self.nbytes = data.size, data.nbytes

    def get(self, out=None, stream=None, blocking=True):
        if out is None:
            return self.data.copy()
        if blocking:
            out[...] = self.data
        else:
            stream.pending.append((out, self.data))
        return out


def _install(monkeypatch, allocate):
    class Stream:
        def __init__(self):
            self.pending = []

        def synchronize(self):
            for out, src in self.pending:
                out[...] = src
            self.pending.clear()

    class Event:
        def record(self, stream):
            self.synchronize = stream.synchronize

    stream = Stream()
    cuda = SimpleNamespace(
        Device=lambda: _DeviceArray.device, Event=Event,
        alloc_pinned_memory=allocate, get_current_stream=lambda: stream,
        runtime=SimpleNamespace(CUDARuntimeError=_CudaError))
    monkeypatch.setattr(staging, "_cupy",
                        lambda: SimpleNamespace(cuda=cuda, ndarray=_DeviceArray))
    monkeypatch.setattr(staging, "_warned", False)
    monkeypatch.setenv(staging.ENV, "1")
    return stream


@pytest.mark.parametrize("limit", [4, 256, 0, "second"])
def test_snapshot_refusal_keeps_words_and_order(monkeypatch, limit, capsys):
    attempts = []

    def allocate(size):
        attempts.append(size)
        if limit == "second":
            if len(attempts) == 2:
                raise MemoryError
        elif size > limit * 2**20:
            raise _CudaError(2)
        return bytearray(size)

    stream = _install(monkeypatch, allocate)
    # Exercise both the large aggregate limit and an individual array
    # that cannot fit the reduced slab. A single repeated source saves RAM.
    large = np.arange((65 if limit == 256 else 5) * 2**18, dtype=np.float32)
    fields = {k: _DeviceArray(large) for k in "DCBA"}
    fields["short"] = _DeviceArray(large[:1024])
    fields["host"] = np.array([-0., np.nan])
    for i in range(2 if limit == "second" else 1):
        stage = staging.StagedSnapshot()
        host = stage.stage(fields, lambda x: x.copy() if isinstance(x, np.ndarray) else x.get())
        assert list(host) == sorted(fields)
        stage.wait()
        assert not stream.pending
        for k, arr in fields.items():
            src = arr if isinstance(arr, np.ndarray) else arr.data
            assert host[k].dtype == src.dtype and host[k].shape == src.shape
            assert memoryview(host[k]).cast("B") == memoryview(src).cast("B")
        if limit == 4:
            assert stage.staged_arrays == 1 and stage.fallback_arrays == 5
        if limit == 256:
            assert stage.staged_arrays == 5 and max(attempts[1:]) <= 256 << 20
        if limit == 0:
            assert stage.staged_arrays == 0 and stage.fallback_arrays == 6
        stage.release()
        del host
    assert len(attempts) > 1
    assert len(capsys.readouterr().err.splitlines()) == 1


def test_allocation_fallback_does_not_mask_cuda_failure(monkeypatch):
    def refuse(size):
        raise _CudaError(700)

    _install(monkeypatch, refuse)
    with pytest.raises(_CudaError) as exc:
        staging.StagedSnapshot().stage({"x": _DeviceArray(np.arange(3))}, None)
    assert exc.value.status == 700


def test_pageable_allocation_uses_original_copier(monkeypatch):
    def refuse(*args, **kwargs):
        raise MemoryError

    _install(monkeypatch, refuse)
    value = _DeviceArray(np.arange(8))
    called = []
    with monkeypatch.context() as m:
        m.setattr(staging.np, "empty", refuse)
        result = staging.StagedSnapshot().stage(
            {"x": value}, lambda a: called.append(a) or a.get())
    assert called == [value]
    np.testing.assert_array_equal(result["x"], value.data)


def test_host_copy_pressure_writes_before_reset_and_preserves_errors(monkeypatch):
    from gpuwm.io import child_history

    def refuse(_):
        raise MemoryError

    _install(monkeypatch, bytearray)
    monkeypatch.setattr(child_history, "_copy", refuse)
    original = np.arange(4)
    events = []

    def write(fields):
        assert fields["host"] is original
        events.append(fields["host"].copy())

    with ChildHistory() as worker:
        worker.submit({"host": original}, write, lambda: events.append("ready"))
        original.fill(0)
        assert events[1] == "ready"
        np.testing.assert_array_equal(events[0], np.arange(4))
        with pytest.raises(OSError, match="disk full"):
            worker.submit({"host": original}, lambda _: (_ for _ in ()).throw(OSError("disk full")),
                          lambda: pytest.fail("false report"))

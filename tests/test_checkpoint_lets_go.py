"""A checkpoint holds the arrays of the card until their copies have landed, not until the writer gets to it.

The writer thread first waits for the history frames queued before the checkpoint. A run of 450 x 369 x 49 so kept
186 to 310 MiB of replaced arrays on the card for about 30 steps after each checkpoint.
"""
import gc
import threading
import time
import weakref
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.io import checkpoint_staging as staging


class _DeviceArray:
    device = SimpleNamespace(id=0)

    def __init__(self, data):
        self.data = data
        self.shape, self.dtype, self.flags = data.shape, data.dtype, data.flags
        self.size, self.nbytes = data.size, data.nbytes

    def get(self, out=None, stream=None, blocking=True):
        assert not blocking
        stream.append((out, self.data.copy()))
        return out


@pytest.fixture
def card(monkeypatch):
    """A card whose copies land when the test says so."""
    landed, stream, broken = threading.Event(), [], []

    class Event:
        def record(self, on):
            assert on is stream

        def synchronize(self):
            landed.wait(20)
            if broken:
                raise RuntimeError(broken[0])
            for out, data in list(stream):
                out[...] = data

    cuda = SimpleNamespace(Device=lambda: _DeviceArray.device, Event=Event, alloc_pinned_memory=bytearray,
                           get_current_stream=lambda: stream,
                           runtime=SimpleNamespace(CUDARuntimeError=RuntimeError))
    monkeypatch.setattr(staging, "_cupy", lambda: SimpleNamespace(cuda=cuda, ndarray=_DeviceArray))
    monkeypatch.setenv(staging.ENV, "1")
    yield SimpleNamespace(landed=landed, broken=broken)
    landed.set()


def _staged():
    fields = {name: _DeviceArray(np.arange(64, dtype=np.float32) + i) for i, name in enumerate("abc")}
    refs, words = [weakref.ref(a) for a in fields.values()], {k: a.data.copy() for k, a in fields.items()}
    stage = staging.StagedSnapshot()
    return stage, stage.stage(fields, None), refs, words


def _gone(refs):
    end = time.monotonic() + 10
    while any(ref() is not None for ref in refs) and time.monotonic() < end:
        gc.collect()
        time.sleep(0.005)
    return all(ref() is None for ref in refs)


def test_the_arrays_go_when_the_copies_have_landed(card):
    stage, host, refs, words = _staged()
    gc.collect()
    assert all(ref() is not None for ref in refs)       # a copy still on its way reads them
    card.landed.set()
    assert _gone(refs)                                  # and nobody has asked the writer yet
    stage.wait()
    assert all(np.array_equal(host[k], v) for k, v in words.items())
    stage.release()


def test_the_writer_still_waits_for_the_copies(card):
    stage, host, refs, words = _staged()
    writer = threading.Thread(target=stage.wait)
    writer.start()
    writer.join(0.1)
    assert writer.is_alive()
    card.landed.set()
    writer.join(10)
    assert not writer.is_alive() and _gone(refs)
    assert all(np.array_equal(host[k], v) for k, v in words.items())


def test_a_failed_copy_is_the_writers_to_report(card):
    stage, _host, refs, _words = _staged()
    card.broken.append("the card is gone")
    card.landed.set()
    with pytest.raises(RuntimeError, match="the card is gone"):
        stage.wait()


def test_without_a_thread_to_spare_the_writer_lets_them_go(card, monkeypatch):
    class Refused(threading.Thread):
        def start(self):
            raise RuntimeError("can't start new thread")

    with monkeypatch.context() as m:
        m.setattr(staging.threading, "Thread", Refused)
        stage, _host, refs, _words = _staged()
    card.landed.set()
    gc.collect()
    assert all(ref() is not None for ref in refs)
    stage.wait()
    assert _gone(refs)

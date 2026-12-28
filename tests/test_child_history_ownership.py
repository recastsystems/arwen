"""CPU copies model a stop at either end of the history handoff."""
from concurrent.futures import Future
from types import SimpleNamespace as NS

import numpy as np
import pytest

from gpuwm.io import checkpoint_staging
from gpuwm.io.child_history import ChildHistory


def _queue(buffer):
    history = ChildHistory()
    history._reserve = Future()
    history._reserve.set_result(buffer)
    return history


@pytest.mark.parametrize("seam", ("after_record", "before_submit"))
def test_stop_never_unpins_a_live_history_destination(monkeypatch, seam):
    events = []

    class DeviceArray:
        shape = (1,)
        dtype = np.dtype("f")
        size = 1
        nbytes = 4
        device = NS(id=0)
        flags = NS(c_contiguous=True)

        def get(self, *, out, stream, blocking):
            assert not blocking and np.shares_memory(out, buffer.data)
            events.append("copy")

    class Event:
        def record(self, stream):
            events.append("record")

        def synchronize(self):
            events.append("wait")

    def interrupt_after_record(self, key, value):
        if key == "_done" and value is not None:
            raise KeyboardInterrupt
        object.__setattr__(self, key, value)

    def interrupt_before_submit(*args):
        raise KeyboardInterrupt

    stream = NS(synchronize=lambda: events.append("wait"))
    cuda = NS(get_current_stream=lambda: stream, Event=Event, Device=lambda: NS(id=0))
    monkeypatch.setattr(checkpoint_staging, "_cupy", lambda: NS(cuda=cuda, ndarray=DeviceArray))
    monkeypatch.setenv("GPUWM_CHECKPOINT_PINNED", "1")
    buffer = NS(data=np.empty(256, dtype="u1"), pinned=True, size=256,
                close=lambda: events.append("unregister"))
    if seam == "after_record":
        monkeypatch.setattr(checkpoint_staging.StagedSnapshot, "__setattr__", interrupt_after_record)
    else:
        monkeypatch.setattr(ChildHistory, "_enqueue", interrupt_before_submit)
    with pytest.raises(KeyboardInterrupt), _queue(buffer) as history:
        history.submit({"A": DeviceArray()}, lambda rows: pytest.fail("unexpected write"), None)
    assert events[:2] == ["copy", "record"]
    assert events[-1] == "unregister"
    assert "wait" in events[2:-1]


def test_close_error_cannot_hide_a_stop_or_pass_silently():
    def refuse():
        raise RuntimeError("unregister failed")

    with pytest.raises(KeyboardInterrupt) as caught, _queue(NS(close=refuse)):
        raise KeyboardInterrupt
    assert any("unregister failed" in note for note in caught.value.__notes__)
    with pytest.raises(RuntimeError, match="unregister failed"), _queue(NS(close=refuse)):
        pass

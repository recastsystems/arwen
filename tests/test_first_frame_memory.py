"""A following child's first frame finds its host memory locked beside the steps."""
from types import SimpleNamespace
import sys

import pytest

from gpuwm.io import child_history
from gpuwm.io.child_buffer import HostBuffer
from gpuwm.io.child_history import ChildHistory, RESERVED_FRAME_BYTES

GIB = 1 << 30


@pytest.fixture
def reserve(monkeypatch):
    """``reserve(frame bytes, free host bytes)``: the sizes the writer's thread locked."""
    import threading
    cupy = SimpleNamespace(cuda=SimpleNamespace(
        runtime=SimpleNamespace(is_hip=False), Device=lambda: SimpleNamespace(id=0)))
    monkeypatch.setitem(sys.modules, "cupy", cupy)
    monkeypatch.setattr(child_history.sys, "platform", "linux")
    monkeypatch.setattr("gpuwm.io.checkpoint_staging.enabled", lambda: True)

    def run(size, free=64 * GIB):
        locked = []
        monkeypatch.setattr("gpuwm.io.history_layout.history_frame_bytes", lambda cfg, selection: size)
        monkeypatch.setattr("gpuwm.core.build_spill.available_host_bytes", lambda: free)
        monkeypatch.setattr(HostBuffer, "allocate", classmethod(
            lambda cls, size, device: locked.append((size, threading.current_thread().name))))
        with ChildHistory() as history:
            history.prepare_download(None, None)
            if history._reserve is not None:
                history._reserve.result()
        return locked
    return run


@pytest.mark.parametrize("size", (RESERVED_FRAME_BYTES, 408 << 20, 2 * GIB))
def test_the_first_frame_is_locked_off_the_stepping_thread(reserve, size):
    (locked, thread), = reserve(size)
    assert locked == size and thread.startswith("child-history")


def test_a_small_frame_and_a_full_host_take_the_pool_as_before(reserve):
    assert reserve(RESERVED_FRAME_BYTES - 1) == []
    assert reserve(408 << 20, free=GIB) == []

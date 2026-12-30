"""Page-locked copies take their own size, and a computer without room for them keeps its forecast."""
import gc
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.core import optional_pinned as pins
from gpuwm.io import checkpoint_staging as staging
from gpuwm.io import wrfout

MIB = 1 << 20


@pytest.fixture
def cp(monkeypatch):
    monkeypatch.setattr(pins, "_idle", {})
    asked = {"exact": [], "pool": [], "freed": 0}

    def exact(size):
        asked["exact"].append(size)
        return bytearray(size)

    def pool(size):
        asked["pool"].append(size)
        return bytearray(size)

    def free():
        asked["freed"] += 1
    return SimpleNamespace(asked=asked, get_default_pinned_memory_pool=lambda: SimpleNamespace(free_all_blocks=free),
                           cuda=SimpleNamespace(PinnedMemory=exact, PinnedMemoryPointer=lambda memory, offset: memory,
                                                alloc_pinned_memory=pool, runtime=SimpleNamespace()))


def test_a_block_is_locked_at_its_own_size_and_used_again(cp, monkeypatch):
    monkeypatch.setattr(pins, "room", lambda: 1 << 40)
    size = 5 * MIB + 7
    first = pins.lock_bytes(cp, size)
    view = first[256:512].view(np.float32).reshape(8, 8)
    del first
    gc.collect()
    assert pins.idle_bytes() == 0           # a view holds the block
    del view
    gc.collect()
    assert pins.idle_bytes() == size
    again = pins.lock_bytes(cp, size)
    assert cp.asked["exact"] == [size] and pins.idle_bytes() == 0 and again.nbytes == size
    pins.lock_bytes(cp, MIB - 1)
    assert cp.asked["pool"] == [MIB - 1]    # small ones stay with CuPy's pool


def test_a_system_that_names_no_memory_sets_no_bound(cp, monkeypatch):
    from gpuwm.core import build_spill

    def unknown():
        raise RuntimeError("no figure on this platform")
    monkeypatch.setattr(build_spill, "available_host_bytes", unknown)
    assert pins.room() > 1 << 60 and pins.lock_bytes(cp, 2 * MIB).nbytes == 2 * MIB


def test_a_block_put_back_while_the_list_is_held_does_not_wait_for_itself(cp, monkeypatch):
    import threading
    monkeypatch.setattr(pins, "room", lambda: 1 << 40)
    held = [pins.lock_bytes(cp, 2 * MIB)]

    def collected():
        with pins._lock:        # where a collection of garbage drops the last view
            held.clear()
    thread = threading.Thread(target=collected, daemon=True)
    thread.start()
    thread.join(10)
    assert not thread.is_alive() and pins.idle_bytes() == 2 * MIB


def test_nothing_is_locked_that_the_computer_has_no_room_for(cp, monkeypatch):
    left = [1 << 40]
    monkeypatch.setattr(pins, "room", lambda: left[0])
    del [pins.lock_bytes(cp, 2 * MIB)][:]
    gc.collect()
    left[0] = 3 * MIB
    with pytest.raises(MemoryError):
        pins.lock_bytes(cp, 4 * MIB)
    assert cp.asked["exact"] == [2 * MIB] and cp.asked["freed"] == 1 and pins.idle_bytes() == 0
    assert pins.try_pinned(cp, 4 * MIB, "no room") is None


class _DeviceArray:
    device = SimpleNamespace(id=0)

    def __init__(self, data):
        self.data = data
        self.shape, self.dtype, self.flags, self.size, self.nbytes = data.shape, data.dtype, data.flags, data.size, data.nbytes

    def get(self, out=None, stream=None, blocking=True):
        out[...] = self.data
        return out


@pytest.mark.skipif(staging.sys.platform != "linux", reason="the file is used where a system ends programs for memory")
@pytest.mark.parametrize("room", [1 << 40, 1024])
def test_a_checkpoint_without_room_goes_by_way_of_a_file(cp, monkeypatch, tmp_path, capsys, room):
    monkeypatch.setattr(pins, "room", lambda: room)
    cp.ndarray = _DeviceArray
    cp.cuda.Device = lambda: _DeviceArray.device
    cp.cuda.get_current_stream = lambda: SimpleNamespace(synchronize=lambda: None)
    cp.cuda.Event = lambda: SimpleNamespace(record=lambda stream: None, synchronize=lambda: None)
    monkeypatch.setattr(staging, "_cupy", lambda: cp)
    fields = {k: _DeviceArray(np.arange(n, dtype=t).reshape(-1, 5)) for k, n, t in
              (("u", 700, np.float32), ("mu", 35, np.float64), ("land", 10, np.int32))}
    stage = staging.StagedSnapshot()
    stage.folder = tmp_path / "run"
    host = stage.stage(fields, lambda a: a.data.copy())
    stage.wait()
    for key, array in fields.items():
        np.testing.assert_array_equal(host[key], array.data)
        assert host[key].dtype == array.dtype
    by_file = room == 1024
    assert ("by way of a file" in capsys.readouterr().err) == by_file
    assert stage.fallback_arrays == (3 if by_file else 0) and bool(cp.asked["pool"]) != by_file
    assert not (tmp_path / "run").exists() or not list((tmp_path / "run").iterdir())
    stage.release()


@pytest.mark.parametrize("pending, room, waits", [(1, MIB, True), (1, 1 << 40, False), (0, MIB, False)])
def test_a_frame_waits_for_the_one_before_it_where_both_do_not_fit(monkeypatch, capsys, pending, room, waits):
    monkeypatch.setattr(pins, "room", lambda: room)
    monkeypatch.setattr(pins, "_idle", {})
    kind = next(c for c in vars(wrfout).values() if isinstance(c, type) and "_room_for" in vars(c))
    limits = []
    kind._room_for(SimpleNamespace(_pending=pending, wait_unread=limits.append), 2 << 30)
    assert limits == ([0] if waits else [])
    assert ("waited" in capsys.readouterr().err) == waits

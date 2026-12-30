"""A tiled domain's history frame is copied out of the store between two steps and written while the next steps run."""
from __future__ import annotations

from contextlib import nullcontext
from datetime import datetime
import sys
import threading
from types import SimpleNamespace

import netCDF4
import numpy as np
import pytest

from gpuwm.core import streaming
from gpuwm.io import wrfout
from tilestream import hoststore, output

NZ, NY, NX = SHAPE = (3, 4, 5)
CFG = SimpleNamespace(nz=NZ, ny=NY, nx=NX, use_theta_m=1)


def _store():
    store = {key: np.full(SHAPE, value, "f") for key, value in (
        ("state/qv", .01), ("state/p", 80000), ("state/thp", -1), ("scratch/refl_10cm", 22))}
    store["scratch/stack"] = np.arange(4 * NY * NX, dtype="f").reshape(4, NY, NX)
    store["scratch/up_heli_max"] = np.full((NY, NX), 60, "f")
    return store


def _frame(store, extra=()):
    setup = SimpleNamespace(output_statics=lambda *args: {"PB": np.full(SHAPE, 90000, "f")},
                            thb=np.full(SHAPE, 300, "f"), pb=np.full(SHAPE, 90000, "f"), phb=np.zeros(NZ + 1, "f"))
    rows = {"T": None, "P": None, "PB": None, "QVAPOR": "state/qv", "UP_HELI_MAX": "scratch/up_heli_max",
            "RAINNC": "scratch/stack", **dict(extra)}
    flat = {"UP_HELI_MAX", "RAINNC", "LTG1_MAX", "LTG2_MAX", "LTG3_MAX"}
    plan = output.FramePlan(
        order=tuple(rows), origin=rows, row={"RAINNC": 2},
        source={name: output.SOURCE_CARRIER if key else output.SOURCE_SETUP if name == "PB" else output.SOURCE_DERIVED
                for name, key in rows.items()},
        shape={name: SHAPE[1:] if name in flat else SHAPE for name in rows}, dtype={name: np.dtype("f") for name in rows})
    return output.StoreFrame(plan, store, setup, CFG)


def _step(store):
    for value in store.values():
        value += 7


def _copies(fields):
    return {name: value.copy() for name, value in fields.items()}


def _same(got, expected):
    assert list(got) == list(expected)
    for name, value in expected.items():
        np.testing.assert_array_equal(got[name], value, err_msg=name)


class Room:
    """A writer that never falls behind, and its buffers."""

    def __init__(self, room=True):
        self.room, self.sizes, self.frame_buffers = room, [], self

    def take(self, size):
        self.sizes.append(size)
        return np.empty(size, "u1") if self.room else None


@pytest.mark.parametrize("snapshot", [False, True])
def test_the_rows_are_the_store_of_the_frame_not_of_a_later_step(snapshot):
    store = _store()
    if snapshot:
        store["scratch/wrf_history_t"] = np.full(SHAPE, -5, "f")
    frame = _frame(store)
    expected = _copies(frame.fields(temperature_snapshot=snapshot))
    held = output.OwnedStoreFrame(frame.twin(), temperature_snapshot=snapshot)
    refl = held.take(set(expected), Room(), store["scratch/refl_10cm"])
    assert held.owned
    _step(store)
    frame.fields()                      # a strip or a radar asks the domain's own frame while the writer is at work
    _same(held.materialize(), expected)
    assert (refl == 22).all()


def test_a_small_selection_copies_its_own_rows_alone():
    store = _store()
    held, room = output.OwnedStoreFrame(_frame(store)), Room()
    held.take({"UP_HELI_MAX", "RAINNC"}, room)
    assert room.sizes == [2 * 256]
    _step(store)
    got = held.materialize()
    assert list(got) == ["UP_HELI_MAX", "RAINNC"] and (got["UP_HELI_MAX"] == 60).all()
    np.testing.assert_array_equal(got["RAINNC"], np.arange(4 * NY * NX, dtype="f").reshape(4, NY, NX)[2])


def test_a_frame_already_made_is_copied_as_it_stands():
    store = _store()
    fields = _frame(store).fields()
    fields["T"] = store["state/thp"]    # any row may be the store's own page
    expected, fixed = _copies(fields), fields["PB"]
    held = output.OwnedStoreFrame(_frame(store), fields=fields)
    held._frame._statics["PB"] = fixed
    held.take(set(expected), Room())
    _step(store)
    fields["P"] += 1
    got = held.materialize()
    _same(got, expected)
    assert got["PB"] is fixed


def test_the_lightning_ratio_brings_the_two_rows_it_is_made_from(monkeypatch):
    from gpuwm.core import gsd_diagnostics
    store = _store()
    rows = {name: "scratch/" + name.lower() for name in ("LTG1_MAX", "LTG2_MAX", "LTG3_MAX")}
    store.update({key: np.full((NY, NX), 3, "f") for key in rows.values()})
    seen = []
    monkeypatch.setattr(gsd_diagnostics, "finalize_history_fields", lambda fields: seen.append(set(fields)))
    held = output.OwnedStoreFrame(_frame(store, rows))
    held.take({"LTG3_MAX"}, Room())
    held.materialize()
    assert seen == [set(rows)]


def test_without_room_the_rows_stay_the_stores_own_and_say_so():
    store = _store()
    held = output.OwnedStoreFrame(_frame(store))
    refl = held.take({"QVAPOR"}, Room(False), store["scratch/refl_10cm"])
    assert not held.owned and refl is store["scratch/refl_10cm"]
    assert held.materialize()["QVAPOR"] is store["state/qv"]


class Queue:
    """A writer with ``unread`` frames; waiting reads them."""

    def __init__(self):
        self.unread, self.waits = 0, []

    def wait_unread(self, limit):
        if self.unread > limit:
            self.waits.append(limit)
            self.unread = limit


def test_a_buffer_is_used_again_only_when_its_frame_is_in_the_file(monkeypatch):
    memory = {"total": 1 << 40, "available": 1 << 39, "free": 1 << 39}
    monkeypatch.setattr(hoststore, "host_memory", lambda: memory)
    queue = Queue()
    buffers = output.FrameBuffers(queue)
    first = buffers.take(1000)
    assert np.shares_memory(first, buffers.take(1000)) and not queue.waits      # the writer keeps up: one buffer
    queue.unread = 1
    second = buffers.take(900)
    assert not np.shares_memory(first, second)
    queue.unread = 2                                                             # both wait to be read
    third = buffers.take(1000)
    assert queue.waits == [1] and np.shares_memory(third, first) and not np.shares_memory(third, second)


class Computer:
    """System memory of which the frames' buffers take their part; ``others`` is what else holds some."""

    def __init__(self, monkeypatch, buffers, room):
        self.room, self.others = room, 0
        monkeypatch.setattr(hoststore, "host_memory", lambda: {
            "available": 1000 + self.room - self.others - buffers.nbytes, "total": 10**12})
        monkeypatch.setattr(hoststore, "host_reserve_bytes", lambda total=None: 1000)


def test_each_frame_is_priced_against_the_memory_free_at_that_moment(monkeypatch):
    queue = Queue()
    buffers = output.FrameBuffers(queue)
    computer = Computer(monkeypatch, buffers, 1500)
    first = buffers.take(1000)
    queue.unread = 1
    second = buffers.take(1000)                                 # room for one: it waits for the first one's buffer
    assert queue.waits == [0] and np.shares_memory(first, second) and buffers.nbytes == 1000
    computer.others = 501                                       # another program took what the reserve keeps free
    assert buffers.take(1000) is None and buffers.nbytes == 0
    computer.others = 0
    assert buffers.take(1000) is not None
    computer.room, queue.unread = 2000, 1
    assert buffers.take(1000) is not None and buffers.nbytes == 2000
    computer.others = 1000                                      # one of the two is given back, the frame keeps its own
    assert buffers.take(1000) is not None and buffers.nbytes == 1000


def test_a_store_short_of_memory_gets_the_frame_memory_back(monkeypatch):
    """A nest that starts later was planned with the memory the frames took meanwhile."""
    queue = Queue()
    buffers = output.FrameBuffers(queue)
    Computer(monkeypatch, buffers, 2000)
    assert buffers.take(1000) is not None
    queue.unread = 1
    hoststore.check_allocatable(900, max_total_fraction=1.0)
    with pytest.raises(hoststore.HostMemoryExhausted):
        hoststore.check_allocatable(2001, max_total_fraction=1.0)
    assert queue.unread == 1 and buffers.nbytes == 1000         # room enough, or too little with it: the frames keep it
    hoststore.check_allocatable(2000, max_total_fraction=1.0)
    assert queue.waits == [0] and buffers.nbytes == 0           # read first, then given back
    assert buffers.take(1000) is not None


def test_a_checkpoint_short_of_memory_takes_the_frame_memory(monkeypatch):
    """Its file takes three times as long as a frame's: the frame gives way, not the checkpoint."""
    from gpuwm.io import child_store_checkpoint as checkpoint
    from tilestream import restart_stream

    store = {"state/qv": np.arange(256, dtype="f")}             # 1024 bytes
    monkeypatch.setattr(restart_stream, "_checkpoint_carriers", lambda fields, extra: fields)
    monkeypatch.setattr(restart_stream, "_store_arrays", lambda store: store)
    monkeypatch.setattr(checkpoint, "_own_size", lambda stepper, fields: 1024)
    stepper = SimpleNamespace(_run=SimpleNamespace(drain=lambda: None), store=store)
    queue = Queue()
    buffers = output.FrameBuffers(queue)
    computer = Computer(monkeypatch, buffers, 1500)
    assert buffers.take(1000) is not None
    queue.unread = 1
    own = checkpoint.own_copy(stepper)
    assert np.array_equal(own["state/qv"], store["state/qv"]) and queue.waits == [0] and buffers.nbytes == 0
    computer.room = 1023
    assert checkpoint.own_copy(stepper) is None


def test_copies_for_files_stay_inside_a_declared_limit(monkeypatch):
    """The computer has room for both copies; the main memory the user lets the run have does not."""
    from gpuwm.ingest import boundary_stream

    queue = Queue()
    buffers = output.FrameBuffers(queue)
    computer = Computer(monkeypatch, buffers, 1 << 30)
    held = [5000]
    monkeypatch.setattr(boundary_stream, "process_memory_bytes", lambda: (held[0], held[0]))
    free = hoststore.spare_room()
    monkeypatch.setattr(hoststore, "_OWN_LIMIT", None)
    hoststore.limit_own_memory(6000)
    assert hoststore.spare_room() == 1000 < free
    assert buffers.take(1001) is None and buffers.take(1000) is not None
    held[0] = 6000
    assert hoststore.spare_room() == 0
    monkeypatch.setattr(boundary_stream, "process_memory_bytes", lambda: None)      # a system that does not say
    assert hoststore.spare_room() == hoststore.host_memory()["available"] - hoststore.host_reserve_bytes(
        hoststore.host_memory()["total"])
    hoststore.limit_own_memory(None)
    assert computer is not None


class _Card(SimpleNamespace):
    """The few calls a host frame makes of the card, answered at once."""

    def __init__(self):
        super().__init__(
            Device=lambda device=None: nullcontext(), Stream=lambda **kwargs: _Stream(),
            get_current_stream=lambda: _Stream(),
            Event=lambda: SimpleNamespace(record=lambda stream=None: None, synchronize=lambda: None, done=True))


class _Stream(nullcontext):
    def wait_event(self, event):
        pass

    def use(self):
        pass


def _domain(store, *, steps):
    """A tiled domain between two steps, with only what a frame asks of it."""
    domain = object.__new__(streaming.StreamedDomain)
    drained = []
    domain._run = SimpleNamespace(store=store, tiles=[SimpleNamespace(physics=None)], cfg=CFG, drain=lambda: drained.append(1))
    domain._frame, domain._frame_solar_split = _frame(store), None
    domain._state = domain._template = None
    domain.host_store, domain.steps, domain.scalars = True, steps, {}
    return domain, drained


def _writers(folder, writer, store):
    writers = object.__new__(wrfout.PerDomainWrfoutWriters)
    writers.start_time, writers.output_dir = datetime(2024, 5, 20, 12), folder
    writers._episode_by_grid_id, writers._published_paths = {1: 0}, set()
    writers._metadata_by_grid_id, writers._writers = {1: {}}, {1: writer}
    writers.attach_write_progress(None)
    return writers


@pytest.mark.parametrize("steps", [0, 60])
@pytest.mark.parametrize("room", [True, False])
def test_the_forecast_steps_on_while_the_file_is_written(tmp_path, monkeypatch, steps, room):
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(cuda=_Card()))
    monkeypatch.setattr(streaming.StreamedDomain, "_start_rows", lambda self, fields: fields)
    if not room:
        monkeypatch.setattr(output.FrameBuffers, "_priced", lambda self, slot, size: False)
    store = _store()
    domain, drained = _domain(store, steps=steps)
    writer = wrfout.AsyncDomainWrfoutWriter(nx=NX, ny=NY, nz=NZ, dx=1., dy=1., title="test", global_attrs={}, grid_id=1)
    writers = _writers(tmp_path, writer, store)
    node = SimpleNamespace(cfg=SimpleNamespace(grid_id=1, run=CFG), clock=SimpleNamespace(tick_den=1),
                           state=SimpleNamespace(_streamed_domain=domain))
    monkeypatch.setattr(writers, "submit_native_auxiliary", lambda *args, **kwargs: None)
    writing, go = threading.Event(), threading.Event()
    write = wrfout.WrfoutWriter.write_frame

    def slow(self, time, fields):
        writing.set()
        assert go.wait(60)
        return write(self, time, fields)

    monkeypatch.setattr(wrfout.WrfoutWriter, "write_frame", slow)
    try:
        expected = _copies(domain._frame.fields())
        stepping = threading.Thread(target=lambda: (
            writers.submit(node, steps * 15, refl_field=store["scratch/refl_10cm"]), _step(store)), daemon=True)
        stepping.start()
        assert writing.wait(20)
        stepping.join(20 if room else .5)
        assert stepping.is_alive() is not room, "the step waits for the file only where the copy has no room"
        assert drained
        go.set()
        stepping.join(60)
        writer.close()
    finally:
        go.set()
        writer.close()
    with netCDF4.Dataset(writer.paths[0]) as file:
        for name, value in {**expected, "REFL_10CM": np.full(SHAPE, 22, "f")}.items():
            np.testing.assert_array_equal(file[name][0], value, err_msg=name)


def test_the_switch_that_makes_a_child_wait_for_its_file_holds_for_every_tiled_domain(monkeypatch):
    domain, _drained = _domain(_store(), steps=60)
    assert domain.history_frame().deferred
    monkeypatch.setenv("GPUWM_ASYNC_HOST_HISTORY", "0")
    assert set(domain.history_frame()) == set(domain.history_fields())      # the store's own rows: the caller waits


def test_a_wrf_exact_run_copies_the_frame_it_has_made(monkeypatch):
    from gpuwm import wrf_exact
    store = _store()
    domain, _drained = _domain(store, steps=60)
    made = {"T": np.full(SHAPE, 4, "f")}
    monkeypatch.setattr(domain, "history_fields", lambda *, state=None: made, raising=False)
    monkeypatch.setattr(wrf_exact, "ENABLED", True)
    held = domain.history_frame()
    held.take({"T"}, Room())
    made["T"] += 1
    assert (held.materialize()["T"] == 4).all()

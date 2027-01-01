"""Queue capacity, publication boundaries and stop behaviour without CUDA."""
import errno
from threading import Event, Thread

import numpy as np
import pytest

from gpuwm.io import history_pacing, wrfout
from gpuwm.io.child_history import ChildHistory
from test_wrfout import _manual_async_writer, _queue_cpu_ticket


@pytest.fixture
def room(monkeypatch):
    from gpuwm.core import build_spill
    monkeypatch.setattr(build_spill, "available_host_bytes", lambda: 1 << 30)
    for key in (wrfout.HISTORY_COMPRESSION_ENV, wrfout.HISTORY_COMPRESSION_LEVEL_ENV,
                "GPUWM_HISTORY_QUEUE_BYTES"):
        monkeypatch.delenv(key, raising=False)


@pytest.mark.parametrize("name,value", [("GPUWM_FAST_DEFAULTS", "0"),
                                        ("GPUWM_WRF_EXACT", "1"),
                                        ("GPUWM_NUMERICS", "strict")])
def test_protected_runs_keep_the_old_queue(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with ChildHistory() as q:
        q.configure_output(None, None, resident=True)
        assert q._pace is None and q._price is None


def test_default_level_follows_only_this_queue(room, monkeypatch):
    def level():
        return wrfout._history_netcdf4_options()["deflate"]

    pace = history_pacing.HistoryPace()
    with pace:
        pace.observe(False)
        assert level() == 4
        pace.observe(True)
        assert level() == 1
        monkeypatch.setenv(wrfout.HISTORY_COMPRESSION_LEVEL_ENV, "7")
        assert level() == 7
    monkeypatch.delenv(wrfout.HISTORY_COMPRESSION_LEVEL_ENV)
    assert level() == 4


def test_a_level_left_empty_follows_a_late_history_like_an_unset_one(room, monkeypatch):
    monkeypatch.setenv(wrfout.HISTORY_COMPRESSION_LEVEL_ENV, " ")
    with history_pacing.HistoryPace() as pace:
        assert wrfout._history_netcdf4_options()["deflate"] == 4
        pace.observe(True)
        assert wrfout._history_netcdf4_options()["deflate"] == 1


def _pair(q, first, landed, writes):
    q._pace = history_pacing.HistoryPace()
    q._price = 1024
    q._more = lambda: False                 # two frames are all the memory holds
    q._enqueue(first, lambda: landed.append(0))
    q.before_frame(False)
    frame = np.arange(8, dtype="f")
    q.submit({"T": frame}, lambda d: writes.append(d["T"].copy()),
             lambda: landed.append(1))
    frame.fill(0)
    assert q._waiting is not None and not writes


def test_second_snapshot_owned_and_ordered_before_checkpoint(room):
    release = Event()
    writes, landed = [], []
    with ChildHistory() as q:
        try:
            _pair(q, release.wait, landed, writes)
            assert not landed
        finally:
            release.set()
        publish = q.after_history(lambda: writes.append("restart"))
        publish()
        q.wait()
    np.testing.assert_array_equal(writes[0], np.arange(8, dtype="f"))
    assert writes[1:] == ["restart"] and landed == [0, 1]


def test_disk_full_stops_at_next_file_and_discards_successor(room):
    release = Event()
    writes, landed = [], []

    def fail():
        release.wait()
        raise OSError(errno.ENOSPC, "disk full")

    with pytest.raises(OSError, match="disk full"), ChildHistory() as q:
        try:
            _pair(q, fail, landed, writes)
        finally:
            release.set()
        q.before_frame(False)
        pytest.fail("started another frame")
    assert not writes and not landed


def test_host_price_and_explicit_byte_budget(room, monkeypatch):
    from gpuwm.core import build_spill
    assert history_pacing.second_fits(32, 64)
    assert not history_pacing.second_fits(32, 63)
    monkeypatch.setattr(build_spill, "available_host_bytes", lambda: 128)
    assert not history_pacing.second_fits(32, 64)


def test_interrupted_handoff_cannot_publish_twice():
    seen = []
    publish = history_pacing.once(lambda: seen.append(1))
    publish()
    publish()
    assert seen == [1]


def test_main_counts_unfinished_identity_before_next_download(room, tmp_path, monkeypatch):
    hashing, release, waiting = Event(), Event(), Event()
    original = wrfout.WrfoutWriter.complete_output_identity

    def hold(tape, **options):
        hashing.set()
        release.wait()
        return original(tape, **options)

    monkeypatch.setattr(wrfout.WrfoutWriter, "complete_output_identity", hold)
    # Without the library's own thread the identity is the writer's work (test_history_second_stage has the other case).
    monkeypatch.setattr(wrfout.WrfoutWriter, "begin_output_identity", lambda _tape: False)
    writer = _manual_async_writer(Event())
    writer._pace = history_pacing.HistoryPace()
    checked = writer._check_admission_liveness

    def check():
        waiting.set()
        checked()

    try:
        _queue_cpu_ticket(writer, tmp_path / "one")
        assert hashing.wait(10)
        writer._before_history()
        _queue_cpu_ticket(writer, tmp_path / "two")
        assert writer.pending == 2
        monkeypatch.setattr(writer, "_check_admission_liveness", check)
        third = Thread(target=writer._before_history)
        third.start()
        try:
            assert waiting.wait(10)
            assert third.is_alive() and writer.pending == 2
        finally:
            release.set()
            third.join()
        assert writer._capacity_wait_s > 0
    finally:
        release.set()
        writer.close()
    assert writer.paths == [tmp_path / "one", tmp_path / "two"]


def test_stop_drains_main_queue_in_order(room, tmp_path, capsys, monkeypatch):
    abort, held, release = Event(), Event(), Event()
    writer = _manual_async_writer(abort)
    writer._pace = history_pacing.HistoryPace()
    group = object.__new__(wrfout.PerDomainWrfoutWriters)
    group._writers = {1: writer}
    group._abort_event = abort
    original = wrfout.WrfoutWriter.__init__

    def hold(tape, *args, **kw):
        held.set()
        release.wait()
        original(tape, *args, **kw)

    def close():
        release.set()
        writer.close()

    monkeypatch.setattr(wrfout.WrfoutWriter, "__init__", hold)
    monkeypatch.setattr(group, "close", close)
    paths = [tmp_path / "one", tmp_path / "two"]
    try:
        with pytest.raises(KeyboardInterrupt), group:
            _queue_cpu_ticket(writer, paths[0])
            assert held.wait(10)
            _queue_cpu_ticket(writer, paths[1])
            raise KeyboardInterrupt
    finally:
        release.set()
        writer.close()
    assert not abort.is_set() and writer.paths == paths
    assert len(writer._completed_records) == 2
    assert capsys.readouterr().err.count("uncompressed") == 2
    for path in paths:
        assert path.read_bytes()[:3] == b"CDF"


def test_stop_during_normal_final_drain_signals_every_domain(room, tmp_path, monkeypatch):
    abort, held, release = Event(), Event(), Event()
    writer = _manual_async_writer(abort)
    common = Event()
    writer._pace = history_pacing.HistoryPace(common)
    sibling = history_pacing.HistoryPace(common)
    original = wrfout.WrfoutWriter.__init__

    def hold(tape, *args, **kw):
        held.set()
        release.wait()
        original(tape, *args, **kw)

    def interrupt():
        raise KeyboardInterrupt

    monkeypatch.setattr(wrfout.WrfoutWriter, "__init__", hold)
    monkeypatch.setattr(writer, "drain", interrupt)
    path = tmp_path / "pending"
    try:
        _queue_cpu_ticket(writer, path)
        assert held.wait(10)
        waiter = Thread(target=lambda: (common.wait(10), release.set()))
        waiter.start()
        with pytest.raises(KeyboardInterrupt):
            writer.close()
        waiter.join()
        assert sibling.stopping and path.read_bytes()[:3] == b"CDF"
    finally:
        release.set()
        if not writer._closed:
            with pytest.raises(KeyboardInterrupt):
                writer.close()


def test_full_then_light_still_charges_the_full_frame(room, monkeypatch):
    with ChildHistory() as q:
        q._price = 4
        assert q._slot({"large": np.ones(2048, dtype="f")})     # nothing is held
        q._enqueue(lambda: None, lambda: None)
        monkeypatch.setenv("GPUWM_HISTORY_QUEUE_BYTES", "4096")
        assert not q._slot({"small": np.ones(2, dtype="f")})
        assert q._price >= 8192


def test_stop_after_pool_acceptance_preserves_download_and_announcement(room, monkeypatch):
    from gpuwm.io import checkpoint_staging

    class Source:
        nbytes = 4

        def get(self):
            return np.ones(1, dtype="f")

    monkeypatch.setattr(checkpoint_staging, "_cupy", lambda: None)
    seen = []
    with pytest.raises(KeyboardInterrupt), ChildHistory() as q:
        q._pace = history_pacing.HistoryPace()
        q._price = 4
        submit = q._pool.submit

        def accept_then_interrupt(job):
            submit(job)
            monkeypatch.setattr(q._pool, "submit", submit)
            raise KeyboardInterrupt

        monkeypatch.setattr(q._pool, "submit", accept_then_interrupt)
        q.submit({"T": Source()}, lambda fields: seen.append(float(fields["T"][0])),
                 lambda: seen.append("landed"))
    assert seen == [1.0, "landed"]


def test_waiting_resumed_frame_cannot_borrow_a_live_destination(room, monkeypatch):
    from concurrent.futures import Future
    from types import SimpleNamespace as NS
    from gpuwm.io import child_history, checkpoint_staging

    entered, release = Event(), Event()
    destinations, seen = [], []

    class Recording(checkpoint_staging.StagedSnapshot):
        def __init__(self, *, reserved=None):
            destinations.append(reserved)
            super().__init__(reserved=reserved)

    class Source:
        nbytes = 4

        def get(self):
            return np.ones(1, dtype="f")

    def hold(data):
        entered.set()
        assert release.wait(30)
        seen.append("one")

    monkeypatch.setattr(child_history, "StagedSnapshot", Recording)
    monkeypatch.setattr(checkpoint_staging, "_cupy", lambda: None)
    buffer = NS(close=lambda: seen.append("released"))
    with ChildHistory() as q:
        q._pace = history_pacing.HistoryPace()
        q._price = 1024
        q._reserve = Future()
        q._reserve.set_result(buffer)
        try:
            q.submit({"T": Source()}, hold, lambda: seen.append(1))
            assert entered.wait(10)
            q.before_frame(False)
            q.submit({"T": Source()}, lambda f: seen.append("two"), lambda: seen.append(2))
            assert destinations == [buffer, None]
            assert not seen
        finally:
            release.set()
    assert seen == ["one", 1, "two", 2, "released"]


def test_queued_tiled_frame_uses_independent_rows(room, monkeypatch):
    from concurrent.futures import Future
    from gpuwm.io import child_store_frame

    def freeze(stepper, cfg, refl, buffer, selection):
        return child_store_frame.copy_rows({"T": stepper}, buffer)["T"]

    monkeypatch.setattr(child_store_frame, "freeze_frame", freeze)
    held, release = Event(), Event()
    seen = []
    with ChildHistory() as q:
        q._pace = history_pacing.HistoryPace()
        q._store_overlap = True
        q._store_copy = Future()
        q._store_copy.set_result(np.empty(32, dtype="u1"))
        live = np.arange(4, dtype="f")
        first = q.freeze_store(live, None, None, None)

        def write():
            held.set()
            assert release.wait(30)
            seen.append(float(first[0]))

        try:
            q.submit_frozen(write, lambda: seen.append("first"))
            assert held.wait(10)
            q.before_frame(False)
            live.fill(2)
            second = q.freeze_store(live, None, None, None)
            assert not np.shares_memory(first, second)
            q.submit_frozen(lambda: seen.append(float(second[0])), lambda: seen.append("second"))
            live.fill(-1)
            assert q._waiting is not None and not seen
        finally:
            release.set()
    assert seen == [0., "first", 2., "second"]


def test_stop_reaches_the_file_a_checkpoint_is_waiting_for(room, tmp_path, monkeypatch):
    from gpuwm.prepared_single_domain_forecast import _CheckpointPublisher

    abort, held, landed = Event(), Event(), Event()
    writer = _manual_async_writer(abort)
    writer._pace = history_pacing.HistoryPace()
    group = object.__new__(wrfout.PerDomainWrfoutWriters)
    group._writers = {1: writer}
    group._abort_event = abort
    original = wrfout.WrfoutWriter.__init__

    def delayed(tape, *a, **kw):
        held.set()
        assert writer._pace.stop_event.wait(20)
        original(tape, *a, **kw)

    monkeypatch.setattr(wrfout.WrfoutWriter, "__init__", delayed)
    path = tmp_path / "frame"
    publisher = _CheckpointPublisher()
    with pytest.raises(KeyboardInterrupt), group, publisher.landed_on_failure():
        _queue_cpu_ticket(writer, path)
        assert held.wait(10)
        target = writer.durability_target()

        def checkpoint():
            writer.wait_landed(target)
            landed.set()

        publisher.submit(checkpoint)
        group.stop_history()
        raise KeyboardInterrupt
    publisher.wait()
    assert landed.is_set() and writer.paths == [path] and not abort.is_set()


def _held_writer(monkeypatch, abort=None):
    """A writer whose frames wait for ``release``, as on a disk that is busy."""
    release = Event()
    original = wrfout.WrfoutWriter.__init__

    def hold(tape, *args, **kw):
        release.wait()
        original(tape, *args, **kw)

    monkeypatch.setattr(wrfout.WrfoutWriter, "__init__", hold)
    writer = _manual_async_writer(Event() if abort is None else abort)
    writer._pace = history_pacing.HistoryPace()
    return writer, release


def test_more_than_two_frames_stand_in_memory_that_has_room(room, tmp_path, monkeypatch):
    from tilestream import hoststore
    monkeypatch.setattr(hoststore, "spare_room", lambda: 64 << 30)
    writer, release = _held_writer(monkeypatch)
    paths = [tmp_path / f"frame-{n}" for n in range(6)]
    try:
        for n, path in enumerate(paths):
            writer._before_history(64, path, from_card=True)        # waits for ever where two are the limit
            assert writer._beyond == (n > 1)
            _queue_cpu_ticket(writer, path)
        assert writer.pending == 6 and writer._capacity_wait_s == 0
        # What a checkpoint waits for now is every one of them.
        target = writer.durability_target()
        assert target - writer._landed_total == 6
        landed = Thread(target=writer.wait_landed, args=(target,))
        landed.start()
        landed.join(0.2)
        assert landed.is_alive()
        release.set()
        landed.join(60)
        assert not landed.is_alive() and all(path.exists() for path in paths)
    finally:
        release.set()
        writer.close()
    assert writer.paths == paths


@pytest.mark.parametrize("why", ["memory", "container", "tiles", "budget"])
def test_a_third_frame_waits_where_memory_has_no_room(room, tmp_path, monkeypatch, why):
    from tilestream import autoplan, hoststore
    monkeypatch.setattr(hoststore, "_host_memory_uncapped", lambda: dict.fromkeys(
        ("total", "available", "free"), (9 if why == "memory" else 256) << 30))
    monkeypatch.setattr(autoplan, "_cgroup_memory_limits",
                        lambda: [(16 << 30, 9 << 30)] if why == "container" else [])
    assert history_pacing.another_fits(128, 64, 1 << 30) == (why in ("tiles", "budget"))
    writer, release = _held_writer(monkeypatch)
    waiting = Event()
    checked = writer._check_admission_liveness
    try:
        for n in range(2):
            writer._before_history(64, tmp_path / str(n), from_card=True)
            _queue_cpu_ticket(writer, tmp_path / str(n))
        if why == "tiles":
            # Another domain of the run: the domains share the stop event.
            history_pacing.HistoryPace(writer._pace.stop_event).in_tiles()
        if why == "budget":
            monkeypatch.setenv("GPUWM_HISTORY_QUEUE_BYTES", "1")
        monkeypatch.setattr(writer, "_check_admission_liveness", lambda: (waiting.set(), checked()))
        third = Thread(target=writer._before_history, args=(64, tmp_path / "2"), kwargs={"from_card": True})
        third.start()
        assert waiting.wait(10)
        third.join(0.2)
        assert third.is_alive() and writer.pending == 2
        release.set()
        third.join(60)
        assert not third.is_alive() and not writer._beyond and writer._capacity_wait_s > 0
    finally:
        release.set()
        writer.close()


def test_a_full_disk_stops_the_run_at_the_next_frame_with_many_waiting(room, tmp_path, monkeypatch):
    from tilestream import hoststore
    monkeypatch.setattr(hoststore, "spare_room", lambda: 64 << 30)
    release = Event()

    def full(*_args, **_kw):
        release.wait()
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(wrfout.WrfoutWriter, "__init__", full)
    writer = _manual_async_writer(Event())
    writer._pace = history_pacing.HistoryPace()
    for n in range(4):
        writer._before_history(64, tmp_path / str(n), from_card=True)
        _queue_cpu_ticket(writer, tmp_path / str(n))
    release.set()
    writer._thread.join(1)
    for _ in range(200):
        if writer._failure is not None:
            break
        Event().wait(0.05)
    with pytest.raises(RuntimeError, match="No space left"):
        writer._before_history(64, tmp_path / "next", from_card=True)
    with pytest.raises(RuntimeError, match="No space left"):
        writer.close()
    assert not any((tmp_path / str(n)).exists() for n in range(4))


def test_a_store_short_of_memory_gets_the_frames_beyond_the_second(room, tmp_path, monkeypatch):
    from tilestream import hoststore
    monkeypatch.setattr(hoststore, "spare_room", lambda: 64 << 30)
    writer, release = _held_writer(monkeypatch)
    try:
        for n in range(4):
            writer._before_history(64, tmp_path / str(n), from_card=True)
            _queue_cpu_ticket(writer, tmp_path / str(n))
        assert writer.nbytes == writer._pending_bytes // 2 > 0
        asked = Thread(target=writer.release)
        asked.start()
        asked.join(0.2)
        assert asked.is_alive()
        release.set()
        asked.join(60)
        assert not asked.is_alive() and writer.unread <= 2 and writer.nbytes == 0
    finally:
        release.set()
        writer.close()


def test_the_log_says_once_in_a_run_that_the_steps_wait_for_the_disk(room, tmp_path, capsys):
    stop = Event()
    first, second = history_pacing.HistoryPace(stop), history_pacing.HistoryPace(stop)
    first.waited(6.0, tmp_path)
    assert capsys.readouterr().err == ""
    second.waited(5.0, tmp_path)
    said = capsys.readouterr().err
    assert "waited 11 s" in said and str(tmp_path) in said
    first.waited(50.0, tmp_path)
    assert capsys.readouterr().err == ""


def _busy_child(q, count, seen, release, first=None):
    """``count`` frames of a downscaled child while the disk is busy; each is written after ``release``."""
    q._pace = history_pacing.HistoryPace()
    q._price = 1024

    def write(data, n):
        release.wait(30)
        if n == 0 and first is not None:
            first()
        seen.append(float(data["T"][0]))

    for n in range(count):
        q.before_frame(False)
        frame = np.full(8, n, dtype="f")
        q.submit({"T": frame}, lambda data, n=n: write(data, n), lambda n=n: seen.append(("landed", n)))
        frame.fill(-1)                      # the model goes on


def test_frames_of_a_child_stand_in_memory_that_has_room(room, monkeypatch):
    from tilestream import hoststore
    monkeypatch.setattr(hoststore, "spare_room", lambda: 64 << 30)
    release, seen = Event(), []
    with ChildHistory() as q:
        try:
            _busy_child(q, 6, seen, release)
            assert q._held() == 6 and not seen
        finally:
            release.set()
    assert seen == [row for n in range(6) for row in (float(n), ("landed", n))]


def test_a_third_frame_of_a_child_waits_where_memory_has_no_room(room, tmp_path, monkeypatch, capsys):
    from tilestream import hoststore
    monkeypatch.setattr(hoststore, "spare_room", lambda: 0)
    release, seen = Event(), []
    with ChildHistory() as q:
        try:
            _busy_child(q, 2, seen, release)
            q._folder, q._pace.stop_event.waited_s = tmp_path, 10.0
            third = Thread(target=q.before_frame, args=(False,))
            third.start()
            third.join(0.2)
            assert third.is_alive() and q._held() == 2
        finally:
            release.set()
        third.join(10)
        assert not third.is_alive() and q._held() == 1
    assert seen[:2] == [0.0, ("landed", 0)]
    assert capsys.readouterr().err.count("the steps have waited") == 1


@pytest.mark.parametrize("beside", [False, True])
def test_a_checkpoint_of_a_child_comes_after_every_frame_before_it(room, tmp_path, monkeypatch, beside):
    """A run ended by the system goes on from it, and its history must have no hole."""
    from concurrent.futures import ThreadPoolExecutor
    from tilestream import hoststore
    monkeypatch.setattr(hoststore, "spare_room", lambda: 64 << 30)
    release, seen, final = Event(), [], tmp_path / "checkpoint.npz"
    with ThreadPoolExecutor(2) as pool, ChildHistory() as q:
        _busy_child(q, 4, seen, release)
        if beside:
            joined = pool.submit(q.staged_checkpoint(
                final, lambda private: lambda: private.write_bytes(b"state"), drained_later=True))
        else:
            pool.submit(lambda: (Event().wait(0.2), release.set()))
            joined = pool.submit(q.after_history(lambda: (seen.append("checkpoint"), final.write_bytes(b"state"))))
        assert not final.exists() or 3.0 in seen
        release.set()
        q.finish()
        joined.result(10)
        assert final.exists() and [row for row in seen if isinstance(row, float)] == [0.0, 1.0, 2.0, 3.0]
        assert beside or seen.index("checkpoint") > seen.index(3.0)


def test_a_full_disk_drops_every_frame_of_a_child_behind_the_one_that_failed(room, tmp_path, monkeypatch):
    from tilestream import hoststore
    monkeypatch.setattr(hoststore, "spare_room", lambda: 64 << 30)
    release, seen, final = Event(), [], tmp_path / "checkpoint.npz"

    def full():
        raise OSError(errno.ENOSPC, "disk full")

    with pytest.raises(OSError, match="disk full"), ChildHistory() as q:
        _busy_child(q, 5, seen, release, first=full)
        publish = q.staged_checkpoint(final, lambda private: lambda: private.write_bytes(b"state"), drained_later=True)
        release.set()
        try:
            while True:
                q.poll()                    # the next steps
        except OSError as error:
            q.finish_followed(error)
            with pytest.raises((OSError, RuntimeError)):
                publish()                   # told, never left waiting
            raise
    assert not seen and not final.exists() and not list(tmp_path.glob(".checkpoint*"))

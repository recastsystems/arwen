import gc
import weakref
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.io.child_store_checkpoint import prepare, reservation_size


def _stepper(store):
    return SimpleNamespace(
        store=store, host_store=True, _run=SimpleNamespace(drain=lambda: None),
        _ensemble_stochastic_binding=lambda: None, _restart_only_members=lambda: {},
        _nest_archive_state=lambda: SimpleNamespace(_scratch={}),
        scalars={"elapsed_seconds": 60.0}, restart_setup=lambda: None,
        template_state=None)


def test_restart_copies_after_drain_and_does_not_read_the_following_sweep(monkeypatch):
    from tilestream import restart_stream

    store = {"state/u": np.full((10, 8), 10, dtype="f"),
             "state/qv": np.full((10, 8), 20, dtype="f")}
    stepper = _stepper(store)
    stepper._run.drain = lambda: store["state/u"].fill(3)
    size = reservation_size(stepper)
    assert size == 1024
    buffer = np.empty(size, "u1")

    def publish(path, payload, cfg, **kw):
        assert kw["check_pinned"] is False
        elapsed = kw["scalars"]["elapsed_seconds"]
        return lambda: (elapsed, payload)

    monkeypatch.setattr(restart_stream, "prepare_streamed_restart", publish)
    later = prepare(stepper, "test", None, None, buffer)
    stepper.scalars["elapsed_seconds"] = 61.2
    for row in store.values():
        row.fill(-1)
    elapsed, payload = later()
    assert elapsed == 60
    assert np.all(payload["state/u"] == 3)
    assert np.all(payload["state/qv"] == 20)
    assert prepare(stepper, "test", None, None, buffer[:16]) is None


def test_extra_checkpoint_state_keeps_its_original_lifetime():
    stepper = _stepper({"state/u": np.ones(1000)})
    stepper._restart_only_members = lambda: {"ozone": np.ones(1)}
    assert reservation_size(stepper) == 0
    stepper._restart_only_members = lambda: {}
    stepper.ranked = True
    assert reservation_size(stepper) == 0


def test_distinct_feedback_state_keeps_the_streamed_restart_path():
    stepper = _stepper({"state/u": np.ones(1000)})
    stepper._state = SimpleNamespace(_setup_feedback_base={"u": np.ones(1000)})
    assert reservation_size(stepper) == 0


def test_an_independent_generation_fences_only_its_own_history(tmp_path):
    from concurrent.futures import Future, ThreadPoolExecutor
    from gpuwm.io.child_history import ChildHistory

    first, later = Future(), Future()
    final = tmp_path / "restart.npz"

    def prepare_owned(path):
        def write():
            path.write_bytes(b"owned")
        return queue.after_history(write), True

    with ChildHistory() as queue, ThreadPoolExecutor(1) as pool:
        queue._pending = first, lambda: None
        publish, deferred = queue.beside_checkpoint(final, prepare_owned)
        assert deferred
        job = pool.submit(publish)
        try:
            assert not final.exists()
            first.set_result(None)
            queue.wait()
            queue._pending = later, lambda: None
            assert job.result(timeout=5) == final
            assert final.read_bytes() == b"owned"
        finally:
            if not first.done():
                first.set_result(None)
            later.set_result(None)


def test_previous_retirement_may_have_already_polled_this_frame(tmp_path):
    from concurrent.futures import Future
    from gpuwm.io.child_history import ChildHistory

    ready = []
    frame = Future()
    frame.set_result(None)

    def prepare_file(path):
        return lambda: path.write_bytes(b"next"), False

    with ChildHistory() as queue:
        queue._pending = frame, lambda: ready.append(True)
        queue.poll()
        final = tmp_path / "checkpoint.npz"
        publish, deferred = queue.beside_checkpoint(final, prepare_file)
        assert not deferred
        assert publish() == final
        assert final.read_bytes() == b"next"
        assert ready == [True]


def test_a_tiled_run_steps_on_while_its_checkpoint_is_written(monkeypatch):
    from gpuwm.core.streaming import StreamedDomain
    from tilestream import hoststore, restart_stream

    store = {"state/u": np.full((10, 8), 3, dtype="f"), "state/qv": np.full((10, 8), 20, dtype="f")}
    ozone = np.ones(4)
    stepper = _stepper(store)
    stepper.ranked = False
    stepper._run.restart_only_members = lambda: {"driver/ozone": ozone}

    def publish(path, payload, cfg, **kw):
        assert kw["check_pinned"] is False or payload is store
        return lambda: {**payload, **kw["restart_only"]}

    monkeypatch.setattr(restart_stream, "prepare_streamed_restart", publish)
    later, deferrable = StreamedDomain.prepare_restart(stepper, "test", None)
    assert deferrable
    for row in (*store.values(), ozone):
        row.fill(-1)
    written = later()
    assert np.all(written["state/u"] == 3) and np.all(written["state/qv"] == 20) and np.all(written["driver/ozone"] == 1)
    # The copy is gone with the write, while the caller still holds the function.
    copy = weakref.ref(written["state/u"].base)
    del written
    gc.collect()
    assert copy() is None and later is not None
    # Without the room the store itself is written, before the next step.
    monkeypatch.setattr(hoststore, "host_memory", lambda: {"total": 1 << 34, "available": 1 << 20})
    later, deferrable = StreamedDomain.prepare_restart(stepper, "test", None)
    assert not deferrable and later()["state/u"] is store["state/u"]

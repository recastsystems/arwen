"""A stopped child cannot hand a folder to its successor and still write to it."""
from datetime import datetime
import json
import signal
import threading
from types import SimpleNamespace

import pytest

from gpuwm import offline_child_run as child
from gpuwm.offline_child import output_owner_path, reserve_output_root
from gpuwm.offline_child_resume import claim_stopped_child


@pytest.mark.parametrize("number", [signal.SIGINT, signal.SIGTERM])
@pytest.mark.parametrize("when", ["start", "stepping", "join"])
def test_owner_outlives_interrupted_checkpoint(tmp_path, monkeypatch, number, when):
    """Drive the real door, history fence, publisher, stop report and claim."""
    root = tmp_path / "child"
    events = []
    claimed, interrupted, reporting = (threading.Event() for _ in range(3))
    workers = []
    start, join = threading.Thread.start, threading.Thread.join
    record = child._record_stop

    def stop():
        assert claimed.wait(5)
        interrupted.set()
        signal.raise_signal(number)

    def starting(thread, *args, **kwargs):
        start(thread, *args, **kwargs)
        if thread.name == "gpuwm-checkpoint-writer":
            workers.append(thread)
            if when == "start":
                stop()

    def joining(thread, *args, **kwargs):
        if thread in workers and when == "join" and not interrupted.is_set():
            stop()  # _CheckpointPublisher has already cleared its handle.
        join(thread, *args, **kwargs)

    def report(*args, **kwargs):
        events.append("report")
        reporting.set()
        record(*args, **kwargs)

    def model(args, progress):
        progress.outdir = reserve_output_root(args.outdir)
        history = progress.history

        def frame():
            assert interrupted.wait(5)
            events.append("frame")

        def archive(temp):
            def write():
                # Allow a premature stop report to expose itself.
                reporting.wait(.15)
                temp.write_bytes(b"previous good step")
                events.append("checkpoint" if output_owner_path(root).exists()
                              else "checkpoint after owner release")
            return history.after_history(write), True

        def prepare(path):
            publish, deferred = history.beside_checkpoint(path, archive)

            def worker():
                claimed.set()
                return publish()
            return worker, deferred

        history.submit_frozen(frame, lambda: events.append("landed"))
        sets = progress.checkpoints = child.ChildCheckpoints(
            root, grid_id=2, keep=1, prepare=prepare)
        sets.start(datetime(2026, 1, 1))
        if when == "stepping":
            stop()
        sets.wait()
        pytest.fail("stop was swallowed")

    monkeypatch.setattr(child, "_run", model)
    monkeypatch.setattr(child, "_record_stop", report)
    monkeypatch.setattr(threading.Thread, "start", starting)
    monkeypatch.setattr(threading.Thread, "join", joining)
    # A shell running the tests in the background may ignore SIGINT.
    handler = signal.default_int_handler if number == signal.SIGINT else child._raise_stop
    previous = signal.signal(number, handler)
    try:
        with pytest.raises(KeyboardInterrupt if number == signal.SIGINT else child.ChildStopped):
            child.run(SimpleNamespace(outdir=root))
    finally:
        signal.signal(number, previous)
        interrupted.set()
        reporting.set()
        for worker in workers:
            join(worker, 5)
    assert [e for e in events if e != "landed"] == ["frame", "checkpoint", "report"]
    assert events.count("landed") == 1
    assert json.loads((root / "report.json").read_text())["result"] == "STOPPED"
    claim = claim_stopped_child(root)
    try:
        (path,) = root.glob("gpuwmrst_*.npz")
        assert path.read_bytes() == b"previous good step"
    finally:
        claim.release()


def test_writer_failure_cannot_replace_an_older_refusal(tmp_path, monkeypatch):
    refused = FloatingPointError("step 46 refused")

    def run(args, progress):
        progress.outdir = reserve_output_root(args.outdir)

        def write():
            raise OSError("failed previous set")

        sets = progress.checkpoints = child.ChildCheckpoints(
            args.outdir, grid_id=2, keep=1, prepare=lambda path: (write, True))
        sets.start(datetime(2026, 1, 1))
        raise refused

    monkeypatch.setattr(child, "_run", run)
    with pytest.raises(FloatingPointError) as caught:
        child.run(SimpleNamespace(outdir=tmp_path / "child"))
    assert caught.value is refused
    assert any("failed previous set" in note for note in getattr(refused, "__notes__", ()))


def test_start_interrupted_before_worker_claims_payload(tmp_path, monkeypatch):
    queued, events = [], []

    def write():
        events.append("published")
        return tmp_path / "old.npz"

    write.release = lambda: events.append("released")
    sets = child.ChildCheckpoints(tmp_path, grid_id=2, keep=1,
                                  prepare=lambda path: (write, True))

    def start(job, **kwargs):
        queued.append(job)
        raise KeyboardInterrupt

    monkeypatch.setattr(sets._publisher, "submit", start)
    with pytest.raises(KeyboardInterrupt):
        sets.start(datetime(2026, 1, 1))
    queued[0]()
    assert events == ["released"]

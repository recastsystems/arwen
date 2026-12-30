"""Stop at a child output boundary without losing a committed column."""

import argparse
from datetime import datetime
import json
import signal
from threading import Event

import pytest

from gpuwm import offline_child_run as child
from gpuwm.live_columns import LiveColumns


def test_interrupted_final_join_still_halts_writer(tmp_path, monkeypatch):
    config = tmp_path / "child.toml"
    config.write_text("# test\n")
    order = []

    class Pending:
        def stop(self):
            order.append("join")
            raise child.ChildStopped(signal.SIGTERM)

        def halt(self):
            order.append("halt")
            return dict(files=1, bytes=12, seconds=0.1, failed=[], out="columns")

    def forecast(args, progress):
        progress.start(outdir=tmp_path, child_config=config, ratio=3,
                       start_time=datetime(2023, 6, 21), parent={}, name="Finalizing")
        progress._columns = Pending()
        return {"result": "PASS", "outputs": []}

    monkeypatch.setattr(child, "_run", forecast)
    with pytest.raises(child.ChildStopped):
        child.run(argparse.Namespace())
    assert order == ["join", "halt"]
    events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert [e["event"] for e in events][-2:] == ["columns_written", "failed"]
    assert events[-2]["files"] == 1


def test_abandoned_worker_does_not_retry_or_warn_after_stop(tmp_path):
    entered, release = Event(), Event()
    calls, warnings = [], []

    def fail(*a, **kw):
        calls.append(1)
        entered.set()
        assert release.wait(5)
        raise OSError("write failed")

    q = LiveColumns(tmp_path, writer=fail, warn=lambda *a, **k: warnings.append(a))
    q.frame_committed(domain=2, valid_time=None, path=tmp_path / "frame", final=True)
    try:
        assert entered.wait(5)
        assert not q.halt(timeout=0)["stopped"]
    finally:
        release.set()
        q._thread.join(5)
    assert not q._thread.is_alive()
    assert calls == [1] and warnings == []


def test_stdout_notice_carries_its_own_newline(monkeypatch):
    pieces = []

    class Sink:
        def write(self, text):
            pieces.append(text)

        def flush(self):
            pass

    with monkeypatch.context() as m:
        m.setattr(child.sys, "stdout", Sink())
        child._log("child_output", path="frame")
    assert len(pieces) == 1 and pieces[0].endswith("\n")
    assert json.loads(pieces[0]) == {"event": "child_output", "path": "frame"}

"""A completed moving segment retains its published inputs while columns finish."""

from threading import Event
from types import SimpleNamespace

import pytest

from gpuwm import moving_window, offline_child_run as child, products_missing
from gpuwm.live_columns import LiveColumns


def _segment(tmp_path, monkeypatch, *, fail=False):
    entered, release = Event(), Event()
    events = []
    path = tmp_path / "wrfout_d02_2001-01-01_00_05_00"
    path.write_bytes(b"history")

    def writer(frame, out, **kwargs):
        entered.set()
        if not release.wait(10):
            raise AssertionError("join before handover")
        if fail:
            raise OSError("no space for columns")
        assert frame.read_bytes() == b"history"
        return [{"path": str(out / "last.wcol"), "bytes": 123}]

    def run(args, progress):
        progress.outdir = tmp_path
        progress.emit = lambda event, **fields: events.append(event)
        progress._columns = LiveColumns(tmp_path, writer=writer, minutes=60)
        progress.output_committed(domain=2, valid_time=None, path=str(path), bytes=7, final=True)
        assert entered.wait(5)
        return {"result": "PASS", "outputs": [str(path)]}

    monkeypatch.setattr(child, "_run", run)
    return release, events


@pytest.mark.parametrize("fail", [False, True])
def test_prior_receipt_finishes_before_next_frame(tmp_path, monkeypatch, fail):
    release, events = _segment(tmp_path, monkeypatch, fail=fail)
    with moving_window.window_scope(True):
        slot = moving_window._current.get()
        slot.one_ground = True
        slot.next = object()
        try:
            report = child._run_with_receipts(SimpleNamespace(moving_child=True))
            assert report["result"] == "PASS"
            assert "columns_written" not in events and "completed" not in events
        finally:
            release.set()
        moving_window.finish_columns()
        moving_window.finish_columns()
        assert events[-2:] == ["columns_written", "completed"]
        assert events.count("completed") == 1
        assert bool(products_missing.read(tmp_path)) == fail


def test_refused_next_segment_drains_the_previous_writer(tmp_path, monkeypatch):
    release, events = _segment(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="next refused"):
        with moving_window.window_scope(True):
            slot = moving_window._current.get()
            slot.one_ground = True
            slot.next = object()
            try:
                child._run_with_receipts(SimpleNamespace(moving_child=True))
            finally:
                release.set()
            raise ValueError("next refused")
    assert events[-2:] == ["columns_written", "completed"]


@pytest.mark.parametrize("whole,following", [(False, True), (True, False)])
def test_last_or_unrelated_segment_stays_synchronous(tmp_path, monkeypatch, whole, following):
    release, events = _segment(tmp_path, monkeypatch)
    with moving_window.window_scope(True):
        slot = moving_window._current.get()
        slot.one_ground = whole
        slot.next = object() if following else None
        release.set()
        child._run_with_receipts(SimpleNamespace(moving_child=True))
        assert events[-2:] == ["columns_written", "completed"]

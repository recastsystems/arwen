"""The final full snapshot can be queued before the solver starts its last checkpoint."""

from concurrent.futures import ThreadPoolExecutor
import errno
from threading import Event, get_ident

from gpuwm.live_columns import LiveColumns
from gpuwm.offline_child_run import _ChildProgress


def test_off_hour_writer_starts_at_publication_and_never_blocks_submit(tmp_path):
    entered, release = Event(), Event()
    worker = []
    events = []
    frame = tmp_path / "wrfout_d02_2011-05-24_21_46_00"

    def writer(path, out, **kwargs):
        worker.append((get_ident(), path))
        entered.set()
        assert release.wait(5)
        return [{"path": str(out / "last.wcol"), "bytes": 123}]

    progress = _ChildProgress()
    progress.emit = lambda event, **fields: events.append((event, fields))
    progress._columns = LiveColumns(tmp_path, writer=writer, minutes=60)
    try:
        progress.output_committed(domain=2, valid_time=None, path=str(frame), bytes=42, final=True)
        assert entered.wait(5)
        assert worker[0][0] != get_ident()
        assert events == [("output_committed", dict(domain=2, valid_time=None, path=str(frame), bytes=42))]
    finally:
        release.set()
        progress.stop_columns()
    assert [row[1] for row in worker] == [frame]
    assert events[-1][0] == "columns_written"
    assert progress.columns_summary["files"] == 1


def test_last_shallow_output_keeps_previous_full_history(tmp_path):
    written = []

    def writer(path, *a, **k):
        written.append(path)
        return [{"path": str(path), "bytes": 1}]

    full = tmp_path / "wrfout_d02_2011-05-24_21_46_00"
    quick = tmp_path / "wrfout_d02_2011-05-24_21_47_00"
    q = LiveColumns(tmp_path, frames=lambda d, t, p: p == full, writer=writer, minutes=60)
    assert not q.frame_committed(domain=2, valid_time=None, path=full)
    assert not q.frame_committed(domain=2, valid_time=None, path=quick, final=True)
    assert q.stop()["skipped_without_state"] == 1
    assert written == [full]


def test_disk_full_is_retried_and_reported_once(tmp_path):
    attempts = []
    def writer(path, *a, **k):
        attempts.append(path)
        raise OSError(errno.ENOSPC, "disk full")
    q = LiveColumns(tmp_path, writer=writer)
    path = tmp_path / "wrfout_d02_2011-05-24_21_46_00"
    assert q.frame_committed(domain=2, valid_time=None, path=path, final=True)
    summary = q.stop()
    assert attempts == [path, path]
    assert len(summary["failed"]) == 1
    assert "disk full" in summary["missing"] and summary["files"] == 0


def test_two_runs_and_halt_keep_their_published_columns(tmp_path):
    def run(n):
        out = tmp_path / str(n)
        out.mkdir()
        done = Event()
        def writer(path, folder, **kwargs):
            target = folder / "hour.wcol"
            target.write_bytes(path.read_bytes())
            done.set()
            return [{"path": str(target), "bytes": 1}]
        q = LiveColumns(out, writer=writer)
        frame = out / "wrfout_d02_2011-05-24_21_46_00"
        frame.write_bytes(bytes([n]))
        assert q.frame_committed(domain=2, valid_time=None, path=frame, final=True)
        assert done.wait(5)
        assert q.halt()["stopped"]
        return (out / "hour.wcol").read_bytes()

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(run, [1, 2])) == [bytes([1]), bytes([2])]

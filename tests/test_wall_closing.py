"""The pending frame count and final-frame scheduling share one queue."""


def test_last_frame_still_waiting_is_counted_once(tmp_path):
    from threading import Event
    from gpuwm.live_columns import LiveColumns

    started, finish = Event(), Event()
    written = []

    def write(path, out, threads):
        written.append(path)
        started.set()
        assert finish.wait(10)
        return []

    q = LiveColumns(tmp_path, writer=write, minutes=0, threads=1)
    first, last = tmp_path / "frame1", tmp_path / "frame2"
    try:
        assert q.frame_committed(domain=2, valid_time=None, path=first)
        assert started.wait(10)
        assert q.frame_committed(domain=2, valid_time=None, path=last, final=True)
        assert "of 2 output files" in q.closing_line()
    finally:
        finish.set()
        summary = q.stop(timeout=10)
    assert not summary["failed"]
    assert written == [first, last]
    assert q.closing_line() is None

from gpuwm import live_columns as columns


def test_last_frame_uses_idle_workers_and_honours_explicit_limits(tmp_path, monkeypatch):
    def submitted(**options):
        seen = []

        def render(frame, out, threads):
            seen.append(threads)
            return []

        q = columns.LiveColumns(tmp_path, writer=render, minutes=0, **options)
        for i in range(3):
            q.frame_committed(domain=2, valid_time=None, path=tmp_path / f"frame{i}", final=i == 2)
        q.stop()
        return seen

    monkeypatch.delenv("GPUWM_COLUMNS_THREADS", raising=False)
    monkeypatch.setattr(columns.os, "cpu_count", lambda: 12)
    monkeypatch.setattr(columns.os, "sched_getaffinity", lambda pid: set(range(12)), raising=False)
    assert submitted() == [3, 3, 8]
    monkeypatch.setattr(columns.os, "sched_getaffinity", lambda pid: set(range(5)))
    assert submitted() == [3, 3, 5]
    assert submitted(threads=2) == [2, 2, 2]
    monkeypatch.setenv("GPUWM_COLUMNS_THREADS", "1")
    assert submitted() == [1, 1, 1]


def test_final_default_respects_one_cpu_and_large_hosts(monkeypatch):
    for n, expected in ((1, 1), (64, 8)):
        monkeypatch.setattr(columns.os, "cpu_count", lambda: n)
        monkeypatch.setattr(columns.os, "sched_getaffinity", lambda pid: set(range(n)), raising=False)
        assert columns._last_threads() == expected

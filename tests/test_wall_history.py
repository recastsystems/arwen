"""The analysis is visible before the first solver poll, even on a slow first step."""

import errno
from threading import Event, get_ident

import numpy as np
import pytest

from gpuwm.io import child_history


def test_notify_after_close_before_poll(tmp_path, monkeypatch):
    ready, consumed, release = Event(), Event(), Event()
    path = tmp_path / "wrfout"
    notices, inventory = [], []
    main = get_ident()

    def close_file(path, stamp, options, fields, **kwargs):
        consumed.set()
        assert release.wait(5)
        path.write_bytes(fields["T"].tobytes())

    def notify():
        notices.append((get_ident(), path.read_bytes()))
        ready.set()

    monkeypatch.setattr(child_history, "write_file", close_file)
    write = child_history.HistoryFile(path, "", {}, published=notify)
    values = np.arange(8)
    with child_history.ChildHistory() as history:
        history.submit({"T": values}, write, lambda: inventory.append(get_ident()))
        assert consumed.wait(5)
        assert not notices
        release.set()
        assert ready.wait(5)
        assert not inventory
        history.wait()
        history.poll()
    assert len(notices) == 1
    assert notices[0][0] != main and notices[0][1] == values.tobytes()
    assert inventory == [main]


def test_full_disk_suppresses_notification_and_landing(tmp_path, monkeypatch):
    notices = []

    def fail(*args, **kwargs):
        raise OSError(errno.ENOSPC, "disk full")

    monkeypatch.setattr(child_history, "write_file", fail)
    with pytest.raises(OSError, match="disk full") as failure:
        with child_history.ChildHistory() as history:
            history.submit({"T": np.zeros(4)}, child_history.HistoryFile(
                tmp_path / "wrfout", "", {}, published=lambda: notices.append("published")),
                lambda: notices.append("landed"))
    assert failure.value.errno == errno.ENOSPC
    assert not notices

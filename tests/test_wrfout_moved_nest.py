"""A nest moves while its last frame is still being written: it waits for no file, and no file is mislabelled."""
from datetime import datetime
from threading import Event
from unittest import mock

import netCDF4
import numpy as np
import pytest

from gpuwm.io.wrfout import PerDomainWrfoutWriters, _AsyncFrame
from test_wrfout import _DoneEvent, _manual_async_writer


def queue_frame(writer, path, copies=()):
    """One frame through the writer's own ticket, with the attributes ``submit`` gives it."""
    fields = {"T": np.ones((1, 1, 1), np.float32)}
    ticket = _AsyncFrame(path=path, time_str="1974-04-03_12:00:00", fields=fields, event=_DoneEvent(),
                         device_refs=copies, pinned_refs=(), valid_time=datetime(1974, 4, 3, 12),
                         global_attrs=writer._frame_attrs(None, {}))
    writer._admit(ticket)
    return ticket


def test_new_attributes_wait_for_no_file_and_reach_no_queued_frame(tmp_path):
    writer, let_go = _manual_async_writer(Event()), Event()
    writer.global_attrs, writer.grid_id = {"I_PARENT_START": np.int32(17)}, 2
    writer.frame_sink = lambda **_: let_go.wait(20)
    try:
        queue_frame(writer, tmp_path / "before")
        writer.update_global_attrs({"I_PARENT_START": np.int32(20)})
        assert not (tmp_path / "before").exists()        # the swap came back while that frame was held
        queue_frame(writer, tmp_path / "after")
    finally:
        let_go.set()
        writer.close()
    for name, start in (("before", 17), ("after", 20)):
        with netCDF4.Dataset(tmp_path / name) as file:
            assert int(file.I_PARENT_START) == start, name


def test_a_frame_queued_behind_a_slow_file_lets_its_card_copies_go_at_the_move(tmp_path):
    writer, let_go, busy = _manual_async_writer(Event()), Event(), Event()
    writer.grid_id = 2
    writer.frame_sink = lambda **_: (busy.set(), let_go.wait(20))
    try:
        queue_frame(writer, tmp_path / "slow")
        assert busy.wait(20)                             # the writer has the first frame, the second stays queued
        queued = queue_frame(writer, tmp_path / "queued", copies=(object(),))
        assert queued.device_refs
        group = object.__new__(PerDomainWrfoutWriters)   # the frame is the parent's, and the nest is what moves
        group._writers, group._auxiliary = {1: writer}, mock.Mock()
        group.model = mock.Mock(node=mock.Mock(side_effect=StopIteration))
        with pytest.raises(StopIteration):               # everything after the copies is another test's
            group.refresh_domain(2, grid=None, static_fields={})
        assert not queued.device_refs and not (tmp_path / "queued").exists()
    finally:
        let_go.set()
        writer.close()

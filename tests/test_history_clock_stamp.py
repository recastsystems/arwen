"""Item 130: an adaptive run's history frame carries the steps really taken.

The writer used to derive ITIMESTEP as elapsed time over the file's DT, the
configured step: a 2026-07-29 run that took 2,740 steps (2,581 of them at
24 s) stamped ITIMESTEP = 5400 and DT = 12 on its last frame.
"""
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.io.wrfout import PerDomainWrfoutWriters, WrfoutWriter


class _Writer:
    def __init__(self):
        self.global_attrs = {"DT": np.float32(12.0),
                             "START_DATE": "2026-07-28_00:00:00"}
        self.calls = []

    def submit(self, path, valid_time, state, **kwargs):
        self.calls.append(kwargs)


def _writers(tmp_path, writer):
    shell = object.__new__(PerDomainWrfoutWriters)
    shell.start_time = datetime(2026, 7, 28)
    shell.output_dir = tmp_path
    shell._episode_by_grid_id = {1: 0}
    shell._published_paths = set()
    shell._frame_log = []
    shell._frame_submitted = None
    shell._metadata_by_grid_id = {1: {"XLAT": np.zeros((2, 2), np.float32)}}
    shell._writers = {1: writer}
    shell._archived_paths = []
    shell.write_progress = None
    return shell


def _node(adaptive, *, step_count, dt):
    run = SimpleNamespace(use_adaptive_time_step=adaptive, dt=12.0)
    return SimpleNamespace(
        state=SimpleNamespace(),
        cfg=SimpleNamespace(grid_id=1, run=run),
        clock=SimpleNamespace(tick_den=1, step_count=step_count,
                              dt_fp32=np.float32(dt)))


def test_an_adaptive_frame_carries_the_clocks_count_and_live_step(tmp_path):
    writer = _Writer()
    shell = _writers(tmp_path, writer)
    shell.submit(_node(True, step_count=2740, dt=24.0), 64800)
    (call,) = writer.calls
    assert int(call["extra_fields"]["ITIMESTEP"]) == 2740
    assert float(call["global_attrs"]["DT"]) == 24.0
    # The standing metadata is not edited in place for the next frame.
    assert "ITIMESTEP" not in shell._metadata_by_grid_id[1]


def test_a_fixed_clock_frame_is_submitted_as_before(tmp_path):
    writer = _Writer()
    shell = _writers(tmp_path, writer)
    shell.submit(_node(False, step_count=450, dt=12.0), 5400)
    (call,) = writer.calls
    assert call["extra_fields"] is shell._metadata_by_grid_id[1]
    assert call["global_attrs"] is None
    from gpuwm.io.wrfout import adaptive_clock_stamp
    assert adaptive_clock_stamp(_node(False, step_count=1, dt=12.0)) is None


def test_the_written_file_says_2740_steps_of_24_s(tmp_path):
    netCDF4 = pytest.importorskip("netCDF4")
    from gpuwm.io.wrfout import adaptive_clock_stamp
    itimestep, dt = adaptive_clock_stamp(_node(True, step_count=2740, dt=24.0))
    path = tmp_path / "wrfout_d01_2026-07-29_00_00_00"
    attrs = {"START_DATE": "2026-07-28_00:00:00", "DT": dt}
    with WrfoutWriter(path, nx=3, ny=3, nz=2, dx=3000.0, dy=3000.0,
                      title="t", global_attrs=attrs) as out:
        out.write_frame("2026-07-29_00:00:00",
                        {"ITIMESTEP": itimestep,
                         "T2": np.zeros((3, 3), np.float32)})
    with netCDF4.Dataset(path) as ds:
        assert int(ds.variables["ITIMESTEP"][0]) == 2740
        assert float(ds.DT) == 24.0
        assert float(ds.variables["XTIME"][0]) == 1440.0


def test_a_frame_between_two_seconds_is_named_by_the_second_it_falls_in(
        tmp_path):
    """60 s output at a 4.5 s step stopped at 121.5 s: the name was refused."""

    writer = _Writer()
    writer.submit = lambda path, valid_time, state, **kwargs: writer.calls.append(
        (path.name, valid_time, kwargs))
    writer.global_attrs["DT"] = np.float32(4.5)
    shell = _writers(tmp_path, writer)
    for step in (14, 27, 40):
        node = _node(False, step_count=step, dt=4.5)
        node.clock.tick_den = 2
        shell.submit(node, step * 9)
    assert [name[-8:] for name, _valid, _kwargs in writer.calls] == [
        "00_01_03", "00_02_01", "00_03_00"]
    _name, valid, kwargs = writer.calls[1]
    assert valid == datetime(2026, 7, 28, 0, 2, 1, 500000)
    assert kwargs["extra_fields"]["XTIME"] == np.float32(2.025)
    assert int(kwargs["extra_fields"]["ITIMESTEP"]) == 27
    # A second frame of one name is still refused, never replaced.
    with pytest.raises(RuntimeError, match="already published"):
        node = _node(False, step_count=27, dt=4.5)
        node.clock.tick_den = 2
        shell.submit(node, 27 * 9)


def test_a_late_nests_frame_between_seconds_counts_from_its_own_start(tmp_path):
    """XTIME is minutes since the file's START_DATE, on every frame alike."""

    from gpuwm.io.wrfout import between_seconds_stamp

    writer = _Writer()
    writer.global_attrs = {"DT": np.float32(1.3),
                           "START_DATE": "2026-07-28_00:00:39"}
    shell = _writers(tmp_path, writer)
    node = _node(False, step_count=47, dt=1.3)
    node.clock.tick_den = 10
    shell.submit(node, 390 + 47 * 13)  # 61.1 s after the nest's start
    stamp = writer.calls[0]["extra_fields"]
    assert stamp["XTIME"] == np.float32(61.1 / 60.0)
    assert int(stamp["ITIMESTEP"]) == 47
    assert between_seconds_stamp(datetime(2026, 7, 28), writer.global_attrs) == {}

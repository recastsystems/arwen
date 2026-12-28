"""A run that saves light surface files between full hours still has soundings at its full hours."""
from __future__ import annotations

import pytest

netCDF4 = pytest.importorskip("netCDF4")


def _frame(path, *, full):
    from gpuwm.live_columns import STATE_FIELDS
    names = STATE_FIELDS if full else ("T2", "U10", "V10", "PSFC", "XLAT", "XLONG")
    with netCDF4.Dataset(path, "w") as dataset:
        dataset.createDimension("Time", 1)
        for name in names:
            dataset.createVariable(name, "f4", ("Time",))[:] = 1.0


def test_light_frames_are_skipped_and_said_once(tmp_path, capsys):
    from gpuwm.soundings import inventory
    run = tmp_path / "run" / "wrfout"
    run.mkdir(parents=True)
    for stamp, full in (("12:00:00", True), ("12:15:00", False), ("12:30:00", False), ("13:00:00", True)):
        _frame(run / f"wrfout_d01_2026-05-26_{stamp}", full=full)
    rows = inventory(tmp_path / "run")
    assert [row["path"].rsplit("_", 1)[-1] for row in rows] == ["12:00:00", "13:00:00"]
    said = capsys.readouterr().err
    assert said.count("soundings: 2 of 4 history files") == 1
    assert "2026-05-26_12:00:00 to 2026-05-26_13:00:00" in said


def test_a_run_of_light_frames_only_says_why(tmp_path):
    from gpuwm.soundings import inventory
    run = tmp_path / "run"
    run.mkdir()
    _frame(run / "wrfout_d01_2026-05-26_12:15:00", full=False)
    with pytest.raises(ValueError, match="carries the 3-D state a sounding is drawn from"):
        inventory(run)


def test_full_frames_pass_unchanged(tmp_path, capsys):
    from gpuwm.soundings import inventory
    run = tmp_path / "run"
    run.mkdir()
    _frame(run / "wrfout_d01_2026-05-26_12:00:00", full=True)
    assert len(inventory(run)) == 1
    assert capsys.readouterr().err == ""


def test_the_light_frame_check_runs_beside_other_readers(tmp_path):
    """gpuwm-hex draws each map view's column store from its own thread.  With the C library two views were inside HDF5
    at once and the process died (SIGSEGV), so the check waited for every lock in the process.  It needs none now."""
    import threading
    from gpuwm.soundings import _carries_sounding_state

    path = tmp_path / "wrfout_d01_2026-05-26_12:00:00"
    _frame(path, full=True)
    seen = []
    readers = [threading.Thread(target=lambda: seen.extend(_carries_sounding_state(path) for _ in range(50)))
               for _ in range(8)]
    for reader in readers:
        reader.start()
    for reader in readers:
        reader.join(60)
    assert seen == [True] * 400


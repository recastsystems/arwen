"""The check of a history file before it is published, and the sweep of unfinished files.

- a complete frame passes every check (inventory, shapes, Times) and is kept;
- a frame the reader refuses as damaged, or one without its completion mark, is quarantined;
- a disk that does not answer, or a reader that cannot be loaded, says nothing about the frame: the error is raised and
  the frame is left where it is.

The Windows path cases are in test_wrfout_unicode_recovery.py.
"""

from __future__ import annotations

import numpy as np
import pytest

from gpuwm.io import nc_writer_bridge, ncdata, wrfout

if nc_writer_bridge.unavailable_reason() is not None:
    pytest.skip(nc_writer_bridge.unavailable_reason(), allow_module_level=True)

TIME = "2026-09-26_12:00:00"
FIELDS = {"T": np.arange(60, dtype=np.float32).reshape(3, 4, 5)}


def _frame(folder, *, complete=1):
    path = folder / "wrfout_d01_2026-09-26_12_00_00"
    with wrfout.WrfoutWriter(path, nx=5, ny=4, nz=3, dx=1000, dy=1000) as writer:
        writer.write_frame(TIME, FIELDS)
    if complete != 1:
        with ncdata.Dataset(path, "a") as data:
            data.GPUWM_WRITE_COMPLETE = np.int32(complete)
    return path


def test_a_complete_frame_passes_every_check_and_is_kept(tmp_path):
    path = _frame(tmp_path)
    with ncdata.Dataset(path) as data:
        inventory = tuple(data.variables)
        shapes = {name: var.shape for name, var in data.variables.items()}
    wrfout.validate_wrfout_file(path, inventory=inventory, shapes=shapes, times=[TIME])
    with pytest.raises(ValueError, match="inventory mismatch"):
        wrfout.validate_wrfout_file(path, inventory=["Times"], shapes=shapes, times=[TIME])
    with pytest.raises(ValueError, match="Times mismatch"):
        wrfout.validate_wrfout_file(path, inventory=inventory, shapes=shapes, times=["2026-09-26_18:00:00"])
    before = path.read_bytes()
    assert wrfout.quarantine_orphan_wrfouts(tmp_path) == ()
    assert path.read_bytes() == before


@pytest.mark.parametrize("damage", ["incomplete", "not a NetCDF file"])
def test_a_frame_the_reader_refuses_or_that_never_completed_is_quarantined(tmp_path, damage):
    path = _frame(tmp_path, complete=0 if damage == "incomplete" else 1)
    if damage != "incomplete":
        path.write_bytes(b"this is not a NetCDF file")
    moved = wrfout.quarantine_orphan_wrfouts(tmp_path)
    assert len(moved) == 1 and moved[0].is_file() and not path.exists()


@pytest.mark.parametrize("failure", ["disk", "library"])
def test_a_reader_that_fails_leaves_a_healthy_frame_where_it_is(tmp_path, monkeypatch, failure):
    path = _frame(tmp_path)
    before = path.read_bytes()
    if failure == "disk":
        error = ncdata.NcFileError("Input/output error")
        error.damaged = False
    else:
        error = RuntimeError("the Rust NetCDF library is missing")

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(ncdata, "Dataset", fail)
    with pytest.raises((ncdata.NcFileError, RuntimeError)):
        wrfout.quarantine_orphan_wrfouts(tmp_path)
    assert path.read_bytes() == before
    assert not (tmp_path / ".quarantine").exists()

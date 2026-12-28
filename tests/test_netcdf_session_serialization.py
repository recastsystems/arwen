"""NetCDF files are read and written by several threads at once, with no lock and no C library.

The C library behind netCDF4-python is not thread-safe: a two-domain run with a relocating child died with SIGSEGV or
SIGBUS in 3 of 8 runs when a table was read while a history writer reopened its frame, and 3.0.15 lost runs to the
member-column writer beside the ordinary one.  Every session therefore took one lock for the whole process.  The
Rust library (:mod:`gpuwm.io.ncdata`) keeps no state between files, so the lock is gone from every path but the old
writers a user can still name.
"""
from __future__ import annotations

import pathlib
import subprocess
import sys
import threading

import numpy as np
import pytest

import gpuwm
from gpuwm.io import nc_writer_bridge

if nc_writer_bridge.unavailable_reason() is not None:
    pytest.skip(nc_writer_bridge.unavailable_reason(), allow_module_level=True)

_RACE = r"""
import sys, threading
from pathlib import Path
import numpy as np
from gpuwm.io.wrfout import WrfoutWriter
from gpuwm.ensemble.wrfout_inventory import wrfout_valid_times

root, rounds, mode = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
failures = []
threading.excepthook = lambda args: failures.append(repr(args.exc_value))
frame = {"T": np.zeros((4, 32, 32), np.float32), "PSFC": np.ones((32, 32), np.float32)}

def tape(path):
    # The ordinary history writer: write one frame, publish it (which reopens it to check it).
    with WrfoutWriter(path, nx=32, ny=32, nz=4, dx=1000.0, dy=1000.0, global_attrs={},
                      field_schema=frame) as writer:
        writer.write_frame("2026-12-11_00:00:00", frame)

read = root / "read" / "wrfout_d01_2026-12-11_00_00_00"
tape(read)

def member_columns():
    for i in range(rounds):
        tape(root / "columns" / f"wrfout_d01_{i % 3}")

def history():
    for i in range(rounds):
        tape(root / "history" / f"wrfout_d01_{i % 3}")

def inventory():
    for _ in range(3 * rounds):
        assert wrfout_valid_times(read) == ("2026-12-11_00:00:00",)

threads = [threading.Thread(target=member_columns),
           threading.Thread(target=history if mode == "history" else inventory)]
for t in threads: t.start()
for t in threads: t.join()
if failures:
    sys.exit("a thread failed: " + "; ".join(failures))
assert "netCDF4" not in sys.modules
print("both threads finished")
"""


@pytest.mark.parametrize("mode", ["history", "inventory"])
def test_two_threads_write_and_read_history_side_by_side(tmp_path, mode):
    """The race that ended runs in the C library, now without a lock.  In a child, so that a crash is a failure."""
    child = subprocess.run([sys.executable, "-X", "faulthandler", "-c", _RACE, str(tmp_path), "200", mode],
                           capture_output=True, text=True, timeout=600,
                           cwd=pathlib.Path(gpuwm.__file__).resolve().parents[1])
    assert child.returncode == 0, (child.returncode, child.stderr[-3000:])
    assert "both threads finished" in child.stdout


def test_one_open_file_is_read_by_many_threads(tmp_path):
    from gpuwm.io.ncdata import Dataset

    path = tmp_path / "f.nc"
    data = np.random.default_rng(1).normal(size=(12, 20, 60, 70)).astype("f4")
    with Dataset(path, "w") as ds:
        for name, n in zip("tzyx", data.shape):
            ds.createDimension(name, n)
        ds.createVariable("v", "f4", tuple("tzyx"), zlib=True, complevel=1, chunksizes=(1, 20, 32, 32))[:] = data
    wrong = []
    with Dataset(path) as ds:
        def read(seed):
            rng = np.random.default_rng(seed)
            for _ in range(40):
                t, k = int(rng.integers(12)), int(rng.integers(20))
                if not np.array_equal(ds["v"][t, k], data[t, k]):
                    wrong.append((t, k))
        threads = [threading.Thread(target=read, args=(s,)) for s in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    assert not wrong


def test_the_old_writers_still_take_turns():
    from gpuwm.io.netcdf_serialization import NETCDF4_IO_LOCK, writer_session

    assert writer_session("python") is NETCDF4_IO_LOCK
    other_got_in = threading.Event()

    def other():
        with writer_session("python"):
            other_got_in.set()

    with writer_session("python"), writer_session("python"), writer_session("rust"):
        thread = threading.Thread(target=other, daemon=True)
        thread.start()
        assert not other_got_in.wait(0.3), "another thread entered while the lock was held twice"
    thread.join(timeout=5.0)
    assert other_got_in.is_set()

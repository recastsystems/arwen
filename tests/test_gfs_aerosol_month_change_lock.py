"""The gfs_v17 aerosol climatology moves to its next month beside an open history file (CPU, 3.0.18).

A forecast that passes the middle of a month reads two MERRA-2 files in its time loop, while the history writer's
thread may hold a file open.  With the C library, two threads inside HDF5 at once ended a run with SIGSEGV or SIGBUS and
no message, in two of three runs of this test; 3.0.18 made the read wait for the writer.  The Rust library keeps no
state between files: the forecast no longer waits.
"""
import threading

import numpy as np

from gpuwm.core import gfs_radiation_inputs as gri
from gpuwm.io import ncdata

LEV, LAT, LON = 72, 5, 8


def _month_file(path, month):
    with ncdata.Dataset(path, "w") as ds:
        for name, size in (("time", 1), ("lev", LEV), ("lat", LAT), ("lon", LON)):
            ds.createDimension(name, size)
        ds.createVariable("lat", "f8", ("lat",))[:] = np.linspace(-90.0, 90.0, LAT)
        ds.createVariable("lon", "f8", ("lon",))[:] = np.arange(LON) * 45.0
        ds.createVariable("DELP", "f4", ("time", "lev", "lat", "lon"))[:] = 100.0 * month
        for n, name in enumerate(gri.SPECNAME):
            ds.createVariable(name, "f4", ("time", "lev", "lat", "lon"))[:] = month * 1e-3 + n * 1e-5


def test_the_next_aerosol_month_is_read_beside_an_open_history_file(tmp_path, monkeypatch):
    for month in (5, 6, 7):
        _month_file(tmp_path / f"{month}.nc", month)
    # numpy stands in for the card's arrays: what is under test is the host read
    monkeypatch.setattr(gri, "cp", np, raising=False)
    inputs = gri.GfsRadiationInputs.__new__(gri.GfsRadiationInputs)
    inputs.lat, inputs.lon, inputs.ncol = np.zeros(3), np.zeros(3), 3
    inputs._months = inputs._idx = None
    inputs.k = {"merra2_setindx": lambda *a: None}
    monkeypatch.setattr(inputs, "_merra2_path", lambda month: str(tmp_path / f"{month}.nc"), raising=False)

    # one model hour across the middle of June: the bracketing months go from May and June to June and July
    before = gri.merra2_month_pair(2024, 6, 15, 23)[:2]
    after = gri.merra2_month_pair(2024, 6, 16, 1)[:2]
    if before == after:                                  # the mid-month time is a day of a non-leap year
        before, after = gri.merra2_month_pair(2024, 6, 1, 0)[:2], gri.merra2_month_pair(2024, 6, 30, 0)[:2]
    assert (before, after) == ((5, 6), (6, 7))
    inputs._load_months(*before)
    assert np.allclose(inputs.aerin[:, 0, 0, 0, 0], [5e-3, 6e-3])

    writing, release, failed = threading.Event(), threading.Event(), []

    def writer():
        try:
            with ncdata.Dataset(tmp_path / "wrfout_d01", "w") as ds:
                ds.createDimension("x", 64)
                field = ds.createVariable("T", "f4", ("x",))
                writing.set()
                while not release.wait(0.001):
                    field[:] = np.arange(64.0)
                    ds.sync()
        except Exception as error:                       # noqa: BLE001 - reported below
            failed.append(error)

    history = threading.Thread(target=writer)
    history.start()
    assert writing.wait(30)
    try:
        for _ in range(20):
            inputs._months = None
            inputs._load_months(*after)
        assert history.is_alive()
    finally:
        release.set()
        history.join(30)
    assert not failed, failed
    assert inputs._months == (after,)
    assert np.allclose(inputs.aerin[:, 0, 0, 0, 0], [6e-3, 7e-3])
    assert np.allclose(inputs.aer_pres[:, 0, 0, 0], [(LEV - 1) * 600.0, (LEV - 1) * 700.0], rtol=1e-5)
    with ncdata.Dataset(tmp_path / "wrfout_d01") as ds:
        assert ds["T"][:].tolist() == list(range(64))

"""gpuwm.io.ncdata: the NetCDF files gpuwm reads and writes without a C library.

netCDF4-python, ncdump and h5py are the outside witnesses, in this test only.  The heart of it are random programs:
the same definitions and assignments go through netCDF4-python and through ncdata, the two files are compared by
netCDF4-python, and each file is read back by both with random keys (:mod:`tests.ncdata_programs`).
"""
from __future__ import annotations

import http.server
import os
import shutil
import subprocess
import sys
import threading
from datetime import datetime

import numpy as np
import pytest

from gpuwm.io import nc_writer_bridge, ncdata

pytestmark = pytest.mark.skipif(nc_writer_bridge.resolve_ncwrite_bridge() is None,
                                reason="the NetCDF library is not built")
FORMATS = ("NETCDF4", "NETCDF4_CLASSIC", "NETCDF3_CLASSIC", "NETCDF3_64BIT_OFFSET", "NETCDF3_64BIT_DATA")


def _witness():
    return pytest.importorskip("netCDF4")


def _sample(lib, path, format="NETCDF4"):
    with lib.Dataset(path, "w", format=format) as ds:
        ds.TITLE = " OUTPUT FROM GPUWM"
        ds.DX = np.float32(3000.0)
        ds.WEST_EAST_GRID_DIMENSION = np.int32(41)
        ds.createDimension("Time", None)
        ds.createDimension("DateStrLen", 19)
        ds.createDimension("bottom_top", 7)
        ds.createDimension("south_north", 30)
        ds.createDimension("west_east", 40)
        times = ds.createVariable("Times", "S1", ("Time", "DateStrLen"))
        t = ds.createVariable("T", "f4", ("Time", "bottom_top", "south_north", "west_east"),
                              **(dict(zlib=True, complevel=2) if format.startswith("NETCDF4") else {}))
        t.units = "K"
        land = ds.createVariable("LU_INDEX", "i4", ("south_north", "west_east"), fill_value=-9)
        for n in range(3):
            times[n] = np.frombuffer(f"2026-12-27_{n:02d}:00:00".encode(), "S1")
            t[n] = np.arange(7 * 30 * 40, dtype="f4").reshape(7, 30, 40) + 1000 * n
        land[:] = np.arange(1200).reshape(30, 40)


@pytest.mark.parametrize("start", range(0, 100, 25))
def test_random_programs_give_the_file_netcdf4_gives(start, tmp_path):
    _witness()
    from tests import ncdata_programs

    assert ncdata_programs.differences(range(start, start + 25), tmp_path) == []


@pytest.mark.parametrize("format", FORMATS)
def test_a_wrf_like_file_reads_back(format, tmp_path):
    netCDF4 = _witness()
    from tests import ncdata_programs

    ours, theirs = tmp_path / "ours.nc", tmp_path / "theirs.nc"
    _sample(ncdata, ours, format)
    _sample(netCDF4, theirs, format)
    assert ncdata_programs.check(theirs, ours) == []
    for path in (ours, theirs):
        assert ncdata_programs.compare(path, keys=20)[0] == []
    if shutil.which("ncdump"):
        assert subprocess.run(["ncdump", str(ours)], capture_output=True).returncode == 0


@pytest.mark.parametrize("format", FORMATS)
def test_a_cut_off_file_is_refused(format, tmp_path):
    whole, cut = tmp_path / "whole.nc", tmp_path / "cut.nc"
    _sample(ncdata, whole, format)
    raw = whole.read_bytes()
    for n in (0, 3, 31, 200, len(raw) // 3, len(raw) // 2, len(raw) - 4000, len(raw) - 1):
        cut.write_bytes(raw[:n])
        with pytest.raises(OSError, match="."):
            ncdata.Dataset(cut)
    cut.write_bytes(b"GRIB" + raw[4:])
    with pytest.raises(OSError, match="NetCDF"):
        ncdata.Dataset(cut)
    with pytest.raises(FileNotFoundError):
        ncdata.Dataset(tmp_path / "absent.nc")


def test_a_bitten_chunk_is_refused_by_name(tmp_path):
    path = tmp_path / "f.nc"
    _sample(ncdata, path)
    raw = bytearray(path.read_bytes())
    at = raw.index(b"\x78\x5e") if b"\x78\x5e" in raw else raw.index(b"\x78")
    raw[at + 20:at + 60] = bytes(40)
    path.write_bytes(raw)
    with ncdata.Dataset(path) as ds, pytest.raises(OSError, match="T"):
        ds["T"][...]


def test_values_changed_in_place_leave_the_rest_alone(tmp_path):
    path = tmp_path / "f.nc"
    _sample(ncdata, path, "NETCDF3_64BIT_DATA")
    before, inode = path.read_bytes(), os.stat(path).st_ino
    with ncdata.Dataset(path, "r+") as ds:
        ds["LU_INDEX"][3, 4:6] = 77
    after = path.read_bytes()
    assert len(after) == len(before) and os.stat(path).st_ino == inode
    assert sum(a != b for a, b in zip(before, after)) <= 8
    with ncdata.Dataset(path) as ds:
        assert ds["LU_INDEX"][3, 3:7].tolist() == [123, 77, 77, 126]


def test_a_failed_change_leaves_the_file_as_it_was(tmp_path):
    path = tmp_path / "f.nc"
    _sample(ncdata, path)
    before = path.read_bytes()
    ds = ncdata.Dataset(path, "a")
    ds.setncattr("big", np.zeros(20000, "f8"))
    with pytest.raises(RuntimeError, match="big"):
        ds.close()
    assert path.read_bytes() == before and os.listdir(tmp_path) == ["f.nc"]


def test_read_into_and_read_many(tmp_path):
    path = tmp_path / "f.nc"
    _sample(ncdata, path)
    with ncdata.Dataset(path) as ds:
        out = np.full((2, 7, 30, 40), np.nan, "f4")
        ds["T"].read_into(out, slice(1, 3))
        assert np.array_equal(out, ds["T"][1:3])
        many = ds.read_many({"T": None, "LU_INDEX": np.empty((30, 40), "i4")})
        assert np.array_equal(many["T"], ds["T"][:]) and many["LU_INDEX"][2, 1] == 81
        with pytest.raises(ValueError, match="C-contiguous"):
            ds["T"].read_into(np.empty(3, "f8"))
        with pytest.raises(PermissionError):
            ds["T"][0] = 0


def test_a_file_never_closed_is_written_at_the_end(tmp_path):
    path = tmp_path / "f.nc"
    code = ("import sys, numpy as np\nfrom gpuwm.io import ncdata\n"
            "ds = ncdata.Dataset(sys.argv[1], 'w'); ds.createDimension('x', 3)\n"
            "ds.createVariable('v', 'f4', ('x',))[:] = np.arange(3)\n"
            "assert 'netCDF4' not in sys.modules\n")
    subprocess.run([sys.executable, "-c", code, str(path)], check=True)
    with ncdata.Dataset(path) as ds:
        assert ds["v"][:].tolist() == [0, 1, 2]


def test_hdf5_files_of_the_newer_layout(tmp_path):
    h5py = pytest.importorskip("h5py")
    rng = np.random.default_rng(3)
    path = tmp_path / "f.h5"
    data = rng.normal(size=(23, 31, 17)).astype("f4")
    with h5py.File(path, "w", libver="latest") as f:
        f["plain"] = data
        f.create_dataset("single", data=data, chunks=data.shape, compression="gzip")
        f.create_dataset("implicit_or_fixed", data=data, chunks=(5, 7, 4))
        f.create_dataset("fixed", data=data, chunks=(2, 7, 4), compression="gzip", shuffle=True, fletcher32=True)
        f.create_dataset("growing", data=data, chunks=(5, 7, 4), maxshape=(None, 31, 17), compression="lzf")
        f.create_dataset("growing_twice", data=data, chunks=(5, 7, 4), maxshape=(None, None, 17), shuffle=True)
        f["big"] = data.astype(">f8")
        for i in range(40):
            f["plain"].attrs[f"a{i:02d}"] = i
        f.create_group("deep/er")["x"] = np.arange(5, dtype="u2")
    with ncdata.Dataset(path) as ds:
        for name in ("plain", "single", "implicit_or_fixed", "fixed", "growing", "growing_twice", "big"):
            assert np.array_equal(ds[name][...], data), name
            assert np.array_equal(ds[name][3:20:4, ::-1, 5], data[3:20:4, ::-1, 5]), name
        assert ds["plain"].getncattr("a37") == 37 and len(ds["plain"].ncattrs()) == 40
        assert ds["deep/er/x"][:].tolist() == [0, 1, 2, 3, 4]


# ------------------------------------------------------- times and byte ranges

@pytest.mark.parametrize("units", [
    "hours since 1900-01-01 00:00:00", "seconds since 1970-01-01 00:00:00", "days since 1800-1-1",
    "minutes since 2015-12-31 15:00:00.5", "hours since 1970-01-01T00:00:00Z", "hours since 1970-01-01 00:00:00 +05:30"])
def test_dates_equal_cftime(units):
    cftime = pytest.importorskip("cftime")
    dates = [datetime(2015, 12, 31, 15), datetime(1979, 1, 1), datetime(2026, 12, 27, 3, 4, 5, 678901)]
    for calendar in ("standard", "gregorian", "proleptic_gregorian"):
        for one in dates:
            ours, theirs = ncdata.date2num(one, units, calendar), cftime.date2num(one, units, calendar)
            assert float(ours) == pytest.approx(float(theirs), rel=1e-15)
            assert np.asarray(ours).dtype.kind == np.asarray(theirs).dtype.kind
        numbers = np.array([0.0, 1.0, 123456.25, 1.0e6])
        ours = ncdata.num2date(numbers, units, calendar=calendar, only_use_cftime_datetimes=False)
        theirs = cftime.num2date(numbers, units, calendar=calendar, only_use_cftime_datetimes=False)
        assert list(ours) == [datetime(*t.timetuple()[:6], t.microsecond) for t in theirs]


class _Ranges(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    body, how = b"", "whole"

    def log_message(self, *args):
        pass

    def do_HEAD(self):
        self.send_response(200 if self.path == "/a.nc" else 404)
        self.send_header("Content-Length", str(len(self.body)))
        self.end_headers()

    def do_GET(self):
        first, last = (int(v) for v in self.headers["Range"].split("=")[1].split("-"))
        body = self.body[first:last + 1]
        if self.how == "ignores the range":
            self.send_response(200)
            self.send_header("Content-Length", str(len(self.body)))
            self.end_headers()
            self.wfile.write(self.body)
            return
        self.send_response(206)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Content-Range", f"bytes {first + (self.how == 'another range')}-{last}/{len(self.body)}")
        self.end_headers()
        self.wfile.write(body[:len(body) // 2] if self.how == "cut" else body)
        if self.how == "cut":
            self.close_connection = True


@pytest.mark.parametrize("how", ["whole", "ignores the range", "another range", "cut"])
def test_a_file_read_by_byte_ranges(tmp_path, how):
    path = tmp_path / "a.nc"
    values = np.arange(300_000, dtype=np.float32).reshape(3, 100, 1000)
    with ncdata.Dataset(path, "w") as nc:
        for name, size in zip("tyx", values.shape):
            nc.createDimension(name, size)
        nc.createVariable("v", "f4", ("t", "y", "x"), zlib=True)[:] = values
    handler = type("Handler", (_Ranges,), {"body": path.read_bytes(), "how": how})
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    address = f"http://127.0.0.1:{server.server_address[1]}/a.nc#mode=bytes"
    try:
        if how == "whole":
            with ncdata.Dataset(address) as nc:
                assert np.array_equal(nc["v"][:], values)
                assert np.array_equal(nc["v"][1, 5:9, ::7], values[1, 5:9, ::7])
            with pytest.raises(FileNotFoundError):
                ncdata.Dataset(address.replace("a.nc", "b.nc"))
            for other in (address.split("#")[0], address.replace("http:", "https:")):
                with pytest.raises(OSError, match="mode=bytes"):
                    ncdata.Dataset(other)
        else:
            with pytest.raises(OSError, match="read failed|cannot open"):
                with ncdata.Dataset(address) as nc:
                    nc["v"][:]
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("units", ["hours since 2024-05-21 00:00:00", "seconds since 1970-01-01T00:00:00Z",
                                   "days since 1900-01-01", "minutes since 2020-02-28 23:30:00.5 -06:00",
                                   "hours since 1-1-1 00:00:0.0", "days since 1850-01-01 12", "h since 1990-1-1 3:04"])
@pytest.mark.parametrize("values", [0, 13, 1.25, np.float32(0.1), np.array([0.0, 1 / 3, 17.7]), np.array([[1, 2], [3, 4]]),
                                    np.ma.masked_array([1.0, 2.0], mask=[True, False])])
def test_dates_are_cftimes_and_need_no_c(units, values):
    cftime = pytest.importorskip("cftime")
    for calendar in ("standard", "proleptic_gregorian"):
        want = cftime.num2date(values, units, calendar=calendar, only_use_cftime_datetimes=False)
        got = ncdata.num2date(values, units, calendar=calendar, only_use_cftime_datetimes=False)
        assert np.shape(got) == np.shape(want) and np.ma.isMaskedArray(got) == np.ma.isMaskedArray(want)
        for a, b in zip(np.ma.asarray(got).reshape(-1).tolist(), np.ma.asarray(want).reshape(-1).tolist()):
            assert (a is None and b is None) or (a == b and getattr(a, "tzinfo", None) is None), (a, b)


@pytest.mark.parametrize("shuffle,fletcher32", [(False, False), (True, False), (True, True)])
def test_zstd_chunks_are_read_and_damaged_ones_refused(tmp_path, shuffle, fletcher32):
    """Forecast centres write their NetCDF4 history with the zstd filter."""
    netCDF4 = pytest.importorskip("netCDF4")
    path, rng = tmp_path / "z.nc", np.random.default_rng(1)
    data = np.round(rng.normal(280, 9, (3, 70, 90)), 1).astype(np.float32)
    with netCDF4.Dataset(path, "w") as file:
        for name, size in zip("tyx", data.shape):
            file.createDimension(name, size)
        try:
            variable = file.createVariable("a", "f4", ("t", "y", "x"), compression="zstd", complevel=3, shuffle=shuffle,
                                           fletcher32=fletcher32, chunksizes=(1, 33, 40))
        except (RuntimeError, ValueError) as error:
            pytest.skip(f"this netCDF library has no zstd filter: {error}")
        variable[:] = data
    with ncdata.Dataset(path) as file, netCDF4.Dataset(path) as want:
        assert np.array_equal(file["a"][:], data) and np.array_equal(file["a"][1, 5:60:7, ::-1], data[1, 5:60:7, ::-1])
        assert file["a"].filters() == {key: value for key, value in want["a"].filters().items()}
    raw = bytearray(path.read_bytes())
    frames = [at for at in range(len(raw) - 4) if raw[at:at + 4] == b"\x28\xb5\x2f\xfd"]
    assert frames
    for at in frames[:4]:
        raw[at:at + 12] = bytes(12)
    path.write_bytes(raw)
    with ncdata.Dataset(path) as file, pytest.raises(ncdata.NcFileError, match="damaged"):
        file["a"][:]

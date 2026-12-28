"""The old netCDF4 writers, reachable by name only, and the lock they need.

Every NetCDF file is read and written by the project's Rust library (:mod:`gpuwm.io.ncdata`), which takes no lock:
threads read and write at the same time.  The netCDF4-python package is imported only where a user names an old writer
(``GPUWM_WRFOUT_WRITER=python``, ``GPUWM_WRFINPUT_WRITER=python``, ``GPUWM_OBS_GRID_WRITER=python``).

netCDF4-python releases the GIL around HDF5 calls and its HDF5 is not thread-safe, so two threads inside it at once is a
crash (a two-domain run died with SIGSEGV or SIGBUS in 3 of 8 runs).  A session of an old writer is therefore opened
under :data:`NETCDF4_IO_LOCK`, one thread at a time in the process.
"""
from __future__ import annotations

import contextlib
import threading

from gpuwm.io import ncdata as netCDF4  # noqa: F401 -- the name modules outside this package import from here

#: One thread at a time inside the netCDF4-python package.  Re-entrant: a thread that holds it for a whole writer
#: session reaches the writer's own close, which takes it again.
NETCDF4_IO_LOCK = threading.RLock()


class _DeferredNetCDF4:
    """The netCDF4-python package, imported when an old writer is used and not before.

    It has no free-threaded build: importing it switches a free-threaded interpreter's lock back on for the rest of
    the process.
    """

    __slots__ = ()

    def __getattr__(self, name: str):
        try:
            import netCDF4 as library
        except ImportError as error:
            raise ImportError(
                "the old Python writer was asked for by name and needs the netCDF4 package: pip install 'gpuwm[netcdf4]' "
                f"({error}).  The default writer needs nothing") from error

        return getattr(library, name)

    def __repr__(self) -> str:
        return "<netCDF4-python, imported on first use>"


#: The old writers' library (:class:`_DeferredNetCDF4`).
old_netCDF4 = _DeferredNetCDF4()


@contextlib.contextmanager
def netcdf4_session():
    """Kept for modules outside this package that wrap a read in it: the Rust library needs no session."""
    yield


def writer_session(engine: str):
    """What a history writer holds while it writes: the lock for the old ``python`` writer, nothing for ours."""
    return NETCDF4_IO_LOCK if engine == "python" else contextlib.nullcontext()

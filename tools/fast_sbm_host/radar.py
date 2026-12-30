"""Host build of the Fast SBM radar operator, for tests and tools only (radar_host.cpp)."""
from __future__ import annotations

import ctypes
import hashlib
import os
from functools import lru_cache
from pathlib import Path
import tempfile

import numpy as np

from gpuwm.prep_output import run_tool

from .host import BUILD_FLAGS, KERNEL_DIR, LIB_SUFFIX, REPO_ROOT, HostBuildUnavailable, _compiler

TABLES = REPO_ROOT / "gpuwm/data/fast_sbm/radar-tables.npz"
CLASSES = ("drops", "snow", "hail")


@lru_cache(maxsize=1)
def library():
    compiler = _compiler()
    if compiler is None:
        raise HostBuildUnavailable("no C++ compiler (g++, c++ or clang++) on PATH")
    source = Path(__file__).with_name("radar_host.cpp")
    text = source.read_bytes() + (KERNEL_DIR / "fast_sbm_radar.cuh").read_bytes() + " ".join(BUILD_FLAGS).encode()
    folder = Path(tempfile.mkdtemp(prefix="gpuwm-fsbm-radar-"))
    out = folder / f"libfsbm_radar_{hashlib.sha256(text).hexdigest()[:16]}{LIB_SUFFIX}"
    run_tool([compiler, *BUILD_FLAGS, f"-I{KERNEL_DIR}", "-o", str(out), str(source)])
    lib = ctypes.CDLL(str(out))
    lib.fsbr_host.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_longlong]
    lib.fsbr_host.restype = None
    if os.name != "nt":  # loaded; Windows keeps the file until the process ends
        out.unlink()
        folder.rmdir()
    return lib


def tables():
    """(particle masses, amplitudes of drops, snow and hail one temperature after the other)."""
    with np.load(TABLES) as data:
        return data["bin_mass"], np.concatenate([data[name] for name in CLASSES])


def rows(bins, rho, temperature, mass, amplitudes):
    """The 24 rows (drops, snow, hail and total, each zh, zv, zdr, ldr, kdp, crs) of cells ``bins[99, n]``."""
    bins, rho, temperature = (np.ascontiguousarray(a, dtype=np.float32) for a in (bins, rho, temperature))
    mass, amplitudes = (np.ascontiguousarray(a, dtype=np.float64) for a in (mass, amplitudes))
    n = rho.size
    if bins.shape != (99, n) or temperature.shape != (n,) or mass.shape != (33,) or amplitudes.shape != (153, 33, 8):
        raise ValueError("the radar operator takes bins[99, n], rho[n], temperature[n], mass[33] and amplitudes[153, 33, 8]")
    out = np.zeros((24, n), dtype=np.float32)
    library().fsbr_host(*(a.ctypes.data for a in (bins, rho, temperature, mass, amplitudes, out)), n)
    return out

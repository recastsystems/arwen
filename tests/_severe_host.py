"""severe_diagnostics.cu compiled as C++, and a state of plain columns, for its tests.

The kernels use nothing of CUDA but the thread index, so the same text compiles with g++; a loop
over the index stands in for each launch.
"""
from __future__ import annotations

import ctypes
from pathlib import Path
import re
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np

import gpuwm
from gpuwm.core import kernels, severe_diagnostics as severe

SOURCE = Path(gpuwm.__file__).with_name("core") / "kernels" / "severe_diagnostics.cu"
SHIM = """
#include <cmath>
#include <cstddef>
#include <algorithm>
using std::max;
#define __device__
#define __global__
#define __forceinline__ inline
#define __launch_bounds__(a, b)
#define __restrict__ __restrict
#define __logf logf
#define __expf expf
static inline float __fdiv_rn(float a, float b) { return a / b; }
static inline float __fmul_rn(float a, float b) { return a * b; }
static inline float __fadd_rn(float a, float b) { return a + b; }
static inline float __fsub_rn(float a, float b) { return a - b; }
#define G 9.81f
struct Index { int x, y; };
static thread_local Index blockIdx{0, 0}, blockDim{1, 1}, threadIdx{0, 0};
"""


def compiler():
    return shutil.which("g++") or shutil.which("c++")


def build(folder: Path):
    """The kernels with the call shape of a cupy kernel, by name, from the unit's own text."""
    text = SOURCE.read_text(encoding="utf-8")
    loops = {"severe_helicity_columns": "for (int x = 0; x < nx * ny; ++x) { blockIdx.x = x;",
             "severe_helicity_maxima": "for (int x = 0; x < nx * ny; ++x) { blockIdx.x = x;",
             "severe_sea_level_pressure": "for (int x = 0; x < nx * ny; ++x) { blockIdx.x = x;",
             "severe_diagnostics_step": "for (int y = 0; y < ny; ++y) for (int x = 0; x < nx; ++x) { blockIdx.x = x; blockIdx.y = y;"}
    found = {}
    unit = SHIM + "".join(SOURCE.with_name(name).read_text(encoding="utf-8").replace("#pragma once", "")
                          for name in ("common.cuh", *kernels._EXTRA_HEADERS["severe_diagnostics"])) + text
    for name, loop in loops.items():
        params = re.search(name + r"\((.*?)\n\) \{", text, re.S).group(1)
        params = [part.strip() for part in re.sub(r"//[^\n]*", "", params).split(",")]
        names = [re.search(r"(\w+)$", part).group(1) for part in params]
        unit += f'\nextern "C" void run_{name}({", ".join(params)}) {{ {loop} {name}({", ".join(names)}); }} }}\n'
        found[name] = params
    (folder / "severe.cpp").write_text(unit, encoding="utf-8")
    library = folder / "severe.so"
    subprocess.run([compiler(), "-O2", "-shared", "-fPIC", "-ffp-contract=off", "-o", str(library),
                    str(folder / "severe.cpp")], check=True)
    library = ctypes.CDLL(str(library))
    return {name: _launch(getattr(library, "run_" + name), params) for name, params in found.items()}


def _launch(function, params):

    def run(grid, block, args):
        assert len(args) == len(params)
        made = []
        for value, param in zip(args, params):
            if "*" in param:
                address = value.ctypes.data if isinstance(value, np.ndarray) else int(value)
                made.append(ctypes.c_void_p(address or None))
            else:
                made.append((ctypes.c_float if param.startswith("float") else ctypes.c_int)(value))
        function(*made)
    return run


def use(monkeypatch, run):
    """Let gpuwm.core.severe_diagnostics.update launch the C++ form on numpy arrays."""
    monkeypatch.setattr(kernels, "get_kernel", lambda module, name: run[name])
    monkeypatch.setattr(severe, "_ptr", lambda a: np.uint64(0 if a is None else a.ctypes.data))


def config(shape, **changes):
    nz, ny, nx = shape
    return SimpleNamespace(**{**dict(nz=nz, ny=ny, nx=nx, dx=1000.0, dy=1000.0, dt=6.0, enable_severe_diagnostics=True,
                                     bl_pbl_physics=1, mp_physics=18, severe_diagnostics_start_minutes=10.0), **changes})


def state(shape, *, top=15000.0, wind=(0.0, 0.0), w=0.0, theta=None, elapsed=3600.0, **fields):
    """Levels of equal depth over flat ground; each argument a number or a profile over the levels."""
    nz, ny, nx = shape
    full = lambda value, dims: np.ascontiguousarray(np.broadcast_to(
        np.asarray(value, "f4").reshape((-1, 1, 1)) if np.ndim(value) == 1 else np.asarray(value, "f4"), dims)).copy()
    faces = np.linspace(0.0, top, nz + 1)
    z = 0.5 * (faces[1:] + faces[:-1])
    theta = 300.0 + 4e-3 * z if theta is None else theta
    p = 1e5 * np.exp(-z / 8000.0)
    temperature = theta * (p / 1e5) ** 0.28571429
    planes = {}
    made = SimpleNamespace(
        u=full(wind[0], (nz, ny, nx + 1)), v=full(wind[1], (nz, ny + 1, nx)), w=full(w, (nz + 1, ny, nx)),
        php=np.zeros((nz + 1, ny, nx), "f4"), rw_t=np.full((nz + 1, ny, nx), np.nan, "f4"), phb=(faces * 9.81).astype("f4"), thp=np.zeros((nz, ny, nx), "f4"),
        thb=np.asarray(theta, "f4"), p=full(p, (nz, ny, nx)), alt=full(287.0 * temperature / p, (nz, ny, nx)),
        ht=np.zeros((ny, nx), "f4"), msfu=np.ones((ny, nx + 1), "f4"), msfv=np.ones((ny + 1, nx), "f4"),
        dn=np.full(nz, -1.0 / nz, "f4"), dnw=np.full(nz, -1.0 / nz, "f4"), fnm=np.full(nz, 0.5, "f4"),
        fnp=np.full(nz, 0.5, "f4"), cf1=2.0, cf2=-1.5, cf3=0.5, use_theta_m=0, elapsed_seconds=elapsed, z=z, temperature=temperature,
        existing_scratch=planes.get, _scratch=planes)
    made.scratch = lambda dims, slot: planes.setdefault(slot, np.zeros(dims, "f4"))
    surface = {name: np.full((ny, nx), fields.pop(name), "f4")
               for name in ("u10", "v10", "ust", "t2", "q2", "hfx", "qfx") if name in fields}
    if "qke" in fields:
        surface["qke"] = full(fields.pop("qke"), (nz, ny, nx))
    made.physics = SimpleNamespace(fields=surface)
    for name, value in fields.items():
        setattr(made, name, full(value, (nz, ny, nx)))
    return made

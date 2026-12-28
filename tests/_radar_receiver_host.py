"""The radar receiver's kernels compiled as C++, and a small radar scene, for its tests.

``radar_receiver.cu`` uses nothing of CUDA but the thread index, so the same text compiles with g++; a loop over the
index stands in for the launch.  ``FakeCupy`` gives :func:`gpuwm.radar_receiver.scan_site` numpy in place of the card.
"""
from __future__ import annotations

import ctypes
import json
from pathlib import Path
import re
import shutil
import subprocess
import types

import numpy as np

import gpuwm

SOURCE = Path(gpuwm.__file__).with_name("core") / "kernels" / "radar_receiver.cu"
KERNELS = ("intrinsic", "horizon", "sample", "propagate", "detect")

SHIM = """
#include <cmath>
#include <cstddef>
#define __device__
#define __global__
#define __forceinline__ inline
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
static inline float2 make_float2(float x, float y) { return {x, y}; }
static inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
static inline float __fdiv_rn(float a, float b) { return a / b; }
static inline int min(int a, int b) { return a < b ? a : b; }
struct Index { int x; };
static thread_local Index blockIdx{0}, blockDim{1}, threadIdx{0};
"""


def compiler():
    return shutil.which("g++") or shutil.which("c++")


def build(folder: Path):
    """``kernel(name)`` with the call shape of a cupy kernel, from the unit's own text."""
    text = SOURCE.read_text(encoding="utf-8")
    drivers, signatures = [], {}
    for name, params in re.findall(r'extern "C" __global__ void (\w+)\((.*?)\)\s*\{', text, re.S):
        params = re.sub(r"//[^\n]*", "", params)
        names = [re.search(r"(\w+)\s*$", p).group(1) for p in params.split(",")]
        drivers.append(f'extern "C" void run_{name}(long long items, {params}) {{\n'
                       f"  for (long long i = 0; i < items; ++i) {{ blockIdx.x = (int)i; {name}({', '.join(names)}); }}\n}}\n")
        signatures[name] = [p for p in params.split(",")]
    unit = folder / "radar_receiver.cpp"
    unit.write_text(SHIM + text + "\n".join(drivers), encoding="utf-8")
    library = folder / "radar_receiver.so"
    subprocess.run([compiler(), "-O2", "-shared", "-fPIC", "-ffp-contract=off", "-o", str(library), str(unit)], check=True)
    loaded = ctypes.CDLL(str(library))

    def kernel(name):
        function = getattr(loaded, "run_radar_receiver_" + name)
        params = signatures["radar_receiver_" + name]

        def run(grid, block, args):
            assert len(args) == len(params)
            made = []
            for value, param in zip(args, params):
                if "*" in param:
                    made.append(ctypes.c_void_p(value.ctypes.data if isinstance(value, np.ndarray) else None))
                    assert not isinstance(value, np.ndarray) or value.flags.c_contiguous
                elif "float" in param:
                    made.append(ctypes.c_float(float(value)))
                elif "unsigned" in param:
                    made.append(ctypes.c_uint(int(value)))
                else:
                    made.append(ctypes.c_int(int(value)))
            function(ctypes.c_longlong(grid[0] * block[0]), *made)
        return run
    return kernel


class FakeCupy(types.SimpleNamespace):
    def __init__(self, free=8 << 30):
        pool = types.SimpleNamespace(free_bytes=lambda: 0)
        super().__init__(
            **{name: getattr(np, name) for name in
               ("abs", "hypot", "degrees", "arctan2", "flatnonzero", "asarray", "empty", "float32")},
            asnumpy=np.asarray, get_default_memory_pool=lambda: pool,
            cuda=types.SimpleNamespace(Device=lambda: types.SimpleNamespace(mem_info=(free, 8 << 30)),
                                       get_current_stream=lambda: types.SimpleNamespace(synchronize=lambda: None)))


# Gauss-Hermite points and weights of a 0.925 degree two-way beam, as the native lays them out.
SIGMA = 0.925 / (4.0 * np.sqrt(np.log(2.0)))


def quadrature(sigma=SIGMA):
    out = []
    for count in (3, 5):
        x, w = np.polynomial.hermite.hermgauss(count)
        for at, weight in zip(x * np.sqrt(2.0) * sigma, w / np.sqrt(np.pi)):
            out += [float(at), float(weight)]
    return out


def cut(elevation, *, rays=360, gates=600, split=False, doppler=True, trip=547, sz2=False):
    return {"elevation_deg": elevation, "rays": rays, "gates": gates, "reflectivity_gates": gates,
            "velocity_gates": gates if doppler else 0, "trip_gates": trip, "sz2": sz2,
            "surveillance_prt_s": 1 / 446.0, "surveillance_pulses": 28.0, "doppler_prt_s": 1 / 1094.89,
            "doppler_pulses": 64.0, "reflectivity_from_doppler": False, "quadrature": quadrature()}


def scene(folder: Path, *, nx=101, ny=81, dx=3000.0, nz=30, dz=500.0, centre=(50.0, 40.0), species=None, wind=(0.0, 0.0),
          terrain=None, reflectivity=None, cuts=(), **plan):
    """A flat box ``dx`` apart with the radar at grid point ``centre``; ``species`` maps (kind, part) to [nz, ny, nx]."""
    folder.mkdir(parents=True, exist_ok=True)
    j, i = np.mgrid[0:ny, 0:nx].astype("f8")
    ground = np.zeros((ny, nx)) if terrain is None else terrain
    height = np.arange(nz)[:, None, None] * dz + ground
    shape = (nz, ny, nx)
    planes = {"east": (i - centre[0]) * dx, "north": (j - centre[1]) * dx, "cos_turn": np.ones((ny, nx)),
              "sin_turn": np.zeros((ny, nx)), "terrain": ground, "height": height,
              "temperature": np.full(shape, 290.0), "density": np.full(shape, 1.225),
              "u": np.full(shape, wind[0]), "v": np.full(shape, wind[1]), "w": np.zeros(shape)}
    if reflectivity is not None:
        planes["reflectivity"] = np.broadcast_to(reflectivity, shape)
    held = [[False] * 3 for _ in range(6)]
    for (kind, part), values in (species or {}).items():
        held[kind][part] = True
        planes[f"s{kind}_{part}"] = np.broadcast_to(values, shape)
    for name, values in planes.items():
        np.ascontiguousarray(values, dtype="<f4").tofile(folder / name)
    per = 1.0e5 / dx
    document = {"scene": str(folder), "site": str(folder), "output": str(folder / "moments"), "shape": list(shape),
                "species": held, "assumption_heavy": False, "model_reflectivity": reflectivity is not None,
                "fit": [centre[0], per, 0, 0, 0, 0, centre[1], 0, per, 0, 0, 0],
                "antenna_m": 30.0, "reach_m": 460000.0, "terrain_skip_m": 2 * dx, "first_gate_m": 2125.0, "gate_m": 250.0,
                "wavelength_m": 0.107068735, "noise_dbz_1km": -41.5, "snr_db": 2.0, "velocity_snr_db": 3.5,
                "overlay_db": 5.0, "turbulence_m_s": 1.0, "system_phase_deg": 60.0, "seed": 7,
                "cuts": list(cuts) or [cut(0.5)]}
    document.update(plan)
    (folder / "plan.json").write_text(json.dumps(document), encoding="utf-8")
    return document


def read(plan):
    """The moments file as one dict of code arrays per cut."""
    raw = Path(plan["output"]).read_bytes()
    at, out = 0, []
    for row in plan["cuts"]:
        codes = {}
        for names, gates in ((("ref", "zdr", "rho", "phi"), row["reflectivity_gates"]),
                             (("vel", "sw"), row["velocity_gates"])):
            for name in names if gates else ():
                kind = np.dtype("<u2" if name == "phi" else "u1")
                count = row["rays"] * gates
                codes[name] = np.frombuffer(raw, kind, count, at).reshape(row["rays"], gates)
                at += count * kind.itemsize
        out.append(codes)
    assert at == len(raw)
    return out

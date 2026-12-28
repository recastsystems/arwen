"""Device checks against all three ordinary passes, including the TKE seed."""
import numpy as np
import pytest


def _compare(shape, steep, hostile, spatial):
    import cupy as cp
    from gpuwm.core import dycore as dy, les_mixing as lm
    from test_les_scalar_stress_gpu import fixture

    args, kh, khv, fields = fixture(shape, steep, hostile, count=5)
    thp, tke, seed, km, kmv = fields
    nz, ny, nx = shape
    thb = cp.asarray(np.linspace(270., 328., nz, dtype=np.float32))
    if spatial:
        thb = cp.ascontiguousarray(thb[:, None, None] + fields[4])
    ref = [cp.zeros_like(thp), seed.copy()]
    out = [cp.full_like(thp, 123.), seed.copy()]
    block = (dy._TPB, 1, 1)
    grid = ((nx + block[0] - 1) // block[0], ny, nz)
    faces = ((nx + block[0]) // block[0], ny + 1, nz)
    tail = tuple(map(np.int32, (*shape, 1, 1, 1)))
    fx, fy = cp.empty_like(args[0]), cp.empty_like(args[1])
    flux = dy._wrf_smag_scalar_kernel("wrf_smag_flux_s", *shape)
    hd = dy._wrf_smag_scalar_kernel("wrf_smag_hd_s", *shape)
    vd = dy.get_kernel("smag2d", "wrf_smag_vd_s")

    def clear(a):
        a[:, (0, -1), :] = 0
        a[:, :, (0, -1)] = 0

    for row, field, h, v, energy in ((ref[0], thp, kh, khv, False),
                                      (ref[1], tke, km, kmv, True)):
        spec = (thb, np.int32(not energy), np.int32(spatial))
        tmp = cp.zeros_like(row) if energy else row
        flux(faces, block, (*args, field, h, *spec, fx, fy, *tail))
        hd(grid, block, (*args, fx, fy, tmp, *tail))
        clear(tmp)
        if energy:
            row += 2.0 * tmp
            tmp.fill(0)
        vd(grid, block, (*args, field, *spec, v, tmp, *tail))
        clear(tmp)
        if energy:
            row += 2.0 * tmp

    lm._thermal_launch(args, True, True, kh, khv, km, kmv, thp, thb, tke, *out)
    counts = [np.count_nonzero(a.view(cp.uint32).get() != b.view(cp.uint32).get())
              for a, b in zip(ref, out)]
    out[0].fill(9)
    lm._thermal_launch(args, True, False, kh, khv, km, kmv, thp, thb, thp, out[0], out[0])
    counts.append(np.count_nonzero(ref[0].view(cp.uint32).get() != out[0].view(cp.uint32).get()))
    print("thermal", shape, spatial, [int(n) for n in counts], flush=True)
    return sum(counts)


@pytest.mark.gpu
def test_les_thermal_stress():
    import os
    from pathlib import Path
    import subprocess
    import sys

    from gpuwm.core.preflight import read_compile_platform
    if read_compile_platform() != ("120", "13.4.92"):
        pytest.skip("the thermal operator is disabled on this compiler")
    env = dict(os.environ, GPUWM_NUMERICS="fast", GPUWM_WRF_EXACT="0",
               GPUWM_FAST_DEFAULTS="1", GPUWM_LES_THERMAL="1")
    subprocess.run([sys.executable, str(Path(__file__).resolve())], env=env, check=True)


if __name__ == "__main__":
    from test_les_scalar_stress_gpu import _GRIDS
    assert sum(_compare(*case, spatial) for case in _GRIDS for spatial in (False, True)) == 0

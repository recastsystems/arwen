"""Full staggered wind rows against clear, les_momentum and wrf_smag_vd_w."""
import numpy as np
import pytest

from les_tiny import fill_tiny
from test_les_head_gpu import _GRIDS_HEAD
from test_les_scalar_stress_gpu import fixture


def _inputs(shape, steep, kind, phb3d):
    import cupy as cp

    common, km, kmv, tensors = fixture(shape, steep, kind == "hostile")
    if not phb3d:
        common[4] = cp.ascontiguousarray(common[4][:, 0, 0])
    if kind == "tiny":
        for n, a in enumerate((*common[:3], common[6], *tensors)):
            fill_tiny(a, n)
    elif kind == "tiny_k":
        fill_tiny(km, 10)
        fill_tiny(kmv, 11)
    elif kind == "hostile":
        for n, a in enumerate(common[:3]):
            words = cp.asarray([0, 0x80000000, 1, 0x807fffff, 0x7fc01000 + n,
                                0x7f800000, 0xff800000], dtype=cp.uint32)
            a.view(cp.uint32)[1, 3, :7] = words
            a.view(cp.uint32)[-1, -2, -7:] = words[::-1]
    return common, km, kmv, tensors


def _compare(shape, steep, kind, phb3d):
    import cupy as cp
    from gpuwm.core import dycore, les_momentum, les_wind

    common, km, kmv, tensors = _inputs(shape, steep, kind, phb3d)
    pad = 32
    guard = np.uint32(0x5a12abcd)
    storage = [cp.empty(a.size + 2*pad, cp.uint32) for a in common[:3]]
    out = [s[pad:-pad].view(cp.float32).reshape(a.shape) for s, a in zip(storage, common[:3])]
    for s in storage:
        s.fill(guard)
    les_momentum._launch(common, phb3d, km, kmv, tensors, out)
    nz, ny, nx = shape
    tail = tuple(map(np.int32, (*shape, phb3d, 1, 1)))
    block = (dycore._TPB, 1, 1)
    grid = ((nx + block[0] - 1) // block[0], ny, nz + 1)
    dycore.get_kernel("smag2d", "wrf_smag_vd_w")(
        grid, block, (*common, kmv, out[2], *tail))
    expected = [s.get() for s in storage]
    for row in expected:
        assert (row[:pad] == guard).all() and (row[-pad:] == guard).all()
    for tile in les_wind._TILES:
        for s in storage:
            s.fill(guard)
        les_wind._launch(common, phb3d, km, kmv, tensors, out, *tile)
        counts = [np.count_nonzero(ref != s.get()) for ref, s in zip(expected, storage)]
        assert sum(counts) == 0, (shape, steep, kind, phb3d, tile, counts)


@pytest.mark.gpu
def test_les_wind_words():
    import os
    from pathlib import Path
    import subprocess
    import sys

    from gpuwm.core.preflight import read_compile_platform
    if read_compile_platform() != ("120", "13.4.92"):
        pytest.skip("the wind operator is disabled on this compiler")
    env = dict(os.environ, GPUWM_NUMERICS="fast", GPUWM_WRF_EXACT="0", GPUWM_FAST_DEFAULTS="1")
    subprocess.run([sys.executable, str(Path(__file__).resolve())], env=env, check=True)


if __name__ == "__main__":
    for dims, terrain, _ in _GRIDS_HEAD:
        for mode in ("regular", "tiny", "tiny_k", "hostile"):
            for spatial in (False, True):
                _compare(dims, terrain, mode, spatial)

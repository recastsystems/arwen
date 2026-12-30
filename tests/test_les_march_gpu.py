"""All 18 output rows against the thermal and brick launches."""
import numpy as np
import pytest

from les_tiny import fill_tiny
from test_les_scalar_stress_gpu import _GRIDS, fixture


def _inputs(shape, steep, kind, phb3d, thb3d):
    import cupy as cp

    args, kh, khv, fields = fixture(shape, steep, kind == "hostile", count=21)
    theta, tke, seed, km, kmv, *moisture = fields
    if not phb3d:
        args[4] = cp.ascontiguousarray(args[4][:, 0, 0])
    thb = cp.asarray(np.linspace(270., 328., shape[0], dtype=np.float32))
    if thb3d:
        thb = cp.ascontiguousarray(thb[:, None, None] + kmv)
    if kind == "tiny":
        for n, a in enumerate((theta, tke, seed, *moisture)):
            fill_tiny(a, n)
        thb.fill(300.)
    elif kind == "tiny_k":
        for n, a in enumerate((kh, khv, km, kmv)):
            fill_tiny(a, n)
    elif kind == "hostile":
        # Include noncanonical NaNs in the interior and on the seeded ring.
        for n, a in enumerate(fields):
            a.view(cp.uint32)[1, 2, 3] = np.uint32(0x7fc00100 + n)
        seed.view(cp.uint32)[:, 0, 0] = np.uint32(0xffc01234)
    return args, kh, khv, km, kmv, theta, thb, tke, seed, moisture


def _compare(shape, steep, kind, phb3d, thb3d):
    import cupy as cp
    from gpuwm.core import les_mixing as lm

    args, kh, khv, km, kmv, theta, thb, tke, seed, moisture = _inputs(
        shape, steep, kind, phb3d, thb3d)
    ref = cp.zeros((18, *shape), dtype=cp.float32)
    ref[1] = seed
    lm._thermal_launch(args, phb3d, True, kh, khv, km, kmv, theta, thb, tke, ref[0], ref[1])
    lm._launch(args, shape, phb3d, kh, khv, list(zip(moisture, ref[2:])), brick=True)
    expected = ref.view(cp.uint32).get()
    out = cp.empty_like(ref)
    for variant in lm._MARCH_VARIANTS:
        # NSSL carries 16 moisture rows, Thompson eight.
        count = 18 if 18 % variant[0] == 0 else 10
        pairs = list(zip(moisture[:count-2], out[2:count]))
        out.fill(123.)
        out[1] = seed
        lm.les_march(args, phb3d, kh, khv, km, kmv, theta, thb, tke,
                     out[0], out[1], pairs, *variant)
        got = out.view(cp.uint32).get()
        counts = np.count_nonzero(expected[:count] != got[:count], axis=(1, 2, 3))
        assert (got[count:] == np.float32(123.).view(np.uint32)).all()
        assert counts.sum() == 0, (shape, steep, kind, phb3d, thb3d, variant, counts.tolist())


@pytest.mark.gpu
def test_les_march_words():
    import os
    from pathlib import Path
    import subprocess
    import sys

    from gpuwm.core.preflight import read_compile_platform
    if read_compile_platform() != ("120", "13.4.92"):
        pytest.skip("the marching operator is disabled on this compiler")
    env = dict(os.environ, GPUWM_NUMERICS="fast", GPUWM_WRF_EXACT="0", GPUWM_FAST_DEFAULTS="1")
    subprocess.run([sys.executable, str(Path(__file__).resolve())], env=env, check=True)


if __name__ == "__main__":
    for dims, terrain, _ in [*_GRIDS, ((4, 7, 7), True, False), ((128, 19, 33), True, False)]:
        for mode in ("regular", "tiny", "tiny_k", "hostile"):
            for ph in (False, True):
                for th in (False, True):
                    _compare(dims, terrain, mode, ph, th)

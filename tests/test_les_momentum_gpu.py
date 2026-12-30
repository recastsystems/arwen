"""Compare the specified LES wind interior and the complete cleared ring."""

import numpy as np
import pytest


def _compare(shape, steep, hostile):
    import cupy as cp
    from gpuwm.core import dycore, les_momentum
    from test_les_scalar_stress_gpu import fixture

    common, km, kmv, deformation = fixture(shape, steep, hostile)
    wind = common[:3]
    if hostile:
        bad = cp.asarray([0, 0x80000000, 1, 0x807fffff, 0x7fc00000,
                          0x7f800000, 0xff800000], dtype=cp.uint32)
        for a in wind:
            a.view(cp.uint32)[1, 4, 3:10] = bad
    ref = [cp.zeros_like(f) for f in wind]
    out = [cp.full_like(f, 123) for f in wind]
    tail = tuple(map(np.int32, (*shape, 1, 1, 1)))

    def ordinary(name, target, *args):
        nk, nj, ni = target.shape
        block = (dycore._TPB, 1, 1)
        grid = ((ni + block[0] - 1) // block[0], nj, nk)
        dycore.get_kernel("smag2d", "wrf_smag_" + name)(
            grid, block, (*common, *args, target, *tail))

    d11, d22, d12 = deformation
    ordinary("hd_u", ref[0], km, d11, d12)
    ordinary("hd_v", ref[1], km, d22, d12)
    ordinary("hd_w", ref[2], kmv)
    ordinary("vd_u", ref[0], kmv)
    ordinary("vd_v", ref[1], kmv)
    les_momentum._launch(common, True, km, kmv, deformation, out)
    # The specified strip is zeroed after vertical mixing and the prescribed
    # wall flux is restored separately. W vertical mixing is common to both.
    counts = []
    for a, b in zip(ref, out):
        a[:, (0, -1), :] = 0
        a[:, :, (0, -1)] = 0
        av, bv = a.view(cp.uint32).get(), b.view(cp.uint32).get()
        n = np.count_nonzero(av != bv)
        if n:
            idx = tuple(np.argwhere(av != bv)[0])
            print("first mismatch", idx, hex(av[idx]), hex(bv[idx]), flush=True)
        counts.append(n)
    print("momentum", shape, counts, "different U/V/W words", flush=True)
    return sum(counts)


@pytest.mark.gpu
def test_les_momentum():
    import os
    from pathlib import Path
    import subprocess
    import sys

    from gpuwm.core.preflight import read_compile_platform
    if read_compile_platform() != ("120", "13.4.92"):
        pytest.skip("the new operator is disabled on this compiler")
    env = dict(os.environ, GPUWM_NUMERICS="fast", GPUWM_WRF_EXACT="0",
               GPUWM_FAST_DEFAULTS="1", GPUWM_LES_MOMENTUM="1")
    subprocess.run([sys.executable, str(Path(__file__).resolve())], env=env, check=True)


if __name__ == "__main__":
    from test_les_scalar_stress_gpu import _GRIDS
    assert sum(_compare(*case) for case in _GRIDS) == 0

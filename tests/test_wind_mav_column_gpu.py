"""The column stage of the MAV wind farm gives the same numbers every time; run inside a GPU lease.

The breakage this prevents: at the lowest level the power of a column was written over the words from which thread 0 was
still adding up the thrust and the TKE.  With rotors that reach the lowest layer a forecast then gave, now and then, other
numbers than the same forecast before it, whole or in tiles.
"""
import cupy as cp
import numpy as np
import pytest

from gpuwm.core.kernels import get_kernel


@pytest.mark.parametrize("turbines", (1, 2, 3, 5))
def test_the_lowest_level_gets_what_every_level_gets(turbines):
    """Every level is given the same rotors, so the lowest one must hold the words of the one above it, each time."""
    nc, nz, models = 2048, 4, 2
    arms, nt = 7 * models, nc * turbines
    rng = np.random.default_rng(3)
    rotor = cp.asarray(np.repeat(rng.normal(size=(arms, nt, 1, 3)).astype(np.float32), nz, axis=2))
    powers = cp.asarray(rng.uniform(1e4, 1e6, (2, arms, nt)).astype(np.float32))
    speed, weights = cp.ones((arms, nt), cp.float32), cp.full(arms, 1 / arms, cp.float32)
    columns, members = cp.arange(nc, dtype=cp.int32), cp.arange(nt, dtype=cp.int32)
    starts = cp.arange(nc + 1, dtype=cp.int32) * turbines
    kernel = get_kernel("wind_mav", "mav_accumulate")
    wrong = 0
    for pattern in (0x00, 0x7F, 0xC5, 0xFF) * 50:
        tke, increment = (cp.empty((nz, nc), cp.float32) for _ in range(2))
        power, turbine, hub = cp.empty(nc, cp.float32), cp.empty(nt, cp.float32), cp.empty((nt, 10), cp.float32)
        for unset in (tke, increment, power, turbine, hub):     # what the kernel hands back must not depend on it
            unset.view(cp.uint8).fill(pattern)
        du, dv, qke, adv = (cp.zeros((nz, nc), cp.float32) for _ in range(4))
        kernel((nc, nz), (128,), (columns, starts, members, rotor, powers, du, dv, qke, adv, tke, increment, power, turbine,
                                  speed, speed, weights, hub, np.int32(nc), np.int32(nz), np.int32(nt), np.int32(arms),
                                  np.int32(models), np.int32(1), np.float32(3)))
        wrong += sum(int((field[0] != field[1]).sum()) for field in (du, dv, qke, tke, increment))
        assert bool(cp.isfinite(power).all()) and bool(cp.isfinite(turbine).all())
    assert wrong == 0

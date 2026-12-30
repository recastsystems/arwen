"""The snow-ratio check gives the same word whichever compiler built it.

THE BREAKAGE THIS PREVENTS
--------------------------
The lower bound read ``sr < 0``. NVRTC 12.9.86 took a negative subnormal
ratio for zero there and let it pass; 13.4.92 compared it as it stands and
set the bit that ends the forecast. The bound is now minus the smallest
normal number, so a subnormal is zero in the text itself.
"""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

pytestmark = pytest.mark.gpu

BELOW, ABOVE, NOT_FINITE = 1 << 16, 1 << 17, 1 << 2


def _word(value) -> int:
    from gpuwm.core.microphysics import validate_surface_diagnostics

    fields = [cp.full(512, 0.5, cp.float32) for _ in range(9)]
    fields[2][77] = np.float32(value)
    status = cp.zeros(1, cp.uint32)
    return validate_surface_diagnostics(tuple(fields), 0x1FF, np.float32(1.0), status)


@pytest.mark.parametrize("value", [-1.4e-45, -1e-40, -1.1754942e-38, -0.0, 0.0, 1e-45, 1.0])
def test_a_subnormal_ratio_counts_as_zero(value):
    assert _word(value) == 0


@pytest.mark.parametrize("value, word", [
    (-1.17549435e-38, BELOW), (-1.2e-38, BELOW), (-1e-7, BELOW), (-1.0, BELOW),
    (1.0000001, ABOVE), (float("nan"), NOT_FINITE), (float("inf"), NOT_FINITE | ABOVE),
    (float("-inf"), NOT_FINITE | BELOW)])
def test_a_ratio_out_of_range_is_still_refused(value, word):
    assert _word(value) == word

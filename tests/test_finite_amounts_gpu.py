"""A single reduction must refuse either invalid sign or invalid magnitude."""
import numpy as np
import pytest

from conftest import requires_gpu


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_device_amounts_match_separate_checks(dtype):
    import cupy as cp
    from gpuwm.ingest.real import _finite_amounts

    array = cp.ones((3, 17, 31), dtype=dtype)
    assert _finite_amounts(array[:0], cp)
    for x in (-0.0, np.finfo(dtype).max, -0.5, np.inf, -np.inf, np.nan):
        array[2, 16, 30] = x
        view = array[:, ::-1, ::2]
        before = bool(cp.isfinite(view).all()) and not bool((view < 0).any())
        assert _finite_amounts(view, cp) == before

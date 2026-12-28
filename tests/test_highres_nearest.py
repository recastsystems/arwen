"""High-resolution soil and climatology donor indices, including equidistant seeds."""

import numpy as np
import pytest

from gpuwm.static.highres import _nearest_donors


def _check(mask):
    y, x = _nearest_donors(mask)
    # Independent definition: the first row-major seed at minimum L1 distance.
    seeds = np.argwhere(mask)
    jj, ii = np.indices(mask.shape)
    distances = (abs(jj[:, :, None] - seeds[:, 0])
                 + abs(ii[:, :, None] - seeds[:, 1]))
    expected = seeds[np.argmin(distances, axis=2)]
    assert y.dtype == x.dtype == np.int32
    np.testing.assert_array_equal(y, expected[:, :, 0])
    np.testing.assert_array_equal(x, expected[:, :, 1])


def test_all_nonempty_three_by_three_masks():
    for bits in range(1, 512):
        _check(((bits >> np.arange(9)) & 1).reshape(3, 3).astype(bool))


@pytest.mark.parametrize("shape", [(1, 29), (31, 1), (16, 27), (4, 11)])
def test_sparse_dense_and_strided_masks(shape):
    rng = np.random.default_rng(57)
    for probability in (0.001, 0.2, 0.8, 1.):
        valid = rng.random(shape) < probability
        valid[-1, -1] = True
        _check(valid[::-1, ::-1])


def test_unchanged_invalid_mask_refusal():
    for invalid in (np.zeros((4, 6), bool), np.ones((3,), bool)):
        with pytest.raises(ValueError, match="nearest-donor mask must be 2-D with a valid cell"):
            _nearest_donors(invalid)

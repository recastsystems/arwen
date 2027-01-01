"""The step ledger keeps both refusal bits and ignores the other record words."""
import numpy as np
import pytest

from conftest import requires_gpu


@pytest.mark.gpu
@requires_gpu
def test_stability_flags_cover_both_refusals_on_the_callers_stream():
    import cupy as cp
    from gpuwm.core.streaming import _stability_flags

    records = []
    for index in range(8):
        for bits in (0x00000001, 0x80000000, 0x7f7fffff, 0x7f800000, 0xff800000, 0x7fc01001):
            row = np.zeros(8, np.uint32)
            row[index] = bits
            records.append(row)
            both = row.copy()
            both[5] = 0xff800000
            records.append(both)
    rows = np.stack(records).view(np.float32)
    wanted = (~np.isfinite(rows[:, :3]).all(axis=1)).astype(np.uint32)
    wanted |= (~np.isfinite(rows[:, 5])).astype(np.uint32) << 1
    with cp.cuda.Stream(non_blocking=True):
        device = cp.asarray(rows)
        flags = cp.concatenate([_stability_flags(row) for row in device])
        assert flags.dtype == np.uint32
        np.testing.assert_array_equal(flags.get(), wanted)

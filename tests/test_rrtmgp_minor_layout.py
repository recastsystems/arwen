"""All active terms must fetch the original spectral coefficient and scale."""
from copy import copy

import numpy as np
import pytest

from gpuwm.core import rrtmgp as r


@pytest.mark.parametrize("kind", ["lw", "sw"])
@pytest.mark.parametrize("side", ["lower", "upper"])
def test_paired_row_access_and_scale_recipe(kind, side):
    t = r.load_gas_tables(kind)
    region = 0 if side == "lower" else 1
    perm, tags = r._fast_minor_plan(t)[region]
    offsets = getattr(t, "minor_gpt_start_" + side)
    slots = getattr(t, "minor_gpt_list_" + side)
    starts = getattr(t, "kminor_start_" + side)
    limits = getattr(t, "minor_limits_gpt_" + side)
    coeff = getattr(t, "kminor_" + side)
    np.testing.assert_array_equal(np.sort(perm), np.arange(coeff.shape[-1]))
    for g in range(t.ngpt):
        left, right = int(offsets[g]), int(offsets[g+1])
        if left == right:
            continue
        first = slots[left]
        k0 = int(starts[first] + g - limits[first, 0])
        for j, slot in enumerate(slots[left:right]):
            assert slot == first + j
            source = int(starts[slot] + g - limits[slot, 0])
            i = (k0 + 16*j if j % 2 == 0 and left+j+1 == right
                 else k0 + (g & 15) + (j//2)*32 + j%2)
            assert perm[i] == source
            if tags is not None:
                idx = int(tags[slot%32] >> (12 if slot < 32 else 17)) & 31
                assert idx < 32
                word = int(tags[idx])
                assert word & 31 == getattr(t, "idx_minor_" + side)[slot]
                assert (word >> 5) & 31 == max(0, getattr(t, "idx_minor_scaling_" + side)[slot])
                assert (word >> 10) & 1 == getattr(t, "minor_scales_with_density_" + side)[slot]
                assert (word >> 11) & 1 == getattr(t, "scale_by_complement_" + side)[slot]


@pytest.mark.parametrize("kind", ["lw", "sw"])
def test_irregular_minor_tables_keep_general_solver(kind):
    t = copy(r.load_gas_tables(kind))
    t._minor_plan = None
    table = t.minor_gpt_list_lower.copy()
    table[:2] = table[1::-1]
    t.minor_gpt_list_lower = table
    assert r._fast_minor_plan(t) is None

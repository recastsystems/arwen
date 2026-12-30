"""A main domain's start built in row slabs, or one forcing time after another, against the start built in one piece.

THE BREAKAGE (30 Dec 2026): ``tilestream.realcase.prepare_slabbed`` read a name it had never imported and stopped at its first
slab.  Nothing ran it, so nothing said so.

Needs a card and a prepared case: GPUWM_TEST_RUNTIME_CASE_CONFIG names a configuration with a ``[case_data]`` table.
"""

import os

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
from conftest import requires_gpu  # noqa: E402

CONFIG = os.environ.get("GPUWM_TEST_RUNTIME_CASE_CONFIG", "")


def _held(prep):
    """Every array of a prepared start by name: the state, its ground and edges, and the physics' own fields."""
    from tilestream import driver, gather
    state = prep.initial_result.state
    held = {}
    for inventory in (gather.inventory, driver.geography_inventory):
        held.update(inventory(state))
    held.update({f"physics/{name}": array for name, array in state.physics.fields.items()})
    for number, interval in enumerate(state.lateral_boundaries.intervals):
        for name, field in interval.fields.items():
            for side in ("west", "east", "south", "north"):
                for part in ("value", "tendency"):
                    array = getattr(getattr(field, side), part, None)
                    if array is not None:
                        held[f"edge {number}/{name}/{side}/{part}"] = array
    return {name: cp.asnumpy(array).copy() for name, array in held.items() if hasattr(array, "shape")}


@requires_gpu
@pytest.mark.parametrize("way, how", [("prepare_slabbed", {"rows_per_slab": 20}), ("prepare_low_water", {})])
@pytest.mark.skipif(not CONFIG, reason="GPUWM_TEST_RUNTIME_CASE_CONFIG names no case")
def test_a_start_in_slabs_is_the_start_in_one_piece(way, how):
    from tilestream import realcase
    whole = _held(realcase.prepare(CONFIG, verbose=None)[0])
    cp.get_default_memory_pool().free_all_blocks()
    slabs = _held(getattr(realcase, way)(CONFIG, verbose=None, **how)[0])
    assert len(whole) > 50 and whole.keys() == slabs.keys()
    other = [name for name in whole if whole[name].tobytes() != slabs[name].tobytes()]
    assert other == []

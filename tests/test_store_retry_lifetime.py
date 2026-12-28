"""The second ocean ice build has exactly one host store budget."""
import weakref

import numpy as np
import pytest

from gpuwm.ingest import prepared_store
from gpuwm.ocean.seaice import DOMAIN_OCEAN_ICE


@pytest.mark.parametrize("prepared", [True, False])
def test_ice_retry_drops_failed_slab_and_store_before_allocating_again(monkeypatch, prepared):
    previous = []

    def build(*args, **kwargs):
        if not DOMAIN_OCEAN_ICE.get():
            pinned = np.empty(64)
            previous.append(weakref.ref(pinned))
            raise prepared_store._SlabIceDisagreement("ice outside slab zero")
        assert previous[0]() is None
        return "complete"

    if prepared:
        monkeypatch.setattr(prepared_store, "_store_from_prepared_cache_once", build)
        result = prepared_store.store_from_prepared_cache("test")
    else:
        monkeypatch.setattr(prepared_store, "_store_from_slab_states_once", build)
        result = prepared_store.store_from_slab_states(
            None, coord=None, base=None, boundaries=None, slab_state=None)
    assert result == "complete"
    assert len(previous) == 1
    assert not DOMAIN_OCEAN_ICE.get()

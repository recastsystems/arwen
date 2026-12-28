"""The NSSL, RK and hail intervals have distinct views in each phase."""
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.core import step_scratch as scratch


def _state():
    dims = 4, 5, 6
    state = SimpleNamespace(p=np.empty(dims, np.float32), _scratch={})
    for name, shape in (("ru_t", (4,5,7)), ("rv_t", (4,6,6)),
                        ("rw_t", (5,5,6)), ("rph_t", (5,5,6))):
        setattr(state, name, np.empty(shape, np.float32))
    for phase in scratch._RESIDENT_PHASES:
        for name in phase:
            state._scratch[name] = np.zeros(dims, np.float32)
    state._scratch["hail_column_workspace"] = np.zeros((2, 30), np.float32)
    return state


def test_nssl_step_lifetimes():
    state = _state()
    views = scratch._phase_views(state)
    for phase in scratch._RESIDENT_PHASES:
        for name, backing in phase.items():
            value = views[name]
            assert value.shape == state._scratch[name].shape
            assert value.flags.c_contiguous
            assert np.shares_memory(value, getattr(state, backing))
            for other in phase:
                if name != other:
                    assert not np.shares_memory(views[other], value)
    assert {"hail_zero", "refl_10cm", "lbc_qv_held", "diff1_theta_initial"}.isdisjoint(views)


@pytest.mark.parametrize("backing", [np.empty(4, np.float32),
                                     np.empty(200, np.float64),
                                     np.empty(400, np.float32)[::2]])
def test_refuse_incompatible_rk_storage(backing):
    state = _state()
    state.ru_t = backing
    assert not scratch._phase_views(state)

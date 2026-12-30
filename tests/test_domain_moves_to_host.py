"""A domain that steps in tiles leaves the card when its host store is made (processor part)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from gpuwm.core.streaming import STAYS_WITH_THE_WHOLE_DOMAIN, _values_that_move
from gpuwm.io.restart import STATE_INFRA_ATTRS


def test_what_stays_behind_is_named_among_the_state_s_own_attributes():
    assert STAYS_WITH_THE_WHOLE_DOMAIN <= STATE_INFRA_ATTRS


def test_the_view_takes_what_a_route_hung_on_the_state():
    """An analysis's forcing, a member's patterns, the start temperature and the base a nest gave go along;
    fields, work memory and recorded launches do not."""
    forcing, patterns, base = object(), object(), {"mub2d": np.zeros((4, 5))}
    start_t = np.arange(40.0, dtype=np.float32).reshape(2, 4, 5)
    state = SimpleNamespace(
        thp=np.zeros((2, 4, 5)), ru_tend=np.zeros((2, 4, 5)), fast_sbm_bins=np.ones((3, 2, 4, 5)),
        _iau_forcing=forcing, _ensemble_stochastic=patterns, _setup_feedback_base=base, _wrf_start_history_t=start_t,
        _bucket_mm=100.0, use_theta_m=1, start_name="a", _trajectory=None,
        _scratch={"work": np.zeros((4, 5))}, physics=object(), _rk_copy_launch=object(), nx=5)
    template = SimpleNamespace(use_theta_m=1, _bucket_mm=0.0)
    view = SimpleNamespace(fast_sbm_bins=np.zeros((3, 2, 4, 5)))
    moved = _values_that_move(state, view, template)
    assert set(moved) == {"_iau_forcing", "_ensemble_stochastic", "_setup_feedback_base",
                          "_wrf_start_history_t", "_bucket_mm", "start_name"}
    assert moved["_iau_forcing"] is forcing and moved["_ensemble_stochastic"] is patterns
    assert moved["_setup_feedback_base"] is base
    assert moved["_wrf_start_history_t"] is not start_t and np.array_equal(moved["_wrf_start_history_t"], start_t)


def test_the_analysis_acts_of_a_nest_follow_it_to_host_memory():
    """A nest whose state is the view of its store is not taken for one that was made again."""
    from gpuwm.da.analysis_nests import NestActs

    whole, view = object(), object()
    act = SimpleNamespace(state=whole, _mass_state=whole, _streamed=SimpleNamespace(state=whole))
    acts = SimpleNamespace(acts={2: act})
    NestActs.domain_moved_to_host(acts, 2, view)
    NestActs.domain_moved_to_host(acts, 3, view)
    assert act.state is act._mass_state is act._streamed.state is view


def test_the_increment_of_a_domain_in_host_memory_is_asked_for_on_the_card():
    """The windows take it on the card; beside host fields it was cut as a host array."""
    from gpuwm.da.iau import IncrementalUpdate

    increment = IncrementalUpdate({"mup": np.ones((4, 5))}, start_seconds=0.0, window_seconds=60.0)
    asked = []
    increment._upload = lambda state, *, on_the_card=False: asked.append(on_the_card) or {}
    window = SimpleNamespace(mup=SimpleNamespace(__cuda_array_interface__={}))
    try:
        increment.apply_window(window, 0.5, None, domain_state=SimpleNamespace(mup=np.zeros((4, 5))))
    except (AttributeError, TypeError, ImportError):
        pass  # the diagnosis after it needs a card
    assert asked == [True]

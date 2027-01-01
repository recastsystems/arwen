"""GPUWM_FLAT_FAST: a made-up world with forced edges takes the joined kernels, and nothing else changes."""
from dataclasses import replace

import numpy as np
import pytest

from gpuwm.config import RunConfig
from gpuwm.core import state as st


def _cfg(**over):
    return RunConfig(**{**dict(nx=16, ny=14, nz=8, dx=600.0, dy=600.0, ztop=12000.0, dt=4.0, run_seconds=60.0,
                               specified=True, open_x=False, open_y=False), **over})


@pytest.mark.parametrize("word,on", [("", False), ("0", False), ("1", True), ("on", True)])
def test_only_the_switch_turns_it_on(monkeypatch, word, on):
    monkeypatch.setenv(st.FLAT_FAST_ENV, word)
    assert st.flat_runs_mapped(_cfg()) is on
    assert st.flat_runs_mapped(replace(_cfg(), specified=False, nested=True)) is on


def test_it_needs_forced_edges(monkeypatch):
    monkeypatch.setenv(st.FLAT_FAST_ENV, "1")
    assert not st.flat_runs_mapped(replace(_cfg(), specified=False))
    assert not st.flat_runs_mapped(replace(_cfg(), specified=False, open_x=True, open_y=True))


def test_the_factors_stay_ones_and_a_new_map_keeps_the_choice(monkeypatch):
    pytest.importorskip("cupy")
    for word, on in (("", False), ("1", True)):
        monkeypatch.setenv(st.FLAT_FAST_ENV, word)
        s = st.DomainState(_cfg(), array_module=np)
        assert (s.has_msf, s.rotational) == (on, on)
        assert (s.msft == 1).all() and (s.msfu == 1).all() and (s.f == 0).all() and (s.cosa == 1).all()
        s.set_map_coriolis(msft=np.ones((14, 16)), f=np.zeros((14, 16)))
        assert (s.has_msf, s.rotational) == (on, on)
        s.set_map_coriolis(msft=np.full((14, 16), 1.01))
        assert s.has_msf and s.rotational


@pytest.mark.parametrize("word", ["", "1"])
def test_a_nest_stands_on_the_map_of_its_parent(monkeypatch, word):
    """A nest takes a real place's map from its projection. In a flat world it must not keep it, whatever kernels run there:
    the switch once left factor 0.966 and Coriolis 1.0e-4 inside a grid with 1 and 0, and calm air in the nest turned."""
    pytest.importorskip("cupy")
    from gpuwm.live._tree import _preserve_parent_map_policy
    monkeypatch.setenv(st.FLAT_FAST_ENV, word)

    def pair(parent_map):
        parent, nest = (st.DomainState(_cfg(), array_module=np), st.DomainState(replace(_cfg(), specified=False, nested=True), array_module=np))
        if parent_map:
            parent.set_map_coriolis(**place)
        nest.set_map_coriolis(**place)
        _preserve_parent_map_policy(parent, nest)
        return nest

    one = np.ones((14, 16))
    place = dict(msft=0.966 * one, f=1.03e-4 * one, e=1.03e-4 * one)
    nest = pair(parent_map=False)
    assert (nest.msft == 1).all() and (nest.msfu == 1).all() and (nest.f == 0).all() and (nest.e == 0).all()
    assert nest.has_msf is (word == "1")
    nest = pair(parent_map=True)
    assert np.allclose(nest.msft, 0.966) and np.allclose(nest.f, 1.03e-4)

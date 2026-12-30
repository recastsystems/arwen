"""TEMPO's first call belongs to the domain that makes it, not to the process."""
from types import SimpleNamespace

import pytest

from gpuwm.core import tempo


@pytest.fixture
def called(monkeypatch):
    """What ``apply`` reads for v3.0.3, by the line it reads it with."""
    monkeypatch.setattr(tempo, "_WRF_EXACT", False)
    monkeypatch.setattr(tempo, "_FIRST_CALL", True)

    def apply(state, cfg, dt):
        first = getattr(state, "tempo_first_call", tempo._FIRST_CALL)
        tempo._FIRST_CALL = False
        if hasattr(state, "tempo_first_call"):
            state.tempo_first_call = False
        return first
    return tempo._first_call_of_its_domain(apply)


def domain(updates, **own):
    return SimpleNamespace(physics=SimpleNamespace(microphysics_updates=updates), **own)


OLD, NEW = SimpleNamespace(tempo_version="v3.0.3"), SimpleNamespace(tempo_version="v3.2.5")


def test_a_second_nest_has_a_first_call_of_its_own(called):
    """THE BREAKAGE: only the first domain of a process seeded its first column."""
    one, two = domain(0), domain(0)
    assert called(one, OLD, 1.0) is True and called(two, OLD, 1.0) is True
    one.physics.microphysics_updates = 1
    assert called(one, OLD, 1.0) is False and called(two, OLD, 1.0) is True
    assert not hasattr(one, "tempo_first_call")                         # nothing stays on the state
    assert called(domain(7), OLD, 1.0) is False                         # a run carried on


def test_strict_numerics_a_state_with_a_flag_of_its_own_and_v325_keep_theirs(called, monkeypatch):
    assert called(SimpleNamespace(physics=None), OLD, 1.0) is True      # no count: the flag of the process
    assert called(SimpleNamespace(physics=None), OLD, 1.0) is False
    batch = domain(5, tempo_first_call=True)
    assert called(batch, OLD, 1.0) is True and batch.tempo_first_call is False
    state = domain(0)
    assert called(state, NEW, 1.0) is False and not hasattr(state, "tempo_first_call")
    monkeypatch.setattr(tempo, "_WRF_EXACT", True)
    assert called(domain(0), OLD, 1.0) is False


def test_apply_is_wrapped_and_its_text_is_the_pinned_one():
    import inspect
    assert tempo.apply.__wrapped__.__wrapped__.__name__ == "apply"
    assert inspect.getsource(tempo.apply).startswith("@_one_caller_per_card\ndef apply(")

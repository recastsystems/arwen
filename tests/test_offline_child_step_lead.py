"""The host one step ahead of the card in the loop of a downscale nest (gpuwm.offline_child_run._StepLead)."""
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.core import health_ledger, strip_prefetch
from gpuwm.offline_child_run import _StepLead


@pytest.fixture
def lead(monkeypatch):
    """A lead over a card that only writes down what was asked of it; ``marks`` holds what the next reading raises."""
    said, marks = [], []

    class Event:
        made = 0

        def __init__(self, **_):
            Event.made += 1
            self.name = Event.made

        def record(self, stream):
            said.append(("record", self.name))

        def synchronize(self):
            said.append(("wait", self.name))

    class Ledger:
        def __init__(self, label, plain):
            assert label == "child d02" and plain

        def poll(self):
            said.append(("poll",))
            if marks:
                raise marks.pop()

        def drain(self):
            said.append(("drain",))
            if marks:
                raise marks.pop()

    monkeypatch.setattr(health_ledger, "HealthLedger", Ledger)
    cp = SimpleNamespace(cuda=SimpleNamespace(
        Event=Event, get_current_stream=lambda: None,
        runtime=SimpleNamespace(deviceSynchronize=lambda: said.append(("all",)))))
    return _StepLead(cp, "child d02"), said, marks


def test_an_ordinary_step_waits_for_the_step_before_it_only(lead):
    lead, said, _ = lead
    for _ in range(3):
        lead.finish(False)
    assert said == [("poll",), ("record", 2), ("wait", 2), ("poll",), ("record", 1), ("wait", 1), ("poll",), ("record", 2)]


def test_nothing_is_read_before_the_card_has_ended_and_every_mark_is_in(lead):
    lead, said, marks = lead
    lead.finish(False)
    del said[:]
    lead.finish(True)
    assert said == [("all",), ("drain",)]
    del said[:]
    lead.finish(False)          # no wait for an event from before the reading
    assert said == [("poll",), ("record", 1)]
    marks.append(FloatingPointError("a column"))
    with pytest.raises(FloatingPointError, match="a column"):
        lead.finish(True)


def test_a_mark_is_raised_by_the_step_after_it(lead):
    lead, _, marks = lead
    lead.finish(False)
    marks.append(ValueError("the land step refused a column"))
    with pytest.raises(ValueError, match="refused a column"):
        lead.finish(False)


@pytest.mark.parametrize("plain", [True, False])
def test_the_nest_stops_with_the_words_of_the_scheme(plain, monkeypatch):
    """One step late, and still the error a run without a ledger ends with: type and text, nothing behind it."""
    ledger = object.__new__(health_ledger.HealthLedger)
    ledger._plain, ledger._index, ledger._place_of = plain, {"land": 0, "radiation": 1}, {}
    ledger._describe = health_ledger._Sites()
    monkeypatch.setattr(ledger, "_rest", lambda: [], raising=False)

    def land(flags):
        raise ValueError("soilt must be finite")

    def radiation(flags):
        health_ledger._raise_nonfinite("the radiation refused it")
    with pytest.raises(ValueError, match="soilt must be finite") as found:
        ledger._raise_flags([1, 1], {"land": land, "radiation": radiation}, age=3)
    first = found.value

    def drain():
        raise first
    assert health_ledger.first_cause(FloatingPointError("the next step"), (SimpleNamespace(drain=drain),)) is first
    assert (type(first) is ValueError and str(first) == "soilt must be finite") == plain
    assert ("radiation" in str(first) and "the next step" in str(first)) != plain
    with pytest.raises(FloatingPointError) as found:
        ledger._raise_flags([0, 1], {"land": land, "radiation": radiation})
    assert (str(found.value) == "the radiation refused it" and type(found.value) is FloatingPointError) == plain


def test_the_land_surface_refuses_with_one_type_read_at_once_or_later():
    """report.json names the type: a nest one step ahead wrote ValueError where the same stop read at once has the ledger's."""
    from gpuwm.core.ruc_fused import _typed
    note = health_ledger.deferred_note()
    now, later = _typed(ValueError("z3d must be finite")), _typed(ValueError("z3d must be finite"), note)
    assert type(now) is type(later) and isinstance(now, health_ledger.DeferredHealthError) and isinstance(now, ValueError)
    assert now.site == later.site == "ruc-fused" and str(later) == str(now) + note
    other = ValueError("a soil category outside the table")
    assert _typed(other, note) is other


def test_the_schemes_find_the_ledger_only_inside_a_step(lead):
    lead = lead[0]
    assert health_ledger.active() is None
    with lead.step():
        assert health_ledger.active() is lead.ledger
    assert health_ledger.active() is None


def test_a_boundary_buffer_is_filled_again_only_behind_its_last_copy_to_the_card():
    said = []
    pool = SimpleNamespace(submit=lambda *_: said.append("fill"))
    series = SimpleNamespace(pending=(1, object()), pool=pool)
    upload = strip_prefetch._Upload(series, SimpleNamespace(), {}, np.empty(1, np.float32))
    upload.sent = SimpleNamespace(synchronize=lambda: said.append("wait"))
    upload.schedule()                       # the same record: nothing to fill, nothing to wait for
    assert said == ["fill"]
    series.pending = (2, object())
    upload.schedule()
    assert said == ["fill", "wait", "fill"] and upload.sent is None

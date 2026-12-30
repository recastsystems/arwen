"""The error a run ends with is the first thing that went wrong, whichever scheme it was in."""
import ast
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.core import health_ledger as hl
from tilestream.recorded_transfers import Untouched     # here: with the card of these tests in its place the engine cannot be loaded

ROOT = Path(__file__).resolve().parents[1]


def _names():
    """Every name a scheme leaves its mark under, read from the calls that leave them."""
    found = set()
    for path in sorted((ROOT / "gpuwm" / "core").glob("*.py")):
        if path.name == "health_ledger.py" or "ledger" not in (text := path.read_text(encoding="utf-8")):
            continue
        for node in ast.walk(ast.parse(text)):
            name = getattr(getattr(node, "func", None), "attr", getattr(getattr(node, "func", None), "id", ""))
            if name not in ("read_status", "check_finite", "record"):
                continue
            site = next((k.value for k in node.keywords if k.arg == "site"),
                        node.args[0] if name == "record" and len(node.args) > 2 else None)
            if isinstance(site, ast.Constant):
                found.add(site.value)
            elif isinstance(site, ast.JoinedStr):
                found.add("".join(part.value if isinstance(part, ast.Constant) else "x" for part in site.values))
    return sorted(found)


SITES = _names()


class _Array(np.ndarray):
    def get(self, stream=None, out=None, blocking=True):
        out[...] = self


def _zeros(n, dtype):
    return np.zeros(n, dtype=dtype).view(_Array)


@pytest.fixture
def card(monkeypatch):
    """The ledger's protocol without a card. ``card.behind``: the card has not come to any copy yet."""
    state = SimpleNamespace(behind=True)

    class Event:
        def __init__(self, **_):
            pass

        def record(self, stream):
            pass

        def synchronize(self):
            pass

        @property
        def done(self):
            return not state.behind

    class Stream:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def synchronize(self):
            pass

    stream = Stream()
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(
        zeros=_zeros, full=lambda n, value, dtype: np.full(n, value, dtype=dtype).view(_Array), uint32=np.uint32,
        bitwise_or=np.bitwise_or, minimum=np.minimum, asnumpy=lambda value: np.array(value),
        cuda=SimpleNamespace(runtime=SimpleNamespace(getDevice=lambda: 0), Event=Event,
                             Device=lambda _: nullcontext(), get_current_stream=lambda: stream)))
    from gpuwm.core import optional_pinned
    monkeypatch.setattr(optional_pinned, "try_pinned", lambda cp, size, words: bytearray(size))
    return state


def _refuse(site, kind=FloatingPointError):
    def refuse(flags, place=None):
        raise kind(f"{site} refused {flags:#x}" + ("" if place is None else f" at {place}"))
    return refuse


def _mark(ledger, site, flags, **more):
    ledger.record(site, np.array([flags], dtype=np.uint32), _refuse(site), **more)


def test_the_list_of_marks_is_read():
    assert len(SITES) > 40 and {"acm2:column", "rrtmgp", "ruc-fused", "ysu", "microphysics"} <= set(SITES)


@pytest.mark.parametrize("site", [name for name in SITES if name != "rrtmgp"])
def test_the_scheme_that_failed_first_is_named(card, site):
    """Radiation stands first in every step. It refuses the state a scheme left broken in the step before."""
    ledger = hl.HealthLedger()
    for step in range(1, 4):
        _mark(ledger, "rrtmgp", 4 if step == 3 else 0)
        _mark(ledger, site, 1 if step >= 2 else 0)
        ledger.poll()
    card.behind = False
    with pytest.raises(hl.DeferredHealthError, match="refused 0x1; after it these refused the state too: rrtmgp$") as end:
        ledger.poll()
    assert end.value.site == site
    ledger.drain()  # nothing of the failed run is left for the run that goes on from a checkpoint


def test_what_a_user_can_do_is_said_behind_another_schemes_refusal_too(card):
    """Pleim-Xiu's calm start: on a step with radiation, radiation meets the broken state before ACM2 reports it."""
    ledger = hl.HealthLedger()
    refuse = _refuse("acm2:column")
    refuse.hint = ". Start with wind"
    for step in range(2):
        _mark(ledger, "rrtmgp", 4 * step)
        ledger.record("acm2:column", np.array([step], dtype=np.uint32), refuse)
        _mark(ledger, "ruc-fused", step)
        ledger.poll()
    card.behind = False
    with pytest.raises(hl.DeferredHealthError, match=r"^rrtmgp refused 0x4; after it these refused the state too: "
                                                     r"acm2:column, ruc-fused\. Start with wind$"):
        ledger.poll()


@pytest.mark.parametrize("later", [
    ValueError("RRTMGP input validation failed: play is non-finite"),   # a check that reads at once
    RuntimeError("CUDA_ERROR_ILLEGAL_ADDRESS"),                          # a kernel that failed
    RuntimeError("d01 integration produced a non-finite state"),        # the survey for bad values
], ids=["validation", "kernel", "survey"])
def test_an_error_that_leaves_a_step_gives_way_to_the_mark_before_it(card, later):
    ledger = hl.HealthLedger()
    _mark(ledger, "acm2:column", 1)
    ledger.poll()
    _mark(ledger, "rrtmgp", 0)
    first = hl.first_cause(later, [None, ledger])
    assert str(first) == f"acm2:column refused 0x1; then the run stopped with {type(later).__name__}: {later}"
    assert hl.first_cause(later, [ledger]) is later      # and an error with no mark before it stays itself


def _late_word(name="fields/tlag"):
    """The guard of a streamed domain's lists whose answer has not been read yet: the step wrote ``name``."""
    watch = Untouched()
    watch.waiting.append((SimpleNamespace(done=False, synchronize=lambda: None), np.array([1]), [name]))
    return SimpleNamespace(inventory_fn=SimpleNamespace(settle=lambda wait=False: watch.settle(wait)))


@pytest.mark.parametrize("fault", [
    hl.NotTheState("fields/tlag was written by a step whose record says that nothing writes it"),
    FileNotFoundError(2, "No such file or directory", "wrfbdy_d01"), KeyError("qv"), TypeError("no argument named dt"),
], ids=["lists", "file", "key", "call"])
def test_a_fault_of_the_run_keeps_its_own_words(card, fault):
    ledger = hl.HealthLedger()
    _mark(ledger, "ruc", 1)
    ledger.poll()
    words = str(fault)
    assert hl.first_cause(fault, [ledger]) is fault and str(fault) == words
    assert fault.__notes__ == ["A scheme refused the state in the same run: ruc refused 0x1"]
    ledger.drain()  # and the mark is gone


def test_what_the_lists_have_still_to_say_comes_before_the_state_it_broke(card):
    """Breakage: RUC read a field left behind and refused it, and the run went back to shorter steps for it."""
    from gpuwm.core.streaming import transfer_guards
    ledger = hl.HealthLedger()
    _mark(ledger, "ruc", 1)
    ledger.poll()
    said = hl.first_cause(ValueError("tbot must be finite"), [ledger], transfer_guards([None, _late_word()]))
    assert isinstance(said, hl.NotTheState) and str(said).startswith("fields/tlag was written by a step")
    gate = FloatingPointError("unstable")
    assert hl.first_cause(gate, [ledger], transfer_guards([SimpleNamespace(inventory_fn=None)])) is gate


def test_a_guard_that_cannot_be_read_changes_nothing(card):
    def unreadable():
        raise RuntimeError("CUDA_ERROR_ILLEGAL_ADDRESS")
    gate = FloatingPointError("unstable")
    assert hl.first_cause(gate, [], [unreadable]) is gate


def test_of_two_domains_and_two_cards_the_oldest_mark_is_raised(card):
    parent, nest, other = hl.HealthLedger(), hl.HealthLedger(), hl.HealthLedger()
    parent.attach(other)
    for step in range(3):
        _mark(parent, "rrtmgp", int(step == 2))
        _mark(other, "ysu", int(step == 1))
        parent.poll()
        _mark(nest, "kain-fritsch", int(step >= 1))
        nest.poll()
    with pytest.raises(hl.DeferredHealthError, match="^ysu refused"):
        hl.drain_all([nest, parent])
    hl.drain_all([nest, parent])


def test_a_type_of_its_own_and_its_place_survive(card):
    class Fatal(FloatingPointError):
        pass

    ledger = hl.HealthLedger()
    seen = []

    def step(spec, word, first):
        hl.window_at(spec)
        here = hl.window()

        def refuse(flags, place=None):
            seen.append(place)
            raise Fatal(f"column {hl.whole_column(place, (20, 30), here)}")
        ledger.record("acm2:column", np.array([word], dtype=np.uint32), refuse, place=np.array([first], dtype=np.int32))

    none = np.iinfo(np.int32).max
    windows = [SimpleNamespace(cj0=j, ci0=i, cny=20, cnx=30, j0=j, j1=j + 20, i0=i, i1=i + 10, ny=100, nx=200) for j in (0, 80) for i in range(0, 200, 10)]
    try:
        for at, spec in enumerate(windows):
            step(spec, int(at == 25), 65 if at == 25 else none)
        ledger.poll()
        with pytest.raises(Fatal, match=r"^column \(82, 55\)$") as end:
            ledger.drain()
    finally:
        hl.window_at(None)
    assert isinstance(end.value, hl.DeferredHealthError) and end.value.site == "acm2:column" and seen == [65]


def test_no_more_copies_are_on_their_way_than_agreed_and_none_is_waited_for(card):
    """Behind that many the marks add up in the slots, and none is lost."""
    ledger = hl.HealthLedger()
    for step in range(9):
        _mark(ledger, "ysu", int(step == 7))
        ledger.poll()
    assert len(ledger._pending) == ledger.SNAPSHOTS
    with pytest.raises(hl.DeferredHealthError, match="^ysu refused 0x1$"):
        ledger.drain()

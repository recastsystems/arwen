"""A field of a tile stays behind as untouched only where the step gets by without its array (tilestream.transfer_probe).

THE BREAKAGE: the EEPS boundary layer reads the radiation's heating only under a low cloud below a strong inversion.  The
recorded step had no such column, so false heating changed nothing and the lists left both rates behind.  A run in windows
then made another diffusion in the first column with such a cloud, and no guard spoke: the scheme compares the filled
number and caps what it makes of it.  A field that a step replaces stays behind only where the first thing done with it
replaces all of it, by a plain line or by a kernel that was read.  Host only: the wire, the places that hold a field, the
kernels that were read, and which kernels take the rates."""
import pathlib
import re
from operator import setitem
from types import SimpleNamespace

import numpy as np
import pytest

from tilestream import transfer_probe as tp

KERNELS = pathlib.Path(tp.__file__).resolve().parents[1] / "gpuwm" / "core" / "kernels"


def _book(use, whole=("driver/rate",)):
    book, array = {}, np.zeros(3, np.float32)
    try:
        use(tp.Wire(["driver/rate"], whole, array, book))
    except (AttributeError, TypeError):
        pass
    return book


HERE = f"{__name__}:<lambda>"


@pytest.mark.parametrize("use", [
    lambda w: w.data, lambda w: w.copy(), lambda w: w.reshape(3), lambda w: hasattr(w, "ptr"), lambda w: getattr(w, "sum", None),
    lambda w: w[...], lambda w: w[1:], lambda w: w + 1.0, lambda w: 1.0 + w, lambda w: np.ones(3) * w, lambda w: w == 0.0,
    lambda w: np.asarray(w), lambda w: np.add(w, 1.0), lambda w: len(w), lambda w: list(w), lambda w: float(w), lambda w: bool(w), lambda w: -w,
    lambda w: setitem(w, slice(1, None), 0.0), lambda w: setitem(w, 0, 0.0), lambda w: setitem(w, np.arange(3) > 0, 0.0),
    lambda w: (w[1:], setitem(w, Ellipsis, 0.0))])
def test_whatever_a_step_does_with_a_field_goes_into_the_book(use):
    assert _book(use) == {"driver/rate": HERE}


def test_a_field_that_goes_into_another_one_is_read():
    for use in (lambda w: setitem(np.zeros(3), Ellipsis, w), lambda w: setitem(w, Ellipsis, w)):
        with pytest.raises(ValueError):         # numpy finds no number in a wire; CuPy ends in the same way
            _book(use)
    book, other, wire = {}, {}, None
    wire = tp.Wire(["driver/rate"], (), np.zeros(3), book)
    with pytest.raises(ValueError):
        tp.Wire(["driver/other"], ["driver/other"], np.zeros(3), other)[...] = wire
    assert set(book) == {"driver/rate"} and other == {"driver/other": tp.WHOLE}


@pytest.mark.parametrize("use", [
    lambda w: w is not None, lambda w: {"rate": w}.get("rate"), lambda w: w.shape, lambda w: w.dtype, lambda w: w.ndim, lambda w: w.nbytes,
    lambda w: isinstance(w, np.ndarray)])
def test_to_ask_whether_a_field_is_there_and_how_large_is_no_use(use):
    assert _book(use) == {}


def test_a_line_that_replaces_a_field_says_so_and_does_it():
    array, book = np.zeros((2, 3), np.float32), {}
    wire = tp.Wire(["driver/rate"], ["driver/rate"], array, book)
    wire[...] = np.arange(3)
    assert book == {"driver/rate": tp.WHOLE} and (array == [[0, 1, 2]] * 2).all()
    with pytest.raises(AttributeError):
        wire.sum()
    assert book == {"driver/rate": tp.WHOLE}            # what comes later reads the new words
    assert _book(lambda w: setitem(w, slice(None), 0.0)) == {"driver/rate": tp.WHOLE}
    # A piece of the field that lies elsewhere in the state replaces only itself.
    assert _book(lambda w: setitem(w, Ellipsis, 0.0), whole=()) == {"driver/rate": HERE}


def test_a_launch_that_names_no_field_is_told_by_its_place():
    def launch(array):
        raise TypeError("Unsupported type")

    try:
        launch(None)
    except TypeError as error:
        assert tp._end(error.__traceback__) == f"{__name__}:launch"


def test_only_what_replaces_all_of_a_field_first_lets_it_stay_behind(monkeypatch):
    row, *_ = tp.WRITTEN_WHOLE["state/alt"]
    first = row.first
    assert tp.written_whole("fields/exch_h", tp.WHOLE) and tp.written_whole("state/alt", first)
    assert not tp.written_whole("fields/exch_h", "gpuwm.core.physics:_run_ysu")
    assert not tp.written_whole("state/alt", "gpuwm.core.dycore_fast:launch_pressure")
    monkeypatch.setitem(tp.WRITTEN_WHOLE, "state/alt", (row._replace(digest="0" * len(row.digest)),))
    assert not tp.written_whole("state/alt", first)     # the kernel has changed: the field travels


def test_a_field_read_only_in_steps_of_their_own_kind_stays_behind_in_the_others(monkeypatch):
    row, = tp.LEFT_ALONE["fields/tlag"]
    assert tp.left_alone("fields/tlag", row.first)
    assert not tp.left_alone("fields/tlag", "gpuwm.core.sfire:step") and not tp.left_alone("fields/tlag", tp.WHOLE)
    assert not tp.left_alone("driver/rthratenlw", row.first) and not tp.written_whole("fields/tlag", row.first)
    monkeypatch.setitem(tp.LEFT_ALONE, "fields/tlag", (row._replace(digest="0" * len(row.digest)),))
    assert not tp.left_alone("fields/tlag", row.first)


@pytest.mark.parametrize("row", sorted({row for table in (tp.WRITTEN_WHOLE, tp.LEFT_ALONE) for rows in table.values() for row in rows}),
                         ids=lambda row: row.texts[0])
def test_a_kernel_that_was_read_is_still_that_kernel(row):
    """Red after a change of the kernel or of its launch: the field travels now.  Read both again (every column and level
    written and no word of the field read before, or none of it touched but in steps of their own kind), then put the new
    digest into the table."""
    assert tp.text_read(row.first, row.texts) == row.digest


def test_a_launch_over_a_part_of_the_domain_replaces_a_part():
    def launch(wire, window=None):
        wire.data

    for window, place in ((None, "launch"), ((0, 0, 2, 2), "launch in a window")):
        book = {}
        with pytest.raises(AttributeError):
            launch(tp.Wire(["state/p"], ["state/p"], np.zeros(3), book), window)
        assert book == {"state/p": f"{__name__}:{place}"}


class Block:
    """An array by its bytes."""

    def __init__(self, first, size):
        self.data, self.nbytes = SimpleNamespace(ptr=first), size


class Slotted:
    __slots__ = ("held",)


def test_every_place_that_holds_a_field_is_found_and_given_back():
    field, view, other, slotted = Block(100, 40), Block(120, 8), Block(140, 40), Slotted()
    slotted.held = field
    kept = lambda: field
    state = SimpleNamespace(rate=field, others=[other, view], physics=SimpleNamespace(fields={"rate": field, "far": other}, slotted=slotted), launch=kept)
    state.itself = state
    places = tp.holders(state, {"driver/rate": (100, 140)}, Block)
    assert len(places) == 5 and all(keys == ["driver/rate"] for _, _, keys in places)
    for put, held, keys in places:
        put(tp.Wire(keys, (), held, {}))
    for held in (state.rate, state.others[1], state.physics.fields["rate"], slotted.held, state.launch()):
        assert type(held) is tp.Wire
    assert state.others[0] is other and state.physics.fields["far"] is other
    for put, held, _ in places:
        put(held)
    assert state.rate is state.physics.fields["rate"] is slotted.held is state.launch() is field and state.others[1] is view


def test_a_place_that_cannot_be_changed_is_told():
    field = Block(100, 40)
    assert [put for put, _, _ in tp.holders(SimpleNamespace(pair=(1, field)), {"driver/rate": (100, 140)}, Block)] == [None]


class Told(tp.Probe):
    """A probe whose steps are told: the fields each one takes, and those that stop it without a name."""

    def __init__(self, takes=(), stops=()):
        self.takes, self.stops, self.unstable, self.end, self.steps = set(takes), set(stops), set(), {}, 0

    def _wired(self, keys):
        self.steps += 1
        self.stopped, named = "a launch", sorted(self.takes & set(keys))[:1]     # the first one ends the step
        return dict.fromkeys(named, "here"), not named and not self.stops & set(keys)

    def _run(self, keys, which=0):
        return {}

    def _differs(self, got, want):
        return set()


def test_the_fields_a_step_takes_are_found_one_after_the_other():
    assert Told().taken(["a", "b", "c"]) == {}
    assert Told(takes="ac").taken(["a", "b", "c"]) == {"a": "here", "c": "here"}
    assert Told(takes="a", stops="c").taken(["a", "b", "c"]) == {"a": "here", "c": "a launch"}
    assert Told(stops="b").taken(["b"]) == {"b": "a launch"}


#: The schemes that take the radiation's heating: the function that hands it over, the kernels that name it.
#: `tests/test_a_field_a_step_takes_gpu.py` records each of them.
TAKES_THE_HEATING = {
    1: ("_run_ysu", {"ysu_default.cu", "ysu_480.cu"}), 9: ("_run_uwpbl", {"uwpbl.cu"}), 11: ("_run_shinhong_480", {"shinhong_480.cu"}),
    12: ("_run_gbmpbl", {"gbmpbl.cu"}), 16: ("_run_eeps", {"eeps.cu"}), 17: ("_run_keps", {"keps.cu"}), 901: ("_run_satmedmf", {"satmedmf.cu"})}
RATES = {"rthraten", "rthratenlw", "rthratensw", "radiation_theta_forcing"}


def test_every_boundary_layer_that_takes_the_heating_is_known():
    """A new scheme that reads the rates belongs into the table, and so into the test on the card."""
    import ast

    driver = next(n for n in ast.parse((KERNELS.parent / "physics.py").read_text(encoding="utf-8")).body
                  if isinstance(n, ast.ClassDef) and n.name == "PhysicsDriver")
    takes = {f.name for f in driver.body if isinstance(f, ast.FunctionDef) and f.name.startswith("_run_") and f.name != "_run_radiation"
             and any(isinstance(n, ast.Attribute) and n.attr in RATES and isinstance(n.ctx, ast.Load) for n in ast.walk(f))}
    assert takes == {name for name, _ in TAKES_THE_HEATING.values()}


def test_every_kernel_that_takes_the_heating_is_known():
    names = re.compile(r"const\s+(?:float|real)\s*\*\s*(?:__restrict__\s+)?(?:rthraten|raten|swh_in|hlw_in)\w*\s*[,)]")
    found = {p.name for p in KERNELS.glob("*.cu") if names.search(p.read_text(encoding="utf-8", errors="replace"))}
    assert found == set().union(*(files for _, files in TAKES_THE_HEATING.values()))

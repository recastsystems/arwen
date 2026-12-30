"""Formulas on fields computed in Rust give NumPy's values, bit for bit (gpuwm/ingest/field_formula.py)."""
from __future__ import annotations

import ast
import itertools
import math
from pathlib import Path

import numpy as np
import pytest

from gpuwm.ingest import field_formula as ff, host_arrays

NUMPY = {"where": np.where, "minimum": np.minimum, "maximum": np.maximum, "clip": np.clip, "abs": np.abs, "sqrt": np.sqrt,
         "floor": np.floor, "round": np.round, "nan_to_num": np.nan_to_num, "isfinite": np.isfinite, "isnan": np.isnan,
         "spacing": np.spacing,
         "take": lambda table, place: table[place], "cosine_of_degrees": lambda x: np.cos(np.radians(x)),
         "int64": lambda x: np.asarray(x).astype(np.int64),
         "float32": lambda x: np.asarray(x).astype(np.float32), "float64": lambda x: np.asarray(x).astype(np.float64)}
SPECIAL = (0.0, -0.0, 1.0, -1.0, 0.5, 100.0, 180.0, -180.0, 360.0, np.nan, np.inf, -np.inf, 1e-300, 1e300, 1e-40)


def _numpy(formula, given):
    with np.errstate(all="ignore"):
        return np.asarray(eval(formula, {"__builtins__": {}}, {**NUMPY, **given}))


def _same(formula, **given):
    ours, theirs = ff.compute(formula, **given), _numpy(formula, given)
    assert ours.dtype == theirs.dtype and ours.shape == theirs.shape, (formula, ours.dtype, theirs.dtype)
    if ours.dtype.kind == "f":
        assert np.array_equal(np.isnan(ours), np.isnan(theirs)), formula
        ours, theirs = np.where(np.isnan(ours), 0, ours), np.where(np.isnan(theirs), 0, theirs)
    assert ours.tobytes() == theirs.tobytes(), formula
    return ours


def _field(rng, dtype, shape, plain=False):
    if dtype == np.bool_:
        return rng.random(shape) < 0.5
    if np.dtype(dtype).kind in "iu":
        return rng.integers(0, 100, shape).astype(dtype)
    values = (rng.normal(size=shape) * 10.0 ** rng.integers(-3, 4, shape)).astype(dtype)
    if plain:
        return values
    places = rng.random(shape) < 0.2
    with np.errstate(over="ignore"):
        values[places] = rng.choice(np.array(SPECIAL), int(places.sum())).astype(dtype)
    return values


REAL = ("a + b", "a - b", "a * b", "a / b", "a % b", "minimum(a, b)", "maximum(a, b)", "a < b", "a <= b", "a > b",
        "a >= b", "a == b", "a != b", "where(flag, a, b)", "clip(a, b, b + 1)", "clip(a, 0.0, 1.0)", "clip(a, -1, 0)",
        "maximum(a, 0.0)", "minimum(0.0, a)", "where(a > b, a - 1.5, b)",
        "a * 0.1 + b / 3", "(a + 180.0) % 360.0 - 180.0", "where(isfinite(a) & ~flag | (b > 2), a, 0.0)")


@pytest.mark.parametrize("types", list(itertools.product((np.float32, np.float64), repeat=2)))
@pytest.mark.parametrize("formula", REAL)
def test_real_numbers(formula, types):
    rng = np.random.default_rng(1)
    for shape in ((1,), (37, 91), (3, 50, 1500)):
        _same(formula, a=_field(rng, types[0], shape), b=_field(rng, types[1], shape), flag=_field(rng, np.bool_, shape))


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
@pytest.mark.parametrize("formula", ("-a", "abs(a)", "sqrt(abs(a))", "floor(a)", "nan_to_num(a)", "isfinite(a)", "isnan(a)",
                                     "float32(a)", "float64(a)", "a * n", "a * x", "where(a < x, n, a)", "where(a < 0, 1, 2)"))
def test_one_field(formula, dtype):
    a = _field(np.random.default_rng(2), dtype, (400, 300))
    _same(formula, a=a, n=3, x=0.1)


@pytest.mark.parametrize("dtype", (np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32, np.int64))
@pytest.mark.parametrize("formula", ("k == 7", "k > 3", "where(flag, k, 0)", "k * real", "k / 4", "float32(k)",
                                     "where(k > 50, k + 3, 0)", "maximum(k, 10)", "(k >= 1) & (k <= 40)", "k != other"))
def test_whole_numbers(formula, dtype):
    rng = np.random.default_rng(3)
    _same(formula, k=_field(rng, dtype, (120, 130)), flag=_field(rng, np.bool_, (120, 130)),
          real=_field(rng, np.float32, (120, 130)), other=_field(rng, dtype, (120, 130)))


def test_fields_lie_on_one_another_as_numpy_lays_them():
    rng = np.random.default_rng(4)
    volume, column, ground = (_field(rng, np.float64, shape) for shape in ((12, 40, 50), (12, 1, 1), (40, 50)))
    _same("volume + column * ground", volume=volume, column=column, ground=ground)
    _same("volume - ground", volume=np.asfortranarray(volume), ground=ground.T.copy().T)
    _same("a - b", a=volume[:, ::2, ::-3], b=volume[::-1, 1::2, 1::3])
    _same("a - b", a=volume[0], b=np.float64(3.0))
    _same("a > 0.5", a=np.zeros((0, 4)))


@pytest.mark.parametrize("dtype", (np.bool_, np.int32, np.int64, np.float32, np.float64))
def test_a_table_is_read_at_whole_places(dtype):
    rng = np.random.default_rng(9)
    table, place = _field(rng, dtype, 41), rng.integers(0, 41, (300, 400))
    for kind in (np.uint8, np.int32, np.int64):
        _same("take(table, place)", table=table, place=place.astype(kind))
    _same("where(take(table, place) == 1, place, 0)", table=table.astype(np.float64), place=place)
    for wrong in (-1, 41):
        place[20, 7] = wrong
        with pytest.raises(RuntimeError, match="gpuwm_field_formula"):
            ff.compute("take(table, place)", table=table, place=place)


def test_whole_numbers_of_real_ones_and_the_cosine():
    values = np.random.default_rng(10).uniform(-400.0, 400.0, (500, 600))
    _same("int64(floor(v))", v=values)
    _same("int64(v)", v=values.astype(np.float32))
    ours, theirs = ff.compute("cosine_of_degrees(v)", v=values), np.cos(np.radians(values))
    assert np.abs(ours - theirs).max() <= 2.3e-16
    assert np.allclose(ff.compute("cube_root(v)", v=values), np.cbrt(values), rtol=9e-16, atol=0.0)
    base, exponent = np.abs(values).ravel(), np.linspace(-3.0, 3.0, values.size)
    ours = ff.compute("power(base, exponent)", base=base, exponent=exponent)
    assert ours.tolist() == [math.pow(*pair) for pair in zip(base.tolist(), exponent.tolist())]
    assert np.isnan(ff.compute("power(base, -1.0 / b)", base=np.array([-2.0, np.nan]), b=np.array([4.0, 4.0]))).all()


def test_the_type_asked_for():
    values = np.random.default_rng(11).normal(size=(200, 300))
    assert ff.compute("v * 3", v=values, dtype=np.float32).tobytes() == (values * 3).astype(np.float32).tobytes()
    flags = ff.compute("where(v > 0, 2, 1)", v=values, dtype=np.int8)
    assert flags.dtype == np.int8 and np.array_equal(flags, np.where(values > 0, 2, 1))


def test_flagged_cells_side_by_side_and_back():
    rng = np.random.default_rng(12)
    flag = rng.random((60, 70)) < 0.3
    for dtype in (np.float64, np.float32, np.int32, np.int8, np.bool_):
        for shape in ((60, 70), (5, 60, 70)):
            field = _field(rng, dtype, shape)
            packed = host_arrays.take_flagged(field, flag)
            assert packed.dtype == dtype and np.array_equal(packed, field[..., flag], equal_nan=packed.dtype.kind == "f")
            ours, theirs, new = field.copy(), field.copy(), _field(rng, dtype, packed.shape)
            theirs[..., flag] = new
            assert host_arrays.put_flagged(ours, flag, new) is ours and ours.tobytes() == theirs.tobytes()
    assert host_arrays.first_flagged(flag, 5) == np.argwhere(flag)[:5].tolist()
    assert host_arrays.take_flagged(field, np.zeros_like(flag)).shape == (5, 0)
    with pytest.raises(ValueError, match="do not go on"):
        host_arrays.put_flagged(ours, flag, new[:, 1:])


def test_flags_are_packed_as_numpy_packs_them():
    for shape in ((1,), (8,), (3, 41), (300, 1001)):
        flag = np.random.default_rng(14).random(shape) < 0.5
        assert host_arrays.pack_bits(flag).tobytes() == np.packbits(flag.ravel(), bitorder="little").tobytes()


def test_a_field_may_be_changed_in_place():
    values = _field(np.random.default_rng(5), np.float32, (300, 400))
    expected = np.maximum(values.copy(), np.float32(0.25))
    assert ff.compute("maximum(values, 0.25)", values=values, into=values) is values
    assert np.array_equal(values, expected, equal_nan=True)
    with pytest.raises(ValueError, match="does not go into"):
        ff.compute("values > 0", values=values, into=values)


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_reductions(dtype):
    values = np.random.default_rng(6).normal(size=(700, 900)).astype(dtype)
    assert ff.greatest("abs(v)", v=values) == np.abs(values).max()
    assert ff.smallest("v", v=values) == values.min()
    assert ff.count("v > 0.3", v=values) == np.count_nonzero(values > 0.3)
    assert ff.count("v > 0.3", v=values[:0]) == 0
    values[500, 3] = np.nan
    assert np.isnan(ff.greatest("v", v=values)) and np.isnan(ff.smallest("v", v=values))
    assert ff.first_smallest("v", v=values)[1] == (500, 3)
    with pytest.raises(ValueError, match="no cell"):
        ff.greatest("v", v=values[:0])


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_a_total_is_rounded_as_numpys(dtype):
    rng = np.random.default_rng(16)
    for shape in ((), (7,), (8,), (129,), (8191,), (8192,), (8193,), (3, 40000), (350, 451)):
        values = np.asarray(rng.normal(size=shape) * 10.0 ** rng.integers(-6, 6, shape), dtype)
        assert ff.total("v", v=values) == values.sum(dtype=np.float64)
        assert ff.total("maximum(v, 0)", v=values) == np.maximum(values, 0).sum(dtype=np.float64)
        assert ff.mean(values) == float(values.mean())
    flag = rng.random((90, 91)) > 0.4
    assert ff.mean(flag) == float(flag.mean())
    # More cells than a float32 counts.
    many = np.random.default_rng(0).random(2**24 + 1, dtype=np.float32) * np.float32(63.7)
    assert ff.mean(many) == float(many.mean()) != float(np.float32(many.sum()) / np.float32(many.size))
    volume = rng.normal(size=(50, 6, 700)).astype(dtype)
    for part in (volume[..., 0, :], volume[..., 0]):  # the outermost row of a boundary table
        assert ff.total("maximum(v, 0)", v=part) == np.maximum(part, 0).sum(dtype=np.float64)
    assert ff.total("v", v=volume[:0]) == 0


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_the_first_of_the_least_cells(dtype):
    values = np.random.default_rng(13).integers(0, 50, (400, 500)).astype(dtype)
    for workers in (1, 3, 12):
        value, place = ff.first_smallest("v * 2", v=values, workers=workers)
        assert value == values.min() * 2 and place == np.unravel_index(np.argmin(values), values.shape)
        assert ff.first_smallest("-v", v=values, workers=workers)[1] == np.unravel_index(np.argmax(values), values.shape)
    values[300, 7] = values[20, 400] = values[399, 0] = np.nan
    assert ff.first_smallest("v", v=values)[1] == (20, 400)


def test_the_number_of_threads_changes_nothing():
    values = _field(np.random.default_rng(7), np.float64, (900, 800))
    one = ff.compute("where(v > 0, v / 3, -v)", v=values, workers=1)
    for workers in (2, 7, 12):
        assert ff.compute("where(v > 0, v / 3, -v)", v=values, workers=workers).tobytes() == one.tobytes()


@pytest.mark.parametrize("formula, error", (
    ("a ** 2", SyntaxError), ("exp(a)", SyntaxError), ("a.max()", SyntaxError), ("0 < a < 1", SyntaxError),
    ("a & flag", TypeError), ("flag + 1", TypeError), ("missing + a", NameError), ("where(a, 1, 2)", TypeError),
    ("k % 3", TypeError), ("minimum(flag, flag)", TypeError), ("flag < flag", TypeError), ("a if flag else a", SyntaxError)))
def test_what_a_formula_cannot_say_is_refused(formula, error):
    with pytest.raises(error):
        ff.compute(formula, a=np.ones(3), flag=np.ones(3, bool), k=np.ones(3, np.int32))
    with pytest.raises(TypeError):
        ff.compute("a", a=np.ones(3, np.complex128))


def _formulas():
    """Every formula the package writes, with the file it stands in."""
    root = Path(ff.__file__).resolve().parents[1]
    for path in sorted(root.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if "field_formula" not in text or path.name == "field_formula.py":
            continue
        for node in ast.walk(ast.parse(text)):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr in ("compute", "greatest", "smallest", "count", "total") and node.args
                    and node.keywords           # the fields; text.count(",") has none
                    and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)):
                yield pytest.param(node.args[0].value, id=f"{path.name}:{node.lineno}")


@pytest.mark.parametrize("formula", list(_formulas()))
def test_every_formula_of_the_package_is_numpys(formula):
    """With each name a float32 or float64 field, or a flag where the formula takes one."""
    nodes = list(ast.walk(ast.parse(formula, mode="eval")))
    names = {node.id for node in nodes if isinstance(node, ast.Name)} - set(NUMPY)
    rng, tried = np.random.default_rng(8), 0
    lists, tables = {}, []
    for node in nodes:
        if isinstance(node, ast.Call) and node.func.id == "take":
            tables.append(node.args[0].id)
            lists[tables[-1]] = _field(rng, np.float64, 100)
            lists.update({name.id: rng.integers(0, 100, (60, 70)) for name in ast.walk(node.args[1])
                          if isinstance(name, ast.Name) and name.id not in NUMPY})
    names = sorted(names - set(lists))
    if any(name in formula for name in ("cosine_of_degrees(", "cube_root(", "power(")):
        pytest.skip("the C library's functions, compared above")
    for kind, *kinds in itertools.product((np.float64, np.bool_)[:1 + bool(tables)],
                                          *[(np.float32, np.float64, np.bool_)] * len(names)):
        lists.update({name: _field(rng, kind, 100) for name in tables})
        try:
            ff._compiled(formula, tuple((name, np.dtype(kind)) for name, kind in zip(names, kinds)) + tuple(
                (name, value.dtype) for name, value in lists.items()))
        except TypeError:
            continue
        # A whole number of a NaN is the processor's choice, in NumPy too.
        plain = "int64(" in formula
        _same(formula, **lists, **{name: _field(rng, kind, (60, 70), plain) for name, kind in zip(names, kinds)})
        tried += 1
        if tried == 12:
            break
    assert tried, "no set of types this formula accepts"

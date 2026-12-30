"""The set-up of GFS v17's physics hands its fields to the preparation library: each step against NumPy's, byte for byte."""
import math

import numpy as np
import pytest

import numpy_references as old
from gpuwm.core import ugwpv1_gsldrag as drag
from gpuwm.ingest import host_arrays
from gpuwm.ingest.field_formula import compute


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def noise(kind, shape, seed=3):
    rng = np.random.default_rng(seed)
    if np.dtype(kind).kind == "f":
        return rng.normal(0, 1e6, shape).astype(kind)
    if np.dtype(kind) == bool:
        return rng.random(shape) < 0.3
    return rng.integers(0 if np.dtype(kind).kind == "u" else -2**31, 2**31, shape).astype(kind)


@pytest.mark.parametrize("give", ("float32", "float64", "int32", "int64", "uint32", "bool"))
@pytest.mark.parametrize("take", ("float32", "float64", "int32", "int64"))
def test_one_block_of_a_type(give, take):
    for shape, turn in (((90001,), (0,)), ((301, 77), (1, 0)), ((31, 5, 29), (2, 0, 1)), ((7, 11, 13, 17), (3, 1, 2, 0))):
        value = noise(give, shape)
        for laid in (value, value.transpose(turn), value[::2], value.transpose(turn)[..., 1:]):
            same(host_arrays.contiguous(laid, take), np.ascontiguousarray(laid, dtype=take))
        same(host_arrays.contiguous(value.transpose(turn), bool), np.ascontiguousarray(value.transpose(turn), dtype=bool))
    held = noise(take, (40, 50))
    assert host_arrays.contiguous(held, take) is held
    same(host_arrays.contiguous(np.zeros((0, 4), give), take), np.zeros((0, 4), take))


@pytest.mark.parametrize("kind", (np.float32, np.float64))
def test_the_mean_of_a_field(kind):
    for size in (1, 5, 8, 127, 128, 129, 1000, 40962, 163842):
        value = np.random.default_rng(size).uniform(2e9, 4e9, size).astype(kind)
        same(host_arrays.mean(value), value.mean())


def test_flagged_places_and_categories():
    rng = np.random.default_rng(4)
    flag, kinds = rng.random(90001) < 0.3, rng.choice([1, 3, 4, 9, 16], 90001).astype(np.int32)
    same(host_arrays.places(flag), np.flatnonzero(flag).astype(np.int32))
    same(host_arrays.places(np.zeros(9, bool)), np.zeros(0, np.int32))
    assert host_arrays.categories(kinds) == [int(kind) for kind in np.unique(kinds)]
    asked = []
    found = host_arrays.of_category(kinds, lambda kind: asked.append(kind) or kind / 7)
    want = np.empty(kinds.size, np.float32)
    for kind in np.unique(kinds):
        want[kinds == kind] = kind / 7
    same(found, want)
    assert asked == [1, 3, 4, 9, 16]
    with pytest.raises(ValueError, match="below 0"):
        host_arrays.of_category(np.array([3, -1]), float)


def test_angles_as_the_c_library_gives_them():
    degrees = np.random.default_rng(5).uniform(-180, 180, 50001)
    same(compute("angle * share", angle=degrees, share=math.pi / 180.0), np.radians(degrees))
    same(compute("angle * share", angle=degrees, share=180.0 / math.pi), np.degrees(degrees))
    same(compute("angle * share % turn", angle=degrees, share=math.pi / 180.0, turn=2 * math.pi),
         np.mod(np.radians(degrees), 2.0 * math.pi))
    for name, law in (("sine", math.sin), ("cosine", math.cos), ("logarithm", lambda value: math.log(value + 200))):
        given = degrees if name != "logarithm" else degrees + 200
        same(compute(f"{name}(value)", value=given), np.array([law(value) for value in degrees]))


@pytest.mark.parametrize("overrides", (None, {"psl_gwd_dx_factor": 3.0}))
@pytest.mark.parametrize("kind", (np.float32, np.float64))
def test_a_variable_mesh_takes_a_row_a_column(kind, overrides):
    spacing = np.random.default_rng(6).uniform(12e3, 210e3, 30001)
    area = (spacing * spacing).astype(kind)
    same(drag.ladder_index(spacing), old.ladder_index(spacing))
    new, was = drag.column_rows(area[:9000], area, overrides), old.column_rows(area[:9000], area, overrides)
    for name in ("index", "tauamp", "dx_factor"):
        same(getattr(new, name), getattr(was, name))
    assert (new.spacing_ratio, new.mesh_rows, new.per_column_dx_factor) == (
        was.spacing_ratio, was.mesh_rows, was.per_column_dx_factor)
    assert new.receipt()["host_columns_per_row"] == old.rows_of(was)
    assert drag.column_rows(area[:5], np.full(900, 9e8), overrides) is None
    assert drag.column_rows(area[:5], np.zeros(900), overrides) is None


def test_a_kernel_s_table_is_filled_a_field_a_row():
    from gpuwm.core.noahmp_runtime import _FieldRows
    rng = np.random.default_rng(7)
    single, whole = rng.random(5001, np.float32), rng.integers(-3, 1, 5001).astype(np.int32)
    table, want = _FieldRows(np.zeros((4, 5001), np.float32)), np.zeros((5001, 4), np.float32)
    for at, value in ((0, single), (1, whole), (2, 7), (3, np.float32("nan"))):
        table[:, at] = value
        want[:, at] = value
    same(table.rows.T, want)
    out, back = np.full(5001, 9, np.int32), np.full(5001, 9, np.int32)
    table.give(1, out)
    back[...] = want[:, 1]
    same(out, back)

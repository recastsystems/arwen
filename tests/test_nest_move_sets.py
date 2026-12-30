"""What a move asks for as whole sets, each in one call of the library: its grid's arrays, windows compared, windows cut."""
import numpy as np
import pytest

from gpuwm.ingest import host_arrays
from gpuwm.static.lambert import LambertGrid


def _grid(**changes):
    return LambertGrid(**{**dict(ref_lat=39.0, ref_lon=-86.0, truelat1=30.0, truelat2=60.0, stand_lon=-86.0,
                                 dx=3000.0, dy=3000.0, e_we=41, e_sn=38), **changes})


def test_held_arrays_are_the_ones_asked_for_singly(monkeypatch):
    from gpuwm.static import rust_bridge
    if rust_bridge.route("projection arrays") is None:
        pytest.skip("no library")
    single, held = _grid(), _grid()

    def everything(grid):
        named = [getattr(grid, name)() for name in ("latlon_mass", "latlon_u", "latlon_v", "mapfac_m", "mapfac_u", "mapfac_v",
                                                    "coriolis_m", "rotation_m")]
        return [plane for value in named for plane in (value if isinstance(value, tuple) else (value,))] + [
            value for stagger, kinds in ((0, range(7)), (1, range(3)), (2, range(3)))
            for value in grid._rust_arrays(stagger, tuple(kinds))]

    want = everything(single)
    held.hold_arrays()
    for name in ("grid_array", "grid_arrays", "grid_set"):          # nothing goes to the library again
        monkeypatch.setattr(rust_bridge, name, lambda *a, **k: pytest.fail("asked the library again"))
    got = everything(held)
    assert len(got) == len(want) >= 13
    assert all(a.shape == b.shape and a.tobytes() == b.tobytes() for a, b in zip(got, want))
    held._rust_arrays(0, (0,))[0][:] = 0.0                          # what is handed out is the caller's own
    assert held._rust_arrays(0, (0,))[0].tobytes() == want[-13].tobytes()
    held.release_arrays()
    monkeypatch.undo()
    assert held._rust_arrays(0, (0,))[0].tobytes() == want[-13].tobytes()


def test_a_library_without_the_call_holds_nothing(monkeypatch):
    from gpuwm.static import rust_bridge
    if rust_bridge.route("projection arrays") is None:
        pytest.skip("no library")
    grid = _grid()
    monkeypatch.setattr(rust_bridge, "grid_set", lambda *a: None)
    grid.hold_arrays()
    assert "_held_arrays" not in grid.__dict__ and grid.latlon_u()[0].shape == (37, 41)


def _differ(a, b):
    """The NumPy statement of one pair: (more than one step apart, exactly one)."""
    apart = a != b
    if a.dtype.kind != "f":
        return int(apart.sum()), 0
    with np.errstate(over="ignore"):
        near = apart & (np.nextafter(a, b) == b)
    return int((apart & ~near).sum()), int(near.sum())


@pytest.mark.parametrize("dtype", [np.bool_, np.int8, np.uint16, np.int32, np.int64, np.float32, np.float64])
def test_windows_compared_as_numpy_compares_them(dtype):
    rng = np.random.default_rng(5)
    a = (rng.normal(0.0, 3.0, (3, 40, 31)) if np.dtype(dtype).kind == "f" else rng.integers(0, 2, (3, 40, 31))).astype(dtype)
    b = np.zeros((3, 47, 36), dtype)
    b[:, 6:46, 2:33] = a
    if np.dtype(dtype).kind == "f":
        b[0, 10:14, 5:9] = np.nextafter(b[0, 10:14, 5:9], np.array(9.0, dtype))
        b[1, 20, 7:12] += 1
        a[2, 1, 1], b[2, 7, 3] = 0.0, -0.0                            # one number
        a[2, 2, 2] = b[2, 8, 4] = np.nan                              # differs from itself
        a[2, 3, 3], b[2, 9, 5] = np.finfo(dtype).smallest_subnormal, -0.0
        a[2, 4, 4], b[2, 10, 6] = np.finfo(dtype).max, np.inf
    else:
        b[1, 20, 7:12] = ~b[1, 20, 7:12] if dtype is np.bool_ else b[1, 20, 7:12] + 1
    windows = (slice(0, 40), slice(0, 31)), (slice(6, 46), slice(2, 33))
    want = _differ(a, b[:, 6:46, 2:33])
    assert want[0] >= 5
    plane = (a[0], b[0], *windows)
    assert host_arrays.windows_differ([(a, b, *windows), plane, (a, a, windows[0], windows[0])], workers=3) == [
        want, _differ(a[0], b[0, 6:46, 2:33]), _differ(a, a)]


def test_windows_that_do_not_fit_are_refused():
    a = np.zeros((5, 6), np.float32)
    with pytest.raises(ValueError):
        host_arrays.windows_differ([(a, a, (slice(0, 5), slice(0, 6)), (slice(1, 6), slice(0, 6)))])
    with pytest.raises(ValueError):
        host_arrays.crop_fields({"a": a}, slice(0, 6), slice(0, 2))


def test_a_set_of_fields_cut_in_one_call():
    rng = np.random.default_rng(8)
    fields = {f"{kind}{levels}": rng.integers(0, 200, (*levels, 50, 44)).astype(kind)
              for kind in ("f8", "f4", "i4", "i2", "u1", "?") for levels in ((), (3,), (2, 4))}
    fields["strided"] = rng.normal(size=(50, 88))[:, ::2]
    got = host_arrays.crop_fields(fields, slice(7, 40), slice(3, 44), workers=4)
    assert list(got) == list(fields)
    for name, value in fields.items():
        want = value[..., 7:40, 3:44]
        assert got[name].dtype == want.dtype and got[name].flags.owndata and got[name].flags.c_contiguous
        assert np.array_equal(got[name], want), name

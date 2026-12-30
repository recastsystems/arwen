"""CPU contracts for reusing one packed lateral forcing slot across tiles."""

from dataclasses import replace

import numpy as np
import pytest

from gpuwm.ingest import lateral_bc as bc


def _table(start, shape, dtype):
    """Offset, reversed views of immutable strided host slabs."""
    storage = np.arange(2 * np.prod(shape), dtype=dtype) + dtype(start)
    frozen = np.frombuffer(storage.tobytes(), dtype=dtype)
    return frozen[1::2].reshape(shape)[..., ::-1]


def _side(start, shape, dtype, rational):
    values = _table(start, shape, dtype)
    tendency = _table(start + 100, shape, dtype)
    law = None
    if rational:
        law = bc.RationalTimeLaw(_table(start + 200, shape, dtype),
                                 _table(start + 300, shape, dtype))
    return bc.SideBoundary(values, tendency, law)


def _field(start, dtype):
    return bc.FieldBoundary(
        west=_side(start, (2, 3, 4), dtype, False),
        east=_side(start + 1000, (2, 3, 4), dtype, True),
        south=_side(start + 2000, (2, 3, 5), dtype, True),
        north=_side(start + 3000, (2, 3, 5), dtype, False),
    )


def _device_side(side):
    def slot(table):
        return np.full(table.shape, -99, dtype=np.float32)

    law = side.time_law
    return bc._DeviceSideBoundary(
        slot(side.value), slot(side.tendency),
        None if law is None else bc._DeviceRationalTimeLaw(
            slot(law.quadratic), slot(law.denominator_rate)),
    )


def _intervals():
    host = bc.BoundaryInterval(0., 45., {
        "u": _field(10000, np.float32),
        "v": _field(20000, np.float64),
        "qv": _field(30000, np.float32),
    })
    # Neither the source insertion order nor alphabetical order.
    device = {}
    for name in ("v", "qv", "u"):
        f = host.fields[name]
        device[name] = bc._DeviceFieldBoundary(
            _device_side(f.west), _device_side(f.east),
            _device_side(f.south), _device_side(f.north))
    return host, bc._DeviceBoundaryInterval(device)


def _words(host):
    # Spell out the physical layout independently of array_items and the packer.
    tables = []
    for key in ("v", "qv", "u"):
        f = host.fields[key]
        tables.extend((
            f.west.value, f.west.tendency,
            f.east.value, f.east.tendency,
            f.east.time_law.quadratic, f.east.time_law.denominator_rate,
            f.south.value, f.south.tendency,
            f.south.time_law.quadratic, f.south.time_law.denominator_rate,
            f.north.value, f.north.tendency,
        ))
    return np.concatenate([np.asarray(t, np.float32).ravel(order="C").view(np.uint32)
                           for t in tables])


def _guarded(n):
    words = np.full(n + 16, 0xDEADBEEF, dtype=np.uint32)
    return words, words[8:-8].view(np.float32)


def _verify_guards(words):
    assert (words[:8] == 0xDEADBEEF).all()
    assert (words[-8:] == 0xDEADBEEF).all()


def test_pack_mixed_laws_in_attached_order_and_reuse():
    host, device = _intervals()
    assert not host.fields["v"].west.value.flags.c_contiguous
    expected = _words(host)
    storage, dst = _guarded(expected.size)
    bc._pack_tile_interval(dst, device, host)
    np.testing.assert_array_equal(dst.view(np.uint32), expected)
    _verify_guards(storage)

    # Reuse the slab with a zero-stride interior side and changed rational rows.
    qv = _field(40000, np.float64)
    zero = bc.inert_boundary_table(qv.west.value.shape)
    moved = replace(qv, west=bc.SideBoundary(zero, zero))
    updated = replace(host, fields={**host.fields, "qv": moved})
    bc._pack_tile_interval(dst, device, updated)
    np.testing.assert_array_equal(dst.view(np.uint32), _words(updated))
    _verify_guards(storage)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_pack_preserves_host_conversion_words(dtype):
    host, device = _intervals()
    words = np.array([0, 0x80000000, 0x3F7FFFFF, 0x3F800000,
                      0x3F800001, 0x7FC12345, 0xFFC00123, 1], dtype=np.uint32)
    field = host.fields["v"]
    values = np.tile(words.view(np.float32), 3).astype(dtype).reshape(field.west.value.shape)
    if dtype is np.float64:
        # Round to nearest even at a half ULP and round up just above it.
        values.flat[8:10] = [1. + 2.**-24, 1. + 2.**-24 + 2.**-50]
    west = bc.SideBoundary(values, values[..., ::-1])
    host = replace(host, fields={**host.fields, "v": replace(field, west=west)})
    expected = _words(host)
    storage, dst = _guarded(expected.size)
    bc._pack_tile_interval(dst, device, host)
    np.testing.assert_array_equal(dst.view(np.uint32), expected)
    np.testing.assert_array_equal(dst[:8].view(np.uint32), words)
    _verify_guards(storage)


@pytest.mark.parametrize("change", ["value", "tendency", "missing_law", "extra_law"])
def test_pack_rejects_changed_side_layout(change):
    host, device = _intervals()
    field = device.fields["u"]
    if change in ("value", "tendency"):
        # Same total word count, wrong shape.
        side = field.north
        changed = getattr(side, change).swapaxes(0, 1)
        field = replace(field, north=replace(side, **{change: changed}))
    elif change == "missing_law":
        field = replace(field, east=replace(field.east, time_law=None))
    else:
        field = replace(field, west=replace(field.west, time_law=field.east.time_law))
    device = replace(device, fields={**device.fields, "u": field})
    storage, dst = _guarded(_words(host).size)
    with pytest.raises(RuntimeError):
        bc._pack_tile_interval(dst, device, host)
    _verify_guards(storage)

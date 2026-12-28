"""Retaining the interior must reproduce even non-finite words on the two faces."""
from types import SimpleNamespace

import numpy as np
import pytest

from tilestream import gather, spec


@pytest.mark.parametrize("kind", ["mass", "u", "v", "w"])
@pytest.mark.parametrize("xy", [(226, 369), (451, 185)])
def test_clamped_retained_words(monkeypatch, kind, xy):
    k = 'state/' + kind
    x, y = xy
    windows = spec.plan_tiles(451, 369, x, y, 16, False, balance_edges=True)
    assert len(windows) == 2
    shape = (3, 369 + (kind == 'v'), 451 + (kind == 'u'))
    source = np.arange(np.prod(shape), dtype='u4').reshape(shape)
    source.flat[::11] = 0x80000000
    source.flat[::13] = 0x7fc00037
    source.flat[::17] = 0x7f800000
    source.flat[::19] = 0x1
    monkeypatch.setattr(gather, '_runtime', lambda: SimpleNamespace(memcpyHostToDevice=1))
    monkeypatch.setattr(gather._DeviceWindows, 'build', lambda _: None)
    monkeypatch.setattr(gather._HostBatch, 'build', lambda _: None)
    for w in windows:
        ny, nx = w.cny + (kind == 'v'), w.cnx + (kind == 'u')
        expected = source[:, w.cj0:w.cj0+ny, w.ci0:w.ci0+nx]
        actual = np.full_like(expected, 0xffffffff)
        block = gather._FieldCopy(k, kind, 4, 1, shape, actual.shape, w.cj0,
                                  w.ci0, 0, 0, ny, nx, 3)
        p = gather.TilePlan('gather', w, [block], 'sig', (k,))
        assert gather._halo_inputs(p, {k: source}, {k: actual}, frozenset()) is p
        slim = gather._halo_inputs(p, {k: source}, {k: actual}, frozenset((k,)))
        assert slim.nbytes < p.nbytes
        owned = (slice(None), *w.interior_in_tile('mass' if kind == 'w' else kind))
        actual[owned] = expected[owned]
        assert slim.nbytes + actual[owned].nbytes == p.nbytes
        for op in slim.copies:
            width = op.w_bytes//4
            a, b = op.dst_x//4, op.src_x//4
            actual[:, op.dst_y:op.dst_y+op.height, a:a+width] = source[
                :, op.src_y:op.src_y+op.height, b:b+width]
        np.testing.assert_array_equal(actual, expected)


def test_aliased_slots_never_retain_input():
    from tilestream.driver import _independent_fields
    r = np.zeros(64, dtype=np.float32)
    clean = np.zeros_like(r)
    a = {"state/u": r[4:8], "state/v": r[8:11], "state/w": clean}
    b = {"fields/zero": r[:10]}
    active = _independent_fields([a, b], host=True)
    assert "state/u" not in active and "state/v" not in active
    assert "state/w" in active
    assert "fields/zero" not in active
    assert not _independent_fields([{"state/u": r[::2]}], host=True)

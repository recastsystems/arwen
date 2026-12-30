"""CPU checks for physical host rows with logical WRF array extents."""
import io
from types import SimpleNamespace

import numpy as np
import pytest

from tilestream import host_rows, spec


def _aligned(shape, dtype):
    size = int(np.prod(shape)) * np.dtype(dtype).itemsize
    raw = np.empty(size + 64, np.uint8)
    start = -raw.ctypes.data % 64
    return raw[start:start + size].view(dtype).reshape(shape)


@pytest.mark.parametrize('nx,tx,ty,halo,cx,cy', [
    (700, 234, 315, 18, 260, 333),
    (700, 175, 158, 18, 210, 185)])
def test_balanced_writeback(nx, tx, ty, halo, cx, cy):
    kw = dict(halo=halo, periodic=False, balance_edges=True)
    base = spec.plan_tiles(nx, 630, tx, ty, **kw)
    tiles = spec.plan_tiles(nx, 630, tx, ty, align_writeback=True, **kw)
    assert len(tiles) == len(base)
    assert {(t.cnx, t.cny) for t in tiles} == {(cx, cy)}
    spec.validate_plan(tiles, 630, nx)
    for t in tiles:
        assert t.i0 % 16 == 0 and (t.i1 == nx or t.i1 % 16 == 0)
        if t.i0:
            assert t.halo_left >= halo
        if t.i1 != nx:
            assert t.halo_right >= halo


@pytest.mark.parametrize('nx', [201, 450, 699, 700, 701, 704, 750, 924, 1200, 1799])
@pytest.mark.parametrize('halo', [0, 16, 18, 26])
def test_aligned_window_covers_all_interiors(nx, halo):
    for requested in range(1, 14):
        tx = -(-nx // requested)
        count = -(-nx // tx)
        w = spec.aligned_window_x(nx, count, halo)
        tiles = spec.plan_tiles(nx, 151, tx, 151, halo, False,
                                balance_edges=True, align_writeback=True)
        assert len(tiles) == count
        assert [t.i0 for t in tiles] + [nx] == [0] + [t.i1 for t in tiles]
        for t in tiles:
            assert t.cnx == w
            assert 0 <= t.ci0 <= t.i0 < t.i1 <= t.ci0 + w <= nx
            assert not t.i0 or t.halo_left >= halo
            assert t.i1 == nx or t.halo_right >= halo


@pytest.mark.parametrize('dtype', ['u1','u2','i4','f4','f8'])
@pytest.mark.parametrize('x', [699,700,701,704])
def test_pitch_not_in_output_or_aliases(x, dtype):
    shape = (2, 3, 11, x)
    physical = host_rows.backing_shape(shape, dtype, 11, x)
    dense = _aligned(physical, dtype)
    dense.fill(91)
    view = host_rows.logical(dense, shape)
    assert type(view) is np.ndarray and view.shape == shape
    if view.itemsize >= 4 and x != 704:
        assert host_rows.pitched(view)
        assert not host_rows.pitched(view[..., :-1])
        assert not host_rows.pitched(view[..., ::-1])
        assert view.strides[-2] % 64 == 0
    else:
        assert view is dense
    raw = np.arange(view.size, dtype=np.uint64).astype(dtype).reshape(shape)
    if np.issubdtype(raw.dtype, np.floating):
        raw.ravel()[:4] = [-0., np.nan, np.inf, -np.inf]
    np.copyto(view, raw)
    assert (dense[..., x:] == 91).all()
    assert raw.tobytes() == view.tobytes()
    files = [io.BytesIO(), io.BytesIO()]
    for fh, a in zip(files, (raw, view)):
        np.save(fh, a, allow_pickle=False)
    assert files[0].getvalue() == files[1].getvalue()


def test_unaligned_storage_keeps_exact_width():
    shape = (5, 700)
    backing = _aligned((3520 + 1,), np.float32)[1:].reshape(5, 704)
    a = host_rows.logical(backing, shape)
    assert a.shape == shape and a.flags.c_contiguous
    assert not host_rows.pitched(a)


class _Runtime:
    memcpyHostToDevice, memcpyDeviceToHost = 1, 2

    @staticmethod
    def memcpy2DAsync(dst, dp, src, sp, width, count, kind, stream):
        import ctypes
        for i in range(count):
            ctypes.memmove(dst + dp*i, src + sp*i, width)


def _device(a):
    return SimpleNamespace(data=SimpleNamespace(ptr=a.ctypes.data), shape=a.shape,
                           dtype=a.dtype, flags=a.flags, size=a.size, ndim=a.ndim,
                           nbytes=a.nbytes)


def _host():
    raw = _aligned((3, 15, 32), np.float32)
    raw.fill(-123.)
    a = host_rows.logical(raw, (3, 15, 29))
    a[:] = np.arange(a.size).reshape(a.shape)
    return a, raw


def test_slab_download_skips_padding():
    from gpuwm.ingest.prepared_store import _download_to_store
    a, raw = _host()
    expected = a.copy()
    slab = a[:, 3:8].copy() + 99
    expected[:, 3:8] = slab
    assert _download_to_store(_Runtime, SimpleNamespace(ptr=5), a, _device(slab), 3, 5)
    assert a.tobytes() == expected.tobytes()
    assert np.all(raw[..., 29:] == -123.)


@pytest.mark.parametrize("rank", [2, 3])
def test_cached_slab_upload_skips_padding(rank):
    from gpuwm.ingest.prepared_store import _upload_rows
    a, _ = _host()
    slab = a[:, 3:8] if rank == 3 else a[0, 3:8]
    dst = np.empty(slab.shape, slab.dtype)
    _upload_rows(_Runtime, SimpleNamespace(ptr=6), _device(dst), slab)
    assert slab.tobytes() == dst.tobytes()


def test_resident_store_download_skips_padding(monkeypatch):
    import sys
    a, raw = _host()
    src = a.copy() + 29
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(
        cuda=SimpleNamespace(runtime=_Runtime)))
    host_rows.download(_device(src), a, SimpleNamespace(ptr=10))
    assert a.tobytes() == src.tobytes()
    assert np.all(raw[..., 29:] == -123.)


def test_measurement_transfers_logical_words():
    from tilestream.hoststore import _measure_upload
    a, _ = _host()
    dst = np.zeros(a.shape, a.dtype)
    _measure_upload(_Runtime, dst.ctypes.data, a, 1, 76)
    assert dst.tobytes() == a.tobytes()


def test_mapped_spotting_memory_covers_last_row(monkeypatch):
    import sys
    from tilestream import gather, sfire_spotting
    a, raw = _host()
    pointer = a.ctypes.data
    rt = SimpleNamespace(pointerGetAttributes=lambda p: {"devicePointer": p})
    cuda = SimpleNamespace(runtime=rt, UnownedMemory=lambda p, n, a, device_id: n,
                           Device=lambda: SimpleNamespace(id=0),
                           MemoryPointer=lambda span, offset: span)
    cp = SimpleNamespace(cuda=cuda, ndarray=lambda shape, dtype, size, strides: (size, strides))
    monkeypatch.setitem(sys.modules, "cupy", cp)
    monkeypatch.setattr(gather, "array_pointer", lambda a: a.ctypes.data)
    monkeypatch.setattr(gather, "is_pinned", lambda a: True)
    monkeypatch.setattr(gather, "is_device_array", lambda a: False)
    size, strides = sfire_spotting.mapped_host_array(a)
    assert size == raw.nbytes > a.nbytes and strides == a.strides
    assert pointer + size >= a[-1,-1,-1:].ctypes.data + 4


def test_live_span_credits_padding_once():
    from gpuwm.core.devices_memory import priced_host_live_bytes
    a, raw = _host()
    got = priced_host_live_bytes({"a": a, "alias": a}, {"b": a})
    assert got["host_store_bytes"] == raw.nbytes
    assert priced_host_live_bytes({"a": a[:, :, 1:]}, {})["host_store_bytes"] == 0


def test_reuse_and_zero_word_scan_ignore_padding():
    from tilestream import driver, physics_inventory
    a, raw = _host()
    name = next(iter(driver._RETAINED_PROGNOSTICS))
    assert name in driver._independent_fields([{name: a}], host=True)
    a.fill(0)
    assert physics_inventory._all_zero_words({name: a}, (name,))
    assert np.all(raw[..., 29:] == -123.)
    a[-1, -1, -1] = -0.
    assert not physics_inventory._all_zero_words({name: a}, (name,))


def test_grouped_store_aligns_after_small_field():
    from gpuwm.ingest.prepared_store import _allocate_pinned_fields
    fields = list(_allocate_pinned_fields(
        [((3,), np.byte), ((7, 32), np.float32)], _aligned))
    assert fields[-1].ctypes.data % 64 == 0


def test_aligned_written_arrays_ignore_padding_when_saved():
    from tilestream import spec
    tiles = spec.plan_tiles(700, 630, 234, 315, 18, False,
                            balance_edges=True, align_writeback=True)
    store = host_rows.logical(_aligned((630,704),np.uint32),(630,700))
    store.base.base.fill(0xDEAD)
    expected = np.arange(store.size, dtype=np.uint32).reshape(store.shape)
    for t in tiles:
        tile = np.empty((t.cny,t.cnx),np.uint32)
        t.apply_gather(expected, tile, "mass")
        t.apply_scatter(tile, store, "mass")
    assert store.tobytes() == expected.tobytes()
    assert np.all(store.base.base[:, 700:] == 0xDEAD)

"""The prepared-store fast copy has the same row and seam contract."""
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.ingest import host_arrays, prepared_store as loader


class _Runtime:
    memcpyHostToDevice, memcpyDeviceToHost = 1, 2

    def __init__(self, source, target):
        self.source, self.target = source, target

    def memcpy2DAsync(self, dst, dp, src, sp, width, count, kind, stream):
        source, target = self.source, self.target
        assert stream == 4
        assert kind in (1, 2)
        source = source.view("u1").ravel()
        target = target.view("u1").ravel()
        for _ in range(count):
            j, i = dst - target.ctypes.data, src - source.ctypes.data
            assert 0 <= j <= target.size - width
            assert 0 <= i <= source.size - width
            target[j:j + width] = source[i:i + width]
            src += sp
            dst += dp


def _device(arr):
    return SimpleNamespace(data=SimpleNamespace(ptr=arr.ctypes.data), nbytes=arr.nbytes,
                           shape=arr.shape, ndim=arr.ndim, size=arr.size,
                           dtype=arr.dtype, flags=arr.flags)


@pytest.mark.parametrize('dims', [(), (3,), (3, 2)])
@pytest.mark.parametrize('dtype', [np.float32, np.float64, np.uint8])
def test_pitched_dma_preserves_every_word(dims, dtype):
    stream = SimpleNamespace(ptr=4)
    store = np.zeros((*dims, 19, 13), dtype=dtype)
    slab = np.zeros((*dims, 7, 13), dtype=dtype)
    rng = np.random.default_rng(404)
    slab.view("u1").reshape(-1)[:] = rng.integers(0, 256, size=slab.nbytes, dtype=np.uint8)
    expected = store.copy()
    expected[..., 11:18, :] = slab
    rt = _Runtime(slab, store)
    assert loader._download_to_store(rt, stream, store, _device(slab), 11, 7)
    assert store.tobytes() == expected.tobytes()
    assert not loader._download_to_store(rt, stream, store, _device(slab), 11, 6)
    assert not loader._download_to_store(rt, stream, store, _device(slab), 13, 7)
    if slab.ndim <= 3:
        target = np.zeros_like(slab)
        loader._upload_rows(_Runtime(store, target), stream, _device(target), store[..., 11:18, :])
        assert target.tobytes() == slab.tobytes()


def test_groups_pack_exact_bytes_with_alignment():
    allocations = []
    def alloc(shape, dtype):
        block = np.zeros(shape, dtype=dtype)
        allocations.append(block.nbytes)
        return block

    requests = [((2, 4), np.float32), ((3, 3), np.uint8),
                ((2, 4), np.float64), ((4, 4), np.int32)]
    result = list(loader._allocate_pinned_fields(requests, alloc, block_limit=100))
    assert allocations == [41, 64, 64]
    assert sum(allocations) == sum(a.nbytes for a in result)
    for i, (value, (shape, dtype)) in enumerate(zip(result, requests)):
        assert value.flags.aligned and value.flags.c_contiguous
        assert not value.any()
        assert value.shape == shape and value.dtype == dtype
        value.fill(i + 1)
    assert all((entry == i + 1).all() for i, entry in enumerate(result))


def test_verified_state_stages_only_unconsumed_rows(tmp_path, monkeypatch):
    from tilestream import hoststore
    from gpuwm.ingest import prepared_cache, prepared_writer
    from test_prepared_cache import _fixture

    initial, met, boundaries = _fixture()
    path, identity = tmp_path / "sealed", {"source": "test"}
    prepared_cache.write_prepared_cache(path, identity=identity, initial_result=initial,
                                        met=met, boundaries=boundaries)
    reader = prepared_cache.PreparedCacheReader(path, expected_identity=identity)
    checked = loader._CachePayload(reader)
    matching = checked["state/u"]
    ny = matching.shape[-2]
    dst = np.full_like(matching, -13.)
    first_bytes = dst[..., :1, :].tobytes()
    store = {"state/u": dst}
    monkeypatch.setattr(hoststore, "owning_block", lambda x: object() if x is dst else None)
    monkeypatch.setattr(prepared_writer, "hash_arrays", lambda *a, **kw: pytest.fail("second digest"))
    monkeypatch.setattr(reader, "read_array", lambda key: pytest.fail("second read"))
    assert loader._stage_prognostics(checked, ["u", "v"], store, 1, ny) == {"u"}
    assert dst[..., :1, :].tobytes() == first_bytes
    assert dst[..., 1:, :].tobytes() == matching[..., 1:, :].tobytes()
    assert not np.shares_memory(dst, matching)
    dst.fill(0.)
    assert loader._stage_prognostics(checked, ["u"], store, 1, ny - 1) == set()
    assert not dst.any()

    copy = host_arrays.put
    def changed(*args, **kw):
        result = copy(*args, **kw)
        with (path / reader.arrays["state/u"]["file"]).open("r+b") as handle:
            handle.seek(-1, 2)
            byte = handle.read(1)
            handle.seek(-1, 2)
            handle.write(bytes([byte[0] ^ 1]))
        return result
    monkeypatch.setattr(host_arrays, "put", changed)
    with pytest.raises(prepared_cache.PreparedCacheCorruptError, match="changed during mapped use"):
        loader._stage_prognostics(checked, ["u"], store, 1, ny)

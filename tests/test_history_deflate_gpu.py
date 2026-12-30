"""Check complete zlib streams against a padded byte shuffle."""

from itertools import product
from math import prod
import zlib

import numpy as np
import pytest

from gpuwm.io.history_deflate import BLOCK_BYTES, chunk_extents, deflate_frame


try:
    import cupy as cp
except ImportError:
    cp = None


def _has_card():
    if cp is None:
        return False
    try:
        return cp.cuda.runtime.getDeviceCount() > 0
    except cp.cuda.runtime.CUDARuntimeError:
        return False


pytestmark = pytest.mark.skipif(not _has_card(), reason="requires a CUDA device and CuPy")


def _random(shape, seed=492):
    words = np.random.default_rng(seed).integers(0, 1 << 32, shape, dtype=np.uint32)
    return words.view(np.float32)


def _unshuffle(raw):
    return raw.reshape(4, -1).T.copy().view(np.int32).reshape(-1, 1, 1)


def _reference(a, extent, origin):
    tile = np.zeros(extent, dtype=np.uint32)
    part = a.view(np.uint32)[tuple(slice(o, o + c) for o, c in zip(origin, extent))]
    tile[tuple(slice(d) for d in part.shape)] = part
    return tile.view(np.uint8).reshape(-1, 4).T.tobytes()


def _check(fields, frame, stream=None):
    arrays = frame.data if isinstance(frame.data, list) else [frame.data]
    assert all(a.dtype == cp.uint8 and a.ndim == 1 for a in arrays)
    buffers = [a.get(stream=stream).tobytes() for a in arrays]
    positions = [0] * len(buffers)
    assert len(frame.chunks) == len(fields)
    raw = 0
    streams = []
    for a, chunks in zip(fields, frame.chunks):
        extent = chunk_extents(a.shape, 4)
        origins = product(*(range(0, d, c) for d, c in zip(a.shape, extent)))
        assert [entry[0] for entry in chunks] == list(origins)
        for origin, index, offset, size in chunks:
            assert 0 <= index < len(buffers)
            assert offset == positions[index]
            positions[index] += size
            stream_bytes = buffers[index][offset:offset + size]
            assert len(stream_bytes) == size
            expected = _reference(a, extent, origin)
            decoder = zlib.decompressobj()
            decoded = decoder.decompress(stream_bytes)
            assert decoder.eof and not decoder.unused_data and not decoder.unconsumed_tail
            assert decoded == expected, (a.shape, origin)
            assert int.from_bytes(stream_bytes[-4:], "big") == zlib.adler32(expected)
            raw += len(expected)
            streams.append(stream_bytes)
    assert positions == [len(b) for b in buffers]
    assert frame.raw_bytes == raw
    assert frame.stored_bytes == sum(positions)
    return streams


def _roundtrip(*fields, **kwargs):
    arrays = [cp.asarray(a) for a in fields]
    frame = deflate_frame(arrays, **kwargs)
    return _check(fields, frame)


def test_extents():
    assert chunk_extents((), 4) == ()
    assert chunk_extents((0, 5), 4) == (1, 5)
    assert chunk_extents((50, 714, 1164), 4) == (50, 128, 128)
    assert chunk_extents((714, 1164), 4) == (714, 1024)
    assert chunk_extents((13_450_000, 59, 12), 4) == (2730, 32, 12)
    assert chunk_extents((40_350_000,), 8) == (1 << 19,)


def test_mixed_frame():
    words = np.array([0, 0x80000000, 1, 0x80000001, 0x007fffff, 0x7f800000,
                      0xff800000, 0x7fc00001, 0x7f800123, 0xffcabcde], np.uint32)
    special = np.resize(words, (37, 511)).view(np.float32)
    islands = np.zeros((9, 137, 163), np.float32)
    islands[2:7, 29:51, 64:82] = _random((5, 22, 18))
    islands[:, 92:121, 100:144] = -15.75
    fields = [np.zeros((1, 1), np.float32), _random((3, 5)), special, islands,
              _random((31, 367)).view(np.int32)]
    fields += [np.full((19, 33), i, np.int32) for i in range(33)]
    _roundtrip(*fields)


def test_where_no_memory_can_be_page_locked(monkeypatch):
    """A container may lock none: the chunk list goes through ordinary memory and the streams are the same."""
    from gpuwm.io import history_deflate
    fields = [_random((5, 210, 300)), np.full((700, 1100), 3.5, np.float32)]
    locked = _roundtrip(*fields, scratch_bytes=16 << 20)
    monkeypatch.setattr(history_deflate, "_table", lambda cp, nbytes: np.empty(nbytes, np.uint8))
    assert _roundtrip(*fields, scratch_bytes=16 << 20) == locked


def test_constant_blocks():
    shape = (256, 256)
    zero, constant = _roundtrip(np.zeros(shape, np.int32), np.full(shape, -22.75, np.float32))
    for stream in (zero, constant):
        assert len(stream) < 80 * (4 * prod(shape) // BLOCK_BYTES)
        assert (stream[2] >> 1) & 3 == 2


def test_stored_and_fixed():
    noise, tiny = _roundtrip(_random((256, 256)), np.zeros((1, 1), np.int32))
    assert noise[2] & 7 == 0
    assert int.from_bytes(noise[3:5], "little") == BLOCK_BYTES
    assert tiny[2] & 7 == 3


@pytest.mark.parametrize("delta", [-1, 0, 1])
def test_borders(delta):
    # A column keeps the byte count independent of horizontal tiling.
    _roundtrip(_random((BLOCK_BYTES // 4 + delta, 1, 1)),
               _random((1024 + delta, 1024 + delta)),
               np.full((64, 128 + delta, 128 + delta), -901, np.int32))


def test_split_leading_axis():
    shape = (1025, 32, 32)
    assert chunk_extents(shape, 4) == (1024, 32, 32)
    _roundtrip(_random(shape))


def test_skewed_counts():
    counts = [1, 2]
    while sum(counts) + counts[-1] + counts[-2] <= BLOCK_BYTES:
        counts.append(counts[-1] + counts[-2])
    counts[-1] += BLOCK_BYTES - sum(counts)
    # Put the largest group first and avoid runs, including between stripes.
    values = np.repeat(np.arange(len(counts), dtype=np.uint8), counts[::-1])
    raw = np.empty_like(values)
    raw[::2], raw[1::2] = np.split(values, 2)
    assert not np.any(raw[1:] == raw[:-1])
    (stream,) = _roundtrip(_unshuffle(raw))
    assert stream[2] & 7 == 5


def test_run_boundaries():
    lengths = np.arange(1, 522)
    raw = np.repeat((lengths % 251).astype(np.uint8), lengths)
    raw = np.pad(raw, (0, -len(raw) % 4))
    _roundtrip(_unshuffle(raw))


def test_batches_and_stream_order():
    fields = [_random((128, 1025)), _random((64, 271)).view(np.int32), _random((3, 5))]
    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        arrays = [cp.asarray(a) for a in fields]
    frame = deflate_frame(arrays, stream=stream, scratch_bytes=128 << 10)
    assert isinstance(frame.data, list) and len(frame.data) > 1
    with stream:
        for a in arrays:
            a.fill(0)
    _check(fields, frame, stream)
    with stream:
        frame = deflate_frame(arrays)
    _check([np.zeros_like(a) for a in fields], frame, stream)


def test_volume():
    k, y, x = np.ogrid[:49, :369, :450]
    a = (280 + 0.125 * k + 3 * np.sin(y / 71) + np.cos(x / 97)).astype(np.float32)
    assert chunk_extents(a.shape, 4) == (49, 128, 128)
    arrays = [cp.asarray(a)]
    _check([a], deflate_frame(arrays))
    start, stop = cp.cuda.Event(), cp.cuda.Event()
    start.record()
    frame = deflate_frame(arrays)
    stop.record()
    stop.synchronize()
    elapsed = cp.cuda.get_elapsed_time(start, stop)
    _check([a], frame)
    print(f"49 x 369 x 450  stored/padded {frame.stored_bytes / frame.raw_bytes:.4f}"
          f"  stored/input {frame.stored_bytes / a.nbytes:.4f}  {elapsed:.3f} ms")


def test_memory_given_by_the_caller():
    """Work memory and output outside the pool: the same bytes, and a refusal ends the call."""
    fields = [cp.asarray(_random(shape)) for shape in ((3, 70, 90), (70, 90))]
    sizes = []

    def driver(size):
        sizes.append(size)
        return cp.ndarray((size,), cp.uint8, memptr=cp.cuda.MemoryPointer(cp.cuda.Memory(size), 0))
    pool = deflate_frame(fields)
    given = deflate_frame(fields, allocate=driver, work_memory=driver)
    assert len(sizes) == 2 and given.chunks == pool.chunks
    assert cp.array_equal(given.data, pool.data)
    assert deflate_frame(fields, allocate=driver, work_memory=lambda size: None) is None
    assert deflate_frame(fields, allocate=lambda size: None, work_memory=driver) is None

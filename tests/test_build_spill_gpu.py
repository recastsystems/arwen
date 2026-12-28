"""A build that overflows the card's pool, on a card (gpuwm.core.build_spill)."""
from __future__ import annotations

import gc
import threading

import cupy as cp
import numpy as np
import pytest

from gpuwm.core.build_spill import BuildSpill


pytestmark = pytest.mark.gpu


MIB = 1 << 20


def _work(fields):
    """Kernels, reductions, scatter, sort and copies, as a build mixes them."""
    a = [cp.asarray(f) for f in fields]
    total = sum(a[1:], a[0].copy())
    b = cp.exp(-cp.abs(total))
    b[:, 1:-1] += 0.25 * (total[:, 2:] - total[:, :-2])
    c = cp.cumsum(b, axis=0)
    bins = cp.zeros(64, cp.float32)
    cp.add.at(bins, (cp.arange(c.size) % 64), cp.floor(c.ravel() * 8))
    kernel = cp.RawKernel(
        'extern "C" __global__ void k(const float* x, float* y, int n) {'
        "int i = blockIdx.x * blockDim.x + threadIdx.x;"
        "if (i < n) y[i] = sqrtf(fabsf(x[i])) + x[(i + 7) % n]; }", "k")
    out = cp.empty_like(c)
    kernel((c.size // 256 + 1,), (256,), (c, out, np.int32(c.size)))
    return [x.get() for x in (total, b, c, bins, out, cp.sort(out.ravel()),
                              cp.stack([out.sum(), out.max()]))]


@pytest.fixture
def small_card():
    """A card whose pool may hold 32 MiB more than it does."""
    pool = cp.get_default_memory_pool()
    pool.free_all_blocks()
    before = pool.get_limit()
    pool.set_limit(size=pool.total_bytes() + 32 * MIB)
    yield
    pool.set_limit(size=before)


def test_a_spilled_build_is_the_cards_to_the_bit(small_card):
    pool = cp.get_default_memory_pool()
    limit = pool.get_limit()
    rng = np.random.default_rng(3)
    fields = [rng.standard_normal((16, 256, 512), dtype=np.float32)
              for _ in range(12)]
    pool.set_limit(size=0)
    want = _work(fields)
    pool.free_all_blocks()
    pool.set_limit(size=limit)
    spill = BuildSpill().open()
    got = _work(fields)
    assert spill.spilled and spill.host_peak >= 64 * MIB
    assert spill.card_peak <= limit
    report = spill.settle()
    assert report["moved_to_card_bytes"] == report["left_in_host_bytes"] == 0
    assert spill.host.total_bytes() == 0 and not spill.blocks
    for a, b in zip(want, got, strict=True):
        assert a.tobytes() == b.tobytes()


def test_a_freed_block_is_not_overwritten_under_a_queued_kernel(small_card):
    n = 4 << 20
    slow = cp.RawKernel(
        'extern "C" __global__ void slow(const float* x, float* y, int n) {'
        "int i = blockIdx.x * blockDim.x + threadIdx.x; float a = 0.f;"
        "for (int k = 0; k < 60000; k++) a = sinf(a + k);"
        "if (i < n) y[i] = x[i] + 1.f + a * 0.f; }", "slow")
    spill = BuildSpill().open()
    hold = cp.zeros(32 * MIB, cp.uint8)
    source, out = cp.ones(n, cp.float32), cp.zeros(n, cp.float32)
    address = source.data.ptr
    slow((n // 256 + 1,), (256,), (source, out, np.int32(n)))
    del source
    reused = cp.asarray(np.full(n, 50, np.float32))
    assert reused.data.ptr == address and spill.spilled
    assert bool((out.get() == 2).all()) and bool((reused == 50).all())
    del hold, out, reused
    spill.settle()


def test_what_outlives_the_build_is_moved_to_the_card(small_card):
    pool = cp.get_default_memory_pool()
    spill = BuildSpill().open()
    hold = cp.zeros(32 * MIB, cp.uint8)
    values = np.arange(3 << 20, dtype=np.float32).reshape(3, 1024, 1024)
    table = cp.asarray(values)
    views = {"row": table[1:, ::2, 3], "fortran": cp.asfortranarray(table[0]),
             "scalar": table[2, 5, 7]}
    flags = {k: str(v.flags) for k, v in views.items()}
    wants = {k: v.get() for k, v in views.items()}
    strides = {k: v.strides for k, v in views.items()}
    del hold
    gc.collect()
    pool.free_all_blocks()
    pool.set_limit(size=pool.total_bytes() + 64 * MIB)
    report = spill.settle()
    assert report["moved_to_card_bytes"] >= values.nbytes
    assert report["left_in_host_bytes"] == 0 and spill.host.total_bytes() == 0
    assert table.get().tobytes() == values.tobytes()
    assert views["row"].data.ptr - table.data.ptr == 4 * (1024 * 1024 + 3)
    for name, view in views.items():
        attributes = cp.cuda.runtime.pointerGetAttributes(view.data.ptr)
        assert int(attributes.type) == 2, "device memory"
        assert view.get().tobytes() == wants[name].tobytes()
        assert view.strides == strides[name] and str(view.flags) == flags[name]


def test_an_empty_view_and_a_process_table_do_not_keep_a_build_in_host_memory(small_card):
    from gpuwm.core import thompson_f32

    spill = BuildSpill().open()
    hold = cp.zeros(32 * MIB, cp.uint8)
    values = np.arange(1 << 20, dtype=np.float64)
    table = cp.asarray(values)
    copy = thompson_f32._binary32_table(table)
    assert spill.spilled and int(cp.cuda.runtime.pointerGetAttributes(copy.data.ptr).type) == 1
    empty = cp.zeros(4 * MIB, cp.uint8)[:0]
    del hold
    gc.collect()
    pool = cp.get_default_memory_pool()
    pool.free_all_blocks()
    pool.set_limit(size=pool.total_bytes() + 64 * MIB)
    assert spill.settle()["left_in_host_bytes"] == 0
    # The kept entry is found by address, so the next launch makes its copy on the card.
    again = thompson_f32._binary32_table(table)
    assert again.get().tobytes() == values.astype(np.float32).tobytes()
    assert int(cp.cuda.runtime.pointerGetAttributes(again.data.ptr).type) == 2
    assert empty.size == 0
    thompson_f32.release_tables()


def test_a_host_store_takes_the_bytes_it_was_priced_at():
    """CuPy's pinned pool would round this field from 84 to 128 MiB."""
    from tilestream.driver import _gather
    from tilestream.hoststore import alloc_pinned_array, pinned_ledger

    before = pinned_ledger()["total_bytes"]
    field = cp.zeros((50, 630, 699), cp.float32)
    copy = _gather.pinned_copy(field, alloc_pinned_array)
    assert pinned_ledger()["total_bytes"] - before == field.nbytes
    assert _gather.is_pinned(copy)


def test_a_worker_threads_allocations_are_covered(small_card):
    spill = BuildSpill().open()
    seen = []

    def work():
        with cp.cuda.Stream(non_blocking=True) as stream:
            x = cp.ones((3, 8 * MIB), cp.float32)
            seen.append(float((x * 2).sum()))
            stream.synchronize()

    thread = threading.Thread(target=work)
    thread.start()
    thread.join()
    assert seen == [48.0 * MIB] and spill.spilled
    spill.settle()

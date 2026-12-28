"""Allocation-only fallbacks keep the same shape, stream and host words."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.core.optional_pinned import download_buffer
from gpuwm.io import checkpoint_staging


class _CUDAError(RuntimeError):
    def __init__(self, status):
        self.status = status


class _Field:
    __cuda_array_interface__ = {}
    device = SimpleNamespace(id=0)

    def __init__(self):
        self.words = np.array([0, 0x80000000, 0x7fc12345, 0x3f800000], np.uint32).view('f')
        self.shape, self.size, self.dtype = self.words.shape, self.words.size, self.words.dtype
        self.nbytes, self.flags = self.words.nbytes, self.words.flags
        self.calls = []

    def reshape(self, shape):
        assert shape == self.shape
        return self

    def get(self, out=None, stream=None, blocking=True):
        self.calls.append((stream, blocking))
        if out is None:
            return self.words.copy()
        out[...] = self.words
        return out


@pytest.fixture
def shim(monkeypatch):
    def refused(size):
        raise _CUDAError(2)

    stream = object()
    runtime = SimpleNamespace(CUDARuntimeError=_CUDAError, getDevice=lambda: 0)
    cp = SimpleNamespace(ndarray=_Field, asarray=lambda a: a, ascontiguousarray=lambda a: a,
                         cuda=SimpleNamespace(alloc_pinned_memory=refused, runtime=runtime))
    monkeypatch.setitem(sys.modules, 'cupy', cp)
    monkeypatch.setattr(checkpoint_staging, '_warned', False)
    return cp, stream


def test_pageable_zero_dimensional_history_keeps_shape(shim):
    cp, _ = shim
    owner, host = download_buffer(cp, (), np.float32, 'test')
    assert owner is None and host.flags.owndata and host.shape == ()
    cp.cuda.alloc_pinned_memory = bytearray
    owner, host = download_buffer(cp, (4,), np.uint32, 'test')
    assert owner is host.base and not host.flags.owndata


def test_parent_strip_owns_copy_before_the_next_step(shim):
    from gpuwm.parent_strip import _Writer
    source = _Field()
    calls = []
    writer = object.__new__(_Writer)
    writer.stream = object()
    writer.stride, writer.next_step, writer.pending = 3, 9, []
    writer.pool = SimpleNamespace(submit=lambda *args: calls.append(args))
    writer.submit(source, 9)
    _, ready, host, step = calls[0]
    assert source.calls == [(None, True)] and ready is None and step == 9
    assert host.tobytes() == source.words.tobytes()
    source.words.fill(0)
    assert host[-1] == 1 and writer.next_step == 12


def test_async_domain_history_blocks_only_on_pageable_copy(shim):
    from gpuwm.io.wrfout import AsyncDomainWrfoutWriter
    cp, stream = shim
    writer = SimpleNamespace(stream=stream)
    field = _Field()
    for pinned in (False, True):
        if pinned:
            cp.cuda.alloc_pinned_memory = bytearray
        devices, pins = [], []
        host = AsyncDomainWrfoutWriter._host_or_staged(writer, field, devices, pins)
        assert host.tobytes() == field.words.tobytes()
        assert field.calls[-1] == (stream, not pinned)
        assert devices == [field] and bool(pins[0] is not None) == pinned


def test_snapshot_recovers_only_allocation_failures(shim):
    from gpuwm.io.host_snapshot import snapshot_arrays
    cp, _ = shim
    field = _Field()
    with pytest.warns(RuntimeWarning, match='complete pageable copies'):
        assert snapshot_arrays({'x': field})['x'].tobytes() == field.words.tobytes()
    def fault(n):
        raise _CUDAError(700)
    cp.cuda.alloc_pinned_memory = fault
    with pytest.raises(_CUDAError) as caught:
        snapshot_arrays({'x': field})
    assert caught.value.status == 700


def test_cfl_fallback_reuses_pageable_storage_on_the_correct_device(monkeypatch):
    from gpuwm.core import dycore
    bank = {}
    cp = SimpleNamespace(cuda=SimpleNamespace(
        alloc_pinned_memory=lambda _: (_ for _ in ()).throw(MemoryError())))
    monkeypatch.setattr(dycore, "cp", cp)
    monkeypatch.setattr(dycore, "_wrf_cfl_bank", lambda _: bank)
    row = dycore._wrf_cfl_pinned(21, 0)
    assert row.flags.owndata and row.dtype == np.uint32
    assert row.shape == (dycore._WRF_CFL_WORDS,)
    assert dycore._wrf_cfl_pinned(21, 0) is row
    assert dycore._wrf_cfl_pinned(21, 1) is not row

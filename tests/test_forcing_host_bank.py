"""The host cache must respect both interval identity and DMA lifetime."""
from dataclasses import replace
from types import SimpleNamespace
import weakref

import numpy as np
import pytest

from gpuwm.ingest import lateral_bc as bc
from gpuwm.core import streaming, build_spill
from tilestream import hoststore
from test_packed_tile_forcing import _intervals, _words


class _Event:
    def __init__(self, ops):
        self.ops = ops

    def synchronize(self):
        self.ops.append("wait")

    def record(self, stream):
        self.ops.append(("tail", stream.ptr))


def _cuda(ops):
    event = _Event(ops)
    runtime = SimpleNamespace(
        memcpyHostToDevice=1,
        memcpyAsync=lambda *a: ops.append(("copy", a[-1])),
    )
    return SimpleNamespace(cuda=SimpleNamespace(Event=lambda **kw: event, runtime=runtime))


def test_repack_after_last_dma_and_preserve_immutable_source(monkeypatch):
    source, device = _intervals()
    ops = []
    cp = _cuda(ops)
    stream = SimpleNamespace(ptr=43)
    table = np.empty(_words(source).size, np.float32)
    row = bc._ForcingHostRow(table)
    slot = SimpleNamespace(data=SimpleNamespace(ptr=1000))
    pack = bc._pack_tile_interval

    def packed(*args):
        ops.append("pack")
        return pack(*args)

    monkeypatch.setattr(bc, "_pack_tile_interval", packed)

    def visit(parent, side="west"):
        # The small window is rebuilt by the weak-value table each visit.
        view = replace(parent)
        object.__setattr__(view, "ring_window", (parent, {side: (slice(1, 3),)}))
        row.upload(cp, slot, device, view, stream)
        np.testing.assert_array_equal(table.view(np.uint32), _words(parent))

    visit(source)
    visit(source)
    assert ops == ["pack", ("copy", 43), ("tail", 43), ("copy", 43), ("tail", 43)]
    stream.ptr = 44
    visit(source)
    assert ops[-3:] == ["wait", ("copy", 44), ("tail", 44)]
    visit(source, side="east")
    assert ops[-4:] == ["wait", "pack", ("copy", 44), ("tail", 44)]
    field = source.fields["v"]
    side = replace(field.west, value=-field.west.value)
    second = replace(source, fields={**source.fields, "v": replace(field, west=side)})
    visit(second, side="east")
    assert ops[-4:] == ["wait", "pack", ("copy", 44), ("tail", 44)]
    visit(second, side="east")
    assert ops[-2:] == [("copy", 44), ("tail", 44)]
    # An interrupted replacement must never make a partial row a cache hit.
    def bad(*args):
        table.fill(np.nan)
        raise RuntimeError("layout changed")
    monkeypatch.setattr(bc, "_pack_tile_interval", bad)
    with pytest.raises(RuntimeError, match="layout"):
        visit(source)
    monkeypatch.setattr(bc, "_pack_tile_interval", packed)
    visit(second, side="east")
    assert ops[-4:] == ["wait", "pack", ("copy", 44), ("tail", 44)]
    ref = weakref.ref(row)
    del row
    assert ref() is None and ops[-1] == "wait"


def test_host_budget_is_a_cap_and_pins_are_optional(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "cupy", _cuda([]))
    monkeypatch.setattr(bc, "boundary_storage_shapes",
                        lambda *a, **kw: {"lbc_forcing_tables": (129,)})
    seen = []
    def reserve(n):
        seen.append(n)
        return np.empty(n, np.uint8)
    tables = [None] * 16
    size = 16 * 1024
    monkeypatch.setattr(hoststore, "PinnedBlock", reserve)
    monkeypatch.setattr(build_spill, "available_host_bytes", lambda: 4 * size)
    assert streaming._tile_forcing_host_bank(tables, 0) is None
    assert streaming._tile_forcing_host_bank(tables, size - 1) is None
    assert not seen
    bank = streaming._tile_forcing_host_bank(tables, size)
    assert seen == [size] and len(bank) == 16
    assert bank[0].host.size == 129
    assert bank[-1].host.ctypes.data - bank[0].host.ctypes.data == 15 * 1024
    monkeypatch.setattr(build_spill, "available_host_bytes", lambda: size // 2)
    assert streaming._tile_forcing_host_bank(tables, None) is None
    assert seen == [size]
    monkeypatch.setattr(build_spill, "available_host_bytes", lambda: 4 * size)
    def refused(n):
        raise MemoryError("pinning denied")
    monkeypatch.setattr(hoststore, "PinnedBlock", refused)
    assert streaming._tile_forcing_host_bank(tables, None) is None
    def unexpected(n):
        raise RuntimeError("unrelated CUDA error")
    monkeypatch.setattr(hoststore, "PinnedBlock", unexpected)
    with pytest.raises(RuntimeError, match="unrelated CUDA error"):
        streaming._tile_forcing_host_bank(tables, None)

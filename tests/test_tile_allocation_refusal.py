"""Exercise refused tile and lateral pins without opening a device."""
import ctypes
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.ingest import lateral_bc
from gpuwm.io import checkpoint_staging
from tilestream import gather, hoststore, overlap, rings


class RuntimeFault(RuntimeError):
    def __init__(self, status):
        self.status = status


def refuse(*args):
    raise RuntimeFault(2)


@pytest.fixture
def fake(monkeypatch):
    runtime = SimpleNamespace(CUDARuntimeError=RuntimeFault, is_hip=False, hostAlloc=refuse,
                              memcpyDeviceToDevice=3, memcpyDeviceToHost=2,
                              memcpyHostToDevice=1)
    stream = SimpleNamespace(ptr=17, is_capturing=lambda: False)
    cuda = SimpleNamespace(alloc_pinned_memory=refuse,
                           get_current_stream=lambda: stream, runtime=runtime)
    cp = SimpleNamespace(cuda=cuda, ndarray=type("Device", (), {}),
                         asarray=np.asarray, float32=np.float32)
    monkeypatch.setitem(sys.modules, "cupy", cp)
    monkeypatch.setitem(sys.modules, "cupy.cuda", cuda)
    monkeypatch.setattr(checkpoint_staging, "_warned", False)
    monkeypatch.setattr(gather, "_has_pageable_fallback", False)
    return cp


@pytest.mark.parametrize("fail_at", [1, 2])
def test_davies_weights_use_stock_upload_on_partial_pin(fake, monkeypatch, fail_at):
    attempts = []

    def allocate(size):
        attempts.append(size)
        if len(attempts) == fail_at:
            raise MemoryError()
        return bytearray(size)

    fake.ndarray = np.ndarray
    fake.cuda.alloc_pinned_memory = allocate
    monkeypatch.setattr(lateral_bc, "_lbc_scratch",
                        lambda state, shape, name: np.empty(shape, np.float32))
    resident = SimpleNamespace(weights={}, next_weight_slot=0,
                               scratch_slots=set(), device_nbytes=0)
    state = SimpleNamespace(_lateral_boundary_device=resident)
    args = (7, 1, 6, 1.2, 0.0)
    actual = lateral_bc._resident_weights(state, *args)
    expected = lateral_bc._weights(*args)
    assert attempts == [56] * fail_at
    assert not resident._weight_staging
    assert np.asarray(actual).tobytes() == np.asarray(expected, np.float32).tobytes()


def test_pool_refusal_tries_exact_size_before_blocking(fake, monkeypatch):
    exact = np.empty((3, 7), np.uint32)
    monkeypatch.setattr(hoststore, "alloc_pinned_array", lambda shape, dtype: exact)
    assert gather.pinned_empty(exact.shape, exact.dtype) is exact
    assert not gather.pageable_fallback(exact)


def test_strict_pin_and_delayed_error_are_propagated(fake, monkeypatch):
    with pytest.raises(RuntimeFault) as exc:
        gather.pinned_empty(7, "f4", require_pinned=True)
    assert exc.value.status == 2

    def delayed(*args):
        raise RuntimeFault(700)

    monkeypatch.setattr(hoststore, "alloc_pinned_array", delayed)
    with pytest.raises(RuntimeFault) as exc:
        gather.pinned_empty(7, "f4")
    assert exc.value.status == 700


def test_only_known_fallback_views_can_pass_host_checks(fake, monkeypatch, capsys):
    from gpuwm.core.streaming import _restart_needs_pin_check

    data = gather.pinned_empty(16, "f4")
    sliced = data[4:].reshape(3, 4)
    untrusted = sliced.copy()
    assert not gather.is_pinned(sliced)
    assert gather.pageable_fallback(sliced) and not gather.pageable_fallback(untrusted)
    assert gather._memkind_tag(sliced) == "blocking"
    assert gather._memkind_tag(untrusted) == "pageable"
    gather._check_host(sliced, "T", "src", False)
    with pytest.raises(gather.PageableHostMemoryError):
        gather._check_host(untrusted, "T", "src", False)
    with pytest.raises(gather.PageableHostMemoryError):
        gather.HostStore({"T": untrusted})
    pinned = np.zeros_like(data)
    monkeypatch.setattr(gather, "is_pinned", lambda value: value is pinned)
    mixed = gather.HostStore({"T": sliced, "P": pinned})
    assert not _restart_needs_pin_check(True, mixed)
    assert _restart_needs_pin_check(True, {"T": sliced, "P": untrusted})
    assert _restart_needs_pin_check(True, {"P": pinned})
    assert not _restart_needs_pin_check(False, {"T": untrusted})
    assert len(capsys.readouterr().err.splitlines()) == 1


@pytest.mark.parametrize("duplex", [False, True])
def test_blocking_tile_and_ring_round_trip_with_offsets(fake, monkeypatch, duplex):
    # Copy the real descriptor's bytes row by row. A mapped launch, an
    # asynchronous transfer or a missing stream fence must fail this test.
    calls = []
    rt = fake.cuda.runtime
    rt.streamSynchronize = lambda ptr: calls.append(ptr)
    rt.memcpy3DAsync = lambda *args: pytest.fail("async pageable copy")
    rt.pointerGetAttributes = lambda ptr: pytest.fail("mapping pageable host RAM")
    monkeypatch.setattr(gather, "_word_kernel_available", lambda _: True)

    def copy(addr):
        p = gather._Memcpy3DParms.from_address(addr)
        calls.append(("copy", p.kind))
        for z in range(p.extent.depth):
            for y in range(p.extent.height):
                def row(a, pos):
                    return a.ptr + (z * a.ysize + y + pos.y) * a.pitch + pos.x
                ctypes.memmove(row(p.dstPtr, p.dstPos), row(p.srcPtr, p.srcPos),
                               p.extent.width)

    rt.memcpy3D = copy
    stream = fake.cuda.get_current_stream()
    src = gather.pinned_empty((2, 4, 6), "u4")
    src[:] = np.arange(src.size).reshape(src.shape)
    src[1, 1, 3] = 0x7fc00001
    tile = np.zeros((2, 3, 5), np.uint32)
    block = gather._FieldCopy("T", "mass", 4, rt.memcpyHostToDevice, src.shape,
                              tile.shape, 1, 2, 0, 1, 2, 3, 2)
    plan = gather.TilePlan("gather", None, [block], None, ("T",))
    if duplex:
        groups, events = overlap.duplex_resources({"T": src}, [object()], object)
        parts = overlap.host_parts(plan, groups)
        waited = []
        stream.wait_event = waited.append
        overlap.issue_parts(parts, {"T": src}, {"T": tile}, stream, wait=events[0])
        assert waited == [events[0][groups["T"]]]
    else:
        plan.execute({"T": src}, {"T": tile}, stream)
    expected = np.zeros_like(tile)
    expected[:, :2, 1:4] = src[:, 1:3, 2:5]
    np.testing.assert_array_equal(tile, expected)
    view = gather.transfer_empty((16,), "u4")[4:].reshape(2, 2, 3)
    for direction, kind in (("save", rt.memcpyDeviceToHost),
                            ("patch", rt.memcpyHostToDevice)):
        band = rings._Blk(view, tile.shape, 4, kind, 0, 1, 0, 0, 2, 3, 2)
        groups = [("T", tile.shape, [band])]
        blocks = rings._BlockList(direction, groups, mapped=True)
        assert blocks._mapped is None
        assert blocks.execute({"T": tile}, stream) == view.nbytes
        if direction == "save":
            tile.fill(0)
    np.testing.assert_array_equal(tile, expected)
    assert calls == [17, ("copy", 1), 0, 17, ("copy", 2), 0, 17, ("copy", 1), 0]


def test_direct_carrier_download_blocks_only_for_unlocked_fields(fake, monkeypatch):
    from gpuwm.core.streaming import _copy_resident_carriers
    from tilestream import physics_inventory

    order = []
    stream = fake.cuda.get_current_stream()
    fake.cuda.runtime.deviceSynchronize = lambda: order.append("device")
    stream.synchronize = lambda: order.append("stream")
    monkeypatch.setattr(physics_inventory, "_standalone_mynn", lambda cfg: True)
    monkeypatch.setattr(physics_inventory, "_all_zero_words", lambda *args: True)

    class DeviceField(fake.ndarray):
        flags = SimpleNamespace(c_contiguous=True)

        def get(self, *, out, stream, blocking):
            order.append((stream.ptr, blocking))
            out.fill(3)

    initial = {"T": DeviceField(), "P": DeviceField()}
    store = {"T": gather.transfer_empty((4,), "f4"), "P": np.empty(4, "f4")}
    assert _copy_resident_carriers(initial, store, None)
    assert order == ["device", (17, True), (17, False), "stream"]
    for value in store.values():
        assert (value == 3).all()


def test_partial_device_geography_cache_is_discarded(fake):
    from gpuwm.core.streaming import _tile_geography_source

    decision = SimpleNamespace(ntiles=3, nbuffers=2, budget_bytes=65536, resident_bytes=4096)
    fake.cuda.runtime.memGetInfo = lambda: (65536, 65536)
    geography = {"X": np.zeros(32, "f4"), "Y": np.ones(32, "f4")}

    def upload(value):
        return object() if value is geography["X"] else refuse()

    fake.asarray = upload
    assert _tile_geography_source(geography, decision) is geography


def test_ring_arena_builds_on_a_mix_of_pinned_and_unlocked_fields(fake, monkeypatch):
    pinned = np.ones((2, 4, 6), "f4")
    monkeypatch.setattr(gather, "is_pinned", lambda value: value is pinned)
    home = {"P": pinned, "T": gather.transfer_empty(pinned.shape, pinned.dtype)}
    band = SimpleNamespace(index=0, kind="mass", plane_offset=0,
                           cells=6, height=2, width=3)
    arena = SimpleNamespace(plan=SimpleNamespace(plane_cells={"mass": 6}, bands=[band]),
                            fields=[(name, "mass", 2) for name in home],
                            buffers={}, views={})
    rings.RingArena._alloc(arena, home, False)
    for name in home:
        assert gather.pageable_fallback(arena.views[name][0])
        assert arena.views[name][0].shape == (2, 2, 3)


def test_scheme_geography_keeps_refused_host_buffer(fake):
    from tilestream import driver

    attempts = []

    def pooled(size):
        attempts.append(("pool", size))
        refuse()

    def raw(size, flags):
        attempts.append(("raw", size))
        refuse()

    fake.cuda.alloc_pinned_memory = pooled
    fake.cuda.runtime.hostAlloc = raw
    source = np.arange(12, dtype=np.float32).reshape(3, 4)
    scheme = SimpleNamespace(latitude_deg=source)
    tile = SimpleNamespace(physics=SimpleNamespace(noahmp_geometry=scheme))
    driver._pin_scheme_geography(tile)
    retained = scheme.latitude_deg
    assert gather.pageable_fallback(retained)
    assert retained.tobytes() == source.tobytes()
    fake.cuda.runtime.pointerGetAttributes = lambda ptr: pytest.fail("querying an unlocked view")
    assert not gather.is_pinned(retained)
    driver._pin_scheme_geography(tile)
    assert scheme.latitude_deg is retained
    assert attempts == [("pool", 48), ("raw", 48)]


@pytest.mark.parametrize("stage", ["shape", "allocate", "view", "ok", "delayed"])
def test_forcing_bank_is_all_or_nothing(fake, monkeypatch, stage):
    from gpuwm.core.streaming import _tile_forcing_bank

    def shapes(table, *, streaming):
        assert table == 0 and streaming
        if stage == "shape":
            raise MemoryError()
        return {"lbc_forcing_tables": (7,)}

    class Rows:
        def __getitem__(self, index):
            if stage == "view" and index.start:
                raise MemoryError()
            return index

    def allocate(shape, dtype):
        assert shape == 14 and dtype == np.float32
        if stage == "allocate":
            refuse()
        if stage == "delayed":
            raise RuntimeFault(700)
        return Rows()

    fake.cuda.runtime.memGetInfo = lambda: (1 << 30, 2 << 30)
    fake.empty = allocate
    monkeypatch.setattr(lateral_bc, "boundary_storage_shapes", shapes)
    if stage == "delayed":
        with pytest.raises(RuntimeFault) as exc:
            _tile_forcing_bank([0, 1])
        assert exc.value.status == 700
    else:
        expected = [[slice(7 * i, 7 * i + 7), None, None, None] for i in range(2)] if stage == "ok" else None
        assert _tile_forcing_bank([0, 1]) == expected


@pytest.mark.parametrize("status", [2, 700])
def test_extra_tile_resources_decline_only_for_oom(fake, monkeypatch, status):
    def fault(*args):
        raise RuntimeFault(status)

    def events():
        return overlap.duplex_resources({"T": np.zeros(3)}, [0, 1], fault)

    monkeypatch.setattr(overlap, "SweepChecks", fault)
    if status == 2:
        assert events() == (None, None)
        assert overlap.try_sweep_checks([]) is None
    else:
        with pytest.raises(RuntimeFault):
            events()
        with pytest.raises(RuntimeFault):
            overlap.try_sweep_checks([])


@pytest.mark.parametrize("mode", ["old", "library", "symbol", "refused"])
def test_batch_only_probes_known_driver_abi_on_real_pins(fake, monkeypatch, mode):
    rt = fake.cuda.runtime
    rt.driverGetVersion = lambda: 12090 if mode == "old" else 13020
    monkeypatch.setattr(gather, "_BATCH_MEMCPY3D_PROBED", False)
    monkeypatch.setattr(gather, "_BATCH_MEMCPY3D_FN", None)
    monkeypatch.setenv("GPUWM_BATCH_MEMCPY", "1")
    monkeypatch.delenv("GPUWM_BACKEND", raising=False)
    opened = []

    def abi(*args):
        pytest.fail("probe used ordinary memory")

    def load(name):
        opened.append(name)
        if mode == "library":
            raise OSError("no driver")
        if mode == "symbol":
            return SimpleNamespace(cuMemcpy3DBatchAsync=abi)
        return SimpleNamespace(cuMemcpy3DBatchAsync_v2=abi)

    monkeypatch.setattr(gather.ctypes, "CDLL", load)
    assert gather._batch_memcpy3d_fn() is None
    assert opened == ([] if mode == "old" else ["libcuda.so.1"])


@pytest.mark.parametrize("mode", ["unsupported", "delayed", "ok"])
def test_batch_probe_waits_before_releasing_on_second_leg(fake, monkeypatch, mode):
    rt = fake.cuda.runtime
    rt.driverGetVersion = lambda: 13020
    rt.getDevice = lambda: 0
    for key, value in (("_BATCH_MEMCPY3D_PROBED", False),
                       ("_BATCH_MEMCPY3D_FN", None),
                       ("_BATCH_MEMCPY3D_DEVICE", None),
                       ("_BATCH_MEMCPY3D_LIB", None)):
        monkeypatch.setattr(gather, key, value)
    monkeypatch.setenv("GPUWM_BATCH_MEMCPY", "1")
    monkeypatch.delenv("GPUWM_BACKEND", raising=False)
    events = []

    class Stream:
        ptr = 7

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def synchronize(self):
            events.append("wait")

    def abi(count, address, flags, stream):
        assert (count, flags, stream) == (1, 0, 7)
        events.append("copy")
        if mode != "ok" and len(events) == 2:
            return 801 if mode == "unsupported" else 700
        raw = (ctypes.c_ubyte * 112).from_address(address)
        row = np.frombuffer(raw, dtype=gather._BATCH_OP_DTYPE)[0]
        for z in range(int(row["depth"])):
            for y in range(int(row["height"])):
                def offset(side):
                    stride = int(row[side + "_row_len"])
                    index = z * int(row[side + "_layer_h"]) + y
                    return int(row[side + "_ptr"]) + stride * index
                ctypes.memmove(offset("dst"), offset("src"), int(row["width"]))
        return 0

    def allocate(shape, dtype):
        value = np.empty(shape, dtype)
        return SimpleNamespace(data=SimpleNamespace(ptr=value.ctypes.data), owner=value)

    monkeypatch.setattr(gather.ctypes, "CDLL",
                        lambda name: SimpleNamespace(cuMemcpy3DBatchAsync_v2=abi))
    monkeypatch.setattr(gather, "is_pinned", lambda v: True)
    fake.cuda.alloc_pinned_memory = bytearray
    fake.cuda.Stream = lambda **kwargs: Stream()
    fake.empty = allocate
    if mode == "delayed":
        with pytest.raises(RuntimeError, match="700"):
            gather._batch_memcpy3d_fn()
    else:
        assert gather._batch_memcpy3d_fn() is (abi if mode == "ok" else None)
    assert events == ["copy", "copy", "wait"]


@pytest.mark.parametrize("kind", [1, 2])
def test_batched_plan_with_refused_block_keeps_ordered_fallback(fake, kind, monkeypatch):
    rt = fake.cuda.runtime
    rt.getDevice = lambda: 0
    host = gather.pinned_empty((2, 3, 4), np.uint32)
    other = np.zeros_like(host)
    src, dst = (host, other) if kind == 1 else (other, host)
    src[:] = np.arange(src.size).reshape(src.shape)
    src[0, 0, 0] = 0x7fc00001
    copies = [
        gather._FieldCopy("T", "mass", 4, kind, src.shape, dst.shape, 0, x, 0, x, 3, 2, 2)
        for x in (0, 2)]
    waits = []
    rt.streamSynchronize = waits.append

    def sync_copy(addr):
        descriptor = gather._Memcpy3DParms.from_address(addr)
        x = descriptor.srcPos.x // 4
        dst[:, :, x:x + 2] = src[:, :, x:x + 2]

    rt.memcpy3D = sync_copy
    rt.memcpy3DAsync = lambda *a: pytest.fail("pageable async transfer")
    def raw(*args):
        pytest.fail("pageable batch transfer")
    monkeypatch.setattr(gather, "_batch_memcpy3d_fn", lambda: raw)
    monkeypatch.setattr(gather, "_BATCH_MEMCPY3D_DEVICE", 0)
    plan = gather.TilePlan("gather" if kind == 1 else "scatter", None, copies, None, ("T",))
    assert plan._host_batch is not None
    assert gather._signature(plan.direction, {"T": host}, {}) != gather._signature(
        plan.direction, {"T": host.copy()}, {})
    plan.execute({"T": src}, {"T": dst}, fake.cuda.get_current_stream())
    assert waits == [17, 0, 17, 0]
    assert dst.tobytes() == src.tobytes()


@pytest.mark.parametrize("failure", ["none", "capacity", "pool", "oom", "execution"])
def test_optional_device_bands_need_no_pin_and_keep_live_views(fake, monkeypatch, failure):
    rt = fake.cuda.runtime
    rt.memGetInfo = lambda: (0 if failure == "capacity" else 3 << 30, 4 << 30)
    # P and T need 96 bytes. After accounting for existing allocations
    # the capped pool is one byte short of the bands plus solver reserve.
    limit = (3 << 30) + 95 if failure == "pool" else 0
    fake.get_default_memory_pool = lambda: SimpleNamespace(
        get_limit=lambda: limit, used_bytes=lambda: 1 << 30)
    home = {k: gather.transfer_empty((2, 4, 6), "f4") for k in ("P", "T", "A")}
    band = SimpleNamespace(index=0, kind="mass", plane_offset=0,
                           cells=6, height=2, width=3)
    arena = SimpleNamespace(plan=SimpleNamespace(plane_cells={"mass": 6}, bands=[band]),
                            fields=[(name, "mass", 2) for name in home],
                            buffers={}, views={})
    attempted = []

    def allocate(n, dtype):
        attempted.append(n)
        if len(attempted) == 2:
            if failure == "oom":
                raise MemoryError()
            if failure == "execution":
                raise RuntimeFault(700)
        return np.empty(n, dtype)

    fake.empty = allocate
    if failure == "execution":
        with pytest.raises(RuntimeFault) as exc:
            rings.RingArena._alloc(arena, home, False, skip={"A"}, device_arena=True)
        assert exc.value.status == 700
        return
    rings.RingArena._alloc(arena, home, False, skip={"A"}, device_arena=True)
    if failure in ("capacity", "pool"):
        assert not attempted
    assert arena.arena_on_device == (failure == "none")
    saved = arena.buffers["P"]
    rings.RingArena._alloc(arena, home, False)
    assert arena.buffers["P"] is saved
    assert arena.arena_on_device == (failure == "none")
    for name in home:
        assert gather.pageable_fallback(arena.views[name][0]) == (failure != "none")

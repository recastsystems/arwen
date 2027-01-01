"""Exercise the CUDA copy descriptors as bounded CPU byte arrays."""
import ctypes
from types import SimpleNamespace

import numpy as np
import pytest

from tilestream import gather, host_rows, spec


class Device(np.ndarray):
    """A host allocation tagged as the device side of a descriptor."""


def aligned(shape, dtype="u4"):
    dt = np.dtype(dtype)
    raw = np.empty(int(np.prod(shape)) * dt.itemsize + 63, np.uint8)
    return np.ndarray(shape, dt, raw, offset=-raw.ctypes.data % 64)


class Recorder:
    """Decode the actual submitted arrays. A width crossing a row is an error."""
    ptr = 17
    stage = None

    def __init__(self):
        self.batches = []
        self.arrays = []
        self.rt = SimpleNamespace(memcpyDeviceToHost=2, memcpyHostToDevice=1,
                                  memcpyDeviceToDevice=3, getDevice=lambda: 0)

    def hold(self, a):
        self.arrays.append(a)
        return a

    def scratch(self, stream):
        if self.stage is None:
            self.stage = self.hold(aligned((host_rows.STAGING,), "u1"))
            self.stage.fill(0)
        return SimpleNamespace(data=SimpleNamespace(ptr=self.stage.ctypes.data))

    def view(self, op, side):
        p = op[side + "_ptr"]
        row = op[side + "_row_len"]
        rows = op[side + "_layer_h"]
        for a in self.arrays:
            offset = p - a.ctypes.data
            if 0 <= offset < a.nbytes:
                # Check every row, including the final one of the final plane.
                if a is not self.stage:
                    assert offset % row + op["width"] <= row
                    assert (offset // row) % rows + op["height"] <= rows
                return np.ndarray((op["depth"], op["height"], op["width"]),
                                  dtype="u1", buffer=a, offset=offset,
                                  strides=(row * rows, row, 1))
        raise AssertionError("unregistered pointer")

    def submit(self, n, addr, flags, stream):
        assert stream and not flags and n
        dtype = gather._BATCH_OP_DTYPE
        ops = np.frombuffer(ctypes.string_at(addr, n * dtype.itemsize), dtype=dtype)
        commands = [dict(zip(dtype.names, row.tolist())) for row in ops]
        self.batches.append(commands)
        for op in commands:
            self.view(op, "dst")[...] = self.view(op, "src")
        return 0


@pytest.fixture
def fake(monkeypatch):
    r = Recorder()
    monkeypatch.setattr(gather, "_runtime", lambda: r.rt)
    monkeypatch.setattr(gather, "_cupy_ndarray_type", lambda: Device)
    monkeypatch.setattr(gather, "array_pointer", lambda a: a.ctypes.data)
    monkeypatch.setattr(gather, "is_pinned", lambda a: not isinstance(a, Device))
    monkeypatch.setattr(gather, "_batch_memcpy3d_fn", lambda: r.submit)
    monkeypatch.setattr(gather._DeviceWindows, "build", lambda _: None)
    monkeypatch.setattr(host_rows, "scratch", r.scratch)
    monkeypatch.setattr(host_rows, "STAGING", 1 << 18)
    return r


def east(fake, *, kind="mass", layers=(2, 3), dtype="u4", pitch=112):
    tile = spec.plan_tiles(109, 74, 55, 37, 6, False,
                           balance_edges=True, align_writeback=True)[-1]
    shape = layers + (74 + (kind == "v"), 109 + (kind == "u"))
    backing = fake.hold(aligned((*shape[:-1], pitch), dtype))
    backing.view("u1").fill(0xAB)
    dst = host_rows.logical(backing, shape)
    src = fake.hold(aligned(layers + (tile.cny + (kind == "v"),
                                      tile.cnx + (kind == "u")), dtype).view(Device))
    bits = np.array([0, 0x80000000, 1, 0x7F800000, 0x7FC00123, 0x3F800001], "u4")
    src.view("u4").flat[:] = bits
    return tile, src, dst, backing


def plan(tile, src, dst):
    return gather.make_plan({"k": src}, {"k": dst}, tile, "scatter",
                            nz=3, domain_shape=(74, 109))


@pytest.mark.parametrize("kind,layers,dtype", [
    ("mass", (), "i4"), ("mass", (2, 3), "f4"), ("u", (3,), "f4"),
    ("v", (3,), "f4"), ("w", (4,), "f8"),
])
def test_east_pack_bounds_and_reuse(fake, kind, layers, dtype):
    t, a, b, raw = east(fake, kind=kind, layers=layers, dtype=dtype)
    p = plan(t, a, b)
    c, = p.copies
    assert c.dst_pitch == raw.strides[-2]
    assert c.src_pitch == a.strides[-2] == c.src_x + c.w_bytes
    assert c.depth == int(np.prod(layers))
    expected = b.copy()
    t.apply_scatter(a, expected, kind)
    assert not p._host_batch.issue({"k": a}, {"k": b}, fake)
    assert b.tobytes() == expected.tobytes()
    packs, writes = fake.batches
    assert packs[0]["width"] == c.w_bytes
    assert writes[0]["width"] % 64 == 0
    assert writes[0]["width"] + c.dst_x == raw.strides[-2]
    assert p.physical_nbytes == writes[0]["width"] * c.height * c.depth
    assert p.nbytes == c.w_bytes * c.height * c.depth
    assert (raw[..., :t.j0, :].view("u1") == 0xAB).all()
    assert (raw[..., t.j0:, b.shape[-1]:].view("u1") == 0).all()
    # A cache hit must still fetch changed values on every visit.
    a.view("u1").fill(19)
    t.apply_scatter(a, expected, kind)
    assert not p._host_batch.issue({"k": a}, {"k": b}, fake)
    assert len(p._host_batch._cache) == 1
    assert b.tobytes() == expected.tobytes()


def test_staging_splits_depth_on_exact_layer_boundaries(fake, monkeypatch):
    t, a, b, raw = east(fake)
    p = plan(t, a, b)
    c, = p.copies
    layer = (c.dst_pitch - c.dst_x) * c.height
    monkeypatch.setattr(host_rows, "STAGING", 2 * layer)
    assert not p._host_batch.issue({"k": a}, {"k": b}, fake)
    assert len(fake.batches) == 6
    for pack, dma in zip(fake.batches[::2], fake.batches[1::2]):
        assert pack[0]["depth"] == dma[0]["depth"] == 2
        assert pack[0]["dst_ptr"] == dma[0]["src_ptr"] == fake.stage.ctypes.data
    expected = np.full(b.shape, 0xABABABAB, np.uint32)
    t.apply_scatter(a, expected, "mass")
    np.testing.assert_array_equal(b, expected)


def test_pitch_in_signature_and_refuse_foreign_views(fake):
    t, a, b, raw = east(fake)
    _, _, other, _ = east(fake, pitch=128)
    first = plan(t, a, b)
    second = plan(t, a, other)
    assert first is not second and second.copies[0].dst_pitch == 512
    # Same data pointer, shape and strides do not confer padding rights.
    for candidate in (raw[..., :109], b[..., ::-1], b[..., 1:]):
        with pytest.raises(gather.SpecError, match="C-contiguous"):
            plan(t, a, candidate)
    assert not first._host_batch.issue({"k": a}, {"k": b}, fake)
    with pytest.raises(gather.SpecError, match="C-contiguous"):
        first._host_batch.issue({"k": a}, {"k": raw[..., :109]}, fake)


def test_gather_slices_keep_physical_pitch(fake):
    t, dst, src, backing = east(fake, layers=())
    s, d = {"k": src}, {"k": dst}
    p = gather.build_plan(s, d, t, "gather", nz=3)
    ops = [SimpleNamespace(band=SimpleNamespace(kind="mass"), tx0=0, ty0=0, w=1, h=t.cny)]
    clipped = gather._trim_host_gather(p, s, d, ops, {"k"})
    current = gather._trim_host_gather(p, s, d, [], {"k"}, interior_only={"k"})
    halo = gather._halo_inputs(p, s, d, {"k"})
    for q in (p, clipped, current, halo):
        assert q.copies
        assert all(c.src_pitch == backing.strides[-2] for c in q.copies)
    assert clipped.nbytes < p.nbytes
    assert current.nbytes + halo.nbytes == p.nbytes
    batch = gather._HostBatch(fake.submit, p.copies)
    assert not batch.issue(s, d, fake)
    assert fake.stage is None
    np.testing.assert_array_equal(dst, src[t.cj0:t.cj0+t.cny, t.ci0:t.ci0+t.cnx])


@pytest.mark.parametrize("fallback", ["no workspace", "allocation refused", "too large", "no batch"])
def test_exact_width_fallback(fake, monkeypatch, fallback):
    t, a, b, raw = east(fake)
    if fallback == "no batch":
        monkeypatch.setattr(gather, "_batch_memcpy3d_fn", lambda: None)
    if fallback == "no workspace":
        monkeypatch.setattr(host_rows, "scratch", lambda _: None)
    if fallback == "allocation refused":
        def fail(stream):
            raise MemoryError
        monkeypatch.setattr(host_rows, "scratch", fail)
    if fallback == "too large":
        monkeypatch.setattr(host_rows, "STAGING", 64)
    p = plan(t, a, b)
    if fallback == "no batch":
        assert p._host_batch is None
        assert p.copies[0].dst_pitch == raw.strides[-2]
    else:
        assert not p._host_batch.issue({"k": a}, {"k": b}, fake)
        assert len(fake.batches) == 1
        assert fake.batches[0][0]["width"] == p.copies[0].w_bytes
    assert p.physical_nbytes == p.nbytes
    assert (raw[..., b.shape[-1]:].view("u1") == 0xAB).all()


def test_per_operation_mask_preserves_live_neighbours(fake):
    t, a, b, _ = east(fake)
    p = plan(t, a, b)
    c, = p.copies
    ops = p._host_batch._prepare({"k": a}, {"k": b})[0]
    both = np.repeat(ops, 2)
    both["width"][0] -= 4
    stage = fake.scratch(fake).data.ptr
    (packs, writes), = host_rows.padded_batches(both, stage, [False, True])
    assert len(packs) == 1
    assert writes[0].tobytes() == both[0].tobytes()
    assert int(writes[1]["width"]) > c.w_bytes
    with pytest.raises(ValueError):
        host_rows.padded_batches(both, stage, [True])


def test_ordered_aliases_and_no_retry_after_submission(fake):
    t, a, b, _ = east(fake)
    c = plan(t, a, b).copies[0]
    alias = gather._FieldCopy("alias", "mass", 4, c.memkind, a.shape, b.shape,
                              c.src_y, c.src_x // 4, c.dst_y, c.dst_x // 4,
                              c.height, c.w_bytes // 4, c.depth, dst_pitch=c.dst_pitch)
    src, dst = {"k": a, "alias": a}, {"k": b, "alias": b}
    ordered = gather._HostBatch(fake.submit, [c, alias])
    assert tuple(ordered.issue(src, dst, fake)) == (c, alias)
    assert not fake.batches
    def fail(*args):
        fake.batches.append(args)
        return 2
    with pytest.raises(RuntimeError, match="failed: 2"):
        gather._HostBatch(fail, [c]).issue(src, dst, fake)
    assert len(fake.batches) == 1


@pytest.mark.parametrize("tx,ty,count", [(234, 315, 6), (175, 158, 16)])
def test_full_grid_all_owned_writes_aligned(fake, monkeypatch, tx, ty, count):
    """Visit every window. Only the extra bytes of a 704-wide backing may travel."""
    monkeypatch.setattr(host_rows, "STAGING", 1 << 20)
    windows = spec.plan_tiles(700, 630, tx, ty, 18, False,
                              balance_edges=True, align_writeback=True)
    assert len(windows) == count
    dst, expected = {}, {}
    for k in ("mass", "u", "v"):
        h, w = 630 + (k == "v"), 700 + (k == "u")
        backing = fake.hold(aligned((h, 704)))
        dst[k] = host_rows.logical(backing, (h, w))
        expected[k] = np.zeros((h, w), np.uint32)
    logical = physical = 0
    for i, t in enumerate(windows):
        src = {}
        for j, k in enumerate(dst):
            shape = t.cny + (k == "v"), t.cnx + (k == "u")
            field = np.arange(np.prod(shape), dtype=np.uint32).reshape(shape)
            field ^= np.uint32((i * 3 + j + 1) << 23)
            src[k] = fake.hold(field.view(Device))
            t.apply_scatter(field, expected[k], k)
        p = gather.make_plan(src, dst, t, "scatter", nz=1)
        assert not p._host_batch.issue(src, dst, fake)
        logical += p.nbytes
        physical += p.physical_nbytes
    assert logical == sum(a.nbytes for a in dst.values())
    assert physical == sum(704 * a.shape[0] * 4 for a in dst.values())
    for name, target in dst.items():
        np.testing.assert_array_equal(target, expected[name])
    for batch in fake.batches:
        for op in batch:
            if fake.stage.ctypes.data <= op["dst_ptr"] < fake.stage.ctypes.data + fake.stage.nbytes:
                continue
            assert op["dst_ptr"] % 64 == op["width"] % 64 == 0


def test_same_plan_different_stream_scratch_and_no_workspace(fake, monkeypatch):
    t, a, b, _ = east(fake)
    p = plan(t, a, b)
    local = {}
    def allocate(stream):
        if stream.ptr == 3:
            return None
        if stream.ptr not in local:
            local[stream.ptr] = fake.hold(aligned((host_rows.STAGING,), "u1"))
        fake.stage = local[stream.ptr]
        return SimpleNamespace(data=SimpleNamespace(ptr=fake.stage.ctypes.data))
    monkeypatch.setattr(host_rows, "scratch", allocate)
    for index in (1, 2, 3, 1):
        a.fill(index)
        assert not p._host_batch.issue({"k": a}, {"k": b}, SimpleNamespace(ptr=index))
        assert (p.physical_nbytes > p.nbytes) == (index != 3)
        if index != 3:
            assert fake.batches[-1][0]["src_ptr"] == local[index].ctypes.data
        assert (b[..., t.j0:t.j1, t.i0:t.i1] == index).all()
    assert len(p._host_batch._cache) == 3


def _unique_input(fake):
    t, dst, src, raw = east(fake, layers=())
    src[...] = np.arange(src.size, dtype=src.dtype).reshape(src.shape)
    dst.fill(0xCCCCCCCC)
    s, d = {"k": src}, {"k": dst}
    p = gather.build_plan(s, d, t, "gather", nz=3)
    assert p.copies[0].src_pitch == raw.strides[-2]
    return t, s, d, p


def _assert_selected(fake, t, src, dst, p, selected):
    expected = dst["k"].copy()
    full = src["k"][t.cj0:t.cj0+t.cny, t.ci0:t.ci0+t.cnx]
    expected[selected] = full[selected]
    assert 0 < p.nbytes == selected.sum() * full.itemsize < full.nbytes
    assert all(c.src_pitch == src["k"].strides[-2] for c in p.copies)
    assert not gather._HostBatch(fake.submit, p.copies).issue(src, dst, fake)
    np.testing.assert_array_equal(dst["k"], expected)


def test_halo_inputs_copies_only_halo_from_pitched_source(fake):
    t, s, d, p = _unique_input(fake)
    halo = gather._halo_inputs(p, s, d, {"k"})
    keep = np.ones(d["k"].shape, bool)
    keep[t.interior_in_tile("mass")] = False
    _assert_selected(fake, t, s, d, halo, keep)


def test_trim_interior_only_copies_owned_pitched_rows(fake):
    t, s, d, p = _unique_input(fake)
    interior = gather._trim_host_gather(p, s, d, [], {"k"}, interior_only={"k"})
    keep = np.zeros(d["k"].shape, bool)
    keep[t.interior_in_tile("mass")] = True
    _assert_selected(fake, t, s, d, interior, keep)


@pytest.mark.parametrize("edge", [1, 2])
def test_trim_edge_only_copies_the_domain_s_outer_cells(fake, edge):
    t, s, d, p = _unique_input(fake)
    outer = gather._trim_host_gather(p, s, d, [], {"k"}, edge_only={"k"}, edge=edge)
    y = np.arange(t.cj0, t.cj0 + t.cny)[:, None]
    x = np.arange(t.ci0, t.ci0 + t.cnx)[None, :]
    keep = (y < edge) | (y >= t.ny - edge) | (x < edge) | (x >= t.nx - edge)
    _assert_selected(fake, t, s, d, outer, keep)


@pytest.mark.parametrize("depth", [(), (3,), (4,)])
def test_every_window_s_outer_cells_make_the_domain_s_ring(fake, depth):
    seen = np.zeros((40, 50), int)
    for t in spec.plan_tiles(50, 40, 10, 10, 3, False):
        src = fake.hold(aligned(depth + (40, 50), "f4"))
        dst = fake.hold(aligned(depth + (t.cny, t.cnx), "f4").view(Device))
        whole = gather.build_plan({"k": src}, {"k": dst}, t, "gather", nz=3)
        outer = gather._trim_host_gather(whole, {"k": src}, {"k": dst}, [], {"k"}, edge_only={"k"})
        for c in outer.copies:
            assert (c.src_y - c.dst_y, (c.src_x - c.dst_x) // 4) == (t.cj0, t.ci0)
            seen[c.src_y:c.src_y + c.height, c.src_x // 4:(c.src_x + c.w_bytes) // 4] += 1
    assert (seen[1:-1, 1:-1] == 0).all()
    seen[1:-1, 1:-1] = 1
    assert (seen > 0).all()


def test_trim_ring_keeps_pitch_for_each_remaining_rectangle(fake):
    t, s, d, p = _unique_input(fake)
    op = SimpleNamespace(band=SimpleNamespace(kind="mass"), tx0=2, ty0=1, w=3, h=4)
    trimmed = gather._trim_host_gather(p, s, d, [op], {"k"})
    keep = np.ones(d["k"].shape, bool)
    keep[1:5, 2:5] = False
    assert len(trimmed.copies) == 4
    _assert_selected(fake, t, s, d, trimmed, keep)


@pytest.mark.parametrize("direction", ["gather", "scatter"])
def test_signature_separates_padded_and_dense_plan_cache(fake, direction):
    t, dev, pitched, _ = east(fake, layers=())
    dense = fake.hold(aligned(pitched.shape))

    def inventories(host):
        a, b = {"k": dev}, {"k": host}
        return (b, a) if direction == "gather" else (a, b)

    def cached(host):
        return gather.make_plan(*inventories(host), t, direction, nz=3)

    assert gather._signature(direction, *inventories(dense)) != gather._signature(
        direction, *inventories(pitched))
    p, d = cached(pitched), cached(dense)
    assert p is not d and cached(pitched) is p and cached(dense) is d
    attr = "src_pitch" if direction == "gather" else "dst_pitch"
    assert getattr(p.copies[0], attr) == pitched.strides[-2]
    assert getattr(d.copies[0], attr) == dense.strides[-2]


@pytest.mark.parametrize("staged", [True, False])
def test_realdata_scatter_uses_destination_stride(fake, monkeypatch, staged):
    if not staged:
        monkeypatch.setattr(host_rows, "scratch", lambda stream: None)
    import sys
    from tilestream import realdata
    fake.synchronize = lambda: None
    cp = SimpleNamespace(cuda=SimpleNamespace(get_current_stream=lambda: fake))
    monkeypatch.setitem(sys.modules, 'cupy', cp)
    raw = fake.hold(aligned((3, 15, 32), 'f4'))
    out = host_rows.logical(raw, (3, 15, 29))
    raw.fill(-1)
    expected = np.arange(out.size, dtype=raw.dtype).reshape(out.shape)
    for slab in realdata.plan_row_slabs(15, 8, y_halo=1):
        a = fake.hold(expected[:,slab.g0:slab.g1].copy().view(Device))
        realdata.write_window({'f':out}, {'f':a}, slab, nz=3, ny=15, nx=29)
    assert out.tobytes() == expected.tobytes()
    assert np.all(raw[..., 29:] == (0 if staged else -1))


def test_spotting_column_window_uses_source_stride(fake, monkeypatch):
    import sys
    from tilestream import sfire_spotting as sf
    from gpuwm.core import sfire_spotting as engine
    cfg = SimpleNamespace(nx=29, ny=15, nz=3, dx=1, dy=1)
    monkeypatch.setattr(sf, 'ATMOSPHERE_FIELDS', ('p', 'v', 'u'))
    monkeypatch.setattr(sf, 'VERTICAL_FIELDS', ())
    monkeypatch.setattr(engine, 'prepare_atmosphere', lambda a, cfg: a)
    sources = {}
    for name in sf.ATMOSPHERE_FIELDS:
        h, w = 15 + int(name=='v'), 29 + int(name=='u')
        raw = fake.hold(aligned((3, h, 32), 'f4'))
        raw.fill(-2)
        view = host_rows.logical(raw, (3, h, w))
        view[:] = np.arange(view.size).reshape(view.shape)
        sources[name] = view
    cp = SimpleNamespace(cuda=SimpleNamespace(get_current_stream=lambda:fake),
                         float32=np.float32,
                         empty=lambda shape,dt: fake.hold(np.empty(shape,dt).view(Device)))
    monkeypatch.setitem(sys.modules, 'cupy', cp)
    cols = sf.BoundedAtmosphereColumns(sources, cfg, p_top=1.)
    state = cols._window((4, 29, 3, 15))
    for name, full in sources.items():
        assert getattr(state, name).tobytes() == full[:,3:,4:].tobytes()


@pytest.mark.parametrize("direction", ["gather", "scatter"])
@pytest.mark.parametrize("layers", [(), (3,), (2, 3)])
def test_rows_without_a_gap_travel_as_one_row_a_level(fake, direction, layers):
    # Breakage: windows as wide as the domain came up at 6.6 GB/s, row by row, while padded rows made 40.
    for t in spec.plan_tiles(109, 74, 109, 37, 6, False, balance_edges=True):
        whole = fake.hold(aligned(layers + (74, 109)))
        window = fake.hold(aligned(layers + (t.cny, t.cnx)).view(Device))
        whole.flat[:], window.flat[:] = np.arange(whole.size), np.arange(window.size) + (1 << 24)
        src, dst = ({"k": whole}, {"k": window})[::1 if direction == "gather" else -1]
        expected = np.array(dst["k"])
        (t.apply_gather if direction == "gather" else t.apply_scatter)(np.asarray(src["k"]), expected, "mass")
        p = gather.make_plan(src, dst, t, direction, nz=3, domain_shape=(74, 109))
        fake.batches.clear()
        assert not gather._HostBatch(fake.submit, p.copies).issue(src, dst, fake)
        (op,), = fake.batches
        rows = t.cny if direction == "gather" else t.interior_ny
        assert (op["width"], op["height"], op["depth"]) == (4 * 109 * rows, int(np.prod(layers)), 1)
        np.testing.assert_array_equal(np.asarray(dst["k"]), expected)


@pytest.mark.parametrize("direction", ["gather", "scatter"])
@pytest.mark.parametrize("kind", ["mass", "u", "v"])
@pytest.mark.parametrize("width", [109, 55])
def test_single_copies_too_send_rows_without_a_gap_as_one_row_a_level(fake, monkeypatch, direction, kind, width):
    # Breakage: the geography of a window as wide as the domain came up at 7 GB/s at every visit, 9 ms a window.
    import sys
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace())
    from gpuwm import hip_runtime
    seen = []

    def copy(address, stream):
        q = gather._Memcpy3DParms.from_address(address)
        e = q.extent
        seen.append((e.width, e.height, e.depth))
        for side in (q.srcPtr, q.dstPtr):
            assert e.width <= side.pitch
        for k in range(e.depth):
            for j in range(e.height):
                a, b = (p.ptr + ((k + o.z) * p.ysize + j + o.y) * p.pitch + o.x
                        for p, o in ((q.srcPtr, q.srcPos), (q.dstPtr, q.dstPos)))
                ctypes.memmove(b, a, e.width)

    monkeypatch.setattr(hip_runtime, "memcpy3d_function", lambda rt: copy)
    monkeypatch.setattr(gather._HostBatch, "build", lambda copies: None)
    for t in spec.plan_tiles(109, 74, width, 37, 6, False, balance_edges=True):
        whole = aligned((3, 74 + (kind == "v"), 109 + (kind == "u")))
        window = aligned((3, t.cny + (kind == "v"), t.cnx + (kind == "u"))).view(Device)
        whole.flat[:], window.flat[:] = np.arange(whole.size), np.arange(window.size) + (1 << 24)
        src, dst = ({"k": whole}, {"k": window})[::1 if direction == "gather" else -1]
        expected = np.array(dst["k"])
        (t.apply_gather if direction == "gather" else t.apply_scatter)(np.asarray(src["k"]), expected, kind)
        seen.clear()
        gather.make_plan(src, dst, t, direction, nz=3, domain_shape=(74, 109)).execute(src, dst, fake)
        np.testing.assert_array_equal(np.asarray(dst["k"]), expected)
        if width == 109 and direction == "gather":
            assert seen == [(4 * whole.shape[2] * window.shape[1], 3, 1)]

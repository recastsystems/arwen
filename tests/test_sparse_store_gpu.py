"""Byte-exact sparse stores across tile cuts, changing species and external host writes."""
import numpy as np
import pytest

pytestmark = pytest.mark.gpu


def test_sparse_store():
    cp = pytest.importorskip("cupy")
    from tilestream.card_home import CardHome
    from tilestream.spec import plan_tiles

    nz, ny, nx = 3, 76, 536
    shape = nz, ny, nx
    names = ("state/qg", "state/qc")

    def pinned():
        raw = cp.cuda.alloc_pinned_memory(4 * nz * ny * nx)
        return np.frombuffer(raw, np.float32, nz * ny * nx).reshape(shape)

    store = {key: pinned() for key in names}
    stream = cp.cuda.Stream(non_blocking=True)
    card = CardHome(store, (), nz=nz, ny=ny, nx=nx, sparse=names)
    assert set(card.sparse.host) == set(names)
    for a in store.values():
        a.fill(3)
    for width in (152, 127):
        specs = plan_tiles(nx, ny, width, 25, 5, False)
        card.load(stream)
        with stream:
            for spec in specs:
                tile = {k: cp.empty((nz, spec.cny, spec.cnx), cp.float32) for k in names}
                card.gather(spec.index, 0, tile, spec, stream)
                for a in tile.values():
                    assert bool(cp.all(a == 3))
            for it in range(3):
                # Word patterns include -0, the least subnormal and a NaN payload.
                target = {k: np.zeros(shape, np.uint32) for k in names}
                target[names[0]][:, ::4, it::7] = np.uint32(0x80000000)
                target[names[0]][:, ::5, it::9] = np.uint32(0x7fc01234)
                target[names[0]][:, ::7, it::11] = 1
                if it == 1:
                    target[names[0]].fill(0xffffffff)
                for s in specs:
                    ys, xs = slice(s.cj0, s.cj0+s.cny), slice(s.ci0, s.ci0+s.cnx)
                    tile = {k: cp.asarray(a[:, ys, xs].copy()).view(cp.float32) for k, a in target.items()}
                    card.scatter(s.index, 0, tile, s, stream)
                stream.synchronize()
                for k in names:
                    np.testing.assert_array_equal(store[k].view(np.uint32), target[k])
                card.sparse.trace = {}
                for s in specs:
                    tile = {k: cp.empty((nz, s.cny, s.cnx), cp.float32) for k in names}
                    card.gather(s.index, 0, tile, s, stream)
                    for k, a in tile.items():
                        expected = target[k][:, s.cj0:s.cj0+s.cny, s.ci0:s.ci0+s.cnx]
                        np.testing.assert_array_equal(a.view(cp.uint32).get(), expected)
                    if width == 152:
                        assert int(card.sparse.trace[s.index, "gather", names[1]].item()) == 0
        stream.synchronize()
        for a in store.values():
            a.fill(3)
        card.store_written = True

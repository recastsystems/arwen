"""The bulk start fills the bins in slabs of rows: the same words as the whole window at once, without its gigabytes."""
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.core import fast_sbm_bulk_start as start


def _state(cp, nz, ny, nx):
    rng = np.random.default_rng(30)
    cloudy = lambda top, share: np.where(rng.random((nz, ny, nx)) < share, rng.random((nz, ny, nx)) ** 6 * top, 0).astype(np.float32)
    fields = {n: cp.asarray(cloudy(top, share)) for n, top, share in (
        ("qc", 3e-3, .2), ("qr", 6e-3, .15), ("qi", 4e-4, .3), ("qs", 3e-3, .3), ("qg", 8e-3, .1))}
    bins = np.zeros((142, nz, ny, nx), np.float32)
    bins[5, 3:6, 2:5] = 1e-5                      # cells that carry bins already stay as they are
    bins[99:] = 7.
    alt = np.linspace(.8, 6., nz, dtype=np.float32)[:, None, None] * np.ones((1, ny, nx), np.float32)
    return SimpleNamespace(fast_sbm_bins=cp.asarray(bins), alt=cp.asarray(alt), **fields)


@pytest.mark.gpu
@pytest.mark.parametrize("cells", (1, 5000, 40000))
def test_slabs_give_the_words_of_the_whole_window(monkeypatch, cells):
    cp = pytest.importorskip("cupy")
    nz, ny, nx = 49, 61, 70
    land = cp.asarray(np.where(np.arange(nx) < 30, 1., 2.) * np.ones((ny, 1)), cp.float32)
    whole, slabs = _state(cp, nz, ny, nx), _state(cp, nz, ny, nx)
    monkeypatch.setattr(start, "SLAB_CELLS", nz * ny * nx)
    one = start.start_bins_from_bulk(whole, land)
    monkeypatch.setattr(start, "SLAB_CELLS", cells)
    many = start.start_bins_from_bulk(slabs, land)
    assert one["cells_filled"] == many["cells_filled"] > 1000
    assert cp.asnumpy(whole.fast_sbm_bins).tobytes() == cp.asnumpy(slabs.fast_sbm_bins).tobytes()
    for name in ("bin_mass_liquid", "bin_mass_snow", "bin_mass_dense"):
        assert many[name] == pytest.approx(one[name], rel=1e-12)


@pytest.mark.gpu
def test_the_temporary_arrays_stay_small():
    cp = pytest.importorskip("cupy")
    state, land = _state(cp, 49, 200, 200), cp.ones((200, 200), cp.float32)
    pool = cp.get_default_memory_pool()
    pool.free_all_blocks()
    before = pool.total_bytes()
    start.start_bins_from_bulk(state, land)
    assert pool.total_bytes() - before < 600 * 2**20      # the whole window at once: 3 GB

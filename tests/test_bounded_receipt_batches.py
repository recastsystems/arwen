"""The same production column masks in one priced batch or in row batches."""
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu
from gpuwm.ingest import bounded_cuda as bounded
from gpuwm.ingest import host_arrays, real


def test_receipt_workspace_limits_and_partial_geometry():
    shape = (50, 1000, 1200)
    source = np.broadcast_to(np.float32(1.), shape)
    cfg = SimpleNamespace(device_budget_bytes=3528732672, source_staging_bytes=0,
                          chunk_cells=3528732672 // 1024)
    plan = bounded._VerticalPlan(cfg, source, source[0], source[:-1])
    assert plan._single_mask_batch()
    plan._geometries[(0, 12)] = object()
    assert not plan._single_mask_batch()
    plan._geometries.clear()
    cfg.source_staging_bytes = 1024**3
    assert not plan._single_mask_batch()
    cfg.source_staging_bytes = 0
    cfg.chunk_cells = 1000
    assert not plan._single_mask_batch()


@pytest.mark.parametrize("special", [np.nan, -np.inf, np.inf, -0., 0., -1., 1.,
                                    np.finfo("f").max, np.nextafter(np.float32(0), np.float32(-1))])
def test_nonnegative_receipt_refusals_match_full_scan(special):
    a = np.zeros((3, 9, 7), dtype=np.float32)
    a[1, 0, 0] = special
    for value in (a, a[..., ::2]):
        old = host_arrays.scan(value)
        assert real._receipt_nonnegative_finite(value) == (old.negative == old.non_finite == 0)


def test_staging_does_not_flat_copy_contiguous_operands(monkeypatch):
    monkeypatch.setattr(bounded, "_release", lambda *_cells: None)
    a = np.arange(84, dtype=np.float64).reshape(4, 3, 7)
    b = np.arange(7, dtype=np.float32)
    assert np.shares_memory(a, bounded._flat_batch(a, 3, 37))
    for i in (a, a[..., ::-1]):
        out = bounded._elementwise(lambda u, v: (u-v, v-u), (i, b), 13)
        for x, y in zip(out, (i-b, b-i), strict=True):
            assert x.shape == y.shape and x.dtype == y.dtype and x.tobytes() == y.tobytes()


@requires_gpu
@pytest.mark.gpu
def test_vertical_replay_whole_and_split_device_mask_words():
    rng = np.random.default_rng(37)
    shape = 50, 31, 43
    pressure = (np.linspace(100000., 4500., shape[0])[:, None, None]
                + rng.uniform(-17., 17., shape)).astype("f")
    surface = rng.uniform(90000., 102000., shape[1:]).astype("f")
    target = (np.linspace(99500., 5100., 49)[:, None, None]
              + rng.uniform(-9., 9., (49, *shape[1:]))).astype("f")
    engines = [bounded.BoundedCudaPreprocessBackend(device_budget_bytes=128*2**20,
                                                    host_workers=1) for _ in range(2)]
    engines[0].chunk_cells = 50*43
    plans = [e.prepare_wrf_vertical(pressure, surface, target) for e in engines]
    assert not plans[0]._single_mask_batch() and plans[1]._single_mask_batch()
    for k in (0, 1, 22, 49, None):
        field = np.zeros(shape, dtype=bool)
        if k is None:
            field[:] = rng.random(shape) > .71
        else:
            field[k] = True
        a, b = [p.apply(field, np.zeros_like(surface), interp_in_logp=True,
                        extrap="constant", vboundb=50, values_are_finite=True) for p in plans]
        assert a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()

"""A block may end mid-row, at a night column or at the final cell."""
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("mp", [8, 18])
def test_column_blocks_match_all_products_and_preserve_call_identity(monkeypatch, mp):
    cp = pytest.importorskip("cupy")
    from gpuwm import numerics
    monkeypatch.setattr(numerics, "_mode", None)
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.delenv("GPUWM_WRF_EXACT", raising=False)
    from gpuwm.core import rrtmgp as rt
    from test_rrtmgp_fast_columns_gpu import columns, NX, NY

    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_RRTMG_FAST", "1")
    monkeypatch.delenv("GPUWM_RRTMGP_COLUMN_CHUNK", raising=False)
    nz = 49
    a, f, _ = columns(nz, 6000.)
    # A terminator within each row exercises the indexed daytime path.
    lon = cp.broadcast_to(cp.linspace(-170, 170, NX, dtype=cp.float32), (NY, NX)).copy()
    scheme = rt.RRTMGPRadiation(datetime(2011, 5, 24, 21),
                               cp.full_like(lon, 36.), lon, column_chunk=50000)
    qc = a["qc"]
    s = SimpleNamespace(p_top=6000., elapsed_seconds=54., qc=qc, qi=a["qi"],
                        qr=cp.zeros_like(qc), qs=cp.zeros_like(qc),
                        effc=cp.full_like(qc, 10.), effi=cp.full_like(qc, 30.),
                        effs=cp.full_like(qc, 60.))
    f.update(xland=cp.ones_like(lon), qc_bl=cp.zeros_like(qc), qi_bl=cp.zeros_like(qc),
             cldfra_bl=cp.zeros_like(qc), swddir=cp.zeros_like(lon))
    cfg = SimpleNamespace(mp_physics=mp, dt=1.2, radt=1., radt_minutes=1.,
                          icloud=1, icloud_bl=1, bl_pbl_physics=5, cu_physics=0,
                          solar_generation="almanac")
    args = dict(atmosphere=a, fields=f, state=s, cfg=cfg)
    expected = scheme(**args)
    slab = cp.empty((16, *qc.shape), dtype=cp.float32)
    for width in (511, 1024, 2047):
        initial = scheme.update_count
        slab.fill(cp.nan)
        actual = scheme._blocked_call(**args, width=width, slab=slab)
        assert scheme.column_chunk == 50000
        assert scheme.update_count == initial + 1
        assert scheme.latitude_deg.shape == scheme.longitude_deg.shape == (NY, NX)
        def check(reference, result):
            if reference is None:
                assert result is None
            elif isinstance(reference, dict):
                assert reference.keys() == result.keys()
                for key in reference:
                    check(reference[key], result[key])
            else:
                assert reference.shape == result.shape
                assert reference.dtype == result.dtype == np.float32
                assert cp.asnumpy(reference).tobytes() == cp.asnumpy(result).tobytes()
        check(vars(expected), vars(actual))


def test_only_the_scoped_step_can_borrow_even_on_error():
    from gpuwm.core import rrtmgp as rt

    state = object()
    assert rt._RESIDENT_STEP.get() is None
    with pytest.raises(RuntimeError, match="step stopped"):
        with rt.resident_step(state):
            assert rt._RESIDENT_STEP.get() is state
            raise RuntimeError("step stopped")
    assert rt._RESIDENT_STEP.get() is None


def test_nssl_block_workspace_stays_within_the_loan():
    from gpuwm.core.rrtmgp import _ColumnBatch

    slab = np.zeros((16, 12, 5, 6), dtype=np.float32)
    batch = _ColumnBatch(slab)
    packed = batch.take((10, 12), np.float32)
    mask = batch.take((10, 12, 8), np.uint32)
    assert packed.flags.c_contiguous and mask.flags.c_contiguous
    assert np.shares_memory(mask, slab[8:15])
    assert np.shares_memory(packed, slab[8:15])
    assert not np.shares_memory(mask, packed)
    assert not np.shares_memory(mask, slab[:8])
    assert not np.shares_memory(mask, slab[15])
    assert batch.take(slab.shape, np.float32) is None
    assert batch.take((0,), np.float32).size == 0

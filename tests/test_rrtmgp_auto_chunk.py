"""Automatic fused widths must be safe for the extended vertical column."""
from datetime import datetime
import sys

import numpy as np
import pytest

from gpuwm.core import rrtmg_fast, rrtmgp as r


@pytest.fixture
def scheme(monkeypatch):
    monkeypatch.delenv("GPUWM_RRTMGP_COLUMN_CHUNK", raising=False)
    monkeypatch.setitem(sys.modules, "cupy", np)
    monkeypatch.setattr(r, "_top_ladder_device", lambda: None)
    monkeypatch.setattr(rrtmg_fast, "enabled", lambda **kw: True)
    def make(**kwargs):
        return r.RRTMGPRadiation(datetime(2020, 1, 1), np.zeros((1, 1)),
                                np.zeros((1, 1)), **kwargs)
    return make


@pytest.mark.parametrize("layers,g", [(62, 256), (80, 256), (93, 256), (166, 256),
                                      (167, 256), (180, 256), (1024, 256),
                                      (190, 224), (191, 224), (1024, 224)])
def test_safe_fast_width_includes_the_interface(scheme, layers, g):
    engine = scheme()
    assert engine.column_chunk == r.FUSED_FAST_COLUMN_CHUNK
    width = r._index_safe_chunk(engine, r._fused_column_chunk(engine), layers, g)
    assert width == min(50000, (2**31-1) // (g*(layers+1)))
    r.check_index_extent(width, layers, g)
    if width < 50000:
        with pytest.raises(ValueError, match="32-bit"):
            r.check_index_extent(width+1, layers, g)
    assert engine.column_chunk == 50000


def test_real_ladder_and_explicit_requests(scheme, monkeypatch):
    # 154 model levels plus 13 LW layers cross the first failing width.
    lw, sw = r.rrtmgp_above_model_layer_counts(5000.)
    auto = scheme()
    assert r._index_safe_chunk(auto, 50000, 154 + lw, 256) == 49932
    assert r._index_safe_chunk(auto, 50000, 154 + sw, 224) == 50000
    for n in (50000, 150000):
        forced = scheme(column_chunk=n)
        assert r._index_safe_chunk(forced, n, 167, 256) == n
        with pytest.raises(ValueError, match="32-bit"):
            r.check_index_extent(n, 167, 256)
    monkeypatch.setenv("GPUWM_RRTMGP_COLUMN_CHUNK", "150000")
    engine = scheme()
    n = r._index_safe_chunk(engine, r._fused_column_chunk(engine), 62, 256)
    assert n == 150000
    with pytest.raises(ValueError, match="32-bit"):
        r.check_index_extent(n, 62, 256)


def test_call_checks_actual_fused_chunk_before_allocating(scheme, monkeypatch):
    from types import SimpleNamespace
    from gpuwm.core import chem_radiation

    engine = scheme()
    engine.latitude_deg = np.zeros((200, 250), dtype="f4")
    monkeypatch.setattr(chem_radiation, "prepare", lambda *_: None)
    observed = []
    check = r.check_index_extent

    class Checked(Exception):
        pass

    def capture(ncol, nlay, ngpt):
        check(ncol, nlay, ngpt)
        observed.append((ncol, nlay, ngpt))
        raise Checked()

    monkeypatch.setattr(r, "check_index_extent", capture)
    for nz in (49, 80, 154):
        with pytest.raises(Checked):
            engine(atmosphere={"pressure": SimpleNamespace(shape=(nz, 200, 250))},
                   fields={}, state=SimpleNamespace(p_top=5000.), cfg=SimpleNamespace())
    assert observed == [(50000, 62, 256), (50000, 93, 256), (49932, 167, 256)]

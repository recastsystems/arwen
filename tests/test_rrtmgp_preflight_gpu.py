"""The top test is local to a resident slice. Solar time belongs to this call."""
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("generation", ["almanac", "wrf_461", "wrf_480"])
def test_preflight_matches_separate_decisions(monkeypatch, generation):
    cp = pytest.importorskip("cupy")
    from gpuwm import numerics
    from gpuwm.core import rrtmgp as rt

    monkeypatch.setattr(numerics, "_mode", None)
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_RRTMG_FAST", "1")
    monkeypatch.delenv("GPUWM_WRF_EXACT", raising=False)
    lat = cp.full((5, 13), 35, cp.float32)
    lon = cp.full_like(lat, -98)
    rad = rt.RRTMGPRadiation(datetime(2011, 5, 24, 21), lat, lon)
    state = SimpleNamespace(elapsed_seconds=60., p_top=6000.)
    cfg = SimpleNamespace(solar_generation=generation, radt=1., dt=1.2)
    p = cp.full((4, 5, 13), 6000., cp.float32)
    # First group constant, next off by a single bit, another below the
    # table floor, then a uniform ragged tail. No group ends at a row edge.
    p[-1].ravel()[20] = np.nextafter(np.float32(6000), np.float32(6001))
    p[-1].ravel()[34:51] = cp.linspace(0.01, 0.09, 17, dtype=cp.float32)
    for elapsed, kind in ((0., "day"), (8 * 3600., "night"), (0., "mixed")):
        state.elapsed_seconds = elapsed
        if kind == "mixed":
            rad.longitude_deg[:] = cp.linspace(-170, 170, 13, dtype=cp.float32)
        parts = rad._preflight({"p_interface": p}, state, cfg, 17)
        assert parts is not None and len(parts) == 4
        _, _, mu, day = rad._solar_frame(state, cfg)
        count = int(cp.count_nonzero(day))
        if kind == "mixed":
            assert 0 < count < day.size
        else:
            assert count == (day.size if kind == "day" else 0)
        packed = rad._columns(p)
        packed[:, -1] = cp.maximum(packed[:, -1], np.float32(rt.RRTMGP_TOA_PRESSURE_PA))
        rt._bound_top_interfaces(packed)
        for i, (_, _, cos, lit, same, n) in enumerate(parts):
            sl = slice(i * 17, (i + 1) * 17)
            top = packed[sl, -1]
            assert same == bool(cp.all(top == top[0]))
            assert n == int(cp.count_nonzero(day.ravel()[sl]))
            # wrf_461 can produce binary64. Slice by column before
            # reinterpreting the words, regardless of the solar generation.
            assert cos.dtype == mu.dtype
            cp.testing.assert_array_equal(
                cos.ravel().view("u4"), mu.ravel()[sl].view("u4"))
            cp.testing.assert_array_equal(lit.ravel(), day.ravel()[sl])

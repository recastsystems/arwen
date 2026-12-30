"""One radiation call at the border of the paired kernels and above it, on a card.

The host half is tests/test_radiation_deep_columns.py.
"""
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu
from gpuwm.core import rrtmg_fast, rrtmgp as r

#: Layers above a 50 hPa top: 13 longwave, one shortwave.
TOP = 5000.0


@pytest.fixture
def fast(monkeypatch):
    monkeypatch.delenv("GPUWM_RRTMGP_COLUMN_CHUNK", raising=False)
    monkeypatch.setattr(rrtmg_fast, "enabled", lambda **kw: True)


def _call(nz, monkeypatch=None, seen=None):
    import cupy as cp
    pe = np.geomspace(100000.0, TOP, nz + 1); pl = np.sqrt(pe[:-1] * pe[1:])
    put = lambda v: cp.asarray(np.broadcast_to(v[:, None, None], (v.size, 2, 2)).copy(), cp.float32)
    cloud = np.zeros(nz); cloud[nz // 4:nz // 3] = 2.0e-4
    air = {"pressure": put(pl), "p_interface": put(pe), "temperature": put(np.linspace(292.0, 215.0, nz)),
           "exner": put((pl / 100000.0) ** (287.0 / 1004.0)), "qv": put(np.geomspace(8.0e-3, 2.0e-6, nz)),
           "qc": put(cloud), "qi": put(np.zeros(nz))}
    fields = {k: cp.full((2, 2), v, cp.float32) for k, v in (("tsk", 288.0), ("albedo", 0.18), ("emiss", 0.96))}
    state = SimpleNamespace(elapsed_seconds=0.0, p_top=TOP, qc=air["qc"], qr=cp.zeros((nz, 2, 2), cp.float32))
    engine = r.RRTMGPRadiation(datetime(2024, 5, 6, 18), cp.full((2, 2), 35.0), cp.full((2, 2), -97.5),
                               trace_gas_overrides={"co2": 420.0e-6})
    if seen is not None:
        for name in ("_fused_lw_gas_rte", "_fused_sw_gas_rte", "_lw_rte", "_sw_rte"):
            real = getattr(r, name)
            monkeypatch.setattr(r, name, lambda *a, _real=real, _name=name, **k: (seen.append(_name), _real(*a, **k))[1])
    out = engine(atmosphere=air, fields=fields, state=state, cfg=SimpleNamespace(
        mp_physics=1, dt=60.0, radt=12.0, radt_minutes=12.0))
    return cp.asnumpy(out.rthratenlw), cp.asnumpy(out.rthratensw)


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("nz,route", (
    (178, ["_fused_lw_gas_rte", "_fused_sw_gas_rte"]), (179, ["_lw_rte", "_fused_sw_gas_rte"]),
    (190, ["_lw_rte", "_fused_sw_gas_rte"]), (191, ["_lw_rte", "_sw_rte"]), (300, ["_lw_rte", "_sw_rte"])))
def test_the_call_runs_at_the_border_and_above(fast, monkeypatch, nz, route):
    seen = []
    longwave, shortwave = _call(nz, monkeypatch, seen)
    assert list(dict.fromkeys(seen)) == route
    assert np.isfinite(longwave).all() and np.isfinite(shortwave).all()
    assert float(longwave[:nz // 4].mean()) < 0.0 < float(shortwave[:nz // 4].mean())


@pytest.mark.gpu
@requires_gpu
def test_both_forms_agree_where_both_run(fast, monkeypatch):
    paired = _call(170)
    monkeypatch.setattr(r, "paired_solver_fits", lambda layers: False)
    ordinary = _call(170)
    for one, other in zip(paired, ordinary):
        assert float(np.abs(one - other).max()) <= 2.0e-3 * float(np.abs(other).max())

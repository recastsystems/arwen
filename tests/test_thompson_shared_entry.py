"""The packed Thompson loader must own shared terrain indexing in fast mode."""
from types import SimpleNamespace
import sys

import numpy as np
import pytest


@pytest.mark.parametrize("members", [1, 4])
@pytest.mark.parametrize("terrain", ["profiles", "thb", "phb", "both"])
def test_moist_entry_respects_shared_terrain(monkeypatch, members, terrain):
    from gpuwm import numerics, wrf_exact
    from gpuwm.core import microphysics as mp, thompson_fast_pow, thompson_runtime
    from gpuwm.ensemble import batch_physics as batch

    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setenv("GPUWM_WRF_EXACT", "0")
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setattr(numerics, "_mode", "fast")
    monkeypatch.setattr(wrf_exact, "ENABLED", False)
    for k in ("GPUWM_THOMPSON_CLOSED", "GPUWM_THOMPSON_F32", "GPUWM_THOMPSON_FAST_POW"):
        monkeypatch.delenv(k, raising=False)
    ny, nx, nz = 8, 9, 12
    shape = (nz, members * ny, nx)

    def values(*dims):
        return np.ones(dims, np.float32)

    fields = {key: values(*shape) for key in (
        "p", "thp", "qv", "qc", "qi", "ni", "qr", "nr", "qg", "qs", "h_diabatic")}
    fields.update(use_theta_m=1, php=values(nz + 1, members * ny, nx),
                  thb=values(nz, ny, nx) if terrain in ("thb", "both") else values(nz),
                  phb=values(nz + 1, ny, nx) if terrain in ("phb", "both") else values(nz + 1))
    slots = batch.thompson_column_scratch_fields(nz=nz, ny=ny, nx=nx, use_theta_m=1)
    state = batch.PackedThompsonState(fields, {
        f.name: values(*f.shape[:-2], members * ny, nx) for f in slots})
    monkeypatch.setattr(mp, "cp", np)
    monkeypatch.setattr(mp, "_thompson_table_root", lambda: None)
    monkeypatch.setattr(thompson_runtime, "load_classic_device_tables", lambda *_: object())

    class Entry(Exception):
        pass

    def packed(*args, **kwargs):
        assert args[0] is state.thb and args[2] is state.phb
        assert kwargs["qv"] is state.qv
        assert np.array_equal(state.existing_scratch("mp_theta_m_qv_before"), state.qv)
        raise Entry("packed")

    def fused(kernel, *args):
        assert kernel == "thompson_start_moist"
        raise Entry("fused")

    monkeypatch.setattr(thompson_fast_pow, "get_kernel", fused)
    if members == 1:
        adapter = mp._apply_thompson_default
    else:
        with monkeypatch.context() as m:
            m.setitem(sys.modules, "cupy", np)
            adapter, _ = batch._clone_thompson_column_adapter(packed)
    expected = "fused" if members == 1 else "packed"
    with pytest.raises(Entry, match=expected):
        adapter(state, SimpleNamespace(thompson_version="wrf_461"), 12.0)

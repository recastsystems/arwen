"""The resident driver can lend NSSL rows only within its own step."""
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.core import arwen_plus, regional_speed, shinhong as sh
from gpuwm.core.rrtmgp import resident_step


def test_resident_loan_is_scoped_and_contiguous(monkeypatch):
    monkeypatch.setattr(sh, "cp", np)
    monkeypatch.setattr(arwen_plus, "_automatic_child", lambda cfg: True)
    monkeypatch.setattr(arwen_plus, "moist_part", lambda part, cfg: True)
    monkeypatch.setattr(regional_speed, "_mode_now", lambda: "fast")
    monkeypatch.setattr(regional_speed, "fast_defaults_active", lambda: True)
    monkeypatch.setattr(regional_speed, "wrf_exact_requested", lambda: False)
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: False)
    cfg = SimpleNamespace(mp_physics=18, physics_order="wrf")
    slab = np.empty((16, 9, 8, 7), dtype=np.float32)
    state = SimpleNamespace(p=np.empty(slab.shape[1:]), _scratch={"nssl2_driver_state": slab})
    assert sh.resident_shinhong_storage(state, cfg) is None
    with resident_step(state):
        assert sh.resident_shinhong_storage(state, cfg) is slab
        with resident_step(object()):
            assert sh.resident_shinhong_storage(state, cfg) is None
        for bad in (slab[:15], slab[..., ::-1], slab.astype(np.float64)):
            state._scratch["nssl2_driver_state"] = bad
            assert sh.resident_shinhong_storage(state, cfg) is None
        state._scratch["nssl2_driver_state"] = slab
        monkeypatch.setattr(regional_speed, "_mode_now", lambda: "strict")
        assert sh.resident_shinhong_storage(state, cfg) is None
    assert sh.resident_shinhong_storage(state, cfg) is None


@pytest.mark.parametrize("provided", [False, True])
def test_rate_planes_exclude_radiation_and_column_scratch(monkeypatch, provided):
    monkeypatch.setattr(sh, "cp", np)
    seen = []
    def launch(grid, block, args):
        seen.append(args[-3])
    monkeypatch.setattr(sh, "get_kernel", lambda *a: launch)
    monkeypatch.setattr(sh, "shinhong_tile_columns", lambda kernel, n: 32)
    nz, ny, nx = 49, 20, 24
    slab = np.empty((16, nz, ny, nx), np.float32)
    mass = np.zeros((nz, ny, nx), np.float32)
    face = np.zeros((nz + 1, ny, nx), np.float32)
    surface = {k: mass[0] for k in (
        "psfc", "znt", "ust", "hfx", "qfx", "wspd", "br",
        "psim", "psih", "xland", "u10", "v10", "corf")}
    out = sh.launch_shinhong_480(
        mass, mass, mass, mass, mass, mass, mass, face, mass, mass, mass,
        **surface, dt=1.2, dx=300., _resident_slab=slab if provided else None)
    assert seen and all(a is seen[0] for a in seen)
    assert np.shares_memory(seen[0], slab[11:]) == provided
    assert not np.shares_memory(seen[0], slab[:11])
    for i, name in enumerate(sh._SH480_3D_FLOAT_OUTPUTS):
        arr = out[name]
        assert np.shares_memory(arr, slab) == (provided and i < 8)
        if provided and i < 8:
            assert np.shares_memory(arr, slab[3 + i])
        assert not np.shares_memory(arr, slab[:3])
        assert not np.shares_memory(arr, seen[0])
        assert not any(np.shares_memory(arr, v) for k, v in out.items() if k != name)
    size = slab[11:].size
    assert np.shares_memory(sh._column_workspace(slab, size), slab)
    assert not np.shares_memory(sh._column_workspace(slab, size + 1), slab)

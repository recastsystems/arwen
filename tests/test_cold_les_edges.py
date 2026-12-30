from types import SimpleNamespace

import pytest

from gpuwm import moving_terrain_boundaries as edges
from gpuwm.core import regional_speed


@pytest.mark.parametrize("mode", ["ordinary", "strict", "exact", "off", "adjoint"])
def test_short_cold_segment(monkeypatch, mode):
    from gpuwm import moving_publication
    monkeypatch.setattr(moving_publication, "active", lambda: False)
    monkeypatch.setattr(regional_speed, "fast_defaults_active", lambda: mode != "off")
    monkeypatch.setattr(regional_speed, "strict_requested", lambda: mode == "strict")
    monkeypatch.setattr(regional_speed, "wrf_exact_requested", lambda: mode == "exact")
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: mode == "adjoint")
    cfg = SimpleNamespace(mp_physics=18, nz=64, km_opt=2, bl_pbl_physics=0, spec_bdy_width=7)
    contract = SimpleNamespace(frames=(1, 2), source_mp_physics=18)
    placement = SimpleNamespace(parent_grid_ratio=3, child_nx=405, child_ny=405)
    assert edges.eligible(contract, placement, 18, cfg, 7) == (mode == "ordinary")
    assert not edges.eligible(contract, placement, 8, cfg, 7)
    contract.frames = (1, 2, 3)
    assert not edges.eligible(contract, placement, 18, cfg, 7)

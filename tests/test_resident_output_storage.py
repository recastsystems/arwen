"""The output dictionary lives across batches on roots and children."""
from types import SimpleNamespace

import pytest

from gpuwm.core import child_memory, physics_inventory


@pytest.mark.parametrize("mp", [8, 18])
@pytest.mark.parametrize("nx,ny", [(100, 100), (301, 203), (700, 630)])
def test_full_boundary_outputs_need_distinct_planes(monkeypatch, mp, nx, ny):
    from gpuwm.core.rrtmgp import FUSED_FAST_COLUMN_CHUNK

    cfg = SimpleNamespace(nx=nx, ny=ny, nz=49, mp_physics=mp)
    def price(blocked):
        return child_memory._radiation(cfg, 5000., blocked=blocked)

    old = price(True)
    plain = price(False)
    names = tuple(physics_inventory.RADIATION_BOUNDARY_FLUXES)
    assert len(names) == 16
    monkeypatch.setattr(physics_inventory, 'RADIATION_BOUNDARY_FLUXES', ())
    private = nx * ny > FUSED_FAST_COLUMN_CHUNK and mp == 8
    expected = len(names) * child_memory._up(4 * nx * ny) if private else 0
    assert old - price(True) == expected
    assert price(False) == plain


@pytest.mark.parametrize("nz", [20, 22, 23, 24, 49])
@pytest.mark.parametrize("blocked", [True, False])
def test_nssl_last_row_lends_at_most_one_plane_per_level(monkeypatch, nz, blocked):
    cfg = SimpleNamespace(nx=301, ny=203, nz=nz, mp_physics=18)
    total = child_memory._radiation(cfg, 5000., blocked=blocked)
    count = 7 + len(physics_inventory.RADIATION_BOUNDARY_FLUXES)
    monkeypatch.setattr(physics_inventory, "RADIATION_BOUNDARY_FLUXES", ())
    without = child_memory._radiation(cfg, 5000., blocked=blocked)
    assert total - without == max(0, count - nz) * child_memory._up(4 * cfg.nx * cfg.ny)

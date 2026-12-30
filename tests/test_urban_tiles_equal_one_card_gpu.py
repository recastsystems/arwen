"""A city forecast on tiles writes the words of the same forecast on one grid.

BREAKAGE PREVENTED.  Every run with sf_urban_physics 1, 2 or 3 that streams
([tiles], which a domain larger than the card takes by itself) or is split
over cards ([devices]) stopped before its first step: the urban model's own
latitude and longitude were not gathered per tile ("GeographyNotGatherable:
...urban_coupler.latitude_deg"), and with use_wudapt_lcz = 1 the neutral tile
buffer was refused earlier for holding no city.  Behind that stop the city
mask, the held sun and BEP+BEM's column list all belonged to the buffer's
neutral ground, so the city would have run as open land.
"""
from types import SimpleNamespace

import numpy as np
import pytest

cp = pytest.importorskip("cupy")


@pytest.mark.gpu
@pytest.mark.parametrize("option,lcz,lsm,pbl", [
    (1, 0, 2, {}), (1, 1, 4, {}), (2, 1, 2, {}), (3, 0, 2, {}),
    # BouLac reads BEP's building length on every column, city or not.
    (2, 1, 2, {"bl_pbl_physics": 8})])
def test_a_city_on_tiles_writes_the_words_of_one_grid(monkeypatch, option, lcz, lsm, pbl):
    from gpuwm.core import streaming
    from gpuwm.core.dycore import step
    from tilestream import harness, physics_inventory, test_join as join

    cfg = join.join_cfg(nx=72, ny=64, nz=29, rung="full(real74)+KF", dt=6.0,
                        run_seconds=360.0, radt_minutes=0.3, sf_surface_physics=lsm,
                        sf_urban_physics=option, use_wudapt_lcz=lcz, **pbl)
    city = np.full((64, 72), 10, np.int32)
    city[8:30, 6:26] = 55 if lcz else 13
    city[40:52, 44:60] = 58 if lcz else 53
    build = harness.make_physics_state
    monkeypatch.setattr(harness, "make_physics_state", lambda c, *a, **k: build(
        c, *a, **({"ivgtyp": city, **k} if (c.ny, c.nx) == city.shape else k)))
    first, _ = join.build_domain(cfg, warmup=0)
    last, _ = join.build_domain(cfg, seed=join.SEED + 1, warmup=0)
    edges = join.domain_boundaries(cfg, first, last, seconds=3600.0)
    whole, cut = (join.build_domain(cfg, boundaries=edges, warmup=0)[0]
                  for _ in range(2))
    options = streaming.StreamingOptions(
        mode="on", tile_nx=24, tile_ny=32, nbuffers=1, store="host",
        max_redundancy=False)
    node = SimpleNamespace(parent=None, cfg=SimpleNamespace(grid_id=1))
    tiles = streaming.make_stepper(
        cut, cfg, options, build=streaming.prepared_domain_builder(node))
    for _ in range(5):
        step(whole, cfg, refl_10cm_due=False)
        tiles(cut, cfg, refl_10cm_due=False)
    cp.cuda.get_current_stream().synchronize()
    expected = physics_inventory.carrier_inventory(whole)
    assert float(cp.abs(whole.physics.fields["sh_urb2d"]).max()) > 0.0
    assert [name for name, value in expected.items()
            if cp.asnumpy(value).tobytes()
            != np.asarray(tiles.store[name]).tobytes()] == []

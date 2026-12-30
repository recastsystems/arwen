"""Pinned tiles as wide, as high or as large as the domain write the words of the same forecast on one grid.

BREAKAGE PREVENTED.  Such a tile was given a window 2*halo wider than the domain and refused after the start.
"""
from types import SimpleNamespace

import numpy as np
import pytest

cp = pytest.importorskip("cupy")


@pytest.mark.gpu
@pytest.mark.parametrize("store", ["host", "device"])
@pytest.mark.parametrize("pin", [(36, 64), (72, 24), (72, 64)])
@pytest.mark.parametrize("mp", [8, 29])
def test_a_tile_as_wide_as_the_domain_writes_the_words_of_one_grid(mp, pin, store):
    from gpuwm.core import streaming
    from gpuwm.core.dycore import step
    from tilestream import physics_inventory, test_join as join

    cfg = join.join_cfg(nx=72, ny=64, nz=29, rung="full(real74)+KF", dt=6.0, run_seconds=360.0, radt_minutes=0.3,
                        mp_physics=mp)
    first, _ = join.build_domain(cfg, warmup=0)
    last, _ = join.build_domain(cfg, seed=join.SEED + 1, warmup=0)
    edges = join.domain_boundaries(cfg, first, last, seconds=3600.0)
    whole, cut = (join.build_domain(cfg, boundaries=edges, warmup=0)[0] for _ in range(2))
    options = streaming.StreamingOptions(mode="on", tile_nx=pin[0], tile_ny=pin[1], nbuffers=2 if store == "host" else 1,
                                         store=store, max_redundancy=False)
    node = SimpleNamespace(parent=None, cfg=SimpleNamespace(grid_id=1))
    tiles = streaming.make_stepper(cut, cfg, options, build=streaming.prepared_domain_builder(node))
    assert (tiles.decision.tile_nx, tiles.decision.tile_ny) == pin
    for _ in range(5):
        step(whole, cfg, refl_10cm_due=False)
        tiles(cut, cfg, refl_10cm_due=False)
    cp.cuda.get_current_stream().synchronize()
    words = {name: value if isinstance(value, np.ndarray) else cp.asnumpy(value)
             for name, value in ((name, tiles.store[name]) for name in tiles.store)}
    expected = physics_inventory.carrier_inventory(whole)
    assert [name for name, value in expected.items() if cp.asnumpy(value).tobytes() != words[name].tobytes()] == []

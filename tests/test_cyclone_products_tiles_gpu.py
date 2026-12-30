"""The every-step cyclone products of a domain in tiles are those of the whole domain, word for word.

``--cyclone-products`` stopped at the door with ``[tiles] mode = "on"`` and at the first step where ``auto`` had cut the
domain, because it read the fields that hang on the ``DomainState``. It needs ground planes only, and those lie in the
store of a domain in tiles after every step.
"""
from types import SimpleNamespace

import pytest

cp = pytest.importorskip("cupy")


def words(plane):
    return cp.asnumpy(cp.ascontiguousarray(plane)).tobytes()


def same_products(whole, cut, started):
    """Every ground plane, the gust and the sea-level pressure of ``cut`` are those of ``whole``, which has moved on."""
    from gpuwm.core.ground_planes import FIELDS, RAIN, ground_of
    from gpuwm.tc.intensity import surface_pressure_hpa
    from gpuwm.tc_accumulator import diagnose
    assert ground_of(whole) is whole
    ground = ground_of(cut)
    assert words(whole.physics.fields["u10"]) != started
    assert [n for n in FIELDS if words(ground.physics.fields[n]) != words(whole.physics.fields[n])] == []
    held = [n for n in RAIN if whole.existing_scratch(n) is not None]
    assert "mp_rainnc" in held
    assert [n for n in RAIN if (ground.existing_scratch(n) is not None) != (n in held)] == []
    assert [n for n in held if words(ground.existing_scratch(n)) != words(whole.existing_scratch(n))] == []
    gust, pressure = diagnose(whole)
    tiled_gust, tiled_pressure = diagnose(ground)
    assert bool(cp.isfinite(gust).all()) and bool(cp.isfinite(pressure).all())
    assert words(tiled_gust) == words(gust) and words(tiled_pressure) == words(pressure)
    assert words(surface_pressure_hpa(whole)) == words(pressure)


@pytest.mark.gpu
@pytest.mark.parametrize("store", ("host", "device"))
def test_the_products_read_the_same_words_from_tiles_as_from_the_whole_domain(store):
    from gpuwm.core import streaming
    from gpuwm.core.dycore import step
    from tilestream import test_join as join
    cfg = join.join_cfg(nx=96, ny=88, nz=29, rung="+YSU PBL", dt=3.0, run_seconds=180.0)
    first, _ = join.build_domain(cfg, warmup=0)
    last, _ = join.build_domain(cfg, seed=join.SEED + 1, warmup=0)
    edges = join.domain_boundaries(cfg, first, last, seconds=3600.0)
    whole, cut = (join.build_domain(cfg, boundaries=edges, warmup=0)[0] for _ in range(2))
    options = streaming.StreamingOptions(mode="on", tile_nx=24, tile_ny=32, nbuffers=1, store=store, max_redundancy=False)
    node = SimpleNamespace(parent=None, cfg=SimpleNamespace(grid_id=1))
    tiles = streaming.make_stepper(cut, cfg, options, build=streaming.prepared_domain_builder(node))
    cut._streamed_domain = tiles
    whole.physics.fields["xland"][...] = 2.0                    # the pressure is taken over water
    tiles.store["fields/xland"][...] = 2.0
    started = words(whole.physics.fields["u10"])
    for _ in range(4):
        step(whole, cfg, refl_10cm_due=False)
        tiles(cut, cfg, refl_10cm_due=False)
    cp.cuda.get_current_stream().synchronize()
    same_products(whole, cut, started)


@pytest.mark.gpu
@pytest.mark.parametrize("grid", ((1, 2), (2, 1)))
def test_the_products_read_the_same_words_from_a_domain_split_over_cards(grid):
    """Two parts, both on this card: what is read is what each part sends, not where it lies."""
    from gpuwm.core import streaming
    from gpuwm.core.devices import DeviceOptions
    from gpuwm.core.dycore import step
    from tilestream.ranks_gate import config, fixture, make_ranked
    cfg = config(96, 80, 12)
    whole, bundle = fixture(cfg)
    cut, _ = fixture(cfg)
    whole.physics.fields["xland"][...] = 2.0                    # the pressure is taken over water
    bundle.store["fields/xland"][...] = 2.0
    options = DeviceOptions(count=2, grid=grid, ids=(0, 0))
    split = make_ranked(bundle, cfg, streaming.ranked_decision(cfg, options), options, None, "threads")
    cut._streamed_domain = split
    started = words(whole.physics.fields["u10"])
    try:
        for _ in range(4):
            step(whole, cfg)
            split(None, cfg)
        cp.cuda.get_current_stream().synchronize()
        same_products(whole, cut, started)
    finally:
        split.tiled_run.close()

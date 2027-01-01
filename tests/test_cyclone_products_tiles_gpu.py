"""The every-step cyclone products of a domain in tiles are those of the whole domain, word for word.

``--cyclone-products`` stopped at the door with ``[tiles] mode = "on"`` and at the first step where ``auto`` had cut the
domain, because it read the fields that hang on the ``DomainState``. It needs ground planes only, and those lie in the
store of a domain in tiles after every step.
"""
from types import SimpleNamespace

import numpy as np
import pytest

cp = pytest.importorskip("cupy")


def words(plane):
    return cp.asnumpy(cp.ascontiguousarray(plane)).tobytes()


FINE, COARSE = 111.0, 12000.0       # metres: a grid whose sea-level pressure starts from the lowest level, and one from PSFC


def plain_foot(state):
    """The lowest level's pressure at the ground, in plain double precision."""
    p, th, qv, php = (cp.asnumpy(getattr(state, n)[:2]).astype(np.float64) for n in ("p", "thp", "qv", "php"))
    thb, phb = (cp.asnumpy(getattr(state, n)[:2]).astype(np.float64) for n in ("thb", "phb"))
    theta = (th[0] + thb[0]) / (1.0 + (461.6 / 287.0) * qv[0] if state.use_theta_m else 1.0)
    up = 0.5 * (php[1] + phb[1] - php[0] - phb[0]) / 9.80665
    tv = theta * (p[0] / 1.0e5) ** (2.0 / 7.0) * (1.0 + 0.608 * np.maximum(qv[0], 0.0))
    return p[0] * np.exp(9.80665 * up / (287.04 * (tv + 0.00325 * up)))


def same_products(whole, cut, started):
    """Every ground plane, the gust and the sea-level pressure of ``cut`` are those of ``whole``, which has moved on."""
    from gpuwm.core.ground_planes import FIELDS, RAIN, ground_of
    from gpuwm.tc.ground_pressure import ground_pressure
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
    # On a grid of its maps' kind the plane is PSFC itself, and on a fine one the lowest level's pressure at the ground.
    psfc = whole.physics.fields["psfc"]
    assert ground_pressure(whole, COARSE) is psfc and words(ground_pressure(ground, COARSE)) == words(psfc)
    foot = ground_pressure(whole, FINE)
    assert words(ground_pressure(ground, FINE)) == words(foot)
    assert foot.shape == psfc.shape and foot.dtype == cp.float32
    assert np.abs(cp.asnumpy(foot) - plain_foot(whole)).max() < 0.1
    assert words(foot) != words(psfc)
    for dx in (COARSE, FINE):
        gust, pressure = diagnose(whole, dx)
        tiled_gust, tiled_pressure = diagnose(ground, dx)
        assert bool(cp.isfinite(gust).all()) and bool(cp.isfinite(pressure).all())
        assert words(tiled_gust) == words(gust) and words(tiled_pressure) == words(pressure)
        assert words(surface_pressure_hpa(whole, dx)) == words(pressure)
    # The track's own fix reads the same planes, from a domain that is handed over as its state.
    from gpuwm.tc import field_products
    lat = lon = np.zeros(psfc.shape)
    for dx in (COARSE, FINE):
        asked = []
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(field_products, "diagnose_arrays", lambda raw, centre, **kwargs: asked.append(raw))
            for state in (whole, cut):
                field_products.diagnose(state, SimpleNamespace(latlon_mass=lambda: (lat, lon), dx=dx), (0.0, 0.0))
        assert [n for n in asked[0] if words(cp.asarray(asked[0][n])) != words(cp.asarray(asked[1][n]))] == []
        assert words(asked[0]["psfc"]) == words(psfc if dx == COARSE else foot)


def made_up(ground_m, ground_pa, weight_pa, *, moist, first_m=12.0):
    """One row of columns over water: the pressure at the ground and the weight of the column (Pa) set apart."""
    ground_pa, weight_pa = np.asarray(ground_pa, np.float64), np.asarray(weight_pa, np.float64)
    q, t = 0.014, 299.0
    p = ground_pa * np.exp(-9.80665 * first_m / (287.04 * (t * (1.0 + 0.608 * q) + 0.00325 * first_m)))
    theta = t * (p / 1.0e5) ** (-2.0 / 7.0) * (1.0 + (461.6 / 287.0) * q if moist else 1.0)
    faces = 9.80665 * (ground_m + np.array([0.0, 2.0 * first_m]))[:, None, None] * np.ones((2, 1, p.size))
    one = lambda a: cp.asarray(np.broadcast_to(a, (1, p.size)), cp.float32)
    fields = dict(psfc=one(weight_pa), t2=one(300.0), q2=one(0.015), xland=one(2.0))
    return SimpleNamespace(p=one(p)[None], thp=one(theta - 300.0)[None], thb=one(300.0)[None], qv=one(q)[None],
                           php=cp.asarray(faces * 0.0, cp.float32), phb=cp.asarray(faces, cp.float32), use_theta_m=int(moist),
                           ht=one(ground_m), physics=SimpleNamespace(fields=fields))


@pytest.mark.gpu
@pytest.mark.parametrize("moist", (False, True))
def test_the_centre_pressure_is_the_pressure_at_the_ground_on_a_fine_grid(moist):
    """THE BREAKAGE THIS PREVENTS: PSFC is the weight of the air column, up to 11 hPa off the pressure at the ground under a
    storm's updraft or downdraft on a 111 m grid, and the centre of a cyclone took its depth from it."""
    from gpuwm.tc.ground_pressure import ground_pressure
    from gpuwm.tc.intensity import surface_pressure_hpa
    # In balance; a low the weight hides, one it makes up; a high it hides, one it makes up.
    ground = [100000.0, 95000.0, 96000.0, 100700.0, 100000.0]
    weight = [100000.0, 95900.0, 94900.0, 100000.0, 100650.0]
    state = made_up(0.0, ground, weight, moist=moist)
    assert np.abs(cp.asnumpy(ground_pressure(state, FINE))[0] - ground).max() < 0.1
    assert np.abs(cp.asnumpy(surface_pressure_hpa(state, FINE))[0] - np.array(ground) / 100.0).max() < 0.001
    assert int(cp.argmin(surface_pressure_hpa(state, FINE))) == 1 and int(cp.argmin(surface_pressure_hpa(state, COARSE))) == 2
    assert np.array_equal(cp.asnumpy(surface_pressure_hpa(state, COARSE))[0], np.float32(weight) * np.float32(0.01))
    # Another ground: the reduction to sea level is the one it was, from the other start.
    high = made_up(400.0, ground, ground, moist=moist)
    assert np.abs(cp.asnumpy(surface_pressure_hpa(high, FINE) - surface_pressure_hpa(high, COARSE))).max() < 0.002
    # A lowest level too far up to stand for the ground, or without a pressure, leaves PSFC.
    for spoil in (lambda s: s.phb.__setitem__(1, 9.80665 * 1200.0), lambda s: s.p.fill(0.0), lambda s: s.p.fill(cp.nan)):
        spoilt = made_up(0.0, ground, weight, moist=moist)
        spoil(spoilt)
        assert words(ground_pressure(spoilt, FINE)) == words(spoilt.physics.fields["psfc"])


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
        # Made on each card from its part, not from a store that is sent for; it reads the driver of the parts from outside.
        from gpuwm.tc.ground_pressure import _of_the_parts, ground_pressure
        assert words(_of_the_parts(split.tiled_run)) == words(ground_pressure(whole, FINE))
        same_products(whole, cut, started)
    finally:
        split.tiled_run.close()

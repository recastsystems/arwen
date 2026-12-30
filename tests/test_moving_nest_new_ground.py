"""A nest moved over a parent with a known pattern holds that pattern on its new ground, and its own on the old."""
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import requires_gpu

from gpuwm.core.nest_interp import mask_donor_index
from gpuwm.ingest.moved_ground import LAPSE, MovedColumns, STATICS, capture_columns
from gpuwm.ingest.relocation_continuation import stage_relocation_continuation

ATTRS = {"MMINLU": "MODIFIED_IGBP_MODIS_NOAH", "ISWATER": 17, "ISLAKE": 21, "ISICE": 15}
GRASS, SEA, LAKE = 10, 17, 21
SAND, LOAM = 1, 6
RATIO, NY, NX = 3, 60, 66
PNY, PNX = 50, 64
FROM, TO = (12, 14), (20, 11)                       # (i, j) of the nest in its parent, 1-based


def nest(place, **run):
    run = SimpleNamespace(nx=NX, ny=NY, nz=5, **run)
    return SimpleNamespace(grid_id=2, i_parent_start=place[0], j_parent_start=place[1], parent_grid_ratio=RATIO,
                           run=run)


def statics(shape, category=None, height=None, soil=None):
    category = np.full(shape, GRASS) if category is None else category
    return {"LU_INDEX": category.astype(np.float32), "LANDMASK": (~np.isin(category, (SEA, LAKE))).astype(np.float32),
            "HGT_M": np.zeros(shape, np.float32) if height is None else height,
            "SCT_DOM": np.full(shape, LOAM, np.float32) if soil is None else soil}


def coordinates(place=TO):
    """Each nest cell's place in parent cells, counted from 0."""
    (ci, dx), (cj, dy) = (mask_donor_index(n, RATIO, p) for n, p in zip((NX, NY), place))
    return np.meshgrid(cj + dy, ci + dx, indexing="ij")


def moved(parent_fields, ours, theirs, *, old=None, columns=None, terrain=None, **run):
    """The staged move FROM -> TO, with the mask of the cells the nest reached."""
    from gpuwm.ingest.moved_ground import ParentGround
    parent = SimpleNamespace(state=SimpleNamespace(physics=SimpleNamespace(fields=parent_fields), ht=theirs["HGT_M"]))
    captured = {"grid_id": 2, "i_parent_start": FROM[0], "j_parent_start": FROM[1], "columns": columns or {},
                "fields": {name: np.full((*value.shape[:-2], NY, NX), -999.0, np.float32)
                           for name, value in (old or parent_fields).items()}, "static_fields": {}}
    new = nest(TO, **run)
    out = stage_relocation_continuation(
        captured, new, ours, parent_node=parent,
        parent_ground=lambda cells: ParentGround(new, parent, ours, theirs, ATTRS, terrain=terrain, new=cells))
    reached = np.ones((NY, NX), bool)
    (dst_j, _), (dst_i, _) = out.plan.window((NY, NX))
    reached[dst_j, dst_i] = False
    assert reached.sum() > 1500
    return out, reached


@pytest.fixture(autouse=True)
def same_statics(monkeypatch):
    import gpuwm.ingest.relocation_init as init
    monkeypatch.setattr(init, "overlap_statics_mismatches", lambda *_: {"pass": True, "mismatched_fields": {}})


def test_new_ground_holds_the_parents_pattern_and_old_ground_its_own():
    y, x = np.mgrid[0:PNY, 0:PNX]
    pattern = (290.0 + 0.25 * x - 0.5 * y).astype(np.float32)
    fields = {"tsk": pattern, "tslb": np.stack([pattern + layer for layer in range(9)]), "canwat": pattern}
    out, reached = moved(fields, statics((NY, NX)), statics((PNY, PNX)))
    cy, cx = coordinates()
    want = 290.0 + 0.25 * cx - 0.5 * cy
    for name, extra in (("tsk", 0.0), ("canwat", 0.0)):
        assert np.abs(out.land[name] - want - extra)[reached].max() < 1e-4
        assert (out.land[name][~reached] == -999.0).all()
    for layer in range(9):
        assert np.abs(out.land["tslb"][layer] - want - layer)[reached].max() < 1e-4
    assert out.ground.receipt()["same_kind_around"] == reached.sum()


def test_water_comes_from_water_land_from_land_and_lake_from_lake():
    theirs = np.full((PNY, PNX), GRASS)
    theirs[:, 36:] = SEA
    theirs[20:23, 20:24] = LAKE
    cy, cx = coordinates()
    ours = np.full((NY, NX), GRASS)
    ours[cx > 34.3] = SEA                           # a coast that is not the parent's
    ours[(cy < 15) & (cx < 30)] = LAKE              # a lake the parent does not see there
    value = np.select([theirs == SEA, theirs == LAKE], [280.0, 270.0], 310.0).astype(np.float32)
    air = np.broadcast_to(np.arange(PNX, dtype=np.float32), (5, PNY, PNX))
    out, reached = moved({"tsk": value, "qke": air}, statics((NY, NX), ours), statics((PNY, PNX), theirs),
                         old={"tsk": value}, columns={"qke": np.zeros((5, NY, NX), np.float32)})
    got, counts = out.land["tsk"], out.ground.receipt()
    for kind, temperature in ((GRASS, 310.0), (SEA, 280.0), (LAKE, 270.0)):
        cells = reached & (ours == kind)
        assert cells.any() and np.abs(got[cells] - temperature).max() < 1e-4, kind
    assert counts["same_kind_nearest"] > 0 and counts["no_such_kind"] == 0
    assert np.abs(out.columns.values["qke"] - cx)[:, reached].max() < 1e-4       # the air has no coast


def test_open_water_is_not_filled_from_sea_ice():
    sea = np.full((PNY, PNX), SEA)
    ice = np.zeros((PNY, PNX), np.float32)
    ice[:, ::2] = 1.0
    fields = {"tsk": np.where(ice > 0, 250.0, 275.0).astype(np.float32), "xice": ice}
    out, reached = moved(fields, statics((NY, NX), np.full((NY, NX), SEA)), statics((PNY, PNX), sea))
    got = out.land["tsk"][reached]
    assert set(np.unique(np.round(got, 3))) == {250.0, 275.0}
    assert (out.land["xice"][reached] == (got < 260)).all()


def test_land_temperature_follows_the_nests_own_height_and_water_does_not():
    ours = np.full((NY, NX), GRASS)
    ours[:, -4:] = SEA
    height = np.where(ours == SEA, 0.0, 1200.0).astype(np.float32)
    theirs = np.full((PNY, PNX), GRASS)
    theirs[:, 40:] = SEA
    fields = {"tsk": np.full((PNY, PNX), 300.0, np.float32), "soilt1": np.full((PNY, PNX), 299.0, np.float32)}
    out, reached = moved(fields, statics((NY, NX), ours, height), statics((PNY, PNX), theirs,
                                                                          np.full((PNY, PNX), 200.0, np.float32)))
    land = reached & (ours == GRASS)
    assert np.abs(out.land["tsk"][land] - (300.0 - 1000.0 * LAPSE)).max() < 1e-4
    assert np.abs(out.land["soilt1"][land] - (299.0 - 1000.0 * LAPSE)).max() < 1e-4
    assert (out.land["tsk"][reached & (ours == SEA)] == 300.0).all()


def test_soil_moisture_keeps_its_wetness_on_the_nests_soil_type():
    from gpuwm.core.noah import load_tables, pack_params
    from gpuwm.ingest.soil_downscale import soil_texture_bounds
    dry, full, _ = soil_texture_bounds(np.array([LOAM, SAND]), pack_params(load_tables(mminlu=ATTRS["MMINLU"])))
    wetness = 0.4
    loam, sand = dry + wetness * (full - dry)
    fields = {"smois": np.full((9, PNY, PNX), loam, np.float32), "sh2o": np.full((9, PNY, PNX), loam / 2, np.float32)}
    out, reached = moved(fields, statics((NY, NX), soil=np.full((NY, NX), SAND, np.float32)), statics((PNY, PNX)))
    assert np.abs(out.land["smois"][:, reached] - sand).max() < 1e-6
    assert np.abs(out.land["sh2o"][:, reached] - sand / 2).max() < 1e-6
    assert not np.isclose(loam, sand, atol=0.02)


def test_the_schemes_own_state_moves_with_the_ground():
    y, x = np.mgrid[0:PNY, 0:PNX]
    theirs = {"qke": np.broadcast_to(1.0 + 0.1 * x, (5, PNY, PNX)).astype(np.float32),
              "acrunoff": (0.5 * y).astype(np.float32), "kpbl": np.full((PNY, PNX), 7, np.int32)}
    rng = np.random.default_rng(3)
    mine = {"qke": rng.random((5, NY, NX), np.float32), "acrunoff": rng.random((NY, NX), np.float32),
            "kpbl": np.full((NY, NX), 3, np.int32), "znt": rng.random((NY, NX), np.float32),
            "isltyp": np.ones((NY, NX), np.int32)}
    columns = capture_columns(SimpleNamespace(fields=mine), (NY, NX))
    assert "isltyp" in STATICS and set(columns) == set(mine) - {"isltyp"}
    out, reached = moved(theirs, statics((NY, NX)), statics((PNY, PNX)), old={}, columns=columns)
    rebuilt = {name: np.full_like(value, 0) + 42 for name, value in mine.items()}
    out.columns.install(SimpleNamespace(fields=rebuilt))
    cy, cx = coordinates()
    assert np.abs(rebuilt["qke"] - (1.0 + 0.1 * cx))[:, reached].max() < 1e-5
    assert np.abs(rebuilt["acrunoff"] - 0.5 * cy)[reached].max() < 1e-5
    assert (rebuilt["kpbl"][reached] == 7).all() and (rebuilt["znt"][reached] == 42).all()
    (dst_j, src_j), (dst_i, src_i) = out.plan.window((NY, NX))
    for name in columns:
        assert np.array_equal(rebuilt[name][..., dst_j, dst_i], mine[name][..., src_j, src_i]), name
    assert (rebuilt["isltyp"] == 42).all()

    slab = {name: np.full_like(value, 0)[..., 10:40, :] + 42 for name, value in mine.items()}
    out.columns.install(SimpleNamespace(fields=slab), (slice(10, 40), slice(None)))
    for name in rebuilt:
        assert np.array_equal(slab[name], rebuilt[name][..., 10:40, :]), name


def test_the_nests_own_edge_does_not_stay_behind_as_a_line():
    """The outermost row and column are held to the parent's edge and have seen another sky than the nest."""
    fields = {"tsk": np.full((PNY, PNX), 290.0, np.float32)}
    ours, theirs = statics((NY, NX)), statics((PNY, PNX))
    out, reached = moved(fields, ours, theirs, nested=True, spec_zone=1,
                         columns={"znt": np.full((NY, NX), 0.1, np.float32)})
    (dst_j, src_j), (dst_i, src_i) = out.plan.window((NY, NX))
    edge = np.zeros((NY, NX), bool)
    edge[[0, -1]] = edge[:, [0, -1]] = True
    behind = np.zeros((NY, NX), bool)
    behind[dst_j, dst_i] = edge[src_j, src_i]
    assert behind.sum() > 80 and (out.land["tsk"][reached | behind] == 290.0).all()
    assert (out.land["tsk"][~reached & ~behind] == -999.0).all()
    assert (out.columns.known["znt"] == ~reached).all() and (out.columns.values["znt"][~reached] == np.float32(0.1)).all()


def test_without_a_parent_record_the_nearest_old_column_still_fills():
    new, ones = nest(TO), np.ones((NY, NX), np.float32)
    captured = {"grid_id": 2, "i_parent_start": FROM[0], "j_parent_start": FROM[1], "fields": {"tsk": 300 * ones},
                "columns": {"qke": np.ones((5, NY, NX), np.float32)}, "static_fields": {}}
    out = stage_relocation_continuation(captured, new, statics((NY, NX)))
    assert out.ground is None and (out.land["tsk"] == 300).all() and (out.columns.values["qke"] == 1).all()
    assert isinstance(out.columns, MovedColumns)


def test_sea_ice_the_threshold_made_moves_as_sea_ice():
    """seaice_threshold makes ice of freezing water whose XICE stays 0; a rebuilt nest cannot see that in XICE."""
    from gpuwm.ingest.moved_ground import threshold_sea_ice
    from gpuwm.ingest.nest_spawn_init import spawn_land_state_from_parent
    sea, ours = statics((PNY, PNX), np.full((PNY, PNX), SEA)), statics((NY, NX), np.full((NY, NX), SEA))
    soil = np.full((PNY, PNX), 14, np.int32)
    soil[:, 34:] = 16
    parent = {"isltyp": soil, "xice": np.zeros((PNY, PNX), np.float32),
              "xland": np.where(soil == 16, 1.0, 2.0).astype(np.float32)}
    mine = np.where(np.arange(NX) < 5, 16, 14) * np.ones((NY, 1), np.int32)
    run = SimpleNamespace(seaice_threshold=271.4, sf_surface_physics=3)
    runs_as = np.where(mine == 16, 1.0, 2.0).astype(np.float32)
    assert threshold_sea_ice(SimpleNamespace(), mine, runs_as, ours["LANDMASK"]) is None
    assert not threshold_sea_ice(run, mine, runs_as, np.ones((NY, NX))).any()    # a glacier's soil is 16 as well
    assert not threshold_sea_ice(run, mine, np.full((NY, NX), 2.0), ours["LANDMASK"]).any()    # nor a lake model's ice
    ice = threshold_sea_ice(run, mine, runs_as, ours["LANDMASK"])
    from gpuwm.ingest.moved_ground import ParentGround
    node = SimpleNamespace(cfg=SimpleNamespace(grid_id=1), state=SimpleNamespace(
        physics=SimpleNamespace(fields=parent), ht=sea["HGT_M"]))
    new = nest(TO, seaice_threshold=271.4, sf_surface_physics=3)
    out = stage_relocation_continuation(
        {"grid_id": 2, "i_parent_start": FROM[0], "j_parent_start": FROM[1], "columns": {},
         "fields": {"sea_ice_cells": ice}, "static_fields": {}}, new, ours, parent_node=node,
        parent_ground=lambda cells: ParentGround(new, node, ours, sea, ATTRS, new=cells))
    got = out.land["sea_ice_cells"]
    (dst_j, src_j), (dst_i, src_i) = out.plan.window((NY, NX))
    reached = np.ones((NY, NX), bool)
    reached[dst_j, dst_i] = False
    _, cx = coordinates()
    assert np.array_equal(got[dst_j, dst_i], ice[src_j, src_i])
    assert (got[reached & (cx > 34.5)] == 1).all() and (got[reached & (cx < 32.5)] == 0).all()
    born = spawn_land_state_from_parent(new, node, static_fields=ours, parent_static_fields=sea, landuse_attrs=ATTRS)
    assert np.array_equal(born["fields"]["sea_ice_cells"] >= 0.5, cx > 33.4)


def test_a_noahmp_nest_keeps_the_ice_in_its_half_thawed_soil_at_a_move(monkeypatch):
    """NOAHMP_INIT, which the rebuilt driver runs, makes all water of a layer at the freezing point liquid: every move
    took the ice out of half-thawed soil in the whole nest."""
    from gpuwm.core.noahmp_driver import LandUseIdentity, noahmp_init_column
    levels = lambda value, shape: np.full((4, *shape), value, np.float32)
    theirs = {"smois": levels(0.30, (PNY, PNX)), "sh2o": levels(0.12, (PNY, PNX)), "tslb": levels(273.16, (PNY, PNX))}
    out, reached = moved(theirs, statics((NY, NX)), statics((PNY, PNX)), sf_surface_physics=4)
    identity = LandUseIdentity(isice=15, isurban=13, iswater=17, isbarren=16, natural=14, lcz=tuple(range(51, 62)))
    start = noahmp_init_column(
        nsoil=4, dzs=(0.1, 0.3, 0.6, 1.0), fndsnowh=True, identity=identity, vegtyp=GRASS, soiltyp=LOAM, xice=0.0,
        tsk=273.16, lai=1.0, bexp=5.25, smcmax=0.439, psisat=0.355, sla=50.0, snow=0.0, snowh=0.0,
        tslb=np.full(4, 273.16), smois=np.full(4, 0.30), zsnsoxy=np.zeros(7), tsnoxy=np.zeros(3), snicexy=np.zeros(3),
        snliqxy=np.zeros(3), cropcat=0)
    assert np.allclose(start.sh2o, 0.30)
    rebuilt = {"sh2o": np.broadcast_to(start.sh2o[:, None, None], (4, NY, NX)).copy()}
    out.columns.install(SimpleNamespace(fields=rebuilt))
    assert (rebuilt["sh2o"][:, ~reached] == out.land["sh2o"][:, ~reached]).all()
    assert (rebuilt["sh2o"][:, reached] == start.sh2o[0]).all()        # new ground starts as the scheme starts it
    slab = {"sh2o": np.zeros((4, 7, NX), np.float32)}
    out.columns.install(SimpleNamespace(fields=slab), (slice(20, 27), slice(None)))
    assert (slab["sh2o"][:, ~reached[20:27]] == -999.0).all()
    # WRF keeps what NOAHMP_INIT writes at a move, and so does its exact mode.
    import gpuwm.wrf_exact as wrf_exact
    monkeypatch.setattr(wrf_exact, "ENABLED", True)
    out, _ = moved(theirs, statics((NY, NX)), statics((PNY, PNX)), sf_surface_physics=4)
    assert "sh2o" not in out.columns.values


def messy_move(put, put_parent):
    """A move over coasts, a lake, heights and soils, the nest's arrays held by ``put``, its parent's by the other."""
    from gpuwm.core.physics_continuation import shift_carriers
    from gpuwm.ingest.moved_ground import ParentGround
    rng = np.random.default_rng(11)
    kinds = [rng.choice([GRASS, SEA, LAKE], shape, p=(0.7, 0.25, 0.05)) for shape in ((NY, NX), (PNY, PNX))]
    ours, theirs = (statics(kind.shape, kind, (900 * rng.random(kind.shape)).astype(np.float32),
                            rng.choice([SAND, LOAM], kind.shape).astype(np.float32)) for kind in kinds)
    theirs["LU_INDEX"][:, 38:] = theirs["LU_INDEX"][:, 38:].clip(max=GRASS)     # no water to be had in the east
    layers = {"tslb": (9,), "smois": (9,), "sh2o": (9,), "qke": (5,)}
    names = ("tsk", "canwat", "xice", "tslb", "smois", "sh2o", "qke", "acrunoff", "hfx", "znt")

    def fields(shape):
        made = {name: rng.random((*layers.get(name, ()), *shape), np.float32) for name in names}
        return {**made, "kpbl": rng.integers(1, 40, shape).astype(np.int32)}

    mine, parents, rebuilt = fields((NY, NX)), fields((PNY, PNX)), fields((NY, NX))
    del parents["hfx"]                                        # what the parent does not hold comes from old columns
    mine, rebuilt = ({name: put(value) for name, value in made.items()} for made in (mine, rebuilt))
    parents["qke"][0] *= 10.0 ** rng.integers(-45, -34, (PNY, PNX))       # smaller than the card can tell from zero
    parents = {name: put_parent(value) for name, value in parents.items()}
    land = ("tsk", "canwat", "xice", "tslb", "smois", "sh2o")
    parent = SimpleNamespace(state=SimpleNamespace(physics=SimpleNamespace(fields=parents), ht=put_parent(theirs["HGT_M"])))
    driver = SimpleNamespace(fields=mine)
    captured = {"grid_id": 2, "i_parent_start": FROM[0], "j_parent_start": FROM[1], "static_fields": {},
                "columns": capture_columns(driver, (NY, NX), skip=land), "fields": {name: mine[name] for name in land}}
    new = nest(TO, nested=True, spec_zone=1)
    out = stage_relocation_continuation(
        captured, new, ours, parent_node=parent,
        parent_ground=lambda cells: ParentGround(new, parent, ours, theirs, ATTRS, new=cells))
    out.columns.install(SimpleNamespace(fields=rebuilt))
    # The schemes' own carriers: a flux, a level field and a running total, which starts at zero on new ground.
    carried = shift_carriers({name: mine[name] for name in ("hfx", "qke", "acrunoff", "kpbl")}, out.plan, out.fill,
                             ground=out.ground)
    return {**{"land " + k: v for k, v in out.land.items()}, **{"carried " + k: v for k, v in carried.items()},
            **rebuilt}, out.ground.receipt()


@requires_gpu
def test_a_nest_on_the_card_gets_the_words_a_nest_in_host_memory_gets():
    import cupy as cp
    (host, receipt), (card, card_receipt) = (messy_move(put, cp.asarray) for put in (np.asarray, cp.asarray))
    assert receipt == card_receipt and receipt["same_kind_nearest"] > 0
    assert set(host) == set(card) and len(host) == 21
    for name, value in host.items():
        assert isinstance(card[name], cp.ndarray), name
        got = card[name].get()
        assert got.dtype == value.dtype and got.tobytes() == value.tobytes(), name


@requires_gpu
def test_a_parent_in_main_memory_gives_the_words_a_parent_on_the_card_gives():
    import cupy as cp
    (host, receipt), (card, card_receipt) = (messy_move(put, put) for put in (np.asarray, cp.asarray))
    assert receipt == card_receipt
    for name, value in host.items():
        assert card[name].get().tobytes() == value.tobytes(), name

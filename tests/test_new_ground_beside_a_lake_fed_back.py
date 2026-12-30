"""After two-way feedback a parent cell holds the nest's own surface: new ground takes it for what stands there now."""
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.ingest.moved_ground import ICE, LAKE, LAND, SEA, ParentGround, ground_kind, statics_in_force

ATTRS = {"MMINLU": "MODIFIED_IGBP_MODIS_NOAH", "ISWATER": 17, "ISLAKE": 21, "ISICE": 15}
GRASS, LOAM, SAND = 10, 6, 1
SHAPE = NY, NX = 30, 34


def parent(category, **cells):
    """The parent's map, and its live surface where the nest has fed ``cells`` back: name = (cells, category, ice)."""
    static = {"LU_INDEX": category.astype(np.float32), "LANDMASK": (~np.isin(category, (17, 21))).astype(np.float32),
              "HGT_M": np.zeros(SHAPE, np.float32), "SCT_DOM": np.full(SHAPE, LOAM, np.float32)}
    wet = np.isin(category, (17, 21))
    fields = {"ivgtyp": category.astype(np.int32), "xland": np.where(wet, 2.0, 1.0).astype(np.float32),
              "isltyp": np.where(wet, 14, LOAM).astype(np.int32), "xice": np.zeros(SHAPE, np.float32),
              "tsk": np.where(wet, 280.0, 265.0).astype(np.float32), "snow": np.where(wet, 0.0, 90.0).astype(np.float32),
              "smois": np.broadcast_to(np.where(wet, 1.0, 0.25).astype(np.float32), (4, *SHAPE)).copy()}
    for where, use, ice in cells.values():
        water = use in (17, 21)
        fields["ivgtyp"][where] = 15 if ice else use
        fields["xland"][where] = 2.0 if water and not ice else 1.0
        fields["isltyp"][where] = 16 if ice else 14 if water else SAND
        fields["xice"][where] = ice
        fields["tsk"][where] = 250.0 if ice else 279.0 if water else 266.0
        fields["snow"][where] = 20.0 if ice else 0.0 if water else 88.0
        fields["smois"][:, where[0], where[1]] = 1.0 if water else 0.2
    state = SimpleNamespace(physics=SimpleNamespace(fields=fields), ht=static["HGT_M"])
    return static, SimpleNamespace(state=state)


FROZEN, OPEN, FIELD = (np.array([12, 12, 13]), np.array([15, 16, 15])), (np.array([20]), np.array([10])), (np.array([5]), np.array([25]))


def fed_back():
    category = np.full(SHAPE, GRASS)
    category[4:7, 24:27] = 21                                   # the parent's own lake; the nest has land in its middle
    return parent(category, frozen=(FROZEN, 21, 1.0), open=(OPEN, 21, 0.0), field=(FIELD, GRASS, 0.0))


def ground(static, node, ours, new=None):
    nest = SimpleNamespace(grid_id=2, i_parent_start=2, j_parent_start=2, parent_grid_ratio=3,
                           run=SimpleNamespace(nx=ours.shape[1], ny=ours.shape[0], nz=5))
    mine = {"LU_INDEX": ours.astype(np.float32), "LANDMASK": (~np.isin(ours, (17, 21))).astype(np.float32),
            "HGT_M": np.zeros(ours.shape, np.float32), "SCT_DOM": np.full(ours.shape, LOAM, np.float32)}
    return ParentGround(nest, node, mine, static, ATTRS, new=np.ones(ours.shape, bool) if new is None else new)


def test_new_land_beside_a_frozen_lake_the_nest_fed_back_has_no_ice():
    static, node = fed_back()
    ours = np.full((3 * 26, 3 * 30), GRASS)
    got = {}
    for name, map_ in (("the map", static), ("in force", statics_in_force(static, node, ATTRS))):
        out = ground(map_, node, ours)
        got[name] = {field: out.values(field, () if field != "smois" else (4,)) for field in ("xice", "tsk", "snow", "smois")}
    assert (got["the map"]["xice"] > 0).sum() > 20               # what a run stopped at
    new = got["in force"]
    assert (new["xice"] == 0).all()
    assert new["tsk"].min() > 264.99 and new["tsk"].max() < 266.01
    assert new["snow"].min() > 87.99 and new["smois"].max() < 0.5


def test_what_stands_on_each_cell_now():
    static, node = fed_back()
    out = statics_in_force(static, node, ATTRS)
    kind = ground_kind(out, ATTRS)
    assert (kind[FROZEN] == LAKE).all() and (kind[OPEN] == LAKE).all() and (kind[FIELD] == LAND).all()
    assert (out["LANDMASK"][FROZEN] == 0).all() and out["LANDMASK"][FIELD] == 1
    assert out["SCT_DOM"][FIELD] == SAND                         # its moisture is that of the nest's soil
    rest = np.ones(SHAPE, bool)
    for cells in (FROZEN, OPEN, FIELD):
        rest[cells] = False
    for name in static:
        assert (np.asarray(out[name])[rest] == static[name][rest]).all(), name
    assert static["LU_INDEX"][FROZEN][0] == GRASS                # the parent's own map is not written


def test_the_parents_own_ice_stays_on_its_own_water():
    category = np.full(SHAPE, 17)
    category[:, :6], category[:, 6:12], category[:, 12:15] = GRASS, 21, 15
    static, node = parent(category)
    ice = node.state.physics.fields["xice"]
    ice[:, 9:12] = ice[:, 20:] = 1.0
    node.state.physics.fields["ivgtyp"][:, 20:] = node.state.physics.fields["ivgtyp"][:, 9:12] = 15
    node.state.physics.fields["ivgtyp"][:, 18:20] = 15           # ice that has melted under a scheme without WRF's class change
    node.state.physics.fields["xland"][:, 18:] = 1.0
    out = statics_in_force(static, node, ATTRS)
    for name in static:
        assert (np.asarray(out[name]) == static[name]).all(), name
    assert set(np.unique(ground_kind(out, ATTRS))) == {LAND, SEA, LAKE, ICE}


def test_a_running_lake_has_the_category_of_open_water_and_is_a_lake():
    """Read as sea, the lakes of a two-way parent gave a lake the nest reached nothing."""
    category = np.full(SHAPE, GRASS)
    category[8:16, 8:16], category[:, 24:] = 21, 17
    static, node = parent(category)
    fields = node.state.physics.fields
    fields["lakemask"] = (category == 21).astype(np.float32)
    fields["ivgtyp"][category == 21] = 17
    fields["tsk"][category == 21] = 290.0
    fields["lakemask"][20, 10], fields["ivgtyp"][20, 10], fields["xland"][20, 10] = 1.0, 17, 2.0      # the nest's own lake
    out = statics_in_force(static, node, ATTRS)
    kind = ground_kind(out, ATTRS)
    assert (kind[category == 21] == LAKE).all() and (kind[category == 17] == SEA).all() and kind[20, 10] == LAKE
    ours = np.full((3 * 26, 3 * 30), GRASS)
    ours[24:36, 24:36] = 21
    lake = ground(out, node, ours)
    assert np.abs(lake.values("tsk", ())[(ours == 21).ravel()] - 290.0).max() < 1e-4 and lake.counts["no_such_kind"] == 0


@pytest.mark.parametrize("feedback", (0, 1))
def test_a_move_and_a_birth_ask_for_the_ground_in_force_only_under_two_way_nesting(feedback):
    from gpuwm import runtime
    static, node = fed_back()
    taken = runtime._ground_in_force(SimpleNamespace(feedback=feedback), static, node, ATTRS)
    assert (taken is static) == (feedback == 0)
    preparer = object.__new__(runtime.RealRelocationChildPreparer)
    preparer.exp = SimpleNamespace(feedback=feedback)
    node._footprint_static_fields = static
    preparer._landuse_attrs = lambda *_: ATTRS
    ours = np.full((30, 30), GRASS)
    mine = {"LU_INDEX": ours.astype(np.float32), "LANDMASK": np.ones(ours.shape, np.float32),
            "HGT_M": np.zeros(ours.shape, np.float32), "SCT_DOM": np.full(ours.shape, LOAM, np.float32)}
    nest = SimpleNamespace(grid_id=2, i_parent_start=12, j_parent_start=9, parent_grid_ratio=3,
                           run=SimpleNamespace(nx=30, ny=30, nz=5))
    built = preparer._parent_ground(nest, node, mine)(np.ones(ours.shape, bool))
    assert ((built.values("xice", ()) > 0).any()) == (feedback == 0)


def test_a_streamed_parent_is_read_from_its_store():
    static, node = fed_back()
    whole = statics_in_force(static, node, ATTRS)
    store = {"fields/" + name: value for name, value in node.state.physics.fields.items()}
    streamed = SimpleNamespace(state=SimpleNamespace(_streamed_domain=SimpleNamespace(store=store), physics=None))
    out = statics_in_force(static, streamed, ATTRS)
    for name in whole:
        assert (np.asarray(out[name]) == np.asarray(whole[name])).all(), name

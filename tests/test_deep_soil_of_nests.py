"""TMN of a moved, a newborn and a downscaled nest is one the land model can run on, as after a cold start.

The map holds 0 on water and under ice, and a geo_em file also on islands its coarse source does not know.  RUC writes TMN into its lowest
soil level at every step: a nest over the Gulf of St Lawrence stood on 0 K under all of its sea ice right after a move.
"""
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_netcdf_bridge
from test_moving_nest_new_ground import (ATTRS, FROM, GRASS, NX, NY, PNX, PNY, SEA, TO, coordinates, nest,
                                         same_statics, statics)  # noqa: F401
from test_offline_child_ice_thickness import WHEN, _parent

SKIN, CLIMATE, OWN, PARENTS, ICE = 263.0, 279.5, 281.25, 283.0, np.float32(271.4)


def ground(shape):
    """Land in the west with islands the map does not know, sea in the east with ice on a part of it."""
    category = np.full(shape, GRASS)
    category[:, shape[1] // 2:] = SEA
    ice = np.zeros(shape, np.float32)
    ice[:, -(shape[1] // 5):] = 1.0
    static = statics(shape, category)
    static["TMN"] = np.where(category == GRASS, CLIMATE, 0.0).astype(np.float32)
    island = np.zeros(shape, bool)
    island[::7, 3::11] = category[::7, 3::11] == GRASS
    static["TMN"][island] = -0.0065 * 40.0
    return static, ice, island


def staged(ours, *, kept_tmn=OWN, parent_tmn=PARENTS):
    """The staged move of a nest whose own TMN is ``kept_tmn`` everywhere, and the cells it reached."""
    from gpuwm.ingest.moved_ground import ParentGround
    from gpuwm.ingest.relocation_continuation import stage_relocation_continuation
    theirs = statics((PNY, PNX))
    fields = {"tsk": np.full((PNY, PNX), SKIN, np.float32)}
    if parent_tmn is not None:
        fields["tmn"] = np.full((PNY, PNX), parent_tmn, np.float32)
    parent = SimpleNamespace(state=SimpleNamespace(physics=SimpleNamespace(fields=fields), ht=theirs["HGT_M"]))
    captured = {"grid_id": 2, "i_parent_start": FROM[0], "j_parent_start": FROM[1], "columns": {}, "static_fields": {},
                "fields": {"tsk": np.full((NY, NX), SKIN, np.float32)},
                "deep_soil": np.full((NY, NX), kept_tmn, np.float32)}
    new = nest(TO)
    out = stage_relocation_continuation(
        captured, new, ours, parent_node=parent,
        parent_ground=lambda cells: ParentGround(new, parent, ours, theirs, ATTRS, new=cells))
    reached = np.ones((NY, NX), bool)
    (dst_j, _), (dst_i, _) = out.plan.window((NY, NX))
    reached[dst_j, dst_i] = False
    return out.land, reached


@pytest.fixture
def driver_tmn(monkeypatch):
    """The TMN ``rebuild_child_driver_from_land_state`` hands the driver's constructor."""
    import gpuwm.core.cam_ozone as cam_ozone
    import gpuwm.core.landuse as landuse
    import gpuwm.core.physics as physics
    import gpuwm.ingest.vegetation as vegetation
    import gpuwm.runtime as runtime

    class Given(Exception):
        pass

    def use(category, *, xice, landmask, **_):
        ice = (np.asarray(landmask) < 0.5) & (np.broadcast_to(xice, np.shape(category)) >= 0.5)
        return SimpleNamespace(ivgtyp=np.where(ice, ATTRS["ISICE"], np.asarray(category)).astype(np.int32))

    def build(*_args, **given):
        raise Given(given["tmn"])

    monkeypatch.setattr(vegetation, "climatology", lambda static, now: 0.5)
    monkeypatch.setattr(runtime, "declared_constant_glw", lambda exp: None)
    monkeypatch.setattr(landuse, "surface_leaf_area", lambda cfg, lai, now: None)
    monkeypatch.setattr(landuse, "usemonalb_landuse_inputs", lambda *_: {})
    monkeypatch.setattr(landuse, "initialize_landuse", use)
    monkeypatch.setattr(cam_ozone, "cam_ozone_setup", lambda **_: None)
    monkeypatch.setattr(physics, "initialize_physics", build)

    def run(static, land, scheme=3):
        with pytest.raises(Given) as given:
            runtime.rebuild_child_driver_from_land_state(
                exp=SimpleNamespace(start_time=datetime(2024, 2, 3)), data=None, model=None,
                initialized=SimpleNamespace(
                    static_fields={**dict.fromkeys(("GREENFRAC", "LAI12M")), **static}, state=SimpleNamespace(chem=None),
                    grid=SimpleNamespace(latlon_mass=lambda: (np.zeros((1, 3)), np.zeros((1, 3))), cen_lat=48.0)),
                child_dc=SimpleNamespace(run=SimpleNamespace(sf_surface_physics=scheme), grid_id=2),
                parent_node=SimpleNamespace(clock=SimpleNamespace(elapsed_seconds=300.0)), land=land,
                landuse_attrs=ATTRS, radiation_factory=lambda *_: None)
        return np.asarray(given.value.args[0], np.float32)
    return run


def cut(fields, tile):
    return {name: np.ascontiguousarray(value[(..., *tile)]) for name, value in fields.items()}


TILE = slice(7, 31), slice(20, 60)


def test_the_rule_is_the_cold_starts_and_the_nests_own_comes_first():
    from gpuwm.ingest.soil import deep_soil_temperature_in_use
    row = lambda *values: np.array([values], np.float32)
    mapped = row(CLIMATE, 0.0, -3.0, 0.0, np.nan, 500.0)
    land = np.array([[True, True, True, False, True, True]])
    ice = np.array([[False, False, False, True, False, False]])
    skin = np.full((1, 6), SKIN, np.float32)
    got = deep_soil_temperature_in_use(mapped, land=land, skin=skin, ice=ice)
    assert np.asarray(got, np.float32).tolist() == [[CLIMATE, SKIN, SKIN, ICE, SKIN, SKIN]]
    got = deep_soil_temperature_in_use(mapped, land=land, skin=SKIN, parent=row(*[PARENTS] * 2, 0.0, *[PARENTS] * 3))
    assert np.asarray(got, np.float32).tolist() == [[CLIMATE, PARENTS, SKIN, SKIN, PARENTS, PARENTS]]
    got = deep_soil_temperature_in_use(mapped, land=land, skin=skin, ice=ice, held=row(0.0, 0.0, OWN, OWN, 0.0, OWN))
    assert np.asarray(got, np.float32).tolist() == [[CLIMATE, SKIN, OWN, ICE, SKIN, OWN]]


def test_the_slab_schemes_is_its_own_lowest_level_and_no_map_value(driver_tmn):
    """real.exe gives the slab the soil temperature near 30 cm as TMN and lowest level (process_soil_real)."""
    ours, ice, _ = ground((NY, NX))
    land, _ = staged(ours)
    land.update(xice=ice, tslb=np.stack([np.full((NY, NX), value, np.float32) for value in (SKIN, 272.0, 271.25)]))
    assert (driver_tmn(ours, land, 1) == 271.25).all()
    assert (driver_tmn(ours, land, 2) != 271.25).all()


@pytest.mark.parametrize("scheme", (2, 3, 4))
def test_a_moved_nest_keeps_its_own_and_no_cell_holds_the_maps_zero(driver_tmn, scheme):
    ours, ice, island = ground((NY, NX))
    land, reached = staged(ours)
    land["xice"] = ice
    got = driver_tmn(ours, land, scheme)
    solid, frozen = ours["LANDMASK"] > 0.5, ice >= 0.5
    assert (got[~reached & ~frozen] == OWN).all()                           # as WRF shifts it
    plain = reached & solid & ~island
    assert plain.any() and (got[plain] == ours["TMN"][plain]).all()         # its own map, word for word as before
    assert (reached & island).any() and np.abs(got[reached & island] - PARENTS).max() < 1e-4
    assert (got[frozen] == ICE).all() and (got[reached & ~solid & ~frozen] == SKIN).all()
    assert driver_tmn(cut(ours, TILE), cut(land, TILE), scheme).tobytes() == got[TILE].tobytes()


def test_a_parent_without_one_leaves_the_skin_and_an_old_zero_is_not_carried_on(driver_tmn):
    ours, _, island = ground((NY, NX))
    land, reached = staged(ours, parent_tmn=None)
    assert (driver_tmn(ours, land)[reached & island] == SKIN).all()
    land, _ = staged(ours, kept_tmn=0.0)
    assert driver_tmn(ours, land).min() > 170.0


def test_a_newborn_has_its_own_map_and_its_parents_ground_where_the_map_has_none(driver_tmn):
    from gpuwm.ingest.nest_spawn_init import spawn_land_state_from_parent
    ours, _, island = ground((NY, NX))
    parent_use = np.full((PNY, PNX), GRASS)
    parent_use[:, 34:] = SEA
    theirs = statics((PNY, PNX), parent_use)
    ice = np.zeros((PNY, PNX), np.float32)
    ice[:, 38:] = 1.0
    # A parent hurt by an earlier version: 0 K on its own sea.
    deep = np.where(parent_use == GRASS, PARENTS, 0.0).astype(np.float32)
    fields = {"tsk": np.full((PNY, PNX), SKIN, np.float32), "xice": ice, "tmn": deep}
    parent = SimpleNamespace(cfg=SimpleNamespace(grid_id=1), state=SimpleNamespace(physics=SimpleNamespace(fields=fields)))
    child = nest(TO, sf_surface_physics=3)

    def born(**window):
        return spawn_land_state_from_parent(child, parent, static_fields=ours, parent_static_fields=theirs,
                                            landuse_attrs=ATTRS, **window)["fields"]
    land, solid = born(), ours["LANDMASK"] > 0.5
    got = driver_tmn(ours, land)
    plain, frozen = solid & ~island, ~solid & (land["xice"] >= 0.5)
    assert (got[plain] == ours["TMN"][plain]).all()
    inland = island & (coordinates()[1] < 32)
    assert inland.any() and np.abs(got[inland] - PARENTS).max() < 1e-4
    assert frozen.any() and (got[frozen] == ICE).all()
    assert (got[~solid & ~frozen] == land["tsk"][~solid & ~frozen]).all() and got.min() > 170.0
    assert driver_tmn(cut(ours, TILE), born(window=TILE)).tobytes() == got[TILE].tobytes()


@requires_netcdf_bridge
def test_a_downscaled_child_starts_on_a_deep_temperature_everywhere(tmp_path):
    from gpuwm.offline_child_geography import surface_on_child_geography
    path = _parent(tmp_path / "parent")
    flat = np.zeros((270, 270), np.float32)
    lu = flat + 17
    lu[:, 120:180] = 7
    land = lu == 7
    deep = np.where(land, 279.0, 0.0).astype(np.float32)
    deep[100:110, 130:140] = -0.2                                           # an island of the coarse map's sea
    static = {"LU_INDEX": lu, "LANDMASK": land.astype(np.float32), "SCT_DOM": np.where(land, 6, 14), "TMN": deep,
              "GREENFRAC": np.zeros((12, *flat.shape), np.float32)}
    geography = SimpleNamespace(fields=static, landuse_attrs=dict(
        MMINLU="MODIFIED_IGBP_MODIS_NOAH", ISWATER=17, ISLAKE=21, ISICE=15))
    got = surface_on_child_geography(
        path, placement=SimpleNamespace(parent_grid_ratio=27, i_parent_start=4, j_parent_start=4), geography=geography,
        num_soil_layers=4, valid_time=WHEN, terrain_child=flat).fields
    known = land & (deep > 170)
    assert (got["TMN"][known] == deep[known]).all() and got["TMN"].min() > 170.0
    assert (got["TMN"][~land] == got["TSK"][~land]).all()


@requires_netcdf_bridge
def test_a_child_on_its_parents_land_mixes_no_zero_into_its_deep_temperature(tmp_path):
    import netCDF4

    from test_offline_child_ice_thickness import _derived
    path = _parent(tmp_path / "wrfout_d01_2025-12-22_12_00_00")
    use = np.full((18, 20), 17.0, np.float32)
    use[:, 8:] = 7.0
    with netCDF4.Dataset(path, "a") as dataset:
        dataset["LU_INDEX"][0], dataset["LANDMASK"][0] = use, use == 7.0
        dataset["TMN"][0] = np.where((use == 7.0) & (np.arange(20) % 3 > 0), 280.0, 0.0)
        skin = float(dataset["TSK"][0].min())
        assert skin == float(dataset["TSK"][0].max())
    got = _derived(path).fields["TMN"]
    assert got.min() >= min(280.0, skin) - 1e-3 and got.max() <= max(280.0, skin) + 1e-3

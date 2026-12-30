"""The explicit WPS water policy, its fallback order and ice boundary."""
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.ingest import open_water, snow_placement
from gpuwm.ingest.soil import preprocess_noah_soil
from gpuwm.ingest.water_temperature import assemble_water_temperature, WPS_WATER


def _water(sst, *, lake=False, skin=291., mapped=288., **extra):
    return assemble_water_temperature(
        mapped_sst=np.array([[mapped]]), mapped_skin=np.array([[skin]]),
        source_sst=np.array(sst), source_lat=np.arange(len(sst)), source_lon=np.arange(len(sst[0])),
        target_lat=np.array([[.5]]), target_lon=np.array([[.5]]),
        target_land=np.array([[False]]), target_lake=np.array([[lake]]),
        policy=WPS_WATER, **extra)


def test_all_four_corners_even_if_center_was_mapped():
    assert _water([[277., 282.], [281., 278.]])[0].item() == 288.
    repaired = _water([[277., np.nan], [281., 279.]], lake=True,
                      mapped_lake_water=np.array([[275.]]))
    assert repaired[0].item() == 279.
    assert repaired[2]["per_provider"]["local_sea"] == 1


def test_missing_stencil_precedence_with_remote_water_and_ice():
    sst = np.zeros((3, 3))
    sst[2, 2] = 286.
    local = _water(sst, lake=True, mapped_lake_water=np.array([[272.]]),
                   ice_fraction=np.ones((1, 1)))
    assert local[0].item() == 272.
    assert _water(sst, lake=True)[0].item() == 286.
    sst[2, 2] = 0.
    assert _water(sst, source_skin=np.full((3, 3), 268.))[0].item() == 271.4
    assert _water(sst, skin=np.nan, lowest_air=np.array([[284.]]))[0].item() == 284.
    with pytest.raises(ValueError, match="no water"):
        _water(sst, skin=np.nan)


def test_mixed_layer_under_ice_uses_water_and_not_ice_skin():
    sst = np.zeros((2, 2))
    assert _water(sst, lake=True, source_skin=np.full((2, 2), 258.),
                  source_landsea=np.ones((2, 2)), source_lake_water=np.full((2, 2), 272.75),
                  lake_ice=np.array([[True]]))[0].item() == 272.75


def test_open_water_column_and_ice_skin():
    shape = (3, 4)
    land = np.zeros(shape, dtype=bool)
    land[:, 0] = True
    ice = np.zeros(shape)
    ice[:, 1] = 1.
    skin = np.where(ice > 0, 263., 288.)
    fields = dict(LANDSEA=land.astype(float), SKINTEMP=skin, XICE=ice,
                  SST=np.full(shape, 271.8), TMN=np.full(shape, 289.))
    for depth in ("000007", "007028", "028100", "100289"):
        fields["ST" + depth] = np.full(shape, 283.)
        fields["SM" + depth] = np.full(shape, .27)
    water, _, _ = assemble_water_temperature(
        mapped_sst=fields["SST"], mapped_skin=skin, target_land=land,
        target_lake=~land, policy=WPS_WATER, ice_fraction=ice)
    soil = preprocess_noah_soil(
        fields, soil_type=np.full(shape, 3.), landmask=fields["LANDSEA"],
        water_temperature=water, water_temperature_policy=WPS_WATER)
    assert np.all(soil.tsk[:, 1] == 263.)
    assert np.all(water[:, 1] == 271.8)
    assert np.all(soil.tsk[:, 0] == 288.)
    for a in (soil.tsk, soil.deep_soil_temperature, soil.soil_temperature):
        assert np.all(a[..., 2:] == 271.8)
    assert not open_water.beyond_wps(WPS_WATER)
    assert snow_placement.snow_depth_choice(SimpleNamespace(water_temperature_policy=WPS_WATER)) == "wrf"


def test_hot_shore_skin_cannot_contaminate_a_partial_sea_stencil():
    sst = [[299., np.nan], [299.6, np.nan]]
    water, _, receipt = _water(
        sst, source_skin=[[299., 322.], [299.6, 321.8]],
        source_landsea=[[0., .49], [0., .45]])
    assert water.item() == pytest.approx(299.3)
    assert receipt["per_provider"]["local_sea"] == 1


def test_winter_lake_mixed_layer_precedes_frozen_skin():
    sst = np.full((2, 2), np.nan)
    water, _, receipt = _water(
        sst, lake=True, source_skin=np.full_like(sst, 259.),
        source_landsea=np.zeros_like(sst), source_lake_water=np.full_like(sst, 273.2),
        mapped_lake_water=np.full((1, 1), 273.2))
    assert water.item() == 273.2
    assert receipt["per_provider"]["lake_mixed_layer"] == 1


@pytest.mark.parametrize("ice,expected", [(0., 0.), (.25, .25), (np.nan, 1.)])
def test_frozen_lake_depth_only_replaces_absent_sea_ice(ice, expected):
    from datetime import datetime
    from gpuwm.ingest.grib import Era5Snapshot
    from gpuwm.ingest.horiz import interpolate_era5_to_lambert
    from gpuwm.ingest.water_temperature import WaterTemperatureStatics
    from gpuwm.static.lambert import LambertGrid

    axis = np.arange(-8., 9.) * .25
    def slab(value):
        return np.full((axis.size, axis.size), value, dtype=np.float64)
    fields = dict(SST=slab(np.nan), SKINTEMP=slab(262.), T2=slab(263.),
                  LANDSEA=slab(0.), SEAICE=slab(ice), LAKE_WATER_TEMP=slab(273.2),
                  LAKE_ICE_DEPTH=slab(.08), LAKE_ICE_TEMP=slab(255.))
    snapshot = Era5Snapshot(datetime(2000, 1, 1), np.array([500., 1000.]),
                            axis + 45., axis - 80., fields)
    grid = LambertGrid(45., -80., 30., 60., -80., 3000., 3000., 10, 12)
    lake = np.ones((11, 9), dtype=bool)
    statics = WaterTemperatureStatics("test", ~lake, lake, 21, WPS_WATER)
    met = interpolate_era5_to_lambert(snapshot, grid, target_landmask=~lake,
                                     water_temperature_statics=statics,
                                     backend="cpu", workers=1)
    assert np.all(met.fields["XICE"] == expected)
    assert np.all(met.fields["SST"] == np.float32(273.2))
    assert np.all(met.fields["SKINTEMP"] == (255. if expected == 1. else 262.))


def test_incomplete_stencil_uses_all_sst_in_the_latitude_scaled_disk():
    # At 60 degrees the point three columns east is only 1.5 cells
    # distant. A fifth column or third row is outside the disk.
    sst = np.full((9, 11), np.nan)
    sst[4, 5] = 280.
    sst[4, 8] = 300.
    sst[6, 5] = 290.
    sst[4, 10] = sst[7, 5] = 350.
    temperature, _, _ = assemble_water_temperature(
        mapped_sst=None, mapped_skin=np.array([[320.]]),
        source_sst=sst, source_lat=np.arange(56., 65.), source_lon=np.arange(11.),
        target_lat=np.array([[60.]]), target_lon=np.array([[5.]]),
        target_land=np.array([[False]]), target_lake=np.array([[True]]),
        mapped_lake_water=np.array([[275.]]), policy=WPS_WATER)
    expected = (280. / .05**2 + 300. / 1.5**2 + 290. / 4.) / (1. / .05**2 + 1. / 1.5**2 + .25)
    assert temperature.item() == pytest.approx(expected, abs=1.e-11)


@pytest.mark.parametrize("kind", ["SST", "SEAICE", "neither"])
def test_lake_ice_requires_both_analyses_to_be_absent_in_two_cells(kind):
    from datetime import datetime
    from gpuwm.ingest.grib import Era5Snapshot
    from gpuwm.ingest.horiz import interpolate_era5_to_lambert
    from gpuwm.ingest.water_temperature import WaterTemperatureStatics
    from gpuwm.static.lambert import LambertGrid

    axis = np.arange(-8., 9.) * .25
    def slab(value):
        return np.full((axis.size, axis.size), value, dtype=np.float64)
    fields = dict(SST=slab(np.nan), SKINTEMP=slab(263.), T2=slab(264.),
                  LANDSEA=slab(0.), SEAICE=slab(np.nan), LAKE_WATER_TEMP=slab(273.2),
                  LAKE_ICE_DEPTH=slab(.08), LAKE_ICE_TEMP=slab(255.))
    if kind != "neither":
        fields[kind][8, 11] = 276. if kind == "SST" else 0.
    snap = Era5Snapshot(datetime(2000, 1, 1), np.array([500., 1000.]),
                        axis + 60., axis - 80., fields)
    grid = LambertGrid(60., -80., 30., 60., -80., 3000., 3000., 10, 12)
    lake = np.ones((11, 9), dtype=bool)
    met = interpolate_era5_to_lambert(
        snap, grid, target_landmask=~lake, backend="cpu", workers=1,
        water_temperature_statics=WaterTemperatureStatics("test", ~lake, lake, 21, WPS_WATER))
    assert met.fields["XICE"][5, 4] == (1. if kind == "neither" else 0.)
    assert met.fields["SST"][5, 4] == np.float32(276. if kind == "SST" else 273.2)

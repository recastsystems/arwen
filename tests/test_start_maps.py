"""The maps irrigation and Noah-MP's soil, crop and groundwater options read."""
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.ingest import start_maps
from test_metem_delayed_nest_and_tiles import _case
from test_prepared_trace_gas import numpy_as_cupy  # noqa: F401 - fixture


def _cfg(**options):
    return SimpleNamespace(**{"sf_surface_physics": 4, "opt_soil": 1, "opt_crop": 0, "opt_run": 3,
                              "opt_runsub": 0, "sf_surf_irr_scheme": 0, "irr_ph": 0, **options})


def test_the_table_asks_what_the_land_models_ask():
    from gpuwm.core.noahmp_groundwater_slab import GEOGRAPHY
    from gpuwm.core.noahmp_runoff_split import carrier_run
    from gpuwm.core.noahmp_soil_options import active_soil_inputs
    for soil in (1, 2, 3, 4):
        assert start_maps.SOIL_MAPS.get(soil, ()) == active_soil_inputs(soil)
    assert set(start_maps.GROUNDWATER_MAPS) == set(GEOGRAPHY.values())
    for run, sub in ((3, 0), (5, 0), (5, 5), (3, 5), (1, 2), (4, 3)):
        assert bool(start_maps.start_maps(_cfg(opt_run=run, opt_runsub=sub))) == (carrier_run(run, sub) == 5)
    # Another land model reads none of Noah-MP's.
    assert start_maps.start_maps(_cfg(sf_surface_physics=2, opt_soil=2, opt_crop=1, opt_run=5)) == {}


@pytest.mark.parametrize("physics, wanted", [
    ("sf_surf_irr_scheme = 1, 1, irr_daily_amount = 8., 8., irr_num_hours = 4, 4,", ("IRRIGATION",)),
    ("opt_soil = 2,", ("SOILCL1", "SOILCL2", "SOILCL3", "SOILCL4")),
    ("opt_soil = 3,", ("SOILCOMP",)),
    ("opt_crop = 1,", ("CROPTYPE", "PLANTING", "HARVEST", "SEASON_GDD")),
    ("opt_run = 5,", ("FDEPTH", "EQZWT", "RIVERBED", "RECHCLIM")),
])
def test_met_em_files_without_an_options_maps_are_refused_at_plan_review(tmp_path, monkeypatch, physics, wanted):
    """Each stopped at its physics start (or ran on NaN soil), after the whole
    preparation, also where the files held the maps."""
    from gpuwm import metem_door
    directory = _case(tmp_path, monkeypatch, max_dom=1)
    namelist = directory / "namelist.input"
    text = namelist.read_text()
    if "irr" in physics:
        text = text.replace("&physics\n", f"&physics\n {physics}\n")
    else:
        text = text.replace("sf_surface_physics = 2", "sf_surface_physics = 4") + f" &noah_mp\n {physics}\n /\n"
    namelist.write_text(text)
    with pytest.raises(ValueError) as refused:
        metem_door.resolve_metem_run(directory)
    assert all(name in str(refused.value) for name in wanted), refused.value
    assert "geogrid" in str(refused.value)
    held = metem_door._metadata

    def with_maps(path):
        item = held(path)
        item.variables.update({name: (1, item.ny, item.nx) for name in wanted})
        return item

    monkeypatch.setattr(metem_door, "_metadata", with_maps)
    run = metem_door.resolve_metem_run(directory)
    assert start_maps.start_map_names(run.experiment.root.run) == wanted


def test_a_field_no_start_file_holds_is_named_as_such():
    said = start_maps.missing_start_maps(_cfg(sf_surf_irr_scheme=1, irr_ph=2), {"IRRIGATION"})
    assert "IRR_PH_FIELD" in said and "irr_ph = 0 or 1" in said and "geogrid" not in said
    said = start_maps.missing_start_maps(_cfg(opt_soil=4), {})
    assert "BEXP_3D" in said and "opt_soil = 1, 2 or 3" in said


def test_the_prepared_start_hands_the_maps_to_the_land_model(monkeypatch, numpy_as_cupy):  # noqa: F811
    from gpuwm.ingest import hrrr_physics
    import gpuwm.core.diagnostics as diagnostics
    import gpuwm.core.landuse as landuse
    import gpuwm.core.physics as physics
    import sys
    monkeypatch.setattr(diagnostics, "update_diagnostics", lambda *a: None)
    monkeypatch.setattr(landuse, "initialize_landuse", lambda *a, **k: object())
    monkeypatch.setattr(landuse, "surface_snow_albedo", lambda *a, **k: .7)
    monkeypatch.setattr(hrrr_physics, "noah_initial_snow_albedo", lambda *a, **k: .8)
    monkeypatch.setitem(sys.modules, "gpuwm.core.radiation_composition",
                        SimpleNamespace(make_radiation=lambda *a, **k: object()))
    shape = (3, 3)
    one = np.ones(shape, np.float32)
    fields = {name: one.copy() for name in hrrr_physics._CANONICAL_SURFACE_FIELDS}
    fields.update(TSK=280*one, TMN=280*one, TSLB=np.full((4, *shape), 280.), SMOIS=np.full((4, *shape), .2),
                  SH2O=np.full((4, *shape), .2), SEAICE=0*one, SNOW=0*one, SNOWH=0*one)
    static = dict(LU_INDEX=7*one, SCT_DOM=6*one, LANDMASK=one, GREENFRAC=np.full((12, *shape), .5),
                  LAI12M=np.full((12, *shape), 2.), SNOALB=80*one, HGT_M=100*one, MAPFAC_M=1.01*one,
                  SOILCOMP=np.full((8, *shape), 30.), CROPTYPE=np.full((5, *shape), .2),
                  **{name: (i+2)*one for i, name in enumerate(
                      (*start_maps.CROP_MAPS[1:], *start_maps.GROUNDWATER_MAPS))})
    cfg = SimpleNamespace(nx=3, ny=3, sf_surface_physics=4, num_soil_layers=4, hypsometric_opt=2, rdmaxalb=True,
                          sf_sfclay_physics=2, ra_sw_physics=4, opt_soil=3, opt_crop=1, opt_run=5, opt_runsub=0)
    seen = []

    def initialize(*args, **kwargs):
        seen.append(kwargs)
        return SimpleNamespace(noah_params=None, fields={
            **{key: np.zeros(shape) for key in
               ("snoalb", "lai", "shdmin", "shdmax", "psfc", "t2", "q2", "th2", "u10", "v10")},
            "soilcomp": np.full((8, *shape), np.nan, np.float32)})

    monkeypatch.setattr(physics, "initialize_physics", initialize)

    def start():
        met = SimpleNamespace(fields=dict(LANDSEA=one, T2=280*one, SKINTEMP=280*one,
                                          U10=np.ones((3, 4)), V10=np.ones((4, 3))))
        return hrrr_physics.initialize_prepared_physics(
            SimpleNamespace(state=object(), surface_pressure=99000*one, surface_qv=.01*one), cfg, met,
            SimpleNamespace(fields=fields), static,
            dict(MMINLU="MODIFIED_IGBP_MODIS_NOAH", ISWATER=17, ISLAKE=21, ISICE=15),
            SimpleNamespace(ref_lat=38., latlon_mass=lambda: (38*one, -97*one)), datetime(2026, 7, 20), p_top=7300.)

    driver = start()
    driver = getattr(driver, "physics", driver)
    crop, water = seen[0]["noahmp_crop_inputs"], seen[0]["noahmp_groundwater_inputs"]
    assert crop["croptype"].shape == (5, *shape) and set(crop) == {"croptype", "planting", "harvest", "season_gdd"}
    np.testing.assert_array_equal(water["HGT"], static["HGT_M"])
    np.testing.assert_array_equal(water["MAPFAC_MX"], static["MAPFAC_M"])
    np.testing.assert_array_equal(water["FDEPTH"], static["FDEPTH"])
    if driver is not None:
        np.testing.assert_array_equal(driver.fields["soilcomp"], static["SOILCOMP"])
    del static["SOILCOMP"]
    with pytest.raises(ValueError, match=r"opt_soil = 3 .*SOILCOMP"):
        start()


def test_noahmp_irrigation_and_tile_drainage_take_the_files_fractions():
    """Both ran on maps of zeros from met_em files that held the fractions."""
    cfg = _cfg(opt_irr=1, opt_tdrn=1)
    names = start_maps.start_map_names(cfg)
    assert {"IRFRACT", "SIFRACT", "MIFRACT", "FIFRACT", "TD_FRACTION"} < set(names)
    static = {name: np.full((2, 2), k + 1.) for k, name in enumerate(names)}
    fields = start_maps.noahmp_field_maps(cfg, static)
    assert fields.keys() == {name.lower() for name in names} and (fields["irfract"] == static["IRFRACT"]).all()
    assert start_maps.missing_start_maps(cfg, {}) is None
    assert start_maps.noahmp_field_maps(cfg, {}) == {}
    assert start_maps.fraction_map_names(_cfg()) == ()

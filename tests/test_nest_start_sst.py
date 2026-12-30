"""A start gives its physics the source's sea temperature beside sea ice: every nest, and every prepared domain."""
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.ingest.water_temperature import start_sst_beside_ice

ICE = np.array([[0.0, 0.3, 0.3, 1.0]], np.float32)
SKIN = np.array([[280.0, 262.0, 262.0, 250.0]], np.float32)
SST = np.array([[281.0, 273.0, 0.0, 271.46]], np.float32)
WANT = np.array([[280.0, 273.0, 262.0, 271.46]], np.float32)
STATIC = {"LAI12M": None, "GREENFRAC": np.zeros((12, 1, 4)), "SCT_DOM": None, "LU_INDEX": None,
          "LANDMASK": np.zeros((1, 4), np.float32)}
ATTRS = {"MMINLU": "MODIFIED_IGBP_MODIS_NOAH", "ISWATER": 17, "ISLAKE": 21, "ISICE": 15}


class Handed(Exception):
    pass


def test_the_source_answers_beside_ice_and_the_start_elsewhere():
    assert np.array_equal(start_sst_beside_ice(SST, tsk=SKIN, xice=ICE), WANT)
    assert start_sst_beside_ice(None, tsk=SKIN, xice=ICE) is SKIN


@pytest.fixture
def quiet(monkeypatch):
    import gpuwm.core.cam_ozone as cam_ozone
    import gpuwm.core.diagnostics as diagnostics
    import gpuwm.core.landuse as landuse
    import gpuwm.core.physics as physics
    import gpuwm.core.radiation_composition as radiation
    import gpuwm.ingest.lake_physics as lake_physics
    import gpuwm.ingest.ruc_mosaic as ruc_mosaic

    def hand(*_a, sst=None, **_k):
        raise Handed(sst)
    monkeypatch.setattr(physics, "initialize_physics", hand)
    monkeypatch.setattr(diagnostics, "update_diagnostics", lambda *a: None)
    monkeypatch.setattr(landuse, "initialize_landuse", lambda *a, **k: None)
    monkeypatch.setattr(landuse, "surface_leaf_area", lambda *a: None)
    monkeypatch.setattr(cam_ozone, "cam_ozone_setup", lambda **k: None)
    monkeypatch.setattr(radiation, "make_radiation", lambda *a, **k: None)
    monkeypatch.setattr(lake_physics, "lake_physics_inputs", lambda *a: {})
    monkeypatch.setattr(ruc_mosaic, "ruc_mosaic_physics_inputs", lambda *a, **k: {})
    return monkeypatch


GRID = SimpleNamespace(latlon_mass=lambda: (np.full((1, 4), 60.0), np.full((1, 4), -60.0)), cen_lat=60.0, ref_lat=60.0)
CFG = SimpleNamespace(hypsometric_opt=1, sf_surface_physics=3, fractional_seaice=1, dfi_opt=0)
MET = SimpleNamespace(fields={"SST": SST, "SKINTEMP": SKIN})


def test_a_nest_of_a_case_takes_it(quiet):
    from gpuwm import runtime
    import gpuwm.surface_series as surface_series
    quiet.setattr(runtime, "_child_radiation_adapter", lambda *a, **k: None)
    quiet.setattr(runtime, "surface_fields_to_device", lambda *a, **k: None)
    quiet.setattr(runtime, "declared_constant_glw", lambda exp: None)
    quiet.setattr(surface_series, "bind_runtime_series", lambda cfg, *a, **k: cfg)
    quiet.setattr(runtime.GeogSelection, "from_case_data", classmethod(
        lambda cls, data, domain_id=None: SimpleNamespace(landuse_global_attrs=lambda: ATTRS)))
    nest, start = SimpleNamespace(grid_id=2, run=CFG), datetime(2026, 2, 1)
    exp = SimpleNamespace(domain=lambda _: nest, domain_start_time=lambda _: start, start_time=start,
                          root=SimpleNamespace(run=CFG))
    soil = SimpleNamespace(tsk=SKIN, xice=ICE, snow_water=None, snow_depth=None, soil_temperature=None,
                           soil_moisture=None, liquid_moisture=None, deep_soil_temperature=None)
    with pytest.raises(Handed) as handed:
        runtime.prepare_child_case(
            SimpleNamespace(real=object(), static_fields=STATIC, horizontal=MET, soil=soil, grid=GRID,
                            state=SimpleNamespace()), nest, exp=exp, data=SimpleNamespace(), forcing_times=())
    assert np.array_equal(handed.value.args[0], WANT)


def test_a_prepared_domain_takes_it(quiet):
    import gpuwm.ingest.hrrr_physics as prepared
    fields = {**dict.fromkeys(prepared._CANONICAL_SURFACE_FIELDS), "TSK": SKIN, "SEAICE": ICE,
              "LANDMASK": np.zeros((1, 4), np.float32)}
    quiet.setattr(prepared, "_validate_prepared_surface", lambda *a: fields)
    quiet.setattr(prepared, "_validate_prepared_near_surface", lambda *a: {"SKINTEMP": SKIN})
    quiet.setattr(prepared, "_seeded_initial_pblh", lambda landuse, met: landuse)
    with pytest.raises(Handed) as handed:
        prepared.initialize_prepared_physics(SimpleNamespace(state=SimpleNamespace()), CFG, MET, None, STATIC, ATTRS,
                                             GRID, datetime(2026, 2, 1))
    assert np.array_equal(handed.value.args[0], WANT)

"""Surface persistence must be horizontally addressable by the rank copier."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.core.streaming import _surface_tile_initialization_inputs, StreamingRefused
from gpuwm.core.preflight import physics_array_shapes
from gpuwm.core.lake_schema import LAKE_STATE_WORDS, LAKE_STATIC_WORDS
from test_ruc_mosaic_options import _config
from tilestream.gather import classify


MODIS, USGS = "MODIFIED_IGBP_MODIS_NOAH", "USGS"


def test_fraction_buffer_uses_source_category_counts_and_preserves_source():
    source = dict(landusef=np.full((21, 3, 5), .125, np.float32),
                  soilctop=np.full((16, 3, 5), .0625, np.float32))
    driver = SimpleNamespace(fields=source, landuse_dataset=MODIS)
    cfg = _config(mosaic_lu=1, mosaic_soil=1)
    result = _surface_tile_initialization_inputs(driver, cfg)
    for name, categories in (("landusef", 21), ("soilctop", 16)):
        assert result[name].shape == (categories, cfg.ny, cfg.nx)
        np.testing.assert_array_equal(result[name].sum(axis=0), 1.)
    assert np.all(source["landusef"] == .125)
    assert result["landuse_dataset"] == MODIS


def test_rank_cannot_invent_missing_source_fractions():
    with pytest.raises(StreamingRefused, match="no prepared landusef carrier"):
        _surface_tile_initialization_inputs(SimpleNamespace(fields={}, landuse_dataset=MODIS),
                                            _config(mosaic_lu=1))


def _pleim_xiu():
    return replace(_config(), sf_surface_physics=7, num_soil_layers=2)


@pytest.mark.parametrize("categories", [21, 24, 40])
def test_pleim_xiu_buffer_takes_the_domains_category_counts(categories):
    """Pleim-Xiu's start has no default for its fractions and picks its table by their count."""
    source = dict(landusef=np.full((categories, 3, 5), .125, np.float32),
                  soilctop=np.full((16, 3, 5), .0625, np.float32),
                  soilcbot=np.full((16, 3, 5), .0625, np.float32))
    cfg = _pleim_xiu()
    result = _surface_tile_initialization_inputs(SimpleNamespace(fields=source, landuse_dataset=USGS), cfg)
    assert result.pop("landuse_dataset") == USGS
    assert set(result) == {"landusef", "soilctop", "soilcbot"}
    for name, value in result.items():
        assert value.shape == (len(source[name]), cfg.ny, cfg.nx)
        np.testing.assert_array_equal(value.sum(axis=0), 1.)
        # Placeholders: the store's own fractions must reach the buffer with
        # the other carriers, plane for plane, before a window steps.
        assert classify(value.shape, cfg.nz, cfg.ny, cfg.nx, layers_ok=True) == "mass"


@pytest.mark.parametrize("missing", ["landusef", "soilcbot"])
def test_pleim_xiu_buffer_is_refused_without_the_domains_fractions(missing):
    fields = {name: np.ones((16, 3, 5), np.float32)
              for name in ("landusef", "soilctop", "soilcbot") if name != missing}
    with pytest.raises(StreamingRefused, match=f"Pleim-Xiu tile has no prepared {missing} carrier"):
        _surface_tile_initialization_inputs(SimpleNamespace(fields=fields, landuse_dataset=MODIS), _pleim_xiu())


def _on_land(land, **options):
    layers = {0: 4, 1: 5, 2: 4, 3: 9, 4: 4, 7: 2, 8: 3}[land]
    return replace(_config(), sf_surface_physics=land, num_soil_layers=layers, **options)


@pytest.mark.parametrize("name", [MODIS, USGS])
@pytest.mark.parametrize("settling", [0, 1, 2])
@pytest.mark.parametrize("land", [0, 1, 2, 3, 4, 7, 8])
def test_every_land_surface_reads_the_domains_own_land_use_map(land, settling, name):
    """No carrier holds the map's name: without it a buffer took the MODIS legend for a USGS domain.

    Seen in the forecast with Noah-MP and SSiB, and with the fog settling over
    the surfaces 0, 1 and 7, which keep no name themselves."""
    fields = {key: np.ones((16, 3, 5), np.float32) for key in ("landusef", "soilctop", "soilcbot")}
    whole = SimpleNamespace(fields=fields, noah_params=None, landuse_dataset=name)
    window = _surface_tile_initialization_inputs(whole, _on_land(land, grav_settling=settling))
    assert window["landuse_dataset"] == name
    from gpuwm.core.fog_settling import categories_for_landuse
    assert categories_for_landuse(window["landuse_dataset"]).dataset == {MODIS: "MODIS", USGS: "USGS"}[name]


@pytest.mark.parametrize("land", [0, 1, 2, 3, 4, 7, 8])
def test_a_domain_that_does_not_name_its_map_is_refused(land):
    for driver in (SimpleNamespace(fields={}), SimpleNamespace(fields={}, landuse_dataset=None)):
        with pytest.raises(StreamingRefused, match="does not name its land-use map"):
            _surface_tile_initialization_inputs(driver, _on_land(land))


def test_every_start_of_the_runtime_hands_the_maps_name_on():
    """Three starts left it out, so a window of theirs would name the default map."""
    import ast
    import inspect
    from gpuwm import runtime
    calls = [node for node in ast.walk(ast.parse(inspect.getsource(runtime)))
             if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "initialize_physics"]
    assert calls
    for call in calls:
        assert "landuse_dataset" in {word.arg for word in call.keywords}, call.lineno


def test_irrigation_buffer_has_the_two_maps_its_start_asks_for():
    from gpuwm.table_assets import irrigation_static_manifest
    cfg = replace(_config(), sf_surface_physics=2, num_soil_layers=4, sf_surf_irr_scheme=1,
                  irr_daily_amount=8., irr_num_hours=4, irr_freq=3, irr_ph=2)
    fields = dict(irrigation=np.full((3, 5), 40., np.float32), irr_ph_field=np.full((3, 5), 2, np.int32))
    given = _surface_tile_initialization_inputs(SimpleNamespace(fields=fields, noah_params=None, landuse_dataset=MODIS), cfg)
    made, _ = irrigation_static_manifest(
        cfg, {"IRRIGATION": given["irrigation"], "IRR_PH_FIELD": given["irr_ph_field"]})
    assert {n.lower(): a.dtype for n, a in made.items()} == {n: a.dtype for n, a in fields.items()}
    with pytest.raises(StreamingRefused, match="no prepared irr_ph_field carrier"):
        _surface_tile_initialization_inputs(
            SimpleNamespace(fields=dict(irrigation=fields["irrigation"]), noah_params=None, landuse_dataset=MODIS), cfg)


def test_sea_ice_option_buffer_has_the_maps_its_start_asks_for():
    from gpuwm.core.seaice_options import attach_inputs
    cfg = replace(_config(), sf_surface_physics=2, num_soil_layers=4, seaice_albedo_opt=2,
                  seaice_thickness_opt=1, seaice_snowdepth_opt=1)
    given = _surface_tile_initialization_inputs(SimpleNamespace(fields={}, noah_params=None, landuse_dataset=MODIS), cfg)
    fields = {}
    attach_inputs(fields, cfg, given["seaice_inputs"], (cfg.ny, cfg.nx), lambda a, shape, name: np.asarray(a))
    assert set(fields) == {"albsi", "icedepth", "snowsi"}


def test_ssib_latitude_is_geography_a_tile_gathers():
    """Its season and crops follow the latitude; a window ran at the placeholder's 35 N."""
    from tilestream.driver import _scheme_geography_owners
    owner = SimpleNamespace(device_geography=lambda: {})
    assert ("ssib", owner) in list(_scheme_geography_owners(SimpleNamespace(column_surface_params=owner)))


def test_lake_restart_planes_fit_existing_horizontal_copier():
    cfg = _config(sf_lake_physics=1, mosaic_lu=1, mosaic_soil=1)
    shapes = physics_array_shapes(cfg, lake_columns=3)
    assert shapes["fields/lake_columns"] == (LAKE_STATE_WORDS, cfg.ny, cfg.nx)
    assert shapes["fields/lake_static"] == (LAKE_STATIC_WORDS, cfg.ny, cfg.nx)
    for name in ("lake_columns", "lake_static", "lake_latitude", "landusef", "soilctop"):
        assert classify(shapes["fields/" + name], cfg.nz, cfg.ny, cfg.nx,
                        layers_ok=True) == "mass"
    assert shapes["lake/forcing"][-1] == 3
    assert shapes["lake/gather_work"] == (LAKE_STATE_WORDS, 3)

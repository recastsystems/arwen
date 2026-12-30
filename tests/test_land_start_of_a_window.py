"""Every input of a physics start: does a window of a tiled run get the domain's own, or a default?

A window's physics are built on placeholders and the gather then writes the domain's arrays over them.  What is not an
array the gather writes keeps the value the window was built with, without a message.  SSiB ran so with the latitude of the
placeholder and the MODIS legend, and Noah-MP read a USGS map with the MODIS legend; both now start from the domain.
So a new input of ``initialize_physics`` or a new land scheme fails here until its line says how a window gets it.
"""
from __future__ import annotations

import ast
import inspect
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.config import LAND_SURFACE_SCHEMES, LAND_SURFACE_SOIL_LAYERS
from gpuwm.core.physics import initialize_physics
from gpuwm.core.preflight import physics_array_shapes
from gpuwm.core.streaming import _surface_tile_initialization_inputs
from test_ruc_mosaic_options import _config

ROOT = Path(__file__).resolve().parents[1]

#: The window's build hands these to its start, from the domain.
GIVEN = {
    "landuse_dataset", "noah_params", "landusef", "soilctop", "soilcbot", "irrigation", "irr_ph_field", "seaice_inputs",
    "terrain_drag_static", "fire_static_data", "radiation", "cumulus", "lsm_cold_start"}
#: The harness hands these to every start. The gather or the domain's clock and the geography gather replace what they make.
HARNESS = {
    "radiation_start_time", "radiation_latitude", "radiation_longitude", "noahmp_start_time", "noahmp_latitude",
    "noahmp_longitude", "glw", "swdown", "thermal_inertia"}
#: Started from a default, then written by the gather: the field that carries the domain's values.
GATHERED = {
    "landmask": "landmask", "xland": "xland", "tsk": "tsk", "soil_temperature": "tslb", "soil_moisture": "smois",
    "liquid_moisture": "sh2o", "ivgtyp": "ivgtyp", "isltyp": "isltyp", "vegfra": "vegfra", "tmn": "tmn", "xice": "xice",
    "snow": "snow", "snow_depth": "snowh", "canwat": "canwat", "sst": "sst", "pblh": "pblh", "mavail": "mavail",
    "lakemask": "lakemask", "noahmp_leaf_area": "lai", "landuse": "znt"}
#: Gathered with an option of their own: the settings that carry the field, and the field.
GATHERED_WITH = {
    "imperv": (dict(sf_surface_physics=7, num_soil_layers=2), "imperv"),
    "canfra": (dict(sf_surface_physics=7, num_soil_layers=2), "canfra")}
#: Read by a cold start alone. A window makes none (``lsm_cold_start = False``) and gathers what the domain's start made.
COLD_START = {
    "lake_depth", "lake_depth_flag", "lake_mask_flag", "lake_input_skin", "lake_state_carried", "ocean_initial",
    "ocean_continuation", "ice_thickness", "noahmp_crop_inputs", "noahmp_groundwater_inputs"}
#: A window keeps the default, and why that is the domain's value or no value at all.
DEFAULT = {
    "xice_threshold": "no forecast hands one over: fractional_seaice decides, in the domain and in the window",
    "lake_iswater": "looked up by the name of the land-use map, which is given",
    "frc_urb2d": "the urban fraction is a field of the city's own carriers",
    "radiation_center_lat": "read while the domain's radiation is built; the window's is a copy of that one",
    "cam_ozone": "attached to the window from the domain's right after its start",
    "fire_grid_spec": "checks the file of fuels the domain has read; the window is given the fuels",
    "lightning_inputs": "no forecast hands one over",
    "hydro_parent_geometry": "wind farms and rivers, which a tiled run refuses",
    "wind_legacy_static": "wind farms, which a tiled run refuses"}
FORECASTS = ("gpuwm/runtime.py", "gpuwm/offline_child_run.py", "gpuwm/ingest/hrrr_physics.py")


def _inputs():
    return {name for name, p in inspect.signature(initialize_physics).parameters.items() if p.kind is p.KEYWORD_ONLY}


def test_every_input_of_a_start_says_how_a_window_gets_it():
    groups = [GIVEN, HARNESS, set(GATHERED), set(GATHERED_WITH), COLD_START, set(DEFAULT)]
    said = set().union(*groups)
    assert sum(map(len, groups)) == len(said), "an input stands in two groups"
    assert _inputs() - said == set(), "say here how a window of a tiled run gets these from the domain"
    assert said - _inputs() == set(), "these are no inputs of a start any more"


def _texts(path, *functions):
    """Every text constant in the named functions: the keys a window's build hands over are written out there."""
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    return {n.value for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) and f.name in functions
            for n in ast.walk(f) if isinstance(n, ast.Constant) and isinstance(n.value, str)}


def test_the_given_inputs_are_handed_over_by_the_build_of_a_window():
    from gpuwm.core.pxlsm_runtime import PX_FRACTIONS
    texts = _texts("gpuwm/core/streaming.py", "_surface_tile_initialization_inputs", "prepared_tile_state_factory", "make")
    assert GIVEN - texts - set(PX_FRACTIONS) == set()
    harness = ast.parse((ROOT / "tilestream/harness.py").read_text(encoding="utf-8"))
    start = next(n for f in harness.body if isinstance(f, ast.FunctionDef) and f.name == "make_physics_state"
                 for n in ast.walk(f) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "initialize_physics")
    named = ({k.arg for k in start.keywords} | {n.value for n in ast.walk(start) if isinstance(n, ast.Constant)}
             | _texts("tilestream/harness.py", "declared_carrier_kwargs", "declared_glw_kwargs", "declared_swdown_kwargs"))
    assert HARNESS - named == set()


def test_no_forecast_hands_over_what_a_window_would_not_have():
    for path in FORECASTS:
        for n in ast.walk(ast.parse((ROOT / path).read_text(encoding="utf-8"))):
            if isinstance(n, ast.Call) and getattr(n.func, "id", getattr(n.func, "attr", "")) == "initialize_physics":
                assert {k.arg for k in n.keywords} & {"xice_threshold", "lightning_inputs"} == set(), f"{path}:{n.lineno}"


def _land(scheme):
    layers = LAND_SURFACE_SOIL_LAYERS.get(scheme, 4) if hasattr(LAND_SURFACE_SOIL_LAYERS, "get") else 4
    layers = layers if isinstance(layers, int) else tuple(layers)[-1]
    return replace(_config(), sf_surface_physics=scheme, num_soil_layers=layers)


@pytest.mark.parametrize("scheme", LAND_SURFACE_SCHEMES)
def test_the_gather_carries_what_a_land_scheme_starts_from_a_default(scheme):
    held = set(physics_array_shapes(_land(scheme)))
    assert {f"fields/{name}" for name in GATHERED.values()} - held <= (
        set() if scheme else {"fields/tslb", "fields/smois", "fields/sh2o", "fields/lai"})
    for changes, field in GATHERED_WITH.values():
        assert f"fields/{field}" in physics_array_shapes(replace(_config(), **changes))


@pytest.mark.parametrize("scheme", LAND_SURFACE_SCHEMES)
def test_a_window_reads_the_domains_own_land_use_map_under_every_land_scheme(scheme):
    """The name is no array: a scheme that is not named here would read a USGS map with the MODIS legend."""
    named = SimpleNamespace(dataset_identifier="USGS", lutype="USGS", restart_identity={"dataset": "USGS"})
    owners = {2: "noah_params", 3: "ruc_params", 4: "noahmp_params", 8: "column_surface_params"}
    fields = {name: np.ones((24, 3, 5), np.float32) for name in ("landusef", "soilctop", "soilcbot")}
    driver = SimpleNamespace(fields=fields, landuse_dataset="USGS", **({owners[scheme]: named} if scheme in owners else {}))
    assert _surface_tile_initialization_inputs(driver, _land(scheme))["landuse_dataset"] == "USGS"

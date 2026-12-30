"""The soil water a start moves between two land models is the NumPy statements' word for word (gpuwm/ingest/land_state.py)."""
from __future__ import annotations

import dataclasses
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

import numpy_references
from gpuwm.ingest import field_formula, host_arrays, land_state

RULES = land_state.load_rules()
MODELS = sorted(RULES["soil_models"])
OLD = numpy_references.land_state_soils()


def same(new, was):
    if new is None or was is None:
        assert new is was
        return
    new, was = np.asarray(new), np.asarray(was)
    assert new.dtype == was.dtype and new.shape == was.shape
    apart = np.isnan(new) != np.isnan(was) if new.dtype.kind == "f" else np.zeros(new.shape, bool)
    assert not apart.any()
    known = ~np.isnan(new) if new.dtype.kind == "f" else np.ones(new.shape, bool)
    assert new[known].tobytes() == was[known].tobytes()


def cells(shape, seed=4, kind=np.float64):
    rng = np.random.default_rng(seed)
    n = int(np.prod(shape))
    lat = rng.uniform(-90, 90, n)
    lon = rng.uniform(-540, 540, n)
    lat[:n // 2], lon[:n // 2] = rng.uniform(24, 50, n // 2), rng.uniform(-125, -66, n // 2)
    lat[:4], lon[:4] = (90, -90, 45, 45), (0, 359.999999, 0, 360)
    soil = rng.integers(0, 21, n).astype(kind)
    return rng, lat.reshape(shape), lon.reshape(shape), soil.reshape(shape)


@pytest.mark.parametrize("model", MODELS)
def test_the_hydraulics_of_a_texture(model):
    soil = np.arange(-3, 40).reshape(1, 43)
    for new, was in zip(land_state._hydraulics(RULES, model, soil), OLD._hydraulics(RULES, model, soil), strict=True):
        same(new, was)


@pytest.mark.parametrize("spacing", (None, (0.1, 0.1), (0.25, 0.25), (-0.25, 0.25), (0.4, 0.3), (1.0, 1.0)))
@pytest.mark.parametrize("model", [name for name in MODELS if RULES["soil_models"][name].get("soil_class_maps")])
def test_a_sources_own_soils(model, spacing):
    rng, lat, lon, soil = cells((60, 70), kind=np.int64)
    peak = rng.uniform(0, 0.9, soil.shape)
    peak[3, :5] = np.nan, np.inf, -np.inf, 5.0, 0.0
    sources = [None] + [name for row in RULES["soil_models"][model]["soil_class_maps"]
                        for name in (*row.get("mappings", ())[:1], *row.get("map_sources", ())[:1])]
    for source in sources:
        for fields in ("mapped", "native"):
            given = dict(latitude=lat, longitude=lon, spacing_deg=spacing, moisture_fields=fields, soil_source=source)
            *new, told = land_state._source_hydraulics(RULES, model, soil, peak, **given)
            *was, said = OLD._source_hydraulics(RULES, model, soil, peak, **given)
            for one, other in zip((*new, told["_known"], told["_replaced"]), (*was, said["_known"], said["_replaced"]), strict=True):
                same(one, other)
            assert told["source_soil_class"] == said["source_soil_class"] and 0 < told["_known"].sum() < soil.size
    *new, told = land_state._source_hydraulics(RULES, model, soil, peak)
    *was, said = OLD._source_hydraulics(RULES, model, soil, peak)
    for one, other in zip(new, was, strict=True):
        same(one, other)
    assert told["source_soil_class"] == said["source_soil_class"]


@pytest.mark.parametrize("kind", (np.float32, np.float64))
@pytest.mark.parametrize("target", MODELS)
@pytest.mark.parametrize("source", MODELS)
def test_one_array_of_levels(source, target, kind):
    rng, lat, lon, soil = cells((3000,), kind=kind)
    theta = rng.uniform(0, 0.6, (4, 3000)).astype(kind)
    theta[1, 7], theta[:, 8] = np.nan, np.inf
    for given in (dict(), dict(land=rng.random(3000) < 0.6), dict(land=rng.integers(0, 2, 3000), latitude=lat, longitude=lon),
                  dict(latitude=lat, longitude=lon, source_spacing_deg=(0.25, 0.25), soil_source="era5"), dict(land=np.zeros(3000, bool))):
        try:
            was, said = OLD.soil_moisture_index_remap(theta, soil, source_model=source, target_model=target, **given)
        except Exception as error:  # noqa: BLE001 - whatever it refused, it still refuses
            with pytest.raises(type(error)):
                land_state.soil_moisture_index_remap(theta, soil, source_model=source, target_model=target, **given)
            continue
        new, told = land_state.soil_moisture_index_remap(theta, soil, source_model=source, target_model=target, **given)
        same(new, was)
        assert repr(told) == repr(said)


LADDERS = {"noah": [f"SM{top:03d}{bottom:03d}" for top, bottom in ((0, 10), (10, 40), (40, 100), (100, 200))],
           "htessel": [f"SM{top:03d}{bottom:03d}" for top, bottom in ((0, 7), (7, 28), (28, 100), (100, 289))]}


@pytest.mark.parametrize("kind", (np.float32, np.float64))
@pytest.mark.parametrize("scheme", (2, 3, 4))
@pytest.mark.parametrize("ladder", sorted(LADDERS))
def test_a_starts_fields(ladder, scheme, kind, capsys):
    rng, lat, lon, soil = cells((50, 60), kind=np.float32)
    fields = {name: rng.uniform(0, 0.5, soil.shape).astype(kind) for name in LADDERS[ladder]}
    fields["TT"] = np.ones(3)
    context = SimpleNamespace(latitude=lat, longitude=lon, moisture_fields=None)
    land, lake = (rng.random(soil.shape) < 0.7).astype(np.float32), (rng.random(soil.shape) < 0.1).astype(np.float32)
    cases = (dict(), dict(landmask=land, lake_mask=lake, context=context, source_spacing_deg=(0.25, 0.25)),
             dict(landmask=land, source_footprint_cells=(8.3, 6.1)), dict(landmask=land * 0), dict(landmask=land, context=context))
    for given in cases:
        new, told = land_state.convert_source_soil_moisture(fields, sf_surface_physics=scheme, soil_type=soil, **given)
        printed = capsys.readouterr().err
        was, said = OLD.convert_source_soil_moisture(fields, sf_surface_physics=scheme, soil_type=soil, **given)
        assert repr(told) == repr(said) and printed == capsys.readouterr().err and list(new) == list(was)
        for name in new:
            same(new[name], was[name])


@dataclasses.dataclass
class State:
    soil_moisture: np.ndarray
    liquid_moisture: np.ndarray
    level_depths: np.ndarray
    landmask: np.ndarray


@pytest.mark.parametrize("texture", (True, False))
def test_a_donor_of_the_same_model(monkeypatch, tmp_path, capsys, texture):
    rng, lat, lon, soil = cells((40, 50))
    donor = next(row for row in RULES["donors"])
    scheme = int(next(number for number, model in RULES["targets"].items() if model == donor["soil_model"]))
    depths = np.array([0.0, 0.01, 0.04, 0.1, 0.3, 0.6, 1.0, 1.6, 3.0])
    values = rng.uniform(0.05, 0.5, (9, 80, 90)).astype(np.float32)
    values[:, 10:20, 10:20], values[2, 40, 40], values[3, 41, 41] = donor["water_value"], np.nan, 0.0
    held = np.stack([rng.uniform(0.01, 0.1, (80, 90)), rng.uniform(0.2, 0.3, (80, 90)), rng.uniform(0.4, 0.5, (80, 90))])
    held[0, 50, :9] = np.nan
    x, y = rng.uniform(-3, 95, soil.shape), rng.uniform(-3, 84, soil.shape)
    state = State(rng.uniform(0, 0.5, (9, 40, 50)).astype(np.float32), rng.uniform(0, 0.5, (9, 40, 50)).astype(np.float32), depths,
                  (rng.random(soil.shape) < 0.8).astype(np.float32))
    lat, lon = np.clip(lat, 25, 48), rng.uniform(-120, -70, lon.shape)
    context = SimpleNamespace(latitude=lat, longitude=lon, valid_time=datetime(2026, 12, 1, 6))
    outcome = []
    for module in (land_state, OLD):
        given = dict(_fetch_donor_file=lambda *_: tmp_path / "donor.grib2", _decode_donor=lambda *_: (values.copy(), depths, {}),
                     _donor_grid=lambda *_: SimpleNamespace(latlon_to_ij=lambda *_: (x + 1, y + 1)), _cache_root=lambda *_: tmp_path,
                     _donor_soil=lambda *_: held if texture else None)
        call = module.apply_land_state_donor
        for name, value in given.items():
            monkeypatch.setitem(call.__globals__, name, value)
        for lake in (None, (rng.random(soil.shape) < 0).astype(np.float32)):
            outcome.append(call(state, sf_surface_physics=scheme, context=context, receipt={"source_soil_model": "other"},
                                lake_mask=lake, soil_type=soil) + (capsys.readouterr().err,))
    for (new, told, said), (was, wrote, printed) in zip(outcome[:2], outcome[2:]):
        assert "id" in told["donor"], told
        assert told == wrote and said == printed
        same(new.soil_moisture, was.soil_moisture)
        same(new.liquid_moisture, was.liquid_moisture)
    assert land_state._donor_reason(donor, context, land_state._utc(context.valid_time)) is None
    far = SimpleNamespace(latitude=-lat, longitude=lon, valid_time=context.valid_time)
    if donor.get("coverage_box"):
        said = [module._donor_reason(donor, far, land_state._utc(far.valid_time)) for module in (land_state, OLD)]
        assert said[0] == said[1] and said[0] is not None


@pytest.mark.parametrize("kind", (np.float32, np.float64, np.int32, np.int64))
def test_values_under_a_mask(kind):
    rng = np.random.default_rng(2)
    field = rng.normal(0, 1e5, (70, 90)).astype(kind)
    for flag in (rng.random(field.shape) < 0.4, np.zeros(field.shape, bool), np.ones(field.shape, bool)):
        assert host_arrays.selected(field, flag).tobytes() == field[flag].tobytes()
    with pytest.raises(ValueError, match="not on a field"):
        host_arrays.selected(field, np.ones(3, bool))


def test_the_mean_is_numpys_and_none_of_nothing():
    rng = np.random.default_rng(3)
    for n in (1, 7, 9, 129, 100003, 2**24 + 3):
        for kind in (np.float32, np.float64):
            field = rng.uniform(200, 300, n).astype(kind)
            assert field_formula.mean(field) == float(field.mean()) and host_arrays.mean(field) == field.mean()
    assert np.isnan(field_formula.mean(np.empty(0)))

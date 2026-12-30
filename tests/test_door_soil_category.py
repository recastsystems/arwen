"""Every front door hands the land-surface ingest the RECONCILED soil category.

The GFS+RUC route refusal was retired, and the death it pre-empted -- a
shoreline land column carrying the water soil category (14) under a land
``LU_INDEX`` reaching RUC's ``soilvegin`` and evaluating ``0./0.`` into
MAVAIL on the first surface call -- had a root-cause fix
(``gpuwm.core.landuse.reconciled_soil_category``, real.exe's
``module_initialize_real.F:3608-3650``) wired into the ERA5 config door and
the nested child only.  The GFS and mapped doors still handed the raw
``SCT_DOM`` to ``preprocess_land_surface_soil`` (ENG-009).  One assembly of
the reconciler's arguments now serves all four callers.
"""

from __future__ import annotations

import dataclasses
import inspect
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.ingest.soil import (SOIL_TEMPERATURE_RECONCILER_NAMES,
                               door_reconciled_soil_category)

#: MODIS-with-lakes identity, as the doors read it off the land-use table.
_ATTRS = {"ISWATER": 17, "ISLAKE": 21, "ISICE": 15}
_CROPLAND = 12
_WATER_SOIL = 14


def _shoreline():
    """Two land columns with the water soil category, one water column."""
    lu = np.array([[_CROPLAND, _CROPLAND, 17]], dtype=np.int32)
    sct = np.array([[_WATER_SOIL, 3, _WATER_SOIL]], dtype=np.int32)
    static = {"LU_INDEX": lu, "SCT_DOM": sct}
    # The GFS per-layer soil-temperature spelling is what the door decodes.
    fields = {SOIL_TEMPERATURE_RECONCILER_NAMES[2]: np.full((1, 3), 290.0, np.float32),
              "SKINTEMP": np.full((1, 3), 288.0, np.float32)}
    return static, fields


def test_a_land_column_with_the_water_soil_category_is_reconciled_to_land():
    static, fields = _shoreline()
    out = np.asarray(door_reconciled_soil_category(static, fields, _ATTRS))
    assert out.shape == (1, 3)
    assert out[0, 0] != _WATER_SOIL, "the shoreline column reached RUC as water soil"
    assert out[0, 1] == 3, "an agreeing land column is left alone"
    assert out[0, 2] == _WATER_SOIL, "a water column keeps the water soil category"
    # Idempotent: the reconciled field has no mismatching column left.
    again = door_reconciled_soil_category({**static, "SCT_DOM": out}, fields, _ATTRS)
    assert np.array_equal(np.asarray(again), out)


def test_without_a_land_use_table_the_raw_category_is_returned_and_said(capsys):
    static, fields = _shoreline()
    out = door_reconciled_soil_category(static, fields, None, route="GFS")
    assert out is static["SCT_DOM"]
    err = capsys.readouterr().err
    assert "not reconciled" in err and "--geog-root" in err
    door_reconciled_soil_category(static, fields, None)
    assert capsys.readouterr().err == ""


def _soil_initializer_calls(source: str):
    """The argument text of every ``preprocess_land_surface_soil(`` call."""
    for chunk in source.split("preprocess_land_surface_soil(")[1:]:
        depth, end = 1, 0
        for end, char in enumerate(chunk):
            depth += (char == "(") - (char == ")")
            if depth == 0:
                break
        yield chunk[:end]


def test_every_door_routes_the_soil_ingest_through_the_reconciled_category():
    """Source-level pin: no door hands the raw SCT_DOM to the SOIL initializer.

    ``initialize_landuse`` legitimately takes the raw category -- the
    reconciliation lives inside it and is idempotent -- so the pin is on the
    ``preprocess_land_surface_soil`` calls, which is where RUC's soil column
    is built and where the raw category did the damage.
    """
    from gpuwm import era5_direct, gfs_direct, mapped_direct, runtime
    from gpuwm.ingest import nest_init
    for module in (era5_direct, gfs_direct, mapped_direct, runtime, nest_init):
        source = inspect.getsource(module)
        assert "door_reconciled_soil_category(" in source, module.__name__
        calls = list(_soil_initializer_calls(source))
        assert calls, module.__name__
        for arguments in calls:
            assert 'soil_type=static["SCT_DOM"]' not in arguments, module.__name__
            assert 'soil_type=static_fields["SCT_DOM"]' not in arguments, module.__name__


def _era5_door_category(tmp_path, monkeypatch, *, landuse_attrs):
    """The soil class ``prepare_era5_wrf`` hands the soil ingest on a shoreline domain.

    The door runs as it stands up to that call; the decode and the atmosphere stop at the array fixtures
    of the worker-radar test, and the geography is three by three land cells, the middle one on water soil.
    """
    from gpuwm import era5_direct
    from test_prepare_simulated_radar import era5_array_fixture

    class Reached(Exception):
        pass

    args, _exp, _config, _wps = era5_array_fixture(tmp_path, monkeypatch)
    statics, *_ = era5_direct._static_from_geog()
    soil = np.full((3, 3), 3.0)
    soil[1, 1] = _WATER_SOIL
    statics = {**statics, "LU_INDEX": np.full((3, 3), float(_CROPLAND)), "SCT_DOM": soil}
    monkeypatch.setattr(era5_direct, "_static_from_geog", lambda *a, **k: (statics, {}, landuse_attrs))
    # The water statics are another reader of the same table; the historical selector needs none.
    monkeypatch.setattr(era5_direct, "_water_temperature_statics", lambda *a: None)
    seen = {}

    def ingest(fields, **options):
        seen.update(options)
        raise Reached

    monkeypatch.setattr(era5_direct, "preprocess_land_surface_soil", ingest)
    with pytest.raises(Reached):
        era5_direct.prepare_era5_wrf(**args)
    return np.asarray(seen["soil_type"])


def test_the_era5_preparation_builds_a_shoreline_column_as_the_soil_it_runs(tmp_path, monkeypatch):
    out = _era5_door_category(tmp_path, monkeypatch, landuse_attrs=dict(_ATTRS))
    expected = np.full((3, 3), 3)
    expected[1, 1] = 8        # silty clay loam, module_initialize_real.F:3108-3131
    np.testing.assert_array_equal(out, expected)


def _frozen_shore(shape=(4, 4)):
    """``(landmask, land use, soil class)``: all land, one column on water soil."""
    soil = np.full(shape, 3.0, np.float32)
    soil[1, 1] = _WATER_SOIL
    return np.ones(shape, np.float32), np.full(shape, float(_CROPLAND), np.float32), soil


@pytest.mark.parametrize("scheme, layers", [(2, 4), (3, 9), (4, 4)])
def test_a_met_em_start_builds_a_shoreline_column_as_the_soil_it_runs(scheme, layers):
    """Frozen ground: a column built on the water class held no ice, and the forecast runs it as silty clay loam."""
    from gpuwm.metem_forecast import metgrid_soil

    land, use, soil = _frozen_shore()
    shape = land.shape
    names = ("000007", "007028", "028100", "100289")
    column = {"SOIL_LAYERS": np.array([7.0, 28.0, 100.0, 289.0]), "ST": np.full((4,) + shape, 268.0, np.float32),
              "SM": np.full((4,) + shape, 0.3, np.float32)}
    for k, name in enumerate(names):
        column["ST" + name], column["SM" + name] = column["ST"][k], column["SM"][k]

    def start(soil_class):
        statics = {"LANDSEA": land, "SKINTEMP": 266.0 * land, "LANDMASK": land, "LU_INDEX": use,
                   "SCT_DOM": soil_class, "SOILTEMP": 275.0 * land, "HGT_M": 0.0 * land, "SNOALB": 50.0 * land,
                   "GREENFRAC": np.ones((12,) + shape, np.float32)}
        case = SimpleNamespace(
            statics=statics, shape=shape, attributes={f"FLAG_{n}": 1 for n in column if n[2:].isdigit()},
            source_orography=None, soil=column, variable_units={name: "" for name in column},
            landuse={**_ATTRS, "MMINLU": "MODIFIED_IGBP_MODIS_NOAH", "ISOILWATER": _WATER_SOIL},
            path=SimpleNamespace(name="met_em.d01.nc"), snapshot=_Snapshot())
        cfg = SimpleNamespace(sf_surface_physics=scheme, num_soil_layers=layers, rdlai2d=False)
        return metgrid_soil(case, cfg, fractional_seaice=False)

    static, _, surface, _ = start(soil)
    matched = soil.copy()
    matched[1, 1] = 8
    expected = start(matched)[2]
    for name in expected:
        np.testing.assert_array_equal(np.asarray(surface[name]), np.asarray(expected[name]), name)
    if scheme != 3:        # RUC starts its frozen share itself
        ice = np.asarray(surface["SMOIS"]) - np.asarray(surface["SH2O"])
        assert ice[:, 1, 1].min() > 0.01
    # The geography the run is handed stays the file's own.
    assert static["SCT_DOM"][1, 1] == _WATER_SOIL


@dataclasses.dataclass(frozen=True)
class _Snapshot:
    fields: dict = dataclasses.field(default_factory=dict)


@pytest.mark.parametrize("scheme", [2, 4])
def test_a_hrrr_start_builds_a_shoreline_column_as_the_soil_it_runs(scheme):
    from gpuwm.ingest.hrrr_physics import resolve_prepared_noah_surface

    land, use, soil = _frozen_shore()
    shape = land.shape
    fields = {"LANDSEA": land, "SKINTEMP": 266.0 * land, "SOILT": np.full((9,) + shape, 268.0, np.float32),
              "SOILW": np.full((9,) + shape, 0.3, np.float32), "XICE": 0.0 * land, "SNOW": 0.0 * land}
    cfg = SimpleNamespace(sf_surface_physics=scheme, num_soil_layers=4)

    def start(soil_class):
        return resolve_prepared_noah_surface(
            SimpleNamespace(fields=fields), cfg,
            {"LU_INDEX": use, "SCT_DOM": soil_class, "TMN": 275.0 * land}, landuse_attrs=_ATTRS).fields

    matched = soil.copy()
    matched[1, 1] = 8
    surface, expected = start(soil), start(matched)
    for name in expected:
        np.testing.assert_array_equal(np.asarray(surface[name]), np.asarray(expected[name]), name)
    ice = np.asarray(surface["SMOIS"]) - np.asarray(surface["SH2O"])
    assert ice[:, 1, 1].min() > 0.01


def test_every_native_preparation_names_the_land_use_table():
    """The three ways the HRRR preparation solves its surface all hand over the table the match needs."""
    import ast
    from pathlib import Path

    from tools import hrrr_single_domain_benchmark as preparer
    calls = [node for node in ast.walk(ast.parse(Path(preparer.__file__).read_text(encoding="utf-8")))
             if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "resolve_prepared_noah_surface"]
    assert len(calls) == 3
    for call in calls:
        assert "landuse_attrs" in {keyword.arg for keyword in call.keywords}, call.lineno

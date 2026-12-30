"""The shipped ERA5 NetCDF mapping reads the units Copernicus writes today and wrote before."""

from __future__ import annotations

import json
import os
from pathlib import Path

import netCDF4
import numpy as np
import pytest

from gpuwm.mapped_source import decode_mapped_source

MAPPING = Path(__file__).resolve().parent.parent / "configs" / "rw-wps-era5-netcdf.mapping.json"
#: 2020-06-01 00 and 06 UTC as each delivery writes them.
CURRENT = ("valid_time", "seconds since 1970-01-01", (1590969600, 1590991200),
           "pressure_level", "hPa", "(0 - 1)")
OLDER = ("time", "hours since 1900-01-01 00:00:00.0", (1055544, 1055550),
         "level", "millibars", "(0 - 1)")
AS_MAPPED = ("time", "hours since 1900-01-01 00:00:00", (1055544, 1055550),
             "level", "hPa", "(0-1)")


def _era5(path, spelling, **changed):
    time_name, time_units, times, level_name, level_units, mask_units = spelling
    document = json.loads(MAPPING.read_text(encoding="utf-8"))
    levels = document["coordinates"]["vertical"]["levels"]
    axes = {time_name: (times, changed.get("time", time_units)),
            level_name: (levels, level_units),
            "latitude": (np.linspace(41.0, 40.0, 5), "degrees_north"),
            "longitude": (np.linspace(260.0, 261.0, 5), "degrees_east")}
    with netCDF4.Dataset(path, "w") as dataset:
        for name, (values, units) in axes.items():
            dataset.createDimension(name, len(values))
            variable = dataset.createVariable(name, "f8", (name,))
            variable.units = units
            variable[:] = values
        for name, field in document["fields"].items():
            for number, selector in enumerate(field["selectors"]):
                dimensions = [{"time": time_name, "vertical": level_name, "y": "latitude",
                               "x": "longitude"}[axis]
                              for axis in field["source_axes"] if axis != "soil"]
                variable = dataset.createVariable(selector["name"][-1], "f4", dimensions)
                variable.units = (changed.get("mask", mask_units) if name == "land_fraction"
                                  else field["units"]["source"])
                variable[:] = {"land_fraction": 0.75, "volumetric_soil_moisture": 0.25,
                               "relative_humidity": 50.0, "surface_pressure": 95000.0,
                               "dewpoint_2m": 275.0}.get(name, 280.0) + number * 0.01
    return path


@pytest.fixture(autouse=True)
def _python_engine(monkeypatch):
    # The Rust engine's own test of these spellings is in its crate (ncdf.rs);
    # GPUWM_MAPPED_ENGINE=rust with a built engine runs these on it too.
    monkeypatch.setenv("GPUWM_MAPPED_ENGINE", os.environ.get("GPUWM_MAPPED_ENGINE", "python"))


@pytest.mark.parametrize("spelling", [CURRENT, OLDER], ids=["current", "older"])
def test_copernicus_units_read_as_the_mapping_spells_them(tmp_path, spelling):
    frames = decode_mapped_source(MAPPING, [_era5(tmp_path / "file.nc", spelling)])
    expected = decode_mapped_source(MAPPING, [_era5(tmp_path / "mapped.nc", AS_MAPPED)])
    assert [frame.valid_time.isoformat() for frame in frames] == [
        "2020-06-01T00:00:00", "2020-06-01T06:00:00"]
    for frame, same in zip(frames, expected, strict=True):
        assert frame.valid_time == same.valid_time
        assert set(frame.fields) == set(same.fields)
        for name, field in frame.fields.items():
            np.testing.assert_array_equal(field.values, same.fields[name].values)


@pytest.mark.parametrize("changed, seen", [({"mask": "%"}, "'%' differ"),
                                           ({"time": "K"}, "time units 'K' differ")])
def test_another_unit_is_refused_and_named(tmp_path, changed, seen):
    with pytest.raises(ValueError, match=seen):
        decode_mapped_source(MAPPING, [_era5(tmp_path / "file.nc", CURRENT, **changed)])


def _forecast(path, lead_units, leads):
    """The same variables as one forecast: a reference time and a lead axis."""

    document = json.loads(MAPPING.read_text(encoding="utf-8"))
    document["coordinates"]["time"]["lead"] = {
        "selector": {"name": ["lead_time"]}, "units": "hours"}
    for field in document["fields"].values():
        if "time" in field["source_axes"]:
            field["source_axes"].insert(1, "lead")
    mapping = path.with_suffix(".mapping.json")
    mapping.write_text(json.dumps(document), encoding="utf-8")
    _era5(path.with_suffix(".whole.nc"), CURRENT)
    with netCDF4.Dataset(path.with_suffix(".whole.nc")) as whole, \
            netCDF4.Dataset(path, "w") as dataset:
        for name, dimension in whole.dimensions.items():
            dataset.createDimension(name, 1 if name == "valid_time" else len(dimension))
        dataset.createDimension("lead_time", len(leads))
        lead = dataset.createVariable("lead_time", "f8", ("lead_time",))
        lead.units = lead_units
        lead[:] = leads
        for name, source in whole.variables.items():
            timed = name != "valid_time" and "valid_time" in source.dimensions
            variable = dataset.createVariable(name, source.dtype, (
                ("valid_time", "lead_time") + source.dimensions[1:] if timed
                else source.dimensions))
            variable.units = source.units
            variable[:] = source[:][None] if timed else source[:variable.shape[0]]
    return mapping


@pytest.mark.parametrize("units, leads", [("days", (0, 0.25)), ("hour", (0, 6)),
                                          ("seconds", (0, 21600))])
def test_a_lead_axis_is_counted_in_the_unit_the_file_has(tmp_path, units, leads):
    """One writer spells a 24-hourly axis in days and a 6-hourly one in hours."""

    mapping = _forecast(tmp_path / "file.nc", units, leads)
    frames = decode_mapped_source(mapping, [tmp_path / "file.nc"])
    assert [frame.valid_time.isoformat() for frame in frames] == [
        "2020-06-01T00:00:00", "2020-06-01T06:00:00"]


def test_a_lead_axis_that_is_no_duration_is_refused(tmp_path):
    mapping = _forecast(tmp_path / "file.nc", "K", (0, 1))
    with pytest.raises(ValueError, match="lead time units 'K' differ from mapping 'hours'"):
        decode_mapped_source(mapping, [tmp_path / "file.nc"])

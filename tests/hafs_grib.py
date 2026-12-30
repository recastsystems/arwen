"""Small HAFS pressure files and their same-cycle GFS analysis, in GRIB2 bytes.

Every record the packaged HAFS profile and its GFS donor read, one regular
latitude-longitude grid a file, as IEEE floats: what the mapped engine reads
of a real fetch, on a grid of a few hundred points.
"""
from __future__ import annotations

from datetime import datetime, timedelta
import json
from pathlib import Path

import numpy as np

AUTHORITIES = Path(__file__).resolve().parents[1] / "gpuwm" / "authorities"
PROFILE = "hafs-pressure-grib2-v1"
CYCLE = datetime(2026, 9, 10, 0)
#: Three-hourly, as HAFS posts them.
STEP = timedelta(hours=3)


def _signed(value, octets=4):
    """GRIB2 sign and magnitude."""
    magnitude = abs(int(round(value)))
    return (magnitude | (int(value < 0) << (8 * octets - 1))).to_bytes(octets, "big")


def message(key, level, values, latitude, longitude, valid_time):
    """One record: ``key`` is (discipline, category, parameter, level type[, (second type, value)])."""

    discipline, category, parameter, level_type = key[:4]
    second = key[4] if len(key) > 4 else None

    def section(number, size):
        data = bytearray(size)
        data[:4] = size.to_bytes(4, "big")
        data[4] = number
        return data

    s1 = section(1, 21)
    s1[5:7] = (7).to_bytes(2, "big")
    s1[9], s1[10], s1[11] = 2, 1, 1
    s1[12:14] = CYCLE.year.to_bytes(2, "big")
    s1[14:19] = bytes([CYCLE.month, CYCLE.day, CYCLE.hour, 0, 0])
    s1[20] = 1
    s3 = section(3, 72)
    s3[6:10] = values.size.to_bytes(4, "big")
    s3[14] = 6
    s3[30:34] = len(longitude).to_bytes(4, "big")
    s3[34:38] = len(latitude).to_bytes(4, "big")
    s3[46:50] = _signed(latitude[0] * 1e6)
    s3[50:54] = _signed((longitude[0] % 360) * 1e6)
    s3[54] = 48
    s3[55:59] = _signed(latitude[-1] * 1e6)
    s3[59:63] = _signed((longitude[-1] % 360) * 1e6)
    s3[63:67] = _signed((longitude[1] - longitude[0]) * 1e6)
    s3[67:71] = _signed((latitude[1] - latitude[0]) * 1e6)
    s3[71] = 0x40
    s4 = section(4, 34)
    s4[9:14] = bytes([category, parameter, 2, 0, 89])
    s4[17] = 1
    s4[18:22] = int((valid_time - CYCLE).total_seconds() // 3600).to_bytes(4, "big")
    s4[22], s4[23] = level_type, 1
    s4[24:28] = _signed(level * 10)
    s4[28] = 255 if second is None else second[0]
    if second is not None:
        s4[29] = 1
        s4[30:34] = _signed(second[1] * 10)
    s5 = section(5, 12)
    s5[5:9] = values.size.to_bytes(4, "big")
    s5[9:11] = (4).to_bytes(2, "big")
    s5[11] = 2
    s6 = section(6, 6)
    s6[5] = 255
    s7 = section(7, 5 + values.size * 8)
    s7[5:] = np.ascontiguousarray(values, dtype=">f8").tobytes()
    body = b"".join([s1, s3, s4, s5, s6, s7]) + b"7777"
    return b"GRIB\0\0" + bytes([discipline, 2]) + (16 + len(body)).to_bytes(8, "big") + body


def _selected(mapping_name):
    """``(field, (discipline, category, parameter, level type), level, second level)`` the mapping reads."""

    mapping = json.loads((AUTHORITIES / mapping_name).read_text(encoding="utf-8"))
    levels = mapping["coordinates"]["vertical"]["levels"]
    for name, field in mapping["fields"].items():
        for selector in field.get("selectors") or ():
            key = tuple(selector[part] for part in ("discipline", "category", "parameter", "level_type"))
            second = selector.get("second_level_type")
            if second is not None:
                key += ((second, selector["second_level_value"]),)
            for level in (levels if field["source_axes"][0] == "vertical"
                          else (selector.get("level_value", 0),)):
                yield name, key, float(level)


def terrain(latitude, longitude):
    """The ground under any grid: one field of position, so every grid cuts the same ground."""

    y, x = np.meshgrid(latitude, longitude, indexing="ij")
    return 40.0 + 30.0 * np.sin(y) * np.cos(x % 360)


def _values(name, level, latitude, longitude, hour):
    y, x = np.meshgrid(latitude, longitude, indexing="ij")
    ripple = 0.1 * np.cos(y) + 0.05 * np.sin(x) + 0.01 * hour
    if name == "terrain_height":
        return terrain(latitude, longitude)
    if name == "geopotential_height":
        return 7500.0 * np.log(101000.0 / level) + ripple
    if name == "air_temperature":
        return 210.0 + 88.0 * level / 100000.0 + ripple
    base = {"eastward_wind": 8.0, "northward_wind": -3.0, "eastward_wind_10m": 6.0,
            "northward_wind_10m": -2.0, "surface_pressure": 100500.0, "skin_temperature": 301.0,
            "air_temperature_2m": 300.0, "soil_temperature": 298.0, "relative_humidity": 60.0,
            "relative_humidity_2m": 70.0}
    if name in base:
        return base[name] + ripple
    fixed = {"specific_humidity_2m": 0.018, "volumetric_soil_moisture": 0.3, "land_fraction": 1.0,
             "specific_humidity": 0.018 * level / 100000.0}
    return np.full(y.shape, fixed.get(name, 0.0))


def write_file(path, mapping_name, latitude, longitude, hour, *, missing=None, gust=0.0):
    """One lead's file; ``missing`` marks the cells outside a rotated footprint, ``gust`` adds eastward wind."""

    records = []
    for name, key, level in _selected(mapping_name):
        values = _values(name, level, latitude, longitude, hour)
        if name == "eastward_wind":
            values = values + gust
        if missing is not None:
            values = np.where(missing, np.nan, values)
        records.append(message(key, level, values, latitude, longitude, CYCLE + timedelta(hours=hour)))
    path.write_bytes(b"".join(records))
    return path


def hafs_window(folder, corners, *, shape=(14, 16), step=0.25, gust=0.0):
    """One HAFS file a corner (south, west), three hours apart, and the GFS analysis over all of them."""

    folder.mkdir(parents=True, exist_ok=True)
    primary = []
    for index, (south, west) in enumerate(corners):
        primary.append(write_file(
            folder / f"09l.2026091000.hfsa.storm.atm.f{3 * index:03d}.grb2",
            "rw-wps-hafs-pressure-grib2.mapping.json",
            south + step * np.arange(shape[0]), west + step * np.arange(shape[1]), 3 * index, gust=gust))
    donor = write_file(
        folder / "gfs.t00z.pgrb2.0p25.f000", "rw-wps-earth2-gdas-donor.mapping.json",
        np.arange(15.0, 40.0, 0.5), np.arange(-90.0, -60.0, 0.5), 0)
    return primary, donor

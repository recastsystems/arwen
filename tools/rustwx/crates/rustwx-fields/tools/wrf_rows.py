#!/usr/bin/env python3
"""Writes data/wrf.json: a row of the field table for every name of a wrfout file.

    python3 tools/wrf_rows.py FIELDS.tsv PRODUCTS.tsv data/wrf.json

PRODUCTS.tsv has name and title of the product list. FIELDS.tsv has the columns name, units, description, group, display_unit, color_table, map, one line a name of gpuwm's output
vocabulary (gpuwm/io/history_selection.py and wrf_output_schema.py). What a person looks at is written by hand in NAMED; the
long tail follows from the unit and the kind of quantity.
"""
import csv
import json
import re
import sys

# name: (title, unit, how it is coloured). "=row" takes the colours of a row of fields.json.
T, FLUX = "=temperature_2m", {"two_sided": [10, 25, 50, 100, 200, 300, 400, 600], "ramp": "less-more"}
SUN = {"levels": [0, 50, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1200], "ramp": "heat", "opaque": True}
EARTH = {"levels": [100, 150, 200, 225, 250, 275, 300, 325, 350, 375, 400, 450, 500, 600], "ramp": "temperature", "opaque": True}
MJ = {"ramp": "heat"}
SHARE = {"levels": [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100], "ramp": "plain", "opaque": True}
WETSOIL = {"levels": [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50], "ramp": "moist", "opaque": True}
UP = {"levels": [2, 5, 10, 15, 20, 30, 40, 50, 60, 80, 100], "ramp": "storm", "clear": 2, "solid": 5, "pool": "max", "dark": True, "cells": True, "peak": "mph"}
WATER_KG = {"levels": [0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 3, 5, 8, 12], "ramp": "water", "clear": 0.01, "solid": 0.1, "pool": "max", "level": "max"}
WIND = {"two_sided": [5, 10, 20, 30, 40, 60, 80], "ramp": "less-more"}
LAPSE = {"levels": [3, 4, 5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9, 10], "ramp": "heat", "opaque": True}
YES = lambda color, word, no="no": {"classes": [[0, "", no], [1, color, word]]}
HELI = "=updraft_helicity"
NAMED = {
    "T2": ("2 m Temperature", "°F", T), "TH2": ("2 m Potential Temperature", "°F", {"ramp": "temperature", "opaque": True}),
    "TSK": ("Surface Skin Temperature", "°F", T), "TMN": ("Deep Soil Temperature", "°F", T), "SOILT1": ("Temperature inside the Snow", "°F", T),
    "TSNAV": ("Average Snow Temperature", "°F", T), "T_GRND2D": ("Lake Skin Temperature", "°F", T), "TSLB": ("Soil Temperature", "°F", T),
    "SST": ("Sea Surface Temperature", "°F", "=sea_temperature"), "SSTSK": ("Sea Skin Temperature", "°F", "=sea_temperature"),
    "T_LAKE_SFC": ("Lake Water Temperature", "°F", "=sea_temperature"), "Q2": ("2 m Mixing Ratio", "g/kg", "=humidity_2m"),
    "PSFC": ("Surface Pressure", "mb", {"ramp": "pressure", "opaque": True}), "MU": ("Dry Air Column Pressure, Departure from Base", "mb", {"ramp": "less-more"}),
    "MUB": ("Dry Air Column Pressure, Base State", "mb", {"ramp": "pressure", "opaque": True}),
    "U10": ("10 m East-West Wind", "mph", WIND), "V10": ("10 m North-South Wind", "mph", WIND),
    "UST": ("Friction Velocity", "mph", {"levels": [0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3], "ramp": "plain", "opaque": True}),
    "WSPD10MAX": ("10 m Wind Speed, Highest since Last Output", "mph", "=wind_gust"), "WSPD80": ("80 m Wind Speed", "mph", "=wind10"),
    "GUST10": ("10 m Wind Gust", "mph", "=wind_gust"), "MAX_GUST10": ("10 m Wind Gust, Highest since Last Output", "mph", "=wind_gust"),
    "W_UP_MAX": ("Strongest Updraft since Last Output", "mph", UP), "W_DN_MAX": ("Strongest Downdraft since Last Output", "mph", dict(UP, magnitude=True)),
    "W_MEAN": ("Mean Vertical Motion since Last Output", "mph", {"two_sided": [0.5, 1, 2, 3, 5, 10, 15, 20], "ramp": "down-up"}),
    "W": ("Vertical Motion", "mph", {"two_sided": [1, 2, 5, 10, 20, 30, 40, 60], "ramp": "down-up", "level": "size"}),
    "U": ("East-West Wind", "mph", WIND), "V": ("North-South Wind", "mph", WIND),
    # 0 Pa until the first step has counted.
    "MSLP_MAX": ("Sea-Level Pressure, Highest since Last Output", "mb", {"like": "mslp", "none": [0]}),
    "MSLP_MIN": ("Sea-Level Pressure, Lowest since Last Output", "mb", {"like": "mslp", "none": [0]}),
    "UP_HELI_MAX": ("2-5 km Updraft Helicity, Highest since Last Output", "m² s⁻²", HELI),
    "UP_HELI_MAX01": ("0-1 km Updraft Helicity, Highest since Last Output", "m² s⁻²", HELI),
    "UP_HELI_MAX02": ("0-2 km Updraft Helicity, Highest since Last Output", "m² s⁻²", HELI),
    "UP_HELI_MAX03": ("0-3 km Updraft Helicity, Highest since Last Output", "m² s⁻²", HELI),
    "UP_HELI_MAX16": ("1-6 km Updraft Helicity, Highest since Last Output", "m² s⁻²", HELI),
    "UH25": ("2-5 km Updraft Helicity", "m² s⁻²", HELI), "UH03_NOW": ("0-3 km Updraft Helicity", "m² s⁻²", HELI),
    "UH": ("2-5 km Updraft Helicity", "m² s⁻²", HELI), "UH03": ("0-3 km Updraft Helicity", "m² s⁻²", HELI),
    "UH25_MIN": ("2-5 km Clockwise Helicity, Strongest since Last Output", "m² s⁻²", (HELI, {"magnitude": True})),
    "UH03_MIN": ("0-3 km Clockwise Helicity, Strongest since Last Output", "m² s⁻²", (HELI, {"magnitude": True})),
    "UH02_MIN": ("0-2 km Clockwise Helicity, Strongest since Last Output", "m² s⁻²", (HELI, {"magnitude": True})),
    "REFL_10CM": ("Composite Reflectivity", "dBZ", "=radar_echo"), "REFD_MAX": ("1 km Reflectivity, Highest since Last Output", "dBZ", "=radar_echo"),
    "REFD": ("Lowest-Level Reflectivity", "dBZ", "=radar_echo"), "REFD_COM": ("Composite Reflectivity", "dBZ", "=radar_echo"),
    "COMPOSITE_REFL_10CM": ("Composite Reflectivity", "dBZ", "=radar_echo"), "REFL_10CM_1KM": ("1 km Reflectivity", "dBZ", "=radar_echo"),
    "GRPL_MAX": ("Column Graupel, Highest since Last Output", "kg/m²", {"levels": [0.5, 1, 2, 5, 10, 15, 20, 30, 40, 60], "ramp": "storm", "clear": 0.5, "solid": 1, "pool": "max", "dark": True, "cells": True}),
    "HAIL_MAXK1": ("Largest Hail at the Lowest Level", "inches", "=hail"), "HAIL_MAXK1_RUN": ("Largest Hail at the Lowest Level, Run So Far", "inches", "=hail"),
    "HAIL_MAX2D": ("Largest Hail in the Column", "inches", "=hail"), "HAIL_MAX2D_RUN": ("Largest Hail in the Column, Run So Far", "inches", "=hail"),
    "HAIL_DIAM_2D": ("Largest Hail in the Column", "inches", "=hail"), "HAIL_DIAM_MAX": ("Largest Hail in the Column since Last Output", "inches", "=hail"),
    "HAILCAST_DIAM_MAX": ("Hail Size Forecast, Largest", "inches", "=hail"), "HAILCAST_DIAM_MEAN": ("Hail Size Forecast, Mean", "inches", "=hail"),
    "HAILCAST_DIAM_STD": ("Hail Size Forecast, Spread", "inches", "=hail"), "HAILCAST_RUNMAX": ("Hail Size Forecast, Largest of the Run So Far", "inches", "=hail"),
    **{f"HAILCAST_DHAIL{k}": (f"Hail Size Forecast, Stone {k} of 5", "inches", "=hail") for k in range(1, 6)},
    "LTG_RATE": ("Lightning Flash Rate", "flashes/mi²/min", {"levels": [0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20], "ramp": "flash", "clear": 0.05, "solid": 0.1, "pool": "max", "dark": True, "cells": True, "given": "1/km2/min"}),
    "LTG_MAX": ("Lightning Flash Rate, Highest since Last Output", "flashes/mi²/min", {"levels": [0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20], "ramp": "flash", "clear": 0.05, "solid": 0.1, "pool": "max", "dark": True, "cells": True, "given": "1/km2/min"}),
    "LTG_LPI": ("Lightning Potential", "J/kg", {"levels": [0.1, 0.5, 1, 2, 5, 10, 20, 40, 80], "ramp": "flash", "clear": 0.1, "solid": 0.5, "pool": "max", "dark": True, "cells": True}),
    "LTG_JUMP": ("Lightning Jump (standard deviations)", "", {"levels": [1, 2, 3, 4, 5, 6, 8, 10], "ramp": "flash", "clear": 1, "solid": 2, "pool": "max", "dark": True, "cells": True}),
    "RAINNC": ("Total Rain and Melted Snow", "inches", "=rain_total"), "RAINC": ("Total Rain from the Cumulus Scheme", "inches", "=rain_total"),
    "RAINSH": ("Total Rain from Shallow Cumulus", "inches", "=rain_total"), "SNOWNC": ("Total Snow as Water", "inches", "=snow_water"),
    "GRAUPELNC": ("Total Graupel as Water", "inches", "=rain_total"), "HAILNC": ("Total Hail as Water", "inches", "=rain_total"),
    "PREC_ACC_NC": ("Rain and Melted Snow since Last Output", "inches", "=rain_total"), "PREC_ACC_C": ("Cumulus Rain since Last Output", "inches", "=rain_total"),
    "SNOW_ACC_NC": ("Snow as Water since Last Output", "inches", "=snow_water"), "GRAUP_ACC_NC": ("Graupel as Water since Last Output", "inches", "=rain_total"),
    "PRECIPFR": ("Frozen Precipitation in the Last Step", "inches", {"ramp": "snow"}), "SNOWFALLAC": ("Total Snowfall", "inches", "=snowfall"),
    "SNOWH": ("Snow Depth on the Ground", "inches", "=snow_depth"), "SNOWDP2D": ("Snow Depth on the Lake", "inches", "=snow_depth"),
    "SNOW": ("Water in the Snow on the Ground", "inches", "=snow_water"), "H2OSNO2D": ("Water in the Snow on the Lake", "inches", "=snow_water"),
    "ACSNOM": ("Total Melted Snow", "inches", "=rain_total"), "SR": ("Frozen Share of the Precipitation", "%", {"levels": [1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100], "ramp": "snow", "clear": 1, "solid": 10}),
    "RHOSNF": ("Density of New Snow", "lb/ft³", {"levels": [0, 2, 4, 6, 8, 10, 15, 20, 30, 40], "ramp": "ice", "opaque": True}),
    "CLOUDNC": ("Total Fog and Cloud Water Settled on the Ground", "inches", {"ramp": "water"}), "CLOUDNCV": ("Fog and Cloud Water Settled in the Last Step", "inches", {"ramp": "water"}),
    "CANWAT": ("Water on Leaves", "inches", {"ramp": "water"}), "SFCEVP": ("Total Evaporation", "inches", {"ramp": "moist"}),
    "SFROFF": ("Total Surface Runoff", "inches", "=rain_total"), "UDROFF": ("Total Underground Runoff", "inches", "=rain_total"), "ACRUNOFF": ("Total Runoff", "inches", "=rain_total"),
    "RUC_INFILTR": ("Water Soaking into the Soil", "in/h", "=rain_rate"), "RUC_RUNOFF1": ("Surface Runoff Rate", "in/h", "=rain_rate"),
    "RUC_RUNOFF2": ("Underground Runoff Rate", "in/h", "=rain_rate"), "RUC_SMELT": ("Snow Melt Rate", "in/h", "=rain_rate"),
    "SWDOWN": ("Sunlight at the Ground", "W/m²", SUN), "SWDNB": ("Sunlight at the Ground", "W/m²", SUN), "SWNORM": ("Sunlight on the Slope of the Ground", "W/m²", SUN),
    "SWDDIR": ("Direct Sunlight at the Ground", "W/m²", SUN), "SWDDNI": ("Direct Sunlight, Facing the Sun", "W/m²", SUN), "SWDDIF": ("Scattered Sunlight at the Ground", "W/m²", SUN),
    "SWDNBC": ("Sunlight at the Ground without Clouds", "W/m²", SUN), "SWUPB": ("Sunlight Reflected by the Ground", "W/m²", SUN), "SWUPBC": ("Sunlight Reflected by the Ground without Clouds", "W/m²", SUN),
    "SWUPT": ("Sunlight Reflected to Space", "W/m²", SUN), "SWUPTC": ("Sunlight Reflected to Space without Clouds", "W/m²", SUN),
    "SWDNT": ("Sunlight at the Top of the Air", "W/m²", dict(SUN, levels=[0, 100, 200, 300, 400, 500, 600, 800, 1000, 1200, 1400])),
    "SWDNTC": ("Sunlight at the Top of the Air without Clouds", "W/m²", dict(SUN, levels=[0, 100, 200, 300, 400, 500, 600, 800, 1000, 1200, 1400])),
    "GSW": ("Sunlight Taken Up by the Ground", "W/m²", SUN), "GLW": ("Heat Radiation from the Sky at the Ground", "W/m²", EARTH),
    "LWDNB": ("Heat Radiation from the Sky at the Ground", "W/m²", EARTH), "LWDNBC": ("Heat Radiation from the Sky without Clouds", "W/m²", EARTH),
    "LWUPB": ("Heat Radiation from the Ground", "W/m²", EARTH), "LWUPBC": ("Heat Radiation from the Ground without Clouds", "W/m²", EARTH),
    "LWDNT": ("Heat Radiation Down at the Top of the Air", "W/m²", {"ramp": "heat"}), "LWDNTC": ("Heat Radiation Down at the Top of the Air without Clouds", "W/m²", {"ramp": "heat"}),
    "OLR": ("Heat Radiation to Space", "W/m²", "=longwave_out"), "LWUPT": ("Heat Radiation to Space", "W/m²", "=longwave_out"), "LWUPTC": ("Heat Radiation to Space without Clouds", "W/m²", "=longwave_out"),
    "HFX": ("Heat from the Ground into the Air", "W/m²", FLUX), "LH": ("Evaporation Heat from the Ground", "W/m²", FLUX), "GRDFLX": ("Heat into the Soil", "W/m²", FLUX),
    "QFX": ("Evaporation Rate", "in/h", {"two_sided": [0.001, 0.0025, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04], "ramp": "dry-wet", "given": "=mm/s"}),
    "NOAHRES": ("Surface Energy Budget Residual", "W/m²", {"ramp": "less-more"}),
    "ALBEDO": ("Albedo", "%", SHARE), "ALBSOL": ("Albedo for the Sun's Height", "%", SHARE), "ALBBCK": ("Albedo without Snow", "%", SHARE), "ALBBCKSOL": ("Albedo without Snow for the Sun's Height", "%", SHARE),
    "SNOALB": ("Highest Albedo with Snow", "%", SHARE), "EMISS": ("Surface Emissivity", "%", {"levels": [85, 88, 90, 92, 94, 95, 96, 97, 98, 99, 100], "ramp": "plain", "opaque": True}),
    "VEGFRA": ("Vegetation Cover", "%", dict(SHARE, ramp="green", given="=%")), "SHDMAX": ("Highest Vegetation Cover of the Year", "%", dict(SHARE, ramp="green", given="=%")),
    "SHDMIN": ("Lowest Vegetation Cover of the Year", "%", dict(SHARE, ramp="green", given="=%")),
    "LAI": ("Leaf Area Index", "", {"levels": [0, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6], "ramp": "green", "opaque": True}),
    "SMOIS": ("Soil Moisture", "%", WETSOIL), "SH2O": ("Liquid Soil Moisture", "%", WETSOIL), "SMFR3D": ("Soil Ice", "%", {"ramp": "ice"}),
    "KEEPFR3DFLAG": ("Frozen Soil", "", YES("#7fb9ec", "frozen", "not frozen")),
    "HGT": ("Terrain Height", "feet", "=terrain"), "PBLH": ("Boundary Layer Depth", "feet", {"levels": [250, 500, 1000, 1500, 2000, 3000, 4000, 5000, 6500, 8000, 10000, 13000], "ramp": "plain", "opaque": True}),
    "KPBL": ("Model Level at the Boundary Layer Top", "", {"ramp": "plain", "opaque": True}), "KTOP_PLUME": ("Model Level of the Highest Plume Top", "", {"ramp": "plain"}),
    "ZTOP_PLUME": ("Height of the Tallest Plume", "feet", {"levels": [250, 500, 1000, 1500, 2000, 3000, 4000, 5000, 6500, 8000, 10000], "ramp": "plain", "clear": 250, "solid": 500}),
    "MAXWIDTH": ("Largest Plume Width", "feet", {"ramp": "plain"}), "MAXMF": ("Largest Plume Mass Flux", "", {"ramp": "less-more"}),
    "LAKEDEPTH2D": ("Lake Depth", "feet", {"ramp": "water"}), "LAKE_ICE_THICKNESS": ("Lake Ice Thickness", "inches", {"ramp": "ice"}), "LAKE_ICEFRAC": ("Lake Ice Cover", "%", "=sea_ice"),
    "SEAICE": ("Sea Ice Cover", "%", "=sea_ice"), "XICEM": ("Sea Ice Cover, Step Before", "%", "=sea_ice"),
    "SNOWC": ("Snow Cover", "%", {"levels": [1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100], "ramp": "snow", "clear": 1, "solid": 10}),
    "LAKEMASK": ("Lakes", "", YES("#4f8fe0", "lake", "no lake")), "LANDMASK": ("Land and Water", "", {"classes": [[0, "#4f8fe0", "water"], [1, "#b9a26a", "land"]]}),
    "XLAND": ("Land and Water", "", {"classes": [[1, "#b9a26a", "land"], [2, "#4f8fe0", "water"]]}),
    "QVG": ("Mixing Ratio at the Surface", "g/kg", "=humidity_2m"), "QSG": ("Saturation Mixing Ratio at the Surface", "g/kg", "=humidity_2m"),
    "QCG": ("Cloud Water at the Surface", "g/kg", {"ramp": "water"}), "DEW": ("Dew at the Surface", "g/kg", {"ramp": "water"}), "QVAPOR": ("Mixing Ratio", "g/kg", "=humidity_2m"),
    "QCLOUD": ("Cloud Water, Column Max", "g/kg", WATER_KG), "QRAIN": ("Rain Water, Column Max", "g/kg", dict(WATER_KG, ramp="rain")), "QSNOW": ("Snow in the Air, Column Max", "g/kg", dict(WATER_KG, ramp="snow")),
    "QICE": ("Cloud Ice, Column Max", "g/kg", dict(WATER_KG, ramp="ice")), "QGRAUP": ("Graupel, Column Max", "g/kg", dict(WATER_KG, ramp="storm")), "QHAIL": ("Hail in the Air, Column Max", "g/kg", dict(WATER_KG, ramp="storm")),
    "CLDFRA": ("Cloud Cover, Column Max", "%", ("=cloud_cover", {"level": "max"})), "CLDFRA_BL": ("Boundary Layer Cloud, Column Max", "%", ("=cloud_cover", {"level": "max"})),
    "COSZEN": ("Height of the Sun (sine)", "", {"levels": [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1], "ramp": "heat", "opaque": True}),
    "RMOL": ("Inverse Obukhov Length", "1/m", {"ramp": "less-more"}), "PSIM": ("Stability Function for Wind", "", {"ramp": "less-more"}), "PSIH": ("Stability Function for Heat", "", {"ramp": "less-more"}),
    "SFCEXC": ("Surface Exchange Coefficient", "m/s", {"ramp": "plain"}), "QNWFA2D": ("Surface Source of Water-Friendly Aerosol", "", {"ramp": "smoke"}), "QNIFA2D": ("Surface Source of Dust", "", {"ramp": "dust"}),
}
# The sixteen soil textures of WRF's SOILPARM table.
NAMED["ISLTYP"] = ("Soil Texture", "", {"classes": [[k + 1, c, n] for k, (n, c) in enumerate((
    ("sand", "#f3dc8c"), ("loamy sand", "#e6c368"), ("sandy loam", "#d9a552"), ("silt loam", "#b9c26a"), ("silt", "#8fb35a"), ("loam", "#a37b45"),
    ("sandy clay loam", "#d98350"), ("silty clay loam", "#6fa07a"), ("clay loam", "#8a5a3c"), ("sandy clay", "#c4573e"), ("silty clay", "#4f7f8c"),
    ("clay", "#7a3b3b"), ("organic", "#3f5a34"), ("water", "#4f8fe0"), ("bedrock", "#8d8d8d"), ("other", "#d0c8d8")))], "opaque": True})
KINDS = (("rain", "#a9dd9b", "#3fa84c", "#0d5c2a"), ("freezing rain", "#f7a8c0", "#e03f7c", "#920b45"), ("sleet", "#fbc986", "#ee861f", "#a34a05"),
         ("mix", "#cfb6e6", "#935fc4", "#55228a"), ("snow", "#a6cff2", "#3b86d6", "#0f3d94"))
# What the import works out of a file, by the names it stores (without `wrf_`).
STORED = {
    # Three shades a kind: under 0.04, 0.04 to 0.16 and over 0.16 inches of water an hour (1 and 4 mm).
    "precip_type_rate": ("Precipitation Type and Rate", "", {"classes": [[-1, "", "dry"]] + [[3 * k + n, c, kind[0]] for k, kind in enumerate(KINDS) for n, c in enumerate(kind[1:])],
                         "note": "Darker: over 0.04 and over 0.16 in/h"}),
    "bri": ("Bulk Richardson Number", "", {"levels": [0, 10, 20, 30, 40, 50, 75, 100, 200, 500], "ramp": "plain", "opaque": True}),
    "bulk_shear": ("0-6 km Bulk Shear", "mph", "=shear_0_6km"), "ebwd": ("Effective Bulk Shear", "mph", "=shear_0_6km"),
    "bunkers_rm_u": ("Right-Moving Storm Motion, East-West", "mph", WIND), "bunkers_rm_v": ("Right-Moving Storm Motion, North-South", "mph", WIND),
    "bunkers_lm_u": ("Left-Moving Storm Motion, East-West", "mph", WIND), "bunkers_lm_v": ("Left-Moving Storm Motion, North-South", "mph", WIND),
    "mean_wind_1": ("0-6 km Mean Wind, East-West", "mph", WIND), "mean_wind_2": ("0-6 km Mean Wind, North-South", "mph", WIND),
    "mean_wind_0_6km_1": ("0-6 km Mean Wind, East-West", "mph", WIND), "mean_wind_0_6km_2": ("0-6 km Mean Wind, North-South", "mph", WIND),
    "uvmet10_u": ("10 m East-West Wind", "mph", WIND), "uvmet10_v": ("10 m North-South Wind", "mph", WIND),
    "cape": ("CAPE", "J/kg", "=cape"), "effective_cape": ("Effective-Layer CAPE", "J/kg", "=cape"), "cin": ("CIN", "J/kg", "=cin"),
    "srh": ("0-3 km Storm-Relative Helicity", "m² s⁻²", "=helicity_0_3km"), "effective_srh": ("Effective Storm-Relative Helicity", "m² s⁻²", "=helicity_0_3km"),
    "effective_inflow_base": ("Effective Inflow Layer, Base", "feet", {"ramp": "plain", "opaque": True}), "effective_inflow_top": ("Effective Inflow Layer, Top", "feet", {"ramp": "plain", "opaque": True}),
    "critical_angle": ("Critical Angle", "°", {"levels": [0, 20, 40, 60, 80, 90, 100, 120, 140, 160, 180], "ramp": "less-more", "opaque": True}),
    "cloudfrac_low": ("Low Cloud Cover", "%", "=cloud_cover"), "cloudfrac_mid": ("Middle Cloud Cover", "%", "=cloud_cover"), "cloudfrac_high": ("High Cloud Cover", "%", "=cloud_cover"),
    "ctt": ("Cloud-Top Temperature", "°F", {"levels": [-110, -90, -75, -60, -45, -30, -15, 0, 15, 32, 50, 70, 90], "ramp": "satellite", "opaque": True, "pool": "min"}),
    "dp2m": ("2 m Dew Point", "°F", "=dewpoint_2m"), "tv2m": ("2 m Virtual Temperature", "°F", T), "rh2m": ("2 m Relative Humidity", "%", "=relative_humidity_2m"), "pw": ("Precipitable Water", "inches", "=precipitable_water"),
    "slp": ("Sea-Level Pressure", "mb", "=mslp"), "terrain": ("Terrain Height", "feet", "=terrain"), "wspd10": ("10 m Wind Speed", "mph", "=wind10"),
    "wdir10": ("10 m Wind Direction", "", {"classes": [[0, "#3f74c8", "north"], [1, "#8258ab", "northeast"], [2, "#d8506a", "east"], [3, "#e0532d", "southeast"], [4, "#f9b045", "south"], [5, "#bcd968", "southwest"], [6, "#66bfae", "west"], [7, "#79c0ea", "northwest"], [8, "#3f74c8", "north"]], "factor": 0.0222222222}),
    "fosberg": ("Fosberg Fire Weather Index", "", {"levels": [0, 10, 20, 30, 40, 50, 60, 70, 80, 100], "ramp": "heat", "clear": 10, "solid": 30}),
    "haines": ("Haines Index", "", {"classes": [[2, "#cfe3b0", "2 very low"], [3, "#8cc9a0", "3 very low"], [4, "#f0ea7a", "4 low"], [5, "#f28636", "5 moderate"], [6, "#c21f2c", "6 high"]]}),
    "hdw": ("Hot-Dry-Windy Index", "", {"levels": [10, 25, 50, 75, 100, 150, 200, 300, 400, 500, 750], "ramp": "heat", "clear": 10, "solid": 75}),
    "ship": ("Significant Hail Parameter", "", {"levels": [0.1, 0.25, 0.5, 1, 1.5, 2, 3, 4, 5], "ramp": "storm", "clear": 0.1, "solid": 0.5, "pool": "max"}),
    "freezing_level": ("Freezing Level above the Ground", "feet", "=freezing_level"), "wet_bulb_0": ("Height of 32 °F Wet Bulb above the Ground", "feet", "=freezing_level"),
    "snow_level_ft": ("Snow Level", "feet", "=freezing_level"), "lapse_rate": ("700-500 mb Lapse Rate", "°C/km", LAPSE), "lapse_rate_700_500": ("700-500 mb Lapse Rate", "°C/km", LAPSE),
    "lapse_rate_0_3km": ("0-3 km Lapse Rate", "°C/km", LAPSE),
}
def SPREAD(*levels, ramp="water"):
    """How far members stand apart, or a day's lowest from its highest: levels of its own a quantity, bare under the first."""
    return {"levels": list(levels), "ramp": ramp, "clear": levels[0], "solid": levels[1]}


APART_F = dict(SPREAD(0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 15, ramp="heat"), difference=True)
RANGE_F = {"levels": [0, 5, 10, 15, 20, 25, 30, 35, 40, 50, 60], "ramp": "heat", "difference": True, "opaque": True}
CHANCE = {"levels": [5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95], "ramp": "storm", "clear": 5, "solid": 10}
DANGER = {"levels": [0.1, 0.5, 1, 2, 3, 4, 6, 8, 12, 16], "ramp": "storm", "clear": 0.1, "solid": 1, "pool": "max"}
BOLT = {"levels": [0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20], "ramp": "flash", "clear": 0.05, "solid": 0.1, "pool": "max", "dark": True, "cells": True}
VORT = {"levels": [5, 10, 14, 18, 22, 26, 30, 40, 50, 75, 100], "ramp": "heat", "clear": 5, "solid": 18}
VAPOR = {"levels": [100, 200, 250, 300, 400, 500, 600, 800, 1000, 1250], "ramp": "water", "clear": 100, "solid": 250}
HEIGHT = {"ramp": "temperature", "opaque": True}
# Smoke in the whole column: the ordinary map's steps.
SMOKED = SPREAD(20, 40, 80, 160, 320, 640, ramp="smoke")
# Flashes a second in one cell, counted in millionths: the ordinary map's steps, 0.0000001 to 1, and bare under the first.
FLASHES = {"levels": [0.1, 1, 10, 100, 1000, 10000, 100000, 1000000], "ramp": "flash", "clear": 0.1, "solid": 1, "pool": "max", "dark": True, "cells": True}
# The product list, by the first pattern that fits its name: unit, colours, and a title where its own does not read well.
PRODUCTS = [
    (r"var:temperature_(\d+)hpa", "°F", T, "{} mb Temperature"), (r"var:dewpoint_(\d+)hpa", "°F", "=dewpoint_2m", "{} mb Dew Point"),
    (r"var:relative_humidity_(\d+)hpa", "%", "=relative_humidity_2m", "{} mb Relative Humidity"), (r"var:geopotential_height_(\d+)hpa", "feet", HEIGHT, "Height of the {} mb Level"),
    (r"var:absolute_vorticity_(\d+)hpa", "10⁻⁵ s⁻¹", VORT, "{} mb Absolute Vorticity"), (r"var:u_wind_(\d+)hpa", "mph", WIND, "{} mb East-West Wind"), (r"var:v_wind_(\d+)hpa", "mph", WIND, "{} mb North-South Wind"),
    (r"(\d+)mb_u_wind", "mph", WIND, "{} mb East-West Wind"), (r"(\d+)mb_v_wind", "mph", WIND, "{} mb North-South Wind"),
    (r"var:u_10m|10m_u_wind", "mph", WIND, "10 m East-West Wind"), (r"var:v_10m|10m_v_wind", "mph", WIND, "10 m North-South Wind"), (r"var:wind_speed_10m", "mph", "=wind10", "10 m Wind Speed"),
    (r"var:mslp", "mb", "=mslp", "Sea-Level Pressure"), (r"var:surface_pressure", "mb", {"ramp": "pressure", "opaque": True}, "Surface Pressure"),
    (r"var:lcl|sblcl", "feet", {"levels": [0, 500, 1000, 1500, 2000, 2500, 3000, 4000, 5000, 6500, 8000, 10000], "ramp": "plain", "opaque": True}, "Height of the Cloud Base, Surface Parcel"),
    (r"var:lfc", "feet", {"ramp": "plain"}, "Level of Free Convection above the Ground"), (r"var:el", "feet", {"ramp": "plain"}, "Storm-Top Equilibrium Level above the Ground"),
    (r"var:uhel", "m² s⁻²", HELI, "2-5 km Updraft Helicity"), (r"var:scp|scp_.*|ecape_scp", "", DANGER, None), (r"var:stp|stp_fixed|ecape_stp", "", DANGER, None), (r"var:stp_effective", "", DANGER, "Significant Tornado Parameter, Effective Layer"),
    (r"var:tehi", "", DANGER, "Tornadic 0-1 km Energy Helicity Index"), (r"var:tts", "", DANGER, "Tornadic Tilting and Stretching"), (r"var:vtp_mod", "", DANGER, "Violent Tornado Parameter"), (r"ehi_.*|ecape_ehi_.*", "", DANGER, None),
    (r".*_probs?_.*|probability_of_precipitation", "%", CHANCE, None),
    (r".*(dewpoint|temp|temperature)(_\w+)?_range", "°F", RANGE_F, None), (r".*(dewpoint|temp|temperature)(_\w+)?_stddev|\w+_sprd_\w*(temperature|dewpoint)", "°F", APART_F, None),
    (r"dewpoint_depression_2m", "°F", {"stops": [[0, "#1c68a6"], [2, "#1f8d93"], [5, "#4fae86"], [10, "#9fd19a"], [15, "#dfe8c4"], [20, "#f1e6c8"], [30, "#dcbd8a"], [40, "#bf9058"], [50, "#96642a"], [60, "#6b4a2c"], [80, "#4a2f17"]], "tick": 10, "difference": True, "opaque": True}, "2 m Dew Point Depression"),
    (r".*vpd.*range", "mb", {"levels": [0, 2, 5, 10, 15, 20, 25, 30, 40, 50, 65], "ramp": "heat", "opaque": True}, None), (r".*vpd.*", "mb", {"levels": [0, 2, 5, 10, 15, 20, 25, 30, 40, 50, 65], "ramp": "heat", "opaque": True}, None),
    (r".*_(sprd|spr)_.*(wind).*|nbm_qmd_10m_wind_\w+_stddev", "mph", SPREAD(0.5, 1, 2, 3, 4, 6, 8, 10, 15, 20), None), (r".*spr.*qpf.*", "inches", SPREAD(0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3), None),
    (r".*sprd?_precipitable_water.*", "inches", SPREAD(0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1), None), (r".*spr.*mslp.*", "mb", SPREAD(0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12), None),
    (r".*spr.*height.*", "feet", SPREAD(10, 25, 50, 75, 100, 150, 200, 300, 400, 600), None), (r"2m_rh_.*range", "%", dict(SHARE, ramp="water"), None),
    (r".*spr.*(rh|humidity|cloud).*", "%", SPREAD(2, 5, 10, 15, 20, 25, 30, 40, 50), None), (r".*spr.*visibility", "miles", SPREAD(0.25, 0.5, 1, 2, 3, 4, 5, 6, 8, 10), None),
    (r"theta_e_2m.*", "°F", {"levels": [-20, 0, 20, 40, 60, 80, 100, 120, 140, 160, 180], "ramp": "temperature", "opaque": True}, "2 m Equivalent Potential Temperature"),
    (r"temperature_advection_.*", "°F/h", {"two_sided": [0.5, 1, 2, 4, 6, 8, 12, 20], "ramp": "cold-warm", "difference": True}, None),
    (r"2m_temperature_mslp_isobars|gefs_avg_2m_temperature_10m_winds", "°F", T, "2 m Temperature"),
    (r"wetbulb_2m", "°F", T, "2 m Wet Bulb"), (r"wbgt_2m|heat_index_2m|wind_chill_2m|apparent_temperature_2m", "°F", T, None),
    (r"gefs_avg_\w*temperature\w*|href_mean_\w*temperature|nbm_qmd_2m_temperature.*|2m_temp_.*|2m_temperature.*", "°F", T, None), (r"\w*dewpoint\w*", "°F", "=dewpoint_2m", None),
    (r"\w*(relative_humidity|_rh_)\w*", "%", "=relative_humidity_2m", None),
    (r"250mb_height_wind_speed|300mb_height_wind_speed|\w+mb_height_wind(s|_speed)", "mph", "=jet", None), (r"mslp_10m_wind_speed", "mph", "=wind10", "10 m Wind Speed"), (r"\w*mslp\w*", "mb", "=mslp", None),
    (r"gefs_avg_500mb_height_winds", "mph", "=jet", None), (r"href_mean_500mb_height", "feet", {"levels": [15600, 16000, 16400, 16800, 17200, 17600, 18000, 18400, 18800, 19200, 19600], "ramp": "temperature", "opaque": True}, None),
    (r"\w*wind_gust\w*|storm_gust.*|hub_max", "mph", "=wind_gust", None), (r"\w*wind_speed\w*|10m_wind.*|hub_speed|hub_mean", "mph", "=wind10", None),
    (r"\w+mb_(cyclonic|absolute)_vorticity.*", "10⁻⁵ s⁻¹", VORT, None), (r"500mb_omega", "Pa/s", {"two_sided": [0.5, 1, 2, 5, 10, 20, 40, 80], "ramp": "down-up"}, "500 mb Vertical Motion (below zero is rising)"),
    (r"(\d+)km_vertical_velocity", "mph", {"two_sided": [1, 2, 5, 10, 20, 30, 40, 60], "ramp": "down-up"}, "{} km Vertical Motion"),
    (r"(1km|composite)_reflectivity.*", "dBZ", "=radar_echo", None), (r"storm_uh_\w*|uh_\w*", "m² s⁻²", (HELI, {"magnitude": True}), None),
    (r"categorical_freezing_rain", "", YES("#e0407a", "freezing rain"), "Freezing Rain Now"), (r"categorical_ice_pellets", "", YES("#e88a2a", "sleet"), "Sleet Now"),
    (r"categorical_rain", "", YES("#3fa34d", "rain"), "Rain Now"), (r"categorical_snow", "", YES("#4f8fe0", "snow"), "Snow Now"),
    (r"cloud_ice_column_max", "g/kg", dict(WATER_KG, ramp="ice"), None), (r"cloud_water_column_max", "g/kg", WATER_KG, None), (r"rain_water_column_max", "g/kg", dict(WATER_KG, ramp="rain"), None),
    (r"snow_column_max", "g/kg", dict(WATER_KG, ramp="snow"), None), (r"graupel_column_max", "g/kg", dict(WATER_KG, ramp="storm"), None),
    (r"\w*cloud_(cover|fraction)\w*", "%", "=cloud_cover", None), (r"\w*specific_humidity\w*", "g/kg", "=humidity_2m", None),
    (r"fog_flag", "", YES("#c4699c", "under 0.6 miles", "clearer"), "Low Visibility"), (r"\w*visibility\w*", "miles", "=visibility", None),
    (r"hail_max_\w+|storm_hail_size\w*", "inches", "=hail", None), (r"haines_\w+", "", STORED["haines"][2], None), (r"hot_dry_windy", "", STORED["hdw"][2], None),
    (r"isotherm_height_minus\d+c", "feet", {"levels": [0, 3000, 6000, 9000, 12000, 15000, 18000, 21000, 24000, 27000, 30000], "ramp": "plain", "opaque": True}, None), (r"isotherm_height_\w+", "feet", "=freezing_level", None), (r"ivt_\w*(east|north)ward\w*", "kg/m/s", {"two_sided": [50, 100, 200, 300, 400, 600, 800, 1000], "ramp": "dry-wet"}, None), (r"ar_outline", "kg/m/s", dict(VAPOR, clear=250), "Atmospheric River: Water Vapor Transport over 250"), (r"ivt\w*", "kg/m/s", VAPOR, None),
    (r"iwv|\w*precipitable_water\w*", "inches", "=precipitable_water", None), (r"lapse_rate_\w+", "°C/km", LAPSE, None),
    (r"lifted_index", "°C", {"levels": [-12, -10, -8, -6, -4, -2, 0, 2, 4, 6], "ramp": "less-more", "difference": True, "opaque": True}, None),
    (r"pr92_flash_rate", "10⁻⁶ flashes/s", FLASHES, None), (r"hub_(?!all)\w+", "", {"ramp": "plain"}, None), (r"ozone_near_surface", "ppb", {"levels": [0, 20, 40, 54, 70, 85, 105, 150, 200], "ramp": "heat", "opaque": True}, None),
    (r"fire_weather_composite", "", {"levels": [10, 20, 30, 40, 50, 60, 70, 80, 90, 100], "ramp": "heat", "clear": 10, "solid": 30}, "Fire Weather Index"),
    (r"lightning_flash_density|lightning_rate\w*|lightning_potential_index|lightning_threat_\d", "", BOLT, None),
    (r"\w+_cape_ratio", "", {"levels": [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.1], "ramp": "plain", "opaque": True}, None), (r"\w*ecin", "J/kg", "=cin", None), (r"\w*cape", "J/kg", "=cape", None),
    (r"olr", "W/m²", "=longwave_out", "Heat Radiation to Space"), (r"terrain_height", "feet", "=terrain", None),
    (r"snow_accumulation_liquid|snow_liquid_accumulation|snowfall_liquid_equivalent", "inches", "=snow_water", None), (r"ice_pellets_accumulation|freezing_rain_accumulation", "inches", {"levels": [0.01, 0.05, 0.1, 0.2, 0.25, 0.4, 0.5, 0.75, 1, 1.5, 2], "ramp": "glaze", "clear": 0.01, "solid": 0.05}, None),
    (r"snow_depth_change", "inches", {"two_sided": [0.5, 1, 2, 3, 4, 6, 8, 12], "ramp": "less-more"}, None), (r"snow\w*", "inches", "=snowfall", None),
    (r"rain_accumulation|qpf_\w+|\w*_qpf", "inches", "=rain_total", None), (r"ice_water_path|supercooled_water_path\w*", "kg/m²", {"levels": [0.05, 0.1, 0.25, 0.5, 1, 2, 3, 5, 8, 12], "ramp": "ice", "clear": 0.05, "solid": 0.25}, None),
    (r"smoke_column", "mg/m²", SMOKED, None), (r"smoke_\w+|pm25_near_surface", "µg/m³", "=smoke_pm25", None), (r"dust_near_surface", "µg/m³", "=dust_pm10", None), (r"aod_550", "", "=aerosol_depth", None),
    (r"fire_ros", "mph", SPREAD(0.1, 0.25, 0.5, 1, 2, 3, 5, 8, 10, 15, ramp="heat"), None), (r"fire_heat_flux", "kW/m²", SPREAD(1, 5, 10, 25, 50, 100, 250, 500, 1000, ramp="heat"), None), (r"fire_terrain", "feet", "=terrain", None),
]
UNITS = {"m/s*dt_soil/dt_noahmp": "", "?": "", "KJ/m2": "kJ/m2", "J kg-1": "J/kg", "KG/M^2/S": "mm/s", "kq/kg": "kg/kg", "#": "flashes", "~?": "", "--": "", "- m s-1": "m/s", "k": "K", "C": "degC", "unitless": "1", "dimless": "1"}
WORDS = {
    "sfc": "surface", "temp": "temperature", "pot": "potential", "pbl": "boundary layer", "sw": "sunlight", "lw": "heat radiation", "precip": "precipitation", "accum": "total", "accumulated": "total", "conc": "concentration",
    "con": "concentration", "avg": "average", "veg": "vegetation", "coef": "coefficient", "coeficient": "coefficient", "flx": "flux", "rad.": "radiation", "raio": "ratio", "mixung": "mixing", "taveragd": "time-mean", "tend": "tendency",
    "cu": "cumulus", "bot": "base", "cld": "cloud", "cldfra": "cloud cover", "qv": "mixing ratio", "q_v": "mixing ratio", "q_c": "cloud water", "q_r": "rain", "q_i": "cloud ice", "q_s": "snow", "frac": "share", "fraction": "share",
    "microphy": "microphysics", "parameterization": "scheme", "ghi": "sunlight", "toa": "top of the air", "dmax": "largest", "max": "highest", "min": "lowest", "std": "spread", "downwelling": "downward", "upwelling": "upward",
    "shortwave": "sunlight", "longwave": "heat radiation", "wrf": "", "gpuwm": "", "diagnostic": "", "diagnostic:": "", "table": "", "agl": "above ground", "interval": "since last output",
}
SKIP_TAIL = re.compile(r"\s*(;.*|\((none|the code|no text|wrf|gpuwm|chem|0=|1 for|neg|g3|>50).*|, WRF .*|\bno WRF Registry.*|\(WRF [A-Z0-9_]+\).*)$", re.I)
SMALL = {"of", "in", "at", "the", "and", "by", "to", "from", "for", "since", "on", "a", "an", "with", "between", "per", "or", "over", "under", "due", "above", "into", "without"}
KEEP = {"TEMF", "EDMF", "CAPE", "CIN", "SASE", "RASM", "AFWA", "GF", "KF", "ZM", "BMJ", "MSKF", "MYNN", "TKE", "SSiB", "PM10", "PM2.5", "SO2", "CO2", "DMS", "MSA", "O3", "GECROS", "LCL", "LFC", "MUCAPE", "FDDA", "CAMMGMP", "GOCART", "EEPS", "VIL"}


# Names whose description says little, and the four snow layers of the SSiB land surface.
SAID = {
    "spduv10max": "10 m Wind Speed, Highest since Last Output", "tspduv10max": "Time of the Highest 10 m Wind Speed", "u10max": "10 m East-West Wind at the Highest Speed",
    "v10max": "10 m North-South Wind at the Highest Speed", "uah": "East-West Wind at Flame Height", "vah": "North-South Wind at Flame Height",
    "smoke_column": "Smoke in the Column", "smoke_sfc": "Smoke near the Ground", "aod5502d": "Aerosol Optical Depth at 550 nm", "extcof55": "Aerosol Extinction at 550 nm",
    "PM2_5_DRY": "Fine Particles (PM2.5), Dry", "DUST_SFC": "Dust near the Ground", "regime": "Boundary Layer Regime", "SHALL": "Cumulus Type", "ICESNOWDEPTH": "Snow Depth on Sea Ice",
    "SNOWDEN": "Density of the Snow", "SNOWDEPTH": "Snow Depth", "SWE": "Water in the Snow", "TKAIR": "Air Temperature over the Snow", "SIBEGI": "SSiB Evaporation from Ground Ice", "OCEAN_MLD": "Ocean Mixed Layer Depth",
    "OCEAN_DP": "Wave Direction at the Peak", "OCEAN_TM02": "Mean Wave Period", "FIRE_HIST": "Fire History", "fire_hist": "Fire History", "FIRE_EMITTED": "Smoke Mass Given Off by Fire", "coef_bb_dc": "Daily Fire Emission Factor", "HWP": "Hourly Wildfire Potential", "hwp": "Hourly Wildfire Potential",
    "CUPFLAG": "Shallow Cumulus Triggered (CuP)", "cupflag": "Shallow Cumulus Triggered (CuP)", "SASE_KHH": "SASE Horizontal Heat Diffusivity", "PHIWC": "Fuel Water Content", "LPI3D": "Lightning Potential Index, by Height",
    "FCVT_QC_TO_PR_CUP": "Cloud Water Turned to Rain in Updrafts (CuP)", "FCVT_QC_TO_QI_CUP": "Cloud Water Turned to Ice in Updrafts (CuP)", "FCVT_QI_TO_PR_CUP": "Cloud Ice Turned to Rain in Updrafts (CuP)",
}
SAID.update({n + e: f"{t}, {w} since Last Output" for n, t in (("spduv10", "10 m Wind Speed"), ("u10", "10 m East-West Wind"), ("v10", "10 m North-South Wind")) for e, w in (("mean", "Mean"), ("std", "Spread"))})
SAID.update({n + "_m": f"{t}, Monthly Mean" for n, t in (("t2", "2 m Temperature"), ("th2", "2 m Potential Temperature"), ("q2", "2 m Mixing Ratio"), ("u10", "10 m East-West Wind"), ("v10", "10 m North-South Wind"))})
SAID.update({f"tr17_{k}": f"Tracer {k}" for k in range(1, 9)})
SAID.update({"ICECONCCHANGE": "Sea Ice Cover Change", "ICEENERGY": "Heat in the Sea Ice", "ICEENERGYERROR": "Heat Error in the Sea Ice", "ICEGROWTH": "Sea Ice Growth", "ICEMELT": "Sea Ice Melt", "ICEOCEANEXCHANGE": "Heat between Sea Ice and Sea",
             "ICESNOWMASS": "Snow Mass on Sea Ice", "ICETHICK": "Sea Ice Thickness", "ICETHICKCHANGE": "Sea Ice Thickness Change", "ICEVOLUME": "Sea Ice Volume", "NEST_POS": "Nest Position",
             "LIGHTNING_NE": "Dynamic Lightning, NE Field", "LIGHTNING_NEU": "Dynamic Lightning, NEU Field", "LIGHTNING_PE": "Dynamic Lightning, PE Field"})
LAYERED = {"BIO": "Ice in the Snow", "BLO": "Liquid in the Snow", "BTO": "Heat in the Snow", "BWO": "Bulk Density of the Snow", "CTO": "Heat Capacity of the Snow", "DZO": "Thickness of the Snow",
           "FIO": "Share of Ice in the Snow", "FLO": "Share of Water in the Snow", "HO": "Enthalpy of the Snow", "TSSN": "Snow Temperature", "TSSNO": "Snow Temperature before the Step", "WO": "Water in the Snow"}
MEND = [(r"\bTotal (Total|Accumulated)\b", "Total"), (r"\bNm\b", "nm"), (r"\b(Old_grell)\b", "Old Grell"), (r"\bCloudwater\b", "Cloud Water"), (r"\bCloudice\b", "Cloud Ice"),
        (r"\bWind at since\b", "Wind since"), (r"\bsince Last Output (Maximum|Highest) Speed\b", "at the Highest Speed since Last Output"), (r"\bsince Last Output (Mean|Spread)\b", r", \1 since Last Output"), (r" ,", ","),
        (r"\bShort Wave\b", "Sunlight"), (r"\bLong Wave\b", "Heat Radiation"), (r"\bRadiation Radiation\b", "Radiation"), (r"\bGround Surface\b", "Ground"), (r"\bSnowpack Bott(om)?$", "Snowpack"), (r"\bCat (\d)\b", r"Kind \1"), (r"\bEdkf\b", "EDKF"), (r"\bfrom Xxx\b", ""),
        (r"\bQ_cn Tendency", "Droplet Number Tendency"), (r"\bQ_in Tendency", "Ice Number Tendency"), (r"\bat S=([0-9.]+)%", r"at \1% Supersaturation"), (r"\bDtheta/dmixratio\b", "Heat to Moisture Slope")]


def title(name, text, units):
    for key in (name, name.lower(), name.upper()):
        if key in SAID:
            return SAID[key]
    layer = re.fullmatch(r"([A-Z]+)([1-4])", name)
    if layer and layer.group(1) in LAYERED and "ssib" in text.lower():
        return f"{LAYERED[layer.group(1)]}, Layer {layer.group(2)}"
    t = plain_title(name, text, units)
    for a, b in MEND:
        t = re.sub(a, b, t, flags=re.I)
    return t.strip(" ,-")


def plain_title(name, text, units):
    t = SKIP_TAIL.sub("", text.strip()).strip().rstrip(".")
    t = re.sub(r"^(gpuwm diagnostic:|AFWA Diagnostic:|RASM interval mean|Climate interval \w+ (flux )?statistic)\s*", "", t, flags=re.I)
    t = re.sub(r"\s*\[[^]]*\]", "", t)
    low = re.search(r"\b(at |AT )?(\d+)[ -]?(m|meter|M)\b\.?", t)
    if low and "agl" not in t.lower():
        t = f"{low.group(2)} m " + (t[:low.start()] + t[low.end():]).strip()
    if not t or t.startswith("(") or t == name:
        t = name.replace("_", " ")
        return t
    shout = t.upper() == t
    loud = sum(w.isalpha() and w.isupper() and len(w) > 3 for w in re.split(r"[^A-Za-z]+", t))
    out = []
    for w in t.split():
        bare = w.strip("(),:;")
        key = bare.lower()
        if key in WORDS:
            w = w.replace(bare, WORDS[key])
        elif bare in KEEP or bare.upper() in KEEP and shout:
            w = w.replace(bare, bare.upper() if bare.upper() in KEEP else bare)
            out.append(w)
            continue
        elif shout or loud >= 3 and bare.isalpha() and bare.isupper() and len(bare) > 3 and bare != "SFIRE":
            w = w.lower()
        if w.strip(" ,"):
            out.extend(w.split())
    done = []
    for k, w in enumerate(out):
        if k and w.lower() in SMALL or w == "m" or any(c.isdigit() for c in w) or w.upper() == w and len(w) > 1:
            done.append(w.lower() if w.lower() in SMALL else w)
        else:
            done.append(w[:1].upper() + w[1:])
    t = " ".join(done)
    # A long description ends at a word, and before its afterthought.
    if len(t) > 60:
        t = re.split(r"[:;(]| - | Resolved ", t)[0] if len(re.split(r"[:;(]| - | Resolved ", t)[0]) > 12 else t
    return (t if len(t) <= 66 else t[:66].rsplit(" ", 1)[0]).rstrip(" ,-+")


def colours(x, unit):
    """The unit shown and the colours of a name that nobody wrote a row for."""
    c, raw, name = x["color_table"], x["units"], x["name"]
    text = x["description"].lower()
    if x["map"] == "categories" or "category" in c:
        return "", {"ramp": "codes"}
    if unit == "°F":
        if "difference" in x["display_unit"] or "std" in text or "slope" in text or "tendency" in text or "heating" in text:
            return "°F", {"ramp": "cold-warm", "difference": True}
        return ("°F", {"ramp": "temperature", "opaque": True}) if "pot" in text or "th" in name.lower()[:3] else ("°F", T)
    centred = "centred" in c or c.startswith("Geopot") and "direction" not in text
    if "snow_depth" in c: return "inches", "=snow_depth"
    if "snowfall" in c or "of water" in x["display_unit"]: return "inches", "=snow_water"
    if unit in ("in", "in of water") and (raw.startswith("mm") or raw == "kg m-2" or raw == "-"):
        return "inches", "=rain_total" if "accum" in text or "rain" in text or "precip" in text else {"ramp": "water"}
    if unit == "in": return "inches", "=hail" if "hail" in text else {"ramp": "plain"}
    if unit == "in/h": return "in/h", {"ramp": "dry-wet"} if centred else "=rain_rate"
    if "Reflectivity" in c: return "dBZ", "=radar_echo"
    if c in ("Winds", "strong_wind_scale (products)") or unit == "mph":
        return "mph", "=wind_gust" if "max" in text else ("=wind10" if "speed" in text else {"ramp": "less-more"})
    if "cloud_cover" in c: return "%", "=cloud_cover"
    if "sea_ice" in c: return "%", "=sea_ice"
    if c == "Uh": return "m² s⁻²", HELI
    if c == "Cape": return "J/kg", "=cape"
    if c == "Cin": return "J/kg", "=cin"
    if "LightningThreat" in c or "Lightning" in c: return unit if "flash" not in unit else "", {"ramp": "flash", "pool": "max", "dark": True, "cells": True}
    if "smoke" in c: return unit, {"ramp": "smoke", "pool": "max"}
    if "aerosol" in c or "air_quality" in c: return unit, {"ramp": "dust" if "dust" in text else "smoke"}
    if unit == "W/m²": return unit, FLUX if centred else (SUN if "sw" in text or "short" in text or "irradiance" in text else {"ramp": "heat", "opaque": True})
    if unit == "MJ/m²": return unit, MJ
    if unit == "%": return "%", WETSOIL if "soil" in text or "moisture" in text else {"ramp": "plain"}
    if unit == "ft" and re.search("radius|size|diameter", text): return "um", {"ramp": "plain"}
    if unit == "ft": return "feet", {"ramp": "terrain" if "terrain" in c else "plain", "opaque": True}
    if unit == "miles": return "miles", "=visibility"
    if unit == "g/kg": return "g/kg", {"ramp": "water", "level": "max"}
    if unit == "mb": return "mb", {"ramp": "pressure", "opaque": True}
    if "per hour" in unit or "added up" in unit: return "", {"ramp": "less-more"}
    return "", {"ramp": "less-more" if centred else "plain"}


# A file's unit that is not the kind of quantity its row asks for, and the unit it is shown in then.
OTHER = {("ug kg-1", "µg/m³"): "µg/kg", ("g_smoke/kg_air", "µg/m³"): "µg/kg", ("1/km2/min", "flashes/mi²/min"): "per mi² per min", ("m2 s-2", "feet"): "m² s⁻²"}


# What is weather and what is the dust of the arithmetic, for amounts whose levels come from the values: the unit shown
# (or the file's, where none is shown) and the smallest value that counts.
LEAST = {"g/kg": 0.001, "µg/kg": 0.1, "ug kg-1": 0.1, "µg/m³": 0.1, "ug m-3": 0.1, "ug m-2": 1, "mg/m²": 0.1, "ppb": 0.001, "inches": 0.001, "MJ/m²": 0.001}
#: Tendencies and sources a second are small by nature.
SMALL_BY_NATURE = re.compile(r"tend|/s\b| s-1|per s|rate|source|flux", re.I)


def least(r, name, raw, text):
    """The row with the smallest value that counts, where its levels come from the values and nothing below zero does."""
    if r.get("ramp") not in ("water", "smoke", "dust", "flash", "ice", "snow", "heat") or any(k in r for k in ("levels", "stops", "two_sided", "classes", "like", "opaque")):
        return r
    x = 1e-7 if r["ramp"] == "flash" else LEAST.get(r["unit"])
    if x and (r["ramp"] == "flash" or not SMALL_BY_NATURE.search(f"{raw} {text}") and not name.upper().endswith("TEN")):
        r["least"] = x
    return r


def row(name, raw, shown, unit, how):
    like, more = how if isinstance(how, tuple) else (how, {}) if isinstance(how, str) else ("", dict(how))
    more = dict(more)
    given = more.pop("given", raw)
    unit = OTHER.get((given, unit), unit)
    r = {"variables": [f"{name} [{given}]" if given else name], "title": shown, "unit": unit}
    if like:
        r["like"] = like[1:]
    r.update(more)
    return r


def product_title(text):
    """A title of the product list in plain words."""
    t = text.split(" / ")[0]
    for a, b in ((" hPa", " mb"), ("Dewpoint", "Dew Point"), (" AGL", ""), ("(Liquid)", "as Water"), ("-10 °C", "14 °F"), ("-20 °C", "-4 °F"), ("0 °C", "32 °F"), (" (Experimental)", ""), ("Maximum ", "Largest " if "Hail" in t else "Highest "),
                 (" Component", ""), ("Eastward Water", "East-West Water"), ("Northward Water", "North-South Water"), (", Column Highest", ", Column Max"), (", Column Maximum", ", Column Max")):
        t = t.replace(a, b)
    return re.sub(r"\s*\((fixed or|max|positive|negative|ladder|scp|experimental|proxy)[^)]*\)", "", t, flags=re.I).strip()


def product_rows(source, have):
    """A row for every name of the product list that has none. Height products share one row with `{}` for the number."""
    rows, out = [re.compile("^" + re.escape(p).replace(r"\{\}", "[0-9]+") + "$") for p in have], {}
    for x in csv.DictReader(open(source), delimiter="\t"):
        name = x["name"].replace("var:", "var_")
        if name.startswith("var_wrf_") or any(p.match(name) for p in rows):
            continue
        for pattern, unit, how, shown in PRODUCTS:
            m = re.fullmatch(pattern.replace("var:", "var_"), name)
            if not m:
                continue
            if shown and "{}" in shown:
                name = name.replace(m.group(1), "{}", 1)
            if name not in out:
                r = row(name, "", shown or product_title(x["title"]), unit, how)
                out[name] = dict(r, products=[name], variables=[])
            break
        else:
            print("no colours for", name, "|", x["title"])
    return list(out.values())


def main(source, products, target):
    rows, seen = [], set()
    for x in csv.DictReader(open(source), delimiter="\t"):
        name = x["name"]
        if x["map"].startswith("no") or name in seen:
            continue
        seen.add(name)
        raw = "" if x["units"] in ("-", "") or x["units"].startswith("(none") else UNITS.get(x["units"], x["units"])
        if name in NAMED:
            shown, unit, how = NAMED[name]
            if "[mm]" in x["description"]: raw = "mm"
            if unit == "%" and not raw: raw = "1"
        else:
            unit = re.sub(r" \(.*", "", x["display_unit"])
            unit, how = colours(x, unit)
            shown = title(name, x["description"], raw)
            if unit == "%" and not raw: raw = "1"
        r = least(row(name, raw, shown, unit, how), name, raw, x["description"])
        r["products"] = [f"var_wrf_{name.lower()}"]
        rows.append(r)
    for name, (shown, unit, how) in STORED.items():
        r = row(name, "", shown, unit, how)
        r["products"] = [f"var_wrf_{name}"]
        rows.append(r)
    # D_ICE and d_ice are one product: one row with both names. A row set by hand comes before one made by rule.
    one = {}
    for k, r in enumerate(rows):
        key = r["products"][0]
        if key in one:
            by_hand = k >= len(rows) - len(STORED)
            keep, other = (r, one[key]) if by_hand else (one[key], r)
            keep["variables"] = sorted(set(keep["variables"] + other["variables"]))
            r = keep
        one[key] = r
    rows = list(one.values())
    have = [p for r in json.load(open(target.replace("wrf.json", "fields.json")))["rows"] for p in r.get("products", [])]
    rows += product_rows(products, have)
    with open(target, "w") as f:
        f.write('{"about": "Rows for the names of a wrfout file and for what the import works out of one; written by tools/wrf_rows.py.",\n"rows": [\n')
        f.write(",\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
        f.write("\n]}\n")
    print(len(rows), "rows")


if __name__ == "__main__":
    main(*sys.argv[1:4])

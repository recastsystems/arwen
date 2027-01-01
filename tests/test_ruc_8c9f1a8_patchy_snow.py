"""Thin, patchy snow in a thaw keeps its temperature whatever the step (kernels/ruc_8c9f1a8.cu).

THE BREAKAGE THIS PREVENTS: this scheme solves the snow and the open ground of a cell one by one and starts both from the mean of
their vapour.  It takes the soil's wetness for both (SNOWTEMP, L4054), so the two hold the same vapour.  HRRR's older form
(v4.1.21) takes saturated snow over drier ground: water then condenses on the ground and evaporates from the snow at every step
whatever its length, and the first two cases below went to 50 C and more within ten minutes of 1.67 s steps.  The text a card
compiles is compiled for the CPU here.
"""
from __future__ import annotations

import ctypes
import shutil
import subprocess

import numpy as np
import pytest

import ruc_on_processor as processor
from gpuwm.core import ruc_8c9f1a8_gpu as land

STEPS = (30.0, 15.0, 5.0, 5.0 / 3.0)
#: air C, vapour kg/kg, soil C from the top down, snow mm and depth m, sun and sky W/m2, land and soil class, exchange m/s
CASES = {
    "half a day after snowfall": (6.5, 0.0039, (7.6, 7.4, 6.6, 5.5, 4.8, 3.4, 3.6, 5.1, 10.3), 23.0, 0.115, 421.0, 249.0, 8, 9, 0.027),
    "thin snow in a town": (7.0, 0.0038, (7.9, 7.9, 7.7, 7.0, 6.6, 5.0, 4.8, 6.3, 11.1), 9.0, 0.034, 391.0, 254.0, 13, 6, 0.050),
    "calm night": (6.5, 0.0039, (7.6, 7.4, 6.6, 5.5, 4.8, 3.4, 3.6, 5.1, 10.3), 23.0, 0.115, 0.0, 249.0, 8, 9, 0.008),
}
WATER = (0.084, 0.180, 0.189, 0.199, 0.210, 0.213, 0.212, 0.205, 0.210)


@pytest.fixture(scope="module")
def solve(tmp_path_factory):
    compiler = shutil.which("g++") or shutil.which("c++")
    if compiler is None:
        pytest.skip("host C++ compiler unavailable")
    folder = tmp_path_factory.mktemp("ruc_8c9f1a8")
    prelude = processor.PRELUDE + """
#define sinpif(x) sinf(3.14159274f * (x))
#define cospif(x) cosf(3.14159274f * (x))
"""
    (folder / "ruc.cc").write_text(prelude + land._kernel_path().read_text(encoding="utf-8"), encoding="utf-8")
    subprocess.run([compiler, "-O1", "-std=c++17", "-ffp-contract=off", "-fno-strict-aliasing", "-shared", "-fPIC", "-w",
                    "-DMPAS_FTZ_FALLBACK_ENABLED=0", "-DHEX_NUMERICS_FAST=1",
                    str(folder / "ruc.cc"), "-o", str(folder / "ruc.so")], check=True)
    library = ctypes.CDLL(str(folder / "ruc.so"))
    library.ruc_tbq_init()
    return library


def column(library, case, dt, minutes=10.0):
    """The case's column after ``minutes`` of steady weather, and its highest skin temperature on the way, K."""
    from gpuwm.core.ruc import load_ruc_parameters, ruc_soil_geometry
    air, vapour, soil, snow, depth, sun, sky, category, ground, exchange = case
    name = "MODIFIED_IGBP_MODIS_NOAH"
    bundle = load_ruc_parameters()
    classes, soils, nsl = len(bundle.vegetation_for(name).rows), len(bundle.soil.rows), len(soil)
    pressure, warm = 84000.0, air + 273.15
    rho, cpm = pressure / (287.04 * warm * (1.0 + 0.61 * vapour)), 1004.5 * (1.0 + 0.8 * vapour)
    skin = soil[0] + 273.15
    given = dict(dt=dt, nsl=nsl, zs=np.asarray(ruc_soil_geometry(nsl)[0]), snow=snow, snowh=depth, snowc=min(snow / 32.0, 1.0),
                 frpcpn=1, z3d=26.0, p8w=pressure, t3d=warm, qv3d=vapour, rho3d=rho, glw=sky, emiss=0.95, chs=exchange, vegfra=23.0,
                 alb=0.35, znt=0.1, z0=0.1, snoalb=0.56, albbck=0.2, lai=1.5, mminlu=3, nlcat=classes, nscat=soils, qsfc=vapour,
                 qsg=vapour, qvg=vapour, soilt1=skin, tsnav=soil[0], tbot=soil[-1] + 273.15, ivgtyp=category, isltyp=ground, xland=1.0,
                 iswater=17, isice=15, xice_threshold=0.5, soilmois=np.asarray(WATER[:nsl]), sh2o=np.asarray(WATER[:nsl]), mavail=0.5,
                 tso=np.asarray(soil) + 273.15, soilt=skin, shdmin=5.0, shdmax=60.0, globalcells=1, cp=1004.5, rovcp=287.0 / 1004.5,
                 g0=9.81, lv=2.5e6, stbolt=5.67051e-8, rhosnf=-1.0,
                 **{a + b: 1 for a in ("id", "jd", "kd", "im", "jm", "km", "it", "jt", "kt") for b in "se"})
    layout = land.ARGUMENTS["land_ruc_land"]
    f = {}
    for key, kind, _shape, _optional in layout:
        f[key] = np.zeros(max(nsl, classes, soils), np.float32 if kind == "float" else np.int32)
        value = np.atleast_1d(given.get(key, 0))
        f[key][:len(value)] = value
    assert not set(given) - set(f), set(given) - set(f)
    present = [np.array([key not in ("pattern_spp_lsm", "field_sf")], np.int32) for key, _, _, optional in layout if optional]
    stop = np.array([1, 0], np.int32)
    pointers = np.array([a.ctypes.data for a in (*f.values(), *present, stop)] + [0, 0], np.uint64)
    tables = np.array(land.pack_ruc_tables_host(bundle, name), np.float32)
    work, error = np.zeros(land.land_arena_words(nsl, classes, soils), np.float32), np.zeros(4, np.int32)
    highest = 0.0
    for number in range(1, int(round(60.0 * minutes / dt)) + 1):
        f["ktau"][0], f["restart"][0] = number, number > 1
        f["gsw"][0] = sun * (1.0 - f["alb"][0])
        f["flhc"][0], f["flqc"][0] = cpm * exchange * rho, exchange * rho * f["mavail"][0]
        library.oracle_land_ruc_land(*(ctypes.c_void_p(a.ctypes.data) for a in (pointers, tables, work, error)), ctypes.c_int(1))
        assert error[0] == 0, (number, error)
        highest = max(highest, float(f["soilt"][0]))
    return f, highest


@pytest.mark.parametrize("name", CASES)
def test_the_step_does_not_decide_the_temperature_of_patchy_snow(solve, name):
    """Ten minutes with 30, 15, 5 and 1.67 s steps end at one skin temperature, near that of the air and the ground."""
    ends, tops = zip(*((float(f["soilt"][0]), top) for f, top in (column(solve, CASES[name], dt) for dt in STEPS)))
    air, ground = CASES[name][0] + 273.15, CASES[name][2][0] + 273.15
    assert max(ends) - min(ends) < 0.3, (name, ends)
    assert max(tops) < max(air, ground) + 1.0, (name, tops)

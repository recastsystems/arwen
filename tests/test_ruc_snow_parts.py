"""Snow and open ground of one cell start each step from the vapour each of them holds (ruc_tier.snow_parts).

THE BREAKAGE THIS PREVENTS: with patchy snow over ground above freezing, WRF's words start both parts from the mean of their
vapour.  Water then condenses on the open ground and evaporates from the snow, 3 K and 0.7 K at every step whatever its length, and
the mean of the two temperatures holds more heat than the parts did.  Nests with steps of 5 s and less took the ground to 50 C and more
and the run stopped.  The text a card compiles is compiled for the CPU here.
"""
from __future__ import annotations

import numpy as np
import pytest

import ruc_on_processor as processor
from gpuwm.core import regional_speed, ruc_tier
from test_ruc_drainage import needs_compiler

FORMS = ("wrf_45", "wrf_461")
STEPS = (15.0, 5.0, 5.0 / 3.0)
#: air C, vapour kg/kg, soil C from the top down, snow mm and depth m, sun and sky W/m2, land and soil class, exchange m/s
CASES = {
    "half a day after snowfall": (6.5, 0.0039, (7.6, 7.4, 6.6, 5.5, 4.8, 3.4, 3.6, 5.1, 10.3), 23.0, 0.115, 421.0, 249.0, 8, 9, 0.027),
    "thin snow in a town": (7.0, 0.0038, (7.9, 7.9, 7.7, 7.0, 6.6, 5.0, 4.8, 6.3, 11.1), 9.0, 0.034, 391.0, 254.0, 13, 6, 0.050),
    "calm night": (6.5, 0.0039, (7.6, 7.4, 6.6, 5.5, 4.8, 3.4, 3.6, 5.1, 10.3), 23.0, 0.115, 0.0, 249.0, 8, 9, 0.008),
    "thaw": (-3.0, 0.0025, (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 5.0, 10.0), 23.0, 0.115, 421.0, 249.0, 8, 9, 0.027),
}
WATER = (0.084, 0.180, 0.189, 0.199, 0.210, 0.213, 0.212, 0.205, 0.210)


def text(patch, form, parts, **switches):
    """The land step a fast run compiles, with ``GPUWM_RUC_SNOW_PARTS`` 1, 0 or unset (None)."""
    patch.setattr(regional_speed, "_mode_now", lambda: "fast")
    patch.setattr(regional_speed, "wrf_exact_requested", lambda: False)
    patch.setattr(regional_speed, "_adjoint_attached", lambda: False)
    patch.setenv(regional_speed.FAST_DEFAULTS_ENV, "1")
    for name, value in {ruc_tier.SNOW_PARTS_ENV: parts, **switches}.items():
        patch.delenv(name, raising=False) if value is None else patch.setenv(name, str(value))
    return ruc_tier.ruc_fused_source(9, snow=form, fast_libm=False)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    made = {}

    def library(form, parts):
        if (form, parts) not in made:
            with pytest.MonkeyPatch.context() as patch:
                source = text(patch, form, parts)
            made[form, parts] = processor.library(tmp_path_factory.mktemp("ruc"), source, ("-O1",))
        if made[form, parts] is None:
            pytest.skip("host C++ compiler unavailable")
        return made[form, parts]
    return library


def column(library, case, dt, minutes=10.0):
    """The case's column after ``minutes`` of steady weather, and its highest skin temperature on the way, K."""
    air, vapour, soil, snow, depth, sun, sky, land, ground, exchange = CASES[case]
    c = processor.Columns(library, 1)
    f, pressure, warm = c.field, 84000.0, air + 273.15
    rho, cpm = pressure / (287.04 * warm * (1.0 + 0.61 * vapour)), 1004.5 * (1.0 + 0.8 * vapour)
    f["tso"][:, 0] = np.asarray(soil) + 273.15
    f["soilmois"][:, 0] = WATER
    c.category["ivgtyp"][:], c.category["isltyp"][:] = land, ground
    start = f["tso"][0].copy()
    for name, value in dict(soilt=start, tbot=f["tso"][-1].copy(), xland=1.0, xice=0.0, shdmin=5.0, shdmax=60.0, vegfra=23.0,
                            snoalb=0.56, albbck=0.2, alb=0.35, emiss=0.95, lai=1.5, psfc=pressure + 140.0, p8w=pressure + 140.0,
                            t3d=warm, qv3d=vapour, rho3d=rho, z3d=26.0, chs=exchange, chs2=0.8 * exchange, cqs2=0.8 * exchange, cpm=cpm,
                            glw=sky, qvg=vapour, qsg=vapour, qsfc=vapour, tsk_save=start, tsk_sea=start, soilt1=start,
                            tsnav=start - 273.15, snow=snow, snowh=depth, snowc=min(snow / 32.0, 1.0)).items():
        f[name][:] = value
    c.start()
    highest = 0.0
    for number in range(1, int(round(60.0 * minutes / dt)) + 1):
        f["gsw"][:] = sun * (1.0 - f["alb"])
        f["flhc"][:], f["flqc"][:] = cpm * exchange * rho, exchange * rho * f["mavail"]
        c.step(dt, number)
        highest = max(highest, float(f["soilt"][0]))
    return c, highest


@needs_compiler
@pytest.mark.parametrize("case", CASES)
def test_the_step_does_not_decide_the_temperature_of_patchy_snow(built, case):
    """Ten minutes with 15, 5 and 1.67 s steps end at one skin temperature, near that of the air and the ground."""
    ends, tops = zip(*((float(c.field["soilt"][0]), top) for c, top in (column(built("wrf_45", 1), case, dt) for dt in STEPS)))
    air, ground = CASES[case][0] + 273.15, CASES[case][2][0] + 273.15
    assert max(ends) - min(ends) < 0.15, (case, ends)
    assert max(tops) < max(air, ground, 273.15) + 0.5, (case, tops)


@needs_compiler
def test_wrf_words_heat_the_ground_with_the_step(built):
    """What the switch at 0 keeps: the same column more than 20 K hotter with 1.67 s than with 15 s."""
    long, short = (column(built("wrf_45", 0), "thin snow in a town", dt)[1] for dt in (15.0, 5.0 / 3.0))
    assert short > long + 20.0, (long, short)


@needs_compiler
@pytest.mark.parametrize("form", FORMS)
def test_a_cell_the_snow_covers_is_solved_as_before(built, form):
    """The parts are those of a cell under less than three quarters of snow: deep snow and open ground keep their words."""
    for snow, depth in ((60.0, 0.30), (0.0, 0.0)):
        air, vapour, soil, _, _, *rest = CASES["thaw"]
        CASES["one surface"] = (air, vapour, soil, snow, depth, *rest)
        on, off = (column(built(form, parts), "one surface", 15.0, 5.0)[0].field for parts in (1, 0))
        del CASES["one surface"]
        for name in ("soilt", "qvg", "hfx", "snow", "tso"):
            np.testing.assert_array_equal(on[name], off[name], err_msg=f"{form} {snow} mm {name}")


@needs_compiler
def test_wrf_461_keeps_its_words(built):
    on, off = (column(built("wrf_461", parts), "thin snow in a town", 5.0)[0].field for parts in (1, 0))
    for name in ("soilt", "qvg", "hfx", "snow", "tso"):
        np.testing.assert_array_equal(on[name], off[name], err_msg=name)


def test_the_parts_are_a_fast_door_default_only(monkeypatch):
    """Strict, WRF-exact, the adjoint's tape, a process outside the doors and the snow closure compile no line of them."""
    name = ruc_tier.SNOW_PARTS_ENV
    on = lambda: (name, 1) in ruc_tier.ruc_module_defines(9)
    assert "ruc_part_vapour(" in text(monkeypatch, "wrf_45", None) and on()
    assert "ruc_part_vapour" not in text(monkeypatch, "wrf_45", 0) and not on()
    monkeypatch.delenv(name)
    with ruc_tier.ruc_snow_closure_scope(True):
        assert not on()
    monkeypatch.setenv(ruc_tier.SNOW_BOOKS_ENV, "0")          # they say which columns are the snowy part
    assert not on()
    monkeypatch.setenv(name, "1")
    with pytest.raises(ValueError, match=ruc_tier.SNOW_BOOKS_ENV):
        on()
    monkeypatch.delenv(name)
    monkeypatch.delenv(ruc_tier.SNOW_BOOKS_ENV)
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: True)
    assert not on()
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: False)
    monkeypatch.delenv(regional_speed.FAST_DEFAULTS_ENV)
    assert not on()
    monkeypatch.setenv(regional_speed.FAST_DEFAULTS_ENV, "1")
    monkeypatch.setattr(regional_speed, "_mode_now", lambda: "strict")
    assert not on()
    assert name in regional_speed.FIXES_ON_BY_DEFAULT_ENVS

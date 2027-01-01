"""A cell with patchy snow loses the snow that the heat of its snow-covered part melts (ruc_tier.snow_melt_share).

THE BREAKAGE THIS PREVENTS: WRF's words take what melts per m2 of snow off every m2 of the cell, so thin snow went 10 to 30 times
as fast as heat came in.  With the snow books the ground received that water in minutes and evaporated as if soaked: at 3 km over
patchy snow the first afternoon's dewpoint was 2 to 6 C above the airports' and HRRR's.  The text a card compiles is compiled for the CPU here.
"""
from __future__ import annotations

import numpy as np
import pytest

import ruc_on_processor as processor
import test_ruc_snow_parts as parts
from gpuwm.core import regional_speed, ruc_tier
from test_ruc_drainage import needs_compiler

FORMS = ("wrf_45", "wrf_461")
SHARE = ruc_tier.SNOW_MELT_SHARE_ENV
DRY = (0.08, 0.08, 0.08, 0.199, 0.210, 0.213, 0.212, 0.205, 0.210)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    made = {}

    def library(form, share):
        if (form, share) not in made:
            with pytest.MonkeyPatch.context() as patch:
                source = parts.text(patch, form, None, **{SHARE: share})
            made[form, share] = processor.library(tmp_path_factory.mktemp("ruc"), source, ("-O1",))
        if made[form, share] is None:
            pytest.skip("host C++ compiler unavailable")
        return made[form, share]
    return library


def afternoon(library, snow, hours=2.0, dt=15.0):
    """Two hours of sun and air at 0.8 C over dry ground at 1 C under ``snow`` mm: snow left mm, evaporation and top soil water."""
    air, vapour, exchange, pressure = 273.95, 0.0023, 0.022, 82000.0
    c = processor.Columns(library, 1)
    f = c.field
    rho, cpm = pressure / (287.04 * air * (1.0 + 0.61 * vapour)), 1004.5 * (1.0 + 0.8 * vapour)
    f["tso"][:, 0] = np.array((1.0, 1.0, 0.8, 0.8, 1.0, 2.0, 3.0, 5.0, 9.0)) + 273.15
    f["soilmois"][:, 0] = DRY
    c.category["ivgtyp"][:], c.category["isltyp"][:] = 10, 6
    start = f["tso"][0].copy()
    for name, value in dict(soilt=start, tbot=f["tso"][-1].copy(), xland=1.0, xice=0.0, shdmin=5.0, shdmax=60.0, vegfra=15.0,
                            snoalb=0.6, albbck=0.2, alb=0.3, emiss=0.95, lai=0.8, psfc=pressure + 140.0, p8w=pressure + 140.0,
                            t3d=air, qv3d=vapour, rho3d=rho, z3d=26.0, chs=exchange, chs2=0.8 * exchange, cqs2=0.8 * exchange,
                            cpm=cpm, glw=245.0, qvg=vapour, qsg=vapour, qsfc=vapour, tsk_save=start, tsk_sea=start, soilt1=start,
                            tsnav=start - 273.15, snow=snow, snowh=snow / 225.0, snowc=min(snow / 32.0, 1.0)).items():
        f[name][:] = value
    c.start()
    for number in range(1, int(round(3600.0 * hours / dt)) + 1):
        f["gsw"][:] = 430.0 * (1.0 - f["alb"])
        f["flhc"][:], f["flqc"][:] = cpm * exchange * rho, exchange * rho * f["mavail"]
        c.step(dt, number)
    return float(f["snow"][0]), float(f["lh"][0]), float(f["soilmois"][0, 0])


@needs_compiler
@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("snow", (1.0, 2.0, 5.0))
def test_a_cell_melts_no_more_than_the_heat_over_its_snow(built, form, snow):
    """300 W/m2 is more than sun, air and ground bring to this snow; over its cover in two hours that melts 6.5 mm per m2 of snow."""
    left, _, _ = afternoon(built(form, 1), snow)
    paid = 300.0 * 7200.0 / 3.34e5 * min(snow / 32.0, 1.0)
    assert 0.0 <= snow - left < paid, (form, snow, left)


@needs_compiler
def test_a_little_snow_does_not_soak_the_cell(built):
    """1 mm on 3 % of dry ground: the evaporation stays near that of the bare ground, where the whole pack's water made it four times that."""
    bare = afternoon(built("wrf_45", 1), 0.0)[1]
    for form in FORMS:
        assert afternoon(built(form, 1), 1.0)[1] < bare + 30.0, form
    assert afternoon(built("wrf_45", 0), 1.0, hours=0.5)[1] > 4.0 * bare


@needs_compiler
@pytest.mark.parametrize("form", FORMS)
def test_deep_snow_and_open_ground_keep_their_words(built, form):
    for snow in (0.0, 60.0):
        assert afternoon(built(form, 1), snow, 0.5) == afternoon(built(form, 0), snow, 0.5)


def rain(library, snow, air, hours=2.0, dt=15.0, fall=4.0):
    """``fall`` mm of rain an hour on ``snow`` mm over wet ground: what the cell took up and gave off, mm, and what is left over."""
    vapour, exchange, pressure = 0.0042, 0.015, 96000.0
    c = processor.Columns(library, 1)
    f = c.field
    rho, cpm = pressure / (287.04 * air * (1.0 + 0.61 * vapour)), 1004.5 * (1.0 + 0.8 * vapour)
    f["tso"][:, 0] = np.linspace(273.6, 279.0, 9)
    f["soilmois"][:, 0] = 0.30
    c.category["ivgtyp"][:], c.category["isltyp"][:] = 10, 6
    start = f["tso"][0].copy()
    for name, value in dict(soilt=start, tbot=f["tso"][-1].copy(), xland=1.0, xice=0.0, shdmin=5.0, shdmax=60.0, vegfra=15.0,
                            snoalb=0.6, albbck=0.2, alb=0.3, emiss=0.95, lai=0.8, psfc=pressure + 140.0, p8w=pressure + 140.0,
                            t3d=air, qv3d=vapour, rho3d=rho, z3d=26.0, chs=exchange, chs2=0.8 * exchange, cqs2=0.8 * exchange,
                            cpm=cpm, glw=320.0, gsw=0.0, qvg=vapour, qsg=vapour, qsfc=vapour, tsk_save=start, tsk_sea=start,
                            soilt1=start, tsnav=start - 273.15, snow=snow, snowh=snow / 225.0,
                            snowc=min(snow / 32.0, 1.0)).items():
        f[name][:] = value
    c.start()
    level = np.asarray(c.depth, float)
    thickness = np.diff(np.r_[0.0, 0.5 * (level[1:] + level[:-1]), level[-1]])

    def held():
        return np.array([1000.0 * (f["soilmois"][:, 0].astype(float) * thickness).sum(), *(float(f[name][0]) for name in (
            "snow", "canwat", "sfcrunoff", "udrunoff"))])

    before, air_took, steps = held(), 0.0, int(round(3600.0 * hours / dt))
    for number in range(1, steps + 1):
        f["rainbl"][:] = f["rainncv"][:] = fall * dt / 3600.0
        f["flhc"][:], f["flqc"][:] = cpm * exchange * rho, exchange * rho * f["mavail"]
        c.step(dt, number)
        air_took += float(f["qfx"][0]) * dt
    took = dict(zip(("soil", "snow", "canopy", "runoff", "drainage"), held() - before), air=air_took, rain=fall * hours)
    return took, took["rain"] - sum(value for name, value in took.items() if name != "rain")


@needs_compiler
@pytest.mark.parametrize("share", (0, 1))
@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("snow", (3.0, 16.0, 26.0))
def test_rain_on_patchy_snow_goes_to_soil_snow_runoff_or_air(built, form, share, snow):
    """8 mm in two hours on a cell that snow covers to a tenth, a half and four fifths: every mm is found again."""
    for air in (274.5, 278.0):
        took, over = rain(built(form, share), snow, air)
        assert abs(over) < 0.02 * (took["rain"] + max(-took["snow"], 0.0)), (air, over, took)


@needs_compiler
def test_wrf_words_lose_the_melt_under_the_rain_and_not_the_rain(tmp_path, monkeypatch):
    """What the test above would find without the snow books: 3 mm of snow in 4.9 C air melt and nine tenths of that is nowhere."""
    source = parts.text(monkeypatch, "wrf_45", None, **{ruc_tier.SNOW_BOOKS_ENV: "0"})
    took, over = rain(processor.library(tmp_path, source, ("-O1",)), 3.0, 278.0)
    assert took["snow"] < -1.0 and 0.6 < over / -took["snow"] < 1.0, (over, took)


def test_the_share_is_a_fast_door_default_only(monkeypatch):
    """Strict, WRF-exact, the adjoint's tape, a process outside the doors, the snow closure and the heat books compile no line of it."""
    on = lambda: (SHARE, 1) in ruc_tier.ruc_module_defines(9)
    assert "snow_share" in parts.text(monkeypatch, "wrf_45", None) and on()
    assert "snow_share" not in parts.text(monkeypatch, "wrf_45", None, **{SHARE: "0"}) and not on()
    monkeypatch.delenv(SHARE)
    with ruc_tier.ruc_snow_closure_scope(True):
        assert not on()
    monkeypatch.setenv(ruc_tier.HEAT_BOOKS_ENV, "1")
    assert not on()
    monkeypatch.delenv(ruc_tier.HEAT_BOOKS_ENV)
    monkeypatch.setenv(ruc_tier.SNOW_BOOKS_ENV, "0")
    assert not on()
    monkeypatch.setenv(SHARE, "1")
    with pytest.raises(ValueError, match=ruc_tier.SNOW_BOOKS_ENV):
        on()
    monkeypatch.delenv(SHARE)
    monkeypatch.delenv(ruc_tier.SNOW_BOOKS_ENV)
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: True)
    assert not on()
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: False)
    monkeypatch.delenv(regional_speed.FAST_DEFAULTS_ENV)
    assert not on()
    monkeypatch.setenv(regional_speed.FAST_DEFAULTS_ENV, "1")
    monkeypatch.setattr(regional_speed, "_mode_now", lambda: "strict")
    assert not on()
    assert SHARE in regional_speed.FIXES_ON_BY_DEFAULT_ENVS

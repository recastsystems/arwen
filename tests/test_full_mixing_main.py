"""A main domain with moist theta and the horizontal mixing in real space (use_theta_m 1, diff_opt 2, km_opt 4).

THE BREAKAGE THIS PREVENTS: a forecast from a WRF namelist with this pair fell back to the ordinary steps without a
reason of its own; and an opened gate that takes a form with another order of terms would change the forecast.
"""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest

from gpuwm.config import RunConfig
from gpuwm.core import arwen_plus, arwen_plus_mixing


def _main(**changes):
    values = dict(nx=96, ny=80, nz=49, dx=3000.0, dy=3000.0, dt=15.0, specified=True, moist=True, moist_cq=True,
                  use_theta_m=1, diff_opt=2, km_opt=4, mp_physics=8, bl_pbl_physics=5, sf_sfclay_physics=5,
                  sf_surface_physics=3, num_soil_layers=9, damp_opt=3, diff_6th_opt=2, h_sca_adv_order=5, h_mom_adv_order=5)
    values.update(changes)
    base = RunConfig(nx=96, ny=80, nz=49, dx=3000.0, dy=3000.0, ztop=20000.0, dt=15.0, run_seconds=60.0)
    return SimpleNamespace(**{**dataclasses.asdict(base), **values})


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(arwen_plus, "_RUN_OFF", frozenset())
    monkeypatch.delenv("ARWEN_PLUS", raising=False)


@pytest.mark.parametrize("changes", [
    {}, dict(mp_physics=18, nssl_ccn_on=0), dict(damp_opt=0), dict(bl_mynn_version="gsd_41"),
    dict(v_mom_adv_order=5, v_sca_adv_order=5, zadvect_implicit=1), dict(diff_6th_form="noaa_wrf39"),
    dict(bl_pbl_physics=1), dict(mp_physics=28), dict(mp_physics=30), dict(mp_physics=10), dict(mp_physics=6), dict(nested=True, specified=False)])
def test_the_pair_takes_every_part_of_the_dynamics(changes):
    cfg = _main(**changes)
    assert arwen_plus.full_mixing_main(cfg) and arwen_plus.moist_coordinates(cfg)
    assert all(arwen_plus.holds(part, cfg) for part in arwen_plus.DYNAMICS)
    assert arwen_plus.unsupported(SimpleNamespace(domains=(cfg,))) == []


@pytest.mark.parametrize("changes", [
    dict(damp_opt=1), dict(bl_pbl_physics=0), dict(km_opt=2), dict(mp_physics=0), dict(nested=True), dict(specified=False),
    dict(dfi_opt=1), dict(use_theta_m=0)])
def test_other_settings_stay_as_they_were(changes):
    cfg = _main(**changes)
    assert not arwen_plus.full_mixing_main(cfg)
    if cfg.use_theta_m:
        assert not arwen_plus.moist_coordinates(cfg)
        assert arwen_plus.unsupported(SimpleNamespace(domains=(cfg,)))


@pytest.mark.parametrize("edges", [dict(), dict(nested=True, specified=False)])
@pytest.mark.parametrize("mp", (8, 18, 28, 10, 6, 16, 50))
@pytest.mark.parametrize("diff_opt", (1, 2))
def test_every_scheme_and_a_live_nest_take_the_parts_and_keep_the_ordinary_words(edges, mp, diff_opt):
    """Only a main domain with Thompson or NSSL and diff_opt = 1 has run the general text of the joined transport."""
    cfg = _main(mp_physics=mp, diff_opt=diff_opt, **edges)
    assert arwen_plus.moist_coordinates(cfg) and arwen_plus.unsupported(SimpleNamespace(domains=(cfg,))) == []
    assert arwen_plus.ordinary_words(cfg) == (diff_opt == 2 or bool(edges) or mp not in (8, 18))
    assert not arwen_plus.ordinary_words(_main(use_theta_m=0, mp_physics=mp, diff_opt=diff_opt, **edges))


def test_the_mixing_keeps_the_order_of_the_ordinary_launches():
    assert arwen_plus_mixing._ordered(_main())
    assert not arwen_plus_mixing._ordered(_main(use_theta_m=0))


def test_a_nest_takes_the_parts_and_keeps_its_own_price():
    # The storage plan of a nest is measured with diff_opt = 1.
    cfg = _main(bl_mynn_version="wrf_461", ra_physics=4)
    assert arwen_plus._automatic_child(cfg) and not arwen_plus.planned_child(cfg)


def test_no_planes_are_charged_that_the_ordered_mixing_never_takes(monkeypatch):
    monkeypatch.setenv("ARWEN_PLUS", "default")
    monkeypatch.setattr(arwen_plus, "on", lambda part, cfg=None: True)
    assert set(arwen_plus.scratch_slots(_main())) == {"arwen_plus_scalar_frame"}


def test_the_time_t_rows_are_not_left_to_a_filter_that_never_runs(monkeypatch):
    """The deferred save of the hydrometeors is finished by the coordinate filter alone."""
    from gpuwm.core import dycore
    monkeypatch.setattr(arwen_plus, "moist_part", lambda *_: True)
    state = SimpleNamespace(p=SimpleNamespace(size=96 * 80 * 49))
    cfg = _main(mp_physics=18, obs_nudge_opt=0, diff_6th_slopeopt=0)
    assert not dycore._filter_mass(state, cfg)
    assert dycore._filter_mass(state, _main(mp_physics=18, obs_nudge_opt=0, diff_6th_slopeopt=0, diff_opt=1))


def test_the_line_names_what_keeps_a_part_off(monkeypatch):
    """THE BREAKAGE THIS PREVENTS: a domain with dry theta and diff_opt = 1 read "mixing (turned off)"; nobody had."""
    line = arwen_plus.domain_line(_main(use_theta_m=0, diff_opt=1))
    assert "mixing (diff_opt = 1 (with dry theta it takes 2))" in line and "turned off" not in line
    monkeypatch.setenv("ARWEN_PLUS_ADVECTION", "0")
    assert "advection (turned off)" in arwen_plus.domain_line(_main())

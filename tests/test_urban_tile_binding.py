"""The urban model follows the tile its buffer holds (CPU).

The card twin, word for word against one grid, is
tests/test_urban_tiles_equal_one_card_gpu.py.
"""
import sys
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.core.urban_driver import UrbanCoupler
from gpuwm.core.urban_state import UrbanSolar


def _coupler(option=1):
    shape = (3, 4)
    fields = {"utype_urb2d": np.zeros(shape, np.int32),
              "frc_urb2d": np.zeros(shape, np.float32)}
    state = SimpleNamespace(option=option, fields=fields, solar=UrbanSolar(),
                            urban_mask=fields["utype_urb2d"] > 0)
    return UrbanCoupler(
        state, lsm=2, start_time=datetime(2026, 7, 1, 18, tzinfo=timezone.utc),
        latitude_deg=np.full(shape, 35.0), longitude_deg=np.full(shape, -90.0),
        module=SimpleNamespace(), generation="wrf_461")


def test_the_urban_sun_grids_are_gathered_per_tile(monkeypatch):
    """BREAKAGE PREVENTED.  A streamed or split run with sf_urban_physics > 0
    stopped before its first step: GeographyNotGatherable named
    driver.urban_coupler.latitude_deg and longitude_deg."""
    from tilestream import physics_inventory  # noqa: F401 -- before the shim
    from tilestream.driver import assert_geography_gathered, geography_inventory

    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(ndarray=np.ndarray))
    state = SimpleNamespace(p=np.zeros((7, 3, 4), np.float32),
                            physics=SimpleNamespace(urban_coupler=_coupler()))
    got = geography_inventory(state)
    assert_geography_gathered(state, keys=got)
    assert set(got) == {"urban/latitude_deg", "urban/longitude_deg"}


def test_the_city_mask_the_columns_and_the_sun_follow_the_tile(monkeypatch):
    monkeypatch.setitem(sys.modules, "cupy", np)
    coupler = _coupler(option=3)
    state = coupler.state
    coupler.update_solar(600.0, 1800.0)
    coupler.follow_tile(1800.0)
    assert not state.urban_mask.any()
    plan = state.bem_plan = object()
    coupler.follow_tile(1800.0)
    assert state.bem_plan is plan, "one footprint keeps its column list"

    # The gather writes another tile's window into the same arrays.
    state.fields["utype_urb2d"][1, 2] = 5
    state.fields["frc_urb2d"][1, 2] = 0.6
    coupler.latitude_deg[...] = 48.0
    coupler.longitude_deg[...] = 2.0
    coupler.follow_tile(1800.0)
    assert state.bem_plan is None
    assert state.urban_mask.dtype == np.int32
    assert state.urban_mask[1, 2] == 1 and state.urban_mask.sum() == 1
    fresh = _coupler()
    fresh.latitude_deg[...], fresh.longitude_deg[...] = 48.0, 2.0
    fresh.update_solar(600.0, 1800.0)
    for name in ("coszen", "hrang", "xlat", "xlong"):
        assert np.array_equal(getattr(state.solar, name),
                              getattr(fresh.state.solar, name)), name
    assert state.solar.model_time == 600.0


def test_country_ground_does_not_keep_the_building_length_of_the_tile_before(monkeypatch):
    """BEP writes its building length on city columns only.  A buffer that held
    a city took it to the next tile, where the BouLac scheme shortened the
    turbulent mixing length of country ground by it."""
    monkeypatch.setitem(sys.modules, "cupy", np)
    for option in (2, 3):
        coupler = _coupler(option=option)
        state = coupler.state
        state.pbl_terms = {"dl_u_bep": np.zeros((5, 3, 4), np.float32)}
        state.fields["utype_urb2d"][1, 2] = 5
        state.fields["frc_urb2d"][1, 2] = 0.6
        coupler.follow_tile(1800.0)
        state.pbl_terms["dl_u_bep"][:, 1, 2] = 14.0      # what BEP wrote there

        state.fields["utype_urb2d"][...] = 0
        state.fields["frc_urb2d"][...] = 0.0
        coupler.follow_tile(1800.0)
        assert not state.pbl_terms["dl_u_bep"].any()


def _window(coupler, north, east):
    """The buffer as the watch sees it once the gather has written another window's place into it."""
    coupler.latitude_deg[...], coupler.longitude_deg[...] = (
        place + np.arange(12, dtype=np.float32).reshape(3, 4) / 8 for place in (north, east))
    return ({"p": np.zeros((7, 3, 4), np.float32)},
            {"urban/latitude_deg": coupler.latitude_deg, "urban/longitude_deg": coupler.longitude_deg})


def test_the_look_at_a_step_lets_the_held_sun_pass(monkeypatch):
    """BREAKAGE PREVENTED.  The look at the first steps of a tiled run named the date, the time and the place of a city's
    sun: its card test stopped there, and a user's log said that it was not known whether a later step reads them."""
    from tilestream import held_state

    monkeypatch.setitem(sys.modules, "cupy", np)
    monkeypatch.setenv(held_state.MODE_ENV, "stop")
    coupler = _coupler()
    state = SimpleNamespace(p=np.zeros((7, 3, 4), np.float32), physics=SimpleNamespace(urban_coupler=coupler))
    _window(coupler, 30.0, -100.0)
    coupler.update_solar(600.0, 1800.0)
    held = held_state.HeldState(state, *_window(coupler, 48.0, 2.0))
    held.before()
    coupler.follow_tile(1800.0)
    coupler.update_solar(90000.0, 1800.0)       # the next radiation call, on the day after
    held.refuse_what_is_kept()


@pytest.mark.parametrize("follows", [True, False])
def test_a_sun_that_stays_with_the_window_before_still_stops_the_run(monkeypatch, follows):
    """The way a user runs it: the places are not taken from the look, only the seam makes them right."""
    from gpuwm.core.streaming import StreamingRefused
    from tilestream import held_state

    monkeypatch.setitem(sys.modules, "cupy", np)
    monkeypatch.setenv(held_state.MODE_ENV, "")
    coupler, watch = _coupler(), held_state.Watch()
    state = SimpleNamespace(p=np.zeros((7, 3, 4), np.float32), physics=SimpleNamespace(urban_coupler=coupler))
    held = watch.before(state, *_window(coupler, 30.0, -100.0))
    coupler.update_solar(600.0, 1800.0)
    watch.after(held)
    held = watch.before(state, *_window(coupler, 48.0, 2.0))
    if follows:
        coupler.follow_tile(1800.0)
        watch.after(held)
    else:
        with pytest.raises(StreamingRefused, match="keeps UrbanCoupler._solar_footprint"):
            watch.after(held)

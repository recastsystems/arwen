"""HRRR absolute source-lead and model-relative forcing contracts."""

from datetime import datetime

import pytest

from gpuwm.hrrr_forecast import (
    hrrr_cycle_horizon,
    hrrr_forcing_end_hour,
    hrrr_source_window,
    validate_hrrr_source_forecast_hours,
)


def test_extended_and_standard_cycles_have_explicit_public_horizons():
    for hour in (0, 6, 12, 18):
        assert hrrr_cycle_horizon(datetime(2026, 7, 18, hour)) == 48
    for hour in (1, 5, 17, 23):
        assert hrrr_cycle_horizon(datetime(2026, 7, 18, hour)) == 18


@pytest.mark.parametrize("cycle, longest", [
    (datetime(2018, 7, 12, 0), 36), (datetime(2018, 7, 12, 6), 36), (datetime(2020, 8, 10, 12), 36), (datetime(2020, 8, 10, 13), 18),
    (datetime(2020, 12, 1, 18), 36), (datetime(2020, 12, 2, 12), 48)])
def test_an_older_hrrr_run_ends_where_its_version_ended(cycle, longest):
    """A run past the last published hour stops there, a day's forecast later."""

    from gpuwm import fetch, fetch_routes
    from gpuwm.source_adapters import get_source_adapter

    assert hrrr_cycle_horizon(cycle) == longest
    assert get_source_adapter("hrrr").cycle_grid.horizon(cycle) == longest
    assert fetch.hrrr_forecast_hours(longest, cycle)[-1] == longest
    with pytest.raises(ValueError, match=f"horizon f{longest}"):
        fetch.hrrr_forecast_hours(longest + 1, cycle)
    for source in ("hrrr-prs", "hrrr-native"):
        route = fetch_routes.route_for(source)
        assert fetch_routes.ladder_for(route, cycle)[-1] == longest
        with pytest.raises(ValueError, match=f"through f{longest:03d}"):
            fetch_routes.resolve_leads(route, cycle, longest + 1)


@pytest.mark.parametrize("cycle, longest", [
    (datetime(2018, 7, 13, 12), 36), (datetime(2020, 12, 1, 18), 36), (datetime(2020, 12, 1, 21), 18),
    (datetime(2020, 12, 2, 0), 48), (datetime(2026, 7, 18, 12), 48), (datetime(2026, 7, 18, 15), 18)])
def test_an_older_alaska_run_ends_where_its_version_ended(cycle, longest):
    """The 03/09/15/21Z runs end at hour 18 in every version."""

    from gpuwm import domain_wizard, fetch_routes

    assert domain_wizard.forecast_start_hour_refusal("hrrr-ak", 0, longest, cycle) is None
    assert f"f{longest:03d} horizon" in domain_wizard.forecast_start_hour_refusal(
        "hrrr-ak", 0, longest + 1, cycle)
    route = fetch_routes.route_for("hrrr-ak")
    assert fetch_routes.resolve_leads(route, cycle, longest)[-1] == longest
    with pytest.raises(ValueError, match=f"through f{longest:03d}"):
        fetch_routes.resolve_leads(route, cycle, longest + 1)


@pytest.mark.parametrize(
    ("cycle", "start", "duration", "expected"),
    [
        (datetime(2026, 7, 18, 5), 12, 6 * 3600, tuple(range(12, 19))),
    ],
    ids=['cycle0-12-21600-expected0'],
)
def test_source_windows_retain_absolute_leads_without_duration_cap(
        cycle, start, duration, expected):
    assert hrrr_source_window(
        cycle=cycle, start_hour=start, run_seconds=duration,
        end_hour=expected[-1]) == expected
    assert tuple(range(len(expected))) == tuple(
        hour - expected[0] for hour in expected)


def test_source_window_rejects_duration_end_drift_and_cycle_overrun():
    with pytest.raises(ValueError, match="must be f18"):
        hrrr_source_window(
            cycle=datetime(2026, 7, 18, 5), start_hour=12,
            run_seconds=6 * 3600, end_hour=17)
    with pytest.raises(ValueError, match="horizon f18"):
        hrrr_source_window(
            cycle=datetime(2026, 7, 18, 5), start_hour=18,
            run_seconds=3600)


def test_source_lead_validator_rejects_gaps_duplicates_and_global_overrun():
    for hours in ((12, 14), (12, 12), (48, 49)):
        with pytest.raises(ValueError):
            validate_hrrr_source_forecast_hours(hours)


def test_forcing_end_hour_is_the_one_shared_endpoint_ceiling():
    """The endpoint convention both HRRR stages must derive from.

    A sub-hour run's endpoint lies BETWEEN forcing hours -- 900 s ends
    at 0.25 h, between f000 and f001 -- and hourly boundary forcing
    brackets every model instant between two frames, so the endpoint is
    a ceiling with a floor of one, never ``run_seconds // 3600``.  The
    preparer already sized its window this way; the direct hierarchy
    recomputed the endpoint with a floor and refused the preparer's own
    sub-hour roots ("expected (0,), got (0, 1)").
    """

    assert hrrr_forcing_end_hour(900.0) == 1
    assert hrrr_forcing_end_hour(3600.0) == 1
    assert hrrr_forcing_end_hour(3600) == 1
    assert hrrr_forcing_end_hour(3601.0) == 2
    assert hrrr_forcing_end_hour(43_200.0) == 12
    for invalid in (0.0, -900.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="finite and positive"):
            hrrr_forcing_end_hour(invalid)
    # The preparer's window is this same arithmetic offset by the start
    # lead: a 900 s run at lead 0 fetches and seals f000 AND f001.
    assert hrrr_source_window(
        cycle=datetime(2026, 7, 28, 18), start_hour=0,
        run_seconds=900.0) == (0, 1)

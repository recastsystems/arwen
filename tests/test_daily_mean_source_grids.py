"""Daily lake-air means must not mix distinct source grid locations."""
from datetime import datetime, timedelta
from types import SimpleNamespace
import numpy as np
from gpuwm.ingest.horiz import DailyMeanAirTemperature


def snapshot(hour, temperature, latitude, longitude):
    shape = (len(latitude), len(longitude))
    return SimpleNamespace(valid_time=datetime(2024, 1, 1) + timedelta(hours=hour),
        latitude=np.asarray(latitude), longitude=np.asarray(longitude), projection=None,
        fields={'SKINTEMP':np.full(shape, 290.), 'T2':np.full(shape, temperature)})


def test_different_shapes_and_equal_shapes_at_different_locations():
    frames = [snapshot(0, 280., [0, 1, 2], [0, 1, 2]),
              snapshot(3, 290., [0, 2], [0, 2]),
              snapshot(6, 300., [0, 2], [0, 2]),
              snapshot(9, 320., [1, 3], [0, 2])]
    mean = DailyMeanAirTemperature(frames)
    for frame, value, used in zip(frames, [280., 295., 295., 320.], [1, 2, 2, 1]):
        field, receipt = mean(frame)
        np.testing.assert_array_equal(field, np.full_like(frame.fields['T2'], value))
        assert len(receipt['times']) == used


def test_uniform_grid_keeps_forcing_order_arithmetic():
    values = [280.1234567, 291.2345678, 301.3456789]
    frames = [snapshot(i * 3, value, [0, 1], [0, 1]) for i, value in enumerate(values)]
    expected = frames[0].fields['T2'].copy()
    for frame in frames[1:]:
        expected = expected + frame.fields['T2']
    expected /= len(frames)
    field, _ = DailyMeanAirTemperature(frames)(frames[1])
    assert field.tobytes() == expected.tobytes()


def test_projected_grid_accepts_immutable_projection_metadata():
    from types import MappingProxyType
    first = snapshot(0, 280., [0, 1], [0, 1])
    second = snapshot(3, 300., [0, 1], [0, 1])
    first.projection = MappingProxyType({'family':'lambert_conformal',
        'parameters':MappingProxyType({'latin1':30.})})
    second.projection = {'family':'lambert_conformal', 'parameters':{'latin1':30.}}
    field, receipt = DailyMeanAirTemperature([first, second])(first)
    np.testing.assert_array_equal(field, np.full((2, 2), 290.))
    assert len(receipt['times']) == 2


def _early_catalog(monkeypatch):
    """A case whose files begin a day before its start, warmer every six hours."""
    from gpuwm.ingest import preflight
    frames = tuple(snapshot(6 * i, 270. + i, [0, 1], [0, 1]) for i in range(8))
    monkeypatch.setattr(preflight, "_lake_ice_provider",
                        lambda data, catalog, first=None: (first or catalog.snapshots[0]).valid_time)
    catalog = preflight.replace(preflight._empty_catalog(), snapshots=frames,
                                valid_times=tuple(frame.valid_time for frame in frames))
    return preflight, catalog, frames


def test_files_that_begin_before_the_run_are_read_from_its_start(monkeypatch):
    preflight, catalog, frames = _early_catalog(monkeypatch)
    start = frames[4].valid_time
    at_start = preflight.catalog_at_start(catalog, None, start)
    assert at_start.lake_ice_provider == at_start.run_start == start
    assert at_start.valid_times == catalog.valid_times and at_start.fingerprint == catalog.fingerprint
    field, receipt = DailyMeanAirTemperature(at_start.snapshots, start=at_start.run_start)(frames[4])
    np.testing.assert_array_equal(field, np.full((2, 2), 275.5))   # 274 to 277, not 270 to 273
    assert receipt["times"][0] == start.isoformat() and len(receipt["times"]) == 4
    assert preflight.catalog_at_start(at_start, None, start) is at_start


def test_files_that_begin_with_the_run_are_left_as_they_are(monkeypatch):
    preflight, catalog, frames = _early_catalog(monkeypatch)
    assert preflight.catalog_at_start(catalog, None, frames[0].valid_time) is catalog

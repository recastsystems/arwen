"""A start's drop and crystal counts are mapped as their mass is, so no drop is larger than the source's.

METGRID.TBL maps QC/QR/QI/QS/QG with ``four_pt`` and QN* with ``nearest_neighbor``.  Between a rainy source cell and a
dry one the rain was shared out and its count was not: a 3 km start from a 60 km gpuwm-hex state (31 March 2023 18 UTC)
held 73,306 rain cells whose count the start then had to throw away, echoes of 38 dBZ where the source gives 25, and
577 jumps of more than 10 dB between neighbours, along the source's cells.
"""
from dataclasses import replace
from datetime import datetime

import numpy as np
import pytest

from conftest import requires_wps_masked_chain_bridge
from gpuwm.ingest.grib import Era5Snapshot
from gpuwm.ingest.horiz import interpolate_era5_to_lambert, number_chain
from gpuwm.static.lambert import LambertGrid

PAIRS = (("QC", "QNC", 2.0e8), ("QR", "QNR", 5.0e3), ("QI", "QNI", 4.0e4), ("QS", "QNS", 3.0e3), ("QG", "QNG", 1.0e3))
WPS = "nearest_neighbor+four_pt+average_4pt"

numerics_fast = pytest.fixture(lambda monkeypatch: monkeypatch.setattr("gpuwm.numerics.peek", lambda: "fast"))


def _source(**changes):
    """Half-degree cells; a block of 3 x 4 of them holds cloud, rain, ice, snow and graupel, each with its count."""
    latitude, longitude = np.linspace(30.0, 35.0, 11), np.linspace(-100.0, -94.0, 13)
    levels = np.array([850.0, 700.0])
    shape = (2, latitude.size, longitude.size)
    fields = {"T": np.full(shape, 280.0), "QNWFA": np.arange(np.prod(shape), dtype=np.float64).reshape(shape) * 1.0e6}
    wet = np.zeros(shape, dtype=bool)
    wet[:, 4:7, 5:9] = True
    uneven = 1.0 + 0.5 * np.sin(np.arange(np.prod(shape))).reshape(shape)
    for mass, number, count in PAIRS:
        fields[mass] = np.where(wet, 1.0e-4 * uneven, 0.0)
        fields[number] = np.where(wet, count * uneven[:, ::-1], 0.0)
    fields.update(changes)
    return Era5Snapshot(valid_time=datetime(2026, 7, 20, 6), levels_hpa=levels, latitude=latitude, longitude=longitude,
                        fields={name: value for name, value in fields.items() if value is not None}), wet


def _map(snapshot):
    grid = LambertGrid(ref_lat=32.5, ref_lon=-97.0, truelat1=32.5, truelat2=32.5, stand_lon=-97.0, dx=9000.0, dy=9000.0,
                       e_we=41, e_sn=41)
    met = interpolate_era5_to_lambert(snapshot, grid, backend="cpu")
    return {name: np.asarray(value, dtype=np.float64) for name, value in met.fields.items()}, met.horizontal_operators


@requires_wps_masked_chain_bridge
def test_no_particle_is_larger_or_smaller_than_the_sources(numerics_fast):
    snapshot, wet = _source()
    fields, operators = _map(snapshot)
    for mass, number, _ in PAIRS:
        one = snapshot.fields[mass][wet] / snapshot.fields[number][wet]
        there = fields[mass] > 1.0e-4 * snapshot.fields[mass].max()
        assert there.sum() > 200, mass
        assert (fields[number][there] > 0.0).all(), number
        mapped = fields[mass][there] / fields[number][there]
        assert mapped.max() <= one.max() * 1.001 and mapped.min() >= one.min() * 0.999, (number, mapped.min(), mapped.max())
        assert operators[number] == "four_pt+" + WPS


@requires_wps_masked_chain_bridge
def test_strict_numerics_and_aerosol_keep_the_rows_of_wps(monkeypatch, numerics_fast):
    snapshot, _ = _source()
    fast, operators = _map(snapshot)
    assert operators["QNWFA"] == WPS
    monkeypatch.setattr("gpuwm.numerics.peek", lambda: "strict")
    strict, operators = _map(snapshot)
    for _, number, _ in PAIRS:
        assert operators[number] == WPS
        # Nearest neighbour: every value is one of the source's, and it is not the fast one.
        assert np.isin(strict[number], snapshot.fields[number].astype(np.float32)).all()
        assert not np.array_equal(strict[number], fast[number])
    for name in strict:
        if name not in {number for _, number, _ in PAIRS}:
            assert np.array_equal(strict[name], fast[name]), name


@requires_wps_masked_chain_bridge
def test_missing_counts(numerics_fast):
    """No count in the file: none is made here.  A missing cell: the nearest one's.  A count without mass: kept."""
    whole, _ = _source()
    without, _ = _map(_source(QNR=None)[0])
    assert "QNR" not in without and "QNR_SFC" not in without
    assert np.array_equal(without["QR"], _map(whole)[0]["QR"])

    holed = whole.fields["QNR"].copy()
    holed[:, 5, 6] = np.nan
    fields, _ = _map(_source(QNR=holed)[0])
    assert np.isfinite(fields["QNR"]).all()
    rain = fields["QR"] > 1.0e-5
    assert (fields["QNR"][rain] > 0.0).mean() > 0.9

    dry, _ = _map(_source(QR=np.zeros_like(whole.fields["QR"]))[0])
    assert not dry["QR"].any() and np.array_equal(dry["QNR"], _map(whole)[0]["QNR"])


def test_the_hail_count_stays_on_the_rows_of_wps(numerics_fast):
    """No source of this pass brings a hail mass, so its count has none to follow."""
    assert "+".join(number_chain("QNH")) == "+".join(number_chain("QNWFA")) == "+".join(number_chain("QNIFA")) == WPS


@requires_wps_masked_chain_bridge
def test_a_window_of_the_source_gives_the_same_counts(monkeypatch, tmp_path, numerics_fast):
    import test_mapped_frameset_streaming as fixture
    from gpuwm.ingest.atmospheric_window import WindowedAtmosphericSnapshot
    from test_atmospheric_window import assert_horizontal_exact, target
    monkeypatch.setattr(fixture, "_NY", 31)
    monkeypatch.setattr(fixture, "_NX", 37)
    frame = fixture._one_frame()
    fields = dict(frame.fields)
    values = np.random.default_rng(31).uniform(0.0, 5.0e3, fields["air_temperature"].values.shape)
    values[values < 2.0e3] = 0.0
    fields["rain_number"] = replace(fields["air_temperature"], name="rain_number", units="kg-1", values=values,
                                    source_references=("fixture:rain_number",))
    frame = replace(frame, fields=fields)
    directory = fixture.engine_bridge.write_frameset(tmp_path / "numbers", (frame,))
    authority = tmp_path / "authority"
    authority.write_text("rain-count window witness")
    bundle = fixture._bundle(directory, authority)
    small = bundle.regular_snapshots().for_grids((target(),))[0]
    assert isinstance(small, WindowedAtmosphericSnapshot)
    mapped = [interpolate_era5_to_lambert(one, target(), backend="cpu") for one in (bundle.regular_snapshots()[0], small)]
    assert_horizontal_exact(*mapped)
    assert mapped[1].horizontal_operators["QNR"] == "four_pt+" + WPS and np.asarray(mapped[1].fields["QNR"]).any()

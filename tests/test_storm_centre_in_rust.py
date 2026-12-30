"""The storm tracker's centre in the preparation library gives the words of the NumPy statements it replaced."""

from __future__ import annotations

import types

import numpy as np
import pytest

import numpy_references as old
from gpuwm.core import storm_tracking as tracking


def _plane(kind, dtype, seed):
    noise = np.random.default_rng(seed)
    j, i = np.mgrid[0:97, 0:123].astype(float)
    plane = noise.normal(0.0, 4.0, (97, 123))
    for _ in range(noise.integers(1, 5)):
        y, x, wide = noise.uniform(5, 90), noise.uniform(5, 118), noise.uniform(2, 9)
        plane += noise.uniform(30, 70) * np.exp(-((j - y) ** 2 + (i - x) ** 2) / (2 * wide ** 2))
    if kind == "steps":          # many equal values, and cells that only reach the threshold
        plane = np.round(plane / 10) * 10
    if kind == "holes":
        plane[noise.random(plane.shape) < 0.1] = np.nan
        plane[3, 4], plane[90, 100] = np.inf, -np.inf
    return plane.astype(dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("kind", ["smooth", "steps", "holes"])
def test_the_centre_has_the_same_words(kind, dtype):
    seen = set()
    for seed in range(12):
        plane = _plane(kind, dtype, seed)
        for box in ((slice(0, 97), slice(0, 123)), (slice(11, 80), slice(7, 95)), (slice(40, 42), slice(60, 61))):
            for threshold in (-5.0, 10.0, 30.0, 45.5, 200.0):
                for radius in (None, 0.4, 7.3, 16.666666666666668, 500.0):
                    ours = tracking.weighted_centroid(plane, threshold, box, radius)
                    theirs = old.weighted_centroid(plane, threshold, box, radius)
                    assert ours == theirs, (seed, box, threshold, radius)
                    seen.add(None if ours is None else tuple(sorted(ours)))
    assert len(seen) == 4, "none, a whole window, one centre and a competing one"


def test_the_span_and_the_composite():
    plane = _plane("holes", np.float64, 3)
    box = (slice(2, 50), slice(3, 70))
    finite = plane[box][np.isfinite(plane[box])]
    assert tracking.signal_span(plane, box) == float(finite.max()) - float(finite.min())
    assert tracking.signal_span(np.full((9, 9), np.nan), (slice(0, 9), slice(0, 9))) is None
    assert tracking.signal_span(plane, (slice(5, 5), slice(0, 9))) is None
    volume = np.random.default_rng(1).normal(20, 15, (12, 30, 40)).astype(np.float32)
    volume[4, 5, 6] = np.nan
    found = tracking.signal_plane(types.SimpleNamespace(refl_10cm=volume), "reflectivity")
    assert found.dtype == np.float64
    np.testing.assert_array_equal(found, volume.astype(np.float64).max(axis=0))


@pytest.mark.parametrize("kind", ["smooth", "steps", "holes"])
def test_the_edges_and_the_minimum(kind):
    from gpuwm.core import track_boundary

    said, closed = set(), set()
    for seed in range(12):
        plane = -_plane(kind, np.float64, seed)
        for box in ((slice(0, 97), slice(0, 123)), (slice(11, 80), slice(7, 95)), (slice(0, 20), slice(100, 123)),
                    (slice(5, 5), slice(0, 9))):
            centre = (0.5 * (box[1].start + box[1].stop), 0.5 * (box[0].start + box[0].stop))
            for radius in (None, 3.0, 30.5):
                for threshold in (0.0, 8.0, 40.0):
                    for at in (None, centre):
                        ours = tracking.signal_closure(plane, box, threshold, centre=at, radius_cells=radius)
                        assert ours == old.signal_closure(plane, box, threshold, centre=at, radius_cells=radius)
                        closed.add(ours["closed"])
                for extremum in ("minimum", "maximum"):
                    ours = track_boundary.boundary_reason(plane, box, centre, extremum=extremum, radius_cells=radius)
                    assert ours == old.boundary_reason(plane, box, centre, extremum=extremum, radius_cells=radius)
                    said.add(ours)
            for ceiling in (-1000.0, -20.0, 100.0):
                window = plane[box]
                valid = np.isfinite(window) & (window <= ceiling)
                found = tracking.locate_signal(plane, "pressure", ceiling, box)
                if not valid.any():
                    assert found is None
                    continue
                j, i = np.unravel_index(int(np.argmin(np.where(valid, window, np.inf))), window.shape)
                assert (found["cj"], found["ci"], found["max_value"]) == (j + box[0].start, i + box[1].start, -window[j, i])
    assert len(closed) == 2 and len(said) > 1

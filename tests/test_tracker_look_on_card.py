"""A look of the storm tracker gives the same answer with its plane left on the card.

A tracker without ``cadence_seconds`` looks at every step, and each look
copied its whole plane to the host to read a few numbers from it.
"""
from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import requires_gpu

from gpuwm.core import storm_tracking as st
from gpuwm.core.card_plane import CardPlane


class _Card(np.ndarray):
    """A NumPy array that answers as a card array and counts what leaves it."""

    left = 0

    def get(self):
        _Card.left += self.size
        return np.array(self, subok=False)

    def __getitem__(self, item):
        return np.asarray(super().__getitem__(item)).view(_Card)


def _stand_in(monkeypatch):
    card = lambda value: np.asarray(value).view(_Card)
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(
        float64=np.float64, inf=np.inf, isfinite=np.isfinite, argmin=np.argmin, asarray=np.asarray,
        where=np.where, stack=lambda values: card(np.stack([np.asarray(v) for v in values])),
        ascontiguousarray=lambda value: card(np.ascontiguousarray(value))))
    return card


def _plane(seed, lows, *, ny=160, nx=170, holes=False):
    noise = np.random.default_rng(seed)
    j, i = np.mgrid[0:ny, 0:nx].astype(float)
    plane = 1012.0 + 0.01 * i + noise.normal(0.0, 0.05, (ny, nx))
    for y, x, depth, wide in lows:
        plane -= depth * np.exp(-((j - y) ** 2 + (i - x) ** 2) / (2 * wide ** 2))
    if seed % 3 == 0:                           # equal least cells: the first one counts
        plane = np.round(plane, 1)
    if holes:
        plane[noise.random(plane.shape) < 0.03] = np.nan
        plane[2, 3], plane[90, 100] = -np.inf, np.inf
    return plane


MOVING = [[(70 + 2 * n, 60 + 3 * n, 14.0, 9.0)] for n in range(5)]
CASES = {
    "one low": (MOVING, {}),
    "holes": (MOVING, {"holes": True}),
    "through the edge": ([[(70, 40 - 13 * n, 14.0, 6.0)] for n in range(5)], {}),
    "a far deeper low": ([[(70, 60, 12.0, 6.0), (110, 110, 6.0 + 5 * n, 8.0)] for n in range(5)], {}),
    "no low": ([[]] * 3, {}),
    "nothing finite": (None, {}),
}
MSLP = dict(level_hpa=0.0, pressure_center="minimum", threshold=1030.0)
CONFIGS = {
    "minimum": MSLP,
    "minimum, then a level": dict(MSLP, threshold=1002.0, fallback_level_hpa=850.0),
    "centroid under a ceiling": dict(level_hpa=0.0, threshold=1005.0),
    "one level": dict(level_hpa=850.0, threshold=6.0, radius_km=60.0),
    "three levels": dict(level_hpa=(850.0, 700.0, 500.0), threshold=6.0, radius_km=60.0),
}


def _looks(config, planes, make, margin):
    tracker = st.StormTracker(st.FollowConfig(
        field="pressure", search_margin_cells=margin, min_shift_cells=1, max_shift_cells=6,
        cooldown_seconds=0.0, **config))
    asked = []
    for n, plane in enumerate(planes):
        nest = st.NestFootprint(grid_id=2, i_parent_start=36, j_parent_start=46, parent_grid_ratio=3,
                                child_nx=150, child_ny=150, parent_dx_m=9000.0)
        asked.append(tracker.desired_shift(make(plane), nest, 900.0 * (n + 1)))
        asked.append(repr(tracker.last_fix))
    return asked, tracker.drain_receipts(), tracker.state_json()


@pytest.mark.parametrize("config", CONFIGS)
@pytest.mark.parametrize("case", CASES)
def test_a_look_says_the_same(monkeypatch, case, config):
    card = _stand_in(monkeypatch)
    lows, more = CASES[case]
    planes = ([np.full((160, 170), np.nan)] * 2 if lows is None
              else [_plane(seed, one, **more) for seed, one in enumerate(lows)])

    def plane_of(state, field, *, level_hpa=None, card=False, **_):
        plane = state.plane if level_hpa is None else state.plane * (level_hpa / 850.0)
        return CardPlane(state.card(plane)) if card else plane

    monkeypatch.setattr(st, "_plane_from_state", plane_of)
    state = lambda plane: SimpleNamespace(plane=plane, card=card)
    for margin in (0, 25, 400):
        host = _looks(CONFIGS[config], planes, state, margin)
        with monkeypatch.context() as there:
            there.setattr(st, "_card_words", lambda *_: {"card": True})
            _Card.left = 0
            assert _looks(CONFIGS[config], planes, state, margin) == host
        if config == "minimum" and case in ("one low", "holes"):
            assert _Card.left / len(planes) < 400, "three numbers and a ring, not a plane of 27,200 cells"


def test_the_card_plane_reads_as_the_host_plane(monkeypatch):
    card = _stand_in(monkeypatch)
    plane = _plane(4, MOVING[0], holes=True)
    ours = CardPlane(card(plane.astype(np.float32)))
    theirs = plane.astype(np.float32).astype(np.float64)
    box = (slice(5, 60), slice(7, 90))
    same = np.testing.assert_array_equal
    same(ours[box], theirs[box]); same(-ours[box], -theirs[box]); same((-ours)[box], -theirs[box])
    same(np.asarray(ours), theirs); same(np.asarray(-ours), -theirs)
    same(ours[np.array([3, 140]), np.array([9, 0])], theirs[[3, 140], [9, 0]])
    assert ours[150, 160] == theirs[150, 160] and ours.shape == theirs.shape
    assert ours.extremes((slice(5, 5), slice(0, 9))) is None


def test_only_a_large_plane_on_the_card_is_searched_there():
    from gpuwm.core.storm_tracking import _card_words

    def state(ny, nx, **more):
        return SimpleNamespace(p=SimpleNamespace(shape=(50, ny, nx), **more))

    card = {"__cuda_array_interface__": {}}
    for field in ("pressure", "attribute"):
        assert _card_words(state(900, 900, **card), field) == {"card": True}
        assert _card_words(state(450, 450, **card), field) == {}
        assert _card_words(state(900, 900), field) == {}
    assert _card_words(state(900, 900, **card), "uh") == {}


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("config", CONFIGS)
def test_a_look_on_a_card_says_the_same(config, monkeypatch):
    import cupy as cp
    monkeypatch.setattr(st, "CARD_SEARCH_CELLS", 0)
    from test_storm_tracking_isobaric_gpu import _state

    states = [_state(cp, ny=160, nx=170, seed=seed) for seed in (3, 11)]
    for state in states:
        theta = 300.0 + 60.0 * (1.0 - state.p / 101000.0)
        state.total_theta, state.qv = (lambda theta=theta: theta), cp.full_like(state.p, 0.004)
    mslp = {key: value for key, value in CONFIGS[config].items()}
    if "minimum" in config or "ceiling" in config:
        mslp["threshold"] = 1100.0
    for margin in (0, 25, 400):
        with pytest.MonkeyPatch.context() as there:
            there.setattr(st, "_card_words", lambda *_: {})
            host = _looks(mslp, states, lambda state: state, margin)
        assert _looks(mslp, states, lambda state: state, margin) == host

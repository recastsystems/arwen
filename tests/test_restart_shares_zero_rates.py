"""A domain carried on from a checkpoint holds no more than one that started: the rates nobody writes share one array."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.io import restart

SHAPES = dict(ru=(3, 4, 6), rv=(3, 5, 5), rtheta=(3, 4, 5), rqv=(3, 4, 5), rqc=(3, 4, 5), rqr=(3, 4, 5))


class _Card(np.ndarray):
    """Stands for an array of the card."""


def _driver(kind):
    def rates():
        return SimpleNamespace(**{name: np.zeros(shape, np.float32).view(kind) for name, shape in SHAPES.items()})
    driver = SimpleNamespace(rthratenlw=np.ones((3, 4, 5), np.float32) if kind is np.ndarray else object(),
                             cumulus_tendencies=rates(), radiation_tendencies=rates())
    driver.radiation_tendencies.rtheta[...] = 7.0
    return driver


@pytest.fixture
def card(monkeypatch):
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(
        ndarray=_Card, float32=np.float32, uint32=np.uint32, any=np.any, stack=np.stack))
    from gpuwm.core import physics_inventory
    monkeypatch.setattr(physics_inventory, "held_zero_cumulus_components", lambda cfg: ("ru", "rv", "rtheta", "rqv", "rqc"))


def _all(driver):
    return [getattr(driver.cumulus_tendencies, n) for n in ("ru", "rv", "rtheta", "rqv", "rqc")] + [
        getattr(driver.radiation_tendencies, n) for n in ("ru", "rv", "rqv", "rqc")]


def test_they_share_one_array_and_keep_shape_and_words(card):
    driver = _driver(_Card)
    restart._share_rates_nobody_writes(driver, SimpleNamespace())
    parts = _all(driver)
    assert all(np.shares_memory(parts[0], part) for part in parts)
    assert [p.shape for p in parts[:2]] == [SHAPES["ru"], SHAPES["rv"]] and not any(p.any() for p in parts)
    # What a scheme writes stays an array of its own.
    assert (driver.radiation_tendencies.rtheta == 7.0).all()
    assert not np.shares_memory(driver.radiation_tendencies.rtheta, parts[0])


@pytest.mark.parametrize("value", [-0.0, 1e-30, np.nan])
def test_one_other_word_leaves_all_alone(card, value):
    driver = _driver(_Card)
    driver.cumulus_tendencies.rqv[1, 2, 3] = value
    before = [id(p) for p in _all(driver)]
    restart._share_rates_nobody_writes(driver, SimpleNamespace())
    assert [id(p) for p in _all(driver)] == before


def test_a_host_state_stays_as_it_is(card):
    driver = _driver(np.ndarray)
    before = [id(p) for p in _all(driver)]
    restart._share_rates_nobody_writes(driver, SimpleNamespace())
    assert [id(p) for p in _all(driver)] == before


def test_the_restore_asks_for_it():
    import inspect
    source = inspect.getsource(restart._apply_validated_restart)
    assert source.index("_restore_driver(") < source.index("_share_rates_nobody_writes(")

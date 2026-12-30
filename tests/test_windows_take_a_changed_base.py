"""A nest's feedback that writes its parent's base state reaches the windows the parent steps in."""
from __future__ import annotations

import sys
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from tilestream import driver


def _run(monkeypatch, *, on_card):
    """A tiled run of two windows, between two steps, on a stand-in card."""
    cupy = ModuleType("cupy")
    cupy.asarray = np.array
    cupy.asnumpy = np.array
    cupy.ndarray = type("DeviceArray", (), {})
    cupy.cuda = SimpleNamespace(Device=lambda _id: nullcontext(),
                                get_current_stream=lambda: SimpleNamespace(synchronize=lambda: None))
    monkeypatch.setitem(sys.modules, "cupy", cupy)
    home = {"setup/mub2d": np.ones((4, 5), np.float32)}
    run = driver.TiledRun.__new__(driver.TiledRun)
    vars(run).update(_geography_of=[0, 1], _gathered_ahead=0, _pending=False, _device_id=0,
                     _geography_home=home if on_card else None,
                     _geography_card={name: value.copy() for name, value in home.items()} if on_card else None)
    return run, home


@pytest.mark.parametrize("on_card", [True, False])
def test_every_window_takes_the_base_state_again(monkeypatch, on_card):
    run, home = _run(monkeypatch, on_card=on_card)
    run.setup_changed()
    home["setup/mub2d"][1, 2] = 7.0             # the feedback writes after it has said so
    run._renew_setup_on_card()
    assert run._geography_of == [None, None] and run._gathered_ahead is None and not run._setup_stale
    if on_card:
        np.testing.assert_array_equal(run._geography_card["setup/mub2d"], home["setup/mub2d"])


def test_a_step_without_a_change_copies_nothing(monkeypatch):
    run, home = _run(monkeypatch, on_card=True)
    home["setup/mub2d"][1, 2] = 7.0
    run._renew_setup_on_card()
    assert run._geography_card["setup/mub2d"][1, 2] == 1.0 and run._geography_of == [0, 1]


class _OnTheCard:
    """An array of a store that is kept on the card."""

    def __init__(self, values):
        self.values = values

    shape = property(lambda self: self.values.shape)

    def __getitem__(self, window):
        return _OnTheCard(self.values[window])

    def __setitem__(self, window, value):
        self.values[window] = value

    def __ne__(self, value):
        return self.values != value


@pytest.mark.parametrize("store", ["host", "device"])
def test_a_loaded_window_does_not_keep_the_terrain_of_before_the_feedback(monkeypatch, store):
    """The nest writes through this source; a window that notes its tile as loaded is not loaded again."""
    from gpuwm.core.nest_operands import NestWindowSource

    run, home = _run(monkeypatch, on_card=False)
    sys.modules["cupy"].any = np.any
    mub = home["setup/mub2d"]
    source = NestWindowSource.__new__(NestWindowSource)
    vars(source).update(owner=SimpleNamespace(tiled_run=run), _store={"state/mup": np.zeros((4, 5))}, state=None,
                        read_only=False, device_to_host_bytes=0, geography=home,
                        array=lambda name: mub if store == "host" else _OnTheCard(mub))
    window = (slice(0, 4), slice(0, 5))
    source.write("mub2d", window, mub.copy())
    assert run._geography_of == [0, 1]          # the same terrain again: nothing to load
    source.write("mub2d", window, mub + 1)
    assert run._geography_of == [None, None] and mub[0, 0] == 2.0

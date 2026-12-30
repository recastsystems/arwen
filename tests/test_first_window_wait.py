"""One wait for the card stands before the first window of a run, and again before the first window after a restart.

Tables kept for the whole card are filled while the model is built or a checkpoint is loaded; the windows read them on
streams of their own.  Without the wait a window could launch on a table that had not arrived.
"""
from contextlib import nullcontext
import sys
from types import SimpleNamespace

import pytest

from tilestream import driver


@pytest.fixture
def run(monkeypatch):
    calls = []
    runtime = SimpleNamespace(deviceSynchronize=lambda: calls.append("wait"))
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(cuda=SimpleNamespace(Device=nullcontext, runtime=runtime)))
    tiled = driver.TiledRun.__new__(driver.TiledRun)
    tiled._require_open = lambda: None
    tiled._device_id, tiled.cfg, tiled._outer_domain_step = 0, SimpleNamespace(), True
    tiled._reseed_clock = lambda scalars: calls.append("reseed")
    tiled._sweep = lambda *args, **how: calls.append("window")
    tiled.calls = calls
    return tiled


def test_the_first_window_waits_once(run):
    for _ in range(3):
        run.sweep(1)
    assert run.calls == ["wait", "window", "window", "window"]


def test_a_loaded_checkpoint_is_waited_for(run):
    run.sweep(1)
    run.reseed_clock({})
    run.sweep(1)
    run.sweep(1)
    assert run.calls == ["wait", "window", "reseed", "wait", "window", "window"]

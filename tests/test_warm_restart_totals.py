"""A downscaled child that began with ``--warm-from``, stopped and started again.

Such a child has precipitation totals in its outermost cells: the earlier
child's on ground both share, the parent's elsewhere
(:mod:`gpuwm.offline_child_warm`).  Microphysics never runs in those cells, so
no later step brings a lost total back.  Measured on a 240 x 240 child of
24 May 2011: a restart after 20 steps set RAINNC to zero in all 956 cells of
the ring (up to 30.2 mm), HAILNC in 621 and GRAUPELNC in 610, and every other
word was the unbroken run's.
"""

from __future__ import annotations

import ast
import inspect

import numpy as np
import pytest

from gpuwm import offline_child_run
from gpuwm.io import restart
from test_restart import _cfg, _fill_serialized, _fill_setup, _shim_state

TOTALS = ("mp_rainnc", "mp_snownc", "mp_graupelnc", "mp_hailnc", "cu_rainc")
LAST_STEP = ("mp_rainncv", "mp_snowncv", "mp_graupelncv", "mp_hailncv", "mp_sr")
#: Largest gust, hail size (since the last frame and since the start), updraught, graupel load, updraught helicity.
MAXIMA = ("wspd10max", "hail_max2d", "hail_max2d_run", "w_up_max", "grpl_max", "up_heli_max")


def _child(monkeypatch, *, seed):
    """A nested child with a value of its own in every cell of every total and maximum."""
    cfg = _cfg(nx=8, ny=7, moist=True, mp_physics=10, nested=True)
    state = _shim_state(cfg, monkeypatch)
    _fill_setup(state)
    _fill_serialized(state, seed=seed)
    rng = np.random.default_rng(seed)
    for slot in TOTALS + LAST_STEP + MAXIMA:
        state.scratch((cfg.ny, cfg.nx), slot)[...] = 0.5 + np.abs(rng.standard_normal((cfg.ny, cfg.nx)))
    return cfg, state


def _words(state):
    return {slot: np.asarray(state._scratch[slot]).tobytes() for slot in TOTALS + LAST_STEP + MAXIMA}


def test_the_totals_and_maxima_are_the_files_in_every_cell(monkeypatch, tmp_path):
    cfg, stopped = _child(monkeypatch, seed=1)
    path = restart.write_restart(tmp_path / "child.npz", stopped, cfg)
    _, again = _child(monkeypatch, seed=2)      # what the warm start has just put there, once more
    assert not set(_words(again).items()) & set(_words(stopped).items())
    restart.restore_restart(path, again, cfg, keep_ring_totals=True)
    assert _words(again) == _words(stopped)


def test_a_second_stop_loses_nothing_either(monkeypatch, tmp_path):
    cfg, state = _child(monkeypatch, seed=1)
    first = _words(state)
    for k in range(2):
        path = restart.write_restart(tmp_path / f"{k}.npz", state, cfg)
        _, state = _child(monkeypatch, seed=5 + k)
        restart.restore_restart(path, state, cfg, keep_ring_totals=True)
    assert _words(state) == first


@pytest.mark.parametrize("keep", (False, True))
def test_heating_and_reflectivity_in_the_ring_stay_zero(monkeypatch, tmp_path, keep):
    """Both feed a step or a map and are zero there in any run: nothing carries them into the ring."""
    cfg, stopped = _child(monkeypatch, seed=1)
    stopped.h_diabatic[...] = 1.0
    stopped.scratch((cfg.nz, cfg.ny, cfg.nx), "refl_10cm")[...] = 40.0
    path = restart.write_restart(tmp_path / "child.npz", stopped, cfg)
    _, again = _child(monkeypatch, seed=2)
    restart.restore_restart(path, again, cfg, keep_ring_totals=keep)
    for field in (again.h_diabatic, again._scratch["refl_10cm"]):
        assert (field[:, 1:-1, 1:-1] != 0).all()
        assert (field[:, 0] == 0).all() and (field[:, -1] == 0).all()
        assert (field[..., 0] == 0).all() and (field[..., -1] == 0).all()


def test_the_childs_restart_asks_for_them():
    calls = [node for node in ast.walk(ast.parse(inspect.getsource(offline_child_run)))
             if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "restore_restart"]
    assert calls and all(
        any(word.arg == "keep_ring_totals" and getattr(word.value, "value", None) is True for word in call.keywords)
        for call in calls)

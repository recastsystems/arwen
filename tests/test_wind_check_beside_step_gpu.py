"""The wind check of a whole domain is read beside the end of its step.

The adaptive clock needs a step's Courant numbers before it can choose the
next step.  They are final after the third stage; what the step queues after
that (microphysics, diagnostics) must not hold them back, or the card runs
dry while the next step is issued.
"""
import threading
from types import SimpleNamespace as NS

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytestmark = pytest.mark.gpu


def _case(grid_id=31):
    from tilestream import harness
    cfg = harness.make_config(8, 4, 4, dt=1., dx=1., dy=1., grid_id=grid_id)
    f = lambda shape, value: cp.full(shape, value, dtype=cp.float32)
    state = NS(mup=f((4, 8), 0), mub2d=f((4, 8), 1), c1f=f(5, 1), c2f=f(5, 0), rdnw=f(4, 1),
               u=f((4, 4, 9), 2.), v=f((4, 5, 8), 3.), msfu=f((4, 9), 1), msfv=f((5, 8), 1))
    return cfg, state


@pytest.fixture
def recording(monkeypatch):
    from gpuwm.core import dycore
    monkeypatch.delenv("GPUWM_WRF_CFL_PROBE", raising=False)
    dycore.reset_wrf_cfl_recording()
    dycore.enable_wrf_cfl_recording()
    yield dycore
    dycore.reset_wrf_cfl_recording()


def test_each_step_gives_the_row_of_that_step(recording):
    cfg, state = _case()
    for value in (.25, .5, .125):
        ww = cp.zeros((5, 4, 8), dtype=cp.float32)
        ww[1:4] = value
        for _ in range(3):
            recording.record_wrf_vertical_cfl(state, cfg, ww)
        calls = recording._WRF_CFL_CALLS[cfg.grid_id]
        assert recording._WRF_CFL_PENDING[cfg.grid_id][0] == calls
        assert recording.take_wrf_cfl(cfg.grid_id) == (value, 3.)
        row = cp.asnumpy(recording._WRF_CFL_STAT[cfg.grid_id][calls // 3 - 1])
        np.testing.assert_array_equal(recording._WRF_CFL_PENDING[cfg.grid_id][2][0][2], row)


def test_the_row_does_not_wait_for_the_rest_of_the_step(recording):
    cfg, state = _case()
    ww = cp.zeros((5, 4, 8), dtype=cp.float32)
    ww[1:4] = .25
    gate, answer = threading.Event(), []
    stream = cp.cuda.Stream()
    device = cp.cuda.Device()
    with stream:
        for _ in range(3):
            recording.record_wrf_vertical_cfl(state, cfg, ww)
        # What a step still has to do after its third stage, made endless.
        stream.launch_host_func(lambda _: gate.wait(60), None)

    def ask():
        with device, stream:
            answer.append(recording.take_wrf_cfl(cfg.grid_id))

    asking = threading.Thread(target=ask, daemon=True)
    asking.start()
    asking.join(10)
    early = list(answer)
    gate.set()
    asking.join(60)
    stream.synchronize()
    assert early == [(.25, 3.)]


def test_a_row_of_an_unfinished_step_is_read_the_plain_way(recording):
    cfg, state = _case()
    ww = cp.zeros((5, 4, 8), dtype=cp.float32)
    ww[1:4] = .25
    for _ in range(3):
        recording.record_wrf_vertical_cfl(state, cfg, ww)
    ww[1:4] = .75
    recording.record_wrf_vertical_cfl(state, cfg, ww)
    assert recording.take_wrf_cfl(cfg.grid_id) == (.75, 3.)

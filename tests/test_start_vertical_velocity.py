"""A start built by gpuwm can take WRF's start W, by GPUWM_START_W=wrf.

real.exe writes W = 0 and WRF fills the column from the wind over the
terrain before its first step (start_em.F:1476-1532); ``gpuwm run
--wrfinput`` does the same.  ``gpuwm sim`` and ``gpuwm run --met-em``
integrate from the zeros unless the switch asks for WRF's column.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.ingest.wrfinput_startup import (START_W_ENV,
                                           fill_start_vertical_velocity)
from tests.test_wrfinput_cold_start import _wrf_set_w_surface

f32 = np.float32
ON = {START_W_ENV: "wrf"}


def _start(*, xp=np, w=0.0, **edges):
    nz, ny, nx = 5, 6, 7
    rng = np.random.default_rng(11)
    jj, ii = np.mgrid[0:ny, 0:nx]
    fields = dict(
        u=rng.uniform(-12., 15., (nz, ny, nx + 1)), v=rng.uniform(-9., 11., (nz, ny + 1, nx)),
        ht=40. * ii + 25. * jj + 15. * np.sin(ii * 1.3 + jj * .7),
        msft=rng.uniform(.98, 1.03, (ny, nx)), znw=np.linspace(1., 0., nz + 1) ** 1.3,
        w=np.full((nz + 1, ny, nx), w), w0=np.zeros((nz + 1, ny, nx)))
    state = SimpleNamespace(cf1=f32(1.53), cf2=f32(-.61), cf3=f32(.08),
                            **{k: xp.asarray(v.astype(f32)) for k, v in fields.items()})
    cfg = SimpleNamespace(**{**dict(dx=3000., dy=3000., open_x=False, open_y=False,
                                    specified=False, nested=False), **edges})
    return SimpleNamespace(state=state, vertical_velocity_initialization={"policy": "zero"}), cfg


def _expected(state, cfg, periodic):
    host = {k: np.asarray(v.get() if hasattr(v, "get") else v) for k, v in vars(state).items()}
    return _wrf_set_w_surface(
        host["u"], host["v"], host["ht"], host["msft"], host["msft"], host["znw"],
        state.cf1, state.cf2, state.cf3, f32(f32(1.) / f32(cfg.dx)),
        f32(f32(1.) / f32(cfg.dy)), periodic, periodic)


@pytest.mark.parametrize("edges,periodic", [
    (dict(specified=True), False), (dict(nested=True), False), ({}, True)])
def test_the_switch_fills_w_with_wrfs_own_words(edges, periodic):
    result, cfg = _start(**edges)
    expected = _expected(result.state, cfg, periodic)
    assert fill_start_vertical_velocity(result, cfg, environ=ON)
    assert np.abs(expected[0]).max() > 0.05
    for name in ("w", "w0"):
        np.testing.assert_array_equal(getattr(result.state, name).view(np.uint32),
                                      expected.view(np.uint32))
    assert result.vertical_velocity_initialization["policy"] == "wrf-set_w_surface-filled"


@pytest.mark.parametrize("environ", [{}, {START_W_ENV: ""}, {START_W_ENV: "zero"}])
def test_without_the_switch_the_start_keeps_its_zeros(environ):
    result, cfg = _start(specified=True)
    assert not fill_start_vertical_velocity(result, cfg, environ=environ)
    assert not result.state.w.any()
    assert result.vertical_velocity_initialization == {"policy": "zero"}


def test_a_w_the_source_carried_is_kept():
    result, cfg = _start(specified=True)
    result.state.w[2, 3, 3] = f32(4.)
    before = result.state.w.copy()
    assert not fill_start_vertical_velocity(result, cfg, environ=ON)
    np.testing.assert_array_equal(result.state.w, before)


def test_an_unknown_choice_is_refused_by_name():
    result, cfg = _start()
    with pytest.raises(ValueError, match="GPUWM_START_W must be one of zero, wrf"):
        fill_start_vertical_velocity(result, cfg, environ={START_W_ENV: "yes"})


@pytest.mark.gpu
def test_a_start_state_on_the_card_gets_the_same_words():
    cp = pytest.importorskip("cupy")
    result, cfg = _start(xp=cp, specified=True)
    expected = _expected(result.state, cfg, False)
    assert fill_start_vertical_velocity(result, cfg, environ=ON)
    np.testing.assert_array_equal(cp.asnumpy(result.state.w).view(np.uint32),
                                  expected.view(np.uint32))

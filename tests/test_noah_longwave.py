"""The ground's true longwave in Noah (gpuwm.core.noah_longwave): hot dry ground no longer runs away, ordinary ground hardly moves.

THE BREAKAGE THIS PREVENTS: on a calm, dry peak of 7 km the skin climbed past the health gate of 400 K, because WRF's Noah takes
the ground's longwave from a straight line about the air temperature. The kernel's own text is compiled for the CPU here and
stepped on one column, once as WRF has it and once with the option.
"""
import ctypes
import shutil
import subprocess
import sys

import numpy as np
import pytest

from gpuwm import numerics
from gpuwm.core import kernels, noah, noah_longwave
from gpuwm.core.noah import load_tables, pack_params

from tests.test_noah_rain_on_snow import DZS, SHIM

needs_cpp = pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++ to compile the kernel text for the CPU")
DT = 18.0
SIGMA = 5.67e-8


@pytest.fixture(scope="module")
def columns(tmp_path_factory):
    """(WRF's column, the column with the option), each a function of the launch arguments."""
    made = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(numerics, "peek", lambda: "fast")
        for on in ("0", "1"):
            patch.setenv(noah_longwave.ENV, on)
            where = tmp_path_factory.mktemp("longwave" + on)
            (where / "column.cpp").write_text(SHIM + kernels.module_source("noah"), encoding="utf-8")
            subprocess.run(["g++", "-std=c++17", "-O1", "-w", "-fPIC", "-shared", "-o", str(where / "column.so"),
                            str(where / "column.cpp")], check=True)
            made.append(ctypes.CDLL(str(where / "column.so")).noah_column)
    return made


@pytest.fixture
def hold(columns, monkeypatch):
    """Both columns under the same weather for some hours: [state by name, ...] and the skin of every call."""
    params = pack_params(load_tables())
    monkeypatch.setitem(sys.modules, "cupy", np)
    monkeypatch.setattr(noah, "_device_tables", lambda params, dzs: tuple(
        np.ascontiguousarray(a, np.float32) for a in (params.veg, params.soil, params.gen, dzs)))

    def run(*, hours, air, pressure, sun, glw, exchange, water=0.05, ground=None, vegetation=16, soil=1, green=1.0, snow=0.0, first=None):
        out = []
        for column in columns:
            ground_k = air if ground is None else ground
            qgh = 0.622 * 611.2 * np.exp(17.67 * (air - 273.15) / (air - 29.65)) / pressure
            col = dict(psfc=1.003 * pressure, sfcprs=pressure, sfctmp=air, qv1=0.3 * qgh, qgh=qgh, dz8w1=60.0, glw=glw, swdown=sun, sr=0.0,
                       chs=exchange, cqs2=2 * exchange, chs2=2 * exchange, vegfra=green, shdmin=1.0, shdmax=max(green, 2.0), tmn=ground_k,
                       xland=1.0, snoalb=0.65, embck=0.95, tsk=ground_k if first is None else first, snow=snow, snowh=snow * 0.005, smois=np.full(4, water),
                       sh2o=np.full(4, water), tslb=np.full(4, ground_k), albedo=0.2, albbck=0.2, emiss=0.95, z0=0.05, znt=0.05, lai=1.0)
            state = {name: (np.zeros((4, 1, 1), np.float32) if name in noah._F3D else np.zeros((1, 1), np.float32))
                     for name in (*noah._F2D, *noah._F3D)}
            state.update(ivgtyp=np.array([[vegetation]], np.int32), isltyp=np.array([[soil]], np.int32), ebal=np.zeros((1, 1), np.int32))
            for name, value in col.items():
                if name in state:
                    state[name][...] = np.asarray(value).reshape(state[name].shape)

            def kernel(grid, block, args, column=column):
                column(*(a.ctypes.data_as(ctypes.c_void_p) if isinstance(a, np.ndarray)
                         else ctypes.c_int(int(a)) if isinstance(a, np.integer) else ctypes.c_float(float(a)) for a in args))
            monkeypatch.setattr(kernels, "get_kernel", lambda module, name: kernel)
            skin = []
            for _ in range(max(1, int(round(hours * 3600.0 / DT)))):
                noah.launch_noah(state, params, DT, DZS)
                skin.append(float(state["tsk"][0, 0]))
            out.append(({name: np.array(value).ravel().astype(float) for name, value in state.items()}, np.array(skin)))
        return out
    return run


#: A calm, dry summit in the noon sun: 7 km up, thin air, next to no exchange with it.
SUMMIT = dict(hours=6.0, air=262.0, pressure=42000.0, sun=1300.0, glw=130.0, exchange=0.0007, water=0.02, vegetation=19, soil=16)


@needs_cpp
def test_the_skin_of_a_calm_dry_summit_stays_sane(hold):
    (wrf, wrf_skin), (true, true_skin) = hold(**SUMMIT)
    print("summit", wrf_skin[-1], true_skin[-1], wrf["noahres"][0], true["noahres"][0])
    assert wrf_skin[-1] > 400.0 and true_skin[-1] < 365.0    # 400 K is where the health check ends a run
    # NOAHRES adds the surface budget up with the true sigma*T^4: WRF's line leaves out what the option brings back.
    assert wrf["noahres"][0] < -400.0
    assert abs(true["noahres"][0]) < 1.0
    assert np.all(np.diff(true_skin[5:]) > -0.05)            # it settles, it does not swing


@needs_cpp
@pytest.mark.parametrize("name, weather, most", [
    ("grass in the sun", dict(air=293.0, pressure=98000.0, sun=800.0, glw=340.0, exchange=0.015, water=0.25, vegetation=10, soil=6, green=70.0), 0.3),
    ("cloudy day", dict(air=288.0, pressure=98000.0, sun=150.0, glw=370.0, exchange=0.02, water=0.3, vegetation=10, soil=6, green=70.0), 0.02),
    ("windy night", dict(air=283.0, pressure=98000.0, sun=0.0, glw=280.0, exchange=0.01, water=0.25, vegetation=10, soil=6, green=70.0), 0.05),
    ("desert noon", dict(air=308.0, pressure=95000.0, sun=950.0, glw=400.0, exchange=0.015, water=0.05), 2.5)])
def test_ordinary_ground_hardly_changes(hold, name, weather, most):
    (wrf, wrf_skin), (true, true_skin) = hold(hours=3.0, **weather)
    print(name, wrf_skin[-1], true_skin[-1], wrf["noahres"][0], true["noahres"][0], wrf["hfx"][0], true["hfx"][0], wrf["lh"][0], true["lh"][0])
    assert -0.02 <= wrf_skin[-1] - true_skin[-1] <= most     # the true curve lies above every straight line: only cooler


@needs_cpp
def test_a_wild_first_guess_is_forgotten_and_a_nan_is_not(hold):
    (_, _), (_, settled) = hold(**SUMMIT)
    for first in (200.0, 390.0):
        (_, _), (_, skin) = hold(first=first, **SUMMIT)
        assert abs(skin[-1] - settled[-1]) < 0.5
    (_, _), (_, skin) = hold(first=float("nan"), **dict(SUMMIT, hours=0.01))
    assert np.isnan(skin[-1])


@needs_cpp
def test_snow_still_melts_at_freezing(hold):
    weather = dict(hours=2.0, air=279.0, pressure=90000.0, sun=500.0, glw=300.0, exchange=0.01, water=0.25, vegetation=10, soil=6, green=30.0,
                   snow=60.0, ground=272.0)
    (wrf, wrf_skin), (true, true_skin) = hold(**weather)
    print("snow", wrf_skin[-1], true_skin[-1], wrf["snow"][0], true["snow"][0])
    assert true["snow"][0] < 60.0 and abs(true["snow"][0] - wrf["snow"][0]) < 1.0
    assert abs(true_skin[-1] - wrf_skin[-1]) < 0.3


def test_a_process_lets_go_of_kernels_made_under_the_other_setting(monkeypatch):
    pytest.importorskip("cupy")
    from types import SimpleNamespace
    import cupy
    monkeypatch.setattr(numerics, "peek", lambda: "fast")
    monkeypatch.setattr(cupy, "cuda", SimpleNamespace(is_available=lambda: True, Device=lambda: SimpleNamespace(synchronize=lambda: None)))
    monkeypatch.setattr(noah_longwave, "_composed", set())
    cleared = []
    loader = lambda: None
    loader.cache_clear = lambda: cleared.append(1)
    monkeypatch.setattr(kernels, "load_module", loader)
    monkeypatch.setenv(noah_longwave.ENV, "1")
    noah_longwave.settle()                                  # nothing is held yet
    kernels.module_source("noah")
    noah_longwave.settle()
    assert not cleared
    monkeypatch.delenv(noah_longwave.ENV)                   # the live session is over
    kernels.module_source("noah")                           # what compiles ahead reads the text first
    noah_longwave.settle()
    assert cleared == [1]
    noah_longwave.settle()
    assert cleared == [1]


@pytest.mark.parametrize("name", sorted(noah_longwave.UNITS))
def test_only_the_switch_changes_the_text(monkeypatch, name):
    monkeypatch.setattr(numerics, "peek", lambda: "fast")
    monkeypatch.delenv(noah_longwave.ENV, raising=False)
    plain = kernels.module_source(name)
    assert "noah_longwave" not in plain
    monkeypatch.setenv(noah_longwave.ENV, "1")
    changed = kernels.module_source(name)
    assert changed.count("noah_longwave") == changed.count("real tskin") == changed.count("noah_penman(sfctmp, t1,") >= 1
    monkeypatch.setattr(numerics, "peek", lambda: "strict")
    with pytest.raises(ValueError, match="word for word"):
        kernels.module_source(name)
    monkeypatch.setenv(noah_longwave.ENV, "2")
    with pytest.raises(ValueError, match="takes 1 or 0"):
        kernels.module_source(name)

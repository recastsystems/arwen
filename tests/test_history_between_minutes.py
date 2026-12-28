"""History every 15, 20 or 30 s with nwp_diagnostics = 1: each file holds its own interval's extremes."""
import ctypes
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
import re
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

import _severe_host as host
import gpuwm
from gpuwm.config import ConfigurationRefused, validate_run_config
from gpuwm.core import kernels, nwp_diagnostics as nwp, nwp_hail
from test_restart import _cfg

GRID = _cfg()
NZ, NY, NX = GRID.nz, GRID.ny, GRID.nx
WINDOWS = nwp.FIELDS[:9]


def _run(dt, interval, **changes):
    return _cfg(nwp_diagnostics=1, uh_layers=1, dt=dt, output_interval_s=interval, **changes)


@pytest.mark.parametrize("dt, interval", [
    (1.5, 15.0), (1.5, 30.0), (0.5, 20.0), (0.5, 0.5), (1.25, 20.0), (5 / 3, 15.0), (2.4, 57.6),
    (1.5, 90.0), (1.5, 60.0), (7.0, 60.0), (18.0, 3600.0)])
def test_whole_steps_or_whole_minutes_are_taken(monkeypatch, dt, interval):
    monkeypatch.setattr(nwp, "native_window", lambda: False)      # the suite runs strict
    validate_run_config(_run(dt, interval))


@pytest.mark.parametrize("dt, interval, adaptive", [
    (1.5, 20.0, False), (0.7, 30.0, False), (30.0, 15.0, False), (90.0, 60.0, False),
    # A step that varies has no whole number of steps in any interval.
    (1.5, 15.0, True), (1.5, 90.0, True)])
def test_an_interval_of_neither_is_refused(monkeypatch, dt, interval, adaptive):
    monkeypatch.setattr(nwp, "native_window", lambda: False)
    with pytest.raises(ConfigurationRefused, match="positive whole-minute history interval"):
        validate_run_config(_run(dt, interval, use_adaptive_time_step=adaptive))


def test_strict_numerics_keeps_wrfs_whole_minutes(monkeypatch):
    monkeypatch.setattr(nwp, "native_window", lambda: True)
    validate_run_config(_run(1.5, 60.0))
    for interval in (15.0, 30.0, 90.0):
        with pytest.raises(ConfigurationRefused, match="positive whole-minute history interval"):
            validate_run_config(_run(1.5, interval))


@pytest.fixture(scope="module")
def window_kernel(tmp_path_factory):
    """nwp_windows.cu itself, compiled as C++ and called column by column."""
    if host.compiler() is None:
        pytest.skip("needs a C++ compiler")
    folder = tmp_path_factory.mktemp("windows")
    text = Path(gpuwm.__file__).with_name("core").joinpath("kernels/nwp_windows.cu").read_text(encoding="utf-8")
    params = re.search(r"void nwp_window_resident\((.*?)\) \{", text, re.S).group(1)
    params = [part.strip() for part in re.sub(r"//[^\n]*", "", params).split(",")]
    names = [re.search(r"(\w+)$", part).group(1) for part in params]
    source = folder / "windows.cpp"
    source.write_text(host.SHIM + "\n#ifndef G\n#define G 9.81f\n#endif\n" + text + f"""
extern "C" void run({', '.join(params)}) {{
  for (int c = 0; c < ny * nx; ++c) {{ blockIdx.x = c; nwp_window_resident({', '.join(names)}); }}
}}
""", encoding="utf-8")
    library = folder / "windows.so"
    subprocess.run([host.compiler(), "-O2", "-shared", "-fPIC", "-ffp-contract=off", "-o", str(library), str(source)],
                   check=True)
    function = ctypes.CDLL(str(library)).run

    def call(grid, block, args):
        assert len(args) == len(params)
        function(*[ctypes.c_void_p(value.ctypes.data) if "*" in param else
                   (ctypes.c_float if param.startswith("float") else ctypes.c_int)(value)
                   for value, param in zip(args, params)])
    return call


def _state(elapsed=0.0):
    planes = {name.lower(): np.zeros((NY, NX), "f4") for name in nwp.FIELDS}
    planes |= {"nwp_zero": np.zeros((NY, NX), "f4"), "nwp_rho": np.ones((NZ, NY, NX), "f4"),
               "refl_10cm": np.zeros((NZ, NY, NX), "f4"), "nwp_below_400hpa": np.full((NZ // 32 + 1, NY, NX), 0xffffffff, "u4")}
    faces = np.linspace(0, 12000 * 9.81, NZ + 1, dtype="f4")
    return SimpleNamespace(
        w=np.zeros((NZ + 1, NY, NX), "f4"), znw=np.linspace(1, 0, NZ + 1, dtype="f4"), qg=np.zeros((NZ, NY, NX), "f4"),
        php=np.zeros((NZ + 1, NY, NX), "f4"), phb=np.broadcast_to(faces[:, None, None], (NZ + 1, NY, NX)).copy(),
        physics=SimpleNamespace(fields={"u10": np.zeros((NY, NX), "f4"), "v10": np.zeros((NY, NX), "f4")}),
        elapsed_seconds=elapsed, existing_scratch=planes.get, planes=planes)


def _weather(state, n):
    """A new wind and updraft every step, strongest at a step no whole minute falls on."""
    rng = np.random.default_rng(n)
    state.w[1:-1] = rng.normal(0, 5, (NZ - 1, NY, NX))
    for name in ("u10", "v10"):
        state.physics.fields[name][:] = rng.normal(0, 12, (NY, NX))
    return np.hypot(state.physics.fields["u10"], state.physics.fields["v10"])


@pytest.mark.parametrize("dt, interval", [(1.5, 15.0), (1.25, 20.0), (1.5, 30.0), (5 / 3, 15.0), (1.5, 60.0)])
@pytest.mark.parametrize("stop", [None, 45.0, 52.5])
def test_every_file_holds_the_extremes_of_its_own_steps(window_kernel, monkeypatch, dt, interval, stop):
    monkeypatch.setattr(kernels, "get_kernel", lambda module, name: window_kernel)
    monkeypatch.setattr(nwp_hail, "update", lambda *a, **k: None)
    monkeypatch.setattr(nwp, "native_window", lambda: False)
    cfg = _run(dt, interval)
    validate_run_config(cfg)
    exact = Fraction(dt).limit_denominator(1_000_000)
    per_file, total = int(Fraction(interval) / exact), int(180 / exact)
    state, winds, ups, files = _state(), [], [], 0
    for n in range(total):
        if stop is not None and n == int(np.floor(stop / dt + 1e-9)):
            # A restart, or a segment of a following child: a new state, the old planes and clock.
            later = _state()
            for name, plane in state.planes.items():
                later.planes[name][...] = plane
            state = later
        state.elapsed_seconds = float(n * exact)      # what the domain clock sets
        winds.append(_weather(state, n))
        ups.append(state.w[1:-1].max(axis=0))
        nwp.update(state, cfg)
        if (n + 1) % per_file:
            continue
        files += 1
        speed, up = np.max(winds[-per_file:], axis=0), np.max(ups[-per_file:], axis=0)
        np.testing.assert_allclose(state.planes["wspd10max"], speed, rtol=2e-7)
        np.testing.assert_array_equal(state.planes["w_up_max"], np.maximum(up, 0))
        # The largest of the run so far would hide a window that never restarts.
        assert files == 1 or (np.max(winds, axis=0) > speed + 1e-3).any()
    assert files == int(180 / interval)

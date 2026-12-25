# SPDX-License-Identifier: Apache-2.0
"""The GPU extras bring every CUDA library CuPy itself asks for.

THE BREAKAGE THIS PREVENTS: gpuwm is installed where people run their own CuPy programs too, and those need more than a
forecast loads: without cuRAND ``cupy.random.RandomState`` stops with "Failure finding known curand DLL".  The measure
is CuPy's own ``[ctk]`` list, not what our code calls."""
from __future__ import annotations

import tomllib
from importlib import metadata
from pathlib import Path

import numpy as np
import pytest
from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]
#: ``cupy-cuda12x[ctk]`` and ``cupy-cuda13x[ctk]`` of CuPy 14.2 and 14.3, read from their metadata.
CTK = {"cublas", "cudart", "cufft", "curand", "cusolver", "cusparse", "nvrtc"}


def _asked(lines, major):
    """The toolkit parts a list of requirement lines brings on its own, CuPy's ``[ctk]`` opened."""
    parts = set()
    for requirement in map(Requirement, lines):
        if requirement.name == f"cupy-cuda{major}x" and "ctk" in requirement.extras:
            parts |= CTK
        elif requirement.name == "cuda-toolkit":
            parts |= requirement.extras
    return parts


@pytest.mark.parametrize("major", [12, 13])
def test_the_gpu_extras_bring_every_library_cupy_asks_for(major):
    lines = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"]
    assert CTK - _asked(lines[f"gpu-cu{major}"], major) == set(), "a user's own CuPy program stops where one is missing"


def test_the_shorter_list_of_3_1_0_is_caught():
    lines = ["cupy-cuda12x>=14.0", "cuda-toolkit[cublas,cudart,cufft,nvjitlink,nvrtc]==12.*"]
    assert CTK - _asked(lines, 12) == {"curand", "cusolver", "cusparse"}


@pytest.mark.parametrize("major", [12, 13])
def test_the_list_is_the_installed_cupys_own(major):
    """CuPy may add a library to ``[ctk]``; the list above must then follow."""
    try:
        lines = metadata.requires(f"cupy-cuda{major}x") or []
    except metadata.PackageNotFoundError:
        pytest.skip(f"cupy-cuda{major}x is not installed here")
    toolkit = [r for r in map(Requirement, lines) if r.name == "cuda-toolkit" and r.marker and r.marker.evaluate({"extra": "ctk"})]
    if not toolkit:
        pytest.skip("this CuPy states no [ctk] extra")
    assert set().union(*(r.extras for r in toolkit)) <= CTK


def test_the_calibration_step_solves_the_same_system_without_cusolver():
    from types import SimpleNamespace
    from gpuwm.hydro.calibrate import _regularized_solve
    host = SimpleNamespace(asnumpy=np.asarray, asarray=np.asarray)
    rng = np.random.default_rng(3)
    a, right, noise = rng.standard_normal((24, 400)), rng.standard_normal((400, 24)), 0.35
    direct = np.linalg.solve(a.T @ a + noise * np.eye(400), right)
    np.testing.assert_allclose(_regularized_solve(host, a, noise, right), direct, rtol=1e-9, atol=1e-11)


def test_the_check_directions_are_the_same_on_every_card():
    from types import SimpleNamespace
    from gpuwm.ad.gfs_v17.pool import HostDraws
    host = SimpleNamespace(asarray=np.asarray)
    first, second = HostDraws(host, 5), HostDraws(host, 5)
    np.testing.assert_array_equal(first.standard_normal((3, 4)), second.standard_normal((3, 4)))
    assert first.uniform(0.0, 3000.0, 6).shape == (6,)

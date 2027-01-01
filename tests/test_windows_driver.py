# SPDX-License-Identifier: Apache-2.0
"""On Windows without an NVIDIA driver CuPy ends the process when it is asked for a card; gpuwm answers "no card"."""
import ctypes
import importlib
import os
import subprocess
import sys

import pytest

from gpuwm import windows_driver


def _windows(monkeypatch, tmp_path, *, installed=False, elsewhere=False):
    """A Windows whose driver library is in its folder, somewhere else Windows looks, or nowhere."""
    asked = []
    (tmp_path / "System32").mkdir()
    monkeypatch.setattr(windows_driver, "LIBRARY", "no_such_driver.dll")
    if installed:
        (tmp_path / "System32" / windows_driver.LIBRARY).touch()

    def library(name):
        asked.append(name)
        if not elsewhere:
            raise FileNotFoundError(f"Could not find module '{name}'")

    monkeypatch.setenv("SystemRoot", str(tmp_path))
    monkeypatch.setattr(ctypes, "WinDLL", library, raising=False)
    monkeypatch.setattr(windows_driver.os, "name", "nt")
    missing = windows_driver.driver_is_missing()
    monkeypatch.undo()                                      # pathlib and pytest need the real name again
    return missing, asked


def test_a_windows_computer_with_the_driver_is_left_alone(monkeypatch, tmp_path):
    assert _windows(monkeypatch, tmp_path, installed=True) == (False, [])


def test_a_driver_that_windows_finds_elsewhere_counts(monkeypatch, tmp_path):
    assert _windows(monkeypatch, tmp_path, elsewhere=True) == (False, ["no_such_driver.dll"])


def test_a_library_that_is_nowhere_is_a_missing_driver(monkeypatch, tmp_path):
    assert _windows(monkeypatch, tmp_path) == (True, ["no_such_driver.dll"])


@pytest.mark.skipif(os.name == "nt", reason="asks what another system than Windows answers")
def test_no_other_system_is_asked():
    assert windows_driver.driver_is_missing() is False


QUESTIONS = """
import importlib.util, sys
from gpuwm import windows_driver
windows_driver.driver_is_missing = lambda: {missing}
windows_driver.answer_without_one()
importlib.util.find_spec("cupy")                            # asking whether it is there is not importing it
assert "cupy" not in sys.modules
import cupy
ours = {{getattr(cupy.cuda.runtime.getDeviceCount, "__module__", None), cupy.cuda.Device.__module__}}
print("ours" if windows_driver.__name__ in ours else "cupy's")
if {missing}:
    print(cupy.cuda.is_available(), cupy.cuda.runtime.driverGetVersion())
    for ask in (cupy.cuda.runtime.getDeviceCount, cupy.cuda.runtime.getDevice, cupy.cuda.Device,
                lambda: cupy.cuda.Device(0), lambda: cupy.zeros(3), lambda: cupy.asarray([1.0])):
        try:
            ask()
        except cupy.cuda.runtime.CUDARuntimeError as error:
            assert str(error) == windows_driver.NO_CARD and error.status == 100
        else:
            raise SystemExit("a question was answered with a card")
    from gpuwm.core import settled
    print(settled.card())
"""


@pytest.mark.parametrize("missing, said", [(True, ["ours", "False 0", "None"]), (False, ["cupy's"])])
def test_cupy_says_that_there_is_no_card_and_only_there(missing, said):
    if importlib.util.find_spec("cupy") is None:
        pytest.skip("no cupy in this install")
    run = subprocess.run([sys.executable, "-c", QUESTIONS.format(missing=missing)], capture_output=True, text=True,
                         timeout=300)
    assert run.returncode == 0, run.stderr[-2000:]
    assert run.stdout.split("\n")[:-1] == said

"""The memory watch asks the driver through the project's library, which lets go of the interpreter's lock."""
from __future__ import annotations

import ctypes
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from gpuwm.core import card_memory, gpu_mem_watch

SMI = ("--query-compute-apps=pid,used_memory,gpu_uuid", "--query-gpu=uuid,memory.used")
CSV = "--format=csv,noheader,nounits"


@pytest.fixture
def driven(monkeypatch):
    """The library's call, and a CuPy that counts how often it is asked itself."""
    try:
        call = card_memory._bound("gpuwm_card_memory", [ctypes.c_void_p] * 3)
    except (ImportError, OSError, RuntimeError, AttributeError):
        pytest.skip("the project's library is not built here")
    asked = []

    def by_cupy():
        asked.append(threading.get_ident())
        return 30, 100
    fake = SimpleNamespace(cuda=SimpleNamespace(runtime=SimpleNamespace(memGetInfo=by_cupy, getDevice=lambda: 0)))
    assert not isinstance(__import__("gpuwm.io.ncdata", fromlist=["_"])._library(), ctypes.PyDLL)   # it keeps the lock
    monkeypatch.setitem(sys.modules, "cupy", fake)
    monkeypatch.setattr(card_memory, "_CURRENT", threading.local())
    return SimpleNamespace(call=call, asked=asked, fake=fake)


def test_the_answer_is_the_drivers_after_the_first_call_of_a_thread(driven, monkeypatch):
    seen = []

    @ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t))
    def driver(free, total):
        seen.append(threading.get_ident())
        free[0], total[0] = 7 << 32, 24 << 32
        return 0
    monkeypatch.setattr(card_memory, "_MEMORY", (driven.call, ctypes.cast(driver, ctypes.c_void_p).value))
    assert card_memory.free_and_total() == (30, 100)
    assert card_memory.free_and_total() == card_memory.free_and_total() == (7 << 32, 24 << 32)
    assert (len(driven.asked), len(seen)) == (1, 2)
    driven.fake.cuda.runtime.getDevice = lambda: 1              # another card: its context is made current first
    assert card_memory.free_and_total() == (30, 100)
    assert card_memory.free_and_total() == (7 << 32, 24 << 32)


def test_a_driver_that_fails_leaves_the_word_to_cupy(driven, monkeypatch):
    driver = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p)(lambda free, total: 201)
    monkeypatch.setattr(card_memory, "_MEMORY", (driven.call, ctypes.cast(driver, ctypes.c_void_p).value))
    assert [card_memory.free_and_total() for _ in range(3)] == [(30, 100)] * 3
    assert len(driven.asked) == 3


def test_the_watch_reads_through_it(driven, monkeypatch):
    monkeypatch.setattr(card_memory, "free_and_total", lambda: (40, 100))
    assert gpu_mem_watch.default_cupy_probes()[0].read() == 60


def test_without_the_library_cupy_is_asked(driven, monkeypatch):
    monkeypatch.setattr(card_memory, "_MEMORY", False)
    assert [card_memory.free_and_total() for _ in range(2)] == [(30, 100)] * 2
    assert len(driven.asked) == 2


def _nvidia_smi(query):
    try:
        done = subprocess.run(["nvidia-smi", query, CSV], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        pytest.skip("no nvidia-smi here")
    if done.returncode:
        pytest.skip("no card here")
    return done.stdout


@pytest.mark.parametrize("query", SMI)
def test_the_rows_are_those_nvidia_smi_prints(query, monkeypatch):
    monkeypatch.setattr(card_memory, "_ROWS", None)
    if card_memory.smi_rows([query, CSV]) is None:
        pytest.skip("NVML is not asked here")
    for _ in range(20):                    # other programs come and go: the same rows before and after it was asked
        before, theirs, after = card_memory.smi_rows([query, CSV]), _nvidia_smi(query), card_memory.smi_rows([query, CSV])
        if before == after:
            break
        time.sleep(0.2)
    else:
        pytest.skip("the card does not stand still")
    rows = [line for line in theirs.splitlines() if line.strip()]
    assert sorted(before.splitlines()) == sorted(rows)


def test_what_nvml_cannot_say_is_asked_of_nvidia_smi(monkeypatch):
    monkeypatch.setattr(card_memory, "_ROWS", (lambda *args: 52, None))
    ran = []

    def run(command, **kwds):
        ran.append(command)
        return SimpleNamespace(returncode=0, stdout="GPU-1, 7\n", stderr="")
    monkeypatch.setattr(gpu_mem_watch.subprocess, "run", run)
    assert gpu_mem_watch._run_nvidia_smi_text([SMI[1], CSV]) == "GPU-1, 7\n"
    assert card_memory._ROWS is False and len(ran) == 1
    assert card_memory.smi_rows(["--query-gpu=uuid", CSV]) is None

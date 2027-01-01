# SPDX-License-Identifier: Apache-2.0
"""A Windows computer without an NVIDIA driver answers "no card" instead of ending the process.

CuPy has the CUDA runtime built in.  On Windows, without the driver's ``nvcuda.dll``, that runtime ends the process with
an access violation when it is asked for a card: ``import cupy; cupy.cuda.is_available()`` is enough (measured with
cupy-cuda13x 14.3.0).  On Linux the same question raises ``CUDARuntimeError``, which everything in this package that
asks for a card handles.  ``gpuwm domain --card 16gb`` on a laptop without NVIDIA was ended by it.

:func:`answer_without_one` gives CuPy the Linux answer there.  It loads nothing: CuPy is changed when something imports
it, and never where the driver is installed.
"""
from __future__ import annotations

import os
import sys

LIBRARY = "nvcuda.dll"
#: What Python code asks before any work on a card.
QUESTIONS = ("getDeviceCount", "getDevice", "setDevice", "getDeviceProperties", "deviceGetAttribute", "memGetInfo",
             "deviceSynchronize", "streamCreate", "streamSynchronize", "eventCreate")
#: CuPy's own words for status 100; ``cupy.cuda.is_available`` compares them.
NO_CARD = "cudaErrorNoDevice: no CUDA-capable device is detected"


def driver_is_missing() -> bool:
    """Whether this is Windows and the NVIDIA driver's library cannot be found."""
    if os.name != "nt":
        return False
    if os.path.isfile(os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", LIBRARY)):
        return False                                        # where its installer puts it
    import ctypes
    try:
        ctypes.WinDLL(LIBRARY)
    except OSError:
        return True
    return False


def answer(cupy) -> None:
    """Let ``cupy`` say that there is no card, as it does on Linux."""
    runtime = cupy.cuda.runtime

    def no_card(*args, **kwargs):
        # Its constructor asks the runtime for the words, which ends the process like every other question.
        error = runtime.CUDARuntimeError.__new__(runtime.CUDARuntimeError)
        RuntimeError.__init__(error, NO_CARD)
        error.status = 100
        raise error

    class Device(cupy.cuda.Device):
        def __init__(self, device=None):
            no_card()

    for name in QUESTIONS:
        if hasattr(runtime, name):
            setattr(runtime, name, no_card)
    runtime.driverGetVersion = lambda: 0                    # CUDA's answer where no driver is installed
    cupy.cuda.Device = cupy.cuda.device.Device = Device
    cupy.cuda.set_allocator(no_card)                        # what cupy.zeros asks
    cupy.cuda.set_pinned_memory_allocator(no_card)          # and cupy.asarray of numbers in main memory


class _AtImport:
    """Finds CuPy as everybody does, and changes it once it is loaded."""

    def find_spec(self, name, path=None, target=None):
        if name != "cupy":
            return None
        for finder in sys.meta_path:
            spec = None if finder is self or not hasattr(finder, "find_spec") else finder.find_spec(name, path, target)
            if spec is not None:
                break
        else:
            return None
        if spec.loader is not None:
            load = spec.loader.exec_module

            def then_answer(module):
                load(module)
                answer(module)
            spec.loader.exec_module = then_answer
        return spec


def answer_without_one() -> None:
    """Called by ``import gpuwm``."""
    if not driver_is_missing():
        return
    if "cupy" in sys.modules:
        answer(sys.modules["cupy"])
    elif not any(isinstance(finder, _AtImport) for finder in sys.meta_path):
        sys.meta_path.insert(0, _AtImport())

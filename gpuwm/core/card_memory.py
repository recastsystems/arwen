"""What the card holds, asked of the driver without the interpreter's lock.

THE BREAKAGE THIS PREVENTS: the memory watch asks twenty times a second beside
the thread that steps.  CuPy's ``memGetInfo`` keeps the interpreter's lock until
the driver has answered, and while kernels are being launched the driver
answers late: 5.3 ms a reading and 2.5 readings a step in a profile of a
450x369 domain (RTX 5090), in which no other thread could run a line of Python.
And whose bytes they are came from ``nvidia-smi``, two processes every two
seconds for a whole forecast.

Both are now one call each of the project's library
(``tools/rustwx/crates/netcdf-writer/src/card.rs``).  Where it, the driver's
library or NVML is not there, or cannot say it, the old way answers.
"""

from __future__ import annotations

import ctypes
import os
import sys
import threading

_LOCK = threading.Lock()
_MEMORY = _ROWS = None              # not looked for yet; False: not here
_CURRENT = threading.local()        # the card whose context is current on a thread
_ROOM = 1 << 20
_NVML = ("nvmlDeviceGetCount_v2", "nvmlDeviceGetHandleByIndex_v2", "nvmlDeviceGetUUID", "nvmlDeviceGetMigMode",
         "nvmlDeviceGetComputeRunningProcesses_v3", "nvmlDeviceGetMemoryInfo_v2")
#: What ``nvidia-smi`` is asked for, and whether these are the rows of the cards (1) or of the programs (0).
_QUERIES = {"--query-compute-apps=pid,used_memory,gpu_uuid": 0, "--query-gpu=uuid,memory.used": 1}


def _address(library, name: str) -> int:
    return ctypes.cast(getattr(library, name), ctypes.c_void_p).value


def _bound(name: str, args):
    from gpuwm.io import ncdata

    function = getattr(ncdata._library(), name)
    function.argtypes, function.restype = args, ctypes.c_int32
    return function


def _look_for_memory():
    driver = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
    p = ctypes.c_void_p
    return _bound("gpuwm_card_memory", [p, p, p]), _address(driver, "cuMemGetInfo_v2")


def _look_for_rows():
    if sys.platform != "linux" or os.environ.get("GPUWM_BACKEND", "cuda").strip().lower() != "cuda":
        raise OSError("NVML is asked on Linux only")
    call = _bound("gpuwm_card_rows", [ctypes.c_void_p, ctypes.c_int32, ctypes.c_char_p, ctypes.c_size_t,
                                      ctypes.c_void_p])
    nvml = ctypes.CDLL("libnvidia-ml.so.1")
    table = (ctypes.c_void_p * len(_NVML))(*(_address(nvml, name) for name in _NVML))
    if nvml.nvmlInit_v2():
        raise OSError("NVML does not start")
    return call, table


def _once(which: str, look):
    found = globals()[which]
    if found is None:
        with _LOCK:
            found = globals()[which]
            if found is None:
                try:
                    found = look()
                except (ImportError, OSError, RuntimeError, AttributeError):
                    found = False
                globals()[which] = found
    return found


def free_and_total() -> tuple[int, int]:
    """``cupy.cuda.runtime.memGetInfo()`` of the calling thread's card."""
    import cupy as cp

    runtime = cp.cuda.runtime
    found = False if getattr(runtime, "is_hip", False) else _once("_MEMORY", _look_for_memory)
    if not found:
        return runtime.memGetInfo()
    card = runtime.getDevice()
    if getattr(_CURRENT, "card", None) != card:
        # CuPy's own call makes the card's context current on this thread; from then on the driver can be asked.
        answer = runtime.memGetInfo()
        _CURRENT.card = card
        return answer
    call, ask = found
    free, total = ctypes.c_uint64(), ctypes.c_uint64()
    if call(ask, ctypes.byref(free), ctypes.byref(total)):
        _CURRENT.card = None
        return runtime.memGetInfo()             # it says what is wrong
    return free.value, total.value


def smi_rows(arguments) -> str | None:
    """What ``nvidia-smi`` prints for ``arguments``, asked of NVML; None where it has to be asked itself."""
    global _ROWS
    if len(arguments) != 2 or arguments[0] not in _QUERIES or arguments[1] != "--format=csv,noheader,nounits":
        return None
    found = _once("_ROWS", _look_for_rows)
    if not found:
        return None
    call, table = found
    text, size = ctypes.create_string_buffer(_ROOM), ctypes.c_size_t()
    if call(table, _QUERIES[arguments[0]], text, _ROOM, ctypes.byref(size)):
        _ROWS = False                           # a divided card, an old driver: nvidia-smi from now on
        return None
    return text.raw[:size.value].decode("utf-8", "replace")

"""Record one gpuwm process: its driver calls (recorder.cpp), its pool's blocks and its module-level stores.

``CARD_ORDER_RECORD=FOLDER`` and ``CARD_ORDER_RECORDER=LIBRARY`` in the environment, then ``import hook`` before gpuwm.
Three files in FOLDER: ``calls`` (driver calls), ``calls.names`` (kernels and constant memory) and ``blocks.json`` (pool
blocks taken and given back with the lines that asked, and the arrays that module-level stores hold).  The run itself is
unchanged: no wait, no copy and no order is added.
"""
from __future__ import annotations

import concurrent.futures
import ctypes
import functools
import gc
import json
import os
import sys
import threading
import types

import cupy as cp
import numpy as np

FOLDER = os.environ["CARD_ORDER_RECORD"]
OURS = ("gpuwm", "tilestream")
#: A forecast's own state is no store of the card: each window has one.
OWNED = ("DomainState", "TiledRun", "StreamedDomain", "PhysicsDriver")
_LRU = type(functools.lru_cache(maxsize=1)(lambda: 0))


class _Recorder:
    def __init__(self):
        os.makedirs(FOLDER, exist_ok=True)
        library = ctypes.CDLL(os.environ["CARD_ORDER_RECORDER"])
        library.record_sequence.restype = ctypes.c_uint64
        library.record_place.argtypes = [ctypes.c_uint64]
        library.record_start.argtypes = [ctypes.c_char_p]
        answer = library.record_start(os.path.join(FOLDER, "calls").encode())
        if answer:
            raise RuntimeError(f"the driver's calls cannot be recorded: CUPTI answers {answer}")
        self.library, self.on = library, True
        self.step = self.call = self.scans = 0
        self.blocks, self.stacks, self.held, self.skipped = [], {}, {}, set()

    def stack(self):
        frame, rows = sys._getframe(), []          # a block given back while the program ends has no caller at all
        while frame is not None and len(rows) < 8:
            name = frame.f_code.co_filename.replace("\\", "/")
            if "/cupy/" not in name and not name.endswith("card_order/hook.py"):
                for part in OURS:
                    name = name[name.rfind(f"/{part}/") + 1:]
                rows.append(f"{name}:{frame.f_lineno}:{frame.f_code.co_name}")
            frame = frame.f_back
        return self.stacks.setdefault(tuple(rows), len(self.stacks))

    def block(self, address, size):
        if self.on:
            self.blocks.append((int(self.library.record_sequence()), int(address), int(size),
                                int(cp.cuda.get_current_stream().ptr), self.step, self.call, self.stack()))

    def place(self):
        self.library.record_place((self.step << 32) | self.call)


class _PoolHook(cp.cuda.MemoryHook):
    name = "card_order"

    def malloc_postprocess(self, *, device_id, size, mem_size, mem_ptr, pmem_id):
        RECORD.block(mem_ptr, mem_size)

    def free_postprocess(self, *, device_id, mem_size, mem_ptr, pmem_id):
        RECORD.block(mem_ptr, 0)


_thread = threading.local()


def _enter():
    """CuPy keeps its memory hooks per thread."""
    if not getattr(_thread, "hook", None):
        _thread.hook = _PoolHook()
        _thread.hook.__enter__()


def _follow_threads():
    submit, run = concurrent.futures.ThreadPoolExecutor.submit, threading.Thread.run

    def submit_with_hook(self, call, /, *args, **how):
        def inside(*args, **how):
            _enter()
            return call(*args, **how)
        return submit(self, inside, *args, **how)

    def run_with_hook(self):
        _enter()
        return run(self)

    concurrent.futures.ThreadPoolExecutor.submit = submit_with_hook
    threading.Thread.run = run_with_hook


def _look(value, name, depth, seen):
    """Note every device array that ``value`` holds under the store's ``name``."""
    if (value is None or depth > 7 or id(value) in seen
            or isinstance(value, (types.ModuleType, str, bytes, int, float, np.ndarray, np.generic))):
        return
    seen.add(id(value))
    if isinstance(value, cp.ndarray):
        address = int(value.data.ptr)
        if address:
            RECORD.held.setdefault((address, name, RECORD.scans), int(RECORD.library.record_sequence()))
    elif isinstance(value, dict):
        for key, kept in list(value.items()):
            _look(key, name, depth + 1, seen)
            _look(kept, name, depth + 1, seen)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for kept in list(value)[:4096]:
            _look(kept, name, depth + 1, seen)
    elif isinstance(value, _LRU):
        for kept in gc.get_referents(value):
            if isinstance(kept, dict) and "__wrapped__" not in kept:
                for row in list(kept.values()):
                    _look(row, name, depth + 1, seen)
            elif not isinstance(kept, (dict, types.FunctionType, type)):
                _look(kept, name, depth + 1, seen)
    elif isinstance(value, types.FunctionType):
        for cell in value.__closure__ or ():
            try:
                _look(cell.cell_contents, name, depth + 1, seen)
            except ValueError:                                   # an empty cell
                pass
    elif isinstance(value, type):
        if value.__module__.startswith(OURS):
            for key, kept in list(vars(value).items()):
                _look(kept, f"{name}.{key}", depth + 1, seen)
    elif (type(value).__module__ or "").startswith(OURS) and type(value).__name__ not in OWNED:
        slots = [slot for kind in type(value).__mro__ for slot in np.atleast_1d(kind.__dict__.get("__slots__", ()))]
        for kept in [*list(getattr(value, "__dict__", {}).values()), *(getattr(value, str(s), None) for s in slots)]:
            _look(kept, name, depth + 1, seen)


def scan():
    """Which arrays the module-level stores hold now."""
    RECORD.scans += 1
    for module_name, module in list(sys.modules.items()):
        if module is None or not module_name.startswith(OURS):
            continue
        for key, value in list(vars(module).items()):
            if key.startswith("__"):
                continue
            if isinstance(value, (type, types.FunctionType, _LRU)) and value.__module__ != module_name:
                continue                                         # an import: its own module shows it
            try:
                _look(value, f"{module_name}.{key}", 0, set())
            except Exception as error:                           # one odd object must not end the list
                RECORD.skipped.add(f"{module_name}.{key}: {error!r}"[:200])


def follow_steps(dycore):
    """Number the windows' steps within a model step."""
    step = dycore.step

    @functools.wraps(step)
    def numbered(*args, **how):
        RECORD.call += 1
        RECORD.place()
        return step(*args, **how)
    dycore.step = numbered


def next_step():
    """The model goes to its next step."""
    if RECORD.step < 3 or RECORD.step % 4 == 0:
        scan()
    RECORD.step, RECORD.call = RECORD.step + 1, 0
    RECORD.place()


def finish():
    if not RECORD.on:
        return
    scan()
    RECORD.on = False
    RECORD.library.record_stop()
    with open(os.path.join(FOLDER, "blocks.json"), "w", encoding="utf-8") as out:
        json.dump({"blocks": RECORD.blocks, "stacks": [list(rows) for rows in RECORD.stacks],
                   "held": [[address, name, order] for (address, name, _), order in RECORD.held.items()],
                   "skipped": sorted(RECORD.skipped)}, out)


RECORD = _Recorder()
_enter()
_follow_threads()

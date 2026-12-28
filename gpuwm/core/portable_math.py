"""Portable elementwise transcendentals for the host preparation.

NumPy's ``exp``, ``log``, ``log1p``, ``power``, ``sin``, ``cos``, ``tan``,
``arcsin``, ``arctan`` and ``arctan2`` take the C library on most hosts and
their own vector loops on an AVX-512 Linux host, and the C library itself
differs between glibc releases and between glibc and the MSVC runtime.  A
prepared state, receipt hash or pin built from them therefore changes in
its last bits with the machine that prepared it.

These take the CPU preprocessing library ``tools/grib1_bridge`` builds
(``gpuwm_preprocess_cpu``, the one every preparation already loads), whose
``gpuwm_portable_*`` entries run the vendored ``libm`` crate: a pure Rust
port of musl's libm, the same instructions on every x86-64 host whatever
its vector unit or C library.  The work is split over fixed contiguous
ranges, so the thread count never changes an element.

Where that library, or a library new enough to hold the entries, is
absent, every function here stops and names it: the host C library's
answers would be other numbers.

float32 operands (a float32 array, alone or with a Python scalar) take the
single-precision entries (``expf``, ``powf`` and so on); anything else is
computed in float64.  The answers are the libm crate's, not glibc's, so
the transcriptions that must equal a Fortran oracle's glibc calls stay in
:mod:`gpuwm.core.noahmp_libm` and :mod:`gpuwm.core.host_libm`.
"""

from __future__ import annotations

import ctypes
import os
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Final

import numpy as np

__all__ = ["IMPLEMENTATION", "implementation",
           "worker_limit", "cpu_bridge_scope", "current_cpu_bridge_binding",
           "run_with_cpu_bridge_binding", "run_with_shared_cpu_bridge_binding", "exp", "log", "log1p", "log10", "sin", "cos",
           "tan", "arcsin", "arccos", "arctan", "arctan2", "power"]

#: The implementation name a receipt records for the library route.
IMPLEMENTATION: Final[str] = "rust-libm-0.2.16-v1"
#: The generation of the library entries this module was written against.
PORTABLE_MATH_VERSION: Final[int] = 1

_UNARY_CODES: Final[dict[str, int]] = {
    "exp": 0, "log": 1, "log1p": 2, "sin": 3, "cos": 4, "tan": 5,
    "asin": 6, "atan": 7, "log10": 8, "acos": 9,
}
_BINARY_CODES: Final[dict[str, int]] = {"pow": 0, "atan2": 1}
_ENTRIES: Final[tuple[str, ...]] = (
    "gpuwm_portable_unary_f64", "gpuwm_portable_unary_f32",
    "gpuwm_portable_binary_f64", "gpuwm_portable_binary_f32")

_lock = threading.Lock()
_worker_limit: ContextVar[int | None] = ContextVar(
    "gpuwm_portable_math_worker_limit", default=None)
_library = None
_resolved = False
_absent_reason: str | None = None


@dataclass(frozen=True)
class _CpuBridgeBinding:
    path: object
    library: object
    absent_reason: str | None
    publish_selection: bool = False
    worker_cap: int | None = None


_cpu_bridge_binding = ContextVar("portable_math_cpu_bridge_binding", default=None)


def _configure_candidate(candidate, path):
    missing = [name for name in _ENTRIES + ("gpuwm_portable_math_version",)
               if not hasattr(candidate, name)]
    if missing:
        return None, (f"the CPU preprocessing library at {path} predates the "
                      "portable math entries (" + ", ".join(missing) + ")")
    candidate.gpuwm_portable_math_version.argtypes = []
    candidate.gpuwm_portable_math_version.restype = ctypes.c_uint32
    version = int(candidate.gpuwm_portable_math_version())
    if version != PORTABLE_MATH_VERSION:
        return None, (f"the CPU preprocessing library at {path} carries "
                      f"portable math generation {version}, this package reads {PORTABLE_MATH_VERSION}")
    pointer, size, code = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32
    for name in ("gpuwm_portable_unary_f64", "gpuwm_portable_unary_f32"):
        entry = getattr(candidate, name)
        entry.argtypes = [code, pointer, pointer, size, size]
        entry.restype = ctypes.c_int32
    for name in ("gpuwm_portable_binary_f64", "gpuwm_portable_binary_f32"):
        entry = getattr(candidate, name)
        entry.argtypes = [code, pointer, size, pointer, size, pointer, size, size]
        entry.restype = ctypes.c_int32
    return candidate, None


@contextmanager
def cpu_bridge_scope(path, *, publish_selection=False, worker_cap=None):
    """Use one selected preparation library without changing the implicit resolver.

    The binding belongs to this call context. Concurrent preparations can choose
    different libraries, and a private worker can explicitly carry this binding
    without copying model, source or output contexts. None retains the ordinary
    implicit resolution and does not load a library.
    """
    if path is None:
        yield
        return
    if worker_cap is not None:
        worker_cap = _positive_workers(worker_cap)
    from gpuwm.ingest.cpu_backend import cpu_bridge_scope as native_bridge_scope, resolve_cpu_bridge
    resolved = resolve_cpu_bridge(path)
    library, reason = _configure_candidate(ctypes.CDLL(str(resolved)), resolved)
    parent = _cpu_bridge_binding.get()
    publish = bool(publish_selection or (parent is not None and parent.path == resolved and parent.publish_selection))
    if parent is not None and parent.worker_cap is not None:
        worker_cap = parent.worker_cap if worker_cap is None else min(worker_cap, parent.worker_cap)
    with native_bridge_scope(resolved, worker_cap=worker_cap):
        token = _cpu_bridge_binding.set(_CpuBridgeBinding(resolved, library, reason, publish, worker_cap))
        try:
            yield
        finally:
            _cpu_bridge_binding.reset(token)


def current_cpu_bridge_binding():
    return _cpu_bridge_binding.get()


def run_with_cpu_bridge_binding(binding, function, *args, **kwargs):
    """Carry only a selected math library into one private preparation worker."""
    from gpuwm.ingest.cpu_backend import cpu_bridge_scope as native_bridge_scope
    if binding is not None:
        binding = replace(binding, worker_cap=1)
    with native_bridge_scope(None if binding is None else binding.path,
                             worker_cap=None if binding is None else binding.worker_cap):
        token = _cpu_bridge_binding.set(binding)
        try:
            return function(*args, **kwargs)
        finally:
            _cpu_bridge_binding.reset(token)


def run_with_shared_cpu_bridge_binding(binding, function, *args, **kwargs):
    """Carry the caller's math library AND its worker cap into one background job.

    :func:`run_with_cpu_bridge_binding` pins a private worker to one native
    thread, because it is one of several running side by side.  A single
    job that runs beside its caller (the HRRR hydrometeor disposition
    receipt) is not one of many: pinned to one thread, its 50 per-level
    replays of the CPU vertical operator ran on one core for 120-170 s of a
    full-CONUS start while the start waited for it (test host, 2026-10-21).
    Native results do not depend on the worker count.
    """
    from gpuwm.ingest.cpu_backend import cpu_bridge_scope as native_bridge_scope
    with native_bridge_scope(None if binding is None else binding.path,
                             worker_cap=None if binding is None else binding.worker_cap):
        token = _cpu_bridge_binding.set(binding)
        try:
            return function(*args, **kwargs)
        finally:
            _cpu_bridge_binding.reset(token)


def _load():
    """The configured library, or None with the reason kept for the refusal."""
    global _library, _resolved, _absent_reason
    binding = _cpu_bridge_binding.get()
    if binding is not None:
        return binding.library
    if _resolved:
        return _library
    with _lock:
        if _resolved:
            return _library
        library = None
        from gpuwm.ingest.cpu_backend import CPU_BRIDGE_ENV, resolve_cpu_bridge

        try:
            path = resolve_cpu_bridge()
            candidate = ctypes.CDLL(str(path))
        except OSError as error:
            # An explicit GPUWM_CPU_PREPROCESS_BRIDGE that names a missing
            # or unloadable file is the user's configuration and fails
            # loudly, as every other consumer of that variable does.
            if os.environ.get(CPU_BRIDGE_ENV):
                raise
            _absent_reason = (
                "the CPU preprocessing library is not available ("
                + str(error).splitlines()[0] + ")")
        else:
            library, _absent_reason = _configure_candidate(candidate, path)
        _library = library
        _resolved = True
        return _library


def _need():
    """The configured library; without one the run stops here and says which part is missing."""
    library = _load()
    if library is None:
        binding = _cpu_bridge_binding.get()
        reason = _absent_reason if binding is None else binding.absent_reason
        from gpuwm import native_package

        raise RuntimeError(f"{reason}; the host preparation computes with it.  Build tools/grib1_bridge or run "
                           f"`{native_package.stage_command('gpuwm_preprocess_cpu')}`")
    return library


def implementation() -> str:
    """The implementation the functions here run on in this process."""
    _need()
    return IMPLEMENTATION


def _positive_workers(workers) -> int:
    if isinstance(workers, (bool, np.bool_)) or not isinstance(
            workers, (int, np.integer)):
        raise TypeError("workers must be an integer")
    value = int(workers)
    if value < 1:
        raise ValueError("workers must be positive")
    return value


@contextmanager
def worker_limit(workers: int):
    """Run the calls inside on ``workers`` threads when they name none.

    A preparation that was given a thread count (``--preprocess-workers``,
    its column workers) sets it here around the steps it runs on its own
    thread, so the library does not go above the count the user chose.
    The count never changes an element, only the wall time.
    """
    token = _worker_limit.set(_positive_workers(workers))
    try:
        yield
    finally:
        _worker_limit.reset(token)


#: Elements one automatically chosen worker is given at least.  Fanning a
#: small array out over every core costs more than the arithmetic: measured
#: on a 122-core box, a 24,336-element powf took 7.6 ms on the automatic
#: count and 1.3 ms on 1 to 4 workers (82,944 elements: 6.6 ms against
#: 1.7 ms), and the forecast's host math (RUC's 2-m Exner powers) asks for
#: arrays this size every step.  Applies only when nobody named a count; a
#: thread count never changes an element (see worker_limit).
AUTOMATIC_ELEMENTS_PER_WORKER = 16384


def _workers(workers: int | None, size: int | None = None) -> int:
    if workers is not None:
        value = _positive_workers(workers)
    else:
        limit = _worker_limit.get()
        if limit is not None:
            value = limit
        # A private worker belongs to a caller that already split the work.
        elif threading.current_thread() is not threading.main_thread():
            value = 1
        else:
            from gpuwm.ingest.cpu_backend import automatic_workers
            value = automatic_workers()
            if size is not None:
                value = max(1, min(value, int(size) // AUTOMATIC_ELEMENTS_PER_WORKER))
    binding = _cpu_bridge_binding.get()
    return value if binding is None or binding.worker_cap is None else min(value, binding.worker_cap)


def _is_single(*operands) -> bool:
    arrays = [value for value in operands
              if isinstance(value, (np.ndarray, np.generic))]
    if not arrays:
        return False
    return np.result_type(*operands) == np.float32


def _finish(result: np.ndarray):
    return result[()] if result.ndim == 0 else result


def _unary(name: str, values, out, workers):
    single = _is_single(values)
    dtype = np.float32 if single else np.float64
    # order="C" keeps a 0-d operand 0-d (ascontiguousarray would not).
    array = np.asarray(values, dtype=dtype, order="C")
    if out is None:
        result = np.empty(array.shape, dtype=dtype)
    else:
        result = out
        if (not isinstance(result, np.ndarray) or result.dtype != dtype
                or result.shape != array.shape
                or not result.flags.c_contiguous):
            raise ValueError(
                f"out must be a C-contiguous {np.dtype(dtype).name} array of "
                f"shape {array.shape}")
    library = _need()
    entry = (library.gpuwm_portable_unary_f32 if single
             else library.gpuwm_portable_unary_f64)
    code = entry(_UNARY_CODES[name], array.ctypes.data, result.ctypes.data,
                 array.size, _workers(workers, array.size))
    if code != 0:
        raise RuntimeError(
            f"portable {name} failed in the CPU preprocessing library "
            f"(code {code})")
    return _finish(result)


def _binary(name: str, left, right, out, workers):
    single = _is_single(left, right)
    dtype = np.float32 if single else np.float64
    a = np.asarray(left, dtype=dtype)
    b = np.asarray(right, dtype=dtype)
    shape = np.broadcast_shapes(a.shape, b.shape)
    if out is None:
        result = np.empty(shape, dtype=dtype)
    else:
        result = out
        if (not isinstance(result, np.ndarray) or result.dtype != dtype
                or result.shape != shape or not result.flags.c_contiguous):
            raise ValueError(
                f"out must be a C-contiguous {np.dtype(dtype).name} array of "
                f"shape {shape}")
    library = _need()
    # A one-element operand travels once and is broadcast in the library;
    # any other broadcast is materialized here.
    operands = []
    for operand in (a, b):
        if operand.size == 1 and result.size != 1:
            operands.append(np.ascontiguousarray(operand.reshape(1)))
        else:
            operands.append(np.ascontiguousarray(
                np.broadcast_to(operand, shape)))
    entry = (library.gpuwm_portable_binary_f32 if single
             else library.gpuwm_portable_binary_f64)
    code = entry(_BINARY_CODES[name], operands[0].ctypes.data,
                 operands[0].size, operands[1].ctypes.data, operands[1].size,
                 result.ctypes.data, result.size, _workers(workers, result.size))
    if code != 0:
        raise RuntimeError(
            f"portable {name} failed in the CPU preprocessing library "
            f"(code {code})")
    return _finish(result)


def exp(values, *, out=None, workers=None):
    return _unary("exp", values, out, workers)


def log(values, *, out=None, workers=None):
    return _unary("log", values, out, workers)


def log1p(values, *, out=None, workers=None):
    return _unary("log1p", values, out, workers)


def log10(values, *, out=None, workers=None):
    return _unary("log10", values, out, workers)


def sin(values, *, out=None, workers=None):
    return _unary("sin", values, out, workers)


def cos(values, *, out=None, workers=None):
    return _unary("cos", values, out, workers)


def tan(values, *, out=None, workers=None):
    return _unary("tan", values, out, workers)


def arcsin(values, *, out=None, workers=None):
    return _unary("asin", values, out, workers)


def arccos(values, *, out=None, workers=None):
    return _unary("acos", values, out, workers)


def arctan(values, *, out=None, workers=None):
    return _unary("atan", values, out, workers)


def arctan2(y, x, *, out=None, workers=None):
    """``atan2(y, x)`` over the broadcast operands."""
    return _binary("atan2", y, x, out, workers)


def power(base, exponent, *, out=None, workers=None):
    """``base ** exponent`` through ``pow`` (``powf`` for float32).

    NumPy's own ``**`` takes square or square root for a scalar exponent of
    2 or 0.5; callers that write those keep ``**`` (both are exact).
    """
    return _binary("pow", base, exponent, out, workers)

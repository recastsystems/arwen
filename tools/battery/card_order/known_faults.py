"""Launches with known answers, recorded (hook.py): check.py runs them first, so a recorder that sees nothing is found.

Each function makes one array; the reader names the function that made it.
"""
from __future__ import annotations

import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cupy as cp  # noqa: E402
import hook  # noqa: E402
import numpy as np  # noqa: E402

READ = cp.RawKernel("""extern "C" __global__ void read_words(const float* a, float* o) {
    o[threadIdx.x] = a[threadIdx.x]; }""", "read_words")
BY_TABLE = cp.RawKernel("""extern "C" __global__ void read_by_table(const unsigned long long* t, float* o) {
    o[threadIdx.x] = ((const float*)t[0])[threadIdx.x]; }""", "read_by_table")
SPIN = cp.RawKernel("""extern "C" __global__ void spin(long long n, double* o) {
    double x = o[0]; for (long long i = 0; i < n; ++i) x = x * 0.999999999 + 1e-9; o[0] = x; }""", "spin")
WORDS = np.arange(64, dtype=np.float32)
FIRST, SECOND = (cp.cuda.Stream(non_blocking=True) for _ in range(2))
OUT, PLACE = cp.zeros(64, cp.float32), cp.ones(1)
#: What the reader must say: the kinds of finding of the array each function made.
EXPECTED = {
    "unordered_upload": "A", "unordered_table": "A", "copied_on_the_default_stream": "A",
    "constant memory unordered_bank": "A", "filled_in_a_graph": "AB",
    "ordered_upload": "", "ordered_table": "", "stopped_after_the_fill": "", "constant memory ordered_bank": "",
}
#: What the cases made is kept as a module of the package keeps its stores, and the reader must give them these orders.
KEPT = sys.modules["gpuwm_known_faults"] = types.ModuleType("gpuwm_known_faults")
EXPECTED_ORDERS = {"ordered_upload": "event", "stopped_after_the_fill": "stop after the fill",
                   "stopped_for_another_reason": "other host stop", "unordered_upload": "none"}


def _busy():
    with FIRST:
        SPIN((1,), (1,), (np.int64(10_000_000), PLACE))


def _read(array, kernel=READ):
    with SECOND:
        kernel((1,), (64,), (array, OUT))


def _upload(words=WORDS):
    _busy()
    with FIRST:
        return cp.asarray(words)


def unordered_upload():
    array = _upload()
    _read(array)
    return array


def ordered_upload():
    array = _upload()
    SECOND.wait_event(FIRST.record())
    _read(array)
    return array


def stopped_after_the_fill():
    array = _upload()
    FIRST.synchronize()
    _read(array)
    return array


def stopped_for_another_reason():
    array = _upload()
    with FIRST:
        READ((1,), (64,), (OUT, PLACE.astype(cp.float32).repeat(64)))
        FIRST.synchronize()
    _read(array)
    return array


def _settled():
    array = _upload()
    FIRST.synchronize()
    return array


def unordered_table():
    array = _settled()
    table = _upload(np.array([array.data.ptr], np.uint64))
    _read(table, BY_TABLE)
    return array, table


def ordered_table():
    array = _settled()
    table = _upload(np.array([array.data.ptr], np.uint64))
    SECOND.wait_event(FIRST.record())
    _read(table, BY_TABLE)
    return array, table


def copied_on_the_default_stream():
    """A copy from card to card without a stream runs on the default one, which waits for no stream like ours."""
    _busy()
    with FIRST:
        array = cp.asarray(WORDS)
    cp.cuda.runtime.memcpy(OUT.data.ptr, array.data.ptr, array.nbytes, cp.cuda.runtime.memcpyDeviceToDevice)
    return array


def filled_in_a_graph():
    with FIRST:
        FIRST.begin_capture()
        array = cp.zeros(64, cp.float32)
        READ((1,), (64,), (array, OUT))
        graph = FIRST.end_capture()
    SECOND.wait_event(FIRST.record())
    _read(array)
    graph.launch(FIRST)
    return array, graph


def _bank(name, wait):
    module = cp.RawModule(code=f"""__constant__ float {name}[64];
        extern "C" __global__ void read_{name}(float* o) {{ o[threadIdx.x] = {name}[threadIdx.x]; }}""")
    _busy()
    with FIRST:
        cp.ndarray((64,), cp.float32, memptr=module.get_global(name))[...] = cp.asarray(WORDS)
    if wait:
        SECOND.wait_event(FIRST.record())
    with SECOND:
        module.get_function(f"read_{name}")((1,), (64,), (OUT,))
    return module


def constant_memory():
    return _bank("unordered_bank", False), _bank("ordered_bank", True)


def main():
    _busy()                                        # compiled and loaded once, before the cases
    READ((1,), (64,), (OUT, cp.zeros(64, cp.float32)))
    cp.cuda.Device().synchronize()
    hook.next_step()
    for case in (unordered_upload, ordered_upload, stopped_after_the_fill, stopped_for_another_reason, unordered_table,
                 ordered_table, copied_on_the_default_stream, filled_in_a_graph, constant_memory):
        hook.RECORD.call += 1
        hook.RECORD.place()
        setattr(KEPT, case.__name__, case())
        cp.cuda.Device().synchronize()
    hook.finish()
    os._exit(0)


if __name__ == "__main__":
    main()

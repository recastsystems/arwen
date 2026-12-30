"""Hide the private, finalized static archive write under the initial REAL build."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from pathlib import Path
import os
import tempfile

import numpy as np


_active = ContextVar("direct_static_archive", default=None)


@contextmanager
def archive_scope():
    """Own only this invocation's scratch and worker, including on early failures."""
    with ExitStack() as stack:
        token = _active.set(stack)
        try:
            yield
        finally:
            _active.reset(token)


def start_archive(output_root, fields, grid, cfg, backend):
    """Start after the first terrain blend, when the direct route only reads these arrays."""
    from gpuwm.core import portable_math
    from gpuwm.native_wrf_contract import (
        _write_native_static_arrays, write_native_geometry_receipt)

    stack = _active.get()
    if (stack is None or int(getattr(backend, "host_step_workers", None) or 1) < 2
            or not all(isinstance(value, np.ndarray) and value.dtype == np.float64
                       and value.flags.c_contiguous and value.flags.aligned
                       for value in fields.values())):
        return None
    # No second static volume. The cache and its receipt stay on the
    # staging filesystem, invisible to readers until the usual head rename.
    parent = Path(output_root).parent
    parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=parent, prefix=".s-")))
    cache = tmp / "native-static.npz"
    geometry = tmp / "geometry-receipt.json"
    frozen = dict(fields)

    def write():
        _write_native_static_arrays(cache, frozen, workers=1)
        return write_native_geometry_receipt(geometry, grid, cfg, cache)

    # LIFO shutdown waits for the writer before removing its directory,
    # even on a REAL error before the normal join.
    pool = stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="static-npz"))
    result = pool.submit(portable_math.run_with_cpu_bridge_binding,
                         portable_math.current_cpu_bridge_binding(), write)
    return result, cache, geometry


def place_archive(pending, cache, geometry):
    """Propagate a writer error before placing either file in the staging tree."""
    result, written_cache, written_geometry = pending
    receipt = result.result()
    os.replace(written_cache, cache)
    os.replace(written_geometry, geometry)
    return receipt

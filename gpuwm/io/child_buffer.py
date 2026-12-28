"""An optional exact-size host slab owned by a single child output queue."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import mmap

import numpy as np


class HostBuffer:
    def __init__(self, size):
        self.size = size
        # A private mapping owns every page that we register, including
        # the last partial page. No other allocation can share it.
        pages = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE)
        self.data = np.frombuffer(pages, dtype=np.uint8)
        self.pinned = False
        # Page faults dominate cold pinning. Touch non-overlapping ranges
        # before registration, without occupying the stepping thread.
        with ThreadPoolExecutor(3, thread_name_prefix="child-pages") as workers:
            list(workers.map(lambda a: a.fill(0), np.array_split(
                self.data[::mmap.PAGESIZE], 3)))

    @classmethod
    def ordinary(cls, size):
        try:
            return cls(size)
        except (MemoryError, OSError, RuntimeError) as exc:
            from gpuwm.io.child_history import _resource_refusal
            if not _resource_refusal(exc):
                raise
            return None

    @classmethod
    def allocate(cls, size, device):
        import cupy as cp

        buffer = cls.ordinary(size)
        if buffer is None:
            return None
        buffer.device = device
        with cp.cuda.Device(device):
            try:
                cp.cuda.runtime.hostRegister(buffer.data.ctypes.data, size, 0)
            except Exception as error:
                from gpuwm.io.checkpoint_staging import allocation_refused, warn_fallback
                if not allocation_refused(error, cp) and not (
                        isinstance(error, cp.cuda.runtime.CUDARuntimeError)
                        and error.status == 801):
                    raise
                warn_fallback("Could not lock the child output buffer. "
                              "Blocking host copies may pause stepping.")
            else:
                buffer.pinned = True
        return buffer

    def close(self):
        if self.pinned:
            import cupy as cp
            with cp.cuda.Device(self.device):
                cp.cuda.runtime.hostUnregister(self.data.ctypes.data)
            self.pinned = False

    def __del__(self):
        # On exceptional exits an in-flight checkpoint still owns the
        # reservation and drops it only after its DMA fence.
        if getattr(self, "pinned", False):
            self.close()

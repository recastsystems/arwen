"""Overlap the two independent inputs of an initial direct forecast."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
import time


def geography_and_decode(geography, decode, *, workers, cells, source_bytes=0,
                         independent=True):
    """One geography build and one source read, joined before interpolation.

    GFS limits its own decode to half the host headroom. Allow the other
    half for static layers, temporary donor fields and the ERA5 unpack.
    The estimate is a scheduling guard only. Unknown or tight headroom
    keeps the original order. Always wait for the reader before releasing
    its staging directory, also on a geography refusal.
    """
    from gpuwm.ingest.preparation_workers import host_available_bytes

    def timed(read_alongside):
        start = time.perf_counter()
        result = decode(read_alongside)
        return result, time.perf_counter() - start

    parallel = independent and workers >= 2
    if parallel:
        room = host_available_bytes()
        # Up to 512 temporary f64 planes per target, plus file expansion
        # for a local pressure-level input. The GFS bridge is separately
        # windowed. Keep a margin for the engine and transient I/O.
        staging = (512 << 20) + 4096 * cells + 16 * source_bytes
        parallel = room is not None and staging <= room // 2
    if not parallel:
        static = geography()
        data, seconds = timed(False)
    else:
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="forcing-decode") as pool:
            reader = pool.submit(copy_context().run, timed, True)
            static = geography()
            data, seconds = reader.result()
    return static, data, seconds

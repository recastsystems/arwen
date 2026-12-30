"""Byte shuffle and independent zlib streams for native history chunks."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import prod
from operator import index
from pathlib import Path
from struct import Struct
import threading

import numpy as np


CHUNK_TARGET_BYTES = 4 << 20


def chunk_extents(inner, elem):
    """Match chunk_extents and bound_leading_axes in netcdf4_stream.rs."""
    shape = [max(1, int(d)) for d in inner]
    leading = len(shape)
    if leading >= 2:
        leading -= 2
        size = prod(shape[:leading]) * elem
        y, x = shape[-2:]
        tile = 1024
        while tile > 32 and size * min(y, tile) * min(x, tile) > CHUNK_TARGET_BYTES:
            tile //= 2
        shape[-2:] = min(y, tile), min(x, tile)
    for axis in range(leading):
        size = prod(shape) * elem
        if size <= CHUNK_TARGET_BYTES:
            break
        shape[axis] = max(1, CHUNK_TARGET_BYTES // (size // shape[axis]))
    return tuple(shape)


#: Device work memory of one batch of chunks, given back before the call returns.
SCRATCH_BYTES = 256 << 20
BLOCK_BYTES = 32 << 10
#: A packed frame's memory grows by this. No two frames pack to the same
#: size, and a pool keeps every block that the next frame does not fit.
PACKED_STEP = 128 << 20
_BLOCK_SCRATCH = 6144
_CHUNK = Struct("<3Q10I")  # Chunk in history_deflate.cu
_UNITS = {}
_LOCK = threading.Lock()


class Unavailable(RuntimeError):
    """The kernel cannot be built or loaded here. The words say why; the processor compresses the frames."""


@dataclass
class CompressedFrame:
    """Chunk entries give (origin, buffer index, byte offset, byte size).

    raw_bytes includes edge padding, as in the native writer.
    """

    data: object
    chunks: list[list[tuple[tuple[int, ...], int, int, int]]]
    raw_bytes: int
    stored_bytes: int


def _unit(cp, device):
    module = _UNITS.get(device)
    if module is None:
        with _LOCK:
            module = _UNITS.get(device)
            if module is None:
                path = Path(__file__).parents[1] / "core" / "kernels" / "history_deflate.cu"
                source = path.read_text(encoding="utf-8")
                options = ("-std=c++17", f"-DRAW_BLOCK={BLOCK_BYTES}")
                try:
                    module = cp.RawModule(code=source, options=options, backend="nvrtc")
                    module.compile()
                except cp.cuda.memory.OutOfMemoryError:
                    raise
                except Exception as exc:
                    # No image for this card and no compiler (a container without NVRTC): the forecast goes on.
                    said = (str(exc).strip() or type(exc).__name__).splitlines()[0]
                    raise Unavailable(f"its kernel could not be built here ({said})") from exc
                from gpuwm.certify.kernel_manifest import record_module
                record_module("gpuwm.io.history_deflate:frame", source=source, options=options, module=module)
                _UNITS[device] = module
    return tuple(module.get_function(name) for name in
                 ("history_count", "history_codes", "history_offsets", "history_write"))


def warm():
    """Ask for the kernel that a frame needs once the writer is behind, so its image is held before then.

    No small case of its own compiles it otherwise: a run asks for it at the first frame that has waited."""
    import cupy as cp
    try:
        _unit(cp, cp.cuda.runtime.getDevice())
    except Unavailable:
        pass


def _table(cp, nbytes):
    """Host memory for the chunk list: page-locked, or ordinary where the system locks none (a container's limit).

    The copies are right either way: from ordinary memory the runtime stages them itself."""
    from gpuwm.core.optional_pinned import try_pinned
    owner = try_pinned(cp, nbytes, "Could not lock the chunk list of a history frame. Ordinary memory is used.")
    return np.empty(nbytes, np.uint8) if owner is None else np.ndarray(nbytes, np.uint8, buffer=owner)


def _reciprocal(d):
    return min((1 << 32) // d, 0xffffffff)


def _batches(cp, arrays, device, budget):
    # One descriptor per chunk, one uint32 per boundary.
    rows = []
    used = 4
    blocks = 0
    for field, a in enumerate(arrays):
        if not isinstance(a, cp.ndarray) or a.dtype not in (np.float32, np.int32):
            raise TypeError("expected float32 or int32 device arrays")
        if a.device.id != device or a.ndim not in (2, 3) or not a.flags.c_contiguous:
            raise ValueError("expected contiguous planes or volumes on the current device")
        if not a.size:
            continue
        shape = a.shape
        extent = chunk_extents(shape, 4)
        elems = prod(extent)
        count = (4 * elems + BLOCK_BYTES - 1) // BLOCK_BYTES
        cost = _CHUNK.size + 4 + count * _BLOCK_SCRATCH
        if cost + 4 > budget:
            raise ValueError(f"scratch_bytes must fit one chunk ({cost + 4} bytes)")
        y, x = shape[-2:]
        h, w = extent[-2:]
        pitch = x * y
        for origin in product(*(range(0, d, c) for d, c in zip(shape, extent))):
            if used + cost > budget:
                yield rows, blocks, used
                rows, blocks, used = [], 0, 4
            k, j, i = (0,) * (3 - len(shape)) + origin
            ptr = a.data.ptr + 4 * (k * pitch + j * x + i)
            depth = min(extent[0], shape[0] - k) if a.ndim == 3 else 1
            desc = (ptr, x, pitch, w, h, _reciprocal(w), _reciprocal(h),
                    min(w, x - i), min(h, y - j), depth, elems, blocks, count)
            rows.append((field, origin, elems * 4, desc))
            used += cost
            blocks += count
    if rows:
        yield rows, blocks, used


def deflate_frame(arrays, *, stream=None, scratch_bytes=SCRATCH_BYTES, allocate=None,
                  work_memory=None):
    """Compress a list of device fields on the given or current stream.

    Only the chunk boundaries come back to the host. The returned device
    buffers are ready in stream order. Each batch holds whole chunks.
    ``allocate(size)`` gives the bytes of one batch; its None ends the call with None.
    ``work_memory(size)`` gives the work memory. The call then returns only when the
    card is done with it, so that its owner may hand it back at once.
    """
    import cupy as cp

    arrays = list(arrays)
    device = cp.cuda.runtime.getDevice()
    stream = cp.cuda.get_current_stream() if stream is None else stream
    if getattr(stream, "device_id", -1) not in (-1, device):
        raise ValueError("stream must belong to the current device")
    batches = list(_batches(cp, arrays, device, min(index(scratch_bytes), SCRATCH_BYTES)))
    chunks = [[] for _ in arrays]
    buffers = []
    raw = stored = 0
    with stream:
        if not batches:
            return CompressedFrame(cp.empty(0, dtype=cp.uint8), chunks, 0, 0)
        count, codes, offsets, write = _unit(cp, device)
        size = max(b[2] for b in batches)
        work = cp.empty(size, dtype=cp.uint8) if work_memory is None else work_memory(size)
        if work is None:
            return None
        capacity = max(len(b[0]) for b in batches)
        host = _table(cp, capacity * (_CHUNK.size + 4) + 4)
        ends = np.ndarray(capacity + 1, dtype=np.uint32, buffer=host,
                          offset=capacity * _CHUNK.size)
        rt = cp.cuda.runtime
        for batch, (rows, blocks, used) in enumerate(batches):
            n = len(rows)
            for r, (_, _, raw_size, desc) in enumerate(rows):
                _CHUNK.pack_into(host, r * _CHUNK.size, *desc)
                raw += raw_size
            start = n * _CHUNK.size
            plans = work[start:start + blocks * _BLOCK_SCRATCH]
            bounds = work[start + plans.size:used]
            rt.memcpyAsync(work.data.ptr, host.ctypes.data, start,
                           rt.memcpyHostToDevice, stream.ptr)
            args = (work, np.uint32(n), plans, np.uint32(blocks))
            count((blocks,), (512,), args)
            codes((blocks,), (32,), args)
            offsets((1,), (512,), args + (bounds,))
            rt.memcpyAsync(ends.ctypes.data, bounds.data.ptr, bounds.size,
                           rt.memcpyDeviceToHost, stream.ptr)
            stream.synchronize()
            size = int(ends[n])
            data = cp.empty(size, dtype=cp.uint8) if allocate is None else allocate(size)
            if data is None:
                return None
            write((blocks,), (512,), args + (bounds, data))
            buffers.append(data)
            stored += size
            for r, (field, origin, _, _) in enumerate(rows):
                lo, hi = int(ends[r]), int(ends[r + 1])
                chunks[field].append((origin, batch, lo, hi - lo))
        if work_memory is not None:
            stream.synchronize()
    return CompressedFrame(buffers[0] if len(buffers) == 1 else buffers, chunks, raw, stored)

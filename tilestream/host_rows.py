"""Host-only row pitches for fast regional window transfers.

Logical arrays have the same dtype and shape as the domain. Only views made
here may write past logical x, and only into the rest of their own row.
"""
from contextvars import ContextVar
from functools import wraps

import numpy as np

LINE = 64
#: Whole rows end on this many bytes: rows of 4,800 bytes laid end to end go up at 24 GB/s, 4,864 apart at 51 (RTX 5070 Ti,
#: PCIe 5); 1,920 and 6,400, multiples of 128, go at 50 as they are.
PITCH = 128
STAGING = 16 << 20
_workspace = ContextVar("tile_scatter_workspace", default=None)


def enabled(cfg):
    from gpuwm.core import regional_speed
    from gpuwm.wrf_exact import ENABLED
    return (not ENABLED and regional_speed.fast_defaults_active()
            and not regional_speed._adjoint_attached()
            and getattr(cfg, "specified", False)
            and not getattr(cfg, "periodic_x", False)
            and not getattr(cfg, "periodic_y", False))


def backing_shape(shape, dtype, ny, nx):
    shape = tuple(shape)
    item = np.dtype(dtype).itemsize
    if (item not in (4, 8) or len(shape) < 2 or shape[-2] not in (ny, ny + 1)
            or shape[-1] not in (nx, nx + 1)):
        return shape
    entries = PITCH // item
    return (*shape[:-1], -(-shape[-1] // entries) * entries)


class _Owner:
    """Retain the allocation and describe precisely which view owns row ends."""
    __slots__ = ("base", "__array_interface__")

    def __init__(self, backing, width):
        self.base = backing
        self.__array_interface__ = backing[..., :width].__array_interface__


def logical(backing, shape):
    shape = tuple(shape)
    if backing.shape == shape:
        return backing
    if (not backing.flags.c_contiguous or backing.shape[:-1] != shape[:-1]
            or not 0 < shape[-1] < backing.shape[-1]):
        raise ValueError("inconsistent host row backing")
    from tilestream.gather import pageable_fallback
    if backing.ctypes.data % LINE or pageable_fallback(backing):
        # A grouped or unlocked block can lack the desired base alignment.
        return backing.reshape(-1)[:int(np.prod(shape))].reshape(shape)
    return np.asarray(_Owner(backing, shape[-1]))


def pitched(a):
    """Arbitrary NumPy slices never grant permission to overwrite padding."""
    if not isinstance(a, np.ndarray) or not isinstance(a.base, _Owner):
        return False
    desc = a.base.__array_interface__
    return (a.shape == desc["shape"] and a.strides == desc["strides"]
            and a.ctypes.data == desc["data"][0] and a.dtype.str == desc["typestr"])


def storage_bytes(array):
    """Physical bytes of this field, excluding other fields in a grouped pin."""
    return int(array.base.base.nbytes if pitched(array) else array.nbytes)


def allocator(cfg, allocate):
    if not enabled(cfg):
        return allocate

    def make(shape, dtype):
        physical = backing_shape(shape, dtype, cfg.ny, cfg.nx)
        return logical(allocate(physical, dtype), shape)
    return make


def download(src, dst, stream):
    """Fill an initialization store. Honor the blocking pageable fallback."""
    import cupy as cp
    from tilestream.gather import pageable_fallback
    blocking = pageable_fallback(dst)
    if dst.flags.c_contiguous:
        src.get(out=dst, stream=stream, blocking=blocking)
    elif (pitched(dst) and not blocking and src.flags.c_contiguous
          and dst.shape == src.shape and dst.dtype == src.dtype):
        row = dst.shape[-1] * dst.itemsize
        rt = cp.cuda.runtime
        rt.memcpy2DAsync(dst.ctypes.data, dst.strides[-2], src.data.ptr, row,
                         row, dst.nbytes // row, rt.memcpyDeviceToHost, stream.ptr)
    else:
        dst[...] = src.get(stream=stream)


def with_workspace(sweep, limit):
    """One private, ordered staging buffer per copy-out stream of this run."""
    slots = {}

    @wraps(sweep)
    def run(*args, **kwargs):
        token = _workspace.set((slots, limit))
        try:
            return sweep(*args, **kwargs)
        finally:
            _workspace.reset(token)
    return run


def scratch(stream):
    scope = _workspace.get()
    if scope is None:
        return None
    slots, limit = scope
    import cupy as cp
    key = (cp.cuda.runtime.getDevice(), stream.ptr)
    if key not in slots:
        if len(slots) >= limit:
            return None
        try:
            with stream:
                slots[key] = cp.zeros(STAGING, dtype=cp.uint8)
        except cp.cuda.memory.OutOfMemoryError:
            # Retain the original, exact-width DMA under device pressure.
            slots[key] = None
    return slots[key]


def padded_batches(ops, stage, allowed):
    """Return ordered batches of bounded device staging and host write-back.

    A clamped east window has no source halo after the last x column.
    Stage only those fields before rounding the destination extent. Never
    read through a source pitch, even on the last row of the last level.
    The caller proves each allowed op ends on the logical east edge of
    an allocation that owns all bytes through its physical row pitch.
    """
    if len(ops) != len(allowed):
        raise ValueError("one padding permission is required per batch operation")
    pending, writes = [], []
    used = 0
    batches = []

    def flush():
        nonlocal used
        if writes:
            batches.append((np.array(pending, dtype=ops.dtype),
                            np.array(writes, dtype=ops.dtype)))
            pending.clear()
            writes.clear()
            used = 0

    for op, permit in zip(ops, allowed):
        w = int(op["width"])
        padded = -(-w // LINE) * LINE
        if (not permit or not stage or stage % LINE or w == padded
                or int(op["dst_ptr"]) % LINE or int(op["dst_row_len"]) % LINE
                or padded > int(op["dst_row_len"]) or w > int(op["src_row_len"])
                or not int(op["height"]) or not int(op["depth"])):
            writes.append(op)
            continue
        layer = int(op["height"]) * padded
        limit = STAGING // layer
        if not limit:
            writes.append(op)
            continue
        for offset in range(0, int(op["depth"]), limit):
            count = min(limit, int(op["depth"]) - offset)
            if used + layer * count > STAGING:
                flush()
            pack = op.copy()
            dma = op.copy()
            for row, side in ((pack, "src"), (dma, "dst")):
                pitch = int(row[side + "_row_len"]) * int(row[side + "_layer_h"])
                row[side + "_ptr"] = int(row[side + "_ptr"]) + offset * pitch
                row["depth"] = count
            pack["dst_ptr"] = dma["src_ptr"] = stage + used
            pack["dst_row_len"] = dma["src_row_len"] = padded
            pack["dst_layer_h"] = dma["src_layer_h"] = op["height"]
            dma["width"] = padded
            pending.append(pack)
            writes.append(dma)
            used += layer * count
    flush()
    return tuple(batches)

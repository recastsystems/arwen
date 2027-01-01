"""Exact zero maps for the pinned store of one card.

The host layout never changes. Each aligned group of eight fp32 words has a
bit on the card. A clear bit certifies *every bit* of all eight words is zero.
A set bit means read this sector from the host. Start with all bits set,
and set them again after a host writer. Scatter writes only words that are
nonzero now or might have been nonzero before. In particular the last drop
of rain leaving a column clears the host word as well as its bit.

Use the same streams and reader fences as resident fields. The old-time
ring still saves and patches the entire field, including the specified edge.
A group split between owners stays dense, so two scatters never modify the
same bit. Neither a reduction to the CPU nor a count-dependent launch is
needed. There is no assumption that a species is actually absent.
"""
from __future__ import annotations

import numpy as np

from tilestream import gather

CANDIDATES = frozenset("state/" + key for key in (
    "qc", "qr", "qi", "qs", "qg", "qh", "qndrop", "qnr", "qni", "qns",
    "qng", "qnh", "qnn", "qvolg", "qvolh", "h_diabatic",
)) | {"fields/qc_bl", "fields/qi_bl", "fields/cldfra_bl"}


def mask_bytes(shape):
    nz, ny, nx = shape
    return 4 * nz * ny * ((nx + 255) // 256)


def mapped(array):
    """Address of a pinned, sector-aligned stack, or zero for the normal copy path."""
    import cupy as cp
    if (not isinstance(array, np.ndarray) or array.ndim != 3 or array.dtype != np.float32
            or not array.flags.writeable or gather.pageable_fallback(array)
            or array.ctypes.data % 32 or array.strides[1] % 32):
        return 0
    gather._row_pitch(array)
    try:
        attrs = cp.cuda.runtime.pointerGetAttributes(array.ctypes.data)
    except cp.cuda.runtime.CUDARuntimeError:
        return 0
    return int(getattr(attrs, "devicePointer", None) or 0)


_COPY = r"""
struct Column {
    unsigned *host, *tile;
    unsigned *mask;
    unsigned long long *traffic;
    unsigned long long pitch;
};
struct Table { Column col[32]; };

extern "C" __global__ void sparse_words(
        Table table, int write, int nx, int ny, int cnx, int cny,
        int ci, int cj, int x0, int y0, int w, int h, int nz, int groups) {
    Column a = table.col[blockIdx.y];
    // Each warp visits four 32-byte host sectors in the same row.
    int line = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int j = line / groups;
    if (j >= nz * h) return;
    int lane = threadIdx.x & 31;
    int x = (x0 & ~31) + (line % groups) * 32 + lane;
    int z = j / h;
    int y = y0 + j % h;
    int valid = x >= x0 && x < x0 + w;
    unsigned long long row = (unsigned long long)z * ny + y;
    unsigned long long index = row * ((nx + 255) / 256) + x / 256;
    // Each warp owns four bits of the same word. Adjacent windows may
    // visit other bits concurrently. One atomic read per warp suffices.
    unsigned mask = lane == 0 ? atomicOr(a.mask + index, 0u) : 0;
    mask = __shfl_sync(0xffffffff, mask, 0);
    unsigned bit = 1u << ((x / 8) & 31);
    unsigned long long t = ((unsigned long long)z * cny + y - cj) * cnx + x - ci;
    unsigned long long p = row * a.pitch + x;
    unsigned word = 0;
    if (write && valid) word = a.tile[t];
    bool move = valid && ((mask & bit) || word);
    if (write) {
        if (move) a.host[p] = word;
        unsigned bits = __ballot_sync(0xffffffff, word != 0);
        unsigned sector = lane & ~7u;
        bool full = valid && (x & 7) == 0 && x + 7 < x0 + w;
        bool active = (bits >> sector) & 255u;
        // Only the owner of a complete sector can toggle its bit. The
        // four leaders vote, and one lane changes those bits together.
        unsigned delta = __ballot_sync(0xffffffff, full && (active != bool(mask & bit)));
        if (!lane && delta) {
            unsigned flips = (delta & 1u) | ((delta >> 7) & 2u)
                           | ((delta >> 14) & 4u) | ((delta >> 21) & 8u);
            atomicXor(a.mask + index, flips << ((x / 8) & 31));
        }
    } else if (valid) {
        a.tile[t] = move ? a.host[p] : 0u;
    }
    if (a.traffic) {
        unsigned sectors = __ballot_sync(0xffffffff, move);
        if (!lane && sectors)
            atomicAdd(a.traffic, 32ull * ((!!(sectors & 255)) + (!!(sectors & 65280))
                   + (!!(sectors & 16711680)) + (!!(sectors & 4278190080u))));
    }
}
"""


class SparseStore:
    def __init__(self, home, names, nz, ny, nx):
        import cupy as cp
        self.nz, self.ny, self.nx = nz, ny, nx
        if len(names) > 32:
            raise ValueError("at most 32 zero maps per launch")
        self.host = {}
        for name in names:
            a = home[name]
            ptr = mapped(a)
            if ptr and a.shape == (nz, ny, nx):
                self.host[name] = (ptr, a.strides[1] // 4)
        self.mask = cp.empty((len(self.host), mask_bytes((nz, ny, nx))), dtype=cp.uint8)
        self.where = {k: self.mask.data.ptr + i * self.mask.strides[0] for i, k in enumerate(self.host)}
        self.kernel = cp.RawKernel(_COPY, "sparse_words")
        self.reads = {}
        # A caller can opt in to sector counts on one sweep, then read them after its normal fence.
        self.trace = None
        # Logical request sizes for the regular report, without a device read.
        self.requested = {"gather": 0, "scatter": 0}

    def invalidate(self, stream):
        import cupy as cp
        cp.cuda.runtime.memsetAsync(self.mask.data.ptr, 255, self.mask.nbytes, stream.ptr)

    def trim(self, specs, plan):
        """Exclude the previous-time bands supplied by the ring.

        These stacks are all on the mass grid. Never even read mapped host
        words that an earlier owner's scatter could be changing concurrently.
        """
        from tilestream.rings import geometry_kind

        for i, spec in enumerate(specs):
            cuts = [(op.ty0, op.ty0 + op.h, op.tx0, op.tx0 + op.w)
                    for op in plan.patches[i] if geometry_kind(op.band.kind) == "mass"]
            self.reads[i] = [(spec.ci0 + x, spec.cj0 + y, r - x, z - y)
                             for y, z, x, r in gather._remaining_rects(spec.cny, spec.cnx, cuts)]

    def copy(self, window, spec, itile, direction, stream):
        import cupy as cp
        write = direction == "scatter"
        if write:
            rects = ((spec.i0, spec.j0, spec.i1 - spec.i0, spec.j1 - spec.j0),)
        else:
            rects = self.reads.get(itile, ((spec.ci0, spec.cj0, spec.cnx, spec.cny),))
        table = np.zeros((32, 5), dtype=np.uint64)
        n = 0
        for name, (host, pitch) in self.host.items():
            tile = window.get(name)
            if tile is None:
                continue
            if (not tile.flags.c_contiguous or tile.dtype != np.float32
                    or tile.shape != (self.nz, spec.cny, spec.cnx) or spec.periodic_x or spec.periodic_y):
                raise ValueError(f"invalid sparse copy window for {name}")
            traffic = 0
            if self.trace is not None:
                key = itile, direction, name
                count = self.trace.get(key)
                if count is None:
                    with stream:
                        count = self.trace[key] = cp.zeros(1, dtype=cp.uint64)
                traffic = count.data.ptr
            table[n] = host, tile.data.ptr, self.where[name], traffic, pitch
            n += 1
        if not n:
            return
        columns = np.void(table.tobytes())
        for x, y, w, h in rects:
            self.requested[direction] += n * self.nz * h * w * 4
            groups = ((x % 32) + w + 31) // 32
            grid = ((self.nz * h * groups + 7) // 8, n)
            args = (write, self.nx, self.ny, spec.cnx, spec.cny, spec.ci0, spec.cj0,
                    x, y, w, h, self.nz, groups)
            self.kernel(grid, (256,), (columns, *map(np.int32, args)), stream=stream)

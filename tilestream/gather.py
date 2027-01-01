"""Moving bytes between a full-domain store and a halo tile.

This is the transport layer of the out-of-core tiling prototype.  It owns two
operations and nothing else::

    gather_tile(store, tile_state, spec, stream=None)   # domain -> tile
    scatter_tile(tile_state, store, spec, stream=None)  # tile interior -> domain

``store`` holds the full domain's persisted inventory -- the names in
``gpuwm.state_serialization_contract.STATE_SERIALIZED_ATTRS`` (47 as of the
mp9/P3 restart fixes; ``test_gather`` pins the exact count) -- as arrays that
may live in PINNED host RAM (the out-of-core case) or on the device (the
in-core gate).  ``tile_state`` is a ``DomainState`` built on the tile config.
``spec`` is a ``TileSpec`` from ``tilestream.spec`` (see "Spec contract").

Why cudaMemcpy3D and not slice assignment
-----------------------------------------
A gather writes an ``(nz, ty, tx)`` block into a tile array from an
``(nz, ny, nx)`` domain array.  Neither side is contiguous: rows are ``tx``
elements long with a source pitch of ``nx`` and a destination pitch of ``tx``,
and planes are strided again.  The options were:

* ``cupy`` slice assignment -- device-to-device only.  Cannot touch host RAM
  without CuPy staging a contiguous temporary, which allocates per call and
  puts a pageable buffer (15 GB/s) in the middle of a 57 GB/s path.
* one ``cudaMemcpy2DAsync`` per k-plane -- correct, but ``nz`` launches per
  field per segment.  At nz=49 and 9 live fields that is 441 launches for one
  tile whose payload only takes ~0.8 ms to move; launch overhead would be the
  same order as the transfer.
* ``cudaMemcpy3DAsync`` -- ONE call per (field, segment), handling row pitch,
  plane pitch and a 3-D source/destination offset natively.  ``cupy`` exposes
  it (``cupy.cuda.runtime.memcpy3DAsync``) but only as a raw pointer to a
  ``cudaMemcpy3DParms``, so the struct is declared here in ctypes.  The layout
  (sizeof 160, field offsets 0/8/32/64/72/96/128/152) is asserted at import
  and is exercised bitwise by ``test_gather.py``; a layout error cannot pass
  silently.

Same-device CUDA transfers can instead batch fields into a word-copy
kernel. The pitched fallback serves all four directions (H2D, D2H, D2D, H2H), so gather and
scatter are one code path with the ``kind`` flipped, and an on-device store
(the bit-exact gate) and a pinned-host store (the real pipeline) differ only
in a pointer type.

Staggering is derived FROM SHAPE
--------------------------------
Nothing here hard-codes which field is which.  :func:`classify` compares an
array's trailing two axes against the domain's ``(ny, nx)`` and its leading
axis against ``nz``:

    (.., ny,   nx  ) and lead nz    -> 'mass'   (thp, p, al, qv, ... and 2-D mup)
    (.., ny,   nx+1)                -> 'u'
    (.., ny+1, nx  )                -> 'v'
    (nz+1, ny, nx  )                -> 'w'      (w, php)

so a field added to ``STATE_SERIALIZED_ATTRS`` tomorrow is handled the day it
appears, and a field whose shape does not match ANY stagger raises instead of
being copied wrong.  2-D ``(ny, nx)`` surface fields (``mup``, ``nwfa2d``,
``nifa2d``) fall out of the same rule with a depth of 1.

Spec contract
-------------
``tilestream.spec.TileSpec`` is written by another agent and owns ALL index
arithmetic; this module does no geometry of its own.  What is consumed is:
for each stagger kind in ``('mass', 'u', 'v', 'w')``, the rectangles to copy,
separately for gather and for scatter.  ``tilestream.spec`` spells that
``spec.gather(variant) -> tuple[Transfer, ...]``, where ``Transfer`` names its
two sides ``full``/``tile`` rather than src/dst -- better, because it says
which array each slice indexes instead of leaving it to the direction.
:func:`segments_for` also accepts mapping attributes and already-oriented
``(src_slices, dst_slices)`` pairs, so a second spec implementation with a
different spelling still works; the test file exercises both.

ONLY THE TRAILING TWO AXES of a spec slice tuple are used.  A tile always
takes the full vertical column, and the vertical extent differs per field
(``nz`` for mass, ``nz+1`` for w/phi, absent for 2-D surface fields), so a
single horizontal segment list has to serve all of them.  Any leading entries
in a spec tuple must be full slices (``slice(None)``) or ``Ellipsis`` and are
ignored; a partial vertical slice raises rather than being silently dropped.

Two structural checks run at plan time, independent of which spec is in use
(:func:`_check_destination_rects`): destination rectangles must be pairwise
DISJOINT, and a GATHER's must cover the tile array exactly.  The second is
the one that matters -- a tile array whose horizontal shape does not match
the plan leaves cells holding stale halo values, every rectangle is still in
bounds, and the run produces a plausible forecast instead of an error.

Ordering
--------
Normally copies are issued on the caller's stream and return immediately.
If page locking was refused, copies to or from the affected arrays wait
for the caller's stream and finish before any subsequent work is queued.
A ``non_blocking=True`` stream does NOT synchronize with
the default stream, so anything that wrote the store or the tile buffers on
another stream must be fenced with an event (or a device sync) before the
gather.  This bit the test suite before it bit the pipeline: see
``test_gather._sync``.

Pinning
-------
Caller-supplied host arrays are REQUIRED to be pinned.  Pageable host memory measures 15 GB/s
against 57 GB/s pinned on this machine, and it is also not truly asynchronous,
so a pageable buffer would quietly destroy both the bandwidth and the
copy/compute overlap the whole design depends on.  Every host pointer is
checked with ``cudaPointerGetAttributes`` when a plan is built and
:class:`PageableHostMemoryError` is raised if it is not registered.  Use
:func:`pinned_empty` / :func:`make_host_store` to allocate.

Allocation
----------
No device or pinned memory is allocated per call.  A :class:`TilePlan` resolves
the spec, classifies every field, validates every extent and preallocates the
single ``cudaMemcpy3DParms`` struct it mutates in place; plans are cached on
the spec object keyed by a structural signature of the two inventories.  Call
:func:`make_plan` once and reuse the plan in a hot loop to skip even the
signature build.
"""

from __future__ import annotations

import ctypes
import math
import threading
from typing import Any, Mapping, Sequence

import numpy as np

from tilestream import host_rows


KINDS: tuple[str, ...] = ("mass", "u", "v", "w")

#: Stagger kinds that fall back to 'mass' segments when a spec omits them.
#: 'w' is horizontally a mass point -- it differs only in vertical extent, and
#: this module never takes a vertical slice from the spec -- so a spec that
#: only defines 'mass' is still complete.
_KIND_FALLBACK: dict[str, str] = {"w": "mass"}


class PageableHostMemoryError(RuntimeError):
    """A host array in the transfer path is not page-locked."""


class SpecError(ValueError):
    """The TileSpec could not be interpreted, or disagrees with the arrays."""


# --------------------------------------------------------------------------
# cudaMemcpy3DParms
# --------------------------------------------------------------------------

class _Pos(ctypes.Structure):
    _fields_ = [("x", ctypes.c_size_t),      # BYTES, not elements
                ("y", ctypes.c_size_t),      # rows
                ("z", ctypes.c_size_t)]      # planes


class _PitchedPtr(ctypes.Structure):
    _fields_ = [("ptr", ctypes.c_void_p),
                ("pitch", ctypes.c_size_t),  # row pitch in BYTES
                ("xsize", ctypes.c_size_t),  # logical width  (elements)
                ("ysize", ctypes.c_size_t)]  # logical height (rows); the
                                             # plane stride is pitch * ysize


class _Extent(ctypes.Structure):
    _fields_ = [("width", ctypes.c_size_t),  # BYTES
                ("height", ctypes.c_size_t),
                ("depth", ctypes.c_size_t)]


class _Memcpy3DParms(ctypes.Structure):
    _fields_ = [("srcArray", ctypes.c_void_p),
                ("srcPos", _Pos),
                ("srcPtr", _PitchedPtr),
                ("dstArray", ctypes.c_void_p),
                ("dstPos", _Pos),
                ("dstPtr", _PitchedPtr),
                ("extent", _Extent),
                ("kind", ctypes.c_int)]


# Guards against a silently different ABI.  These offsets are the x86-64
# layout of CUDA's cudaMemcpy3DParms and have been stable since CUDA 3.
assert ctypes.sizeof(_Memcpy3DParms) == 160, ctypes.sizeof(_Memcpy3DParms)
assert _Memcpy3DParms.srcPos.offset == 8
assert _Memcpy3DParms.srcPtr.offset == 32
assert _Memcpy3DParms.dstArray.offset == 64
assert _Memcpy3DParms.dstPos.offset == 72
assert _Memcpy3DParms.dstPtr.offset == 96
assert _Memcpy3DParms.extent.offset == 128
assert _Memcpy3DParms.kind.offset == 152


# --------------------------------------------------------------------------
# memory classification
# --------------------------------------------------------------------------

_CUDA_MEMORY_TYPE_UNREGISTERED = 0
_CUDA_MEMORY_TYPE_HOST = 1
_CUDA_MEMORY_TYPE_DEVICE = 2
_CUDA_MEMORY_TYPE_MANAGED = 3


_PINNED_BLOCK = None


def _runtime():
    from cupy.cuda import runtime
    return runtime


def _cupy_ndarray_type():
    # Do not retain the first backend's array type across CPU shims.
    import cupy as cp
    return cp.ndarray


def _pinned_block_type():
    global _PINNED_BLOCK
    if _PINNED_BLOCK is None:
        try:
            from tilestream.hoststore import PinnedBlock
            _PINNED_BLOCK = PinnedBlock
        except Exception:
            _PINNED_BLOCK = ()
    return _PINNED_BLOCK


def is_device_array(array) -> bool:
    """True for a ``cupy.ndarray`` (device-resident)."""
    return isinstance(array, _cupy_ndarray_type())


def array_pointer(array) -> int:
    """Base device/host pointer of a cupy or numpy array."""
    if isinstance(array, _cupy_ndarray_type()):
        return int(array.data.ptr)
    return int(np.asarray(array).ctypes.data)


def is_pinned(array) -> bool:
    """True iff ``array`` is host memory that CUDA has page-locked.

    Device arrays return False (they are not host memory at all); use
    :func:`is_device_array` to distinguish.  Managed memory also returns
    False -- it is not the fast path this module wants and silently accepting
    it would hide a footgun.
    """
    if is_device_array(array) or (_has_pageable_fallback and pageable_fallback(array)):
        return False
    # Fast path: views owned by HostStore PinnedBlock (with live ptr) or
    # CuPy PinnedMemoryPointer are page-locked for their lifetime.
    if isinstance(array, np.ndarray):
        pb_type = _pinned_block_type()
        import cupy as cp
        pm_type = getattr(getattr(cp, "cuda", None), "PinnedMemoryPointer", None)
        node = array.base
        for _ in range(6):
            if node is None:
                break
            if pb_type and isinstance(node, pb_type):
                if getattr(node, "ptr", 0):
                    return True
                break
            if pm_type is not None and isinstance(node, pm_type):
                if getattr(node, "ptr", 0):
                    return True
                break
            node = getattr(node, "base", None)
    try:
        attrs = _runtime().pointerGetAttributes(array_pointer(array))
    except Exception:
        return False
    return int(attrs.type) == _CUDA_MEMORY_TYPE_HOST


#: ``memcpyHostToHost`` of the CUDA and the HIP runtime.
_HOST_TO_HOST = 0


def _memcpy_kind(src_is_device: bool, dst_is_device: bool) -> int:
    rt = _runtime()
    if src_is_device and dst_is_device:
        return rt.memcpyDeviceToDevice
    if src_is_device:
        return rt.memcpyDeviceToHost
    if dst_is_device:
        return rt.memcpyHostToDevice
    return rt.memcpyHostToHost


# --------------------------------------------------------------------------
# pinned host allocation
# --------------------------------------------------------------------------

# Avoid walking array owners in the DMA loop on healthy runs.
_has_pageable_fallback = False


class _PageableOwner(np.ndarray):
    """Only a transfer allocation may enter the blocking copy path."""


def pageable_fallback(array) -> bool:
    """Recognise our own storage, including a ring view, without trusting copies."""
    while isinstance(array, (np.ndarray, host_rows._Owner)):
        if isinstance(array, _PageableOwner):
            return True
        array = array.base
    return False


def transfer_empty(shape, dtype, *, require_pinned=False) -> np.ndarray:
    """Exact storage for a sweep or ring. Never claim an unlocked array is pinned."""
    import cupy as cp
    from tilestream import hoststore

    size = int(np.prod(shape, dtype=np.int64)) * np.dtype(dtype).itemsize
    with hoststore.transfer_lock:
        room = hoststore.transfer_pin_room(size)
        if size <= room:
            try:
                return hoststore.alloc_pinned_array(shape, dtype)
            except Exception as exc:
                from gpuwm.io.checkpoint_staging import allocation_refused, warn_fallback
                if require_pinned or not allocation_refused(exc, cp):
                    raise
                warn_fallback("Could not lock tile memory. Ordinary host arrays "
                              "will use blocking copies and slow the forecast.")
        elif require_pinned:
            raise hoststore.HostMemoryExhausted(
                f"Transfer needs {size:,} pinned bytes, only {room:,} remain.")
    # Keep the marker on the owner only. Ordinary copies of this array
    # must remain subject to the usual external-storage checks.
    global _has_pageable_fallback
    _has_pageable_fallback = True
    array = _PageableOwner(shape, dtype).view(np.ndarray)
    array.fill(0)
    return array


def _blocking_3d(rt, addr, stream_ptr):
    """Complete earlier work before a pageable copy, and fence default-stream H2D."""
    rt.streamSynchronize(stream_ptr)
    rt.memcpy3D(addr)
    rt.streamSynchronize(0)


def pinned_empty(shape, dtype, *, require_pinned=False) -> np.ndarray:
    """Allocate transfer storage. Raw-pointer-only consumers require a real pin.

    The returned array's ``.base`` chain keeps the transfer allocation
    alive, so the caller only has to hold the array itself.
    """
    import cupy as cp

    if isinstance(shape, (int, np.integer)):
        shape = (int(shape),)
    else:
        shape = tuple(int(s) for s in shape)
    dtype = np.dtype(dtype)
    count = 1
    for s in shape:
        count *= s
    from tilestream import hoststore
    size = max(count * dtype.itemsize, 1)
    with hoststore.transfer_lock:
        if hoststore.pool_rounded_bytes(size) <= hoststore.transfer_pin_room(size):
            try:
                mem = cp.cuda.alloc_pinned_memory(size)
            except Exception as exc:
                from gpuwm.io.checkpoint_staging import allocation_refused, warn_fallback
                if not allocation_refused(exc, cp):
                    raise
                warn_fallback("Could not lock a pooled tile buffer. Trying an exact "
                              "allocation or slower synchronous transfers.")
            else:
                owner = np.frombuffer(mem, dtype=dtype, count=count)
                hoststore.record_pooled_transfer(owner, size)
                out = owner.reshape(shape)
                assert is_pinned(out), "cupy.alloc_pinned_memory returned unpinned memory"
                return out
        # The pool rounds to a power of two. An exact-size block may still fit.
        buf = transfer_empty(shape if count else (1,), dtype,
                             require_pinned=require_pinned)
        return buf if count else buf[:0].reshape(shape)


def pinned_empty_like(array) -> np.ndarray:
    """A host transfer array with ``array``'s shape and dtype."""
    return pinned_empty(tuple(array.shape), array.dtype)


def pinned_copy(array, empty=pinned_empty) -> np.ndarray:
    """A host transfer copy of a cupy or numpy array (synchronous)."""
    import cupy as cp

    out = empty(tuple(array.shape), array.dtype)
    if is_device_array(array):
        with array.device:
            out[...] = cp.asnumpy(array)
    else:
        out[...] = np.asarray(array)
    return out


class HostStore:
    """A host mirror of a state's persisted inventory, pinned when possible.

    Exposes each held field as an attribute (``store.thp``) so it satisfies
    the "``store`` exposes the ``STATE_SERIALIZED_ATTRS``" contract, and
    also behaves as a read-only mapping.  Names the configuration did not
    allocate are simply absent -- that is the serialization contract's own
    convention (``getattr(state, name, None) is None``), and
    :func:`inventory` follows it on both ends.
    """

    __slots__ = ("_arrays",)

    def __init__(self, arrays: Mapping[str, np.ndarray]):
        self._arrays = dict(arrays)
        for name, arr in self._arrays.items():
            if not pageable_fallback(arr) and not is_pinned(arr):
                raise PageableHostMemoryError(
                    f"HostStore field {name!r} is not page-locked")

    def __getattr__(self, name: str):
        try:
            return self.__getattribute__("_arrays")[name]
        except KeyError:
            raise AttributeError(name) from None

    def __contains__(self, name: str) -> bool:
        return name in self._arrays

    def __getitem__(self, name: str):
        return self._arrays[name]

    def __len__(self) -> int:
        return len(self._arrays)

    def __iter__(self):
        return iter(self._arrays)

    def keys(self):
        return self._arrays.keys()

    def items(self):
        return self._arrays.items()

    def values(self):
        return self._arrays.values()

    def as_dict(self) -> dict[str, np.ndarray]:
        return dict(self._arrays)

    def nbytes(self) -> int:
        return sum(int(a.nbytes) for a in self._arrays.values())


def make_host_store(source, *, copy: bool = True) -> HostStore:
    """Build a pinned :class:`HostStore` mirroring ``source``'s inventory.

    ``source`` may be a ``DomainState``, a :class:`HostStore`, or a mapping.
    With ``copy=True`` the current values are transferred in (synchronously);
    with ``copy=False`` the buffers are left uninitialised, which is what a
    write-only destination wants.
    """
    arrays = inventory(source)
    out: dict[str, np.ndarray] = {}
    for name, arr in arrays.items():
        out[name] = pinned_copy(arr) if copy else pinned_empty_like(arr)
    return HostStore(out)


# --------------------------------------------------------------------------
# inventory and staggering
# --------------------------------------------------------------------------

def serialized_attrs() -> tuple[str, ...]:
    """The enforced persist list, imported (never copied)."""
    from gpuwm.state_serialization_contract import STATE_SERIALIZED_ATTRS
    return tuple(STATE_SERIALIZED_ATTRS)


def _is_array(value) -> bool:
    import cupy as cp
    return isinstance(value, (cp.ndarray, np.ndarray))


def inventory(obj, names: Sequence[str] | None = None) -> dict[str, Any]:
    """``{name: array}`` over ``STATE_SERIALIZED_ATTRS``, in contract order.

    Works on a ``DomainState``, a :class:`HostStore` or a plain mapping.
    Names that are missing or ``None`` are omitted, which is exactly how the
    serialization contract itself treats an unallocated species -- so a dry
    milestone-one state yields 9 entries and a Thompson-aerosol LES state
    yields far more, with no change here.
    """
    if names is None:
        names = serialized_attrs()
    out: dict[str, Any] = {}
    is_mapping = isinstance(obj, Mapping) or isinstance(obj, HostStore)
    for name in names:
        if is_mapping:
            value = obj[name] if name in obj else None
        else:
            value = getattr(obj, name, None)
        if value is not None and _is_array(value):
            out[name] = value
    return out


def domain_extents(arrays: Mapping[str, Any], *,
                   nz: int | None = None) -> tuple[int, int, int]:
    """Infer ``(nz, ny, nx)`` mass-point extents from an inventory.

    Every staggered variant is >= the mass extent on its staggered axis and
    equal on the others (``u`` adds one in x, ``v`` one in y, ``w``/``phi``
    one in z), and nothing in the inventory is ever SMALLER than a mass
    point.  So the horizontal mass extents are the per-axis minima, and that
    is true whatever a leading axis means.

    The VERTICAL extent is only inferable while every leading axis really is
    vertical.  A physics carrier set breaks that: Noah's soil columns are
    ``(4, ny, nx)``, Noah-MP's snow layers ``(3, ny, nx)`` and its combined
    snow-soil coordinate ``(7, ny, nx)``.  The old rule ``nz = min(leading)``
    then returned ``nz = 3`` for a 49-level domain -- silently, which is the
    worst possible failure for a routine whose answer feeds
    :func:`classify`.  So: pass ``nz`` when the inventory holds layered
    fields, and when it is not passed this now RAISES on any leading extent
    that is neither ``nz`` nor ``nz+1`` instead of inventing one.
    """
    horiz = [a for a in arrays.values() if a.ndim >= 2]
    if not horiz:
        raise SpecError(
            "cannot infer domain extents: inventory has no array with a "
            "horizontal extent")
    ny = min(int(a.shape[-2]) for a in arrays.values() if a.ndim >= 2)
    nx = min(int(a.shape[-1]) for a in arrays.values() if a.ndim >= 2)
    if nz is not None:
        return int(nz), ny, nx
    lead = [int(a.shape[0]) for a in arrays.values() if a.ndim >= 3]
    nz = min(lead) if lead else 0
    stray = sorted({v for v in lead if v not in (nz, nz + 1)})
    if stray:
        raise SpecError(
            f"cannot infer the vertical extent: leading extents {stray} are "
            f"neither nz={nz} nor nz+1={nz + 1}. This inventory holds fields "
            "whose leading axis is not vertical (soil/snow layers); pass "
            "nz=cfg.nz explicitly rather than letting the minimum leading "
            f"extent ({nz}) stand in for it.")
    return nz, ny, nx


def _mass_extents(found: tuple[int, int], told: tuple[int | None, int | None]) -> tuple[int, int]:
    """The mass rows and columns: what the window says, where the arrays bear it out.

    :func:`domain_extents` takes the smallest extent it finds. A selection of
    ``v`` fields alone has one row more than the grid in every array, one of
    ``u`` fields alone one column more, and each would pass for a mass field
    of a larger domain.
    """
    return tuple(t if t is not None and f == t + 1 else f for f, t in zip(found, told))


def classify(shape: Sequence[int], nz: int, ny: int, nx: int, *,
             layers_ok: bool = False) -> str:
    """The stagger kind of an array of ``shape`` on an ``(nz, ny, nx)`` grid.

    Raises :class:`SpecError` for a shape that matches no WRF-ARW stagger --
    deliberately, because the alternative to raising is copying the wrong
    bytes into a field nobody is watching.

    ``layers_ok`` admits a leading axis that is NOT vertical: the physics
    carrier set contains ``(4, ny, nx)`` soil columns, ``(3, ny, nx)`` snow
    layers and a ``(7, ny, nx)`` snow-soil coordinate.  Those are ordinary
    horizontal windows -- the transport carries the whole leading axis
    through as the copy's ``depth`` and ``tile_shape_for`` keeps it verbatim,
    so the block copy is identical to a mass field's -- and they classify as
    ``"mass"``.  It is opt-in because with it off, a leading extent that is
    neither ``nz`` nor ``nz+1`` is a genuine shape bug and must still raise.
    Note ``"w"`` and ``"mass"`` differ ONLY in vertical extent: both have
    stagger ``(0, 0)``, so which one a layered field gets cannot change a
    single copied byte.
    """
    shape = tuple(int(s) for s in shape)
    if len(shape) < 2:
        raise SpecError(f"array of shape {shape} has no horizontal extent")
    h, w = shape[-2], shape[-1]

    if w == nx:
        x_face = False
    elif w == nx + 1:
        x_face = True
    else:
        raise SpecError(
            f"shape {shape}: x extent {w} is neither nx={nx} nor nx+1={nx + 1}")

    if h == ny:
        y_face = False
    elif h == ny + 1:
        y_face = True
    else:
        raise SpecError(
            f"shape {shape}: y extent {h} is neither ny={ny} nor ny+1={ny + 1}")

    if x_face and y_face:
        raise SpecError(
            f"shape {shape} is staggered in BOTH x and y; no ARW field is")
    if x_face:
        return "u"
    if y_face:
        return "v"

    if len(shape) >= 3:
        if shape[0] == nz + 1:
            return "w"
        if shape[0] != nz and not layers_ok:
            raise SpecError(
                f"shape {shape}: z extent {shape[0]} is neither nz={nz} "
                f"nor nz+1={nz + 1}")
    return "mass"


def tile_shape_for(kind: str, domain_shape: Sequence[int],
                   tile_ny: int, tile_nx: int) -> tuple[int, ...]:
    """The shape the tile array of ``kind`` must have.

    Vertical extent is carried through from the domain array unchanged (a
    tile is a horizontal window; it never subsets z).
    """
    lead = tuple(int(s) for s in domain_shape[:-2])
    h = int(tile_ny) + (1 if kind == "v" else 0)
    w = int(tile_nx) + (1 if kind == "u" else 0)
    return lead + (h, w)


# --------------------------------------------------------------------------
# spec interpretation
# --------------------------------------------------------------------------

def _looks_like_pair(obj) -> bool:
    """True for a single ``(src_tuple, dst_tuple)`` rather than a list."""
    if not isinstance(obj, (tuple, list)) or len(obj) != 2:
        return False
    return all(isinstance(half, (tuple, list))
               and all(isinstance(e, slice) or e is Ellipsis
                       or isinstance(e, (int, np.integer))
                       for e in half)
               and len(half) > 0
               for half in obj)


def _full_tile_keys(entry):
    """``(full_slices, tile_slices)`` if ``entry`` is a full/tile Transfer.

    ``tilestream.spec.Transfer`` names its two sides FULL-domain and TILE
    rather than src/dst -- which is strictly better, because it says which
    array each slice indexes instead of leaving it to be inferred from the
    direction.  Both spellings are accepted: ``.full_key`` / ``.tile_key``
    (already ``(Ellipsis, y, x)`` tuples) or the raw
    ``.full_y/.full_x/.tile_y/.tile_x`` fields.  Returns ``None`` when the
    entry is not of this form.
    """
    full = getattr(entry, "full_key", None)
    tile = getattr(entry, "tile_key", None)
    if full is not None and tile is not None:
        return tuple(full), tuple(tile)
    fy = getattr(entry, "full_y", None)
    fx = getattr(entry, "full_x", None)
    ty = getattr(entry, "tile_y", None)
    tx = getattr(entry, "tile_x", None)
    if None not in (fy, fx, ty, tx):
        return (Ellipsis, fy, fx), (Ellipsis, ty, tx)
    return None


def _as_segment_list(value, direction: str) -> list[tuple[tuple, tuple]]:
    """Normalise a spec's per-kind segments to ``[(src_slices, dst_slices)]``.

    A full/tile ``Transfer`` is oriented by ``direction``: a gather reads the
    full domain and writes the tile, a scatter does the reverse.  A bare
    ``(src, dst)`` pair is taken as already oriented.
    """
    if value is None:
        return []
    ft = _full_tile_keys(value)
    if ft is not None:
        value = [value]
    elif _looks_like_pair(value):
        return [(tuple(value[0]), tuple(value[1]))]
    out: list[tuple[tuple, tuple]] = []
    for entry in value:
        ft = _full_tile_keys(entry)
        if ft is not None:
            full, tile = ft
            out.append((full, tile) if direction == "gather" else (tile, full))
            continue
        if not (isinstance(entry, (tuple, list)) and len(entry) == 2):
            raise SpecError(
                f"segment {entry!r} is neither a (src_slices, dst_slices) pair "
                "nor a full/tile Transfer")
        out.append((tuple(entry[0]), tuple(entry[1])))
    return out


def _lookup(container, kind: str):
    if container is None:
        return None
    if callable(container) and not isinstance(container, (Mapping, list, tuple)):
        try:
            return container(kind)
        except (KeyError, TypeError, ValueError):
            # e.g. spec.stagger() raising ValueError on an unknown variant --
            # treat as "this spec does not define that kind" and let the
            # caller's fallback chain decide.
            return None
    try:
        if kind in container:
            return container[kind]
    except TypeError:
        return None
    return None


def segments_for(spec, direction: str, kind: str) -> list[tuple[tuple, tuple]]:
    """``[(src_slices, dst_slices), ...]`` for ``direction`` and ``kind``.

    ``direction`` is ``'gather'`` or ``'scatter'``.  The container is located
    by trying, in order:

    1. ``spec.gather(kind)`` / ``spec.scatter(kind)`` -- a method taking the
       variant name.  THIS IS WHAT ``tilestream.spec.TileSpec`` DOES.
    2. ``spec.gather_segments(kind)`` / ``spec.gather_segments[kind]``;
    3. ``spec.gather[kind]`` / ``spec.scatter[kind]`` -- a mapping attribute;
    4. ``spec.segments[direction][kind]`` or ``spec.segments[direction, kind]``;
    5. ``spec[direction][kind]`` when ``spec`` is itself a mapping.

    Each entry may be a ``tilestream.spec.Transfer`` (``full_key``/``tile_key``,
    or ``full_y/full_x/tile_y/tile_x``), which :func:`_as_segment_list`
    orients by direction, or an already-oriented ``(src_slices, dst_slices)``
    pair.

    A missing ``'w'`` entry falls back to ``'mass'``: ``w``/``phi`` are mass
    points horizontally and this module never consumes a vertical slice, so
    the mass segments are exactly right for them.  A missing entry for any
    other kind raises rather than silently copying nothing -- an empty
    gather looks precisely like a speedup.
    """
    if direction not in ("gather", "scatter"):
        raise ValueError(f"direction must be 'gather' or 'scatter', got {direction!r}")

    sought = [kind]
    fallback = _KIND_FALLBACK.get(kind)
    if fallback is not None:
        sought.append(fallback)

    for want in sought:
        for container in (
            getattr(spec, f"{direction}_segments", None),
            getattr(spec, direction, None),
            _lookup(getattr(spec, "segments", None), direction),
            (spec.get(direction) if isinstance(spec, Mapping) else None),
        ):
            found = _lookup(container, want)
            if found is not None:
                return _as_segment_list(found, direction)
        seg_map = getattr(spec, "segments", None)
        if isinstance(seg_map, Mapping) and (direction, want) in seg_map:
            return _as_segment_list(seg_map[(direction, want)], direction)

    raise SpecError(
        f"TileSpec {type(spec).__name__} exposes no {direction!r} segments for "
        f"kind {kind!r}; expected one of spec.{direction}_segments(kind), "
        f"spec.{direction}[{kind!r}], or spec.segments[{direction!r}][{kind!r}]")


def _range_from_slices(slices: tuple, shape: tuple[int, ...],
                       what: str) -> tuple[int, int, int, int]:
    """Reduce a spec slice tuple to ``(y0, y1, x0, x1)`` on ``shape``.

    Leading (vertical) entries must be full slices or ``Ellipsis`` and are
    dropped: the vertical extent is field-dependent (nz vs nz+1 vs 2-D) while
    one horizontal segment list has to serve every field.  A partial vertical
    slice is an error, not something to quietly ignore.
    """
    parts = list(slices)
    if Ellipsis in parts:
        if parts.count(Ellipsis) > 1:
            raise SpecError(f"{what}: more than one Ellipsis in {slices!r}")
        parts = [p for p in parts if p is not Ellipsis]
    if len(parts) < 2:
        raise SpecError(
            f"{what}: slice tuple {slices!r} has fewer than 2 horizontal axes")
    lead, horiz = parts[:-2], parts[-2:]
    for entry in lead:
        if not (isinstance(entry, slice)
                and entry.start in (None, 0) and entry.stop is None
                and entry.step in (None, 1)):
            raise SpecError(
                f"{what}: leading (vertical) entry {entry!r} in {slices!r} is "
                "not a full slice; tiles never subset z")

    out: list[int] = []
    for axis, entry in zip((-2, -1), horiz):
        dim = int(shape[axis])
        if isinstance(entry, slice):
            if entry.step not in (None, 1):
                raise SpecError(f"{what}: step {entry.step} unsupported in {slices!r}")
            start, stop, _ = entry.indices(dim)
        elif isinstance(entry, (int, np.integer)):
            start = int(entry) % dim
            stop = start + 1
        else:
            raise SpecError(f"{what}: unsupported index {entry!r} in {slices!r}")
        if stop < start:
            stop = start
        if start < 0 or stop > dim:
            raise SpecError(
                f"{what}: range [{start}:{stop}) is outside axis of length {dim} "
                f"(from {slices!r})")
        out.extend((start, stop))
    return out[0], out[1], out[2], out[3]


# --------------------------------------------------------------------------
# plan
# --------------------------------------------------------------------------

def _rect_overlap(a, b) -> bool:
    ay0, ay1, ax0, ax1 = a
    by0, by1, bx0, bx1 = b
    return (ay0 < by1 and by0 < ay1) and (ax0 < bx1 and bx0 < ax1)


def _check_destination_rects(rects, shape, *, require_full: bool,
                             what: str) -> None:
    """Structural check on where a kind's segments WRITE.

    Two invariants, both spec-independent:

    * DISJOINT -- no destination point is written twice.  Two rectangles
      landing on the same cell means one of them is wrong, and which one wins
      is a race between queued copies.
    * COMPLETE (gather only) -- the rectangles cover the destination array
      exactly.  ``tilestream.spec`` states this itself ("together they fill
      the whole tile array for variant, every point, halo included, exactly
      once"), and it is the invariant that catches the failure this transport
      layer cannot otherwise see: a tile array whose horizontal shape does
      not match the plan leaves cells holding whatever was there before, and
      stale halo cells produce a plausible-looking forecast rather than a
      crash.  Disjoint + total area == array area + in bounds implies an
      exact cover, so no mask is needed.

    A scatter writes only the tile's interior, so completeness there is a
    property of the whole PLAN, not of one tile; only disjointness is checked.
    """
    h, w = int(shape[-2]), int(shape[-1])
    area = 0
    for i, r in enumerate(rects):
        y0, y1, x0, x1 = r
        area += (y1 - y0) * (x1 - x0)
        for j in range(i):
            if _rect_overlap(r, rects[j]):
                raise SpecError(
                    f"{what}: destination rectangles {j} and {i} overlap "
                    f"({rects[j]} vs {r}); a point would be written twice")
    if require_full and area != h * w:
        raise SpecError(
            f"{what}: destination rectangles cover {area} of {h * w} points "
            f"in a {h}x{w} array. A gather must fill the tile completely -- "
            "uncovered cells keep stale values, which reads as a working "
            "forecast rather than an error. Check that the tile array's "
            "horizontal shape matches the plan's tile_ny/tile_nx + 2*halo.")


def _row_pitch(array):
    """The sole non-dense layout admitted here is an owned host row view."""
    if array.ndim < 2:
        return None
    if array.flags.c_contiguous:
        return int(array.shape[-1]) * int(array.dtype.itemsize)
    if host_rows.pitched(array):
        # logical() only trims the right edge of a C-order allocation.
        # All leading axes therefore still advance by full padded planes.
        backing = array.base.base
        if (backing.flags.c_contiguous and array.strides == backing.strides
                and array.shape[:-1] == backing.shape[:-1]
                and array.shape[-1] < backing.shape[-1]):
            return int(array.strides[-2])
    raise SpecError("array is not C-contiguous or a managed host row view")


class _FieldCopy:
    """One (field, segment) 3-D block copy, resolved except for base pointers."""

    __slots__ = ("name", "kind", "itemsize", "memkind",
                 "src_pitch", "src_xsize", "src_ysize",
                 "dst_pitch", "dst_xsize", "dst_ysize",
                 "src_x", "src_y", "dst_x", "dst_y",
                 "w_bytes", "height", "depth", "nbytes")

    def __init__(self, name, kind, itemsize, memkind,
                 src_shape, dst_shape,
                 src_y0, src_x0, dst_y0, dst_x0,
                 height, width, depth, *, src_pitch=None, dst_pitch=None):
        self.name = name
        self.kind = kind
        self.itemsize = itemsize
        self.memkind = memkind
        self.src_pitch = int(src_shape[-1]) * itemsize if src_pitch is None else int(src_pitch)
        self.src_xsize = int(src_shape[-1])
        self.src_ysize = int(src_shape[-2])
        self.dst_pitch = int(dst_shape[-1]) * itemsize if dst_pitch is None else int(dst_pitch)
        self.dst_xsize = int(dst_shape[-1])
        self.dst_ysize = int(dst_shape[-2])
        self.src_x = int(src_x0) * itemsize
        self.src_y = int(src_y0)
        self.dst_x = int(dst_x0) * itemsize
        self.dst_y = int(dst_y0)
        self.w_bytes = int(width) * itemsize
        self.height = int(height)
        self.depth = int(depth)
        self.nbytes = self.w_bytes * self.height * self.depth


# One grid per common rectangle geometry. Each row of the grid copies one
# field, so a warp sees a single pointer pair and adjacent words. Passing
# the pairs by value (3840 B, under the 4 KiB parameter limit) avoids both
# a metadata DMA and a scratch lifetime spanning multiple streams.
_COPY_WORDS = r"""
struct Pair { const unsigned *src; unsigned *dst; };
struct Batch { Pair fields[240]; };

extern "C" __global__ void tile_copy_words(
        const __grid_constant__ Batch batch, unsigned n, unsigned width,
        unsigned height, unsigned sp, unsigned sy, unsigned dp, unsigned dy) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const Pair pair = batch.fields[blockIdx.y];
    unsigned row = i / width, x = i - row * width;
    unsigned z = row / height, y = row - z * height;
    // Only the packed index fits in 32 bits. A pitched span can be larger.
    pair.dst[((unsigned long long)z * dy + y) * dp + x] =
        pair.src[((unsigned long long)z * sy + y) * sp + x];
}
"""


def _overlapping_fields(spans):
    """Names sharing even part of a carrier allocation on this issue."""
    end = 0
    owner = None
    names = set()
    for lo, hi, name in sorted(spans):
        if lo < end:
            names.update((name, owner))
        if hi > end:
            end, owner = hi, name
    return names


def _word_kernel_available(cp):
    import os

    rt = cp.cuda.runtime
    return (not rt.is_hip and os.environ.get("GPUWM_BACKEND") != "hip-nvidia"
            and rt.runtimeGetVersion() >= 12000
            and int(cp.cuda.Device().compute_capability) >= 70)


class _DeviceWindows:
    """Batch same-device field rectangles, keeping aliased writes ordered."""

    @classmethod
    def build(cls, copies):
        import cupy as cp

        if (not all(c.memkind == cp.cuda.runtime.memcpyDeviceToDevice
                    and c.itemsize % 4 == 0 for c in copies)
                or not _word_kernel_available(cp)):
            return None
        shapes = {}
        for c in copies:
            geom = (c.nbytes // 4, c.w_bytes // 4, c.height,
                    c.src_pitch // 4, c.src_ysize, c.dst_pitch // 4, c.dst_ysize)
            if max(geom) >= 2**32:
                return None
            shapes.setdefault(geom, []).append(
                (c.name, c.src_y * c.src_pitch + c.src_x,
                 c.dst_y * c.dst_pitch + c.dst_x))
        return cls(cp, shapes, copies)

    def __init__(self, cp, shapes, copies):
        self.kernel = cp.RawKernel(_COPY_WORDS, "tile_copy_words")
        self.shapes = shapes
        self.copies = copies
        self.names = tuple(dict.fromkeys(c.name for c in copies))
        self.last = None

    def _prepare(self, src, dst, device):
        reads, writes = [], []
        for name in self.names:
            a, b = src[name], dst[name]
            x, y = a.data.ptr, b.data.ptr
            if (x | y) & 3 or a.device.id != device or b.device.id != device:
                return (), self.copies
            reads.append((x, x + a.nbytes))
            writes.append((y, y + b.nbytes, name))

        # The two inventories normally live in distinct allocations.
        # Never reorder a copy that could feed a subsequent source.
        reads.sort()
        writes.sort()
        i = 0
        for start, stop, _ in writes:
            while i < len(reads) and reads[i][1] <= start:
                i += 1
            if i < len(reads) and reads[i][0] < stop:
                return (), self.copies
        # Rectangles of one field were proved disjoint by build_plan.
        # Different names may be prefixes of a shared zero backing.
        aliases = _overlapping_fields(writes)
        ordered = [c for c in self.copies if c.name in aliases]
        batches = []
        for geom, rows in self.shapes.items():
            fast = [r for r in rows if r[0] not in aliases]
            for i in range(0, len(fast), 240):
                part = fast[i:i+240]
                pairs = np.zeros((240, 2), dtype=np.uint64)
                pairs[:len(part)] = [(src[name].data.ptr + sx, dst[name].data.ptr + dx)
                                      for name, sx, dx in part]
                grid = ((geom[0] + 255) // 256, len(part))
                batches.append((grid, (np.void(pairs.tobytes()), *map(np.uint32, geom))))
        return batches, ordered

    def issue(self, src, dst, stream):
        """Return remaining DMA copies, without allocating device descriptors."""
        if not hasattr(stream, "ptr"):
            return self.copies
        device = _runtime().getDevice()
        # A cached TilePlan can see a different tile buffer or a fresh
        # tendency allocation on *any* call. Recheck every address. Keep
        # only immutable launch arguments, never references to the arrays.
        key = (device, tuple((src[n].data.ptr, dst[n].data.ptr) for n in self.names))
        last = self.last
        if last is None or key != last[0]:
            batches, ordered = self._prepare(src, dst, device)
            self.last = key, batches, ordered
        else:
            _, batches, ordered = last
        for grid, args in batches:
            self.kernel(grid, (256,), args, stream=stream)
        return ordered


# CUDA 13 cudaMemcpy3DBatchOp layout (112 bytes on x86_64 Linux, verified
# identical on CUDA 13.0 and CUDA 13.2; runtime self-test gates activation).
_BATCH_OP_DTYPE = np.dtype([
    ("src_type", "<i4"), ("_spad", "<i4"),
    ("src_ptr", "<u8"), ("src_row_len", "<u8"), ("src_layer_h", "<u8"),
    ("src_loc_type", "<i4"), ("src_loc_id", "<i4"),
    ("dst_type", "<i4"), ("_dpad", "<i4"),
    ("dst_ptr", "<u8"), ("dst_row_len", "<u8"), ("dst_layer_h", "<u8"),
    ("dst_loc_type", "<i4"), ("dst_loc_id", "<i4"),
    ("width", "<u8"), ("height", "<u8"), ("depth", "<u8"),
    ("src_access_order", "<i4"), ("flags", "<u4"),
], align=False)
assert _BATCH_OP_DTYPE.itemsize == 112

# Keep the library alive alongside its tested entry point. A refusal belongs
# to the probing card alone. Only concurrent first uses of *that* card wait.
_BATCH_MEMCPY3D = {}
_BATCH_PROBE_LOCKS = {}


def _batch_memcpy3d_fn():
    """Use the four-argument CUDA 13 driver call only after a same-device test."""
    device = _runtime().getDevice()
    if device not in _BATCH_MEMCPY3D:
        with _BATCH_PROBE_LOCKS.setdefault(device, threading.Lock()):
            if device not in _BATCH_MEMCPY3D:
                _BATCH_MEMCPY3D[device] = _probe_batch_memcpy3d()
    result = _BATCH_MEMCPY3D[device]
    return None if result is None else result[1]


def _probe_batch_memcpy3d():
    import os
    if os.environ.get("GPUWM_BATCH_MEMCPY", "1").strip().lower() in ("0", "false", "off", "no"):
        return None
    if (os.environ.get("GPUWM_BACKEND") == "hip-nvidia"
            or ctypes.sizeof(ctypes.c_void_p) != 8 or not np.little_endian):
        return None
    import cupy as cp
    rt = cp.cuda.runtime
    if rt.is_hip or getattr(rt, "driverGetVersion", lambda: 0)() < 13000:
        return None
    try:
        # cuda.h also declares the older five-argument driver entry point.
        # Never guess the ABI of an unversioned driver or runtime library.
        lib = ctypes.CDLL("libcuda.so.1")
        fn = lib.cuMemcpy3DBatchAsync_v2
    except (OSError, AttributeError):
        return None
    try:
        fn.argtypes = (ctypes.c_size_t, ctypes.c_void_p, ctypes.c_ulonglong, ctypes.c_void_p)
        fn.restype = ctypes.c_int

        # 1-time 2x2x2 pitched self-test (H2D + D2H) to verify ABI on this driver.
        h_in = pinned_empty((2, 3, 4), np.uint32, require_pinned=True)
        h_in[:] = np.arange(24, dtype=np.uint32).reshape(2, 3, 4) + np.uint32(0x13579B00)
        h_out = pinned_empty((2, 3, 4), np.uint32, require_pinned=True)
        if not is_pinned(h_in) or not is_pinned(h_out):
            return None
        s = cp.cuda.Stream(non_blocking=True)
        with s:
            d_buf = cp.empty((2, 2, 2), dtype=np.uint32)
        h_out.fill(0)
        expected = np.zeros_like(h_out)
        expected[:, 1:3, 2:4] = h_in[:, 1:3, 1:3]
        ops = np.zeros(1, dtype=_BATCH_OP_DTYPE)
        ops["src_type"] = 1
        ops["dst_type"] = 1
        ops["src_ptr"] = int(h_in.ctypes.data) + (1 * 4 + 1) * 4
        ops["src_row_len"] = 4 * 4
        ops["src_layer_h"] = 3
        ops["dst_ptr"] = int(d_buf.data.ptr)
        ops["dst_row_len"] = 2 * 4
        ops["dst_layer_h"] = 2
        ops["width"] = 2 * 4
        ops["height"] = 2
        ops["depth"] = 2
        ops["src_access_order"] = 1
        ops["flags"] = 0
    except Exception as exc:
        from gpuwm.io.checkpoint_staging import allocation_refused
        from tilestream.hoststore import HostMemoryExhausted
        # The ordinary copy path needs no pinned self-test buffers. A
        # store may already have spent the entire pin allowance.
        if not isinstance(exc, HostMemoryExhausted) and not allocation_refused(exc, cp):
            raise
        return None
    def probe_copy():
        status = fn(1, ops.ctypes.data, 0, int(s.ptr))
        # A missing capability on this private test permits the reference
        # path. A previous execution failure must still reach the caller.
        if status in (1, 2, 34, 36, 500, 801):
            return False
        if status:
            raise RuntimeError(f"cuMemcpy3DBatchAsync_v2 probe failed: {status}")
        return True

    try:
        if not probe_copy():
            return None
        ops["src_ptr"] = int(d_buf.data.ptr)
        ops["src_row_len"] = 2 * 4
        ops["src_layer_h"] = 2
        ops["dst_ptr"] = int(h_out.ctypes.data) + (1 * 4 + 2) * 4
        ops["dst_row_len"] = 4 * 4
        ops["dst_layer_h"] = 3
        if not probe_copy():
            return None
    finally:
        # Never return the pins or device storage while H2D is still live.
        s.synchronize()
    if not np.array_equal(h_out, expected):
        return None
    return lib, fn


def _east_tail(c):
    """Require an aligned owned rectangle ending at the domain's right edge."""
    end = c.dst_x + c.w_bytes
    return (c.itemsize in (4, 8) and c.w_bytes % host_rows.LINE != 0
            and c.dst_x % host_rows.LINE == c.dst_pitch % host_rows.LINE == 0
            and end == c.dst_xsize * c.itemsize and end < c.dst_pitch)


class _HostBatch:
    """Batch H2D or D2H pitched 3-D copies via CUDA 13 ``cudaMemcpy3DBatchAsync``."""

    __slots__ = ("_fn", "_device", "copies", "names", "_cache", "_tail", "padding_bytes")

    @classmethod
    def build(cls, copies):
        if not copies or (len(copies) == 1 and not _east_tail(copies[0])):
            return None
        rt = _runtime()
        expected = copies[0].memkind
        if len(copies) == 1 and expected != rt.memcpyDeviceToHost:
            return None
        if expected not in (rt.memcpyHostToDevice, rt.memcpyDeviceToHost,
                            rt.memcpyDeviceToDevice):
            return None
        if not all(c.memkind == expected for c in copies):
            return None
        fn = _batch_memcpy3d_fn()
        if fn is None:
            return None
        return cls(fn, copies)

    def __init__(self, fn, copies):
        self._fn = fn
        self._device = _runtime().getDevice()
        self.copies = copies
        self.names = tuple(dict.fromkeys(c.name for c in copies))
        self._cache: dict = {}
        self._tail = any(_east_tail(c) for c in copies)
        self.padding_bytes = 0

    def _prepare(self, src, dst):
        dst_spans = []
        for name in self.names:
            b = dst[name]
            p = array_pointer(b)
            # Include the entire backing, even the final row's padding,
            # in the ordered-alias test. Device arrays are still dense.
            size = b.base.base.nbytes if host_rows.pitched(b) else b.nbytes
            dst_spans.append((p, p + int(size), name))
        aliases = _overlapping_fields(dst_spans)
        if aliases:
            fast = [c for c in self.copies if c.name not in aliases]
            ordered = tuple(c for c in self.copies if c.name in aliases)
        else:
            fast = self.copies
            ordered = ()
        if not fast:
            return None, 0, 0, self.copies
        ops = np.zeros(len(fast), dtype=_BATCH_OP_DTYPE)
        ops["src_type"] = 1
        ops["dst_type"] = 1
        ops["src_access_order"] = 1
        for i, c in enumerate(fast):
            sp, sy = c.src_pitch, c.src_ysize
            dp, dy = c.dst_pitch, c.dst_ysize
            w, h, z = c.w_bytes, c.height, c.depth
            if ((sp != c.src_xsize * c.itemsize and _row_pitch(src[c.name]) != sp)
                    or (dp != c.dst_xsize * c.itemsize and _row_pitch(dst[c.name]) != dp)):
                raise SpecError("pitched transfer plan reused with a different layout")
            s_ptr = array_pointer(src[c.name]) + c.src_y * sp + c.src_x
            d_ptr = array_pointer(dst[c.name]) + c.dst_y * dp + c.dst_x
            if w == sp == dp:
                # Rows without a gap on either side are one row a level. Given as rows, a window of 144 of 348 rows of
                # 434 cells came up at 6.6 GB/s and went down at 11.8 (RTX 5090); as one row a level at 45 and 32.
                ops["src_ptr"][i] = s_ptr
                ops["dst_ptr"][i] = d_ptr
                ops["src_row_len"][i] = sp * sy
                ops["src_layer_h"][i] = z
                ops["dst_row_len"][i] = dp * dy
                ops["dst_layer_h"][i] = z
                ops["width"][i] = w * h
                ops["height"][i] = z
                ops["depth"][i] = 1
            else:
                ops["src_ptr"][i] = s_ptr
                ops["dst_ptr"][i] = d_ptr
                ops["src_row_len"][i] = sp
                ops["src_layer_h"][i] = sy
                ops["dst_row_len"][i] = dp
                ops["dst_layer_h"][i] = dy
                ops["width"][i] = w
                ops["height"][i] = h
                ops["depth"][i] = z
        return ops, int(ops.ctypes.data), len(fast), ordered

    def _commands(self, src, dst, stage):
        ops, addr, count, ordered = self._prepare(src, dst)
        if not count:
            return (), ordered, 0
        if stage:
            # Mask follows the actual batch order after ordered aliases
            # were excluded. No permission can be inferred from an aligned
            # address alone. Preserve exact source widths in all cases.
            excluded = set(ordered)
            allowed = []
            for c in self.copies:
                if c in excluded:
                    continue
                b = dst[c.name]
                allowed.append(
                    _east_tail(c) and host_rows.pitched(b)
                    and b.flags.writeable and b.strides[-2] == c.dst_pitch
                    and b.shape[-1] * b.itemsize == c.dst_x + c.w_bytes
                    and c.src_x + c.w_bytes <= c.src_pitch)
            if any(allowed):
                batches = host_rows.padded_batches(ops, stage, allowed)
                commands = tuple((a, int(a.ctypes.data), len(a))
                                 for pair in batches for a in pair if len(a))
                traffic = sum(int(op["width"]) * int(op["height"]) * int(op["depth"])
                              for _, writes in batches for op in writes)
                logical = sum(c.nbytes for c in self.copies if c not in excluded)
                return commands, ordered, traffic - logical
        return ((ops, addr, count),), ordered, 0

    def issue(self, src, dst, stream):
        """Queue exact copies, or a sequence of pack/write batches on one stream."""
        commands, ordered = self.resolve(src, dst, stream)
        for _ops, addr, count in commands:
            err = self._fn(count, addr, 0, int(stream.ptr))
            if err:
                raise RuntimeError(f"cuMemcpy3DBatchAsync_v2 failed: {err}")
        return ordered

    @staticmethod
    def stage(stream):
        """The staging buffer that rounds the last bytes of a host row up, or None without room for it."""
        try:
            return host_rows.scratch(stream)
        except MemoryError:
            return None
        except Exception as exc:
            import cupy as cp
            from gpuwm.io.checkpoint_staging import allocation_refused
            if not allocation_refused(exc, cp):
                raise
            return None

    def resolve(self, src, dst, stream):
        """``(batches to start, copies left for the caller)``: nothing is issued here."""
        self.padding_bytes = 0
        if not hasattr(stream, "ptr") or not stream.ptr:
            return (), self.copies
        rt = _runtime()
        host = src if self.copies[0].memkind == rt.memcpyHostToDevice else dst
        # A cached plan can see new buffers. Recheck our markers before any
        # pointer-cache hit so fallback views never enter a raw DMA batch.
        if _has_pageable_fallback and any(pageable_fallback(host[n]) for n in self.names):
            return (), self.copies
        device = rt.getDevice()
        if device != self._device:
            return (), self.copies
        stage = 0
        if self._tail and self.copies[0].memkind == rt.memcpyDeviceToHost:
            scratch = self.stage(stream)
            if scratch is not None:
                stage = int(scratch.data.ptr)
        key = (device, stage, tuple((array_pointer(src[n]), array_pointer(dst[n]), id(host[n]))
                                   for n in self.names))
        entry = self._cache.get(key)
        if entry is None:
            if any(not is_pinned(host[n]) for n in self.names):
                return (), self.copies
            try:
                entry = self._commands(src, dst, stage)
                if len(self._cache) >= 8:
                    self._cache.clear()
                self._cache[key] = entry
            except MemoryError:
                # The descriptors were not submitted. Reuse the original
                # pitched copies and do not catch a failed live submission.
                from gpuwm.io.checkpoint_staging import warn_fallback
                warn_fallback("Could not allocate tile batch descriptors. "
                              "Individual copies may slow stepping.")
                return (), self.copies
        commands, ordered, self.padding_bytes = entry
        return commands, ordered


def _remaining_rects(h: int, w: int, cuts: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    """Subtract disjoint ring-patch rectangles from ``[0, h) x [0, w)``."""
    for y0, y1, x0, x1 in cuts:
        if not (0 <= y0 < y1 <= h and 0 <= x0 < x1 <= w):
            raise SpecError(f"Invalid ring patch cut {(y0, y1, x0, x1)} for {(h, w)}")
    edges = sorted({0, h} | {v for c in cuts for v in c[:2]})
    keep: list[tuple[int, int, int, int]] = []
    for y, z in zip(edges, edges[1:]):
        left = 0
        for x, r in sorted((x, r) for a, b, x, r in cuts if a <= y < b):
            if left < x:
                keep.append((y, z, left, x))
            left = r
        if left < w:
            keep.append((y, z, left, w))
    _check_destination_rects(
        keep + cuts, (h, w),
        require_full=True,
        what="host gather plus ring",
    )
    return keep


def _halo_inputs(plan, src, dst, keys):
    """Retain freshly scattered owned points for a fixed pair of host windows.

    Plan construction has already checked the source and destination shapes.
    A U/V closing face belongs to the last window, never both seam owners.
    Keep every copy not covered by a single physical (unwrapped) rectangle.
    """
    if (not keys or plan.direction != "gather" or plan.spec.periodic_x
            or plan.spec.periodic_y):
        return plan
    out = []
    from tilestream.rings import geometry_kind
    for c in plan.copies:
        if c.name not in keys:
            out.append(c)
            continue
        size = c.itemsize
        target = dst[c.name]
        h, w = target.shape[-2:]
        if ((c.dst_y, c.dst_x, c.height, c.w_bytes) != (0, 0, h, w * size)
                or c.memkind != _runtime().memcpyHostToDevice):
            return plan
        y, x = plan.spec.interior_in_tile(geometry_kind(c.kind))
        for y0, y1, x0, x1 in _remaining_rects(h, w, [(y.start, y.stop, x.start, x.stop)]):
            out.append(_FieldCopy(
                c.name, c.kind, size, c.memkind, src[c.name].shape, target.shape,
                c.src_y + y0, c.src_x // size + x0, y0, x0, y1-y0, x1-x0, c.depth,
                src_pitch=c.src_pitch, dst_pitch=c.dst_pitch))
    return TilePlan("gather", plan.spec, out, (plan.signature, "halo", keys), plan.field_names)


def _trim_host_gather(plan: "TilePlan", src: Mapping[str, Any],
                      dst: Mapping[str, Any], ops, ring_fields: frozenset[str], *,
                      interior_only: frozenset[str] = frozenset(),
                      edge_only: frozenset[str] = frozenset(), edge: int = 1) -> "TilePlan":
    """Gather owned diagnostics and skip cells overwritten by ring patches.

    Of a name in ``edge_only`` a window takes the ``edge`` outermost rows and columns of the DOMAIN that lie in it.
    """
    if not (ops or interior_only or edge_only) or plan.direction != "gather":
        return plan
    rt = _runtime()
    if any(c.memkind != rt.memcpyHostToDevice for c in plan.copies):
        return plan
    from tilestream.rings import geometry_kind

    cuts_by_kind: dict[str, list[tuple[int, int, int, int]]] = {}
    for o in ops:
        cuts_by_kind.setdefault(o.band.kind, []).append(
            (o.ty0, o.ty0 + o.h, o.tx0, o.tx0 + o.w)
        )
    if not cuts_by_kind and not interior_only and not edge_only:
        return plan

    out: list[_FieldCopy] = []
    changed = False
    for c in plan.copies:
        name = c.name
        if name in interior_only:
            spec = plan.spec
            # Interior windows are disjoint. Their own prior accumulators
            # are still in the store even after a neighbour has scattered.
            if (c.kind != "mass" or spec.periodic_x or spec.periodic_y
                    or c.depth != 1 or c.dst_x or c.dst_y
                    or c.w_bytes != spec.cnx * c.itemsize or c.height != spec.cny
                    or c.src_x != spec.ci0 * c.itemsize or c.src_y != spec.cj0):
                return plan
            out.append(_FieldCopy(
                name, c.kind, c.itemsize, c.memkind, src[name].shape, dst[name].shape,
                spec.j0, spec.i0, spec.j0 - spec.cj0, spec.i0 - spec.ci0,
                spec.interior_ny, spec.interior_nx, 1,
                src_pitch=c.src_pitch, dst_pitch=c.dst_pitch))
            changed = True
            continue
        if name in edge_only:
            spec = plan.spec
            if (geometry_kind(c.kind) != "mass" or spec.periodic_x or spec.periodic_y or c.dst_x or c.dst_y
                    or c.w_bytes != spec.cnx * c.itemsize or c.height != spec.cny
                    or c.src_x != spec.ci0 * c.itemsize or c.src_y != spec.cj0):
                return plan
            inside = (min(max(edge - spec.cj0, 0), spec.cny), max(min(spec.ny - edge - spec.cj0, spec.cny), 0),
                      min(max(edge - spec.ci0, 0), spec.cnx), max(min(spec.nx - edge - spec.ci0, spec.cnx), 0))
            for y, z, x, r in _remaining_rects(spec.cny, spec.cnx, [inside]):
                out.append(_FieldCopy(
                    name, c.kind, c.itemsize, c.memkind, src[name].shape, dst[name].shape,
                    spec.cj0 + y, spec.ci0 + x, y, x, z - y, r - x, c.depth,
                    src_pitch=c.src_pitch, dst_pitch=c.dst_pitch))
            changed = True
            continue
        if name not in ring_fields:
            out.append(c)
            continue
        cuts = cuts_by_kind.get(geometry_kind(c.kind))
        if not cuts:
            out.append(c)
            continue
        size = c.itemsize
        h, w = int(dst[name].shape[-2]), int(dst[name].shape[-1])
        if (c.dst_y, c.dst_x, c.height, c.w_bytes) != (0, 0, h, w * size):
            return plan
        changed = True
        for y, z, x, r in _remaining_rects(h, w, cuts):
            out.append(_FieldCopy(
                name, c.kind, size, c.memkind,
                src[name].shape, dst[name].shape,
                c.src_y + y, c.src_x // size + x,
                y, x, z - y, r - x, c.depth,
                src_pitch=c.src_pitch, dst_pitch=c.dst_pitch,
            ))
    if not changed:
        return plan
    return TilePlan(
        "gather", plan.spec, out,
        (plan.signature, "ring-trimmed", interior_only, edge_only, edge), plan.field_names,
    )


class TilePlan:
    """A resolved, reusable gather or scatter for one tile.

    Holds no device buffers. For pitched copies, the
    single ``cudaMemcpy3DParms`` is preallocated here and mutated in place
    per block (the driver reads the struct before ``cudaMemcpy3DAsync``
    returns, so reuse across queued copies is safe).
    """

    __slots__ = ("direction", "spec", "copies", "field_names",
                 "_parms", "_parms_addr", "_src_names", "_dst_names",
                 "nbytes", "signature", "_device_windows", "_host_batch")

    def __init__(self, direction: str, spec, copies: list[_FieldCopy],
                 signature, field_names: tuple[str, ...]):
        self.direction = direction
        self.spec = spec
        self.copies = copies
        self._device_windows = _DeviceWindows.build(copies)
        self._host_batch = _HostBatch.build(copies)
        self.field_names = field_names
        self.signature = signature
        self.nbytes = sum(c.nbytes for c in copies)
        self._parms = _Memcpy3DParms()
        self._parms_addr = ctypes.addressof(self._parms)

    @property
    def physical_nbytes(self):
        """Host bytes on the latest issue, including any aligned write tail."""
        return self.nbytes + (self._host_batch.padding_bytes if self._host_batch else 0)

    def __repr__(self) -> str:
        return (f"<TilePlan {self.direction} fields={len(self.field_names)} "
                f"blocks={len(self.copies)} bytes={self.nbytes}>")

    def execute(self, src: Mapping[str, Any], dst: Mapping[str, Any],
                stream=None, *, use_device_windows: bool = True, host_now: bool = False) -> None:
        """Issue every block copy in stream order, blocking on fallback arrays.

        ``host_now`` copies the blocks between two host arrays with the processor, at once.  It is for geography:
        nothing writes the source, and the copy lies in ordinary memory (``driver._own_scheme_geography``), whose
        uploads take their bytes before they return.  In the stream such a copy holds the host until the card has
        done everything queued before it (34 ms a window on a 12 km domain whose radiation keeps its latitudes in
        host memory).

        ``src``/``dst`` are the inventories the plan was built for, or any
        inventories with the identical structure -- only base pointers are
        read here, so a double-buffered pipeline can reuse one plan across
        two tile buffers with the same shapes.
        """
        rt = _runtime()
        if stream is None:
            import cupy as cp
            stream = cp.cuda.get_current_stream()
        stream_ptr = int(getattr(stream, "ptr", stream))

        copies = self.copies
        if use_device_windows and self._device_windows is not None:
            copies = self._device_windows.issue(src, dst, stream)
        elif self._host_batch is not None:
            copies = self._host_batch.issue(src, dst, stream)
        if not copies:
            return
        parms = self._parms
        addr = self._parms_addr
        from gpuwm.hip_runtime import memcpy3d_function
        memcpy3d = memcpy3d_function(rt)
        for copy in copies:
            src_arr = src[copy.name]
            dst_arr = dst[copy.name]
            blocking = False
            if copy.memkind == _HOST_TO_HOST:
                if host_now:
                    _copy_on_host(copy, src_arr, dst_arr)
                    continue
                blocking = not (is_pinned(src_arr) and is_pinned(dst_arr))
            src_pitch, src_rows, src_x, src_y = copy.src_pitch, copy.src_ysize, copy.src_x, copy.src_y
            dst_pitch, dst_rows, dst_x, dst_y = copy.dst_pitch, copy.dst_ysize, copy.dst_x, copy.dst_y
            src_size, dst_size, width, rows, planes = copy.src_xsize, copy.dst_xsize, copy.w_bytes, copy.height, copy.depth
            if width == src_pitch == dst_pitch:
                # As in _HostBatch: rows without a gap are one row a level, 52 GB/s instead of 7 (RTX 5070 Ti). The
                # geography of a window as wide as the domain comes this way at every visit.
                src_x, src_y, dst_x, dst_y = src_y * src_pitch, 0, dst_y * dst_pitch, 0
                src_size = src_pitch = src_pitch * src_rows
                dst_size = dst_pitch = dst_pitch * dst_rows
                width, src_rows, dst_rows, rows, planes = width * rows, planes, planes, planes, 1
            parms.srcPtr.ptr = ctypes.c_void_p(array_pointer(src_arr))
            parms.srcPtr.pitch = src_pitch
            parms.srcPtr.xsize = src_size
            parms.srcPtr.ysize = src_rows
            parms.srcPos.x = src_x
            parms.srcPos.y = src_y
            parms.srcPos.z = 0
            parms.dstPtr.ptr = ctypes.c_void_p(array_pointer(dst_arr))
            parms.dstPtr.pitch = dst_pitch
            parms.dstPtr.xsize = dst_size
            parms.dstPtr.ysize = dst_rows
            parms.dstPos.x = dst_x
            parms.dstPos.y = dst_y
            parms.dstPos.z = 0
            parms.extent.width = width
            parms.extent.height = rows
            parms.extent.depth = planes
            parms.kind = copy.memkind
            if blocking or _has_pageable_fallback and (
                    pageable_fallback(src_arr) or pageable_fallback(dst_arr)):
                _blocking_3d(rt, addr, stream_ptr)
            else:
                memcpy3d(addr, stream_ptr)


def _copy_on_host(copy, src, dst) -> None:
    """One block of ``copy`` between two host arrays, by the processor."""
    def block(array, x, y, pitch, rows):
        return np.ndarray((copy.depth, copy.height, copy.w_bytes), np.uint8, buffer=array,
                          offset=y*pitch + x, strides=(rows*pitch, pitch, 1))

    from gpuwm.ingest.host_arrays import put

    put(block(dst, copy.dst_x, copy.dst_y, copy.dst_pitch, copy.dst_ysize),
        block(src, copy.src_x, copy.src_y, copy.src_pitch, copy.src_ysize))


def _memkind_tag(array) -> str:
    if is_device_array(array):
        return "device"
    if pageable_fallback(array):
        return "blocking"
    return "pinned" if is_pinned(array) else "pageable"


def _signature(direction: str, src: Mapping[str, Any],
               dst: Mapping[str, Any]) -> tuple:
    return (direction,
            tuple((n, tuple(a.shape), a.dtype.str, _row_pitch(a), _memkind_tag(a))
                  for n, a in src.items()),
            tuple((n, tuple(a.shape), a.dtype.str, _row_pitch(a), _memkind_tag(a))
                  for n, a in dst.items()))


def _check_host(array, name: str, role: str, allow_pageable: bool) -> None:
    if is_device_array(array):
        return
    if pageable_fallback(array) or is_pinned(array):
        return
    msg = (f"{role} array {name!r} is pageable host memory. Pinned host RAM "
           "transfers at 57 GB/s here; pageable transfers at 15 GB/s and is "
           "not truly async, which destroys copy/compute overlap. Allocate "
           "with tilestream.gather.pinned_empty / make_host_store.")
    if not allow_pageable:
        raise PageableHostMemoryError(msg)


def build_plan(src_arrays: Mapping[str, Any], dst_arrays: Mapping[str, Any],
               spec, direction: str, *,
               allow_pageable: bool = False,
               require_full_gather: bool = True,
               domain_arrays: Mapping[str, Any] | None = None,
               nz: int | None = None, global_keys=(), domain_shape=None) -> TilePlan:
    """Resolve ``spec`` against two inventories into a :class:`TilePlan`.

    ``domain_arrays`` names which of the two sides is the FULL domain (it is
    ``src_arrays`` for a gather and ``dst_arrays`` for a scatter); it is what
    the stagger classification is done against, and the tile side is then
    checked to have exactly the shape that stagger implies.

    ``require_full_gather`` (default on) demands that a gather's rectangles
    cover the tile array exactly -- see :func:`_check_destination_rects`.
    Turn it off only for a spec that deliberately leaves part of a tile
    untouched, and know that you are giving up the check that catches stale
    halo cells.
    """
    if direction == "gather":
        domain_arrays = src_arrays if domain_arrays is None else domain_arrays
        tile_arrays = dst_arrays
    elif direction == "scatter":
        domain_arrays = dst_arrays if domain_arrays is None else domain_arrays
        tile_arrays = src_arrays
    else:
        raise ValueError(f"direction must be 'gather' or 'scatter', got {direction!r}")

    names = [n for n in src_arrays if n in dst_arrays]
    missing = [n for n in src_arrays if n not in dst_arrays]
    extra = [n for n in dst_arrays if n not in src_arrays]
    if missing or extra:
        raise SpecError(
            f"{direction}: inventories disagree; only in source {missing}, "
            f"only in destination {extra}. The store and the tile state must "
            "hold the same field set.")
    if not names:
        raise SpecError(f"{direction}: no fields in common between store and tile")

    # ``nz`` given means the caller owns the vertical extent (it comes from
    # cfg.nz) and the inventory may therefore hold layered fields whose
    # leading axis is not vertical.  See :func:`domain_extents`.
    layers_ok = nz is not None
    # A row of turbines or of points (a key of the domain's own) is no row of the grid.
    on_the_grid = lambda arrays: ({key: value for key, value in arrays.items() if key not in global_keys}
                                  if global_keys else arrays)
    nz, ny, nx = domain_extents(on_the_grid(domain_arrays), nz=nz)
    tnz, tny, tnx = domain_extents(on_the_grid(tile_arrays), nz=nz if layers_ok else None)
    if domain_shape is not None:
        # A selection containing only staggered fields cannot identify the
        # mass extent by inventory minima.
        ny, nx = domain_shape
        tny, tnx = spec.cny, spec.cnx
    else:
        ny, nx = _mass_extents((ny, nx), (getattr(spec, "ny", None), getattr(spec, "nx", None)))
        tny, tnx = _mass_extents((tny, tnx), (getattr(spec, "cny", None), getattr(spec, "cnx", None)))
    if tnz != nz:
        raise SpecError(
            f"tile vertical extent {tnz} != domain {nz}; tiling is horizontal only")

    segment_cache: dict[str, list[tuple[tuple, tuple]]] = {}
    copies: list[_FieldCopy] = []

    for name in names:
        src_arr = src_arrays[name]
        dst_arr = dst_arrays[name]
        if name in global_keys:
            from tilestream.global_inventory import global_keys as domain_global_keys
            if domain_global_keys((name,)) != (name,):
                raise SpecError(f"unknown global carrier {name} would bypass tile transport")
            if src_arr.shape != dst_arr.shape or src_arr.dtype != dst_arr.dtype:
                raise SpecError(f"global carrier {name} differs from its single domain owner")
            continue
        dom_arr = domain_arrays[name]
        til_arr = tile_arrays[name]

        if src_arr.dtype != dst_arr.dtype:
            raise SpecError(
                f"{name}: dtype {src_arr.dtype} != {dst_arr.dtype}")
        src_pitch, dst_pitch = _row_pitch(src_arr), _row_pitch(dst_arr)
        # Between two host arrays no bus is crossed: ordinary memory is as good.
        host_only = not is_device_array(src_arr) and not is_device_array(dst_arr)
        for arr, role in ((src_arr, "source"), (dst_arr, "destination")):
            _check_host(arr, name, role, allow_pageable or host_only)

        from tilestream.fire_inventory import fire_field_layout, fire_transfer_segments, fire_wind_segments
        fire_layout = fire_field_layout(name, dom_arr.shape, ny, nx)
        fire_wind = name in ("fire/uah", "fire/vah")
        if fire_layout is None:
            kind = classify(dom_arr.shape, nz, ny, nx, layers_ok=layers_ok)
            want = tile_shape_for(kind, dom_arr.shape, tny, tnx)
        else:
            ry, rx, py, px = fire_layout
            kind = f"fire:{ry}:{rx}:{py}:{px}"
            want = (tny * ry + 2 * py, tnx * rx + 2 * px)
        if fire_wind:
            kind = f"fire-wind:{kind}"
        if tuple(til_arr.shape) != want:
            raise SpecError(
                f"{name}: domain shape {tuple(dom_arr.shape)} is stagger "
                f"{kind!r}, so the tile array must be {want}, got "
                f"{tuple(til_arr.shape)}")

        if kind not in segment_cache:
            segment_cache[kind] = (fire_wind_segments(spec, name, direction) if fire_wind else
                segments_for(spec, direction, kind) if fire_layout is None else
                fire_transfer_segments(spec, fire_layout, direction))
        segments = segment_cache[kind]
        if not segments:
            raise SpecError(
                f"{direction}: kind {kind!r} has zero segments; an empty "
                "transfer is indistinguishable from a speedup")

        # Every axis ahead of (y, x) is depth.  A rank-4 carrier -- Grell
        # 3D's ``g3_lev`` is (9, nz, ny, nx) -- is a stack of 9 * nz planes
        # of one C-contiguous (ny, nx) pitch, which is exactly what the 3-D
        # block copy walks.  ``shape[0]`` alone copied its first 9 planes
        # and left the rest of the store stale: measured, the streamed
        # g3_lev differed from the resident one in all 9 slots after one
        # step while every rank-2 and rank-3 G3 carrier was bit-exact.
        depth = math.prod(int(n) for n in src_arr.shape[:-2]) if src_arr.ndim >= 3 else 1
        if (math.prod(int(n) for n in dst_arr.shape[:-2])
                if dst_arr.ndim >= 3 else 1) != depth or (
                tuple(src_arr.shape[:-2]) != tuple(dst_arr.shape[:-2])):
            raise SpecError(
                f"{name}: vertical extents differ, {src_arr.shape} vs "
                f"{dst_arr.shape}")
        itemsize = int(src_arr.dtype.itemsize)
        memkind = _memcpy_kind(is_device_array(src_arr), is_device_array(dst_arr))

        dst_rects: list[tuple[int, int, int, int]] = []
        for si, (src_sl, dst_sl) in enumerate(segments):
            sy0, sy1, sx0, sx1 = _range_from_slices(
                src_sl, src_arr.shape, f"{direction} {name} seg{si} src")
            dy0, dy1, dx0, dx1 = _range_from_slices(
                dst_sl, dst_arr.shape, f"{direction} {name} seg{si} dst")
            if (sy1 - sy0) != (dy1 - dy0) or (sx1 - sx0) != (dx1 - dx0):
                raise SpecError(
                    f"{direction} {name} seg{si}: src extent "
                    f"{(sy1 - sy0, sx1 - sx0)} != dst extent "
                    f"{(dy1 - dy0, dx1 - dx0)} (kind {kind!r}; check that the "
                    "spec pairs are (src, dst) in that order)")
            dst_rects.append((dy0, dy1, dx0, dx1))
            if sy1 == sy0 or sx1 == sx0:
                continue                      # empty block; cudaMemcpy3D rejects it
            copies.append(_FieldCopy(
                name, kind, itemsize, memkind,
                src_arr.shape, dst_arr.shape,
                sy0, sx0, dy0, dx0,
                height=sy1 - sy0, width=sx1 - sx0, depth=depth,
                src_pitch=src_pitch, dst_pitch=dst_pitch))

        _check_destination_rects(
            dst_rects, dst_arr.shape,
            require_full=(direction == "gather" and require_full_gather and fire_layout is None and not fire_wind),
            what=f"{direction} {name} (kind {kind!r})")

    if not copies:
        raise SpecError(f"{direction}: plan resolved to zero block copies")

    signature = _signature(direction, src_arrays, dst_arrays)
    return TilePlan(direction, spec, copies, signature, tuple(names))


# --------------------------------------------------------------------------
# plan cache
# --------------------------------------------------------------------------

_FALLBACK_CACHE: dict[int, tuple[Any, dict]] = {}


def _plan_cache(spec) -> dict:
    try:
        return spec.__dict__.setdefault("_tilestream_plan_cache", {})
    except (AttributeError, TypeError):
        # The strong reference keeps id(spec) valid.
        return _FALLBACK_CACHE.setdefault(id(spec), (spec, {}))[1]


def make_plan(src_arrays: Mapping[str, Any], dst_arrays: Mapping[str, Any],
              spec, direction: str, *, allow_pageable: bool = False,
              require_full_gather: bool = True,
              nz: int | None = None, global_keys=(), domain_shape=None) -> TilePlan:
    """Cached :func:`build_plan`, keyed by a structural signature.

    The signature covers each field's name, shape, dtype, pitch and memory class on
    both sides, so a cached plan can only be reused where it is exactly
    valid.  Base pointers are NOT part of the plan, so two tile buffers of
    identical shape (the double-buffered pipeline) share one entry.  ``nz``
    is part of the key because it decides the stagger classification.
    """
    # A plan owns a mutable pitched descriptor and device-tested batches.
    # A shared spec must not give those to two concurrent workers, even if
    # both are exercising the schedule on the same card.
    signature = _signature(direction, src_arrays, dst_arrays)
    on_card = any(field[-1] == "device" for side in signature[1:] for field in side)
    device = _runtime().getDevice() if on_card else None
    key = (threading.get_ident(), device, signature, allow_pageable, require_full_gather,
           nz, tuple(sorted(global_keys)), domain_shape)
    cache = _plan_cache(spec)
    plan = cache.get(key)
    if plan is None:
        plan = build_plan(src_arrays, dst_arrays, spec, direction,
                          allow_pageable=allow_pageable,
                          require_full_gather=require_full_gather, nz=nz,
                          global_keys=global_keys, domain_shape=domain_shape)
        cache[key] = plan
    return plan


# --------------------------------------------------------------------------
# the two public operations
# --------------------------------------------------------------------------

def gather_tile(store, tile_state, spec, stream=None, *,
                allow_pageable: bool = False, require_full_gather: bool = True,
                names=None, inventory_fn=None, nz: int | None = None, global_keys=(),
                use_device_windows: bool = True, host_now: bool = False) -> TilePlan:
    """Full-domain ``store`` -> ``tile_state`` (halo included).

    Copies, for every field in the persisted inventory, the horizontal
    window(s) the spec's gather segments name -- including the wraparound
    pieces a periodic halo needs -- at full vertical extent. Normally async
    on ``stream`` (the current stream when ``None``). The caller must order
    the subsequent ``dycore.step`` on the same
    stream or via an event.

    Returns the :class:`TilePlan` used, whose ``.nbytes`` is the exact
    payload moved -- useful for a bandwidth number that cannot be inflated by
    a transfer that silently did nothing.

    ``inventory_fn`` replaces :func:`inventory` as the way a store and a tile
    state are turned into ``{name: array}``.  A physics run passes
    ``physics_inventory.carrier_inventory``, which reaches ``state._scratch``
    and ``state.physics`` -- ``getattr`` over the contract names cannot.
    ``nz`` is required with that inventory, because it holds layered
    soil/snow fields whose leading axis is not vertical; see
    :func:`domain_extents`.
    """
    take = inventory_fn or inventory
    src = take(store, names)
    dst = take(tile_state, names)
    select = getattr(take, "select_transfers", None)
    if select is not None:
        select("gather", tile_state, src, dst, stream)
    plan = make_plan(src, dst, spec, "gather", allow_pageable=allow_pageable,
                     require_full_gather=require_full_gather, nz=nz, global_keys=global_keys)
    plan.execute(src, dst, stream, use_device_windows=use_device_windows, host_now=host_now)
    if "fields/lakemask" in dst:
        lake = getattr(getattr(tile_state, "physics", None), "lake", None)
        if lake is not None:
            # No device read here. Rebuild sparse work only on the compute
            # stream, after the caller's transfer event has completed.
            from gpuwm.core.lake import lake_cells
            lake.invalidate_columns(lake_cells(src, spec))
    return plan


def scatter_tile(tile_state, store, spec, stream=None, *,
                 allow_pageable: bool = False, names=None, inventory_fn=None,
                 nz: int | None = None, global_keys=(), domain_shape=None,
                 use_device_windows: bool = True) -> TilePlan:
    """``tile_state`` interior -> full-domain ``store``.

    The mirror of :func:`gather_tile`, driven by the spec's SCATTER segments,
    which name the halo-free interior on the tile side and where it lands on
    the domain side. Normally async on ``stream``. Returns the plan.
    ``inventory_fn`` and ``nz`` mean what they do in :func:`gather_tile`.
    """
    take = inventory_fn or inventory
    src = take(tile_state, names)
    dst = take(store, names)
    select = getattr(take, "select_transfers", None)
    if select is not None:
        select("scatter", tile_state, src, dst, stream)
    plan = make_plan(src, dst, spec, "scatter", allow_pageable=allow_pageable,
                     nz=nz, global_keys=global_keys, domain_shape=domain_shape)
    plan.execute(src, dst, stream, use_device_windows=use_device_windows)
    return plan


__all__ = [
    "HostStore", "KINDS", "PageableHostMemoryError", "SpecError", "TilePlan",
    "array_pointer", "build_plan", "classify", "domain_extents", "gather_tile",
    "inventory", "is_device_array", "is_pinned", "make_host_store", "make_plan",
    "pinned_copy", "pinned_empty", "pinned_empty_like", "scatter_tile",
    "segments_for", "serialized_attrs", "tile_shape_for",
]

"""Device-to-host copies of a deferred checkpoint through one pinned slab.

THE COST THIS REMOVES.  A deferred checkpoint (``write_tree_restart(...,
defer_publish=True)``) takes its host copy of every device array on the
stepping thread, through ``ndarray.get()``: a pageable, synchronous copy per
array.  Measured on a 300 x 300 x 49 member (172 arrays, 850 MiB, RTX 4090):
251 to 273 ms per checkpoint at 3.3 GB/s, with the host thread blocked for
all of it.  A pinned destination copies at about 26 GB/s and the copy is
asynchronous to the host.

HOW THE ORDER IS KEPT.  Each copy is enqueued on the stream the model runs
on (the current stream at the snapshot), so it starts after every kernel
already enqueued there -- the step that produced the state -- and every
kernel enqueued after it (the next step) starts after the copy.  That is the
order the synchronous ``get()`` gave, without the host waiting for it.  The
writer thread waits on the event recorded after the last copy before it
reads a byte (:meth:`StagedSnapshot.wait`).

WHAT IS STAGED.  Only a C-contiguous CuPy array on the current device with
at least one element.  Anything else (a host array, a Fortran-ordered or
strided view, an array on another card) takes the original
``_owned_host`` route, unchanged, so the archive holds exactly the arrays,
shapes, dtypes and memory order the synchronous writer gives.

THE SLAB.  One pinned allocation per checkpoint member, carved into
256-byte-aligned views.  It comes from CuPy's pinned memory pool, so the
next checkpoint of the same domain, which needs the same size, reuses it
instead of page-locking 850 MiB again.  At most one generation is in flight
(the checkpoint publisher waits for the previous one first), so at most one
slab per domain is held. If that allocation is refused, keep whole fields
together in smaller slabs and copy any remaining fields synchronously.
No partially enqueued transfer is retried.

``GPUWM_CHECKPOINT_PINNED=0`` takes the synchronous route for every array.
"""

from __future__ import annotations

import errno
import os
import sys
import threading

import numpy as np

#: Environment switch.  Default on.
ENV = "GPUWM_CHECKPOINT_PINNED"

_ALIGN = 256
_warning_lock = threading.Lock()
_warned = False


def warn_fallback(reason: str) -> None:
    """One diagnostic per process, including when the refusal recurs every frame."""
    global _warned
    with _warning_lock:
        if not _warned:
            print("gpuwm: " + reason, file=sys.stderr, flush=True)
            _warned = True


def allocation_refused(error, cp) -> bool:
    """Do not hide a delayed CUDA execution error at an allocation boundary."""
    if isinstance(error, MemoryError):
        return True
    if isinstance(error, OSError):
        return error.errno == errno.ENOMEM
    runtime = getattr(getattr(cp, "cuda", None), "runtime", None)
    return (isinstance(error, getattr(runtime, "CUDARuntimeError", ()))
            and error.status == 2)  # cudaErrorMemoryAllocation


def _pinned_views(cp, eligible, reserved=None):
    """Allocate before launching DMA. Each returned array owns its slab via base.

    Back off to the next lower power of two, at most 256 MiB, down to 4
    MiB. Keep fields contiguous for the writers. A field larger than the
    current limit uses ordinary memory, as does the tail if pins run out.
    """
    sizes = {k: -(-int(a.nbytes) // _ALIGN) * _ALIGN for k, a in eligible.items()}
    keys = list(sizes)
    limit = sum(sizes.values())
    first = 0
    hosts = {}
    if reserved is not None:
        raw = reserved.data
        offset = 0
        for key, a in eligible.items():
            if offset + a.nbytes > raw.nbytes:
                break
            hosts[key] = raw[offset:offset + a.nbytes].view(a.dtype).reshape(a.shape)
            first += 1
            offset += sizes[key]
        limit -= offset
    while first < len(keys):
        if sizes[keys[first]] > limit:
            first += 1
            continue
        end = first
        size = 0
        while end < len(keys) and size + sizes[keys[end]] <= limit:
            size += sizes[keys[end]]
            end += 1
        try:
            # A single overflow field needs no trailing alignment bytes.
            slab = cp.cuda.alloc_pinned_memory(
                int(eligible[keys[first]].nbytes) if end == first + 1 else size)
        except Exception as exc:
            if not allocation_refused(exc, cp):
                raise
            warn_fallback("Could not lock snapshot memory. Using smaller blocks "
                          "or ordinary memory, which can slow output and pause stepping.")
            if size <= 4 << 20:
                # One field may still fit if the aggregate did not.
                for key in keys[first:]:
                    a = eligible[key]
                    try:
                        part = cp.cuda.alloc_pinned_memory(int(a.nbytes))
                    except Exception as error:
                        if not allocation_refused(error, cp):
                            raise
                        continue
                    hosts[key] = np.frombuffer(part, a.dtype, count=a.size).reshape(a.shape)
                break
            limit = min(256 << 20, 1 << ((size - 1).bit_length() - 1))
            continue
        raw = np.frombuffer(slab, dtype=np.uint8)
        offset = 0
        for key in keys[first:end]:
            a = eligible[key]
            hosts[key] = raw[offset:offset + int(a.nbytes)].view(a.dtype).reshape(a.shape)
            offset += sizes[key]
        first = end
    return hosts


def enabled() -> bool:
    return os.environ.get(ENV, "1").strip().lower() not in (
        "0", "false", "off", "no")


def _cupy():
    try:
        import cupy as cp
    except Exception:  # noqa: BLE001 - no CuPy, nothing to stage
        return None
    return cp


class StagedSnapshot:
    """The pinned host copies of one checkpoint member's device arrays."""

    def __init__(self, *, reserved=None):
        # A single producer can supply an already touched, reusable host
        # buffer. Its previous writer must be joined before reuse.
        self._reserved = reserved
        self._done = None
        self._holds: list = []
        self.staged_bytes = 0
        self.staged_arrays = 0
        self.fallback_arrays = 0

    def stage(self, manifest, owned_host):
        """``{key: host array}`` for ``manifest``, in its sorted key order.

        Device arrays that qualify are copied into the slab asynchronously
        on the current stream; every other value goes through
        ``owned_host`` exactly as the synchronous writer does.
        """
        cp = _cupy()
        keys = sorted(manifest)
        eligible = {}
        if cp is not None and enabled():
            candidates = {key: manifest[key] for key in keys
                          if isinstance(manifest[key], cp.ndarray)
                          and manifest[key].size > 0
                          and manifest[key].flags.c_contiguous}
            if candidates:
                # A device array exists, so a device answers.
                device_id = int(cp.cuda.Device().id)
                eligible = {key: value for key, value in candidates.items()
                            if int(value.device.id) == device_id}
        hosts = _pinned_views(cp, eligible, self._reserved) if eligible else {}
        if hosts:
            stream = cp.cuda.get_current_stream()
            # A stop can interrupt a batch before its event is recorded.
            # Do not return its pinned slab to the pool while DMA is live.
            try:
                for key, view in hosts.items():
                    reserved = self._reserved
                    blocking = (reserved is not None and not reserved.pinned
                                and np.shares_memory(reserved.data, view))
                    eligible[key].get(out=view, stream=stream, blocking=blocking)
                done = cp.cuda.Event()
                done.record(stream)
            except BaseException:
                stream.synchronize()
                raise
            self._done = done
            # The slab and the device arrays stay referenced until the copy
            # has completed and the archive has been written.
            self._holds = [hosts, tuple(eligible[k] for k in hosts)]
            self.staged_bytes = sum(v.nbytes for v in hosts.values())
            self.staged_arrays = len(hosts)
        out = {}
        try:
            for key in keys:
                if key in hosts:
                    out[key] = hosts[key]
                elif key in eligible:
                    # A blocking copy into a normal NumPy array needs no other
                    # pin. If the host cannot supply that destination either,
                    # let the original owning copier choose its representation.
                    a = eligible[key]
                    try:
                        dst = np.empty(a.shape, dtype=a.dtype)
                    except MemoryError:
                        dst = None
                    if dst is None:
                        out[key] = owned_host(a)
                    else:
                        a.get(out=dst, stream=cp.cuda.get_current_stream(), blocking=True)
                        out[key] = dst
                    self.fallback_arrays += 1
                else:
                    out[key] = owned_host(manifest[key])
                    self.fallback_arrays += 1
        except BaseException:
            # The slab must not return to the pool while copies still land.
            self.release()
            raise
        return out

    def wait(self) -> None:
        """Block until every staged copy has landed in the slab."""
        done, self._done = self._done, None
        if done is not None:
            done.synchronize()
        # The device arrays may go now; the slab stays with the host views.
        if self._holds:
            self._holds = [self._holds[0]]

    def release(self) -> None:
        """Drop the slab (after the archive is written, or when abandoned)."""
        done, self._done = self._done, None
        if done is not None:
            done.synchronize()
        self._holds = []


__all__ = ["ENV", "StagedSnapshot", "enabled"]

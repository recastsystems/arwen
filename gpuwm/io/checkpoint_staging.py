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
    from gpuwm.core.optional_pinned import lock_bytes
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
            slab = lock_bytes(
                cp, int(eligible[keys[first]].nbytes) if end == first + 1 else size)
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
                        part = lock_bytes(cp, a.nbytes)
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


def _views_on_disk(eligible, folder):
    """Host arrays for ``eligible`` in a file without a name in ``folder``, or None where it cannot be made.

    The system writes such pages out and takes their memory back; it cannot
    do that with an ordinary array, and ends the program instead.
    """
    import mmap
    import tempfile
    total = sum(-(-int(a.nbytes) // _ALIGN) * _ALIGN for a in eligible.values())
    try:
        os.makedirs(folder, exist_ok=True)
        with tempfile.TemporaryFile(dir=folder) as file:
            if hasattr(os, "posix_fallocate"):      # a full disk says so here, not at a write into the pages
                os.posix_fallocate(file.fileno(), 0, total)
            else:
                file.truncate(total)
            raw = np.frombuffer(mmap.mmap(file.fileno(), total), dtype=np.uint8)
    except (OSError, ValueError) as error:
        warn_fallback(f"No room for a checkpoint's copy in {folder} ({error}).")
        return None
    views, offset = {}, 0
    for key, a in eligible.items():
        views[key] = raw[offset:offset + int(a.nbytes)].view(a.dtype).reshape(a.shape)
        offset += -(-int(a.nbytes) // _ALIGN) * _ALIGN
    return views


def enabled() -> bool:
    return os.environ.get(ENV, "1").strip().lower() not in (
        "0", "false", "off", "no")


def staged_bytes(arrays) -> int:
    """Slab bytes :meth:`StagedSnapshot.stage` takes for these device arrays."""
    cp = _cupy()
    if cp is None or not enabled():
        return 0
    return sum(-(-int(a.nbytes) // _ALIGN) * _ALIGN for a in arrays
               if isinstance(a, cp.ndarray) and a.size > 0
               and a.flags.c_contiguous)


class SlabReserve:
    """One domain's slab, page-locked on a thread before it is first needed.

    Locking a slab is a cost of its first use only (CuPy's pool keeps it
    afterwards), and that use stood between two steps: 0.95 s for the 0.4 GB
    of a 160 x 160 nest on a busy host.  Started after the first step, it is
    ready long before the first checkpoint; one that comes sooner waits for
    the rest of it.  One snapshot holds it at a time, and a second one, or
    a reserve the host refused, takes CuPy's pool as before.
    """

    def __init__(self, size: int, device: int):
        self._buffer = None
        self._lent = False
        self._lock = threading.Lock()

        def allocate():
            from gpuwm.io.child_buffer import HostBuffer
            try:
                buffer = HostBuffer.allocate(int(size), int(device))
            except Exception as error:  # noqa: BLE001 - a reserve, never a run's failure
                warn_fallback("Could not reserve checkpoint memory "
                              f"({type(error).__name__}: {error}).")
                return
            if buffer is not None and buffer.pinned:
                self._buffer = buffer

        self._thread = threading.Thread(
            target=allocate, name="gpuwm-checkpoint-memory", daemon=True)
        self._thread.start()

    @classmethod
    def beside_the_steps(cls, size: int):
        """A reserve of ``size`` bytes, or ``None`` where it does not apply."""
        cp = _cupy()
        if (not size or cp is None or sys.platform != "linux"
                or getattr(cp.cuda.runtime, "is_hip", False)):
            return None
        from gpuwm.core.build_spill import available_host_bytes
        if size > available_host_bytes() // 2:
            return None
        return cls(size, int(cp.cuda.Device().id))

    def take(self):
        self._thread.join()
        with self._lock:
            if self._lent or self._buffer is None:
                return None
            self._lent = True
            return self._buffer

    def give_back(self) -> None:
        with self._lock:
            self._lent = False


def _cupy():
    try:
        import cupy as cp
    except Exception:  # noqa: BLE001 - no CuPy, nothing to stage
        return None
    return cp


def _let_go_when_landed(done, arrays: list):
    """Drop ``arrays`` once their copies have landed, whatever the writer is busy with.

    The writer first waits for the history frames queued before the
    checkpoint. The steps meanwhile replace some of the copied arrays, and
    the old ones stayed on the card beside the new ones: 186 MiB, from the
    next radiation call on 310, for about 30 steps of 450 x 369 x 49.
    """
    def run():
        try:
            done.synchronize()
        except Exception:  # noqa: BLE001 - the writer waits for the same event and reports it
            return
        arrays.clear()

    thread = threading.Thread(target=run, name="gpuwm-checkpoint-landed", daemon=True)
    try:
        thread.start()
    except RuntimeError:  # no thread to spare: the writer lets them go
        return None
    return thread


class StagedSnapshot:
    """The pinned host copies of one checkpoint member's device arrays."""

    def __init__(self, *, reserved=None, slab: SlabReserve | None = None):
        # A single producer can supply an already touched, reusable host
        # buffer. Its previous writer must be joined before reuse.
        # ``slab`` is a domain's own, given back when the archive is written.
        self._slab = slab
        self._reserved = reserved
        self._done = None
        #: Where the copies go when system memory has no room for them: the
        #: checkpoint's own folder (``prepare_restart`` names it).
        self.folder = None
        self._holds: list = []
        self._arrays: list = []
        self._landing = None
        self.staged_bytes = 0
        self.staged_arrays = 0
        self.staged_keys = ()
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
        if eligible and self._slab is not None and self._reserved is None:
            self._reserved = self._slab.take()
            if self._reserved is None:
                self._slab = None
        on_disk = self._beside_the_checkpoint(cp, eligible)
        hosts = _pinned_views(cp, eligible, self._reserved) if eligible and not on_disk else {}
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
            # The slab stays referenced until the archive has been written,
            # the device arrays until the copy has completed.
            self._holds = [hosts]
            self._arrays = [eligible[k] for k in hosts]
            self._landing = _let_go_when_landed(done, self._arrays)
            self.staged_bytes = sum(v.nbytes for v in hosts.values())
            self.staged_arrays = len(hosts)
            self.staged_keys = tuple(hosts)
        out = {}
        try:
            for key in keys:
                if key in hosts:
                    out[key] = hosts[key]
                elif key in on_disk:
                    eligible[key].get(out=on_disk[key], stream=cp.cuda.get_current_stream(), blocking=True)
                    out[key] = on_disk[key]
                    self.fallback_arrays += 1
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

    def _beside_the_checkpoint(self, cp, eligible) -> dict:
        """Views of a file in :attr:`folder` when these arrays do not fit into system memory, else nothing.

        THE BREAKAGE: a forecast that filled the memory of its computer was
        ended by the system at a checkpoint, with the steps all done.
        """
        if not eligible or self.folder is None or self._reserved is not None or sys.platform != "linux":
            return {}
        from gpuwm.core.optional_pinned import free_idle, room
        need = sum(-(-int(a.nbytes) // _ALIGN) * _ALIGN for a in eligible.values())
        if need <= room():
            return {}
        free_idle(cp)
        have = room()
        if need <= have:
            return {}
        views = _views_on_disk(eligible, self.folder)
        if views:
            print(f"note: checkpoint: its {need / 2**30:.1f} GiB go by way of a file in its folder, which takes longer: "
                  f"system memory has {max(0, have) / 2**30:.1f} GiB for them", file=sys.stderr, flush=True)
        return views or {}

    def wait(self) -> None:
        """Block until every staged copy has landed in the slab."""
        done, self._done = self._done, None
        if done is not None:
            done.synchronize()
        # The device arrays may go now; the slab stays with the host views.
        self._let_go()

    def _let_go(self) -> None:
        self._arrays.clear()
        landing, self._landing = self._landing, None
        if landing is not None:
            landing.join()

    def release(self) -> None:
        """Drop the slab (after the archive is written, or when abandoned)."""
        done, self._done = self._done, None
        if done is not None:
            done.synchronize()
        self._let_go()
        self._holds = []
        slab, self._slab = self._slab, None
        if slab is not None and self._reserved is not None:
            self._reserved = None
            slab.give_back()


__all__ = ["ENV", "SlabReserve", "StagedSnapshot", "enabled", "staged_bytes"]

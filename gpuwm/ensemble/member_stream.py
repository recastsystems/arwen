"""Owned CUDA scopes for concurrent ordinary ensemble members.

Each scope has one stream and allocator. The ordinary model retains every
physics, nest and clock operation; this scope changes only their CUDA queue
and allocation owner. Stream-local physics caches are retired when the queue
has completed, so a finished member cannot retain another wave's scratch.
"""
from __future__ import annotations

from contextlib import contextmanager
from operator import index
import sys
import gc
import threading
import time
from types import ModuleType

from gpuwm.core.cfl_member import member_cfl_scope
from gpuwm.core.kept_on_card import RELEASERS as _STREAM_LOCAL_RELEASERS


#: The members running now, by device.
_RUNNING: dict[int, list] = {}
_RUNNING_LOCK = threading.Lock()
#: How long an allocation waits for the other members of its card before it fails. Members take their call-peak
#: arrays (radiation, a history frame) at different moments and give them back within a step.
ROOM_WAIT_SECONDS = 60.0
ROOM_POLL_SECONDS = 0.1


def _nonnegative(value, label):
    if isinstance(value, bool):
        raise TypeError(f"{label} must be an integer")
    value = index(value)
    if value < 0:
        raise ValueError(f"{label} must be nonnegative")
    return value


class MemberCudaScope:
    """One ordinary member's private queue and measured allocation owner."""

    def __init__(self, *, device_id, member_id, stream, pool, array_module=None):
        self.device_id = device_id
        self.member_id = member_id
        self.stream = stream
        self.pool = pool
        self._release = None
        self._live_peak = 0
        self._reserved_peak = 0
        self._array_module = array_module
        #: Allocations that found room only in blocks other members held unused, and the seconds waited for it.
        self._borrowed = 0
        self._waited_seconds = 0.0

    def _others(self):
        with _RUNNING_LOCK:
            return [member for member in _RUNNING.get(self.device_id, ()) if member is not self]

    def _malloc_beside(self, size, error):
        """Allocate on a full card: take back what the other members' pools hold unused, then wait for a step.

        THE BREAKAGE THIS PREVENTS: a private pool that finds no room returns only its own unused blocks to the
        driver, so one member failed the whole ensemble while its neighbours held gigabytes nobody was using.
        """
        default = getattr(self._array_module, "get_default_memory_pool", None)
        started = time.monotonic()
        while True:
            others = self._others()
            if default is not None:
                default().free_all_blocks()
            for member in others:
                member.pool.free_all_blocks()
            try:
                pointer = self.pool.malloc(size)
            except type(error):
                if not others or time.monotonic() - started >= ROOM_WAIT_SECONDS:
                    raise error
                time.sleep(ROOM_POLL_SECONDS)
                continue
            self._borrowed += 1
            self._waited_seconds += time.monotonic() - started
            return pointer

    def give_back_unused(self):
        """What this member's pool, and those of the others on its card, hold unused goes back to the driver.

        For a member that begins again in the same scope.  THE BREAKAGE THIS PREVENTS: the arrays of its first attempt were
        free, but in this pool, and the check before a forecast counts the driver's free bytes and the default pool's.  With
        two members on a 16 GB card it read 4.00 GiB free where 4.81 GiB were asked for, and the member was lost.
        """
        self.stream.synchronize()
        self.pool.free_all_blocks()
        for member in self._others():
            member.pool.free_all_blocks()

    def malloc(self, size):
        try:
            pointer = self.pool.malloc(size)
        except Exception as error:
            if type(error).__name__ != "OutOfMemoryError":
                raise
            pointer = self._malloc_beside(size, error)
        self._live_peak = max(self._live_peak, int(self.pool.used_bytes()))
        self._reserved_peak = max(self._reserved_peak, int(self.pool.total_bytes()))
        return pointer

    def receipt(self):
        result = {
            "backend": "ordinary_member_cuda_stream",
            "member_id": self.member_id,
            "device_id": self.device_id,
            "stream_ptr": int(self.stream.ptr),
            "stream_priority": int(self.stream.priority),
            "allocator": "member_owned_memory_pool",
            "model_operation_policy": "unchanged_ordinary_member_operations",
            "pool_live_peak_bytes": self._live_peak,
            "pool_reserved_peak_bytes": self._reserved_peak,
            "pool_peak_sampling": "after_every_successful_member_allocation",
        }
        if self._borrowed:
            result.update(allocations_beside_other_members=self._borrowed,
                          allocation_wait_seconds=round(self._waited_seconds, 3))
        if self._release is not None:
            result.update(self._release)
        return result


@contextmanager
def member_cuda_scope(*, device_id, member_id, array_module=None):
    """Run a member on an independent stream without global allocator edits.

    CUDA device and stream selection and ``using_allocator`` are scoped to
    the worker thread. The member must finish using its model before leaving
    this scope. Cleanup synchronizes this queue before releasing its cached
    RUC scratch and the unused blocks of this pool. Immutable shared tables
    remain owned by their existing event-ordered caches.
    """
    device_id = _nonnegative(device_id, "device_id")
    member_id = _nonnegative(member_id, "member_id")
    if array_module is None:
        import cupy as array_module
    cuda = array_module.cuda
    with cuda.Device(device_id):
        # CUDA clamps an out-of-range negative priority to the highest
        # supported priority. Product replay owns the lowest priority.
        stream = cuda.Stream(non_blocking=True, priority=-(1 << 31))
        pool = cuda.MemoryPool()
        owned = MemberCudaScope(device_id=device_id, member_id=member_id,
                                stream=stream, pool=pool, array_module=array_module)
        with member_cfl_scope() as cfl_owner, stream, cuda.using_allocator(owned.malloc):
            failure = None
            with _RUNNING_LOCK:
                _RUNNING.setdefault(device_id, []).append(owned)
            try:
                yield owned
            except BaseException as error:
                failure = error
                raise
            finally:
                with _RUNNING_LOCK:
                    _RUNNING[device_id].remove(owned)
                try:
                    stream.synchronize()
                    before_live, before_reserved = int(pool.used_bytes()), int(pool.total_bytes())
                    # Do not import the GPU physics stack just for an unused
                    # scheme, or let a simulated CUDA backend retire a real
                    # runtime's buffers in CPU ownership checks.
                    retired = {}
                    for module_name, entry in _STREAM_LOCAL_RELEASERS:
                        module = sys.modules.get(module_name)
                        if (isinstance(module, ModuleType)
                                and sys.modules.get("cupy") is not array_module):
                            continue
                        if module is not None:
                            retired[module_name] = getattr(module, entry)(
                                device_id=device_id, stream=stream)
                    for bank in cfl_owner.banks.values():
                        bank.clear()
                    gc.collect()
                    pool.free_all_blocks()
                    owned._release = {
                        "stream_synchronized": True,
                        "pool_live_before_release_bytes": before_live,
                        "pool_reserved_before_release_bytes": before_reserved,
                        "pool_live_after_release_bytes": int(pool.used_bytes()),
                        "pool_reserved_after_release_bytes": int(pool.total_bytes()),
                        "retired_ruc_cache_entries": retired.get("gpuwm.core.ruc_gpu", {}),
                        "retired_physics_cache_entries": retired,
                        "adaptive_cfl_ownership": "independent_member_context",
                    }
                except BaseException as cleanup_error:
                    if failure is None:
                        raise
                    failure.add_note(f"member CUDA cleanup also failed: {type(cleanup_error).__name__}: {cleanup_error}")


def give_back_unused(array_module=None) -> None:
    """:meth:`MemberCudaScope.give_back_unused` of the member this thread runs; nothing outside of one."""

    get_allocator = getattr(getattr(array_module, "cuda", None), "get_allocator", None)
    owner = None if get_allocator is None else getattr(get_allocator(), "__self__", None)
    if isinstance(owner, MemberCudaScope):
        owner.give_back_unused()


__all__ = ["MemberCudaScope", "give_back_unused", "member_cuda_scope"]

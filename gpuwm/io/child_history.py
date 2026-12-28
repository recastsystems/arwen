"""A single owned history snapshot between the child solver and its writer."""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import errno
import os
from pathlib import Path
from typing import Callable
import sys

import numpy as np

from gpuwm.io.checkpoint_staging import StagedSnapshot, warn_fallback


@dataclass(frozen=True)
class HistoryFile:
    path: Path
    stamp: str
    options: dict
    published: Callable[[], None] | None = None

    def __call__(self, fields, *, consumed=None):
        write_file(self.path, self.stamp, self.options, fields, consumed=consumed)
        # The consumer fence only releases the borrowed arrays. Publication
        # follows validation and close, outside the NetCDF session. An
        # exception from either operation must suppress the ready notice.
        if self.published is not None:
            self.published()


def write_file(path, stamp, options, fields, *, consumed=None):
    """The sole file backend for both synchronous and queued child frames.

    Signal consumed only once the writer no longer reads borrowed inputs.
    Return only after validation and publication. Propagate the underlying
    exception on failure so neither the receipt nor a restart can land.
    """
    from gpuwm.io.netcdf_serialization import netcdf4_session
    from gpuwm.io.wrfout import WrfoutWriter

    path.parent.mkdir(parents=True, exist_ok=True)
    with netcdf4_session(), WrfoutWriter(path, **options) as writer:
        writer.write_frame(stamp, fields)
        # The native write_record copies borrowed bytes before returning.
        # No input is read by close(), validation or publication.
        if consumed is not None:
            consumed.set_result(None)


def _writer_priority():
    # On Linux nice affects the calling thread only. Keep the parent
    # interval producer and CUDA launcher ahead of the Python writer and
    # its native compression threads when cores are busy.
    if sys.platform == "linux":
        try:
            os.nice(10)
        except OSError:
            pass  # Scheduling policy is optional.


def _copy(value):
    if hasattr(value, "get"):
        return value.get()
    return np.array(value, copy=True, order="C")


def _mem_available_bytes() -> int:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def _resource_refusal(exc):
    if (isinstance(exc, MemoryError)
            or isinstance(exc, OSError) and exc.errno in (errno.ENOMEM, errno.EAGAIN)
            or isinstance(exc, RuntimeError) and str(exc) == "can't start new thread"):
        warn_fallback("Could not allocate memory or workers for history staging. "
                      "Waiting for the writer can pause stepping.")
        return True
    return False


def _snapshot_host_fields(fields, *, workspace=None):
    try:
        return _parallel_snapshot(fields, workspace=workspace)
    except (MemoryError, OSError, RuntimeError) as exc:
        if not _resource_refusal(exc):
            raise
    # Release the exception and all partial owned arrays before retrying.
    return None


def _parallel_snapshot(fields, *, workspace=None) -> dict | None:
    """Copy a host-resident frame dict into owned C-contiguous arrays in parallel.

    Returns ``None`` if any entry is a device array, if async host snapshotting
    is disabled, or if host RAM lacks comfortable headroom for one copy.
    """
    if os.environ.get("GPUWM_ASYNC_HOST_HISTORY", "1").strip().lower() in (
        "0", "false", "off", "no"
    ):
        return None
    if any(hasattr(v, "get") for v in fields.values()):
        return None
    if workspace is not None:
        from gpuwm.io.child_store_frame import copy_rows
        return copy_rows(fields, workspace)
    total = sum(int(v.nbytes) for v in fields.values() if isinstance(v, np.ndarray))
    avail = _mem_available_bytes()
    if total > 0 and avail and avail < max(2 * total + 4 * 1024**3, 6 * 1024**3):
        return None

    order = tuple(fields)
    large = []
    out = {}
    for name in order:
        v = fields[name]
        if isinstance(v, np.ndarray) and v.nbytes >= 262144:
            large.append((name, v))
        else:
            out[name] = _copy(v)

    if large:
        nworkers = min(4, len(large), os.cpu_count() or 1)
        if nworkers <= 1:
            for name, v in large:
                dst = np.empty(v.shape, dtype=v.dtype, order="C")
                np.copyto(dst, v, casting="no")
                out[name] = dst
        else:
            def _copy_one(item):
                name, v = item
                dst = np.empty(v.shape, dtype=v.dtype, order="C")
                np.copyto(dst, v, casting="no")
                return name, dst
            with ThreadPoolExecutor(max_workers=nworkers, thread_name_prefix="hist-copy") as ex:
                for name, dst in ex.map(_copy_one, large):
                    out[name] = dst
    return {name: out[name] for name in order}


class ChildHistory:
    """One history frame in flight beside at most one checkpoint.

    The solver enqueues downloads on its own stream before resetting
    accumulators. The worker owns the pinned views through validation and
    atomic publication. No extra device staging allocation is required.
    Only the stepping thread calls progress observers.
    """

    def __init__(self):
        try:
            self._pool = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="child-history",
                initializer=_writer_priority)
        except (MemoryError, OSError, RuntimeError) as exc:
            if not _resource_refusal(exc):
                raise
            self._pool = None
        self._pending = None
        self._reserve = None
        self._restart = None
        self._store_copy = None

    def _reserve_buffer(self, prepare, *args):
        if self._pool is None:
            return None
        try:
            return self._pool.submit(prepare, *args)
        except (MemoryError, OSError, RuntimeError) as exc:
            if not _resource_refusal(exc):
                raise
            return None

    def prepare_download(self, cfg, selection):
        """Warm the first resumed frame while the solver runs.

        A cold start already primes the CuPy pool at analysis time. A
        resumed child has no such frame. Reuse the writer's idle thread
        and only provision a large, selected inventory that fits in RAM.
        """
        from gpuwm.core.build_spill import available_host_bytes
        from gpuwm.io.checkpoint_staging import enabled
        from gpuwm.io.history_layout import history_frame_bytes

        if not enabled() or sys.platform != "linux":
            return
        size = history_frame_bytes(cfg, selection)
        if size < 1 << 30 or size > available_host_bytes() // 3:
            return
        import cupy as cp
        if not cp.cuda.runtime.is_hip:
            from gpuwm.io.child_buffer import HostBuffer
            self._reserve = self._reserve_buffer(
                HostBuffer.allocate, size, int(cp.cuda.Device().id))

    def prepare_checkpoint(self, cfg):
        """Pre-touch independent storage for one in-flight intermediate set."""
        from gpuwm.core.build_spill import available_host_bytes
        from gpuwm.io.checkpoint_staging import enabled

        if not enabled() or sys.platform != "linux":
            return
        # Observed MP18 set: 6,189,146,880 bytes over 21,578,130 cells
        # including member padding. This is only a reservation. The real
        # manifest is always measured at submission and can exceed it.
        size = 288 * int(cfg.nx) * int(cfg.ny) * int(cfg.nz)
        if size > available_host_bytes() // 2:
            return
        import cupy as cp
        if not cp.cuda.runtime.is_hip:
            from gpuwm.io.child_buffer import HostBuffer
            self._restart = self._reserve_buffer(
                HostBuffer.allocate, size, int(cp.cuda.Device().id))

    def prepare_store_checkpoint(self, stepper):
        from gpuwm.core.build_spill import available_host_bytes
        from gpuwm.io.child_store_checkpoint import reservation_size
        from gpuwm.io.child_buffer import HostBuffer

        if sys.platform != "linux":
            return
        size = reservation_size(stepper)
        if size and size < available_host_bytes() // 3:
            self._restart = self._reserve_buffer(HostBuffer.ordinary, size)

    def take_store_checkpoint(self, *, last):
        reserve = self.checkpoint_buffer()
        if last:
            # The payload's NumPy views retain the entire private mapping
            # until the publisher has finished. No future set will use it.
            self._restart = None
        return reserve

    def checkpoint_buffer(self):
        return self._restart.result() if self._restart is not None else None

    def prepare_store(self, cfg, selection):
        """Pre-touch the ordinary host snapshot once, without any pin."""
        from gpuwm.core.build_spill import available_host_bytes
        from gpuwm.io.history_layout import history_frame_bytes
        if os.environ.get("GPUWM_ASYNC_HOST_HISTORY", "1").strip().lower() in (
                "0", "false", "off", "no"):
            return
        size = history_frame_bytes(cfg, selection)
        if size > available_host_bytes() // 3:
            return

        def touch():
            import mmap
            try:
                buffer = np.empty(size, dtype=np.uint8)
                buffer[::mmap.PAGESIZE].fill(0)
                return buffer
            except MemoryError:
                return None

        self._store_copy = self._reserve_buffer(touch)

    def freeze_store(self, stepper, cfg, refl, selection):
        if self._store_copy is None:
            return None
        self.wait()
        buffer = self._store_copy.result()
        if buffer is None:
            return None
        from gpuwm.io.child_store_frame import freeze_frame
        try:
            return freeze_frame(stepper, cfg, refl, buffer, selection)
        except MemoryError:
            return None

    def submit_frozen(self, publish, landed):
        self.wait()
        self._enqueue(publish, landed)

    def _enqueue(self, publish, landed):
        if self._pool is not None:
            # submit can queue work before raising on thread creation.
            # Cancel that claim before taking ownership on this thread.
            claim = Future()

            def once():
                if claim.set_running_or_notify_cancel():
                    try:
                        publish()
                    except BaseException as error:
                        claim.set_exception(error)
                    else:
                        claim.set_result(None)

            try:
                self._pool.submit(once)
            except (MemoryError, OSError, RuntimeError) as exc:
                if not _resource_refusal(exc):
                    raise
                synchronous = claim.cancel()
            else:
                synchronous = False
            if not synchronous:
                self._pending = claim, landed
                return
        # Use the same completion gate for a checkpoint beside this frame.
        finished = Future()
        publish()
        finished.set_result(None)
        self._pending = finished, landed

    def __enter__(self):
        return self

    def __exit__(self, exc_type, error, traceback):
        try:
            self.wait()
        except BaseException as publication_error:
            if error is None:
                error = publication_error
                raise
            # Keep the stop or model error that is already being handled.
            if publication_error is not error and hasattr(error, "add_note"):
                error.add_note(f"History publication also failed: {publication_error}")
        finally:
            if self._pool is not None:
                self._pool.shutdown(wait=True)
            self._store_copy = None
            # On a failure the checkpoint worker can still own its DMA
            # batch. Drop our reference only. The last owner releases it.
            restart, self._restart = self._restart, None
            if error is None and restart is not None and restart.exception() is None:
                buffer = restart.result()
                if buffer is not None:
                    buffer.close()
            if self._reserve is not None and self._reserve.exception() is None:
                buffer = self._reserve.result()
                self._reserve = None
                if buffer is not None:
                    try:
                        buffer.close()
                    except BaseException as cleanup:
                        if error is None:
                            raise
                        if hasattr(error, "add_note"):
                            error.add_note(f"History buffer cleanup also failed: {cleanup}")

    def poll(self):
        if self._pending is not None and self._pending[0].done():
            self.wait()

    def wait(self):
        if self._pending is None:
            return
        future, landed = self._pending
        future.result()
        self._pending = None
        landed()

    def submit_host_snapshot(self, fields, write, landed) -> bool:
        """Snapshot borrowed host-store views in parallel and write asynchronously.

        Returns True if the snapshot was taken and queued (releasing the caller
        immediately so accumulator resets and checkpoint serialization overlap
        the entire NetCDF4 write), or False if RAM headroom is tight or host
        snapshotting is disabled (caller should fall back to ``submit_store``).
        """
        self.wait()
        try:
            if self._store_copy is None:
                owned = _snapshot_host_fields(fields)
            else:
                copy = self._store_copy.result()
                owned = (None if copy is None else
                         _snapshot_host_fields(fields, workspace=copy))
        except MemoryError:
            return False
        if owned is None:
            return False

        def publish_owned():
            try:
                write(owned)
            finally:
                owned.clear()

        self._enqueue(publish_owned, landed)
        return True

    def submit_store(self, fields, write, landed):
        """A checkpoint will guard the next sweep. Wait only for ingestion.

        A host frame borrows live store views. The caller must not even
        reset an accumulator until the writer has consumed its input. It
        can then prepare a restart while the last chunks are compressed.
        """

        self.wait()
        consumed = Future()

        def publish():
            try:
                write(fields, consumed=consumed)
            except BaseException as error:
                if not consumed.done():
                    consumed.set_exception(error)
                raise

        self._enqueue(publish, landed)
        consumed.result()

    def after_history(self, publish):
        """Fence a fully owned checkpoint against its own history generation.

        Capture the future on the solver thread. A later poll can consume
        it or start a different frame while the checkpoint thread runs.
        Progress callbacks still belong to poll/wait on the solver.
        """
        if self._pending is None:
            return publish
        frame, _ = self._pending

        def ordered():
            try:
                frame.result()
            except BaseException:
                # prepare_restart's abandoned batch can still own DMA.
                release = getattr(publish, "release", None)
                if release is not None:
                    release()
                raise
            return publish()

        return ordered

    def beside_checkpoint(self, path, prepare):
        """Make a streamed checkpoint visible only after its history.

        A borrowed store requires a fence before the next sweep. An
        independent snapshot can publish alongside it. Both use the
        same private sibling and durable final promotion.
        """
        from gpuwm.supervisor import (_fsync_directory, replace_file_with_retry,
                                      unique_temp_path)

        # Retiring an older checkpoint can already have acknowledged
        # this frame via poll(). In that case it is durable and successful.
        frame = self._pending[0] if self._pending is not None else None
        private = unique_temp_path(path, hidden=True)
        write, deferrable = prepare(private)

        def publish():
            try:
                write()
                if frame is not None:
                    frame.result()
                replace_file_with_retry(private, path)
                _fsync_directory(path.parent)
                return path
            finally:
                private.unlink(missing_ok=True)

        return publish, deferrable

    def submit(self, fields, write, landed):
        self.wait()
        if not any(hasattr(a, "get") for a in fields.values()):
            if not self.submit_host_snapshot(fields, write, landed):
                # No spare host copy. Consume live rows on this thread
                # before any accumulator reset or the next sweep.
                write(fields)
                landed()
            return
        # A stop can land after the last download was queued but before
        # its event was saved or transferred to the writer. Keep the
        # producer stream until that handoff succeeds. On failure, drain
        # before __exit__ can unregister the reusable destination.
        from gpuwm.io.checkpoint_staging import _cupy

        cp = _cupy()
        stream = (cp.cuda.get_current_stream() if cp is not None and any(
            isinstance(a, cp.ndarray) for a in fields.values()) else None)
        try:
            self._submit_device(fields, write, landed)
        except BaseException as error:
            if stream is not None:
                try:
                    stream.synchronize()
                except BaseException as cleanup:
                    if hasattr(error, "add_note"):
                        error.add_note(f"History download fence also failed: {cleanup}")
            raise

    def _submit_device(self, fields, write, landed):
        stage = StagedSnapshot(reserved=(
            None if self._reserve is None else self._reserve.result()))
        order = tuple(fields)
        try:
            hosts = stage.stage(fields, _copy)
        except MemoryError:
            # Leave the exception scope before retrying. Its traceback can
            # otherwise retain the entire failed snapshot.
            stage.release()
            hosts = None
        if hosts is None:
            warn_fallback("Could not copy the history snapshot. Writing it "
                          "before the next step, which pauses the forecast.")
            # The caller still owns the original fields and has not reset
            # any accumulator. Borrow host fields only during this call.
            write({k: v.get() if hasattr(v, "get") else v for k, v in fields.items()})
            landed()
            return

        def publish():
            try:
                stage.wait()
                # Staging visits keys in sorted order. The file schema uses
                # producer order, which also determines the HDF5 header.
                write({name: hosts[name] for name in order})
            finally:
                stage.release()

        try:
            self._enqueue(publish, landed)
        except BaseException:
            stage.release()
            raise

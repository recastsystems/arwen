"""Owned snapshots between the child solver and its ordered publisher."""
from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import errno
import os
from pathlib import Path
from typing import Callable
import sys
import time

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


def written_beside_the_forecast() -> bool:
    """Whether a tiled domain's history file is written from a copy while the forecast goes on (the default)."""
    return os.environ.get("GPUWM_ASYNC_HOST_HISTORY", "1").strip().lower() not in ("0", "false", "off", "no")


def _parallel_snapshot(fields, *, workspace=None) -> dict | None:
    """Copy a host-resident frame dict into owned C-contiguous arrays in parallel.

    Returns ``None`` if any entry is a device array, if async host snapshotting
    is disabled, or if host RAM lacks comfortable headroom for one copy.
    """
    if not written_beside_the_forecast():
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


#: A smaller frame is locked in a few hundredths of a second where it is copied.
RESERVED_FRAME_BYTES = 64 << 20


class ChildHistory:
    """One publication, the frames that wait behind it, and one checkpoint.

    A second frame waits where two fit. More wait, in the order of the
    forecast, as long as the computer has the room for them
    (:func:`gpuwm.io.history_pacing.another_fits`): on a disk slower than
    the steps every third frame held the child until a file was written.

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
        self._waiting = None
        self._behind = deque()      # the frames after the one in _waiting, oldest first
        self._folder = None         # where the files go
        self._stage = None          # the last frame's copy from the card
        self._followed = False      # a checkpoint waits for the frame in _waiting
        self._pace = None
        self._price = None
        self._reserve = None
        self._using_reserve = False
        self._store_overlap = False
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
        """Lock the first frame's host memory on the writer's idle thread.

        A resumed child has no analysis frame to prime the CuPy pool.
        A moving child can lose that pool at every handover, and then
        its first frame stood between two steps for the locking: 0.5 s
        for the 0.4 GB of 342 x 342 x 64. Register only a selected
        inventory that fits in RAM.
        """
        from gpuwm.core.build_spill import available_host_bytes
        from gpuwm.io.checkpoint_staging import enabled
        from gpuwm.io.history_layout import history_frame_bytes

        if not enabled() or sys.platform != "linux":
            return
        size = history_frame_bytes(cfg, selection)
        if size < RESERVED_FRAME_BYTES or size > available_host_bytes() // 3:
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

    def finish_downloads(self):
        """Drain both generations before giving the final restart their storage.

        The caller will never submit another frame. If the run already
        reserved an independent restart buffer, keep it. Otherwise the
        checkpoint now owns the download reservation through its DMA fence,
        including on exceptional exits. Larger manifests stage the tail
        through the existing overflow allocator.
        """
        self.wait()
        if self._restart is None and not self._using_reserve:
            self._restart, self._reserve = self._reserve, None

    def leave_the_card(self):
        """The last frame's copy is complete on return and no longer holds an array of the card."""
        stage, self._stage = self._stage, None
        if stage is not None:
            stage.wait()

    def give_checkpoint_buffer(self):
        """The final set's storage for a reader that outlasts this queue, and closes it."""
        restart, self._restart = self._restart, None
        return None if restart is None else restart.result()

    def checkpoint_buffer(self):
        return self._restart.result() if self._restart is not None else None

    def prepare_store(self, cfg, selection):
        """Pre-touch the ordinary host snapshot once, without any pin."""
        from gpuwm.core.build_spill import available_host_bytes
        from gpuwm.io.history_layout import history_frame_bytes
        if not written_beside_the_forecast():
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
        if not self._store_overlap or self._waiting is not None:
            self.wait()
        buffer = self._store_copy.result()
        if buffer is None:
            return None
        from gpuwm.io.child_store_frame import freeze_frame
        # Hold the old buffer only through its frozen rows. Give the new
        # generation a private destination and reuse it after publication.
        # Never allocate a third slab while both slots are occupied.
        extra = self._pending is not None and self._room(buffer.nbytes)
        if not extra:
            self.wait()
        try:
            if extra:
                buffer = np.empty_like(buffer)
            frame = freeze_frame(stepper, cfg, refl, buffer, selection)
            if extra and frame is not None:
                saved = Future()
                saved.set_result(buffer)
                self._store_copy = saved
            return frame
        except MemoryError:
            return None

    def submit_frozen(self, publish, landed):
        if not self._store_overlap:
            self.wait()
            self._enqueue(publish, landed)
            return
        self._accept_owned(publish, landed, lambda: None)

    def configure_output(self, cfg, selection, *, resident, distinct=True):
        from gpuwm.io import history_pacing
        from gpuwm.io.checkpoint_staging import enabled
        if history_pacing.enabled():
            from gpuwm.moving_inputs import history_policy
            self._pace = history_policy() or history_pacing.HistoryPace()
            self._store_overlap = distinct and self._pool is not None
            if resident and distinct and self._pool is not None and enabled():
                from gpuwm.io.history_layout import history_frame_bytes
                self._price = history_frame_bytes(cfg, selection)

    def stop(self):
        if self._pace is not None:
            self._pace.stop_event.set()

    def before_frame(self, checkpoint):
        self.poll()
        if self._pace is not None:
            self._pace.observe(self._pending is not None)
        # A restart observes all earlier announcements. Only an owned
        # device download or a frozen host store may wait behind a file.
        store = self._store_overlap and self._store_copy is not None
        if checkpoint or (self._price is None and not store):
            self.wait()
        elif self._waiting is not None and not self._more():
            self._give_way()

    def _held(self):
        """How many frames have not been written to their end."""
        return (self._pending is not None) + (self._waiting is not None) + len(self._behind)

    def _more(self):
        """Whether one more frame may wait in system memory behind the two."""
        if self._price is None or (self._pace is not None and self._pace.two_frames_only):
            return False
        from gpuwm.io.history_pacing import another_fits
        from gpuwm.io.wrfout import AsyncDomainWrfoutWriter
        return another_fits(self._held() * self._price, self._price, AsyncDomainWrfoutWriter._pending_budget_bytes())

    def _give_way(self):
        """Wait for the oldest frame, on the stepping thread, and say so once when the disk costs the run time."""
        began = time.perf_counter()
        self._advance()
        if self._pace is not None and self._folder is not None:
            self._pace.waited(time.perf_counter() - began, self._folder)

    def _enqueue(self, publish, landed):
        if self._pace is not None:
            action = publish

            def publish():
                with self._pace:
                    action()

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
        from gpuwm.io.frame_box import step_waits
        with step_waits():                       # this is the stepping thread
            publish()
        finished.set_result(None)
        self._pending = finished, landed

    def __enter__(self):
        return self

    def __exit__(self, exc_type, error, traceback):
        if isinstance(error, KeyboardInterrupt):
            self.stop()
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
            # An earlier file failed. Fence outstanding DMA and discard
            # the successors without publishing them or calling their observers.
            self._drop()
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
            self._advance()

    def wait(self):
        self._advance()
        while self._waiting is not None:
            self._advance()
        self._land()

    def _drop(self):
        """Let go of the frames not yet handed to the writer, and tell who waits for one of them."""
        while self._waiting is not None:
            _, _, release = self._waiting
            self._waiting = self._behind.popleft() if self._behind else None
            release()

    def _advance(self):
        self._land()
        if self._waiting is not None:
            publish, landed, _ = self._waiting
            try:
                self._enqueue(publish, landed)
            finally:
                if self._pending is not None:
                    self._waiting = self._behind.popleft() if self._behind else None

    def _land(self):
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
            from gpuwm.io.frame_box import step_waits
            try:
                with step_waits():
                    write(fields, consumed=consumed)
            except BaseException as error:
                if not consumed.done():
                    consumed.set_exception(error)
                raise

        self._enqueue(publish, landed)
        consumed.result()

    def staged_checkpoint(self, path, prepare, *, drained_later=False):
        """Write a private restart beside one final history. Never promote early.

        The caller has drained earlier files. Only the writer thread can own
        the final history now. Its notification precedes restart promotion,
        even if the restart bytes reach disk first. With ``drained_later``
        one earlier file may still be written and the final one wait behind
        it: the caller promises :meth:`finish` before it joins the restart.
        """
        if self._pending is None or (self._waiting is not None and not drained_later):
            return self.after_history(prepare(path))
        history = self._pending[0] if self._waiting is None else self._follow_waiting()

        def prepare_owned(private):
            write = prepare(private)

            def ordered():
                try:
                    write()
                except Exception:
                    history.result()  # an earlier writer error still wins
                    raise

            ordered.release = getattr(write, "release", None)
            return ordered, True

        return self.beside_checkpoint(path, prepare_owned, frame=history)[0]

    def _follow_waiting(self):
        """The outcome of the last frame that waits behind an earlier file, before it is handed to the writer."""
        publish, landed, release = self._behind[-1] if self._behind else self._waiting
        outcome = Future()

        def published():
            try:
                publish()
            except BaseException as error:
                outcome.set_exception(error)
                raise
            outcome.set_result(None)

        def dropped():
            try:
                release()
            finally:
                if not outcome.done():
                    outcome.set_exception(RuntimeError("the history file before this one failed"))

        if self._behind:
            self._behind[-1] = published, landed, dropped
        else:
            self._waiting = published, landed, dropped
        self._followed = True
        return outcome

    def finish_followed(self, error):
        """Before a checkpoint is joined after ``error``: it may wait for a frame not yet handed on."""
        if not self._followed:
            return
        try:
            self.finish()
        except BaseException as other:
            if other is not error:
                error.add_note(f"History publication also failed: {other}")

    def finish(self):
        """Write every frame still held. If one fails, those behind it are dropped, and who waits for them told."""
        try:
            self.wait()
        except BaseException:
            self._drop()
            raise

    def after_history(self, publish):
        """Fence a fully owned checkpoint against its own history generation.

        Capture the future on the solver thread. A later poll can consume
        it or start a different frame while the checkpoint thread runs.
        Progress callbacks still belong to poll/wait on the solver.
        """
        if self._waiting is not None:
            # An intermediate restart need not coincide with an output.
            # Every frame up to its time is on the disk before it counts,
            # so all but the last are written here.
            try:
                while self._waiting is not None:
                    self._advance()
            except BaseException:
                release = getattr(publish, "release", None)
                if release is not None:
                    release()
                raise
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

    def beside_checkpoint(self, path, prepare, *, frame=None):
        """Make a streamed checkpoint visible only after its history.

        A borrowed store requires a fence before the next sweep. An
        independent snapshot can publish alongside it. Both use the
        same private sibling and durable final promotion.
        """
        from gpuwm.supervisor import (_fsync_directory, replace_file_with_retry,
                                      unique_temp_path)

        # Retiring an older checkpoint can already have acknowledged
        # this frame via poll(). In that case it is durable and successful.
        if frame is None and self._pending is not None:
            frame = self._pending[0]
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

        # A stop before the publisher claims the work still has to
        # release an owned payload and fence any copy into it.
        release = getattr(write, "release", None)
        if release is not None:
            publish.release = release
        return publish, deferrable

    def _slot(self, fields):
        """Whether this frame may be taken beside those still held."""
        if self._price is None:
            return False
        # Keep the larger inventory across full and quick-look leads.
        self._price = max(self._price, sum(int(a.nbytes) + 512 for a in fields.values()))
        if self._pending is None:
            return True
        return self._room(self._price) if self._waiting is None else self._more()

    @staticmethod
    def _room(size):
        from gpuwm.io.history_pacing import second_fits
        from gpuwm.io.wrfout import AsyncDomainWrfoutWriter
        return second_fits(size, AsyncDomainWrfoutWriter._pending_budget_bytes())

    def submit(self, fields, write, landed):
        self.poll()
        self._folder = getattr(getattr(write, "path", None), "parent", None)
        while not self._slot(fields) and self._pending is not None:
            self._give_way()
        if self._pending is None and not any(hasattr(a, "get") for a in fields.values()):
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
        # The first generation can still be reading its registered
        # destination. In that case use the ordinary private staging path.
        borrowed = self._reserve is not None and not self._using_reserve
        if self._waiting is None:
            stage = StagedSnapshot(reserved=self._reserve.result() if borrowed else None)
        else:
            # A third frame and those after it lie in ordinary memory. To
            # lock it takes as long as the copy, and locked memory is scarce.
            from gpuwm.io.child_buffer import HostBuffer
            borrowed = False
            size = sum(int(a.nbytes) + 512 for a in fields.values() if hasattr(a, "get"))
            stage = StagedSnapshot(reserved=HostBuffer.ordinary(size) if size else None)
        order = tuple(fields)
        self._stage = stage
        try:
            hosts = stage.stage(fields, _copy)
        except MemoryError:
            # Leave the exception scope before retrying. Its traceback can
            # otherwise retain the entire failed snapshot.
            stage.release()
            hosts = None
        if hosts is None:
            self.wait()
            warn_fallback("Could not copy the history snapshot. Writing it "
                          "before the next step, which pauses the forecast.")
            # The caller still owns the original fields and has not reset
            # any accumulator. Borrow host fields only during this call.
            write({k: v.get() if hasattr(v, "get") else v for k, v in fields.items()})
            landed()
            return

        if borrowed and self._price is not None:
            self._using_reserve = True

        def publish():
            try:
                stage.wait()
                # Staging visits keys in sorted order. The file schema uses
                # producer order, which also determines the HDF5 header.
                frame = {name: hosts[name] for name in order}
                if self._price is not None and isinstance(write, HistoryFile):
                    # The native record owns its bytes before deflate, fsync
                    # and validation. Allow the next DMA to reuse the pin.
                    consumed = Future()

                    def release(_):
                        frame.clear()
                        hosts.clear()
                        stage.release()
                        if borrowed and self._price is not None:
                            self._using_reserve = False

                    consumed.add_done_callback(release)
                    write(frame, consumed=consumed)
                else:
                    write(frame)
            finally:
                stage.release()

        if self._price is None:
            try:
                self._enqueue(publish, landed)
            except BaseException:
                stage.release()
                raise
            return

        self._accept_owned(publish, landed, stage.release)

    def _accept_owned(self, publish, landed, release):
        # Save ownership *before* dispatch. A stop may land after submit
        # has queued the first job but before it returns its future. The
        # worker alone waits on and releases the slab in that case, and
        # shutdown can recover the same claim and acknowledge it once.
        slot = None
        try:
            from gpuwm.io.history_pacing import once
            slot = once(publish), landed, release
            if self._waiting is None:
                self._waiting = slot
            else:
                self._behind.append(slot)
        except BaseException:
            if slot is None or not any(held is slot for held in (self._waiting, *self._behind)):
                release()
            raise
        if self._pending is None:
            self._advance()

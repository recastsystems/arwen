"""Finish the files of one segment of a following child beside the next segment.

After a segment's last step only files are left: the last history frame, the
checkpoint, their digests and the report. The card stood still while they
were written, and again while the next segment was priced, admitted and
built. Here a segment with a successor leaves its files to one thread, and
the successor starts from the snapshot the checkpoint is written from.

Every check stays, in this order:

* The card's memory is read after the finished child has left it: the thread
  holds host memory only.
* The checkpoint is read back whole from the disk, every member against its
  checksum and the header (``validate_manifest_checkpoint``), as the
  successor's restore read it. The checksums were taken from the arrays the
  successor started from.
* The successor PUBLISHES nothing (no frame, no checkpoint) before the
  segment before it is on disk, verified and in the chain's record. A run
  that dies in between leaves that segment unrecorded and its successor
  without a frame, and ``--carry-on`` runs both again.
* An error in these files ends the chain as that segment's error.
* A successor that fails or is stopped while they are written settles them
  first: the line that names it and its progress so far come before its error.

``GPUWM_FOLLOW_CLOSE=off`` finishes every segment before the next begins.
"""

from contextvars import copy_context
from dataclasses import dataclass
import json
import os
from pathlib import Path
import threading


def finishes_beside():
    """Whether a segment may leave its files to a thread."""
    from gpuwm.core.regional_speed import fast_defaults_active
    from gpuwm.moving_inputs import prepares_ahead

    return (os.environ.get("GPUWM_FOLLOW_CLOSE", "").strip().lower() not in ("0", "off", "false", "no")
            and fast_defaults_active() and prepares_ahead())


def _room(cfg):
    """Host memory for a successor beside the frame and the checkpoint still held."""
    from gpuwm.core.build_spill import available_host_bytes
    from gpuwm.downscale_pricing import analysis_host_bytes

    return available_host_bytes() > 2 * analysis_host_bytes(cfg) + (2 << 30)


class SegmentFilesError(RuntimeError):
    """The files of the segment before could not be finished; its own error is the cause."""


class Closing:
    """The files of one finished segment, until they stand in the record."""

    def __init__(self):
        self.checkpoint = None      # the path it will have
        self.report = None
        self.error = None
        self.settled = False
        self.work = None            # the rest of the segment, files only
        self.record = None          # the chain's record of it, on the solver's thread
        self.columns = None         # its column store, if that is still being written
        self._ends = []
        self._payload = None
        self._staged = frozenset()
        self._buffer = None         # the page-locked storage of those arrays
        self._users = set()         # who still reads it: the files, the successor
        self._lock = threading.Lock()
        self._thread = None
        self.next_line = None       # "segment N of M" of the successor, said when this one is in the record
        self._unsaid = []           # the successor's progress until then

    @property
    def taken(self):
        return self.work is not None

    def admits(self, cfg):
        return finishes_beside() and _room(cfg)

    def hold(self, payload, staged, buffer=None):
        """Keep the frozen checkpoint arrays for the successor (every copy into them is complete)."""
        self._payload, self._staged = payload, frozenset(staged)
        self._buffer, self._users = buffer, {"files", "successor"}

    def _let_go(self, user):
        """The last reader of the page-locked storage unlocks it, never while the other copies from it."""
        with self._lock:
            self._users.discard(user)
            if self._users:
                return
            buffer, self._buffer = self._buffer, None
        if buffer is not None:
            buffer.close()

    @property
    def holds(self):
        return self._payload is not None

    def take(self, work, *, report, checkpoint):
        """The segment integrated its last step and froze its frame and checkpoint."""
        self.report, self.checkpoint = report, Path(checkpoint)
        self.work = work

    def at_end(self, call):
        self._ends.append(call)

    def start(self):
        """Run the tail. Without a thread to be had it runs here, in the old order."""
        def tail():
            try:
                try:
                    self.work()
                finally:
                    self._let_go("files")
            except BaseException as error:  # noqa: BLE001 - raised by settle() on the solver's thread
                self.error = error

        try:
            self._thread = threading.Thread(target=copy_context().run, args=(tail,),
                                            name="segment-files")
            self._thread.start()
        except (MemoryError, OSError, RuntimeError):
            self._thread = None
            tail()

    def header(self, path):
        """The header of the checkpoint at ``path``, as its file holds it; None when it is not held here."""
        from gpuwm.io.restart import _HEADER_KEY

        if self._payload is None or Path(path) != self.checkpoint:
            return None
        return json.loads(bytes(bytearray(self._payload[_HEADER_KEY])).decode("utf-8"))

    def state(self, path):
        """``(header, arrays)`` as the checkpoint's reader returns them, or None.

        The writer still reads the same memory. What came from the card goes
        back to it by a copy and is lent read only; a host array may be
        adopted by the new child, so it gets its own.
        """
        from gpuwm.io.restart import _HEADER_KEY

        header = self.header(path)
        if header is None:
            return None
        stored = {}
        for key, value in self._payload.items():
            if key == _HEADER_KEY:
                continue
            if key in self._staged:
                value = value.view()
                value.flags.writeable = False
            else:
                value = value.copy()
            stored[key] = value
        return header, stored

    def restored(self):
        """The successor has what it needs of the arrays."""
        self._payload = None
        self._let_go("successor")

    def _join(self):
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        self.restored()
        ends, self._ends = self._ends, []
        for call in ends:
            call()

    @property
    def finished(self):
        """The files are done, well or not, and wait to be settled."""
        return not self.settled and (self._thread is None or not self._thread.is_alive())

    def settle(self):
        """Before the successor's first publication: the files are whole and in the record."""
        if self.settled:
            return
        self._join()
        if self.error is not None:
            raise SegmentFilesError(str(self.error)) from self.error
        self.settled = True
        self.record()
        self._pass_columns()

    def say(self, tell, event, **row):
        """A line of the successor's progress: now, or right after the line that names the successor.

        A reader adds the seconds of a segment to those of the ones before it.
        Told earlier they would count for this segment, and its progress would
        go back when the line comes.
        """
        self._unsaid.append((tell, event, row))
        if self.next_line is None:
            self.say_next()

    def say_next(self):
        line, self.next_line = self.next_line, None
        if line is not None:
            print(line, flush=True)
        unsaid, self._unsaid = self._unsaid, []
        for tell, event, row in unsaid:
            tell(event, **row)

    def leave(self):
        """The successor ends before it published. The finished segment is still finished."""
        from gpuwm.offline_child_run import _stop_signals_held

        with _stop_signals_held():
            if not self.settled:
                self._join()
                self.settled = True
                if self.error is None:
                    self.record()
                    self._pass_columns()

    def _pass_columns(self):
        """A column store still being written is settled where the chain settles one (``finish_columns``)."""
        columns, self.columns = self.columns, None
        if columns is None:
            return
        from gpuwm.moving_window import defer_columns
        if not defer_columns(*columns, following=True):
            from gpuwm.offline_child_run import _finish_child_receipts
            _finish_child_receipts(*columns)


def settled_on_the_way_out(before, work):
    """``work`` of the successor of ``before``. When it ends with an error or a stop the segment
    before is settled first, so that the lines before the error say where the successor was."""
    try:
        return work()
    except BaseException:
        if before is not None:
            try:
                before.leave()
            except Exception as error:      # its record: the chain ends with this one and names both
                before.error = error
        raise


@dataclass
class Seam:
    """What a segment shares with the one before it and the one after."""
    before: Closing | None = None
    after: Closing | None = None

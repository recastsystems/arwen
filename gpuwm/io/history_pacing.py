"""Per-domain history backlog and the compression of unopened files."""

from contextvars import ContextVar
from threading import Event
import os
import sys


_active = ContextVar("history_publication", default=None)


def enabled():
    from gpuwm.core.regional_speed import strict_requested
    return not strict_requested() and os.environ.get("GPUWM_FAST_DEFAULTS", "").strip() != "0"


def second_fits(size, budget):
    """Check for two host snapshots plus native input and compressed output."""
    from gpuwm.core.build_spill import available_host_bytes
    return 0 < 2 * size <= budget and 4 * size < available_host_bytes()


#: What a third frame and those after it leave free at least beside the system's own share.
BACKLOG_LEAVES_BYTES = 8 * 1024 ** 3


def another_fits(held, size, budget):
    """Whether a frame beyond the second may stand in system memory while the disk takes the ones before it.

    The room is the least of what the computer has free, what a container
    or a job may still take and what the user lets the run have.  Breakage
    it prevents: two frames filled the queue, and on a disk that was busy
    for a while every step after an output waited for it (320 x 320 x 49
    cells, a frame every 15 minutes: 88 of 131 s) with tens of GiB free.
    """
    from tilestream.hoststore import spare_room
    if size <= 0 or held + size > budget:
        return False
    return size + max(4 * size, BACKLOG_LEAVES_BYTES) <= spare_room()


class HistoryPace:
    """A late publication can change the level, never a solver setting.

    One producer, one worker. No process-wide environment changes. The
    native thread pool keeps the same affinity-aware size for all domains.
    """

    def __init__(self, stop_event=None):
        self.late = False
        self.stop_event = Event() if stop_event is None else stop_event

    @property
    def stopping(self):
        return self.stop_event.is_set()

    def observe(self, pending):
        if self.late or not pending:
            return
        from gpuwm.io.wrfout import HISTORY_COMPRESSION_LEVEL_ENV, resolve_history_compression
        if (not os.environ.get(HISTORY_COMPRESSION_LEVEL_ENV, "").strip()
                and resolve_history_compression() == "deflate"):
            self.late = True
            print("gpuwm: history still pending at the next output. "
                  "Using lossless deflate level 1 for subsequent frames.",
                  file=sys.stderr, flush=True)

    # The domains of a run share the stop event, and with it what holds for the whole run.
    @property
    def two_frames_only(self):
        """A domain of this run is in tiles: its state fills the same memory, and the run was priced with two frames."""
        return getattr(self.stop_event, "in_tiles", False)

    def in_tiles(self):
        self.stop_event.in_tiles = True

    def waited(self, seconds, folder):
        """Say once in a run that the steps wait for the disk, from ten seconds on."""
        run = self.stop_event
        run.waited_s = getattr(run, "waited_s", 0.0) + seconds
        if run.waited_s >= 10.0 and not getattr(run, "waiting_said", False):
            run.waiting_said = True
            print(f"note: history: the steps have waited {run.waited_s:.0f} s so far for the frames to be written to "
                  f"{folder}. A faster disk for the output, a longer time between frames or fewer variables "
                  "([output]) shortens the run.", file=sys.stderr, flush=True)

    def __enter__(self):
        # Only the publisher enters, including the inline fallback.
        self._token = _active.set(self)
        return self

    def __exit__(self, *exc):
        _active.reset(self._token)


def level():
    pace = _active.get()
    return 1 if pace is not None and (pace.late or pace.stopping) else 4


def compression(path, configured):
    """An already open file always finishes through its original writer."""
    pace = _active.get()
    if pace is not None and pace.stopping and configured == "deflate":
        print(f"gpuwm: stopping, completing pending history {path} "
              "uncompressed (classic NetCDF).", file=sys.stderr, flush=True)
        return "none"
    return configured


def once(publish):
    """A stop can interrupt submit just after the pool accepted the job.

    Draining then retries the same claim. Return its first outcome in
    either caller without a second write or a second release of the slab.
    """
    from concurrent.futures import Future
    from threading import Lock

    result = Future()
    lock = Lock()

    def run():
        with lock:
            if result.done():
                return result.result()
            try:
                publish()
            except BaseException as error:
                result.set_exception(error)
                raise
            result.set_result(None)
    return run

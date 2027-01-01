"""Short-lived, read-only lookahead for downscale input digests.

The consumer still opens/checks its input in the original order. A failed
or unstable read is a miss, never an admission decision. No entry survives
the invocation, and the final input check has its own fresh reads.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
import errno
import hashlib
import os
from pathlib import Path
import stat
import threading
import time


_reads = ContextVar("child_input_reads", default=None)
_terrain = ContextVar("child_terrain_review", default=None)


def terrain_readings():
    """The preceding slope measurement in this invocation, if any."""
    return _terrain.get()


def _stamp(info):
    return (info.st_dev, info.st_ino, info.st_size,
            info.st_mtime_ns, info.st_ctime_ns)


def _settled(info):
    # ctime is a creation date on Windows. Even on POSIX two changes
    # within one filesystem clock tick can carry exactly the same stamp.
    return os.name == "posix" and time.time_ns() - info.st_ctime_ns > 2_000_000_000


def _digest(path, stamp, algorithm, stop):
    if stop.is_set():
        return None
    with path.open("rb") as stream:
        if _stamp(os.fstat(stream.fileno())) != stamp:
            return None
        if algorithm == "sha256":
            from gpuwm.io import file_digest
            # A failed speculative start is a miss. The consumer still checks
            # the file in place, with the same fresh read as for a recent file.
            job = file_digest.start(stream)
            if job is None:
                return None
            try:
                count, value = job.result(stop)
                if count != stamp[2]:
                    return None
            except InterruptedError:
                return None
            finally:
                job.close()
        else:
            # Some static sources also carry a provider's MD5.
            digest = hashlib.new(algorithm, usedforsecurity=False)
            while block := stream.read(1024 * 1024):
                if stop.is_set():
                    return None
                digest.update(block)
            value = digest.hexdigest()
        if not stop.is_set() and _stamp(os.fstat(stream.fileno())) == stamp:
            return value


def resource_refusal(exc):
    """Distinguish failure to start or feed a worker from a bad input."""
    if (isinstance(exc, MemoryError)
            or isinstance(exc, OSError) and exc.errno in (errno.ENOMEM, errno.EAGAIN)
            or isinstance(exc, RuntimeError) and str(exc) == "can't start new thread"):
        from gpuwm.io.checkpoint_staging import warn_fallback
        warn_fallback("Not enough memory or threads for parallel child preparation. "
                      "Reading inputs in order can take longer.")
        return True
    return False


@contextmanager
def input_reads(*, reuse=False):
    """Bound lookahead and cancel unfinished work even on a stop signal."""
    if reuse and _reads.get() is not None:
        yield
        return
    try:
        stop = threading.Event()
        pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="child-input")
    except (MemoryError, OSError, RuntimeError) as exc:
        if not resource_refusal(exc):
            raise
        pool = None
    token = _reads.set((pool, stop, {}) if pool is not None else None)
    previous = _terrain.set({})
    try:
        yield
    finally:
        _terrain.reset(previous)
        _reads.reset(token)
        if pool is not None:
            stop.set()
            pool.shutdown(wait=True, cancel_futures=True)


@contextmanager
def strip_lookahead(tokens):
    """Hash a named strip during CLI setup. Parsing and admission still own errors."""
    path = None
    if not {"--", "--help", "-h", "--dry-run", "--follow"}.intersection(tokens):
        for i, word in enumerate(tokens):
            if word == "--parent-strip" and i + 1 < len(tokens):
                path = tokens[i + 1]
            elif word.startswith("--parent-strip="):
                path = word.partition("=")[2]
    if not path or path in ("auto", "off") or path.startswith("-"):
        yield
        return
    # A speculative read does not reserve a directory or open the card.
    # The consumer still checks both descriptor and path identity. The
    # normal runner starts its own read on a miss, including a new file.
    with input_reads():
        start_digest(path)
        yield


def read_beside(function, *args):
    """Submit optional read-only work to the current invocation's pool."""
    reads = _reads.get()
    if reads is not None and not reads[1].is_set():
        try:
            return reads[0].submit(function, *args)
        except (MemoryError, OSError, RuntimeError) as exc:
            if resource_refusal(exc):
                reads[1].set()
    return None


def start_digest(path, algorithm="sha256", *, final=False):
    reads = _reads.get()
    if reads is None:
        return
    pool, stop, pending = reads
    if stop.is_set():
        return
    try:
        path = Path(path)
        info = path.stat()
        if not stat.S_ISREG(info.st_mode) or not _settled(info):
            return
        stamp = _stamp(info)
        key = (stamp, algorithm, final)
        if key not in pending:
            pending[key] = pool.submit(_digest, path, stamp, algorithm, stop)
    except (MemoryError, OSError, RuntimeError, ValueError) as exc:
        if resource_refusal(exc):
            stop.set()  # The ordinary consumer reads the file instead.


def take_digest(path, algorithm="sha256", *, final=False, shared=False):
    """Consume one successful read only if its file is still unchanged."""
    reads = _reads.get()
    if reads is None:
        return None
    try:
        stamp = _stamp(os.stat(path))
        # The surface source can be the same parent history already
        # verified at this phase. Recheck the full stamp on every use.
        # Final checks still have a separate, fresh read.
        key = (stamp, algorithm, final)
        task = reads[2].get(key) if shared else reads[2].pop(key, None)
        if task is not None:
            value = task.result()
            if _stamp(os.stat(path)) == stamp:
                return value
    except (MemoryError, OSError, RuntimeError, ValueError) as exc:
        if resource_refusal(exc):
            reads[1].set()
    return None


def parallel_groups(column_pool, function, groups):
    """Return the earliest validation error, including after a serial retry."""
    # A failed worker start may leave a queued job with no Future returned
    # to the caller. Never race its in-place writes with the serial retry.
    locks = [threading.Lock() for _ in groups]
    cancelled = False

    def apply(index):
        with locks[index]:
            return 4 if cancelled else function(groups[index])

    try:
        with column_pool(len(groups)) as pool:
            return min(pool.map(apply, range(len(groups))))
    except (MemoryError, OSError, RuntimeError) as exc:
        if not resource_refusal(exc):
            raise
        cancelled = True
        for lock in locks:
            with lock:
                pass
    return min(map(function, groups))

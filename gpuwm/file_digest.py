"""SHA-256 of a file, computed once per process for each unchanged file.

THE COST THIS REMOVES.  One WRF-input leg hashed its 438 MB wrfinput four
times (before the read, after it to prove nothing changed underneath, for
the preparation receipt, and again at the end to prove the inputs did not
change during the run), and the classic-Thompson tables three times plus
once more at every checkpoint (the table validation and the checkpoint's
physics identity both hash every table byte).  Measured on a 300 x 300 x 49
member: about 0.8 s of input hashing and 0.7 s of table hashing per leg
on the stepping thread, and 0.11 to 0.14 s per checkpoint.

THE RULE.  A digest is reused only for the same file in the same state:
the same device and inode, size, modification time and change time (to the
nanosecond).  Any write to the file moves its change time, which user
space cannot set back, so a file modified in place, replaced, truncated or
renamed over is hashed again -- every check that compared a digest before
and after a read, or before and after a run, still sees the change.  A
file whose state moved while it was being hashed is not remembered.
"""

from __future__ import annotations

import hashlib
import os
import threading
from concurrent.futures import Future
from pathlib import Path

_LOCK = threading.Lock()
_MEMO: dict[tuple, str] = {}
#: Hashes under way (a thread's Future, or the library's _Beside), by the file state they started from.
_PENDING: dict = {}
#: Bound on remembered files; the oldest are dropped past it.
_LIMIT = 4096


def _state(path) -> tuple:
    st = os.stat(path)
    # A new link can share the previous ctime on a coarse filesystem clock.
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_nlink)


def path_state(path) -> tuple | None:
    """Return the digest key for a read-ahead request, or None for a missing file."""
    try:
        return _state(path)
    except OSError:
        return None


def _remember(before, value) -> None:
    if len(_MEMO) >= _LIMIT:
        _MEMO.pop(next(iter(_MEMO)))
    _MEMO[before] = value


def written(path, digest: str, revision) -> None:
    """Keep the digest that the writer of ``path`` took while it wrote it (``revision``: gpuwm.output_identity)."""
    try:
        found = _state(path)
    except OSError:
        return
    if found[:4] == (revision.device, revision.inode, revision.size, revision.modified_ns):
        with _LOCK:
            _remember(found, digest)


def known(path) -> str | None:
    """The digest of ``path`` where this process has it for the file as it lies there now.  Nothing is read."""
    try:
        found = _state(path)
    except OSError:
        return None
    with _LOCK:
        return _MEMO.get(found)


def _hash(path, before, block_bytes) -> tuple[str, bool]:
    """``(digest, stable)``: the digest is remembered only when the file kept ``before`` throughout."""
    # Use the same native reader as prefetch for a cache miss. Keep the
    # metadata-only installation usable even before the bridges are installed.
    from gpuwm.io import files_ahead
    if files_ahead._library() is not None:
        value = files_ahead.begin([path], threads=1)[0].sha256
    else:
        digest = hashlib.sha256()
        with open(path, "rb") as stream:
            while block := stream.read(block_bytes):
                digest.update(block)
        value = digest.hexdigest()
    stable = _state(path) == before
    if stable:
        with _LOCK:
            _remember(before, value)
    return value, stable


def sha256_file(path, *, block_bytes: int = 8 * 1024 * 1024) -> str:
    """Hex SHA-256 of the bytes of ``path``."""
    path = os.fspath(path)
    before = _state(path)
    mine = None
    with _LOCK:
        known = _MEMO.get(before)
        pending = _PENDING.get(before) if known is None else None
        if known is None and pending is None:
            mine = _PENDING[before] = Future()
    if known is not None:
        return known
    if mine is not None:
        outcome = (None, False)
        try:
            outcome = _hash(path, before, block_bytes)
        finally:
            with _LOCK:
                _PENDING.pop(before, None)
            mine.set_result(outcome)
        return outcome[0]
    # Another thread is hashing the file in this same state: its bytes, not a second pass over them.
    value, stable = pending.result()
    if stable:
        return value
    return _hash(path, before, block_bytes)[0]


class _Beside:
    """The digest of one file of a request that is being read beside this process's Python (gpuwm.io.files_ahead)."""

    def __init__(self, files, index, path, before):
        self._files, self._index, self._path, self._before = files, index, path, before

    def result(self) -> tuple[str | None, bool]:
        try:
            value = self._files[self._index].sha256
            stable = _state(self._path) == self._before
        except Exception:  # noqa: BLE001 - the caller reads the file itself and meets the error
            value, stable = None, False
        with _LOCK:
            if stable:
                _remember(self._before, value)
            if _PENDING.get(self._before) is self:
                del _PENDING[self._before]
        return value, stable


def prefetch(*paths) -> None:
    """Start hashing ``paths`` beside the caller, on threads of the project's library.

    A later :func:`sha256_file` of a file in the same state waits for that hash instead of reading the
    file again, so a digest the caller needs later (a checkpoint's, a bundle's) is computed beside the
    work in between rather than on the caller's thread.  The rule above is unchanged: a file whose state
    moved is hashed again by whoever asks.  A path that cannot be read is left to the caller, which then
    meets the error as it would have.
    """
    from gpuwm.io import files_ahead

    wanted = {}
    for path in map(os.fspath, paths):
        try:
            wanted.setdefault(_state(path), path)
        except OSError:
            pass
    with _LOCK:
        wanted = {before: path for before, path in wanted.items() if before not in _MEMO and before not in _PENDING}
    if wanted:
        expect(files_ahead.begin(wanted.values()), wanted.items())


def expect(files, rows) -> None:
    """Take the digests of ``files`` (a request of gpuwm.io.files_ahead) for its files, ``rows`` of (state each had when
    the request was made, path) in its order."""
    with _LOCK:
        for index, (before, path) in enumerate(rows):
            if before not in _MEMO and before not in _PENDING:
                while len(_PENDING) >= _LIMIT:
                    _PENDING.pop(next(iter(_PENDING)))
                _PENDING[before] = _Beside(files, index, path, before)


def forget() -> None:
    """Drop every remembered digest (tests)."""
    with _LOCK:
        _MEMO.clear()
        _PENDING.clear()


__all__ = ["expect", "forget", "prefetch", "sha256_file"]

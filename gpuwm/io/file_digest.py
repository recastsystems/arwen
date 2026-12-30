"""The SHA-256 of an open file, taken by a thread of the native library while Python goes on."""

from __future__ import annotations

import ctypes
import os
import threading

from gpuwm.io import ncdata

_BOUND = None
_BOUND_LOCK = threading.Lock()


def _library():
    """The library, or ``None`` where it has no such entry (an older build)."""
    global _BOUND
    if _BOUND is None:
        library, p, i32 = ncdata._library(), ctypes.c_void_p, ctypes.c_int32
        with _BOUND_LOCK:
            try:
                for name, args, result in (
                        ("gpuwm_file_digest_start", [ctypes.c_int64, p], i32),
                        ("gpuwm_file_digest_wait", [p, ctypes.c_uint32, p, p, p], i32),
                        ("gpuwm_file_digest_free", [p], None)):
                    function = getattr(library, name)
                    function.argtypes, function.restype = args, result
                _BOUND = library
            except AttributeError:
                _BOUND = False
    return _BOUND or None


class FileDigest:
    """One running digest. ``result`` waits for it, ``close`` stops and frees it."""

    def __init__(self, library, job) -> None:
        self._library, self._job = library, job

    def result(self, cancel_event=None) -> tuple[int, str]:
        """(bytes read, hex digest); once. A set ``cancel_event`` ends the wait."""
        done, size, digest = ctypes.c_uint32(0), ctypes.c_uint64(0), (ctypes.c_ubyte * 32)()
        while not done.value:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Output identity capture was cancelled before completion.")
            ncdata._check(self._library, self._library.gpuwm_file_digest_wait(
                self._job, 50, ctypes.byref(done), ctypes.byref(size), digest))
        return int(size.value), bytes(digest).hex()

    def close(self) -> None:
        job, self._job = self._job, None
        if job is not None:
            self._library.gpuwm_file_digest_free(job)


def start(handle) -> FileDigest | None:
    """Begin the digest of every byte of ``handle``'s file; ``None`` where the library cannot."""
    library = _library()
    if library is None:
        return None
    number = handle.fileno()
    if os.name == "nt":
        import msvcrt
        number = msvcrt.get_osfhandle(number)
    job = ctypes.c_void_p()
    if library.gpuwm_file_digest_start(number, ctypes.byref(job)) != 0:
        return None
    return FileDigest(library, job)


__all__ = ["FileDigest", "start"]

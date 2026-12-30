"""Small files written beside the thread that steps: the record each step replaces, the logs each step adds a line to.

Replacing or lengthening a file waits for the file system's journal, and while a history frame goes to the disk the
journal is busy: the thread that steps stood seconds in it with the card idle.  The project's library
(``tools/rustwx/crates/netcdf-writer/src/beside.rs``) takes the bytes and writes them on a thread of its own, so nothing
here holds the interpreter's lock meanwhile.  :func:`record` keeps the newest text only, :func:`log` every line in order.
What an ended process handed over is on the disk: :func:`settle_all` runs at its end and before a signal's.

:func:`standard_output` does the same for what the process prints when its output goes to a file.

Without the library (``gpuwm-native`` is optional) :func:`record` answers None, :func:`log` opens a plain file and the
standard output stays as it is.
"""

from __future__ import annotations

import atexit
import ctypes
import io
import os
import stat
import sys
import threading
import weakref
from pathlib import Path

#: The stepping thread gives its bytes this long: on a quiet disk they are in the file before the next step begins.
WAIT_SECONDS = 0.002

_BOUND = None
_BOUND_LOCK = threading.Lock()
_OPEN: "weakref.WeakSet[_File]" = weakref.WeakSet()
_ENDING = False


def _library():
    """The library with these calls bound, or None where it is not installed or is an older one."""
    global _BOUND
    if _BOUND is None:
        with _BOUND_LOCK:
            if _BOUND is None:
                try:
                    from gpuwm.io import ncdata
                    library = ncdata._library()
                    p, size, i32, u64 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int32, ctypes.c_uint64
                    for name, args, result in (
                            ("gpuwm_beside_begin", [ctypes.c_char_p, size, i32, p], i32),
                            ("gpuwm_beside_on", [ctypes.c_int64, p], i32),
                            ("gpuwm_beside_put", [p, ctypes.c_char_p, u64, u64], i32),
                            ("gpuwm_beside_settle", [p, u64], i32),
                            ("gpuwm_beside_counts", [p, i32, p], i32),
                            ("gpuwm_beside_end", [p], None)):
                        function = getattr(library, name)
                        function.argtypes, function.restype = args, result
                    _BOUND = library
                except (ImportError, OSError, RuntimeError, AttributeError):
                    _BOUND = False
    return _BOUND or None


class _File:
    """One file and its writer."""

    def __init__(self, library, path, *, adds: bool, descriptor: int | None = None) -> None:
        self._library, self.path, self._adds, self._handle = library, Path(path), adds, None
        self._descriptor = descriptor
        self._begin()
        _OPEN.add(self)

    def _begin(self):
        if self._handle is None:
            raw, out = os.fsencode(self.path) if os.name != "nt" else str(self.path).encode("utf-8"), ctypes.c_void_p()
            if self._descriptor is not None:
                self._check(self._library.gpuwm_beside_on(_system_handle(self._descriptor), ctypes.byref(out)))
            else:
                self._check(self._library.gpuwm_beside_begin(raw, len(raw), int(self._adds), ctypes.byref(out)))
            self._handle = out.value
        return self._handle

    def _check(self, code: int) -> None:
        if code:
            from gpuwm.io import ncdata
            ncdata._check(self._library, code, self.path)

    def put(self, data: bytes, wait: float = WAIT_SECONDS) -> None:
        """Hand ``data`` over.  ``wait`` seconds at most are given to it, none when the writer is behind; the failure of
        an earlier write is raised here."""
        self._check(self._library.gpuwm_beside_put(self._begin(), data, len(data), int(wait * 1e6)))

    def settle(self, limit: float | None = None) -> None:
        """Wait until all that was handed over is in the file (at most ``limit`` seconds) and take its error."""
        if self._handle is not None:
            self._check(self._library.gpuwm_beside_settle(self._handle, 0 if limit is None else max(1, int(limit * 1e6))))

    def counts(self, hold: bool | None = None) -> tuple[int, int]:
        """How many texts were written and how many were passed over.  ``hold=True`` makes the writer stand still, as on
        a disk that does not answer, until ``hold=False``."""
        out = (ctypes.c_uint64 * 2)()
        self._check(self._library.gpuwm_beside_counts(self._begin(), -1 if hold is None else int(hold), out))
        return int(out[0]), int(out[1])

    def end(self) -> None:
        handle, self._handle = self._handle, None
        if handle is not None:
            self._library.gpuwm_beside_end(handle)

    def __del__(self) -> None:
        if getattr(self, "_handle", None) is not None:
            self.end()


class _Log:
    """The part of a text file that a log needs."""

    def __init__(self, file: _File) -> None:
        self._file, self._held, self.closed = file, [], False

    def write(self, text: str) -> int:
        if self.closed:
            raise ValueError("I/O operation on closed file.")
        self._held.append(text)
        return len(text)

    def flush(self) -> None:
        held, self._held = "".join(self._held), []
        if held:
            self._file.put(held.encode("utf-8"), WAIT_SECONDS)

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            self.flush()
            self._file.settle()
        finally:
            self._file.end()


def _system_handle(descriptor: int) -> int:
    if os.name != "nt":
        return descriptor
    import msvcrt
    return msvcrt.get_osfhandle(descriptor)


class _Printed(io.BufferedIOBase):
    """The bytes a process prints into a file, handed over in order."""

    def __init__(self, file: _File, descriptor: int) -> None:
        self._file, self._descriptor = file, descriptor

    def writable(self) -> bool:
        return True

    def fileno(self) -> int:
        return self._descriptor

    def isatty(self) -> bool:
        return False

    def write(self, data) -> int:
        data = bytes(data)
        self._file.put(data, 0.0 if _ENDING else WAIT_SECONDS)
        if _ENDING:   # nobody settles behind this any more
            self._file.settle(10.0)
        return len(data)


def standard_output() -> bool:
    """What this process prints from here on goes beside its steps, when it goes to a file; true when it does.

    A line on a terminal or into a pipe is quick and stays as it is.  Standard error in the same file goes the same way,
    so the lines keep their order.
    """
    from gpuwm.command_output import under_advisories
    library, own = _library(), {}
    if library is None or under_advisories(sys.stdout) is not sys.__stdout__:
        return isinstance(getattr(sys.stdout, "buffer", None), _Printed)
    for name in ("stdout", "stderr"):
        shown = getattr(sys, name)
        stream = under_advisories(shown)
        try:
            descriptor = stream.fileno()
            info = os.fstat(descriptor)
            if stream is not getattr(sys, f"__{name}__") or not stat.S_ISREG(info.st_mode):
                raise OSError
            stream.flush()
            where = info.st_dev, info.st_ino
            if name == "stdout":
                own[where] = _File(library, "standard output", adds=True, descriptor=descriptor)
            elif where not in own:
                break
            beside = io.TextIOWrapper(
                _Printed(own[where], descriptor), encoding=stream.encoding, errors=stream.errors, newline="",
                line_buffering=stream.line_buffering, write_through=stream.write_through)
            if shown is stream:
                setattr(sys, name, beside)
            else:
                shown.stream = beside
        except (AttributeError, OSError, ValueError):
            break
    return bool(own)


def record(path):
    """The writer of a file that is replaced whole each time, or None without the library."""
    library = _library()
    return None if library is None else _File(library, path, adds=False)


def log(path):
    """A text file to add lines to; each ``flush`` hands them over.  Without the library, a plain one."""
    library = _library()
    if library is None:
        return Path(path).open("a", encoding="utf-8", newline="\n")
    return _Log(_File(library, path, adds=True))


def settle_all(limit: float = 10.0) -> None:
    """Before the process ends: what was handed over goes to its files (a disk that stands still is not waited for
    longer than ``limit`` seconds a file)."""
    for stream in (sys.stdout, sys.stderr):
        if isinstance(getattr(stream, "buffer", None), _Printed):
            try:
                stream.flush()
            except (OSError, ValueError):
                pass
    for file in list(_OPEN):
        try:
            file.settle(limit)
        except OSError:
            pass


def _at_the_end() -> None:
    global _ENDING
    settle_all()
    _ENDING = True


def _in_child() -> None:
    """A forked process has the files' names, not the writer's threads: each begins again at its first use."""
    for file in list(_OPEN):
        file._handle = None


atexit.register(_at_the_end)
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_in_child)

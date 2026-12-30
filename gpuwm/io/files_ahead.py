"""Many files read and digested beside the thread that asks: header folders, lookup tables, checkpoints.

The project's library (``tools/rustwx/crates/netcdf-writer/src/ahead.rs``) takes the list of paths, returns at once and
works on threads of its own, so nothing holds the interpreter's lock meanwhile.  :func:`begin` gives the request; asking
it for a file waits for that file and raises what was wrong with it, each time it is asked.

Without the library (``gpuwm-native`` is optional, and an older one has no such call) Python threads give the same
answers.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import threading
from typing import NamedTuple

import numpy as np


class Held(NamedTuple):
    """What a file held."""

    sha256: str
    size: int
    #: A bit for each of the texts asked for that occurs in it, the first one's the lowest.
    marks: int
    #: Its bytes, not to be written; None where they were not asked for.
    data: memoryview | None
    #: For each part asked for: its SHA-256, and whether every little-endian 64-bit number in it is finite.
    parts: tuple


class _FileRow(ctypes.Structure):
    _fields_ = [("path", ctypes.c_char_p), ("path_len", ctypes.c_uint64), ("parts", ctypes.c_void_p),
                ("parts_len", ctypes.c_uint64), ("keep", ctypes.c_uint64)]


class _HeldRow(ctypes.Structure):
    _fields_ = [("sum", ctypes.c_ubyte * 32), ("len", ctypes.c_uint64), ("bytes", ctypes.c_void_p),
                ("marks", ctypes.c_uint64)]


_BOUND = None
_BOUND_LOCK = threading.Lock()


def _library():
    """The library with these calls bound, or None where it is not installed or is an older one."""
    global _BOUND
    if _BOUND is None:
        with _BOUND_LOCK:
            if _BOUND is None:
                try:
                    from gpuwm.io import ncdata
                    library = ncdata._library()
                    p, size, i32 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int32
                    for name, args, result in (
                            ("gpuwm_files_begin", [p, size, p, size, size, p], i32),
                            ("gpuwm_files_wait", [p, size, p, p, p], i32),
                            ("gpuwm_files_sums", [p, size, p, p], i32),
                            ("gpuwm_files_end", [p], None)):
                        function = getattr(library, name)
                        function.argtypes, function.restype = args, result
                    _BOUND = library
                except (ImportError, OSError, RuntimeError, AttributeError):
                    _BOUND = False
    return _BOUND or None


class _InRust:
    def __init__(self, library, paths, keep, parts, marks, threads):
        from gpuwm.io import ncdata, npfiles

        self._library, self._paths, self._parts, self._handle = library, paths, parts, None
        self._process = os.getpid()
        rows, spans = (_FileRow * len(paths))(), []
        for row, path, pieces in zip(rows, paths, parts):
            raw = os.fsencode(path) if os.name != "nt" else str(path).encode("utf-8")
            row.path, row.path_len, row.keep = raw, len(raw), int(keep)
            if pieces:
                spans.append(np.asarray(pieces, dtype=np.uint64).reshape(-1, 2))
                row.parts, row.parts_len = spans[-1].ctypes.data, len(pieces)
        texts = (npfiles._Piece * len(marks))()
        for text, mark in zip(texts, marks):
            text.data, text.len = ctypes.cast(ctypes.c_char_p(mark), ctypes.c_void_p).value, len(mark)
        out = ctypes.c_void_p()
        ncdata._check(library, library.gpuwm_files_begin(
            ctypes.byref(rows), len(rows), ctypes.byref(texts), len(texts), threads, ctypes.byref(out)))
        self._handle = out.value

    def _here(self) -> None:
        if os.getpid() != self._process:
            # The library's threads stayed with the process this one was forked from.
            raise OSError("the files are being read by another process")

    def sums(self) -> tuple[list[str], list[int]]:
        from gpuwm.io import ncdata

        self._here()
        n = len(self._paths)
        sums, marks = np.empty((n, 32), dtype=np.uint8), np.empty(n, dtype=np.uint64)
        ncdata._check(self._library, self._library.gpuwm_files_sums(self._handle, n, sums.ctypes.data, marks.ctypes.data))
        text = sums.tobytes().hex()
        return [text[at:at + 64] for at in range(0, 64 * n, 64)], marks.tolist()

    def __getitem__(self, k: int) -> Held:
        from gpuwm.io import ncdata

        self._here()
        row, n = _HeldRow(), len(self._parts[k])
        sums, finite = np.empty((n, 32), dtype=np.uint8), np.empty(n, dtype=np.uint8)
        ncdata._check(self._library, self._library.gpuwm_files_wait(
            self._handle, k, ctypes.byref(row), sums.ctypes.data, finite.ctypes.data), self._paths[k])
        data = None
        if row.bytes:
            block = (ctypes.c_ubyte * row.len).from_address(row.bytes)
            block.request = self          # the bytes lie there until the request ends
            data = memoryview(block).cast("B").toreadonly()
        return Held(bytes(row.sum).hex(), int(row.len), int(row.marks), data,
                    tuple((one.tobytes().hex(), bool(good)) for one, good in zip(sums, finite)))

    def __del__(self):
        handle, self._handle = getattr(self, "_handle", None), None
        if handle is not None and self._process == os.getpid():
            self._library.gpuwm_files_end(handle)


class _InPython:
    def __init__(self, paths, keep, parts, marks, threads):
        from concurrent.futures import ThreadPoolExecutor

        pool = ThreadPoolExecutor(max(1, min(threads or 16, len(paths))), thread_name_prefix="gpuwm-files")
        self._files = [pool.submit(self._read, path, keep, pieces, marks) for path, pieces in zip(paths, parts)]
        pool.shutdown(wait=False)

    @staticmethod
    def _read(path, keep, pieces, marks) -> Held:
        with open(path, "rb") as stream:
            if not keep and not marks:
                digest, size = hashlib.sha256(), 0
                while block := stream.read(1 << 23):
                    digest.update(block)
                    size += len(block)
                return Held(digest.hexdigest(), size, 0, None, ())
            data = stream.read()
        view, found = memoryview(data), []
        for at, size in pieces:
            if at + size > len(data):
                raise OSError(f"{path} is cut off at {len(data)} bytes")
            numbers = np.frombuffer(data, dtype="<f8", count=size // 8, offset=at)
            found.append((hashlib.sha256(view[at:at + size]).hexdigest(), bool(np.isfinite(numbers).all())))
        return Held(hashlib.sha256(data).hexdigest(), len(data), sum(1 << i for i, mark in enumerate(marks) if mark in data),
                    view if keep else None, tuple(found))

    def sums(self) -> tuple[list[str], list[int]]:
        held = [file.result() for file in self._files]
        return [one.sha256 for one in held], [one.marks for one in held]

    def __getitem__(self, k: int) -> Held:
        return self._files[k].result()


def begin(paths, *, keep: bool = False, parts=None, marks=(), threads: int = 0):
    """Read ``paths`` on ``threads`` threads (0: every core, 16 at most) beside the caller; ``[k]`` waits for file ``k``,
    and ``sums()`` for all of them (their digests and :attr:`Held.marks`).

    ``keep`` keeps their bytes, ``parts`` (with ``keep``; a list of ``(from, length)`` for each file) digests parts of
    them by themselves, and ``marks`` (64 at most) are short texts to look for.
    """
    paths, marks = [os.fspath(path) for path in paths], [bytes(mark) for mark in marks]
    parts = [list(pieces) for pieces in parts] if parts is not None else [[] for _ in paths]
    if len(parts) != len(paths):
        raise ValueError("one list of parts for each file")
    library = _library()
    return (_InPython(paths, keep, parts, marks, threads) if library is None
            else _InRust(library, paths, keep, parts, marks, threads))


__all__ = ["Held", "begin"]

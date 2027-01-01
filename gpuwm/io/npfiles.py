"""NumPy's own files, read and written in Rust: ``.npz`` archives, ``.npy`` arrays, plain slabs and gzip files.

The names are NumPy's, so that a caller changes over by the module it asks: ``load``, ``savez``, ``savez_compressed``,
``save``, ``fromfile``.  The bytes go between the file and the array's memory in the project's library
(``tools/rustwx/crates/netcdf-writer/src/npz.rs``) on all cores; Python reads the names, the types and the shapes.

What differs from NumPy: every member is checked against its size and its CRC-32 before its values are used, a damaged
or cut-off file is refused with :class:`gpuwm.io.ncdata.NcFileError`, and pickled objects are never read or written.
"""
from __future__ import annotations

import ctypes
import io
import os
import threading
from collections.abc import Mapping

import numpy as np

from gpuwm.io import ncdata

_HEAD_BYTES = 4096
#: From this size on, an archive carries zipfile's 64-bit records; 0 is zipfile's own limit (a test lowers it).
ZIP64_FROM = 0
_STRETCH = 128 << 20
#: What the fields of an archive written in turns are copied to at a time (:func:`_turns`).
_TURN = 256 << 20


class _Member(ctypes.Structure):
    _fields_ = [("name", ctypes.c_char_p), ("name_len", ctypes.c_uint64), ("header", ctypes.c_char_p),
                ("header_len", ctypes.c_uint64), ("data", ctypes.c_void_p), ("data_len", ctypes.c_uint64)]


class _Rows(ctypes.Structure):
    _fields_ = [("width", ctypes.c_uint64), ("stride", ctypes.c_uint64), ("span", ctypes.c_uint64)]


class _Piece(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("len", ctypes.c_uint64)]


class _Job(ctypes.Structure):
    _fields_ = [("index", ctypes.c_uint64), ("skip", ctypes.c_uint64), ("out", ctypes.c_void_p),
                ("out_len", ctypes.c_uint64)]


_BOUND = None
_BOUND_LOCK = threading.Lock()


def _library():
    global _BOUND
    if _BOUND is not None:
        return _BOUND
    library = ncdata._library()
    p, size, u32, i32, u64, i64 = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_int32, ctypes.c_uint64,
                                   ctypes.c_int64)
    text = ctypes.c_char_p
    with _BOUND_LOCK:
        if _BOUND is None:
            for name, args, result in (
                    ("gpuwm_npz_write", [text, size, i64, u32, p, size, u32, size, u64, p], i32),
                    ("gpuwm_npy_write", [text, size, i64, u32, text, u64, p, u64], i32),
                    ("gpuwm_npz_open", [text, size, p, size, p], i32),
                    ("gpuwm_npz_close", [p], None),
                    ("gpuwm_npz_list", [p, p, p], i32),
                    ("gpuwm_npz_head", [p, size, p, size], i64),
                    ("gpuwm_npz_read", [p, p, size, size], i32),
                    ("gpuwm_file_read", [text, size, u64, p, u64], i32),
                    ("gpuwm_gzip_read", [text, size, p, p], i32),
                    ("gpuwm_file_write", [text, size, p, size, i32, size, u64, p, p], i32),
                    ("gpuwm_sha256", [p, u64, u64, p, p], i32),
                    ("gpuwm_file_sha256", [text, size, p], i32),
                    ("gpuwm_sha256_begin", [], p),
                    ("gpuwm_sha256_more", [p, p, size], i32),
                    ("gpuwm_sha256_rows", [p, p, u64, u64, u64], i32),
                    ("gpuwm_sha256_so_far", [p, p], i32),
                    ("gpuwm_sha256_file", [p, i64, u64, u64, p], i32),
                    ("gpuwm_sha256_end", [p, p], i32),
            ):
                function = getattr(library, name)
                function.argtypes = args
                function.restype = result
            rows = getattr(library, "gpuwm_npz_write_rows", None)
            if rows is not None:
                rows.argtypes = [text, size, i64, u32, p, size, p, u32, size, u64, p]
                rows.restype = i32
            _BOUND = library
    return _BOUND


def _workers(asked: int | None) -> int:
    """The threads to use: asked for, or ``GPUWM_NPZ_WRITE_THREADS``, or 0 (the library's choice: every core, 16 at
    most)."""
    if asked is not None:
        return max(1, int(asked))
    named = os.environ.get("GPUWM_NPZ_WRITE_THREADS")
    return max(1, int(named)) if named else 0


# ------------------------------------------------------------------ writing

def _row_layout(array):
    """Live width, row stride and span in bytes for uniformly padded C rows in a known allocation."""
    if (not isinstance(array, np.ndarray) or array.ndim < 2 or not array.nbytes
            or array.flags.c_contiguous or array.flags.f_contiguous or array.dtype.hasobject
            or array.dtype.fields is not None or array.strides[-1] != array.itemsize):
        return None
    width, step = array.shape[-1] * array.itemsize, array.strides[-2]
    if step <= width or step % array.itemsize:
        return None
    rows = 1
    for length, stride in zip(array.shape[-2::-1], array.strides[-2::-1]):
        if length > 1 and stride != rows * step:
            return None
        rows *= length
    span = (rows - 1) * step + width
    address = array.ctypes.data
    if span > np.iinfo(np.intp).max or address + span > np.iinfo(np.uintp).max:
        raise ValueError("padded array span overflows a memory address")

    # A tiled field keeps an owner between the logical view and its contiguous backing.
    owner = array.base
    seen = set()
    while not (isinstance(owner, np.ndarray) and (owner.flags.c_contiguous or owner.flags.f_contiguous)):
        if owner is None or id(owner) in seen:
            return None
        seen.add(id(owner))
        parent = getattr(owner, "base", None)
        if parent is None:
            try:
                owner = np.frombuffer(owner, dtype=np.uint8)
            except (TypeError, ValueError, BufferError):
                return None
        else:
            owner = parent
    if address < owner.ctypes.data or address + span > owner.ctypes.data + owner.nbytes:
        raise ValueError("padded array rows exceed their backing allocation")
    return width, step, span


def _npy_parts(value, *, padded=False):
    """The ``.npy`` header and values, keeping padded rows only when the writer accepts them."""
    array = np.asanyarray(value)
    if array.dtype.hasobject:
        raise ValueError("an object array cannot go into a pickle-free archive")
    if isinstance(array, np.ma.MaskedArray):
        array = array.data
    fmt = np.lib.format
    header = io.BytesIO()
    write_header = getattr(fmt, "_write_array_header", None)
    if write_header is not None:
        write_header(header, fmt.header_data_from_array_1_0(array), None)
    else:                                                    # pragma: no cover - older numpy
        fmt.write_array_header_1_0(header, fmt.header_data_from_array_1_0(array))
    if array.flags.f_contiguous and not array.flags.c_contiguous:
        array = array.T
    return header.getvalue(), array if padded else np.ascontiguousarray(array)


def _member_name(key: str) -> bytes:
    name = key + ".npy"                  # np.savez appends it to every key
    if not name.isascii():
        # zipfile would set the UTF-8 flag bit; every key here is ASCII, so refuse rather than write a header that has
        # not been compared with zipfile's.
        raise ValueError(f"archive member name {key!r} is not ASCII")
    return name.encode("ascii")


def _target(file):
    """(path, handle, 0 for the path or 1 for the handle) of a file to write; None where it has no descriptor."""
    if not hasattr(file, "write"):
        return (os.fsencode(os.fspath(file)) if os.name != "nt" else os.fspath(file).encode("utf-8")), 0, 0
    try:
        handle = file.fileno()
    except (AttributeError, OSError):                        # io.UnsupportedOperation is an OSError
        return None
    file.flush()
    if os.name == "nt":
        import msvcrt

        handle = msvcrt.get_osfhandle(handle)
    return b"", handle, 1


def write_archive(file, arrays, *, packed: bool = False, workers: int | None = None) -> int:
    """Write ``arrays`` (name -> array, in this order) to ``file``, a path or an open binary file; returns its size.

    Plain, the archive is byte for byte ``np.savez``'s; ``packed`` deflates each member where that halves it.
    """
    library = _library()
    write_rows = getattr(library, "gpuwm_npz_write_rows", None)
    layouts = {}
    if write_rows is not None:
        arrays = dict(arrays)                                    # retain the exact views checked below
        for key, value in arrays.items():
            layout = _row_layout(value)
            if layout is not None:
                layouts[key] = layout
    turns = [] if hasattr(file, "write") else _turns(arrays, layouts)
    if len(turns) > 1:
        return _write_in_turns(file, arrays, turns, packed=packed, workers=workers)
    kept = []                                                # what the pointers point at
    members = (_Member * len(arrays))()
    rows = (_Rows * len(arrays))() if layouts else None
    for index, (key, value) in enumerate(arrays.items()):
        member = members[index]
        name = _member_name(key)
        if key in layouts:
            rows[index] = _Rows(*layouts[key])
        header, data = _npy_parts(value, padded=key in layouts)
        kept.append((name, header, data))
        member.name, member.name_len = name, len(name)
        member.header, member.header_len = header, len(header)
        member.data, member.data_len = data.ctypes.data, data.nbytes
    size = ctypes.c_uint64(0)
    target = _target(file)
    if target is None:                                       # a file in memory
        import tempfile

        with tempfile.TemporaryFile() as real:
            total = write_archive(real, arrays, packed=packed, workers=workers)
            real.seek(0)
            file.write(real.read())
        return total
    path, handle, kind = target
    dest = path, len(path), handle, kind, ctypes.byref(members), len(members)
    options = int(packed), _workers(workers), ZIP64_FROM, ctypes.byref(size)
    if rows is None:
        code = library.gpuwm_npz_write(*dest, *options)
    else:
        code = write_rows(*dest, ctypes.byref(rows), *options)
    ncdata._check(library, code)
    if kind:
        file.seek(0, os.SEEK_END)
    return int(size.value)


def _turns(arrays, layouts=()) -> list:
    """The names of ``arrays`` in the turns their archive is written in; one turn where memory holds every copy.

    Count only views the library needs copied first. Earlier libraries need every padded field copied.
    A 450 x 369 x 122 tiled checkpoint exhausted 16 GB when these copies were all held until the archive was written.
    """
    turns, held, copies = [[]], 0, 0
    for key, value in arrays.items():
        flags = getattr(value, "flags", None)
        size = 0 if key in layouts or flags is None or flags.c_contiguous or flags.f_contiguous else value.nbytes
        if size and held and held + size > _TURN:
            turns.append([])
            held = 0
        turns[-1].append(key)
        held, copies = held + size, copies + size
    if len(turns) > 1:
        from gpuwm.core.optional_pinned import room

        if copies <= room():
            return [list(arrays)]
    return turns


def _write_in_turns(path, arrays, turns, *, packed: bool, workers: int | None) -> int:
    """:func:`write_archive` with the copies of one turn in memory at a time: the same bytes.

    Every turn is an archive behind the members written so far, over the directory of the turn before; the directory of
    the whole is written at the end.
    """
    import zipfile

    members, at = [], 0
    with open(path, "w+b") as file:
        for names in turns:
            file.seek(at)
            file.truncate()
            write_archive(file, {name: arrays[name] for name in names}, packed=packed, workers=workers)
            with zipfile.ZipFile(file) as written:
                members += written.infolist()
                at = written.start_dir
        with zipfile.ZipFile(file, "a") as whole:
            whole.filelist[:] = members
            whole.comment = b""                              # its close writes the directory anew
        return file.seek(0, os.SEEK_END)


def _named(args, kwds) -> dict:
    out = dict(kwds)
    for i, value in enumerate(args):
        key = f"arr_{i}"
        if key in out:
            raise ValueError(f"Cannot use un-named variables and keyword {key}")
        out[key] = value
    return out


def _npz_path(file):
    if hasattr(file, "write"):
        return file
    file = os.fspath(file)
    return file if file.endswith(".npz") else file + ".npz"


def savez(file, *args, allow_pickle: bool = False, **kwds) -> None:
    write_archive(_npz_path(file), _named(args, kwds))


def savez_compressed(file, *args, allow_pickle: bool = False, **kwds) -> None:
    write_archive(_npz_path(file), _named(args, kwds), packed=True)


def save(file, arr, allow_pickle: bool = False) -> None:
    """One array, as ``np.save`` writes it."""
    header, data = _npy_parts(arr)
    if not hasattr(file, "write"):
        file = os.fspath(file)
        file = file if file.endswith(".npy") else file + ".npy"
    target = _target(file)
    if target is None:                                       # a file in memory
        file.write(header)
        file.write(data.tobytes())
        return
    library, (path, handle, kind) = _library(), target
    ncdata._check(library, library.gpuwm_npy_write(path, len(path), handle, kind, header, len(header), data.ctypes.data,
                                                   data.nbytes), file if not kind else getattr(file, "name", "an array"))
    if kind:
        file.seek(0, os.SEEK_CUR)


# ------------------------------------------------------------------ reading

def _header(head: bytes, where: str):
    """(dtype, shape, Fortran order, header length) of the ``.npy`` bytes that begin with ``head``."""
    if head[:6] != b"\x93NUMPY" or len(head) < 12:
        raise ValueError(f"{where} is not a NumPy array")
    version = (head[6], head[7])
    if version == (1, 0):
        length = 10 + int.from_bytes(head[8:10], "little")
    elif version in ((2, 0), (3, 0)):
        length = 12 + int.from_bytes(head[8:12], "little")
    else:
        raise ValueError(f"{where} is written in .npy format {version}, which is newer than this reader")
    if length > len(head):
        return None, None, None, length
    import ast

    try:
        said = ast.literal_eval(head[10 if version == (1, 0) else 12:length].decode(
            "utf-8" if version == (3, 0) else "latin1"))
        dtype = np.lib.format.descr_to_dtype(said["descr"])
        shape, fortran = tuple(int(n) for n in said["shape"]), bool(said["fortran_order"])
    except (SyntaxError, ValueError, KeyError, TypeError) as error:
        raise ncdata.NcFileError(f"{where}: its .npy header is damaged ({error})") from error
    if dtype.hasobject:
        raise ValueError("Object arrays cannot be loaded when allow_pickle=False")
    return dtype, shape, fortran, length


def array_header(stream):
    """:func:`_header` of the array file open at ``stream``, which stands at its start; None for any other file."""
    head = stream.read(_HEAD_BYTES)
    if head[:6] != b"\x93NUMPY":
        return None
    found = _header(head, stream.name)
    if found[0] is None:
        found = _header(head + stream.read(found[3] - len(head)), stream.name)
        if found[0] is None:
            raise ncdata.NcFileError(f"{stream.name}: its header is cut off")
    return found


def _empty(dtype, shape, fortran: bool) -> np.ndarray:
    return np.empty(shape, dtype=dtype, order="F" if fortran else "C")


def _on_disk(file, *, anywhere: bool = False):
    """The path of an open file that stands at its start, so that the library reads it; None where there is none."""
    try:
        name, held = file.name, os.fstat(file.fileno())
        if isinstance(name, (str, os.PathLike)) and (anywhere or file.tell() == 0) and os.path.samestat(os.stat(name), held):
            return name
    except (AttributeError, OSError, ValueError):
        pass
    return None


class NpzFile(Mapping):
    """An archive open for reading: a mapping of the names to the arrays, read when they are asked for."""

    def __init__(self, file):
        library = _library()
        self._library, self._handle = library, None
        file = (_on_disk(file) or file) if hasattr(file, "read") else file
        if hasattr(file, "read"):
            name = getattr(file, "name", None)
            self._name = str(name) if isinstance(name, (str, os.PathLike)) else "the archive in memory"
            raw = file.read()
        elif isinstance(file, (bytes, bytearray, memoryview)):
            self._name, raw = "the archive in memory", bytes(file)
        else:
            self._name, raw = os.fspath(file), None
        path = self._name.encode("utf-8") if raw is not None or os.name == "nt" else os.fsencode(self._name)
        handle = ctypes.c_void_p()
        block = None if raw is None else ctypes.cast(ctypes.c_char_p(raw), ctypes.c_void_p)
        ncdata._check(library, library.gpuwm_npz_open(path, len(path), block, 0 if raw is None else len(raw),
                                                      ctypes.byref(handle)), self._name)
        self._handle = handle
        text, size = ctypes.c_void_p(), ctypes.c_size_t()
        library.gpuwm_npz_list(handle, ctypes.byref(text), ctypes.byref(size))
        self._at, self.files = {}, []
        for index, line in enumerate(ctypes.string_at(text, size.value).decode("utf-8").splitlines()):
            member, _size, _method = line.split("\t")
            self._at[member] = index
            self.files.append(member.removesuffix(".npy"))

    def _index(self, key: str) -> int:
        for name in (key, f"{key}.npy"):
            if name in self._at:
                return self._at[name]
        raise KeyError(f"{key} is not a file in the archive")

    def _head(self, index: int, key: str):
        cap = _HEAD_BYTES
        while True:
            buffer = ctypes.create_string_buffer(cap)
            n = self._library.gpuwm_npz_head(self._open(), index, buffer, cap)
            if n < 0:
                ncdata._check(self._library, int(-n), self._name)
            found = _header(buffer.raw[:n], f"{self._name}: {key}")
            if found[0] is not None:
                return found
            if found[3] <= cap or n < cap:
                raise ncdata.NcFileError(f"{self._name}: the header of {key} is cut off")
            cap = found[3]

    def _open(self):
        if self._handle is None:
            raise ValueError(f"{self._name} is closed")
        return self._handle

    def shape(self, key: str) -> tuple:
        """The shape of an array, without its values."""
        return self._head(self._index(key), key)[1]

    def dtype(self, key: str) -> np.dtype:
        return self._head(self._index(key), key)[0]

    def read_many(self, names=None, *, into=None, workers: int | None = None) -> dict:
        """Several arrays at once, on all cores.  ``into`` names arrays to fill in place of new ones (pinned memory)."""
        names = list(self.files if names is None else names)
        out, jobs = {}, (_Job * len(names))()
        for job, name in zip(jobs, names):
            index = self._index(name)
            dtype, shape, fortran, skip = self._head(index, name)
            array = None if into is None else into.get(name)
            if array is None:
                array = _empty(dtype, shape, fortran)
            elif array.shape != shape or array.dtype != dtype or not array.flags.c_contiguous or fortran:
                raise ValueError(f"{self._name}: {name} is {dtype}{shape}, and the memory for it {array.dtype}"
                                 f"{array.shape}")
            out[name] = array
            job.index, job.skip, job.out, job.out_len = index, skip, array.ctypes.data, array.nbytes
        ncdata._check(self._library, self._library.gpuwm_npz_read(self._open(), ctypes.byref(jobs), len(jobs),
                                                                  _workers(workers) if workers else 0), self._name)
        return out

    def __getitem__(self, key: str) -> np.ndarray:
        return self.read_many([key])[key]

    def __contains__(self, key) -> bool:
        return key in self._at or f"{key}.npy" in self._at

    def __iter__(self):
        return iter(self.files)

    def __len__(self) -> int:
        return len(self.files)

    def close(self) -> None:
        handle, self._handle = self._handle, None
        if handle is not None:
            self._library.gpuwm_npz_close(handle)

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except AttributeError:
            pass

    def __repr__(self) -> str:
        return f"NpzFile {self._name!r} with keys: {', '.join(self.files[:5])}{'...' if len(self.files) > 5 else ''}"


def read_slab(path, offset: int, array: np.ndarray) -> np.ndarray:
    """Fill ``array`` (contiguous) with the file's bytes from ``offset``, on all cores."""
    if not (array.flags.c_contiguous or array.flags.f_contiguous):
        raise ValueError("the memory for a slab must be contiguous")
    library = _library()
    raw = os.fsencode(os.fspath(path)) if os.name != "nt" else os.fspath(path).encode("utf-8")
    ncdata._check(library, library.gpuwm_file_read(raw, len(raw), offset, array.ctypes.data, array.nbytes), path)
    return array


class Pieces:
    """A file made of pieces of memory: ``write`` keeps each piece where it lies, :meth:`save` has the library write them.

    For a writer that hands out the memory of large values as it is, as ``pickle.dump(..., protocol=5)`` does with an
    array: Python forms the small bytes between the values and touches none of the values themselves.
    """

    def __init__(self) -> None:
        self._held: list = []
        self._small = bytearray()

    def write(self, data) -> int:
        view = memoryview(data).cast("B")
        if view.nbytes < 65536:
            self._small += view             # the memory of a small piece may be used again by the writer
        else:
            self._flush()
            self._held.append(np.frombuffer(view, dtype=np.uint8))
        return view.nbytes

    def _flush(self) -> None:
        if self._small:
            self._held.append(np.frombuffer(bytes(self._small), dtype=np.uint8))
            self._small = bytearray()

    def flush(self) -> None:
        """Nothing is written before :meth:`save`."""

    def tell(self) -> int:
        return sum(piece.nbytes for piece in self._held) + len(self._small)

    def save(self, path, *, durable: bool = False, threads: int = 0, block_bytes: int = 0):
        """Write the new file ``path`` and return its SHA-256; with ``block_bytes`` ``(whole, [of each block])``."""
        self._flush()
        blocks = np.empty((-(-self.tell() // block_bytes) if block_bytes else 0, 32), dtype=np.uint8)
        library = _library()
        rows = (_Piece * max(1, len(self._held)))(*((a.ctypes.data, a.nbytes) for a in self._held))
        digest = (ctypes.c_ubyte * 32)()
        raw = os.fsencode(os.fspath(path)) if os.name != "nt" else os.fspath(path).encode("utf-8")
        ncdata._check(library, library.gpuwm_file_write(raw, len(raw), rows, len(self._held), int(durable), threads,
                                                       block_bytes, digest, blocks.ctypes.data), path)
        whole = bytes(digest).hex()
        return (whole, [row.tobytes().hex() for row in blocks]) if block_bytes else whole


def _digests(array: np.ndarray, block_bytes: int, whole: bool):
    if not (array.flags.c_contiguous or array.flags.f_contiguous):
        raise ValueError("the memory must be contiguous")
    library = _library()
    digest = (ctypes.c_ubyte * 32)()
    blocks = np.empty((-(-array.nbytes // block_bytes) if block_bytes else 0, 32), dtype=np.uint8)
    ncdata._check(library, library.gpuwm_sha256(array.ctypes.data, array.nbytes, block_bytes, digest if whole else None,
                                                blocks.ctypes.data))
    return bytes(digest).hex(), [row.tobytes().hex() for row in blocks]


def sha256(array: np.ndarray) -> str:
    """SHA-256 of a contiguous array's bytes."""
    return _digests(array, 0, True)[0]


def sha256_file(path) -> str:
    """SHA-256 of a file's bytes."""
    library, digest = _library(), (ctypes.c_ubyte * 32)()
    raw = os.fsencode(os.fspath(path)) if os.name != "nt" else os.fspath(path).encode("utf-8")
    ncdata._check(library, library.gpuwm_file_sha256(raw, len(raw), digest), path)
    return bytes(digest).hex()


def sha256_stream(stream, between=lambda: None):
    """(size, SHA-256) of an open file from where it stands to its end, which is where it stands afterwards.

    ``between`` runs before and after and after each 128 MiB: what it raises ends the reading."""
    library, handle, at = _library(), stream.fileno(), stream.tell()
    if os.name == "nt":
        import msvcrt

        handle = msvcrt.get_osfhandle(handle)
    own, begun, got = library.gpuwm_sha256_begin(), at, ctypes.c_uint64()
    try:
        while True:
            between()
            ncdata._check(library, library.gpuwm_sha256_file(own, handle, at, _STRETCH, ctypes.byref(got)))
            at += got.value
            if got.value < _STRETCH:
                break
        between()
        digest, (own, over) = (ctypes.c_ubyte * 32)(), (None, own)
        ncdata._check(library, library.gpuwm_sha256_end(over, digest))
    finally:
        if own is not None:
            library.gpuwm_sha256_end(own, None)
    stream.seek(at)
    return at - begun, bytes(digest).hex()


class Sha256:
    """``hashlib.sha256`` for many arrays: ``update`` keeps a large piece where it lies, and the library counts what has
    gathered in one call, with the interpreter free for the thread that steps.  A piece must stay as it is until then."""

    #: Bytes gathered before the library counts them: a series that is loaded piece by piece is not held whole.
    GATHER = 64 << 20

    def __init__(self) -> None:
        self._library = _library()
        self._hash, self._held, self._size, self._small = self._library.gpuwm_sha256_begin(), [], 0, bytearray()

    def update(self, data) -> None:
        if isinstance(data, np.ndarray):            # any type of number, in C order
            if data.size and self._rows(data):
                return
            data = np.ascontiguousarray(data).reshape(-1).view(np.uint8) if data.size else b""
        view = memoryview(data)
        if view.nbytes < 65536:
            self._small += view if view.contiguous and view.format == "B" else view.tobytes()
            return
        self._flush()
        self._hold(np.frombuffer(view.cast("B"), dtype=np.uint8))
        if self._size >= self.GATHER:
            self._count()

    def update_file(self, stream, nbytes: int) -> int:
        """Count ``nbytes`` of an open file from where it stands, none of them held; how many there were."""
        self._count()
        handle, at, got = stream.fileno(), stream.tell(), ctypes.c_uint64()
        if os.name == "nt":
            import msvcrt

            handle = msvcrt.get_osfhandle(handle)
        done = 0
        while done < nbytes:
            take = min(_STRETCH, nbytes - done)
            ncdata._check(self._library, self._library.gpuwm_sha256_file(self._hash, handle, at + done, take,
                                                                         ctypes.byref(got)))
            done += got.value
            if got.value < take:
                break
        stream.seek(at + done)
        return done

    def _rows(self, data) -> bool:
        """Count an array whose rows alone lie apart, as a run in tiles keeps its fields, without a copy."""
        if data.flags.c_contiguous or data.ndim < 2 or (
                data.strides[-1] != data.itemsize or data.strides[-2] < data.shape[-1] * data.itemsize
                or any(data.shape[at] > 1 and data.strides[at] != data.strides[at + 1] * data.shape[at + 1]
                       for at in range(data.ndim - 2))):
            return False
        self._count()
        row = data.shape[-1] * data.itemsize
        ncdata._check(self._library, self._library.gpuwm_sha256_rows(self._hash, data.ctypes.data, data.nbytes // row, row,
                                                                     data.strides[-2]))
        return True

    def _hold(self, piece) -> None:
        self._held.append(piece)
        self._size += piece.nbytes

    def _flush(self) -> None:
        if self._small:
            self._hold(np.frombuffer(bytes(self._small), dtype=np.uint8))
            self._small = bytearray()

    def _count(self) -> None:
        self._flush()
        rows = (_Piece * max(1, len(self._held)))(*((a.ctypes.data, a.nbytes) for a in self._held))
        ncdata._check(self._library, self._library.gpuwm_sha256_more(self._hash, rows, len(self._held)))
        self._held, self._size = [], 0

    def digest(self) -> bytes:
        """The SHA-256 of everything given so far; more can be added after."""
        self._count()
        digest = (ctypes.c_ubyte * 32)()
        ncdata._check(self._library, self._library.gpuwm_sha256_so_far(self._hash, digest))
        return bytes(digest)

    def hexdigest(self) -> str:
        """The SHA-256 of everything given; nothing can be added after."""
        self._count()
        digest, (own, self._hash) = (ctypes.c_ubyte * 32)(), (self._hash, None)
        ncdata._check(self._library, self._library.gpuwm_sha256_end(own, digest))
        return bytes(digest).hex()

    def __del__(self) -> None:
        if getattr(self, "_hash", None):
            self._library.gpuwm_sha256_end(self._hash, None)
            self._hash = None


def sha256_blocks(array: np.ndarray, block_bytes: int) -> list:
    """SHA-256 of each ``block_bytes`` bytes of a contiguous array (the last block may be short), on every core."""
    return _digests(array, block_bytes, False)[1]


class Slabs(io.RawIOBase):
    """An open file whose large reads go through the library: for ``pickle.load``, which asks for a value's bytes with
    ``readinto`` of the value's own memory."""

    def __init__(self, path) -> None:
        super().__init__()
        self._path, self._file = path, open(path, "rb")

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._file.tell()

    def seek(self, offset, whence=0) -> int:
        return self._file.seek(offset, whence)

    def fileno(self) -> int:
        return self._file.fileno()

    def readline(self, size=-1):
        return self._file.readline(size)

    def read(self, size=-1):
        return self._file.read(size)

    def readinto(self, out) -> int:
        view = memoryview(out).cast("B")
        at = self._file.tell()
        if view.nbytes < 1 << 20 or os.fstat(self._file.fileno()).st_size < at + view.nbytes:
            return self._file.readinto(view)
        read_slab(self._path, at, np.frombuffer(view, dtype=np.uint8))
        self._file.seek(at + view.nbytes)
        return view.nbytes

    def close(self) -> None:
        self._file.close()
        super().close()


def fromfile(file, dtype=float, count: int = -1, sep: str = "", offset: int = 0) -> np.ndarray:
    """``np.fromfile`` for binary values: of a path, or of an open file from where it stands (which moves on)."""
    if sep:
        raise ValueError("only binary files are read here")
    dtype, stream, path = np.dtype(dtype), None, file
    if hasattr(file, "read"):
        stream, path = file, _on_disk(file, anywhere=True)
        if path is None:
            raise ValueError(f"{getattr(file, 'name', file)!r} is not a file on disk")
        offset += file.tell()
    held = max(0, os.stat(path).st_size - offset) // dtype.itemsize if dtype.itemsize else 0
    array = read_slab(path, offset, np.empty(held if count < 0 else min(count, held), dtype=dtype))
    if stream is not None:
        stream.seek(offset + array.nbytes)
    return array


def read_gzip(path) -> bytes:
    """The contents of a gzip file, checked."""
    library = _library()
    raw = os.fsencode(os.fspath(path)) if os.name != "nt" else os.fspath(path).encode("utf-8")
    block, size = ctypes.c_void_p(), ctypes.c_size_t()
    ncdata._check(library, library.gpuwm_gzip_read(raw, len(raw), ctypes.byref(block), ctypes.byref(size)), path)
    try:
        return ctypes.string_at(block, size.value) if size.value else b""
    finally:
        library.gpuwm_ncread_free(block, size)


def load(file, mmap_mode=None, allow_pickle: bool = False, **_ignored):
    """``np.load``: an :class:`NpzFile` for an archive, an array for a ``.npy`` file."""
    if allow_pickle:
        raise ValueError("pickled objects are not read here")
    file = (_on_disk(file) or file) if hasattr(file, "read") else file
    if hasattr(file, "read"):
        raw = file.read()
    elif isinstance(file, (bytes, bytearray, memoryview)):
        raw = bytes(file)
    else:
        raw = None
    if raw is None:
        with open(file, "rb") as stream:
            head = stream.read(_HEAD_BYTES)
    else:
        head = raw[:_HEAD_BYTES]
    if head[:4] in (b"PK\x03\x04", b"PK\x05\x06"):
        return NpzFile(file if raw is None else raw)
    if not head:
        raise EOFError("No data left in file")
    where = str(file) if raw is None else "the array in memory"
    found = _header(head, where)
    if found[0] is None:
        head = raw[:found[3]] if raw is not None else open(file, "rb").read(found[3])
        found = _header(head, where)
        if found[0] is None:
            raise ncdata.NcFileError(f"{where}: its header is cut off")
    dtype, shape, fortran, skip = found
    if raw is not None:
        array = _empty(dtype, shape, fortran)
        if len(raw) - skip < array.nbytes:
            raise ncdata.NcFileError(f"{where} is cut off: {array.nbytes} bytes of values, and {len(raw) - skip} are there")
        ctypes.memmove(array.ctypes.data, raw[skip:skip + array.nbytes], array.nbytes)
        return array
    if mmap_mode:
        return np.memmap(file, dtype=dtype, shape=shape, order="F" if fortran else "C", mode=mmap_mode, offset=skip)
    return read_slab(file, skip, _empty(dtype, shape, fortran))

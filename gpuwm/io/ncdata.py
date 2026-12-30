"""NetCDF files through the project's own Rust library: read, write, change.  No C library is loaded.

A module that used netCDF4 changes over by its import line::

    from gpuwm.io import ncdata as netCDF4          # netCDF4.Dataset(path), netCDF4.default_fillvals ...
    from gpuwm.io.ncdata import Dataset

The classes answer as netCDF4-python's do: ``Dataset``, ``variables``, ``dimensions``, ``groups``, attributes,
slices and index arrays, masked and scaled values, ``createVariable`` and the modes "r", "w", "x", "a", "r+".  Values
are read by ``tools/rustwx/crates/netcdf-writer`` (its ``read`` module) straight into the numpy array that is handed
back, on every core, and there is no process-wide lock: threads may read at the same time.  Python here sorts out
names, shapes and attributes; it touches no value except where a scale factor is applied to packed integers.

What netCDF4-python does not have:

* ``variable.read_into(array, key)``: straight into an array that exists (a pinned buffer on its way to a card).
* ``dataset.read_many({name: array or None})``: many variables in one go, all cores on all of them.

Files read: classic, 64-bit offset, CDF-5, and NetCDF-4/HDF5 (every chunk index, deflate, shuffle, fletcher32, lzf).
A damaged or cut-off file raises ``OSError`` with the byte counts.  A file being written ("w") is kept in memory and
written at ``close()``/``sync()``; "a" and "r+" write changed values into the file in place where its structure stays,
and otherwise write a new file beside it and rename that over the old one.
"""
from __future__ import annotations

import atexit
import ctypes
import json
import math
import os
import re
import sys
import threading
import warnings
import weakref
from datetime import datetime, timedelta, timezone

import numpy as np

__all__ = ["Dataset", "Group", "Variable", "Dimension", "MFDataset", "default_fillvals", "chartostring", "stringtochar",
           "stringtoarr", "num2date", "date2num", "NcFileError"]

#: Fill values of the netCDF library, by dtype without its byte order.
default_fillvals = {"S1": "\x00", "i1": -127, "u1": 255, "i2": -32767, "u2": 65535, "i4": -2147483647, "u4": 4294967295,
                    "i8": -9223372036854775806, "u8": 18446744073709551614, "f4": 9.969209968386869e+36,
                    "f8": 9.969209968386869e+36}
is_native_little = np.dtype("<f4").newbyteorder("=") == np.dtype("<f4") and sys.byteorder == "little"
is_native_big = not is_native_little

_CODES = {"i1": 1, "S1": 2, "i2": 3, "i4": 4, "f4": 5, "f8": 6, "u1": 7, "u2": 8, "u4": 9, "i8": 10, "u8": 11}
_DTYPES = {code: name for name, code in _CODES.items()}
_TEXT = 12
_FORMATS = {"NETCDF3_CLASSIC": 1, "NETCDF3_64BIT_OFFSET": 2, "NETCDF3_64BIT": 2, "NETCDF3_64BIT_DATA": 5, "NETCDF4": 3,
            "NETCDF4_CLASSIC": 4}


class NcFileError(OSError):
    """The library refused a file: damaged, cut off, or in a form it does not decode (the message says which).

    ``damaged`` is false when the file itself could not be read (a disk that does not answer): that says nothing
    about its contents.
    """

    damaged = True


# ------------------------------------------------------------------ library

class _Slab(ctypes.Structure):
    _fields_ = [("var", ctypes.c_uint64), ("rank", ctypes.c_uint64), ("start", ctypes.c_void_p),
                ("count", ctypes.c_void_p), ("stride", ctypes.c_void_p), ("out", ctypes.c_void_p),
                ("out_bytes", ctypes.c_uint64)]


class _VarOptions(ctypes.Structure):
    _fields_ = [("deflate", ctypes.c_int32), ("shuffle", ctypes.c_int32), ("fletcher32", ctypes.c_int32),
                ("big_endian", ctypes.c_int32), ("layout", ctypes.c_int32), ("no_fill", ctypes.c_int32),
                ("chunks", ctypes.c_void_p), ("fill", ctypes.c_void_p)]


_READ_ABI = 3
_LIB = None
_LIB_LOCK = threading.Lock()


def _library():
    global _LIB
    if _LIB is not None:
        return _LIB
    from gpuwm.io import nc_writer_bridge

    library = nc_writer_bridge.load()
    with _LIB_LOCK:
        if _LIB is None:
            _LIB = _bind(library)
    return _LIB


def _bind(library):
    p, size, u32, i32, u64, i64 = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_int32, ctypes.c_uint64,
                                   ctypes.c_int64)
    text = ctypes.c_char_p
    where = getattr(library, "_name", "the NetCDF library")
    try:
        for name, args, result in (
                ("gpuwm_ncread_abi_version", [], u32),
                ("gpuwm_ncread_last_error", [p, size], size),
                ("gpuwm_ncread_open", [text, size, p], i32),
                ("gpuwm_ncread_open_memory", [text, size, p, size, p], i32),
                ("gpuwm_ncread_close", [p], None),
                ("gpuwm_ncread_describe", [p, p, p], i32),
                ("gpuwm_ncread_slabs", [p, p, size, size], i32),
                ("gpuwm_ncread_text", [p, u64, size, p, p, p, p, p], i32),
                ("gpuwm_ncread_free", [p, size], None),
                ("gpuwm_ncread_mask", [u32, p, size, p, size, i32, p, p, p, p], i64),
                ("gpuwm_ncread_lay", [p, p, p, p, p, size, size], i32),
                ("gpuwm_ncedit_slabs", [p, text, size, p, size, size], i32),
                ("gpuwm_ncbuild_new", [u32], p),
                ("gpuwm_ncbuild_free", [p], None),
                ("gpuwm_ncbuild_dim", [p, text, size, u64, i32], i64),
                ("gpuwm_ncbuild_var", [p, text, size, u32, size, p, p], i64),
                ("gpuwm_ncbuild_att", [p, i64, text, size, u32, size, p], i32),
                ("gpuwm_ncbuild_data", [p, u64, p, size], i32),
                ("gpuwm_ncbuild_text", [p, u64, p, size], i32),
                ("gpuwm_ncbuild_copy", [p, u64, p, u64], i32),
                ("gpuwm_ncbuild_write", [p, text, size, u64, size], i32),
        ):
            function = getattr(library, name)
            function.argtypes = args
            function.restype = result
        found = int(library.gpuwm_ncread_abi_version())
    except AttributeError as error:
        found = str(error)
    if found != _READ_ABI:
        from gpuwm import native_package
        from gpuwm.io.nc_writer_bridge import checkout_build_command

        raise RuntimeError(
            f"{where} is older than this gpuwm: it cannot read NetCDF files (it answers {found}, {_READ_ABI} is needed). "
            f"Rebuild it ({checkout_build_command()}), or on an installed wheel run "
            f"{native_package.stage_command('netcdf_writer')}.")
    return library


def _message(library) -> str:
    n = library.gpuwm_ncread_last_error(None, 0)
    buffer = ctypes.create_string_buffer(n)
    library.gpuwm_ncread_last_error(buffer, n)
    return buffer.raw[:n].decode("utf-8", "replace")


def _check(library, code: int, path=None) -> None:
    if code == 0:
        return
    message = _message(library)
    if code == 2:
        raise FileNotFoundError(2, "No such file or directory", str(path)) if path is not None else \
            FileNotFoundError(message)
    if code == 53:
        raise IndexError(message)
    if code == 54:
        raise RuntimeError(message)
    error = NcFileError(message)
    error.damaged = code != 5
    said = re.search(r"\(os error (\d+)\)", message) if code == 5 else None
    if said:                                     # the system's own number: "too many open files" is not a bad file
        number = int(said.group(1))
        error.errno = OSError(0, "", None, number).errno if os.name == "nt" else number
        error.strerror, error.filename = message, None if path is None else str(path)
    raise error


def _u64(values) -> np.ndarray:
    return np.asarray(values, dtype=np.uint64)


# --------------------------------------------------------------- attributes

class _Att:
    """An attribute as the file has it: a type code and its bytes (a list of bytes for text values)."""

    __slots__ = ("code", "raw", "_value")

    def __init__(self, code: int, raw):
        self.code, self.raw, self._value = code, raw, None

    def value(self, name: str = "", encoding: str = "utf-8"):
        if self.code == 0:
            raise KeyError(f"attribute {name} holds {self.raw}, which is not decoded")
        if self.code == 2:
            if name == "_FillValue":
                return self.raw
            return self.raw.decode(encoding, "replace").replace("\x00", "")
        if self.code == _TEXT:
            words = [w.decode(encoding, "replace").replace("\x00", "") for w in self.raw]
            return words[0] if len(words) == 1 else words
        array = np.frombuffer(self.raw, dtype=_DTYPES[self.code]).copy()
        return array[0] if array.size == 1 else array

    def count(self) -> int:
        return len(self.raw) if self.code in (2, _TEXT) else len(self.raw) // np.dtype(_DTYPES[self.code]).itemsize


def _make_att(value, data_model: str, *, text: bool = False) -> _Att:
    """What netCDF4-python stores for ``value``."""
    old = data_model.startswith("NETCDF3") or data_model == "NETCDF4_CLASSIC"
    if isinstance(value, _Att):
        return value
    if isinstance(value, bytes):
        return _Att(2, value or b"\x00")
    array = np.ma.filled(value) if isinstance(value, np.ma.MaskedArray) else np.array(value)
    if array.ndim > 1:
        raise ValueError("multi-dimensional array attributes not supported")
    if array.dtype.kind == "O":
        array = np.array([str(v) for v in np.ravel(array)] if array.shape else str(array.item()))
    if array.dtype.kind in "SU":
        words = [w if isinstance(w, bytes) else str(w).encode("utf-8") for w in np.ravel(array).tolist()]
        if array.size > 1:
            if old:
                raise OSError("array string attributes can only be written with NETCDF4")
            return _Att(_TEXT, words)
        word = words[0] if words else b""
        if not old and (text or (array.dtype.kind == "U" and not word.isascii())):
            return _Att(_TEXT, [word])
        return _Att(2, word or b"\x00")
    kind = array.dtype.str[1:]
    if kind == "i8" and old and data_model != "NETCDF3_64BIT_DATA":
        array = array.astype("i4")
    elif kind == "b1" or kind not in _CODES:
        raise TypeError(f"illegal data type for attribute, must be one of {sorted(_CODES)}, got {kind}")
    if data_model in ("NETCDF3_CLASSIC", "NETCDF3_64BIT_OFFSET") and array.dtype.str[1:] not in (
            "i1", "i2", "i4", "f4", "f8"):
        raise TypeError(f"an attribute of type {array.dtype.str[1:]} does not fit a {data_model} file")
    array = np.ascontiguousarray(array).astype(array.dtype.newbyteorder("="), copy=False)
    return _Att(_CODES[array.dtype.str[1:]], array.tobytes())


class _Attributed:
    """Attribute access shared by datasets, groups and variables."""

    __slots__ = ()

    def ncattrs(self) -> list:
        return list(self._atts)

    def getncattr(self, name: str, encoding: str = "utf-8"):
        att = self._atts.get(name)
        if att is None:
            raise AttributeError(f"NetCDF: Attribute not found: {name!r}")
        return att.value(name, encoding)

    def _attribute(self, name: str):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        atts = object.__getattribute__(self, "_atts")
        att = atts.get(name)
        if att is None:
            raise AttributeError(f"NetCDF: Attribute not found: {name!r}")
        return att.value(name)

    @property
    def __dict__(self):
        return {name: att.value(name) for name, att in self._atts.items() if att.code}

    def _set_att(self, name: str, value, *, text: bool = False) -> None:
        root = self._root()
        root._writable()
        self._atts[name] = _make_att(value, root.data_model, text=text)
        root._restructured = True

    def setncattr(self, name: str, value) -> None:
        self._set_att(name, value)

    def setncattr_string(self, name: str, value) -> None:
        self._set_att(name, value, text=True)

    def setncatts(self, atts) -> None:
        for name, value in atts.items():
            self._set_att(name, value)

    def delncattr(self, name: str) -> None:
        root = self._root()
        root._writable()
        if name not in self._atts:
            raise AttributeError(f"NetCDF: Attribute not found: {name!r}")
        del self._atts[name]
        root._restructured = True

    def renameAttribute(self, old: str, new: str) -> None:
        self._root()._writable()
        if old not in self._atts:
            raise AttributeError(f"NetCDF: Attribute not found: {old!r}")
        items = [(new if name == old else name, att) for name, att in self._atts.items()]
        self._atts.clear()
        self._atts.update(items)
        self._root()._restructured = True


# --------------------------------------------------------------- dimensions

def _holder(grp):
    """How a variable or a dimension keeps its dataset: alive, unless it was opened with ``keepweakref=True``."""
    return weakref.ref(grp) if grp._root().keepweakref else lambda: grp


class Dimension:
    """A dimension: its name, its length, and whether it is unlimited."""

    __slots__ = ("_name", "_size", "_unlimited", "_grp", "__weakref__")

    def __init__(self, grp, name: str, size=None):
        self._name = name
        self._unlimited = size is None
        self._size = 0 if size is None else int(size)
        self._grp = _holder(grp)

    @property
    def name(self) -> str:
        return self._name

    @name.setter
    def name(self, value):
        raise AttributeError("name cannot be altered")

    @property
    def size(self) -> int:
        return self._size

    def group(self):
        return self._grp()

    def isunlimited(self) -> bool:
        return self._unlimited

    def __len__(self) -> int:
        return self._size

    def __repr__(self) -> str:
        if self._unlimited:
            return f"{type(self)} (unlimited): name = '{self._name}', size = {self._size}"
        return f"{type(self)}: name = '{self._name}', size = {self._size}"


# ---------------------------------------------------------------- selection

def _selection(key, shape, dims=None, put_shape=None):
    """``key`` as one entry per axis: ``(kind, start, count, step, index)``.

    kind "i" is a single index (the axis goes away), "s" a slice, "l" a list of indices (taken axis by axis, as
    netCDF4 does).  With ``put_shape`` (the shape of the values being written) slices may run past the end of an
    unlimited dimension.
    """
    if not isinstance(key, tuple):
        key = (key,)
    rank = len(shape)
    if any(k is Ellipsis for k in key):
        at = next(i for i, k in enumerate(key) if k is Ellipsis)
        rest = key[at + 1:]
        if any(k is Ellipsis for k in rest):
            raise IndexError("At most one ellipsis allowed in a slicing expression")
        key = key[:at] + (slice(None),) * max(0, rank - len(key) + 1) + rest
    if len(key) == 1 and rank > 1:
        whole = np.asarray(key[0]) if not isinstance(key[0], slice) else None
        if whole is not None and whole.dtype == bool and whole.ndim > 1:
            raise IndexError("Index cannot be multidimensional")
    if len(key) > rank:
        if rank == 0 and all(isinstance(k, slice) and k == slice(None) or (np.ndim(k) == 0 and k == 0) for k in key):
            return []
        raise IndexError("Too many indices for the variable")
    key = key + (slice(None),) * (rank - len(key))
    out = []
    kept = [i for i, k in enumerate(key) if isinstance(k, slice) or np.ndim(k)]
    for axis, (k, n) in enumerate(zip(key, shape)):
        grows = put_shape is not None and dims is not None and dims[axis].isunlimited()
        if isinstance(k, slice):
            step = 1 if k.step is None else int(k.step)
            if step == 0:
                raise ValueError("slice step cannot be zero")
            if not grows or step < 0:
                start, stop, step = k.indices(n)
                out.append(("s", start, len(range(start, stop, step)), step, None))
                continue
            start = 0 if k.start is None else int(k.start)
            start = start + n if start < 0 else start
            if k.stop is not None:
                stop = int(k.stop)
                stop = max(stop + n, 0) if stop < 0 else stop
            else:
                # As long as the values being written, or as long as the dimension already is.
                place = len(kept) - kept.index(axis)
                given = put_shape[-place] if place <= len(put_shape) else None
                stop = n if given in (None, 1) and n > start else start + (given or 1) * step
                if given not in (None, 1):
                    stop = max(stop, start + given * step - step + 1)
            out.append(("s", start, len(range(start, stop, step)), step, None))
            continue
        index = np.asarray(k)
        if index.dtype == bool:
            if index.ndim != 1 or index.size != n:
                raise IndexError("boolean index array does not fit the dimension")
            index = np.flatnonzero(index)
        elif index.dtype.kind not in "iu":
            if index.size == 0:
                index = index.astype(np.int64)
            else:
                raise IndexError("only integers, slices (`:`), ellipsis (`...`), and 1-d integer or boolean arrays are "
                                 "valid indices")
        if index.ndim > 1:
            raise IndexError("Index cannot be multidimensional")
        if index.ndim == 0:
            i = int(index)
            if i < 0:
                i += n
            if i < 0 or (i >= n and not grows):
                raise IndexError("index exceeds dimension bounds")
            out.append(("i", i, 1, 1, None))
            continue
        index = index.astype(np.int64)
        index = np.where(index < 0, index + n, index)
        if index.size and (index.min() < 0 or (index.max() >= n and not grows)):
            raise IndexError("integer index exceeds dimension size")
        steps = np.diff(index)
        if index.size == 0:
            out.append(("s", 0, 0, 1, None))
        elif index.size == 1:
            out.append(("s", int(index[0]), 1, 1, None))
        elif steps[0] != 0 and (steps == steps[0]).all():
            out.append(("s", int(index[0]), index.size, int(steps[0]), None))
        else:
            out.append(("l", 0, index.size, 1, index))
    return out


def _runs(index: np.ndarray):
    """Pieces ``(place, start, count)`` of consecutive indices."""
    cut = np.flatnonzero(np.diff(index) != 1) + 1
    begin = np.concatenate(([0], cut))
    end = np.concatenate((cut, [index.size]))
    return [(int(b), int(index[b]), int(e - b)) for b, e in zip(begin, end)]


# ---------------------------------------------------------------- variables

_VARIABLE_OWN = frozenset((
    "_atts", "_dims", "_info", "_number", "_grp", "_name", "_dtype", "_data", "_dirty", "_options", "_whole", "mask",
    "scale", "always_mask", "chartostring", "_ncstring_attrs__", "_nofill", "auto_complex"))


class Variable(_Attributed):
    """One variable.  ``variable[key]`` reads, ``variable[key] = values`` writes."""

    __slots__ = tuple(_VARIABLE_OWN) + ("__weakref__",)
    __orthogonal_indexing__ = True

    def __init__(self, grp, name: str, dtype, dims, *, atts=None, info=None, number=None, options=None):
        put = object.__setattr__
        put(self, "_grp", _holder(grp))
        put(self, "_name", name)
        put(self, "_dtype", dtype)
        put(self, "_dims", tuple(dims))
        put(self, "_atts", {} if atts is None else atts)
        put(self, "_info", info)
        put(self, "_number", number)
        put(self, "_options", options or {})
        put(self, "_data", None)
        put(self, "_dirty", False)
        put(self, "_whole", None)
        put(self, "_nofill", False)
        put(self, "mask", True)
        put(self, "scale", True)
        put(self, "always_mask", True)
        put(self, "chartostring", True)
        put(self, "_ncstring_attrs__", False)
        put(self, "auto_complex", False)

    # -- what it is

    def _root(self):
        grp = self._grp()
        if grp is None:
            raise ReferenceError("the dataset of this variable is gone; keep the Dataset while its variables are used")
        return grp._root()

    def group(self):
        return self._grp()

    @property
    def name(self) -> str:
        return self._name

    @property
    def dtype(self):
        return self._dtype

    @property
    def datatype(self):
        return self._dtype

    @property
    def dimensions(self) -> tuple:
        return tuple(d._name for d in self._dims)

    @property
    def shape(self) -> tuple:
        return tuple(d._size for d in self._dims)

    @property
    def ndim(self) -> int:
        return len(self._dims)

    @property
    def size(self) -> int:
        return math.prod(self.shape)

    def __len__(self) -> int:
        if not self._dims:
            raise TypeError("len() of unsized object")
        return self.shape[0]

    def get_dims(self) -> tuple:
        return self._dims

    def __getattr__(self, name: str):
        return self._attribute(name)

    def __setattr__(self, name: str, value) -> None:
        if name in _VARIABLE_OWN:
            object.__setattr__(self, name, value)
        elif name in ("dtype", "dimensions", "shape", "ndim", "size", "name", "datatype"):
            if name == "name":
                raise AttributeError("name cannot be altered")
            raise AttributeError(f"'{name}' is one of the reserved attributes, cannot rebind")
        elif name == "_FillValue":
            raise AttributeError("_FillValue attribute must be set when variable is created (using fill_value keyword "
                                 "to createVariable)")
        else:
            self._set_att(name, value)

    def __delattr__(self, name: str) -> None:
        self.delncattr(name)

    def endian(self) -> str:
        order = getattr(self._dtype, "byteorder", "=")
        if order in "=|":
            stored = self._info is not None and self._root().disk_format == "HDF5"
            if not stored or self._dtype is str or self._dtype.kind == "S":
                return "native"
            return "big" if self._info["big"] else "little"
        return "big" if order == ">" else "little"

    def filters(self):
        if not self._root().data_model.startswith("NETCDF4"):
            return None
        o = self._storage()
        return {"zlib": o["deflate"] is not None, "szip": False, "zstd": o.get("zstd") is not None, "bzip2": False, "blosc": False,
                "shuffle": bool(o["shuffle"]), "complevel": o["deflate"] or o.get("zstd") or 0, "fletcher32": bool(o["fletcher32"])}

    def chunking(self):
        if not self._root().data_model.startswith("NETCDF4"):
            return None
        chunks = self._storage()["chunks"]
        return "contiguous" if chunks is None else list(chunks)

    def _storage(self) -> dict:
        if self._info is not None:
            return self._info
        o = dict(deflate=None, shuffle=0, fletcher32=0, chunks=None)
        o.update(self._options)
        if o["chunks"] is None and not o.get("contiguous") and self._dims and (
                o["deflate"] is not None or o["fletcher32"] or any(d._unlimited for d in self._dims)):
            o["chunks"] = tuple(1 if d._unlimited and len(self._dims) > 1 else max(d._size, 1) for d in self._dims)
        return o

    def quantization(self):
        return None

    def __repr__(self) -> str:
        lines = [repr(type(self)), f"{self._dtype} {self._name}({', '.join(self.dimensions)})"]
        for name, att in self._atts.items():
            lines.append(f"    {name}: {att.value(name) if att.code else att.raw}")
        lines.append(f"current shape = {self.shape}")
        return "\n".join(lines)

    def __array__(self, dtype=None, copy=None):
        values = np.ma.filled(self[...]) if isinstance(self[...], np.ma.MaskedArray) else np.asarray(self[...])
        return values if dtype is None else values.astype(dtype)

    # -- how values come back

    def set_auto_maskandscale(self, on) -> None:
        self.mask = self.scale = bool(on)

    def set_auto_scale(self, on) -> None:
        self.scale = bool(on)

    def set_auto_mask(self, on) -> None:
        self.mask = bool(on)

    def set_always_mask(self, on) -> None:
        self.always_mask = bool(on)

    def set_auto_chartostring(self, on) -> None:
        self.chartostring = bool(on)

    def set_ncstring_attrs(self, on) -> None:
        self._ncstring_attrs__ = bool(on)

    def set_var_chunk_cache(self, size=None, nelems=None, preemption=None) -> None:
        """The library keeps partly read chunks by itself; the numbers are not needed."""

    def get_var_chunk_cache(self):
        return (256 << 20, 1009, 0.75)

    def set_collective(self, on) -> None:
        """Parallel HDF5 has no meaning here: every read uses the cores of this computer."""

    def use_nc_get_vars(self, on) -> None:
        """Strides are always read in one go."""

    def get_fill_value(self):
        att = self._atts.get("_FillValue")
        if att is not None:
            return att.value("_FillValue")
        if self._nofill or (self._info is not None and self._info["fill"] is None):
            return None
        return np.array(default_fillvals[self._dtype.str[1:]], self._dtype) if self._dtype is not str else ""

    # -- reading

    def _native(self) -> np.dtype:
        return self._dtype.newbyteorder("=")

    def _read(self, selection, out=None) -> np.ndarray:
        """Stored values of a selection, every axis kept (a single index has length 1)."""
        shape = tuple(s[2] for s in selection)
        self._keep_up()
        if self._data is not None:
            data = self._full()
            for axis, (kind, start, count, step, index) in enumerate(selection):
                at = (slice(None),) * axis
                if kind == "l":
                    data = data[at + (index,)]
                else:
                    stop = start + count * step
                    data = data[at + (slice(start, None if stop < 0 else stop, step),)]
            data = data.reshape(shape)
            return _lay(np.empty(shape, dtype=data.dtype) if out is None else out, data)
        root = self._root()
        if self._info is None or root._handle is None:
            # Created and not written yet.
            data = np.full(shape, self._fill_word(), dtype=self._native())
            if out is None:
                return data
            out[...] = data
            return out
        return self._stored(selection, out)

    def _keep_up(self) -> None:
        """A variable that has become longer than the file has it is held in memory from then on."""
        if self._data is None and self._info is not None and self._root()._handle is not None and \
                tuple(self._info["shape"]) != self.shape:
            self._load()

    def _stored(self, selection, out=None) -> np.ndarray:
        """Values of a selection from the file."""
        shape = tuple(s[2] for s in selection)
        dtype = self._native()
        if out is None:
            out = np.empty(shape, dtype=dtype)
        lists = [a for a, s in enumerate(selection) if s[0] == "l"]
        if not lists:
            self._slabs([(selection, out)])
            return out
        # Index lists: runs of neighbours are read as slabs; many short runs as the box around them.
        axis = lists[0]
        index = selection[axis][4]
        pieces = _runs(index)
        low, high = int(index.min()), int(index.max())
        if len(pieces) > 64 and high - low < 8 * index.size:
            box = list(selection)
            box[axis] = ("s", low, high - low + 1, 1, None)
            np.take(self._stored(box), index - low, axis=axis, out=out)
            return out
        todo = []
        for place, start, count in pieces:
            part = list(selection)
            part[axis] = ("s", start, count, 1, None)
            values = self._stored(part) if len(lists) > 1 else np.empty(
                tuple(s[2] for s in part), dtype=dtype)
            todo.append((place, count, part, values))
        if len(lists) == 1:
            self._slabs([(part, values) for _, _, part, values in todo])
        for place, count, _, values in todo:
            out[(slice(None),) * axis + (slice(place, place + count),)] = values
        return out

    def _slabs(self, requests) -> None:
        """Read ``(selection, array)`` pairs: slices only, arrays C-contiguous in native order."""
        library = _library()
        root = self._root()
        table = (_Slab * len(requests))()
        keep, flips = [], []
        for slot, (selection, out) in zip(table, requests):
            _slot(slot, self._number, selection, out, keep)
            back = tuple(slice(None, None, -1) if s[3] < 0 and s[2] > 1 else slice(None) for s in selection)
            if any(b.step for b in back):
                flips.append((out, back))
        handle = root._open_handle()
        _check(library, library.gpuwm_ncread_slabs(handle, table, len(requests), 0))
        for out, back in flips:
            out[...] = out[back].copy()

    def read_into(self, out: np.ndarray, key=Ellipsis) -> np.ndarray:
        """Read ``self[key]`` as it is stored (no mask, no scale) into ``out``, which must be C-contiguous."""
        selection = _selection(key, self.shape)
        want = tuple(s[2] for s in selection if s[0] != "i")
        if out.dtype != self._native() or not out.flags.c_contiguous or out.size != math.prod(want):
            raise ValueError(f"{self._name}: a C-contiguous {self._native()} array of shape {want} is needed, got "
                             f"{out.dtype} {out.shape}")
        self._read(selection, out.reshape(tuple(s[2] for s in selection)))
        return out

    def _read_text(self, selection) -> np.ndarray:
        self._keep_up()
        if self._data is not None:
            return self._read(selection)
        if self._info is None or self._root()._handle is None:
            out = np.empty(tuple(s[2] for s in selection), dtype=object)
            out[...] = ""
            return out
        return self._stored_text(selection)

    def _stored_text(self, selection) -> np.ndarray:
        shape = tuple(s[2] for s in selection)
        out = np.empty(shape, dtype=object)
        boxes = [(s[1] if s[3] > 0 else s[1] + (s[2] - 1) * s[3], s[2], abs(s[3])) if s[0] != "l" else
                 (int(s[4].min()), int(s[4].max() - s[4].min()) + 1, 1) for s in selection]
        if 0 in shape:
            return out
        library = _library()
        start, count, stride = (_u64([b[i] for b in boxes]) for i in range(3))
        block, size = ctypes.c_void_p(), ctypes.c_size_t()
        _check(library, library.gpuwm_ncread_text(
            self._root()._open_handle(), self._number, len(boxes), start.ctypes.data, count.ctypes.data,
            stride.ctypes.data, ctypes.byref(block), ctypes.byref(size)))
        try:
            raw = ctypes.string_at(block, size.value) if size.value else b""
        finally:
            library.gpuwm_ncread_free(block, size)
        words = np.array(_unpack(raw) + [None], dtype=object)[:-1].reshape([b[1] for b in boxes])
        for i, word in enumerate(words.flat):
            words.flat[i] = word.decode("utf-8", "replace")
        for axis, s in enumerate(selection):
            at = (slice(None),) * axis
            if s[0] == "l":
                words = words[at + (s[4] - boxes[axis][0],)]
            elif s[3] < 0:
                words = words[at + (slice(None, None, -1),)]
        return words

    def __getitem__(self, key):
        selection = _selection(key, self.shape)
        squeeze = tuple(0 if s[0] == "i" else slice(None) for s in selection)
        if self._dtype is str:
            data = self._read_text(selection)[squeeze]
            return data.item() if isinstance(data, np.ndarray) and data.shape == () else data
        if self._dtype is None:
            self._read(selection)  # refuses, by name
        data = self._read(selection)
        if self.mask:
            data = self._masked(data)
        elif self.scale and self._unsigned() and data.dtype.kind == "i":
            data = data.view(f"u{data.dtype.itemsize}")
        data = data[squeeze] if selection else data.reshape(())
        if self.mask:
            if not isinstance(data, np.ma.MaskedArray):
                data = np.ma.masked_array(data)
            if data is not np.ma.masked and data.shape == () and np.ma.getmaskarray(data).all():
                data = np.ma.masked
        if self.scale:
            data = self._scaled(data)
        if self.chartostring and self._dtype.kind == "S" and "_Encoding" in self._atts and np.ndim(data):
            encoding = self._atts["_Encoding"].value("_Encoding")
            data = chartostring(np.ma.filled(data, b"\x00") if isinstance(data, np.ma.MaskedArray) else data,
                                encoding=encoding)
        return data

    def _unsigned(self) -> bool:
        att = self._atts.get("_Unsigned")
        return att is not None and att.code == 2 and att.value("_Unsigned") in ("true", "True")

    def _safe(self, name: str):
        """The attribute as this variable's type, or None (absent, or not representable: netCDF4 warns and goes on)."""
        att = self._atts.get(name)
        if att is None or att.code == 0:
            return None
        value = att.value(name)
        value = np.array(value)
        dtype = self._native()
        try:
            cast = np.array(value, dtype)
        except (ValueError, TypeError, OverflowError):
            cast = None
        if cast is not None:
            same = np.array(cast == value)
            try:
                same = same | (np.isnan(value) & np.isnan(cast))
            except TypeError:
                pass
            if value.dtype.kind in "SU" and dtype.kind != "S":
                same = np.array(True)
            if same.all():
                return cast
        warnings.warn(f"WARNING: {name} not used since it\ncannot be safely cast to variable data type")
        return None

    def _masked(self, data: np.ndarray):
        """The masked array netCDF4 makes: missing_value, _FillValue or the default fill, the valid range."""
        dtype = data.dtype
        view = None
        if self.scale and self._unsigned() and dtype.kind == "i":
            view = f"u{dtype.itemsize}"
            data = data.view(view)
        typed = (lambda v: v if v is None or view is None else v.view(view))
        missing, fill = typed(self._safe("missing_value")), typed(self._safe("_FillValue"))
        equal, nan = [], False
        for value in () if missing is None else np.atleast_1d(missing):
            if value != value:
                nan = True
            else:
                equal.append(value)
        n_missing = len(equal)
        missing_nan = nan
        default = None
        if fill is not None:
            if fill.ndim == 0:
                if fill != fill:
                    nan = True
                else:
                    equal.append(fill[()])
        elif dtype.str[1:] not in ("i1", "u1"):
            # Also where filling was switched off, as netCDF4 does; one-byte numbers have no default fill value.
            default = typed(np.array(default_fillvals[dtype.str[1:]], dtype))
            equal.append(default[()])
        low = high = None
        span = typed(self._safe("valid_range"))
        if span is not None and span.size == 2:
            low, high = span[0], span[1]
        else:
            low, high = typed(self._safe("valid_min")), typed(self._safe("valid_max"))
        if dtype.kind == "S":
            low = high = None
        fill_value = None
        mask = None
        if equal or nan or low is not None or high is not None:
            mask = np.zeros(data.shape, dtype=np.uint8)
            found = np.zeros(max(len(equal), 1), dtype=np.uint8)
            words = np.array(equal, dtype=data.dtype)
            low = None if low is None else np.array(low, data.dtype).reshape(1)
            high = None if high is None else np.array(high, data.dtype).reshape(1)
            library = _library()
            n = library.gpuwm_ncread_mask(
                _CODES[data.dtype.str[1:]], data.ctypes.data, data.size, words.ctypes.data, len(equal), int(nan),
                None if low is None else low.ctypes.data, None if high is None else high.ctypes.data, mask.ctypes.data,
                found.ctypes.data)
            if n < 0:
                raise RuntimeError(_message(library))
            if n == 0:
                mask = None
            else:
                hit_missing = found[:n_missing].any() or (missing_nan and np.isnan(data).any())
                if hit_missing:
                    fill_value = np.atleast_1d(missing)[0]
                elif default is not None and found[-1]:
                    fill_value = default
        if fill_value is None:
            if fill is not None and fill.ndim == 0:
                fill_value = fill
            else:
                fill_value = np.array(default_fillvals[self._native().str[1:]], self._native())
        if mask is None:
            return np.ma.masked_array(data) if self.always_mask else data
        return np.ma.masked_array(data, mask=mask.view(bool), fill_value=fill_value)

    def _factors(self):
        out = []
        for name in ("scale_factor", "add_offset"):
            att = self._atts.get(name)
            if att is None:
                out.append(None)
                continue
            value = att.value(name) if att.code else None
            try:
                float(value)
            except (TypeError, ValueError):
                warnings.warn("invalid scale_factor or add_offset attribute, no unpacking done...")
                return None, None
            out.append(value)
        return out

    def _scaled(self, data):
        factor, offset = self._factors()
        if factor is not None and offset is not None:
            if offset != 0.0 or factor != 1.0:
                return data * factor + offset
            return data.astype(np.asarray(factor).dtype)
        if factor is not None and factor != 1.0:
            return data * factor
        if offset is not None and offset != 0.0:
            return data + offset
        return data

    # -- writing

    def _fill_word(self):
        if self._dtype is str:
            return ""
        att = self._atts.get("_FillValue")
        if att is not None:
            value = att.value("_FillValue")
            return np.array(value, dtype=self._native())[()]
        if self._nofill:
            return np.zeros((), self._native())[()]
        value = default_fillvals[self._dtype.str[1:]]
        return np.array(value.encode() if isinstance(value, str) else value, dtype=self._native())[()]

    def _full(self) -> np.ndarray:
        """The values in memory, grown to the shape the dimensions have now."""
        data, shape = self._data, self.shape
        if data.shape != shape:
            grown = np.full(shape, self._fill_word(), dtype=data.dtype)
            grown[tuple(slice(0, n) for n in data.shape)] = data
            object.__setattr__(self, "_data", grown)
            data = grown
        return data

    def _load(self) -> None:
        """Bring the file's values into memory, to change them."""
        if self._data is not None:
            return
        if self._info is not None and self._root()._handle is not None:
            # As long as the file has it; :meth:`_full` grows it to what the dimensions have become.
            everything = [("s", 0, n, 1, None) for n in self._info["shape"]]
            data = self._stored_text(everything) if self._dtype is str else self._stored(everything)
        else:
            data = np.full(self.shape, self._fill_word(), dtype=object if self._dtype is str else self._native())
        object.__setattr__(self, "_data", data)

    def __setitem__(self, key, values) -> None:
        root = self._root()
        root._writable()
        if self._dtype is None:
            raise TypeError(f"variable {self._name} holds a user-defined type, which cannot be written here")
        encoded = self.chartostring and self._dtype is not str and self._dtype.kind == "S" and "_Encoding" in self._atts
        if encoded and np.asarray(values).dtype.kind in "SU" and np.asarray(values).dtype.itemsize > 1:
            encoding = self._atts["_Encoding"].value("_Encoding")
            words = np.asarray(values)
            values = stringtochar(words, encoding=encoding, n_strlen=self.shape[-1])
            if isinstance(key, tuple) and len(key) == self.ndim:
                key = key[:-1]
        if self._dtype is str:
            values = np.array(values, dtype=object) if not isinstance(values, np.ndarray) else values
            if values.dtype.kind == "S":
                values = np.char.decode(values, "utf-8")
            values = values.astype(object)
        else:
            values = self._packed(values)
        selection = _selection(key, self.shape, self._dims, np.shape(values))
        grown = False
        for d, (kind, start, count, step, index) in zip(self._dims, selection):
            need = int(index.max()) + 1 if kind == "l" else max(start, start + (count - 1) * step) + 1 if count else 0
            if need > d._size:
                if not d._unlimited:
                    raise IndexError(f"{self._name}: index past the end of dimension {d._name} ({d._size})")
                d._size = need
                grown = True
        if grown:
            root._restructured = True
        shape = tuple(s[2] for s in selection if s[0] != "i")
        whole = all(s[0] != "l" and s[1] == 0 and s[3] == 1 and s[2] == n for s, n in zip(selection, self.shape))
        if whole and self._data is None:
            # Every value is replaced: nothing of the old ones is needed.
            data = np.empty(self.shape, dtype=object if self._dtype is str else self._native())
            _lay(data.reshape(shape), _fit(values, shape))
            object.__setattr__(self, "_data", data)
        else:
            self._load()
            data = self._full()
            at = tuple(s[4] if s[0] == "l" else s[1] if s[0] == "i" else
                       slice(s[1], None if s[1] + s[2] * s[3] < 0 else s[1] + s[2] * s[3], s[3]) for s in selection)
            lists = [i for i, a in enumerate(at) if isinstance(a, np.ndarray)]
            values = _fit(values, shape)
            if len(lists) + sum(1 for s in selection if s[0] == "i") > 1 and lists:
                full = tuple(np.arange(n)[a] if not isinstance(a, int) else np.array([a]) for a, n in zip(at, data.shape))
                data[np.ix_(*full)] = np.reshape(values, tuple(s[2] for s in selection))
            elif lists:
                data[at] = values
            else:
                _lay(data[(*at, ...)], values)
        object.__setattr__(self, "_dirty", True)

    def _packed(self, values) -> np.ndarray:
        """``values`` as this variable stores them: masked elements filled, packed when it has a scale, cast."""
        dtype = self._native()
        masked = isinstance(values, np.ma.MaskedArray)
        if not isinstance(values, np.ndarray):
            if hasattr(values, "__cuda_array_interface__") or hasattr(values, "get"):
                values = values.get()
            else:
                values = np.array(values, dtype=dtype if dtype.kind == "S" and not self.scale else None)
        if self.scale and dtype.kind != "S":
            factor, offset = self._factors()
            if factor is not None or offset is not None:
                if offset is not None:
                    values = values - offset
                if factor is not None:
                    values = values / factor
                if dtype.kind in "iu":
                    values = np.ma.around(values) if masked else np.around(values)
        if masked:
            missing = self._atts.get("missing_value")
            fill = self._atts.get("_FillValue")
            word = np.atleast_1d(missing.value("missing_value"))[0] if missing is not None else \
                fill.value("_FillValue") if fill is not None else default_fillvals[dtype.str[1:]]
            values = np.ma.filled(values.astype(dtype), np.array(word, dtype=dtype)) if values.dtype != dtype else \
                np.ma.filled(values, np.array(word, dtype=dtype))
        digits = self._options.get("least_significant_digit")
        if digits is not None and values.dtype.kind == "f":
            values = _quantized(values, digits)
        if dtype.kind == "S" and values.dtype.kind == "U":
            values = np.char.encode(values, "utf-8")
        if values.dtype.kind == "S" and dtype.kind == "S" and values.dtype.itemsize != 1:
            wide = values.dtype.itemsize
            raw = np.frombuffer(np.ascontiguousarray(values).tobytes(), dtype="S1")
            values = raw.reshape(values.shape + (wide,)) if values.shape else raw
        return _as(values, dtype)

    def assignValue(self, value) -> None:
        if self._dims:
            raise IndexError("to assign values to a non-scalar variable, use a slice")
        self[...] = value

    def getValue(self):
        if self._dims:
            raise IndexError("to retrieve values from a non-scalar variable, use slicing")
        return self[...]


def _slot(slot, number, selection, out, keep) -> None:
    start = _u64([s[1] if s[3] > 0 else s[1] + max(s[2] - 1, 0) * s[3] for s in selection])
    count = _u64([s[2] for s in selection])
    stride = _u64([abs(s[3]) for s in selection])
    keep.extend((start, count, stride, out))
    slot.var, slot.rank = number, len(selection)
    slot.start, slot.count, slot.stride = start.ctypes.data, count.ctypes.data, stride.ctypes.data
    slot.out, slot.out_bytes = out.ctypes.data, out.nbytes


def _as(values: np.ndarray, dtype) -> np.ndarray:
    """``values`` in another type: by the preparation library where both are a field's and there are more than a few."""
    if values.dtype == dtype:
        return values
    if values.size < 1024 or not {values.dtype.str[1:], dtype.str[1:]} <= {"i4", "i8", "f4", "f8"} or not (
            values.dtype.isnative and dtype.isnative) or (values.dtype.kind, dtype.kind) == ("f", "i"):
        return values.astype(dtype)
    from gpuwm.ingest.host_arrays import contiguous
    return contiguous(values, dtype)


def _lay(target: np.ndarray, source: np.ndarray) -> np.ndarray:
    """``target[...] = source`` for two arrays of one shape: by the library where they are of one type and more than small."""
    if source.size < 1024 or source.dtype != target.dtype or source.dtype.hasobject or np.may_share_memory(source, target):
        target[...] = source
        return target
    library = _library()
    steps = [np.array(value.strides, np.int64) for value in (source, target)]
    shape = (ctypes.c_size_t * source.ndim)(*source.shape)
    _check(library, library.gpuwm_ncread_lay(source.ctypes.data, steps[0].ctypes.data, target.ctypes.data,
                                             steps[1].ctypes.data, shape, source.ndim, source.itemsize))
    return target


def _fit(values: np.ndarray, shape: tuple) -> np.ndarray:
    """Values in the shape of what they replace: broadcast, or reshaped when only axes of length 1 differ."""
    if values.shape == shape:
        return values
    try:
        return np.broadcast_to(values, shape)
    except ValueError:
        if values.size == math.prod(shape) and [n for n in values.shape if n != 1] == [n for n in shape if n != 1]:
            return values.reshape(shape)
        raise IndexError(f"shape mismatch: values of shape {values.shape} do not fit {shape}") from None


def _quantized(values, digits):
    precision = pow(10.0, -digits)
    exp = math.log10(precision)
    exp = int(math.floor(exp)) if exp < 0 else int(math.ceil(exp))
    bits = math.ceil(math.log2(pow(10.0, -exp)))
    scale = pow(2.0, bits)
    return np.around(scale * values) / scale


def _unpack(raw: bytes) -> list:
    words, at = [], 0
    while at < len(raw):
        n = int.from_bytes(raw[at:at + 8], sys.byteorder)
        words.append(raw[at + 8:at + 8 + n])
        at += 8 + n
    return words


def _pack(words) -> bytes:
    return b"".join(len(w).to_bytes(8, sys.byteorder) + w for w in words)


# ------------------------------------------------------------ groups, files

_GROUP_OWN = frozenset((
    "_atts", "name", "parent", "groups", "variables", "dimensions", "_handle", "_mode", "_open", "_path", "data_model",
    "file_format", "disk_format", "path", "keepweakref", "_restructured", "_memory", "_diskless", "_persist", "_top",
    "cmptypes", "vltypes", "enumtypes", "auto_complex", "_in_place"))


class _Container(_Attributed):
    """What a file and a group share: dimensions, variables, groups, attributes."""

    __slots__ = tuple(_GROUP_OWN) + ("__weakref__",)

    def __getattr__(self, name: str):
        return self._attribute(name)

    def __setattr__(self, name: str, value) -> None:
        if name in _GROUP_OWN:
            object.__setattr__(self, name, value)
        else:
            self._set_att(name, value)

    def __delattr__(self, name: str) -> None:
        self.delncattr(name)

    def _start(self, name, parent, top) -> None:
        put = object.__setattr__
        for key, value in (("_atts", {}), ("name", name), ("parent", parent), ("groups", {}), ("variables", {}),
                           ("dimensions", {}), ("cmptypes", {}), ("vltypes", {}), ("enumtypes", {}), ("_top", top),
                           ("path", "/" if parent is None else f"{parent.path.rstrip('/')}/{name}"),
                           ("auto_complex", False)):
            put(self, key, value)

    def __getitem__(self, name: str):
        """A variable or a group by path, such as "surface/t2m"."""
        at = self
        parts = [p for p in name.split("/") if p]
        if not parts:
            return self
        for i, part in enumerate(parts):
            if i == len(parts) - 1 and part in at.variables:
                return at.variables[part]
            if part not in at.groups:
                raise IndexError(f"{name} not found in {self.path}")
            at = at.groups[part]
        return at

    def _dimension(self, name: str) -> Dimension:
        at = self
        while at is not None:
            if name in at.dimensions:
                return at.dimensions[name]
            at = at.parent
        raise KeyError(f"dimension {name} is not defined in {self.path}")

    def _every(self):
        yield self
        for group in self.groups.values():
            yield from group._every()

    def get_variables_by_attributes(self, **wanted) -> list:
        out = []
        for variable in self.variables.values():
            for name, value in wanted.items():
                att = variable._atts.get(name)
                have = att.value(name) if att is not None else None
                if not (value(have) if callable(value) else att is not None and np.all(have == value)):
                    break
            else:
                out.append(variable)
        return out

    def __repr__(self) -> str:
        lines = [repr(type(self))]
        lines.append(f"root group ({self._root().data_model} data model, file format {self._root().disk_format}):"
                     if self.parent is None else f"group {self.path}:")
        for name, att in self._atts.items():
            lines.append(f"    {name}: {att.value(name) if att.code else att.raw}")
        lines.append("    dimensions(sizes): " + ", ".join(f"{d.name}({d.size})" for d in self.dimensions.values()))
        lines.append("    variables(dimensions): " + ", ".join(
            f"{v.dtype} {n}({', '.join(v.dimensions)})" for n, v in self.variables.items()))
        lines.append("    groups: " + ", ".join(self.groups))
        return "\n".join(lines)

    # -- defining

    def createDimension(self, dimname: str, size=None) -> Dimension:
        root = self._root()
        root._writable()
        if dimname in self.dimensions:
            raise RuntimeError(f"NetCDF: String match to name in use: dimension {dimname}")
        size = None if size is None or int(size) == 0 else int(size)
        if size is None and root.data_model != "NETCDF4" and any(d._unlimited for d in self.dimensions.values()):
            raise RuntimeError(f"NetCDF: NC_UNLIMITED size already in use: a {root.data_model} file has one unlimited "
                               f"dimension")
        self.dimensions[dimname] = Dimension(self, dimname, size)
        root._restructured = True
        return self.dimensions[dimname]

    def createVariable(self, varname, datatype, dimensions=(), compression=None, zlib=False, complevel=4, shuffle=True,
                       szip_coding="nn", szip_pixels_per_block=8, blosc_shuffle=1, fletcher32=False, contiguous=False,
                       chunksizes=None, endian="native", least_significant_digit=None, significant_digits=None,
                       quantize_mode="BitGroom", fill_value=None, chunk_cache=None) -> Variable:
        root = self._root()
        root._writable()
        if "/" in varname.strip("/"):
            raise NotImplementedError("variables inside groups are not written by this library")
        varname = varname.strip("/")
        if varname in self.variables:
            raise RuntimeError(f"NetCDF: String match to name in use: variable {varname}")
        if compression not in (None, "zlib"):
            raise ValueError(f"compression {compression!r} is not written by this library; it writes zlib")
        if significant_digits is not None:
            raise ValueError("significant_digits is not written by this library")
        if isinstance(dimensions, (str, bytes, Dimension)):
            dimensions = (dimensions,)
        dims = [d if isinstance(d, Dimension) else self._dimension(d) for d in dimensions]
        dtype = _dtype_of(datatype, endian)
        model = root.data_model
        if dtype is str and model != "NETCDF4":
            raise ValueError("Variable length strings are only supported for the NETCDF4 format")
        if dtype is not str and dtype.str[1:] in ("u1", "u2", "u4", "i8", "u8") and model in (
                "NETCDF3_CLASSIC", "NETCDF3_64BIT_OFFSET", "NETCDF4_CLASSIC"):
            raise RuntimeError(f"NetCDF: Not a valid data type or _FillValue type mismatch: {dtype} in a {model} file")
        if model.startswith("NETCDF3") and any(d._unlimited for d in dims[1:]):
            raise RuntimeError("NetCDF: NC_UNLIMITED in the wrong index")
        if len({id(d) for d in dims}) != len(dims) and model.startswith("NETCDF4") and False:
            raise RuntimeError("a dimension is named twice")
        options = {}
        if model.startswith("NETCDF4"):
            wanted = zlib or compression == "zlib"
            plain = not dims or dtype is str
            options = dict(big=int(endian == "big"),
                           deflate=int(complevel) if wanted and int(complevel) and not plain else None,
                           shuffle=int(bool(shuffle and wanted and complevel and not plain)),
                           fletcher32=int(bool(fletcher32) and not plain),
                           contiguous=bool(contiguous),
                           chunks=None if chunksizes is None else tuple(
                               max(int(d._size), 1) if c is None else int(c) for c, d in zip(chunksizes, dims)))
            if chunksizes is not None and len(chunksizes) != len(dims):
                raise ValueError("chunksizes must be a sequence with the same length as dimensions")
        if least_significant_digit is not None:
            options["least_significant_digit"] = least_significant_digit
        variable = Variable(self, varname, dtype, dims, options=options)
        if fill_value is False:
            object.__setattr__(variable, "_nofill", True)
        elif fill_value is not None:
            if dtype is str:
                raise ValueError("a _FillValue is not written for variable-length text")
            word = np.array(fill_value.encode() if isinstance(fill_value, str) else fill_value).astype(
                dtype.newbyteorder("="))
            raw = word.tobytes()
            variable._atts["_FillValue"] = _Att(_CODES[dtype.str[1:]], raw)
        if least_significant_digit is not None:
            variable._atts["least_significant_digit"] = _make_att(least_significant_digit, model)
        for name in ("mask", "scale", "always_mask", "chartostring"):
            object.__setattr__(variable, name, True)
        self.variables[varname] = variable
        root._restructured = True
        return variable

    def createGroup(self, groupname: str):
        raise NotImplementedError("groups are read, not written, by this library")

    def createVLType(self, datatype, name):
        raise NotImplementedError("user-defined types are not written by this library")

    createCompoundType = createEnumType = createVLType

    def renameDimension(self, oldname: str, newname: str) -> None:
        self._root()._writable()
        if newname in self.dimensions:
            raise RuntimeError(f"NetCDF: String match to name in use: {newname}")
        d = self.dimensions[oldname]
        d._name = newname
        items = [(newname if v is d else k, v) for k, v in self.dimensions.items()]
        self.dimensions.clear()
        self.dimensions.update(items)
        self._root()._restructured = True

    def renameVariable(self, oldname: str, newname: str) -> None:
        self._root()._writable()
        if newname in self.variables:
            raise RuntimeError(f"NetCDF: String match to name in use: {newname}")
        v = self.variables[oldname]
        object.__setattr__(v, "_name", newname)
        items = [(newname if x is v else k, x) for k, x in self.variables.items()]
        self.variables.clear()
        self.variables.update(items)
        self._root()._restructured = True

    def renameGroup(self, oldname: str, newname: str) -> None:
        raise NotImplementedError("groups are read, not written, by this library")

    # -- how values come back, for every variable

    def _tell(self, method: str, on) -> None:
        for group in self._every():
            for variable in group.variables.values():
                getattr(variable, method)(on)

    def set_auto_maskandscale(self, on) -> None:
        self._tell("set_auto_maskandscale", on)

    def set_auto_mask(self, on) -> None:
        self._tell("set_auto_mask", on)

    def set_auto_scale(self, on) -> None:
        self._tell("set_auto_scale", on)

    def set_always_mask(self, on) -> None:
        self._tell("set_always_mask", on)

    def set_auto_chartostring(self, on) -> None:
        self._tell("set_auto_chartostring", on)

    def set_ncstring_attrs(self, on) -> None:
        self._tell("set_ncstring_attrs", on)

    def set_fill_off(self) -> None:
        """Every element is written in one go at the end, so there is no filling to switch off."""

    def set_fill_on(self) -> None:
        """See :meth:`set_fill_off`."""

    def _enddef(self) -> None:
        """Definitions and values may be mixed freely; there is no define mode to leave."""

    def _redef(self) -> None:
        """See :meth:`_enddef`."""


def _dtype_of(datatype, endian: str = "native"):
    if datatype is str or (isinstance(datatype, np.dtype) and datatype.kind in "UO") or (
            isinstance(datatype, str) and datatype == "str"):
        return str
    if isinstance(datatype, str) and datatype in ("c", "s", "b", "h", "i", "l", "f", "d", "B"):
        datatype = {"c": "S1", "s": "i2", "b": "i1", "B": "u1", "h": "i2", "i": "i4", "l": "i4", "f": "f4",
                    "d": "f8"}[datatype]
    dtype = np.dtype(datatype)
    if dtype == bool or dtype.str[1:] not in _CODES:
        raise TypeError(f"illegal primitive data type, must be one of {sorted(_CODES)}, got {dtype}")
    if endian in ("little", "big") and dtype.itemsize > 1:
        dtype = dtype.newbyteorder("<" if endian == "little" else ">")
    elif endian not in ("native", "little", "big"):
        raise ValueError(f"'endian' keyword argument must be 'little','big' or 'native', got '{endian}'")
    return dtype


class Group(_Container):
    """A group inside a NetCDF-4 file."""

    __slots__ = ()

    def __init__(self, parent, name: str, **_):
        self._start(name, parent, parent._root())

    def _root(self):
        return self._top

    def close(self) -> None:
        raise OSError("cannot close a `Group` (only applies to Dataset)")


_WRITING = weakref.WeakSet()


@atexit.register
def _close_what_is_open() -> None:
    """A file that was never closed is written when the program ends, as the C library does."""
    for dataset in list(_WRITING):
        if dataset._open:
            dataset.close()


class Dataset(_Container):
    """A NetCDF file.  Arguments as netCDF4-python's; the ones about parallel HDF5 and chunk caches are accepted and
    have nothing to do here."""

    __slots__ = ()

    def __init__(self, filename, mode="r", clobber=True, format="NETCDF4", diskless=False, persist=False,
                 keepweakref=False, memory=None, encoding=None, parallel=False, comm=None, info=None, auto_complex=False,
                 **kwargs):
        self._start("/", None, None)
        put = object.__setattr__
        mode = {"rs": "r", "ws": "w", "as": "a", "r+s": "r+"}.get(mode, mode)
        if mode not in ("r", "w", "x", "a", "r+"):
            raise ValueError("mode must be 'w', 'x', 'r', 'a' or 'r+', got '%s'" % mode)
        for key, value in (("_handle", None), ("_mode", mode), ("_open", True), ("_path", os.fspath(filename)),
                           ("keepweakref", keepweakref), ("_restructured", False), ("_memory", memory is not None),
                           ("_diskless", bool(diskless)), ("_persist", bool(persist)), ("_in_place", False)):
            put(self, key, value)
        if isinstance(self._path, bytes):
            put(self, "_path", os.fsdecode(self._path))
        if mode == "a" and memory is None and not os.path.exists(self._path):
            mode = "w"
            put(self, "_mode", mode)
        if mode in ("w", "x"):
            if format not in _FORMATS:
                put(self, "_open", False)
                raise ValueError(f"format must be one of {sorted(_FORMATS)}, got '{format}'")
            format = "NETCDF3_64BIT_OFFSET" if format == "NETCDF3_64BIT" else format
            put(self, "data_model", format)
            put(self, "_restructured", True)
            put(self, "disk_format", "NETCDF3" if format.startswith("NETCDF3") else "HDF5")
            if memory is None and not diskless:
                if (mode == "x" or not clobber) and os.path.exists(self._path):
                    put(self, "_open", False)
                    raise PermissionError(17, "File exists", self._path)
                try:
                    with open(self._path, "wb"):
                        pass
                except OSError:
                    put(self, "_open", False)
                    raise
        else:
            if format not in _FORMATS:
                put(self, "_open", False)
                raise ValueError(f"format must be one of {sorted(_FORMATS)}, got '{format}'")
            try:
                if memory is not None:
                    self._attach(memory=memory)
                else:
                    if mode != "r" and not os.access(self._path, os.W_OK):
                        if not os.path.exists(self._path):
                            raise FileNotFoundError(2, "No such file or directory", self._path)
                        raise PermissionError(13, "Permission denied", self._path)
                    self._attach()
            except BaseException:
                put(self, "_open", False)
                raise
        put(self, "file_format", self.data_model)
        if mode != "r" and memory is None:
            _WRITING.add(self)

    @classmethod
    def derive(cls, source, target, format=None):
        """The new file ``target``: all that ``source`` holds, and what is then defined, changed or added here.

        Nothing is copied first.  The library writes ``target`` once, when it is closed, in ``format`` (None: that of
        ``source``), and carries over the values nobody touched from file to file; until then no ``target`` exists.
        ``source`` stays as it is."""
        if format is not None and format not in _FORMATS:
            raise ValueError(f"format must be one of {sorted(_FORMATS)}, got '{format}'")
        self = cls(source)
        put = object.__setattr__
        put(self, "_mode", "r+")
        put(self, "_path", os.fspath(target))
        put(self, "_restructured", True)
        if format is not None:
            format = "NETCDF3_64BIT_OFFSET" if format == "NETCDF3_64BIT" else format
            put(self, "data_model", format)
            put(self, "file_format", format)
            put(self, "disk_format", "NETCDF3" if format.startswith("NETCDF3") else "HDF5")
        _WRITING.add(self)
        return self

    # -- the file behind it

    def _root(self):
        return self

    def _attach(self, memory=None) -> None:
        library = _library()
        handle = ctypes.c_void_p()
        name = os.fsencode(self._path)
        if memory is not None:
            view = np.frombuffer(memory, dtype=np.uint8)
            _check(library, library.gpuwm_ncread_open_memory(name, len(name), view.ctypes.data, view.size,
                                                             ctypes.byref(handle)), self._path)
        else:
            _check(library, library.gpuwm_ncread_open(name, len(name), ctypes.byref(handle)), self._path)
        object.__setattr__(self, "_handle", handle)
        text, size = ctypes.c_void_p(), ctypes.c_size_t()
        _check(library, library.gpuwm_ncread_describe(handle, ctypes.byref(text), ctypes.byref(size)))
        self._describe(json.loads(ctypes.string_at(text, size.value)))

    def _describe(self, facts: dict) -> None:
        put = object.__setattr__
        put(self, "data_model", facts["format"])
        put(self, "disk_format", "NETCDF3" if facts["format"].startswith("NETCDF3") else "HDF5")
        groups = [self]
        for g in facts["groups"][1:]:
            parent = groups[g["parent"]]
            group = Group(parent, g["name"])
            parent.groups[g["name"]] = group
            groups.append(group)
        for group, g in zip(groups, facts["groups"]):
            group._atts.update(_atts_of(g["attrs"]))
        dims = []
        for name, size, unlimited, group in facts["dims"]:
            d = Dimension(groups[group], name, size)
            d._unlimited = bool(unlimited)
            groups[group].dimensions[name] = d
            dims.append(d)
        for number, v in enumerate(facts["vars"]):
            code = v["type"]
            dtype = str if code == _TEXT else None if code == 0 else np.dtype(_DTYPES[code])
            hdf = not facts["format"].startswith("NETCDF3")
            if code not in (0, _TEXT) and hdf and dtype.itemsize > 1 and bool(v["big"]) != is_native_big:
                dtype = dtype.newbyteorder(">" if v["big"] else "<")
            v["chunks"] = None if v["chunks"] is None else tuple(v["chunks"])
            group = groups[v["group"]]
            group.variables[v["name"]] = Variable(group, v["name"], dtype, [dims[d] for d in v["dims"]],
                                                  atts=_atts_of(v["attrs"]), info=v, number=number)

    def _open_handle(self):
        if not self._open or self._handle is None:
            raise RuntimeError("NetCDF: Not a valid ID: the dataset is closed")
        return self._handle

    def _writable(self) -> None:
        if not self._open:
            raise RuntimeError("NetCDF: Not a valid ID: the dataset is closed")
        if self._mode == "r":
            raise PermissionError(13, "NetCDF: Write to read only: the dataset was opened with mode 'r'", self._path)

    def _release(self) -> None:
        handle = self._handle
        if handle is not None:
            object.__setattr__(self, "_handle", None)
            _library().gpuwm_ncread_close(handle)

    def read_many(self, wanted, threads: int = 0, parts=None) -> dict:
        """Variables, as stored, in one go: ``{name: array}`` (None: make one).  Returns the arrays by name.

        ``parts`` gives slices for the variables that are not wanted whole: ``{name: key}``.
        """
        wanted = dict.fromkeys(wanted) if not hasattr(wanted, "items") else dict(wanted)
        parts = parts or {}
        library, out, keep, todo = _library(), {}, [], []
        for name, array in wanted.items():
            v = self[name]
            chosen = _selection(parts.get(name, Ellipsis), v.shape)
            if any(s[0] != "s" or s[3] < 0 for s in chosen):
                raise ValueError(f"{name}: a part of a variable is given by slices that go forward")
            if v._dtype is str or v._dtype is None or v._data is not None or v._info is None:
                out[name] = v._read_text(chosen) if v._dtype is str else v._read(chosen, array)
                continue
            shape = tuple(s[2] for s in chosen)
            if array is None:
                array = np.empty(shape, dtype=v._native())
            elif array.dtype != v._native() or not array.flags.c_contiguous or array.size != math.prod(shape):
                raise ValueError(f"{name}: a C-contiguous {v._native()} array of shape {shape} is needed, got "
                                 f"{array.dtype} {array.shape}")
            out[name] = array
            todo.append((v, chosen, array))
        table = (_Slab * len(todo))()
        for slot, (v, chosen, array) in zip(table, todo):
            _slot(slot, v._number, chosen, array, keep)
        if todo:
            _check(library, library.gpuwm_ncread_slabs(self._open_handle(), table, len(todo), threads))
        return out

    # -- writing it

    def sync(self) -> None:
        if self._open and self._mode != "r":
            self._save()

    def _save(self, image: bool = False):
        """Bring the file up to date with what was defined and assigned."""
        changed = [v for g in self._every() for v in g.variables.values() if v._dirty]
        if not changed and not self._restructured:
            return None
        if self._handle is not None and not self._restructured and not self._memory and self._patch(changed):
            return None
        target = self._path
        beside = self._handle is not None and not self._memory
        if beside:
            target = os.path.realpath(self._path)
            partial = f"{target}.partial-{os.getpid()}-{threading.get_ident()}"
        else:
            partial = target
        try:
            self._write(partial)
            if beside:
                try:
                    os.chmod(partial, os.stat(target).st_mode & 0o7777)
                except OSError:
                    pass
                self._release()
                with open(partial, "rb") as made:      # on the disk before the old file goes
                    os.fsync(made.fileno())
                os.replace(partial, target)
        except BaseException:
            if beside and os.path.exists(partial):
                os.unlink(partial)
            raise
        # The file now holds everything: read from it again, and let go of the values in memory.
        atts = {id(v): (v.mask, v.scale, v.always_mask, v.chartostring) for g in self._every()
                for v in g.variables.values()}
        self._reattach(atts)
        return None

    def _patch(self, changed) -> bool:
        """Put changed values into the file where they lie; False when the file's form does not allow it."""
        if any(v._dtype is str or v._info is None or v._data is None for v in changed):
            return False
        table = (_Slab * len(changed))()
        keep = []
        for slot, v in zip(table, changed):
            data = np.ascontiguousarray(v._full())
            _slot(slot, v._number, [("s", 0, n, 1, None) for n in v.shape], data, keep)
        library = _library()
        name = os.fsencode(self._path)
        code = library.gpuwm_ncedit_slabs(self._open_handle(), name, len(name), table, len(changed), 0)
        if code == 52:
            return False
        _check(library, code, self._path)
        for v in changed:
            object.__setattr__(v, "_dirty", False)
            object.__setattr__(v, "_data", None)
        return True

    def _reattach(self, settings) -> None:
        old = {name: v for name, v in self.variables.items()}
        dims = dict(self.dimensions)
        self._release()
        object.__setattr__(self, "_restructured", False)
        library = _library()
        handle = ctypes.c_void_p()
        name = os.fsencode(self._path)
        _check(library, library.gpuwm_ncread_open(name, len(name), ctypes.byref(handle)), self._path)
        object.__setattr__(self, "_handle", handle)
        text, size = ctypes.c_void_p(), ctypes.c_size_t()
        _check(library, library.gpuwm_ncread_describe(handle, ctypes.byref(text), ctypes.byref(size)))
        facts = json.loads(ctypes.string_at(text, size.value))
        put = object.__setattr__
        for number, v in enumerate(facts["vars"]):
            v["chunks"] = None if v["chunks"] is None else tuple(v["chunks"])
            mine = old[v["name"]]
            put(mine, "_info", v)
            put(mine, "_number", number)
            put(mine, "_data", None)
            put(mine, "_dirty", False)
        del dims, settings

    def _write(self, path: str) -> None:
        library = _library()
        if any(g is not self for g in self._every()):
            raise NotImplementedError(f"{self._path} has groups; this library changes only files without them")
        build = library.gpuwm_ncbuild_new(_FORMATS[self.data_model])
        if not build:
            raise RuntimeError(_message(library))
        keep = []
        try:
            numbers = {}
            for name, d in self.dimensions.items():
                raw = name.encode("utf-8")
                n = library.gpuwm_ncbuild_dim(build, raw, len(raw), d._size, int(d._unlimited))
                if n < 0:
                    raise RuntimeError(_message(library))
                numbers[id(d)] = n
            self._write_atts(library, build, -1, self._atts, keep)
            for name, v in self.variables.items():
                if v._dtype is None:
                    raise NotImplementedError(f"variable {name} holds a user-defined type, which this library does not "
                                              f"write")
                raw = name.encode("utf-8")
                dimids = _u64([numbers[id(d)] for d in v._dims])
                o = v._storage() if v._info is not None else dict(
                    dict(deflate=None, shuffle=0, fletcher32=0, chunks=None), **v._options)
                if o.get("other"):
                    raise NotImplementedError(f"variable {name} is stored with the {', '.join(o['other'])} filter, "
                                              f"which this library does not write")
                chunks = None if o["chunks"] is None else _u64(o["chunks"])
                fill = None
                nofill = v._nofill or (v._info is not None and v._info["fill"] is None)
                if v._dtype is not str and "_FillValue" in v._atts:
                    fill = np.array(v._fill_word(), dtype=v._native()).reshape(1)
                elif v._info is not None and v._info["fill"]:
                    fill = np.frombuffer(bytes.fromhex(v._info["fill"]), dtype=np.uint8)
                contiguous = o.get("contiguous") or (v._info is not None and chunks is None and v._dims)
                keep.extend((dimids, chunks, fill))
                options = _VarOptions(
                    -1 if o["deflate"] is None else int(o["deflate"]), int(o["shuffle"]), int(o["fletcher32"]),
                    int(v._dtype is not str and (v._dtype.str[0] == ">" or bool(o.get("big")))), 2 if chunks is not None else int(bool(contiguous)),
                    int(nofill and "_FillValue" not in v._atts), None if chunks is None else chunks.ctypes.data,
                    None if fill is None or v._dtype is str else fill.ctypes.data)
                code = _TEXT if v._dtype is str else _CODES[v._dtype.str[1:]]
                n = library.gpuwm_ncbuild_var(build, raw, len(raw), code, len(v._dims), dimids.ctypes.data,
                                              ctypes.byref(options))
                if n < 0:
                    raise RuntimeError(_message(library))
                self._write_atts(library, build, n, v._atts, keep)
                if v._data is not None:
                    data = v._full()
                    if v._dtype is str:
                        block = _pack([("" if w is None else str(w)).encode("utf-8") for w in data.flat])
                        _check(library, library.gpuwm_ncbuild_text(build, n, block, len(block)))
                    else:
                        data = np.ascontiguousarray(data)
                        keep.append(data)
                        _check(library, library.gpuwm_ncbuild_data(build, n, data.ctypes.data, data.nbytes))
                elif v._info is not None and self._handle is not None:
                    _check(library, library.gpuwm_ncbuild_copy(build, n, self._handle, v._number))
            raw = os.fsencode(path)
            code = library.gpuwm_ncbuild_write(build, raw, len(raw), 0, 0)
            if code == 53:
                raise RuntimeError(_message(library))
            _check(library, code, path)
        finally:
            library.gpuwm_ncbuild_free(build)

    @staticmethod
    def _write_atts(library, build, number, atts, keep) -> None:
        for name, att in atts.items():
            if att.code == 0:
                raise NotImplementedError(f"attribute {name} holds {att.raw}, which this library does not write")
            raw = name.encode("utf-8")
            data = _pack(att.raw) if att.code == _TEXT else att.raw
            buffer = np.frombuffer(data or b"\x00", dtype=np.uint8)
            keep.append(buffer)
            _check(library, library.gpuwm_ncbuild_att(build, number, raw, len(raw), att.code, att.count(),
                                                      buffer.ctypes.data))

    # -- open and closed

    def isopen(self) -> bool:
        return self._open

    def filepath(self, encoding=None) -> str:
        return self._path

    def close(self):
        if not self._open:
            raise RuntimeError("NetCDF: Not a valid ID")
        image = None
        try:
            if self._mode != "r":
                if self._memory or self._diskless:
                    image = self._finish_in_memory()
                else:
                    self._save()
        finally:
            object.__setattr__(self, "_open", False)
            self._release()
        return image

    def _finish_in_memory(self):
        import tempfile

        if self._diskless and self._persist:
            self._write(self._path)
            return None
        if not self._memory:
            return None
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "image.nc")
            self._write(path)
            with open(path, "rb") as file:
                return memoryview(file.read())

    def __enter__(self):
        return self

    def __exit__(self, *_exception):
        if self._open:
            self.close()

    def __del__(self):
        try:
            if self._open:
                self.close()
        except Exception:  # noqa: BLE001 -- the interpreter is taking the object down
            pass

    def __reduce__(self):
        raise NotImplementedError("Dataset is not picklable")

    @staticmethod
    def fromcdl(*_args, **_kwargs):
        raise NotImplementedError("fromcdl needs the ncgen program of the C library")

    def tocdl(self, *_args, **_kwargs):
        raise NotImplementedError("tocdl needs the ncdump program of the C library")


def _atts_of(rows) -> dict:
    out = {}
    for name, code, raw in rows:
        if code == _TEXT:
            raw = [bytes.fromhex(r) for r in raw]
        elif code:
            raw = bytes.fromhex(raw)
        out[name] = _Att(code, raw)
    return out


class MFDataset:
    """Several files as one along their record dimension, for reading."""

    def __init__(self, files, check=False, aggdim=None, exclude=(), master_file=None):
        import glob

        files = sorted(glob.glob(files)) if isinstance(files, str) else [os.fspath(f) for f in files]
        if not files:
            raise OSError("no files specified (file list is empty)")
        self._files = [Dataset(f) for f in files]
        first = self._files[0]
        aggdim = aggdim or next((n for n, d in first.dimensions.items() if d.isunlimited()), None)
        if aggdim is None:
            raise OSError("master dataset does not have an aggregation dimension")
        self.dimensions = dict(first.dimensions)
        total = Dimension(first, aggdim)
        total._size = sum(len(d.dimensions[aggdim]) for d in self._files)
        self.dimensions[aggdim] = total
        self.variables = {n: _Joined([d.variables[n] for d in self._files]) if v.dimensions[:1] == (aggdim,) else v
                          for n, v in first.variables.items() if n not in exclude}
        self.groups = {}

    def __getattr__(self, name):
        return getattr(self.__dict__["_files"][0], name)

    def ncattrs(self):
        return self._files[0].ncattrs()

    def close(self) -> None:
        for d in self._files:
            d.close()

    def __enter__(self):
        return self

    def __exit__(self, *_exception):
        self.close()


class _Joined:
    def __init__(self, parts):
        self._parts = parts
        self.shape = (sum(p.shape[0] for p in parts),) + parts[0].shape[1:]
        self.ndim, self.dtype, self.dimensions = parts[0].ndim, parts[0].dtype, parts[0].dimensions

    def __getattr__(self, name):
        return getattr(self.__dict__["_parts"][0], name)

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, key):
        key = key if isinstance(key, tuple) else (key,)
        if key[0] is Ellipsis:
            key = (slice(None),) + key
        whole = np.arange(self.shape[0])[key[0]]
        begin, out = 0, []
        for part in self._parts:
            n = part.shape[0]
            here = whole[(whole >= begin) & (whole < begin + n)] - begin
            if np.ndim(whole) == 0:
                if begin <= whole < begin + n:
                    return part[(int(whole - begin),) + key[1:]]
            elif here.size:
                out.append(part[(here,) + key[1:]])
            begin += n
        joined = np.ma.concatenate(out) if out else self._parts[0][(slice(0, 0),) + key[1:]]
        return joined


# --------------------------------------------------------- characters, dates

def stringtoarr(string, NUMCHARS: int, dtype: str = "S") -> np.ndarray:
    """A string as an array of ``NUMCHARS`` single characters."""
    if dtype not in ("S", "U"):
        raise ValueError("dtype must string or unicode ('S' or 'U')")
    arr = np.zeros(NUMCHARS, dtype + "1")
    arr[0:len(string)] = tuple(string)
    return arr


def stringtochar(a, encoding=None, n_strlen=None) -> np.ndarray:
    """An array of strings as an array of characters with one more dimension."""
    a = np.asarray(a)
    if a.dtype.kind not in "SU":
        raise ValueError("type must be string or unicode ('S' or 'U')")
    if a.dtype.kind == "U":
        a = np.char.encode(a, encoding if encoding not in (None, "none", "None", "bytes") else "utf-8")
    if n_strlen is not None and a.dtype.itemsize != n_strlen:
        a = a.astype(f"S{n_strlen}")
    a = np.ascontiguousarray(a) if a.shape else a
    return np.array(tuple(a.tobytes()[i:i + 1] for i in range(a.size * a.dtype.itemsize)), "S1").reshape(
        a.shape + (a.dtype.itemsize,)) if a.size < 4096 else np.frombuffer(a.tobytes(), "S1").reshape(
        a.shape + (a.dtype.itemsize,)).copy()


def chartostring(b, encoding=None) -> np.ndarray:
    """An array of characters as an array of strings with one dimension less."""
    b = np.asarray(b)
    if b.dtype.kind not in "SU":
        raise ValueError("type must be string or unicode ('S' or 'U')")
    if b.dtype.kind == "U":
        return np.array([("".join(row)).rstrip("\x00") for row in b.reshape(-1, b.shape[-1])]).reshape(b.shape[:-1])
    words = np.frombuffer(np.ascontiguousarray(b).tobytes(), dtype=f"S{b.shape[-1]}").reshape(b.shape[:-1])
    if encoding in ("none", "None", "bytes"):
        return words.copy()
    out = np.char.decode(words, encoding or "utf-8") if words.size else words.astype("U")
    return np.asarray(out).astype(f"U{b.shape[-1]}")


_SINCE = re.compile(r"\s*(\w+)\s+since\s+(\d{1,4})-(\d{1,2})-(\d{1,2})(?:[T\s]+(\d{1,2}):(\d{1,2})(?::(\d{1,2})(?:\.(\d*))?)?)?"
                    r"\s*(?:Z|UTC|GMT|([+-])(\d{1,2}):?(\d{2})?)?\s*$", re.IGNORECASE)
_MICROSECONDS = {"microsecond": 1, "microsec": 1, "millisecond": 1000, "millisec": 1000, "msec": 1000, "ms": 1000,
                 "second": 10**6, "sec": 10**6, "s": 10**6, "minute": 60 * 10**6, "min": 60 * 10**6,
                 "hour": 3600 * 10**6, "hr": 3600 * 10**6, "h": 3600 * 10**6, "day": 86400 * 10**6, "d": 86400 * 10**6}


def _clock(units: str, calendar):
    """(first moment, microseconds in a unit) where Python's own calendar gives the answer, else None."""
    found = _SINCE.match(units or "")
    step = _MICROSECONDS.get(found[1].lower()) or _MICROSECONDS.get(found[1].lower().rstrip("s")) if found else None
    if step is None or (calendar or "standard").lower() not in ("standard", "gregorian", "proleptic_gregorian"):
        return None
    year, month, day, hour, minute, second = (int(found[n] or 0) for n in range(2, 8))
    try:
        first = datetime(year, month, day, hour, minute, second, int((found[8] or "0").ljust(6, "0")[:6]))
    except ValueError:
        return None
    if found[9]:
        first -= (1 if found[9] == "+" else -1) * timedelta(hours=int(found[10]), minutes=int(found[11] or 0))
    return first, step


def _cftime():
    try:
        import cftime
    except ImportError as error:
        raise ImportError("this calendar or date is outside Python's own datetime and needs the cftime package: "
                          f"pip install 'gpuwm[netcdf4]' ({error})") from error
    return cftime


def num2date(times, units, calendar=None, only_use_cftime_datetimes=True, only_use_python_datetimes=False,
             has_year_zero=None):
    """``cftime.num2date``. Python datetimes after the change of calendar in 1582 are counted here; cftime answers for
    every other request (its own date objects, the 360-day and other model calendars)."""
    clock = None if only_use_cftime_datetimes else _clock(units, calendar)
    if clock is not None:
        first, step = clock
        held = np.ma.asanyarray(times)
        flat, hidden = np.asarray(held).reshape(-1), np.ma.getmaskarray(held).reshape(-1)
        out = np.empty(flat.size, dtype=object)
        begin = datetime(1582, 10, 15)
        good = first >= begin
        try:
            for n in np.flatnonzero(~hidden) if good else ():
                value = flat[n]
                count = int(value) * step if float(value).is_integer() else int(np.rint(np.longdouble(value) * step))
                out[n] = first + timedelta(microseconds=count)
                good = good and out[n] >= begin
        except (OverflowError, ValueError):
            good = False
        if good:
            out = out.reshape(held.shape)
            if hidden.any():
                return np.ma.masked_array(out, mask=hidden.reshape(held.shape))
            return out if held.ndim else out[()]
    convert = _cftime().num2date

    return convert(times, units, **({} if calendar is None else {"calendar": calendar}),
                   only_use_cftime_datetimes=only_use_cftime_datetimes,
                   only_use_python_datetimes=only_use_python_datetimes, has_year_zero=has_year_zero)


def date2num(dates, units, calendar=None):
    """``cftime.date2num`` of Python datetimes: whole counts as int64, any other as float64. cftime answers for what
    Python's calendar cannot (its own date objects, model calendars, moments before October 1582)."""
    clock = _clock(units, calendar)
    held = np.asarray(dates, dtype=object)
    flat = held.reshape(-1)
    begin = datetime(1582, 10, 15)
    if clock is not None and clock[0] >= begin and all(type(one) is datetime for one in flat):
        first, step = clock
        counts = []
        for one in flat:
            passed = (one if one.tzinfo is None else one.astimezone(timezone.utc).replace(tzinfo=None)) - first
            counts.append((passed.days * 86_400 + passed.seconds) * 1_000_000 + passed.microseconds)
        if all(count % step == 0 for count in counts):
            out = np.array([count // step for count in counts], dtype=np.int64)
        else:
            out = np.array([count / step for count in counts], dtype=np.float64)
        return out.reshape(held.shape) if held.ndim else out[0]
    convert = _cftime().date2num

    return convert(dates, units, **({} if calendar is None else {"calendar": calendar}))

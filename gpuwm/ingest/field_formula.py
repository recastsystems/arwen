"""Formulas on fields, computed by the native preparation library: ``compute("where(land, 0.0, water)", land=…, water=…)``.

THE BREAKAGE THIS PREVENTS: masks, limits and choices on a start's fields were NumPy statements spread over the
preparation, one thread each, in the program that is only meant to start others.  A formula is written here as text, in
Python's own grammar; Python works out the types once, and the cells are computed in Rust
(tools/grib1_bridge/src/field_formula.rs), many at a time and on the preparation's threads.

A formula has names (the fields and numbers given), numbers, ``+ - * / %``, ``& | ^ ~`` on flags, one comparison at a
time, and the functions of :data:`FUNCTIONS`; ``take(table, place)`` is ``table[place]`` of a short list of values.  Types
and values are NumPy's, bit for bit: a plain number takes the type of the field beside it, float32 stays float32, a NaN
passes no comparison.  Fields lie on one another as NumPy broadcasts, and a field on the card is fetched first.  ``exp``
is not here: NumPy's own depends on the processor.  ``logarithm``, ``sine``, ``cosine``, ``cosine_of_degrees``,
``cube_root`` and ``power(base, exponent)`` are the C library's, as Python's :mod:`math` gives them.
"""
from __future__ import annotations

import ast
import ctypes
import functools

import numpy as np

_P, _N, _U, _L = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_int64
_FLAG, _WHOLE, _SINGLE, _DOUBLE = range(4)
_STORED = {np.dtype(name): code for code, name in enumerate(
    ("bool", "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "float32", "float64"))}
_TABLES = tuple(np.dtype(name) for name in ("bool", "int32", "int64", "float32", "float64"))
_BINARY = {ast.Add: 10, ast.Sub: 11, ast.Mult: 12, ast.Div: 13, ast.Mod: 14}
_FLAGS = {ast.BitAnd: 40, ast.BitOr: 41, ast.BitXor: 42}
_TESTS = {ast.Lt: 30, ast.LtE: 31, ast.Gt: 32, ast.GtE: 33, ast.Eq: 34, ast.NotEq: 35}
_ONE = {"abs": 21, "sqrt": 22, "floor": 23, "nan_to_num": 24, "cosine_of_degrees": 25, "cube_root": 26, "round": 27,
        "logarithm": 19, "sine": 28, "cosine": 29, "spacing": 36, "isfinite": 50, "isnan": 51}
_CASTS = ("float32", "float64", "int64")
FUNCTIONS = ("where", "minimum", "maximum", "power", "clip", "take", *_CASTS, *_ONE)


class _Plain:
    """The type of a plain Python number: it takes the type of what stands beside it."""

    def __init__(self, sample):
        self.sample = sample


def _dtype(kind):
    return np.result_type(kind.sample) if isinstance(kind, _Plain) else kind


def _joined(*kinds):
    if all(isinstance(kind, _Plain) for kind in kinds):
        return _Plain(0.0 if any(isinstance(kind.sample, float) for kind in kinds) else 0)
    return np.result_type(*(kind.sample if isinstance(kind, _Plain) else kind for kind in kinds))


def _register(kind):
    dtype = _dtype(kind)
    if dtype not in _STORED:
        raise TypeError(f"a formula reads flags, whole numbers, float32 and float64, not {dtype}")
    return {"b": _FLAG, "i": _WHOLE, "u": _WHOLE}.get(dtype.kind, _SINGLE if dtype == np.float32 else _DOUBLE)


class _Steps:
    """The steps of one formula for one set of types."""

    def __init__(self, kinds):
        self.kinds, self.steps, self.numbers, self.names, self.numbered, self.tables = kinds, [], [], [], [], set()

    def add(self, code, register, names=0):
        if register == _FLAG and (15 <= code <= 18 or 30 <= code <= 33):
            raise TypeError("flags have no order")
        self.steps += [code, register, names]

    def cast(self, kind, to):
        have, want = _register(kind), _register(to)
        if have != want:
            self.add(2, have, want)

    def write(self, node):
        """The steps that leave a node's value on the stack, and its type."""
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return self.number(node.value)
        if isinstance(node, ast.Name):
            if node.id not in self.kinds:
                raise NameError(f"the formula names {node.id}, which was not given")
            kind = self.kinds[node.id]
            if isinstance(kind, _Plain):
                self.numbered.append((len(self.numbers), node.id))
                return self.number(kind.sample)
            self.add(0, _register(kind), self.field(node.id))
            return kind
        if isinstance(node, ast.UnaryOp):
            kind = self.write(node.operand)
            if isinstance(node.op, ast.Invert):
                self.flag(kind)
                self.add(43, _FLAG)
            elif isinstance(node.op, ast.USub):
                self.counts(kind)
                self.add(20, _register(kind))
            else:
                raise SyntaxError(f"a formula has no {type(node.op).__name__}")
            return kind
        if isinstance(node, ast.BinOp) and type(node.op) in _FLAGS:
            for side in (node.left, node.right):
                self.flag(self.write(side))
            self.add(_FLAGS[type(node.op)], _FLAG)
            return np.dtype(bool)
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            code = _BINARY[type(node.op)]
            to = self.pair(node.left, node.right, divide=code == 13, counts=True)
            if code == 14 and _register(to) == _WHOLE:
                raise TypeError("a remainder is of real numbers here")
            self.add(code, _register(to))
            return to
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _TESTS:
            to = self.pair(node.left, node.comparators[0])
            self.add(_TESTS[type(node.ops[0])], _register(to))
            return np.dtype(bool)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            return self.call(node.func.id, node.args)
        raise SyntaxError(f"a formula has no {ast.unparse(node)!r}")

    def field(self, name):
        if name not in self.names:
            self.names.append(name)
        return self.names.index(name)

    def number(self, value):
        self.add(1, _WHOLE if type(value) is int else _DOUBLE, len(self.numbers))
        self.numbers.append(value)
        return _Plain(value)

    def flag(self, kind):
        if isinstance(kind, _Plain) or kind != np.dtype(bool):
            raise TypeError("& | ^ ~ and the first word of where take flags")

    def counts(self, kind):
        if not isinstance(kind, _Plain) and kind == np.dtype(bool):
            raise TypeError("flags are not added or multiplied")

    def pair(self, first, second, *, divide=False, counts=False):
        """Both on the stack in their common type."""
        left = self.type_of(first)
        right = self.type_of(second)
        to = _joined(left, right)
        if divide and _dtype(to).kind in "iu":
            to = _Plain(0.0) if isinstance(to, _Plain) else np.dtype(np.float64)
        for side in (first, second):
            kind = self.write(side)
            if counts:
                self.counts(kind)
            self.cast(kind, to)
        return to

    def type_of(self, node):
        trial = _Steps(self.kinds)
        return trial.write(node)

    def call(self, name, given):
        if name in _ONE and len(given) == 1:
            kind = self.write(given[0])
            if _register(kind) == _FLAG or (name not in ("abs",) and _register(kind) == _WHOLE):
                raise TypeError(f"{name} takes real numbers")
            self.add(_ONE[name], _register(kind))
            return np.dtype(bool) if name.startswith("is") else kind
        if name in _CASTS and len(given) == 1:
            self.cast(self.write(given[0]), np.dtype(name))
            return np.dtype(name)
        if name in ("minimum", "maximum") and len(given) == 2:
            to = self.pair(*given)
            self.add(15 if name == "minimum" else 16, _register(to))
            return to
        if name == "power" and len(given) == 2:
            to = self.pair(*given, divide=True, counts=True)
            self.add(44, _register(to))
            return to
        if name == "clip" and len(given) == 3:
            kinds = [self.type_of(side) for side in given]
            to, plain = _joined(*kinds), all(isinstance(kind, _Plain) for kind in kinds[1:])
            for side, code in zip(given, (None, 17, 18) if plain and _register(to) != _WHOLE else (None, 16, 15)):
                self.cast(self.write(side), to)
                if code:
                    self.add(code, _register(to))
            return to
        if name == "where" and len(given) == 3:
            self.flag(self.write(given[0]))
            to = _joined(*(self.type_of(side) for side in given[1:]))
            for side in given[1:]:
                self.cast(self.write(side), to)
            self.add(60, _register(to))
            return to
        if name == "take" and len(given) == 2 and isinstance(given[0], ast.Name):
            kind = self.kinds.get(given[0].id)
            if kind is None or isinstance(kind, _Plain) or kind not in _TABLES:
                raise TypeError(f"a table holds one of {', '.join(map(str, _TABLES))}")
            if _register(self.write(given[1])) != _WHOLE:
                raise TypeError("a place in a table is a whole number")
            self.add(61, _register(kind), self.field(given[0].id))
            self.tables.add(given[0].id)
            return kind
        raise SyntaxError(f"a formula has no {name} of {len(given)} value(s)")


@functools.lru_cache(maxsize=512)
def _compiled(formula, kinds, dtype=None):
    """``(steps, numbers, where a given number goes, names of the fields, those that are tables, type of the result)``."""
    steps = _Steps({name: _Plain(kind(0)) if isinstance(kind, type) else kind for name, kind in kinds})
    kind = _dtype(steps.write(ast.parse(formula.strip(), mode="eval").body))
    if dtype is not None:
        steps.cast(kind, dtype)
        kind = dtype
    return ((_L * len(steps.steps))(*steps.steps), tuple(steps.numbers), tuple(steps.numbered), tuple(steps.names),
            frozenset(steps.tables), kind)


def _run(formula, given, reduce, out, workers, dtype=None):
    from gpuwm.ingest import host_arrays

    fields, plain = {}, {}
    for name, value in given.items():
        if isinstance(value, (bool, np.bool_)) or value is None:
            raise TypeError(f"{name} is a field or a number, not {value!r}")
        if type(value) in (int, float):
            plain[name] = value
        else:
            value = np.asarray(value.get() if hasattr(value, "get") else value)
            if not value.flags.aligned and value.dtype.isnative and host_arrays._one_block(value):
                value = host_arrays.duplicate(value)
            fields[name] = value if value.flags.aligned and value.dtype.isnative else np.require(
                value, value.dtype.newbyteorder("="), ["A"])
    steps, numbers, numbered, names, tables, dtype = _compiled(formula, tuple(sorted(
        [(name, value.dtype) for name, value in fields.items()] + [(name, type(value)) for name, value in plain.items()],
        key=lambda item: item[0])), None if dtype is None else np.dtype(dtype))
    numbers = list(numbers)
    for at, name in numbered:
        numbers[at] = plain[name]
    held = [np.float64(value).tobytes() if type(value) is float else np.int64(value).tobytes() for value in numbers]
    numbers = (ctypes.c_uint64 * max(1, len(held)))(*(int.from_bytes(value, "little") for value in held))
    lists = [np.ascontiguousarray(fields[name]).reshape(-1) for name in names if name in tables]
    arrays = [fields[name] for name in names if name not in tables]
    shape = np.broadcast_shapes(*(value.shape for value in arrays))
    if len(shape) > 4:
        raise ValueError(f"a formula works on up to four dimensions, not {shape}")
    cells = int(np.prod(shape, dtype=np.int64))
    if all(value.ndim == 0 or value.shape == shape and value.flags.c_contiguous for value in arrays):
        laid, strides = (1, 1, 1, cells), [(0, 0, 0, value.itemsize if value.ndim else 0) for value in arrays]
    else:
        laid = (1,) * (4 - len(shape)) + shape
        strides = [np.broadcast_to(value, laid).strides for value in arrays]
    lists, arrays = iter(lists), iter(zip(arrays, strides))
    told, held_on = [], []
    for name in names:
        value, stride = (next(lists), (0, 0, 0, 0)) if name in tables else next(arrays)
        held_on.append(value)
        told += [value.ctypes.data, _STORED[value.dtype], *stride, value.size if name in tables else 0]
    if reduce:
        if not cells:
            raise ValueError("no cell to reduce")
        answer = (ctypes.c_double * 2)()
        target = answer
    else:
        if out is None:
            out = np.empty(shape, dtype)
        elif out.shape != shape or out.dtype != dtype or not (out.flags.c_contiguous and out.flags.aligned):
            raise ValueError(f"the formula gives {dtype} of {shape}, which does not go into {out.dtype} of {out.shape}")
        target = out.ctypes.data
    host_arrays._call("gpuwm_field_formula", steps, len(steps) // 3, numbers, len(held), (_L * max(1, len(told)))(*told),
                      len(names), (_N * 4)(*laid), reduce, _STORED[dtype], target, host_arrays._threads(workers, cells),
                      allowed=())
    if reduce == 4:
        return answer[0], tuple(int(at) for at in np.unravel_index(int(answer[1]), shape))
    return answer[0] if reduce else out


def compute(formula, *, into=None, dtype=None, workers=None, **given):
    """The field a formula gives, as ``dtype`` when one is asked for; ``into`` an array, which may be one of the fields
    given, when there is one."""
    return _run(formula, given, 0, into, workers, dtype)


def flags(value):
    """A mask as flags: itself when it is one, else the cells that are not zero."""
    value = np.asarray(value.get() if hasattr(value, "get") else value)
    return value if value.dtype == np.bool_ else compute("value != 0", value=value)


def greatest(formula, *, workers=None, **given) -> float:
    """The greatest value of a formula, a NaN where there is one."""
    return _run(formula, given, 1, None, workers)


def smallest(formula, *, workers=None, **given) -> float:
    """The least value of a formula, a NaN where there is one."""
    return _run(formula, given, 2, None, workers)


def total(formula, *, workers=None, **given) -> float:
    """The sum of a formula's values in double precision, rounded as ``numpy.sum(..., dtype=numpy.float64)`` rounds."""
    return _sum(compute(formula, workers=workers, **given), False)


def _sum(values, own) -> float:
    from gpuwm.ingest import host_arrays

    answer = ctypes.c_double()
    host_arrays._call("gpuwm_field_sum", values.ctypes.data, values.itemsize, values.size, own, ctypes.byref(answer),
                      allowed=())
    return answer.value


def mean(field) -> float:
    """The mean of a field, rounded as its ``mean()``: a float32 field's in float32."""
    field = compute("field" if np.asarray(field).dtype.kind == "f" else "float64(field)", field=field)
    # The count is no float32 above 2**24 cells: NumPy divides in double precision and rounds the answer.
    return float(field.dtype.type(_sum(field, True) / field.size)) if field.size else float("nan")


def first_smallest(formula, *, workers=None, **given):
    """``(value, place)`` of the first cell with the least value, as ``numpy.argmin`` finds it."""
    return _run(formula, given, 4, None, workers)


def count(formula, *, workers=None, **given) -> int:
    """In how many cells a formula of flags holds."""
    if not int(np.prod(np.broadcast_shapes(*(np.shape(value) for value in given.values())), dtype=np.int64)):
        return 0
    return int(_run(formula, given, 3, None, workers))


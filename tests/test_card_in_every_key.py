"""A compiled module, its functions and a card's arrays belong to one card.

THE BREAKAGE THIS PREVENTS: the marching head of the large-eddy nest kept its module with ``functools.lru_cache``. Split
over four cards, the first card's module was handed to the other three, and the run stopped in its first step with
CUDA_ERROR_INVALID_HANDLE. Two slabs on one card cannot show it. ``gpuwm.core.device_cache.cuda_cache`` puts the card
into the key. ``RawModule``, ``RawKernel`` and the elementwise and reduction kernels of CuPy build one image per card
themselves and may be kept anywhere.
"""
import ast
from functools import lru_cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
#: What hands out a module or a function of ONE card.
LOADERS = {"compile_diffusion_source", "load_module", "load_module_int_defines", "load_module_unflushed", "compile_no_ftz",
           "compile_noftz_module", "compile_cam_module_no_ftz", "compile_ishmael_no_ftz", "compile_runtime_unit", "Module",
           "_load_module_preserving_subnormals", "_load_diffusion_module", "get_kernel", "get_kernel_int_defines"}
ARRAYS = {"asarray", "array", "ascontiguousarray", "asfortranarray", "empty", "zeros", "ones", "full", "arange"}
#: Words of a key that name the card.
CARD = {"device", "_device", "card", "dev", "device_id", "dev_id", "gpu", "getDevice", "Device", "_cache_device_key"}

#: Kept without the card, read one by one, and right.
HARMLESS = {
    ("gpuwm/core/scalar_pack.py", "_OCC"),                     # a slab's own state, and a record of another card is made anew
    ("gpuwm/core/g3.py", "_SLOT_COUNT"),                       # a card's own module and an integer
    ("gpuwm/core/physics.py", "_MICROPHYSICS_INIT_RECEIPTS"),  # words of a receipt, one driver for each slab
    ("gpuwm/core/lbc_nest_units.py", "_MODULES"),              # the caller's key begins with the card
    ("gpuwm/core/slab.py", "_DEVICE_GEOMETRY"),                # one parameter object for each slab
    ("gpuwm/core/urban_ucm.py", "_PTR_CACHE"),                 # the key is the addresses
    ("gpuwm/core/urban_ucm.py", "_STATUS"),                    # a slab's own state
    ("gpuwm/core/urban_ucm.py", "_MASKS"),                     # a slab's own mask
    ("gpuwm/core/winter_pbl.py", "_DIAG_CACHE"),               # a slab's own state
    ("gpuwm/core/winter_pbl.py", "_DX_CACHE"),                 # a slab's own state
}


def _name(f):
    return f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")


def _base(f):
    while isinstance(f, ast.Attribute):
        f = f.value
    return getattr(f, "id", "")


def _behind(value, function, functions):
    """Every node the expression ``value`` of ``function`` rests on, through its variables and the file's own functions."""
    seen, left = set(), [(value, function)]
    while left:
        value, function = left.pop()
        for node in ast.walk(value):
            yield node
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in functions:
                called = functions[node.func.id]
                if called not in seen:
                    seen.add(called)
                    left += [(back.value, called) for back in ast.walk(called)
                             if isinstance(back, ast.Return) and back.value is not None]
            elif isinstance(node, ast.Name) and (function, node.id) not in seen:
                seen.add((function, node.id))
                left += [(made, function) for made in _assigned(function).get(node.id, ())]


@lru_cache(maxsize=None)
def _assigned(function):
    """Name -> the values ``function`` gives it."""
    out = {}
    for made in ast.walk(function):
        if isinstance(made, ast.Assign):
            for target in made.targets:
                for t in ast.walk(target):
                    if isinstance(t, ast.Name) and isinstance(t.ctx, ast.Store):
                        out.setdefault(t.id, []).append(made.value)
    return out


def _of_one_card(value, function, functions):
    """The calls behind an expression that belong to one card."""
    found = set()
    for node in _behind(value, function, functions):
        if isinstance(node, ast.Call):
            name = _name(node.func)
            if name in LOADERS and _base(node.func) != "ast":
                found.add(name)
            elif name in ARRAYS and _base(node.func) in ("cp", "cupy"):
                found.add("cp." + name)
    return sorted(found)


def _names_the_card(key, function, functions):
    return any(_name(node) in CARD for node in _behind(key, function, functions)
               if isinstance(node, (ast.Name, ast.Attribute)))


def kept_without_the_card(text):
    """``(line, function, where, what)`` of each card object that a second card would be handed as its own."""
    tree = ast.parse(text)
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    kept = {t.id for n in tree.body if isinstance(n, (ast.Assign, ast.AnnAssign))
            for t in (n.targets if isinstance(n, ast.Assign) else [n.target]) if isinstance(t, ast.Name)}
    out = []
    for fn in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)):
        decorators = {_name(d.func if isinstance(d, ast.Call) else d) for d in fn.decorator_list}
        arguments = {a.arg for a in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs)}
        if decorators & {"lru_cache", "cache"} and not arguments & CARD:
            what = {call for back in ast.walk(fn) if isinstance(back, ast.Return) and back.value is not None
                    for call in _of_one_card(back.value, fn, functions)}
            if what:
                out.append((fn.lineno, fn.name, "lru_cache", sorted(what)))
        shared = {name for n in ast.walk(fn) if isinstance(n, ast.Global) for name in n.names}
        for made in (n for n in ast.walk(fn) if isinstance(n, ast.Assign)):
            for target in made.targets:
                if isinstance(target, ast.Name) and target.id in shared:
                    where = target.id
                elif (isinstance(target, ast.Subscript) and _name(target.value) in kept
                      and isinstance(target.value, ast.Name)
                      and not _names_the_card(target.slice, fn, functions)):
                    where = target.value.id
                else:
                    continue
                what = _of_one_card(made.value, fn, functions)
                if what:
                    out.append((made.lineno, fn.name, where, what))
    return out


def _sources():
    # The adjoint, the reference solvers and the tools run on one card.
    for path in sorted((ROOT / "gpuwm").rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        if not rel.startswith(("gpuwm/ad/", "gpuwm/_own/", "gpuwm/verify/")):
            yield rel, path
    for path in sorted((ROOT / "tilestream").glob("*.py")):
        if not path.name.startswith("test_"):
            yield path.relative_to(ROOT).as_posix(), path


def test_no_card_object_is_kept_without_its_card():
    wrong = [f"{rel}:{line} {function} keeps {', '.join(what)} in {where}" for rel, path in _sources()
             for line, function, where, what in kept_without_the_card(path.read_text(encoding="utf-8"))
             if (rel, where) not in HARMLESS]
    assert not wrong, "the first card's object is handed to every other card:\n" + "\n".join(wrong)


@pytest.mark.parametrize("text,where", [
    ("@lru_cache(maxsize=None)\ndef f(x):\n    from gpuwm.core import kernels\n    return kernels.compile_diffusion_source(x, 'k', ())\n", "lru_cache"),
    ("@functools.cache\ndef f():\n    m = cp.cuda.function.Module()\n    m.load(b'')\n    return m\n", "lru_cache"),
    ("def g():\n    return load_module('a')\n@lru_cache\ndef f():\n    return g().get_function('b')\n", "lru_cache"),
    ("@lru_cache(maxsize=1)\ndef f():\n    a, b = 1, 2\n    return a, cp.asarray([b])\n", "lru_cache"),
    ("_K = None\ndef f():\n    global _K\n    if _K is None:\n        _K = load_module('a').get_function('b')\n    return _K\n", "_K"),
    ("_T: dict = {}\ndef f(key):\n    if key not in _T:\n        t = cp.asarray(key)\n        _T[key] = (t, 1)\n    return _T[key]\n", "_T"),
])
def test_the_reader_sees_each_way_to_keep_one(text, where):
    assert [row[2] for row in kept_without_the_card(text)] == [where]


@pytest.mark.parametrize("text", [
    "@cuda_cache(maxsize=None)\ndef f(x):\n    return kernels.compile_diffusion_source(x, 'k', ())\n",
    "@lru_cache(maxsize=None)\ndef f(device, x):\n    return kernels.compile_diffusion_source(x, 'k', ())\n",
    "@lru_cache(maxsize=None)\ndef f():\n    return cp.RawModule(code='')\n",
    "@lru_cache(maxsize=None)\ndef f(x):\n    return module_source(x)\n",
    "_T: dict = {}\ndef f(key):\n    key = (cp.cuda.runtime.getDevice(), key)\n    _T[key] = cp.asarray(key)\n",
    "_T: dict = {}\ndef k():\n    return cp.cuda.Device().id, 1\ndef f(x):\n    _T[k()] = cp.asarray(x)\n",
])
def test_the_reader_leaves_the_right_ones_alone(text):
    assert not kept_without_the_card(text)

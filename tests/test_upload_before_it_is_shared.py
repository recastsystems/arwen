"""A table put into a store for its card is on the card before another stream reads it.

THE BREAKAGE THIS PREVENTS: two slabs, or two ensemble members in one process, share one card and launch on streams of
their own. The first one's upload is only queued when the table goes into the store; the second finds it there, launches
at once and reads what the memory held before. ``cuda_cache(ready=True)`` and ``cached_ready`` lay the second stream
behind the upload. ``functools.lru_cache`` does not: thirteen tables stood behind it, and with the first stream held back
a second one read them early (test_table_upload_is_waited_for_gpu.py).
"""
import ast
from types import SimpleNamespace

import pytest

from test_card_in_every_key import _assigned, _behind, _name, _of_one_card, _sources

#: Kept without waiting, read one by one, and right.
HARMLESS = {
    ("gpuwm/core/column_cumulus.py", "_TABLE_CACHE"): "the tables are read back and hashed before they are kept",
    ("gpuwm/core/mynn471_gpu.py", "_PACK_TABLES"): "the key is the addresses of one stream's own arrays",
    ("gpuwm/core/mynn471_gpu.py", "_COPY_TABLES"): "the key is the addresses of one stream's own arrays",
    ("gpuwm/core/mynn_w30.py", "_HELD"): "a diagnostic that is asked for by name, one run at a time",
    ("gpuwm/core/noahmp_slab_libm.py", "_SPLIT_SLOT_KERNELS"): "a function, no array",
    ("gpuwm/core/nssl2_driver_support.py", "lru_cache"): "kept with its own event, and every reader waits for it",
    ("gpuwm/core/scalar_pack.py", "_OCC"): "the slab's own record, and its first stage writes it",
    ("gpuwm/core/slab.py", "_DEVICE_GEOMETRY"): "one parameter object for each slab, made with its own physics",
    ("gpuwm/core/thompson_f32.py", "_GRAPH_DT_STATE"): "written and read under the card's lock",
    ("gpuwm/core/urban_bem.py", "_CLASS_CACHE"): "its error word is read back before it is kept",
    ("gpuwm/core/urban_bep.py", "_CLASS_CACHE"): "kept with its own event, and every reader waits for it",
    ("gpuwm/core/urban_ucm.py", "_STATUS"): "the slab's own urban state",
    ("gpuwm/core/urban_ucm.py", "_MASKS"): "the slab's own mask",
    ("gpuwm/core/winter_pbl.py", "_DIAG_CACHE"): "the slab's own state",
    ("gpuwm/core/winter_pbl.py", "_DX_CACHE"): "the slab's own state",
}
#: What ends the upload, or says that the value belongs to one stream or one thread.
WAITS = {"synchronize", "get", "cached_ready", "_Upload", "asnumpy"}
OWN = {"stream", "get_current_stream", "get_ident", "ptr", "stream_id", "_stream_key"}


def _calls(function):
    return [n for n in ast.walk(function) if isinstance(n, ast.Call)]


def _waits(function):
    return any(isinstance(n.func, ast.Attribute) and n.func.attr in WAITS and not n.args
               or isinstance(n.func, ast.Name) and n.func.id in WAITS
               or any(k.arg == "blocking" and getattr(k.value, "value", None) is True for k in n.keywords)
               for n in _calls(function))


def shared_before_it_is_there(text):
    """``(line, function, where, what)`` of each card array that a second stream may read before it is filled."""
    tree = ast.parse(text)
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    kept = {t.id for n in tree.body if isinstance(n, (ast.Assign, ast.AnnAssign))
            for t in (n.targets if isinstance(n, ast.Assign) else [n.target]) if isinstance(t, ast.Name)}
    out = []
    for fn in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)):
        for d in fn.decorator_list:
            cache = _name(d.func if isinstance(d, ast.Call) else d)
            if cache not in ("cuda_cache", "lru_cache", "cache"):
                continue
            if cache == "cuda_cache" and {k.arg for k in getattr(d, "keywords", ()) if getattr(k.value, "value", None) is True} & {"ready", "stream"}:
                continue
            what = {call for back in ast.walk(fn) if isinstance(back, ast.Return) and back.value is not None
                    for call in _of_one_card(back.value, fn, functions) if call.startswith("cp.")}
            if what and not _waits(fn):
                out.append((fn.lineno, fn.name, cache, sorted(what)))
        shared = {name for n in ast.walk(fn) if isinstance(n, ast.Global) for name in n.names}
        for made in (n for n in ast.walk(fn) if isinstance(n, ast.Assign)):
            for target in made.targets:
                if isinstance(target, ast.Name) and target.id in shared:
                    where = target.id
                elif (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name)
                      and target.value.id in kept
                      and not any(_name(n) in OWN for n in _behind(target.slice, fn, functions)
                                  if isinstance(n, (ast.Name, ast.Attribute)))):
                    where = target.value.id
                else:
                    continue
                what = [call for call in _of_one_card(made.value, fn, functions) if call.startswith("cp.")]
                if what and not _waits(fn):
                    out.append((made.lineno, fn.name, where, what))
    return out


def test_no_table_is_shared_before_it_is_on_the_card():
    wrong = [f"{rel}:{line} {function} keeps {', '.join(what)} in {where}" for rel, path in _sources()
             for line, function, where, what in shared_before_it_is_there(path.read_text(encoding="utf-8"))
             if (rel, where) not in HARMLESS]
    assert not wrong, "a second stream may read these before they are filled:\n" + "\n".join(wrong)


STORE = "_T = {}\ndef f(x):\n    key = (cp.cuda.Device().id, x)\n"


@pytest.mark.parametrize("text,where", [
    (STORE + "    t = _T.get(key)\n    if t is None:\n        t = cp.asarray(x)\n        _T[key] = t\n    return t\n", "_T"),
    (STORE + "    _T[key] = (cp.asarray(x), cp.zeros(3))\n    return _T[key]\n", "_T"),
    ("@cuda_cache(maxsize=None)\ndef f(x):\n    return cp.asarray(x)\n", "cuda_cache"),
    ("@lru_cache(maxsize=None)\ndef f(device):\n    return cp.asarray(device)\n", "lru_cache"),
    ("@functools.cache\ndef f(device):\n    t = cp.asarray(device)\n    return t, 3\n", "cache"),
    ("_M = None\ndef f():\n    global _M\n    _M = cp.zeros(4)\n    return _M\n", "_M"),
])
def test_the_reader_names(text, where):
    assert [found[2] for found in shared_before_it_is_there(text)] == [where]


@pytest.mark.parametrize("text", [
    "@cuda_cache(ready=True)\ndef f(x):\n    return cp.asarray(x)\n",
    "@cuda_cache(stream=True)\ndef f(x):\n    return cp.empty(x)\n",
    "@cuda_cache(maxsize=None)\ndef f(x):\n    return compile_noftz_module(x)\n",
    "@lru_cache(None)\ndef f(x):\n    t = cp.asarray(x)\n    cp.cuda.get_current_stream().synchronize()\n    return t\n",
    "@lru_cache(None)\ndef f(x):\n    return np.asarray(x)\n",
    STORE + "    return cached_ready(cp, _T, key, lambda: cp.asarray(x))\n",
    STORE + "    t = cp.asarray(x)\n    cp.cuda.get_current_stream().synchronize()\n    _T[key] = t\n    return t\n",
    "_T = {}\ndef f(x):\n    key = (cp.cuda.Device().id, cp.cuda.get_current_stream().ptr)\n    _T[key] = cp.empty(x)\n",
])
def test_the_reader_lets_pass(text):
    assert shared_before_it_is_there(text) == []


class Busy(dict):
    """A store that another thread adds to while this one walks it."""

    def _walk(self, kind):
        for item in kind(self):
            self[(9, len(self))] = None
            yield item

    def __iter__(self):
        return self._walk(dict.keys)

    def values(self):
        return self._walk(dict.values)

    def items(self):
        return self._walk(dict.items)


def test_the_arena_of_finished_threads_is_cleared_while_another_slab_adds_its_own(monkeypatch):
    from gpuwm.core import column_scratch
    block = SimpleNamespace(nbytes=8)
    monkeypatch.setattr(column_scratch, "_ARENA", Busy({(0, -1): block, (0, -2): block}))
    column_scratch._forget_finished_threads()
    assert not column_scratch._ARENA.keys() & {(0, -1), (0, -2)}
    monkeypatch.setattr(column_scratch, "_ARENA", Busy({(0, 1): block, (1, 1): block}))
    assert column_scratch.release() == 16


def test_a_stream_is_retired_while_another_adds_its_scratch(monkeypatch):
    from gpuwm.core import ruc_gpu
    monkeypatch.setattr(ruc_gpu, "cp", SimpleNamespace(cuda=SimpleNamespace(runtime=SimpleNamespace(getDevice=lambda: 0))))
    stream = SimpleNamespace(ptr=5, synchronize=lambda: None)
    for name in ("_SFCTMP_SCRATCH", "_SFCTMP_TABLE_CACHE", "_SFCTMP_UPLOADS"):
        monkeypatch.setattr(ruc_gpu, name, Busy({(0, 5, "a"): 1, (0, 6, "a"): 1}))
    monkeypatch.setattr(ruc_gpu, "_SFCTMP_CONTEXT_STREAMS", Busy({(0, 1): 5, (0, 2): 6}))
    monkeypatch.setattr(ruc_gpu, "_SFCTMP_FLAG_CONTEXT", {(0, 1): 1, (0, 2): 1})
    assert ruc_gpu.release_ruc_stream_scratch(device_id=0, stream=stream) == {
        "scratch": 1, "tables": 1, "uploads": 1, "flag_contexts": 1}
    assert dict.keys(ruc_gpu._SFCTMP_FLAG_CONTEXT) == {(0, 2)}

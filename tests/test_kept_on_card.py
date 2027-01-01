"""What the modules keep on the card goes with a stream, goes when a nest leaves its place, or was never made there."""
import ast
from contextlib import nullcontext
import sys
from types import ModuleType, SimpleNamespace

import pytest

from gpuwm.core import kept_on_card
from test_card_in_every_key import ROOT, _name, _of_one_card, _sources

#: Read one by one: no card memory, or who lets it go.
GOES_ANOTHER_WAY = {
    ("gpuwm/core/microphysics.py", "_RING_TABLES"): "weak: it goes with the slab's state",
    ("gpuwm/core/scalar_pack.py", "_OCC"): "weak: it goes with the slab's state",
    ("gpuwm/core/winter_pbl.py", "_DIAG_CACHE"): "weak: it goes with the slab's state",
    ("gpuwm/core/winter_pbl.py", "_DX_CACHE"): "weak: it goes with the slab's state",
    ("gpuwm/core/thompson_f32.py", "_F32_TABLES"): "made with the card's shared allocator",
    ("gpuwm/core/g3.py", "_SLOT_COUNT"): "a module and an integer",
    ("gpuwm/core/noahmp_slab_libm.py", "_SPLIT_SLOT_KERNELS"): "a function",
    ("gpuwm/core/physics.py", "_MICROPHYSICS_INIT_RECEIPTS"): "words of a receipt",
    ("gpuwm/core/wsm6.py", "_WSM6_GRAPH_CACHE"): "recorded calls, each named by every address it reads",
}
RELEASED = {name: module for module, name in kept_on_card.RELEASERS}


def _path(module):
    return module.replace(".", "/") + ".py"


def _words(function):
    return {_name(node) for node in ast.walk(function) if isinstance(node, (ast.Name, ast.Attribute))}


def kept_in_the_place(rel, text):
    """``(line, function, table)`` of each module table of ``text`` that would keep card memory of a place a nest left."""
    tree = ast.parse(text.replace("xp.", "cp."))
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    kept = {t.id for n in tree.body if isinstance(n, (ast.Assign, ast.AnnAssign))
            for t in (n.targets if isinstance(n, ast.Assign) else [n.target]) if isinstance(t, ast.Name)}
    listed = {name for module, name, *_ in (*kept_on_card.OF_A_STREAM, *kept_on_card.MADE_AGAIN) if _path(module) == rel}
    for name, module in RELEASED.items():
        if _path(module) == rel:
            listed |= _words(functions[name])
    out = []
    for fn in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)):
        if _words(fn) & {"for_the_run", "cached_ready"}:
            continue
        found = []
        for d in fn.decorator_list:
            cache = _name(d.func if isinstance(d, ast.Call) else d)
            ready = any(k.arg == "ready" and getattr(k.value, "value", None) is True for k in getattr(d, "keywords", ()))
            if cache in ("cuda_cache", "lru_cache", "cache") and not ready:
                found += [(cache, back.value) for back in ast.walk(fn) if isinstance(back, ast.Return) and back.value is not None]
        shared = {name for n in ast.walk(fn) if isinstance(n, ast.Global) for name in n.names}
        for made in ast.walk(fn):
            if isinstance(made, ast.Assign):
                for target in made.targets:
                    if isinstance(target, ast.Name) and target.id in shared:
                        found.append((target.id, made.value))
                    elif isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name) and target.value.id in kept:
                        found.append((target.value.id, made.value))
            elif (isinstance(made, ast.Call) and isinstance(made.func, ast.Attribute) and made.func.attr in ("setdefault", "append")
                  and isinstance(made.func.value, ast.Name) and made.func.value.id in kept and made.args):
                found.append((made.func.value.id, made.args[-1]))
        out += [(fn.lineno, fn.name, where) for where, value in found if where not in listed
                and any(call.startswith("cp.") for call in _of_one_card(value, fn, functions))]
    return out


def test_every_table_with_card_memory_is_one_of_the_three_kinds():
    wrong = [f"{rel}:{line} {function} keeps card memory in {where}" for rel, path in _sources()
             for line, function, where in kept_in_the_place(rel, path.read_text(encoding="utf-8"))
             if (rel, where) not in GOES_ANOTHER_WAY]
    assert not wrong, ("a nest in tiles steps in the block of card memory its next move empties; see "
                       "gpuwm/core/kept_on_card.py:\n" + "\n".join(wrong))


STORE = "_T = {}\ndef f(x):\n    key = (cp.cuda.Device().id, x)\n"


@pytest.mark.parametrize("text,found", [
    (STORE + "    _T[key] = cp.empty(x)\n", ["_T"]),
    (STORE + "    t = cp.asarray(x)\n    _T[key] = (t, 1)\n", ["_T"]),
    (STORE + "    _T.setdefault(key, cp.zeros(3))\n", ["_T"]),
    ("_M = None\ndef f():\n    global _M\n    _M = cp.zeros(4)\n", ["_M"]),
    ("@lru_cache(None)\ndef f(x):\n    return cp.asarray(x)\n", ["lru_cache"]),
    ("@cuda_cache(stream=True)\ndef f(x):\n    return cp.empty(x)\n", ["cuda_cache"]),
    ("def f(xp, x):\n    _X[1] = xp.asarray(x)\n_X = {}\n", ["_X"]),
    ("@cuda_cache(maxsize=None, ready=True)\ndef f(x):\n    return cp.asarray(x)\n", []),
    (STORE + "    with for_the_run():\n        _T[key] = cp.empty(x)\n", []),
    (STORE + "    return cached_ready(cp, _T, key, lambda: cp.asarray(x))\n", []),
    (STORE + "    _T[key] = len(x)\n", []),
])
def test_the_reader(text, found):
    assert [where for _, _, where in kept_in_the_place("gpuwm/core/one_more.py", text)] == found


def test_every_listed_table_and_release_is_there():
    """A table that gets another name would stay on the card without a word."""
    for module, name, *places in (*kept_on_card.OF_A_STREAM, *kept_on_card.MADE_AGAIN, *kept_on_card.RELEASERS):
        tree = ast.parse((ROOT / _path(module)).read_text(encoding="utf-8"))
        there = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)} | {
            t.id for n in tree.body if isinstance(n, (ast.Assign, ast.AnnAssign))
            for t in (n.targets if isinstance(n, ast.Assign) else [n.target]) if isinstance(t, ast.Name)}
        assert name in there, (module, name)


class Array:
    __cuda_array_interface__ = {}

    def __init__(self, address):
        self.data = SimpleNamespace(ptr=address)


@pytest.fixture
def tables(monkeypatch):
    """The listed modules as empty shells: nothing of the physics is loaded for this."""
    for module in {module for module, *_ in (*kept_on_card.RELEASERS, *kept_on_card.OF_A_STREAM, *kept_on_card.MADE_AGAIN)}:
        monkeypatch.setitem(sys.modules, module, ModuleType(module))
    return lambda module, name, table: (setattr(sys.modules[module], name, table), table)[1]


def test_a_finished_streams_memory_goes_and_no_other(tables):
    ysu = tables("gpuwm.core.ysu", "_YSU_WORKSPACE_CACHE", {(0, 7, 100): 1, (0, 8, 100): 2, (0, 7, 101): 3, (1, 7, 100): 4})
    prep = tables("gpuwm.core.rrtmg_legacy_prep", "_XP_TABLES", {"numpy": 1, ("cupy", 0, 100): 2, ("cupy", 0, 0): 3})
    asked = []
    sys.modules["gpuwm.core.ruc_gpu"].release_ruc_stream_scratch = lambda **which: asked.append(which)
    stream = SimpleNamespace(ptr=100)
    kept_on_card.retire_stream(0, stream)
    assert ysu == {(0, 7, 101): 3, (1, 7, 100): 4}
    assert prep == {"numpy": 1, ("cupy", 0, 0): 3}
    assert asked == [dict(device_id=0, stream=stream)]


def test_what_lies_in_the_block_goes_and_nothing_beside_it(tables):
    arena = tables("gpuwm.core.column_scratch", "_ARENA", {(0, 7): Array(1000), (0, 8): Array(4096)})
    copies = tables("gpuwm.core.mynn471_gpu", "_COPY_TABLES", {"a": Array(1999), "b": Array(2000), "c": Array(999)})
    status = tables("gpuwm.core.urban_ucm", "_STATUS", {1: ("state", Array(1500)), 2: ("state", Array(5000))})
    assert kept_on_card.leave([(1000, 1000), (4096, 512)]) == 4
    assert (arena, sorted(copies), sorted(status)) == ({}, ["b", "c"], [2])
    assert kept_on_card.leave([]) == 0


def test_a_value_for_the_run_is_made_outside_the_block(monkeypatch):
    class Block:
        left_at_a_move = True

        def malloc(self, size):
            raise AssertionError("made in the block")

    used, now = [], [None]
    fake = ModuleType("cupy")
    fake.cuda = SimpleNamespace(get_allocator=lambda: now[0], using_allocator=lambda malloc: used.append(malloc) or nullcontext())
    fake.get_default_memory_pool = lambda: SimpleNamespace(malloc="the card's pool")
    monkeypatch.setitem(sys.modules, "cupy", fake)
    for elsewhere in (None, lambda size: None, SimpleNamespace().__init__):
        now[0] = elsewhere
        with kept_on_card.for_the_run():
            pass
    assert used == []
    now[0] = Block().malloc
    with kept_on_card.for_the_run():
        pass
    assert used == ["the card's pool"]


def test_the_stability_sums_leave_the_ledger_of_the_domain():
    from gpuwm.core.health_ledger import HealthLedger
    from gpuwm.core.streaming import StreamedStability, release_stability

    domain, read = HealthLedger.__new__(HealthLedger), []
    domain._children = []
    own = SimpleNamespace(drain=lambda: read.append(True))
    domain.attach(own)
    sums = StreamedStability.__new__(StreamedStability)
    sums._partial = sums._other = sums._result = sums._reading = object()
    sums._late = (domain, own, "stream", "record")
    owner = SimpleNamespace(stability=sums)
    release_stability(owner)
    assert owner.stability is None and read == [True] and domain._children == []
    assert (sums._partial, sums._other, sums._result, sums._late, sums._reading) == (None,)*5
    release_stability(owner)


def test_the_windows_cut_for_the_forcing_go_with_their_tables():
    from gpuwm.core.nest import NestCoupler

    whole, cut = (SimpleNamespace(_device={"ci": 1}) for _ in range(2))
    coupler = NestCoupler.__new__(NestCoupler)
    coupler.registrations = {"m": whole}
    coupler._force_window_registrations = (whole,)
    coupler._force_window_cache = {"m": (("w", "window", "destination", cut, "donor"),)}
    coupler.let_tables_go()
    assert whole._device == cut._device == {} and coupler._force_window_cache == {}
    assert coupler._force_window_registrations is None

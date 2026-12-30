"""An automatic plan must keep its own pool and capture the startup jobs first."""
from types import SimpleNamespace

import pytest

from gpuwm import early_compile as early, kernel_plan as plan
from gpuwm.core import streaming


@pytest.fixture
def automatic(monkeypatch):
    cfg = SimpleNamespace(mp_physics=8, dfi_opt=0, nz=49)
    exp = SimpleNamespace(domains=[None], root=SimpleNamespace(run=cfg),
                          devices=None, tiles=streaming.StreamingOptions(mode="auto"))
    monkeypatch.setattr(early._local, "preview", None, raising=False)
    monkeypatch.setattr(early, "_requested", lambda: True)
    monkeypatch.setattr(early, "worker_count", lambda: 2)
    monkeypatch.setattr(early.Preview, "prepare", lambda *a: pytest.fail("predicted window"))
    monkeypatch.setattr(streaming, "tile_specs", lambda *a: [SimpleNamespace(cny=274, cnx=199)])
    monkeypatch.delenv("GPUWM_TILE_PRECOMPILE", raising=False)
    early.begin(exp, "hrrr", wait_for_store=True)
    obj = early._local.preview
    assert obj.deferred and obj.pool is None
    assert early.claim("120", {}, {}) is None and early._local.preview is obj
    yield exp, obj
    early.discard()


def test_admitted_only(automatic, monkeypatch):
    exp, obj = automatic
    queue = []
    record = {"workers": 4, "device_arch": "120"}
    pool = object()
    state = dict(replay=record, compiler_pool=pool, worker_identity={"compiler": "test"},
                 aot_coverage={"held"})
    monkeypatch.setattr(plan, "_state", state)
    monkeypatch.setattr(plan, "submit", lambda *a: queue.append(a))
    monkeypatch.setattr(early, "candidates", lambda ex, sh: [("unit", "key", {"test": 1})])
    monkeypatch.setattr(plan, "_aot_cached", lambda a, arch, keys: arch == "120" and "held" in keys)
    for _ in range(2):
        early.refine(exp, SimpleNamespace(stream=True))
    assert obj.pool is pool and obj.bound is record
    assert obj.stats["workers"] == 4 and obj.stats["admitted_shape"] == [49, 274, 199]
    (job,) = queue
    assert job[-1] == (49, 274, 199)
    job[0](*job[1:])
    assert obj.stats["cached"] == 1 and obj.stats["errors"] == 0


def test_resident_or_no_pool(automatic, monkeypatch):
    exp, obj = automatic
    monkeypatch.setattr(plan, "_state", {})
    for decision in (None, SimpleNamespace(stream=False), SimpleNamespace(stream=True)):
        early.refine(exp, decision)
    assert obj.pool is None and obj.bound is None and not obj.stats["errors"]


def test_store_dispatch_follows_restore():
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    tree = ast.parse((root / "gpuwm/prepared_single_domain_forecast.py").read_text())
    branches = [node for node in ast.walk(tree) if isinstance(node, ast.If)
                and ast.unparse(node.test) == "init_road == 'store'"]
    block = next(b for b in branches if "store_from_prepared_cache(" in ast.unparse(b))
    body = ast.unparse(ast.Module(body=block.body, type_ignores=[]))
    assert body.index("store_from_prepared_cache(") < body.index(
        "_validate_store_direct_vertical_contract(") < body.index(".refine(")

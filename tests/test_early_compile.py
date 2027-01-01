"""Only exact compiler requests may enter a live forecast's flight table."""
from concurrent.futures import Future
from types import SimpleNamespace

import pytest

from gpuwm import early_compile as early, kernel_plan as plan


@pytest.mark.parametrize("cpus,budget,width", [
    (2, 8000, 0), (3, 1024, 1), (8, 8192, 6), (12, 16384, 8),
    (20, 2048, 2), (4, 1023, 0), (6, None, 0)])
def test_budget(monkeypatch, cpus, budget, width):
    from gpuwm.ingest import preparation_workers as workers

    monkeypatch.setattr(workers, "cpu_budget", lambda: dict(available_cpus=cpus))
    monkeypatch.setattr(plan.compile_memory, "budget_mib", lambda: budget)
    monkeypatch.delenv("GPUWM_KERNEL_PLAN_WORKERS", raising=False)
    assert early.worker_count() == width
    monkeypatch.setenv("GPUWM_KERNEL_PLAN_WORKERS", "1")
    assert early.worker_count() == min(width, 1)


def test_disabled_command_never_enters_preview(monkeypatch):
    monkeypatch.setenv("GPUWM_TILE_PRECOMPILE", "0")
    monkeypatch.setattr(early, "_requested", lambda: pytest.fail("disabled"))
    early.begin(None, None)


@pytest.mark.parametrize("name,value", [
    ("GPUWM_NUMERICS", "strict"), ("GPUWM_WRF_EXACT", "1"),
    ("GPUWM_FAST_DEFAULTS", "0"), ("GPUWM_KERNEL_PREWARM", "off"),
    ("GPUWM_KERNEL_PLAN", "off"), ("GPUWM_AOT_RECORD", "1")])
def test_active_only_for_ordinary_fast_forecasts(monkeypatch, name, value):
    import sys
    from gpuwm import local_gpu, hip_backend

    # The engine also honors policy latched at import. Check it explicitly,
    # then exercise each individual admission gate in a fresh policy state.
    from gpuwm.core import regional_speed
    if regional_speed.strict_requested():
        assert not early._requested()
    monkeypatch.setitem(sys.modules, "gpuwm.wrf_exact", SimpleNamespace(ENABLED=False))
    monkeypatch.setitem(sys.modules, "gpuwm.numerics", SimpleNamespace(_mode=None))

    monkeypatch.setattr(local_gpu, "no_local_gpu", lambda: False)
    monkeypatch.setattr(hip_backend, "active", lambda: False)
    monkeypatch.setitem(plan._state, "installed", False)
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    for key in ("GPUWM_WRF_EXACT", "GPUWM_KERNEL_PREWARM", "GPUWM_KERNEL_PLAN",
                "GPUWM_TILE_PRECOMPILE", "GPUWM_AOT_RECORD"):
        monkeypatch.delenv(key, raising=False)
    assert early._requested()
    monkeypatch.setenv(name, value)
    assert not early._requested()


class Pool:
    def __init__(self):
        self.calls = []
        self.closed = False

    def submit(self, fn, args, arch, identity, **kwargs):
        job = Future()
        self.calls.append((args, arch, identity))
        job.set_result(((b"cubin", {}), dict(seconds=.25, cpu_seconds=.2, pid=1)))
        return job

    def shutdown(self, *, wait, cancel_futures):
        assert not wait and cancel_futures
        self.closed = True


def arguments(shape):
    return dict(source="int x = " + str(shape[-1]) + ";", options=["--std=c++17"],
                filename="column.cu", name_expressions=None,
                cache_in_memory=False, arch="device", method=None)


def rows(exp, shape):
    args = arguments(shape)
    return [("column", plan._key(args), args)] * 2


@pytest.fixture
def preview(monkeypatch):
    obj = early.Preview()
    obj.arch, obj.shape, obj.identity = "120", (49, 21, 11), {"compiler": "test"}
    obj.pool, obj.images, obj.packs = Pool(), None, ()
    obj.initialized.set()
    monkeypatch.setattr(early._local, "preview", obj, raising=False)
    monkeypatch.setattr(early, "candidates", rows)
    monkeypatch.setattr(plan, "_flight", {})
    monkeypatch.setattr(plan, "_state", {"counts": {}})
    monkeypatch.setattr(plan.compile_memory, "budget_mib", lambda: 2048)
    monkeypatch.setattr(plan.compile_memory, "compile_mib", lambda a: 1024)
    return obj


def test_preview_reports_the_first_uncached_compile_once(preview, monkeypatch, capsys):
    from gpuwm import kernel_images

    monkeypatch.setattr(kernel_images, "_SAID", set())
    preview.schedule(None, (56, 320, 400))
    preview.schedule(None, (56, 320, 390))
    assert len(preview.pool.calls) == 2
    line = capsys.readouterr().err
    assert "56 levels" in line and "minutes" in line and line.count("\n") == 1


def test_only_exact_program_joins(preview):
    obj = preview
    obj.schedule(None, obj.shape)
    assert len(obj.pool.calls) == 1 and not plan._flight
    record = dict(pool_cpu_seconds=0, pool_seconds=0, pool_compiled=0,
                  pool_failed=0, pool_processes=[])
    assert early.claim("120", obj.identity, record) is obj.pool
    args = arguments(obj.shape)
    assert plan._flight[plan._key(args)].result() == (b"cubin", {})
    for changes in (dict(filename="other.cu"), dict(options=["-O0"]),
                    dict(cache_in_memory=True), dict(name_expressions=["x"]),
                    dict(source="int x = 10;"), dict(arch="89")):
        assert plan._key(dict(args, **changes)) not in plan._flight
    obj.schedule(None, obj.shape)
    obj.schedule(None, (49, 21, 12))
    assert len(obj.pool.calls) == len(plan._flight) == record["pool_compiled"] == 2
    early.discard()
    assert not obj.pool.closed  # live plan owns this pool now


@pytest.mark.parametrize("arch,compiler", [("89", "test"), ("120", "different")])
def test_mismatch_drops_private_pool(preview, arch, compiler):
    preview.schedule(None, preview.shape)
    assert early.claim(arch, {"compiler": compiler}, {}) is None
    assert not plan._flight and preview.pool.closed


def test_memory_and_cache_skips(monkeypatch, preview):
    obj = preview
    monkeypatch.setattr(plan.compile_memory, "budget_mib", lambda: 100)
    obj.schedule(None, obj.shape)
    assert obj.stats["memory_skips"] == 1
    obj.images = SimpleNamespace(get=lambda args: (b"warm", {}))
    obj.schedule(None, (49, 21, 13))
    assert obj.stats["cached"] == 1 and not obj.pool.calls


def test_static_request_wins_race(preview):
    obj = preview
    key = plan._key(arguments(obj.shape))
    existing = plan._flight[key] = Future()
    assert early.claim("120", obj.identity, {}) is obj.pool
    obj.schedule(None, obj.shape)
    assert plan._flight[key] is existing and not obj.pool.calls


def test_failed_hint_is_discardable(monkeypatch, preview):
    from gpuwm import early_hint

    preview.pool = None
    monkeypatch.setattr(early_hint, "forecast_hint", lambda *a, **kw: 1 / 0)
    preview.prepare(None, "hrrr", None)
    assert preview.stats["errors"] == 1 and not plan._flight
    assert early.claim("120", preview.identity, {}) is None
    assert preview.closed


def test_pack_probe_cannot_change_fetch_decision(monkeypatch):
    from gpuwm import kernel_aot, kernel_pack, kernel_images

    monkeypatch.delenv("GPUWM_AOT_PACK", raising=False)
    monkeypatch.setattr(kernel_pack, "serving", lambda i: i)
    monkeypatch.setattr(kernel_aot, "Pack", lambda **kw: kw["identity"])
    monkeypatch.setattr(kernel_images, "on_this_machine", lambda i: None)
    monkeypatch.setattr(kernel_images, "bundle_path",
                        lambda *a, **kw: pytest.fail("would cache negative lookup"))
    assert early._packs("identity") == ["identity"]

"""Test the child compile bridge without a CUDA device or an NVRTC install."""

from contextvars import copy_context
from concurrent.futures import ThreadPoolExecutor
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from gpuwm import kernel_aot as aot
from gpuwm import kernel_plan, moving_compile as warm


class _Device:
    id = 3
    compute_capability = "120"

    def __init__(self, owner=3):
        assert owner == self.id

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass


@pytest.fixture
def compiler(monkeypatch):
    from gpuwm import numerics
    monkeypatch.setattr(numerics, "_mode", "fast")
    events = []

    def compile_source(*args):
        events.append("compiled")
        return b"image", None

    cc = SimpleNamespace(
        _compile_using_nvrtc_no_warning=compile_source,
        _get_arch=lambda: "120",
        _get_arch_for_options_for_nvrtc=lambda arch: (arch, "cubin"))
    cuda = SimpleNamespace(compiler=cc, Device=_Device,
                           runtime=SimpleNamespace(getDeviceCount=lambda: 1))
    cp = SimpleNamespace(cuda=cuda)
    monkeypatch.setitem(sys.modules, "cupy", cp)
    monkeypatch.setitem(sys.modules, "cupy.cuda", cuda)
    row = {"compiler_route": aot.RAW_ROUTE}
    pack = SimpleNamespace(rows=[row], select=lambda *_a, **_k: (None, "module_missing"))
    monkeypatch.setattr(aot, "mark", lambda source, *_a, **_k: events.append(source))
    monkeypatch.setattr(aot, "count_compile", lambda: events.append("count"))
    monkeypatch.delenv("GPUWM_AOT", raising=False)
    aot._raw_bridge(cp, pack)
    with warm.compile_scope(True):
        aot._child_compile.set(warm._Requests(8192))
        yield cc._compile_using_nvrtc_no_warning, events, pack


def test_one_cold_compile_counted_at_the_foreground_loader(compiler):
    compile_module, events, _ = compiler
    warm._prepare(3, ((compile_module, ("test",)), (compile_module, ("test",))))
    assert events == ["compiled"]
    assert not kernel_plan._capturing()
    assert compile_module("test") == (b"image", None)
    assert events == ["compiled", "count", "jit"]
    assert not aot._child_compile.get().pending


def test_foreground_first_does_not_compile_again(compiler):
    compile_module, events, _ = compiler
    compile_module("test")
    warm._prepare(3, ((compile_module, ("test",)),))
    assert events == ["compiled", "jit"]


def test_warm_hit_still_verifies_on_use(compiler):
    compile_module, events, pack = compiler
    pack.select = lambda *_a, **_k: ({}, None)
    pack.image = lambda _: events.append("checked") or b"pack"
    warm._prepare(3, ((compile_module, ("test",)),))
    assert not events
    assert compile_module("test") == (b"pack", None)
    assert events == ["checked", "aot"]
    pack.image = lambda _: None
    assert compile_module("damaged") == (b"image", None)
    assert events[-2:] == ["compiled", "jit"]


@pytest.mark.parametrize("other", [
    {"source": "changed"}, {"arch": "86"}, {"options": ("-DCASE=2",)},
    {"filename": "other.cu"}, {"name_expressions": ["another"]},
])
def test_different_request_never_borrows_image(compiler, other):
    compile_module, events, _ = compiler
    warm._prepare(3, ((compile_module, ("test",)),))
    compile_module(**({"source": "test"} | other))
    assert events == ["compiled", "compiled", "jit"]


def _request(function):
    metadata = aot.raw_metadata({})
    return aot._child_compile.get().request(function, "request", "test", "120", (), metadata)


def test_inflight_request_is_joined(compiler):
    entered, release = threading.Event(), threading.Event()
    calls = []

    def compile_now():
        calls.append("compile")
        entered.set()
        assert release.wait(timeout=5)
        return b"result", None

    with ThreadPoolExecutor(2) as pool:
        job = pool.submit(copy_context().run, warm._prepare, 3, ((_request, (compile_now,)),))
        assert entered.wait(timeout=5)
        needs = pool.submit(copy_context().run, _request, compile_now)
        release.set()
        assert needs.result(timeout=5) == (b"result", None)
        job.result(timeout=5)
    assert calls == ["compile"]


def test_worker_failure_retried_at_original_call_site(compiler):
    def broken():
        raise OSError("compiler refused the request")

    initial = aot._child_compile.get().available
    warm._prepare(3, ((_request, (broken,)),))
    assert aot._child_compile.get().available == initial
    with pytest.raises(OSError, match="compiler refused"):
        _request(broken)


def test_budget_shortage_and_nested_scope(compiler):
    compile_module, events, _ = compiler
    current = aot._child_compile.get()
    current.available = 1
    warm._prepare(3, ((compile_module, ("test",)),))
    assert not events
    with warm.compile_scope(False):
        assert aot._child_compile.get() is None
        compile_module("test")
    assert aot._child_compile.get() is current
    assert events == ["compiled", "jit"]


@pytest.mark.parametrize("name,value", [
    ("GPUWM_FAST_DEFAULTS", "0"), ("GPUWM_WRF_EXACT", "1"),
    ("GPUWM_NUMERICS", "strict"), ("GPUWM_KERNEL_PREWARM", "off"),
    ("GPUWM_KERNEL_PLAN", "off"), ("CUPY_CACHE_IN_MEMORY", "1"), ("GPUWM_AOT", "0"),
])
def test_disabled_does_not_probe_the_device(monkeypatch, name, value):
    from gpuwm import local_gpu

    def no_probe():
        pytest.fail("disabled preparation queried the device")

    from gpuwm import numerics
    monkeypatch.setattr(numerics, "_mode", "fast")
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.delenv("GPUWM_WRF_EXACT", raising=False)
    monkeypatch.delenv("GPUWM_NUMERICS", raising=False)
    monkeypatch.setenv(name, value)
    monkeypatch.setattr(local_gpu, "no_local_gpu", no_probe)
    cfg = SimpleNamespace(sf_surface_physics=3, km_opt=2, bl_pbl_physics=0)
    with warm.compile_scope(True):
        warm.prepare_child(cfg, "cuda")
        assert aot._child_compile.get() is None


def test_workers_stop_between_jobs_and_join_before_scope_exit(compiler):
    from gpuwm import child_inputs

    entered = threading.Event()
    calls = []

    def first():
        entered.set()
        if child_inputs._reads.get()[1].wait(timeout=5):
            calls.append("joined")

    jobs = ((first, ()), (calls.append, ("unexpected",)))
    with pytest.raises(KeyboardInterrupt):
        with child_inputs.input_reads():
            future = child_inputs.read_beside(copy_context().run, warm._prepare, 3, jobs)
            assert entered.wait(timeout=5)
            raise KeyboardInterrupt
    future.result(timeout=5)
    assert calls == ["joined"]


def test_source_loaders_follow_child_selectors(monkeypatch):
    from gpuwm.core import nssl2_contract, nssl2_fast

    monkeypatch.setattr(nssl2_fast, "enabled", lambda: True)
    monkeypatch.setattr(nssl2_fast, "direct_fall", nssl2_fast.fall_height)
    monkeypatch.setattr(nssl2_contract, "resolve_nssl2_mode_for_config",
                        lambda cfg: SimpleNamespace(predicted_ccn=True))
    cfg = SimpleNamespace(mp_physics=18, sf_surface_physics=3, num_soil_layers=9,
                          ruc_soilprop="wrf_45", ruc_snow="wrf_461", nz=64, cu_physics=0,
                          nssl_alphah=0, nssl_alphahl=1, nssl_icdx=6, nssl_icdxhl=6, nssl_cccn=0.5e9)
    land, physics = warm._loaders(cfg, "120")
    assert land[0][1] == ("ruc_driver_prologue", 9, "wrf_45", "wrf_461")
    assert [args[0] for _, args in physics] == [
        "nssl2_fused_gs", "nssl2_prepare", "nssl2_driver_support", "nssl2_prepare_ice",
        "nssl2_gs_supersaturation", "nssl2_registry_fall"]
    assert physics[-1][1][-1] == 64
    cfg.nz = 49
    assert list(warm._loaders(cfg, "120"))[1][-1][1][-1] == 52
    for cfg.nz, height in ((65, 80), (80, 80), (81, 84), (96, 96), (97, 100),
                           (100, 100), (104, 104), (112, 112), (127, 128), (128, 128)):
        jobs = [args for _, args in list(warm._loaders(cfg, "120"))[1]]
        assert jobs[-1] == ("nssl2_registry_fall", "nssl2_sediment_all_parallel_64", height)
        # The first step's fallout too: above 64 levels at the same block height, not the entries for 256 levels.
        assert [args for args in jobs if args[0] == "nssl2_driver_support"] == [
            ("nssl2_driver_support", "nssl2_sediment_all_parallel_64", height)]
    cfg.nz = 129
    assert not {"nssl2_registry_fall", "nssl2_driver_support"} & {args[0] for _, args in list(warm._loaders(cfg, "120"))[1]}
    cfg.nz = 97
    monkeypatch.setattr(nssl2_contract, "resolve_nssl2_mode_for_config",
                        lambda cfg: SimpleNamespace(predicted_ccn=False))
    monkeypatch.setattr(nssl2_fast, "diagnostic_ccn_enabled", lambda: True)
    assert list(warm._loaders(cfg, "120"))[1][-1][1] == (
        "nssl2_registry_fall_diagnostic_ccn", "nssl2_sediment_all_parallel_64", 100)
    monkeypatch.setattr(nssl2_fast, "direct_fall", lambda nz: None)
    assert not any(args[0].startswith("nssl2_registry_fall")
                   for _, args in list(warm._loaders(cfg, "120"))[1])
    assert [args for _, args in list(warm._loaders(cfg, "86"))[1]] == [
        ("nssl2_fused_gs", "nssl2_fused_gs")]
    cfg.ruc_snow_closure = True
    cfg.nssl_icdx = 1
    assert not list(warm._loaders(cfg, "120"))


def _asked(monkeypatch, cfg, arch):
    """What each job of _size_loaders hands to the compiler: (name, source, options), without a card."""
    from gpuwm.core import kernels
    asked = []

    class Module:
        def get_function(self, name):
            return name

    monkeypatch.setattr(kernels, "_load_module_preserving_subnormals",
                        lambda name, source, options: asked.append((name, source, tuple(options))) or Module())
    for jobs in warm._size_loaders(cfg, arch):
        for loader, arguments in jobs:
            loader(*arguments)
    return asked


def test_the_kernels_of_the_nests_size_are_built_side_by_side(monkeypatch):
    """Every job is one kernel of this size, asked for word for word as the step asks for it."""
    from gpuwm.core import rk_stage_fused as stage

    monkeypatch.delenv("GPUWM_RK_STAGE_FUSED", raising=False)
    cfg = SimpleNamespace(use_theta_m=1, mp_physics=18, nz=64, ny=258, nx=264)
    assert [len(jobs) for jobs in warm._size_loaders(cfg, "120")] == [1, 1]
    b, a = _asked(monkeypatch, cfg, "120")
    assert (a[0], b[0]) == ("rk_stage_r3_wide_64_258_264_stage_a", "rk_stage_r3_wide_64_258_264_stage_b")
    assert a[1] == stage.source((64, 258, 264), True, True) and a[2] == stage._ORDERED
    assert b[1] == stage.source((64, 258, 264), True, False)
    assert "ny=258, nx=264" in a[1] and "ny=258, nx=264" in b[1]

    dry, phi = _asked(monkeypatch, cfg, "89")
    assert (dry[0], phi[0]) == ("mapped_dry_increment", "dycore_relaxed_phi_moist_grid")
    assert all("258" in text and "264" in text for _, text, _ in (dry, phi))


@pytest.mark.parametrize("orders", [(3, 3), (5, 5), (5, 3), (3, 5)])
def test_the_kernels_built_ahead_are_the_ones_the_step_asks_for(monkeypatch, orders):
    """The step's own loader (prewarm) and the build ahead hand the same names, texts and options to the compiler."""
    from gpuwm.core import advection, kernels, lbc_nest_units, rk_stage_fused as stage  # noqa: F401 (prewarm imports it beside the stand-in)

    monkeypatch.delenv("GPUWM_RK_STAGE_FUSED", raising=False)
    cfg = SimpleNamespace(use_theta_m=1, mp_physics=18, nz=64, ny=258, nx=264, v_sca_adv_order=orders[0], v_mom_adv_order=orders[1])
    ahead = _asked(monkeypatch, cfg, "120")

    class Taken(Exception):
        pass

    step, load = [], stage.load

    def second(shape, wide, first, orders=(3, 3)):
        load(shape, wide, first, orders)
        if not first:
            raise Taken

    class Module:
        def get_function(self, name):
            return name

    monkeypatch.setattr(kernels, "_load_module_preserving_subnormals",
                        lambda name, source, options: step.append((name, source, tuple(options))) or Module())
    monkeypatch.setattr(stage, "load", second)
    monkeypatch.setattr(stage, "_allowed", lambda: True)
    monkeypatch.setattr(stage, "_images", {})
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(cuda=SimpleNamespace(
        Device=lambda *a: SimpleNamespace(id=0, compute_capability="120"),
        get_current_stream=lambda: SimpleNamespace(ptr=0))))
    with pytest.raises(Taken):
        stage.prewarm((64, 258, 264), True, advection.vertical_orders(cfg))
    assert len(step) == 2 and sorted(step) == sorted(ahead)
    assert ("_v" in step[1][0]) is (orders != (3, 3)) and "_v" not in step[0][0]


def test_the_safe_stage_builds_nothing_ahead_for_order_5(monkeypatch):
    monkeypatch.setenv("GPUWM_RK_STAGE_FUSED", "safe")
    cfg = SimpleNamespace(use_theta_m=1, mp_physics=18, nz=64, ny=258, nx=264, v_sca_adv_order=5, v_mom_adv_order=5)
    assert not list(warm._size_loaders(cfg, "120"))
    cfg.v_sca_adv_order = cfg.v_mom_adv_order = 3
    assert len(list(warm._size_loaders(cfg, "120"))) == 2


def test_no_size_kernel_is_built_for_a_step_that_takes_none(monkeypatch):
    cfg = SimpleNamespace(use_theta_m=0, mp_physics=18, nz=64, ny=258, nx=264)
    assert not list(warm._size_loaders(cfg, "120")) and not list(warm._size_loaders(cfg, "89"))
    cfg.use_theta_m, cfg.mp_physics = 1, 0
    assert not list(warm._size_loaders(cfg, "120"))
    cfg.mp_physics = 18
    monkeypatch.setenv("GPUWM_RK_STAGE_FUSED", "0")
    assert not list(warm._size_loaders(cfg, "120"))
    monkeypatch.delenv("GPUWM_RK_STAGE_FUSED")
    cfg.ny = 6
    assert not list(warm._size_loaders(cfg, "120"))


def test_compile_in_input_pool_only_once_after_gate(monkeypatch, compiler):
    from gpuwm import child_inputs, local_gpu
    from gpuwm.core import build_spill, device_cache
    from gpuwm.ingest import preparation_workers

    compile_module, events, _ = compiler
    cfg = SimpleNamespace(sf_surface_physics=3, km_opt=2, bl_pbl_physics=0)
    from gpuwm import numerics
    monkeypatch.setattr(numerics, "_mode", "fast")
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.delenv("GPUWM_NUMERICS", raising=False)
    monkeypatch.delenv("GPUWM_WRF_EXACT", raising=False)
    monkeypatch.setenv("GPUWM_KERNEL_PLAN_MEMORY_MIB", "2048")
    monkeypatch.setattr(local_gpu, "no_local_gpu", lambda: False)
    monkeypatch.setattr(preparation_workers, "cpu_budget", lambda: {"available_cpus": 2})
    monkeypatch.setitem(sys.modules, "gpuwm.downscale_pricing",
                        SimpleNamespace(analysis_host_bytes=lambda cfg: 1 << 30))
    monkeypatch.setattr(build_spill, "available_host_bytes", lambda: 6 << 30)
    monkeypatch.setattr(device_cache, "_install_prebuilt_images", lambda: events.append("images"))
    monkeypatch.setattr(warm, "_loaders", lambda cfg, arch: [((compile_module, ("test",)),)])
    monkeypatch.delenv("CUPY_CACHE_IN_MEMORY", raising=False)       # the probe of another test sets it for its process
    outer = aot._child_compile.get()
    with warm.compile_scope(True):
        with child_inputs.input_reads():
            warm.prepare_child(cfg, "cpu")
            assert not events
            warm.prepare_child(cfg, "cuda")
            warm.prepare_child(cfg, "cuda")
            until = time.monotonic() + 5    # leaving the block cancels a job that has not begun
            while "compiled" not in events and time.monotonic() < until:
                time.sleep(0.01)
        assert events == ["images", "compiled"]
        assert compile_module("test") == (b"image", None)
        assert events == ["images", "compiled", "count", "jit"]
    assert aot._child_compile.get() is outer


def test_lookahead_does_not_outlive_another_call(compiler):
    compile_module, events, _ = compiler
    warm._prepare(3, ((compile_module, ("test",)),))
    with warm.compile_scope(True):
        compile_module("test")
    assert events == ["compiled", "compiled", "jit"]


def test_first_compile_failure_releases_waiting_loader(compiler):
    entered, finish = threading.Event(), threading.Event()

    def refused():
        entered.set()
        finish.wait(timeout=5)
        raise ValueError("speculative failure")

    def foreground():
        raise OSError("ordinary loader failure")

    with ThreadPoolExecutor(2) as pool:
        work = pool.submit(copy_context().run, warm._prepare, 3, ((_request, (refused,)),))
        assert entered.wait(timeout=5)
        waiter = pool.submit(copy_context().run, _request, foreground)
        finish.set()
        with pytest.raises(OSError, match="ordinary loader failure"):
            waiter.result(timeout=5)
        work.result(timeout=5)
    assert not aot._child_compile.get().pending


def test_foreground_loader_owns_its_name_mapping(compiler):
    names = {"item": "lowered"}
    warm._prepare(3, ((_request, (lambda: (b"image", names),)),))
    image, received = _request(lambda: pytest.fail("unexpected duplicate compile"))
    assert image == b"image" and received == names
    received.clear()
    assert names == {"item": "lowered"}

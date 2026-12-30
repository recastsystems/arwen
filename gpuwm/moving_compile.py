"""Prepare missing LES images beside the first admitted segment's file reads.

Use the ordinary loaders up to the raw NVRTC request. Only the solver
may publish a cache file, load a new compiled image or add a manifest
row. The child's input pool owns worker lifetime, including on a stop.
"""

from concurrent.futures import Future
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from itertools import chain
import os
from threading import Lock


_enabled = ContextVar("moving_compile", default=False)


@contextmanager
def compile_scope(enabled):
    from gpuwm.kernel_aot import _child_compile

    active = _enabled.set(enabled)
    token = _child_compile.set(None)
    try:
        yield
    finally:
        _child_compile.reset(token)
        _enabled.reset(active)


class _Requests:
    """Share only final, fully specified raw cubin requests within one run."""

    def __init__(self, budget):
        self.available = budget
        self.lock = Lock()
        self.started = set()
        self.pending = {}

    def packed(self):
        # Do not inflate a shipped image just to discard it. The real call
        # still checks the image digest and compiles on any refusal.
        from gpuwm.kernel_plan import refuse_while_capturing
        refuse_while_capturing()

    def request(self, compile_now, key, source, target, options, metadata):
        from gpuwm import kernel_plan

        # key includes the SHA-256 of the exact final source. This bridge
        # has already ruled out Jitify, program logs, memory-only and PTX.
        request = (key, target, tuple(options), metadata["filename"],
                   tuple(metadata["name_expressions"] or ()))
        if kernel_plan._capturing():
            from gpuwm.compile_memory import compile_mib

            size = compile_mib(dict(source=source, filename=metadata["filename"]))
            with self.lock:
                if request in self.started or size > self.available:
                    raise kernel_plan._Captured()
                self.available -= size
                future = self.pending[request] = Future()
                self.started.add(request)
            result = None
            try:
                result = compile_now()
            finally:
                # A preparation failure belongs to the normal loader at its
                # normal point in the forecast. Do not retain its traceback.
                future.set_result(result)
                with self.lock:
                    self.available += size
            raise kernel_plan._Captured()
        with self.lock:
            # The forecast may have arrived before a queued worker.
            self.started.add(request)
            future = self.pending.get(request)
        if future is not None:
            result = future.result()
            with self.lock:
                self.pending.pop(request, None)
            if result is not None:
                from gpuwm.kernel_aot import count_compile
                count_compile()
                blob, mapping = result
                return blob, (dict(mapping) if isinstance(mapping, dict) else mapping)
        return compile_now()


def _prepare(device, jobs):
    import cupy as cp
    from gpuwm import child_inputs, kernel_plan

    # The same capture guard used by kernel_plan.ahead prevents an
    # ordinary CuPy disk hit from being recorded as a forecast load.
    previous = kernel_plan._capturing()
    try:
        with cp.cuda.Device(device):
            kernel_plan._capture.on = True
            reads = child_inputs._reads.get()
            for loader, arguments in jobs:
                if reads is not None and reads[1].is_set():
                    break
                try:
                    loader(*arguments)
                except (kernel_plan._Captured, Exception):
                    pass
    finally:
        kernel_plan._capture.on = previous


def _loaders(cfg, arch):
    from gpuwm.config import soil_layer_count
    from gpuwm.core import nssl2_fast, ruc_tier

    if not getattr(cfg, "ruc_snow_closure", False):
        yield ((ruc_tier.ruc_fused_kernel,
                ("ruc_driver_prologue", soil_layer_count(cfg), cfg.ruc_soilprop, cfg.ruc_snow)),)
    if (cfg.mp_physics == 18 and nssl2_fast.enabled()
            and cfg.nssl_alphah == 0 and cfg.nssl_alphahl == 1
            and cfg.nssl_icdx == cfg.nssl_icdxhl == 6):
        # Take the uncached factory: the real caller must not wait on
        # the device-cache lock of a different kernel being prepared.
        from gpuwm.core import kernels
        from gpuwm.core.nssl2_contract import resolve_nssl2_mode_for_config

        loader = nssl2_fast.kernel.__wrapped__
        jobs = [(loader, ("nssl2_fused_gs", "nssl2_fused_gs"))]
        if arch == "120":
            jobs.append((kernels.load_module_int_defines.__wrapped__,
                         ("nssl2_prepare", (("NSSL2_INLINE_EXNER", 1),))))
        deep = nssl2_fast.first_fall(cfg.nz, arch)
        if cfg.nz <= 64 or deep:
            jobs.append((loader, ("nssl2_driver_support", "nssl2_sediment_all_parallel_64", *((deep,) if deep else ()))))
        # The first call initializes the registry. Its later fast paths
        # use different source, even where the exported names coincide.
        if arch == "120" and not cfg.cu_physics:
            predicted = resolve_nssl2_mode_for_config(cfg).predicted_ccn
            if predicted or (49 <= cfg.nz <= 128 and cfg.nssl_cccn == 0.5e9
                             and nssl2_fast.diagnostic_ccn_enabled()):
                jobs.extend(((loader, ("nssl2_prepare_ice", "nssl2_prepare_theta")),
                             (loader, ("nssl2_gs_supersaturation", "nssl2_fused_gs"))))
                height = nssl2_fast.direct_fall(cfg.nz)
                if height is not None and cfg.nssl_cccn == 0.5e9:
                    unit = "nssl2_registry_fall" if predicted else "nssl2_registry_fall_diagnostic_ccn"
                    jobs.append((loader, (unit, "nssl2_sediment_all_parallel_64", height)))
        yield tuple(jobs)


def _size_loaders(cfg, arch):
    """The step's kernels whose text names this nest's size: the shipped packs hold them for the usual sizes only.

    Each is a job of its own, so they are built side by side."""
    if not (getattr(cfg, "use_theta_m", 0) and cfg.mp_physics):
        return
    shape = cfg.nz, cfg.ny, cfg.nx
    if arch == "120":
        from gpuwm.core import advection, rk_stage_fused as stage

        mode, orders = stage.stage_mode(), advection.vertical_orders(cfg)
        if mode in ("safe", "wide") and stage.holds_orders(mode == "wide", orders) and min(cfg.ny, cfg.nx) >= 7:
            for first in (False, True):     # stage b is the long one
                yield ((stage.load, (shape, mode == "wide", first, orders)),)
        return
    from gpuwm.core import arwen_plus_rk3_slow, rk_increments

    # The uncached factories; the device only names the cache slot.
    yield ((rk_increments._mapped_kernel.__wrapped__, (0, shape, True)),)
    yield ((arwen_plus_rk3_slow._moist_unit.__wrapped__, (0, shape, False, True, True)),)


def _wanted():
    """Whether this process may prepare kernels: the switches that do not hang on the nest."""
    from gpuwm import kernel_plan
    from gpuwm.core import regional_speed
    from gpuwm.hip_backend import active as hip
    from gpuwm.ingest.preparation_workers import cpu_budget
    from gpuwm.local_gpu import no_local_gpu

    return not (not regional_speed.fast_defaults_active() or regional_speed._adjoint_attached()
                or os.environ.get("GPUWM_KERNEL_PREWARM", "").lower() in ("0", "false", "off", "no")
                or os.environ.get("GPUWM_AOT", "").lower() in ("0", "false", "off", "no")
                or os.environ.get("CUPY_CACHE_IN_MEMORY", "0") != "0"
                or not kernel_plan.enabled() or kernel_plan._state["installed"]
                or no_local_gpu() or hip() or cpu_budget()["available_cpus"] < 2)


def read_packs_ahead():
    """Read the shipped kernels beside the first cut and the first ground of a chain."""
    if not _enabled.get():
        return
    try:
        if _wanted():
            from gpuwm.kernel_aot import read_ahead
            read_ahead()
    except Exception:
        return      # the first build reads them itself


def prepare_child(cfg, backend):
    """Submit only on the first admitted CUDA build of a moving LES."""
    if not _enabled.get() or backend != "cuda":
        return
    try:
        from gpuwm import compile_memory
        from gpuwm.child_inputs import read_beside
        from gpuwm.kernel_aot import _child_compile

        if (_child_compile.get() is not None or cfg.sf_surface_physics != 3
                or cfg.bl_pbl_physics or cfg.km_opt != 2 or not _wanted()):
            return
        from gpuwm.core.build_spill import available_host_bytes
        from gpuwm.downscale_pricing import analysis_host_bytes

        # Do not spend the next cut's allowance on compiling this one.
        analysis = analysis_host_bytes(cfg)
        free = (available_host_bytes() - analysis - max(analysis, 1 << 30)) // compile_memory.MIB
        budget = compile_memory.budget_mib(available=max(0, free))
        if budget is None or budget < compile_memory.WORKER_MIB:
            return
        import cupy as cp
        from cupy.cuda import compiler
        from gpuwm.core.device_cache import _install_prebuilt_images

        if cp.cuda.runtime.getDeviceCount() != 1:
            return
        device = cp.cuda.Device()
        if compiler._get_arch_for_options_for_nvrtc(device.compute_capability)[1] != "cubin":
            return
        _install_prebuilt_images()
        bridge = compiler._compile_using_nvrtc_no_warning
        if not getattr(bridge, "_gpuwm_aot_raw_bridge", False):
            return
        _child_compile.set(_Requests(budget))
        for jobs in chain(_loaders(cfg, device.compute_capability), _size_loaders(cfg, device.compute_capability)):
            read_beside(copy_context().run, _prepare, int(device.id), jobs)
    except Exception:
        # None of these probes is mandatory to run the forecast.
        return

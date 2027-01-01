"""Host-only forecast compilation concurrent with sealed input verification.

No tile or device decision is made here. A prediction is a list of possible
final compiler inputs. The ordinary kernel-plan funnel is the only consumer,
after checking target, compiler, full source, flags, program and aliases.
"""
from __future__ import annotations

from contextvars import copy_context
import os
import threading
import time


def worker_count():
    from gpuwm import kernel_plan as plan
    from gpuwm.ingest.preparation_workers import cpu_budget

    available = cpu_budget()["available_cpus"]
    budget = plan.compile_memory.budget_mib()
    memory = (budget or 0) // plan.compile_memory.WORKER_MIB
    if not memory or available <= 2:
        return 0
    return min(8, available - 2, memory, plan._workers())


def _requested():
    if os.environ.get("GPUWM_TILE_PRECOMPILE", "1") != "1":
        return False
    from gpuwm import hip_backend, kernel_plan
    from gpuwm.core import regional_speed
    from gpuwm.ensemble.runtime_context import current_session
    from gpuwm.local_gpu import no_local_gpu

    return (current_session() is None and kernel_plan.enabled() and not kernel_plan._state["installed"]
            and not hip_backend.active() and not no_local_gpu()
            and regional_speed.fast_defaults_active()
            and not regional_speed.strict_requested()
            and not regional_speed.wrf_exact_requested()
            and not regional_speed._adjoint_attached()
            and not os.environ.get("GPUWM_AOT_RECORD")
            and os.environ.get("GPUWM_KERNEL_PREWARM", "").strip().lower()
            not in ("0", "no", "off", "false"))


def _elementwise(kernel, arguments, refs=()):
    # CuPy's contiguous, 32-bit indexed elementwise skeleton. The operation
    # itself comes from the engine's actual kernel. A change of CuPy's
    # spelling simply generates a different final request at first use.
    from gpuwm.early_physics import final_request

    header = "".join("#include <cupy/" + f + ">\n" for f in (
        "complex.cuh", "carray.cuh", "atomics.cuh", "math_constants.h"))
    params = ", ".join([*arguments, "CIndexer<1, 1> _ind"])
    source = (header + '\n    \n    \n    extern "C" __global__ void ' + kernel.name +
              "(" + params + ") {\n      ;\n      #pragma unroll 1\n"
              "      CUPY_FOR(i, _ind.size()) {\n        _ind.set(i);\n        " +
              "".join(ref + "\n" for ref in refs) + kernel.operation + ";\n      }\n      ;\n    }\n    ")
    return final_request(kernel.name, source, ("--std=c++17",), None, "cupy")


def _initial_requests(cfg):
    from gpuwm.core import physics, theta_m_physics

    def arg(name, rank, const=True):
        return ("const " if const else "") + f"CArray<float, {rank}, 1, 1, 0> {name}"

    from gpuwm.core import moist
    species = moist.SPECIES + (moist.NSSL_MASS_SPECIES if cfg.mp_physics == 18
                               else moist.ICE_MASS_SPECIES)
    kernel = physics._moist_prep_kernel.__wrapped__(species, True)
    yield _elementwise(kernel, [
        *(arg(k, 3) for k in ("thb", "thp", "p", "alt")), arg("mu", 2),
        *(arg(k, 1) for k in ("c1h", "c2h", "dnw")), *(arg(k, 3) for k in species),
        "const float p0", "const float rcp", "const float rvovrd", "const float top",
        "const int plane", "const int nz",
        *(arg(k, 3, False) for k in ("theta", "exner", "temperature", "rho", "qtot", "pint", "pres"))])
    if cfg.use_theta_m:
        inputs = ("after", "saved", "qbefore", "qafter", "base")
        outputs = ("perturbation", "heating")
        yield _elementwise(theta_m_physics._kernel.__wrapped__("finish"), [
            *(arg("_raw_" + k, 1) for k in inputs),
            "const float ratio", "const float limit", "const float dt", "const int disabled",
            *(arg("_raw_" + k, 1, False) for k in outputs)], [
            ("const " if k in inputs else "") + f"float &{k} = _raw_{k}[_ind.get()];"
            for k in (*inputs, *outputs)])


def _hail_requests(cfg):
    from gpuwm.core import arwen_plus, hail_fast, kernels
    from gpuwm.early_physics import final_request

    if cfg.hailcast_opt == 0 or not hail_fast.active():
        return
    from gpuwm.core.wrf_later import source, unit
    held = unit("hail", cfg.hailcast_version)
    text = kernels.module_source("hail")
    opts = tuple(kernels.module_options("hail"))
    if arwen_plus.on("ARWEN_PLUS_RADIATION"):
        from gpuwm.core.arwen_plus_acoustic import hail_f32_source
        stones, options = hail_f32_source(held), ("-std=c++17",)
    else:
        stones, options = source(held), opts
    yield final_request("hail", stones, options, None, "cupy")
    yield final_request("hail_stones", hail_fast.one_stone_source(stones), options, None, "cupy")
    yield final_request("hail_psd", hail_fast._psd_source(text), opts, None, "cupy")


def candidates(experiment, shape):
    from gpuwm import early_physics, early_dynamics, kernel_plan as plan

    cfg = experiment.root.run
    if cfg.mp_physics not in (8, 18) or shape[0] != cfg.nz:
        return
    known = set()
    for build, args in ((_initial_requests, (cfg,)),
                        (early_physics.requests, (experiment, cfg, shape)),
                        (early_dynamics.requests, (experiment, cfg, shape)),
                        (_hail_requests, (cfg,))):
        try:
            for label, source, options, filename, _ in build(*args):
                # Replay walks and PSD diagnostics start on later steps.
                # Leave them to the ordinary warm/recorded plan.
                if label in ("mynn_pitched", "hail_psd") or "_replay_" in label:
                    continue
                arguments = dict(source=source, options=list(options), filename=filename,
                                 name_expressions=None, cache_in_memory=False,
                                 arch="device", method=None)
                key = plan._key(arguments)
                if key not in known:
                    known.add(key)
                    yield label, key, arguments
        except Exception:
            # Unsupported source or compiler interface. Normal first use
            # remains responsible for errors and fallback compilation.
            continue


def _packs(identity):
    from gpuwm import kernel_images, kernel_pack, kernel_aot
    measured = kernel_pack.serving(identity)
    result = [kernel_aot.Pack(identity=measured)]
    if not os.environ.get("GPUWM_AOT_PACK"):
        path = kernel_images.on_this_machine(measured)
        if path:
            result.append(kernel_aot.Pack(path, identity=measured))
    return result


def _suite_texts(identity):
    """The texts a named suite's own file holds: the run fetches that file when it asks for one, so none is built here."""
    from gpuwm import kernel_images, kernel_pack
    return kernel_images.suite_sources(kernel_pack.serving(identity))


def _in_a_suite_file(arguments, texts):
    from gpuwm import kernel_aot, kernel_images
    return bool(texts) and kernel_aot.source_hash(arguments["source"])[:kernel_images.SOURCE_DIGITS] in texts


def _covered(arguments, arch, packs):
    from gpuwm import kernel_aot
    source = arguments["source"]
    for pack in packs:
        row, _ = pack.select("nvrtc.raw." + kernel_aot.source_hash(source), source,
                             arguments["options"], "sm_" + arch,
                             metadata=kernel_aot.raw_metadata(arguments))
        if row is not None:
            return True
    return False


class Preview:
    """Jobs in the engine's memory-gated compiler pool, initially private."""

    suite_texts = {}

    def __init__(self):
        self.lock = threading.Lock()
        self.closed = False
        self.pool = None
        self.jobs = {}
        self.bound = None
        self.seen = set()
        self.origin = time.monotonic()
        self.stats = dict(submitted=0, cached=0, errors=0)
        self.initialized = threading.Event()
        self.deferred = False
        self.coverage = None

    def prepare(self, exp, source, machine):
        try:
            from gpuwm import early_hint, kernel_plan, kernel_warm_pack
            hint = early_hint.forecast_hint(exp, source, machine=machine)
            width = worker_count()
            if not hint or not width:
                return
            arch, shape = hint
            identity = kernel_plan._process_compiler_identity(arch)
            if identity is None:
                return
            with self.lock:
                if self.closed:
                    return
                self.arch, self.shape, self.identity = arch, shape, identity
                self.workers = width
                self.stats.update(shape=list(shape), workers=width)
                self.pool = kernel_plan.compiler_pool(width)
            try:
                self.images = kernel_warm_pack.WarmImages(
                    kernel_warm_pack.cache_root(), identity, "", arch)
                self.packs = _packs(identity)
                self.suite_texts = _suite_texts(identity)
            except Exception:
                self.images, self.packs = None, ()
                self.stats["errors"] += 1
            self.initialized.set()
            self.schedule(exp, shape)
        except Exception:
            self.stats["errors"] += 1
        finally:
            self.initialized.set()

    def schedule(self, exp, shape):
        from gpuwm import kernel_compile_worker, kernel_plan as plan
        self.initialized.wait()
        for label, key, args in candidates(exp, shape):
            # rk_stage_fused.prewarm only admits SM120. Its A/B units and
            # C auxiliary cannot run elsewhere. Keep the shared LBC requests.
            if self.arch != "120" and label.startswith("rk_stage_"):
                continue
            with self.lock:
                if self.closed:
                    return
                if key in self.seen:
                    continue
                self.seen.add(key)
            try:
                # Scheduling hint only. The foreground loader still checks
                # source, options, headers and the image digest on use.
                covered = (plan._aot_cached(args, self.arch, self.coverage)
                           if self.coverage is not None else _covered(args, self.arch, self.packs))
                if (covered or _in_a_suite_file(args, self.suite_texts)
                        or (self.images is not None and self.images.get(args) is not None)):
                    self.stats["cached"] += 1
                    continue
                budget = plan.compile_memory.budget_mib()
                if budget is None or plan.compile_memory.compile_mib(args) > budget:
                    self.stats["memory_skips"] = self.stats.get("memory_skips", 0) + 1
                    continue
                with self.lock:
                    if self.closed:
                        return
                    # Publish before a static or runtime request can submit
                    # the same job. completed() also needs the plan lock.
                    with plan._lock:
                        if self.bound is not None and key in plan._flight:
                            continue
                        job = self.pool.submit(
                            kernel_compile_worker.compile_request, args, self.arch, self.identity,
                            trace=os.environ.get("GPUWM_KERNEL_PLAN_TRACE") == "1")
                        self.jobs[key] = job
                        self.stats["submitted"] += 1
                        self.stats.setdefault("first_submit_s", round(time.monotonic()-self.origin, 6))
                        future = None if self.bound is None else self._publish(plan, key, job)
                    if future is not None:
                        job.add_done_callback(future.completed)
                    if self.stats["submitted"] == 1:
                        from gpuwm.kernel_images import announce_compile
                        announce_compile([shape[0]])
            except Exception:
                self.stats["errors"] += 1

    def _publish(self, plan, key, job):
        future = plan._ProcessCompileFuture(job, self.bound, request_sha256=key,
                                            arch=self.arch, key=key)
        plan._flight[key] = future
        return future

    def adopt(self, arch, identity, record):
        with self.lock:
            if (self.pool is None or self.closed or self.arch != arch
                    or self.identity != identity or identity is None):
                return None
            self.bound = record
            record["early_compile"] = self.stats
            from gpuwm import kernel_plan as plan
            self.stats["adopt_s"] = round(time.monotonic()-self.origin, 6)
            for key, job in self.jobs.items():
                with plan._lock:
                    if key in plan._flight:
                        job.cancel()
                        continue
                    future = self._publish(plan, key, job)
                job.add_done_callback(future.completed)
            return self.pool

    def enqueue_admitted(self, exp, shape):
        """Use the admitted window and the existing plan after the store is ready."""
        from gpuwm import kernel_plan as plan
        state = plan._state
        record = state.get("replay")
        if (record is None or state.get("compiler_pool") is None or
                not state.get("worker_identity") or state.get("closer") is not None
                or not worker_count()):
            return
        self.bound = record
        self.arch = record["device_arch"]
        self.identity = state["worker_identity"]
        self.pool = state["compiler_pool"]
        self.images = state.get("warm_images")
        self.coverage = state.get("aot_coverage") or set()
        self.stats.update(admitted_shape=list(shape), workers=record["workers"],
                          deferred=True)
        record["early_compile"] = self.stats
        self.initialized.set()
        plan.submit(copy_context().run, self.schedule, exp, shape)

    def close(self):
        with self.lock:
            self.closed = True
            if self.pool is not None and self.bound is None:
                self.pool.shutdown(wait=False, cancel_futures=True)


_local = threading.local()


def begin(exp, source, *, tiles=None, machine=None, wait_for_store=False):
    """Called only by the local forecast command, never a preflight-only reader."""
    if os.environ.get("GPUWM_TILE_PRECOMPILE", "1") != "1":
        return
    try:
        if (len(exp.domains) != 1 or exp.root.run.mp_physics not in (8, 18) or
                getattr(_local, "preview", None) is not None or not _requested()):
            return
        if tiles is not None:
            from dataclasses import replace
            from gpuwm.core import streaming
            declared = getattr(exp, "tiles", None)
            if declared is not None:
                tiles = streaming.with_vram_budget(tiles, declared.vram_budget_bytes)
            exp = replace(exp, tiles=tiles)
        from gpuwm.core import streaming
        options = streaming.options_for_domain(exp.root, exp.tiles)
        if not options.enabled or exp.root.run.dfi_opt or getattr(getattr(exp, "devices", None), "enabled", False):
            return
        preview = Preview()
        _local.preview = preview
        if wait_for_store:
            # The host store needs the ordinary startup plan. A speculative
            # pool would displace static compiles needed by slab zero and
            # recheck the shipped images under the loader's shared lock.
            preview.deferred = True
            return
        threading.Thread(target=copy_context().run, args=(preview.prepare, exp, source, machine),
                         name="window-compile", daemon=True).start()
    except Exception:
        discard()


def discard():
    obj = getattr(_local, "preview", None)
    if obj is not None:
        _local.preview = None
        try:
            obj.close()
        except Exception:
            # An optional cleanup must not hide a validation failure.
            pass


def claim(arch, identity, record):
    obj = getattr(_local, "preview", None)
    if obj is not None:
        if obj.deferred:
            return None  # Keep the normal plan width until admission.
        pool = obj.adopt(arch, identity, record)
        if pool is None:
            discard()
        return pool
    return None


def refine(exp, decision):
    obj = getattr(_local, "preview", None)
    if obj is None:
        return
    if obj.bound is None and not obj.deferred:
        discard()
        return
    try:
        if decision is not None and decision.stream:
            from gpuwm.core import streaming
            spec = streaming.tile_specs(exp.root.run, decision)[0]
            shape = (int(exp.root.run.nz), int(spec.cny), int(spec.cnx))
            if obj.deferred:
                if obj.bound is None:
                    obj.enqueue_admitted(exp, shape)
                return
            width = (getattr(decision, "detail", None) or {}).get("mynn_columns")
            if obj.shape != shape or width:
                obj.stats["admitted_shape"] = list(shape)
                from gpuwm.core.mynn_pbl_scratch import mynn_pricing_rank_chunk
                with mynn_pricing_rank_chunk(width):
                    threading.Thread(target=copy_context().run, args=(obj.schedule, exp, shape),
                                     name="admitted-window-compile", daemon=True).start()
    except Exception:
        obj.stats["errors"] += 1

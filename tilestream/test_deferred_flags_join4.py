"""Fault-injection proof for deferred health flags on full-duplex host sweeps.

Verifies the contract on top of join-4 (90cc0e7f7):
  1. Flags of step N are validated strictly before step N+1 queues its first
     scatter to the home store (while step N+1 tile 0 computes on the GPU).
  2. Flags of step N are always validated before any history file, checkpoint,
     product/strip capture, store read, restartable progress report, user stop
     signal, close, or end of run.
  3. Across every tile (first, middle, last), every stream (0, 1), and every
     step kind (ordinary, radiation, before history, before checkpoint, on
     checkpoint, last step, progress boundary, signal stop), a deferred run
     fails with the EXACT same exception type, error text, and step number as
     immediate wait, writes zero files/checkpoints of or after the bad step,
     and restarts from the last good checkpoint to a bit-identical forecast.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest


def _enable_fast_checks(monkeypatch):
    from gpuwm import numerics
    from gpuwm.core import arwen_plus, regional_speed

    monkeypatch.setattr(numerics, "_mode", None)
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setenv("GPUWM_WRF_EXACT", "0")
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setattr(regional_speed, "wrf_exact_requested", lambda: False)
    monkeypatch.setattr(regional_speed, "fast_defaults_active", lambda: True)
    monkeypatch.setattr(regional_speed, "fast_libm_enabled", lambda: True)
    monkeypatch.setattr(arwen_plus, "on", lambda _p: False)


def _make_host_run(monkeypatch, *, fail_step=None, fail_tile=None,
                   fail_kind="fp", fail_code=8, radiation_step=None,
                   delay_cycles=3_000_000, initial_field=None,
                   initial_elapsed=0.0):
    import cupy as cp
    from gpuwm.core import health_ledger
    from tilestream import driver, gather, harness

    _enable_fast_checks(monkeypatch)

    delay_status = cp.RawKernel(r"""
    extern "C" __global__ void delayed_flag(unsigned *out, unsigned code,
                                            unsigned long long cycles) {
        unsigned long long start = clock64();
        while (clock64() - start < cycles) {}
        *out = code;
    }""", "delayed_flag")

    from dataclasses import replace
    cfg = replace(
        harness.make_config(144, 80, 49),
        dt=1.2, bl_pbl_physics=5, sf_surface_physics=3)
    shape = (cfg.nz, cfg.ny, cfg.nx)
    field = gather.pinned_empty(shape, np.float32)
    if initial_field is not None:
        field[...] = initial_field
    else:
        rng = np.random.default_rng(20110524)
        field[...] = rng.standard_normal(shape, dtype=np.float32)

    def take(obj, names=None):
        return obj if isinstance(obj, dict) else {"thp": obj.thp}

    def factory(c):
        return SimpleNamespace(
            thp=cp.empty((c.nz, c.ny, c.nx), cp.float32),
            elapsed_seconds=float(initial_elapsed),
            physics=None,
        )

    step_calls = {"count": 0}
    tile_index_in_sweep = {"idx": 0}
    ntiles = 6  # 144/48 * 80/40 = 3 * 2 = 6 tiles across 2 streams

    def step_fn(tile, config, **kwargs):
        cur_tile = tile_index_in_sweep["idx"] % ntiles
        if cur_tile == 0:
            step_calls["count"] += 1
        cur_step = step_calls["count"]
        tile_index_in_sweep["idx"] += 1

        # Deterministic physics-like stencil update + dt advance.
        tile.thp[...] = cp.roll(tile.thp, (1, -1), axis=(1, 2)) + np.float32(0.25)
        tile.elapsed_seconds = float(tile.elapsed_seconds) + float(config.dt)

        is_rad = (radiation_step is not None and cur_step == radiation_step)
        site = "rrtmgp-input" if (is_rad and fail_kind == "value") else "nssl-surface"
        code = (fail_code if (fail_step is not None and cur_step == fail_step
                              and cur_tile == fail_tile) else 0)

        def describe(bits, _site=site, _kind=fail_kind):
            if _kind == "value":
                raise ValueError(f"{_site} non-finite plausibility flag {bits:#x}")
            raise FloatingPointError(f"{_site} non-finite output flag {bits:#x}")

        word = cp.empty(1, dtype=cp.uint32)
        delay_status((1,), (1,), (word, np.uint32(code), np.uint64(delay_cycles)))
        health_ledger.read_status(word, site=site, describe=describe)

    from gpuwm.core import dycore
    monkeypatch.setattr(dycore, "step", step_fn)
    scalars = {"elapsed_seconds": float(initial_elapsed)}
    run = driver.TiledRun(
        {"thp": field}, cfg, 48, 40, halo=16, nbuffers=2,
        tile_state_factory=factory, inventory_fn=take,
        scalars=scalars, nz=49, host_duplex=True,
    )
    assert run.deferred_seam
    assert run._duplex_on
    return run, field, scalars, cfg


def test_deferred_flags_actually_defer_and_drain_at_every_boundary(monkeypatch):
    """Non-vacuous check: ordinary sweeps defer flags; every boundary drains."""
    monkeypatch.setenv("GPUWM_DEFER_SWEEP_CHECKS", "1")
    run, field, scalars, _cfg = _make_host_run(monkeypatch)
    try:
        run.sweep(1)
        assert run.has_pending_checks is True
        run.sync_compute()
        assert run.has_pending_checks is False

        run.sweep(1)
        assert run.has_pending_checks is True
        _ = run.field_ready_view("thp")
        assert run.has_pending_checks is False

        run.sweep(1)
        assert run.has_pending_checks is True
        run.drain()
        assert run.has_pending_checks is False

        # Output-due (refl_10cm_due=True) drains immediately inside sweep.
        run.sweep(1, step_kwargs={"refl_10cm_due": True})
        assert run.has_pending_checks is False
    finally:
        run.close()

    # Immediate toggle forces immediate validation on ordinary sweeps.
    monkeypatch.setenv("GPUWM_DEFER_SWEEP_CHECKS", "0")
    run_imm, _f2, _s2, _c2 = _make_host_run(monkeypatch)
    try:
        run_imm.sweep(1)
        assert run_imm.has_pending_checks is False
    finally:
        run_imm.close()


@pytest.mark.parametrize("fail_tile", [0, 1, 2, 3, 4, 5])
def test_injected_refusal_every_tile_and_stream_matches_immediate(monkeypatch, fail_tile):
    """Refusal in first/middle/last tile on stream 0 or 1 matches immediate wait
    and never allows step N+1 to scatter a single byte to the home store."""
    from gpuwm.core import health_ledger
    from tilestream import overlap as _overlap

    orig_issue = _overlap.issue_parts
    results = {}
    for mode, env_val in (("immediate", "0"), ("deferred", "1")):
        monkeypatch.setenv("GPUWM_DEFER_SWEEP_CHECKS", env_val)
        scatters_per_step = []
        current_step = {"n": 0}

        def spy_issue(parts, src, dst, stream, *, wait=None, signal=None, **more):
            if signal is not None:  # scatter call
                scatters_per_step.append(current_step["n"])
            return orig_issue(parts, src, dst, stream, wait=wait, signal=signal, **more)

        monkeypatch.setattr(_overlap, "issue_parts", spy_issue)
        run, _field, scalars, _cfg = _make_host_run(
            monkeypatch, fail_step=3, fail_tile=fail_tile, fail_code=4 + fail_tile)
        caught = None
        try:
            for s in range(1, 6):
                current_step["n"] = s
                run.sweep(1)
            run.drain()
        except health_ledger.DeferredHealthError as exc:
            caught = exc
        finally:
            run.close()

        assert caught is not None, f"{mode} missed fault at tile {fail_tile}"
        # Step 4 must NEVER scatter a single tile to home store!
        assert 4 not in scatters_per_step, (
            f"{mode} scattered step 4 after step 3 faulted (tile {fail_tile})")
        results[mode] = (
            type(caught),
            str(caught),
            getattr(caught, "failed_step", None),
            run.last_failed_step,
            round(float(scalars["elapsed_seconds"]), 6),
        )

    assert results["deferred"] == results["immediate"], (
        f"tile {fail_tile} mismatch: {results}")
    assert results["deferred"][2] == 3
    assert results["deferred"][4] == pytest.approx(2 * 1.2)


def _drive_child_scenario(monkeypatch, tmp_path, *, defer: bool,
                          total_steps: int, fail_step: int, fail_tile: int,
                          fail_kind: str = "fp", radiation_step: int | None = None,
                          output_steps: int = 10, checkpoint_due: set[int] = frozenset({2, 6}),
                          health_steps: int = 5, with_strips: bool = False,
                          signal_after_step: int | None = None,
                          initial_field: np.ndarray | None = None):
    """Drive TiledRun through the exact offline_child_run boundary sequence."""
    from gpuwm.core import streaming

    monkeypatch.setenv("GPUWM_DEFER_SWEEP_CHECKS", "1" if defer else "0")
    run, field, scalars, cfg = _make_host_run(
        monkeypatch, fail_step=fail_step, fail_tile=fail_tile,
        fail_kind=fail_kind, radiation_step=radiation_step,
        initial_field=initial_field)

    # Minimal StreamedDomain-compatible wrapper exposing _run & steps
    class _Stepper:
        def __init__(self, r):
            self._run = r
            self.steps = 0
            self._pending_steps_prev = None

        def __call__(self, *, refl_10cm_due=False):
            prev_steps = self.steps
            try:
                self._run.sweep(1, step_kwargs={"refl_10cm_due": refl_10cm_due})
            except BaseException as err:
                if getattr(err, "_deferred_previous_step", False):
                    if self._pending_steps_prev is not None:
                        self.steps = self._pending_steps_prev
                    self._pending_steps_prev = None
                raise
            self._pending_steps_prev = (
                prev_steps if self._run.has_pending_checks else None)
            self.steps += 1

    stepper = _Stepper(run)
    clock = SimpleNamespace(ticks=0, step_count=0, dt=float(cfg.dt))
    step_seconds: list[float] = []
    history_written: dict[int, np.ndarray] = {}
    checkpoints_written: dict[int, np.ndarray] = {}
    strips_written: list[int] = []
    progress_reported: list[int] = []
    pending_rollback = None

    def rollback(err):
        nonlocal pending_rollback
        if pending_rollback is None:
            return
        fstep, prev_clock, prev_len = pending_rollback
        pending_rollback = None
        vars(clock).update(prev_clock)
        del step_seconds[prev_len:]
        err.step = fstep

    def drain_boundary():
        nonlocal pending_rollback
        if not streaming.has_pending_checks(stepper):
            return
        try:
            streaming.drain_pending_checks(stepper)
        except BaseException as err:
            if getattr(err, "_deferred_previous_step", False):
                rollback(err)
            raise
        pending_rollback = None

    caught = None
    current_step = 1
    try:
        try:
            for step_index in range(1, total_steps + 1):
                current_step = step_index
                prev_clock = dict(vars(clock))
                prev_len = len(step_seconds)
                output_due = (step_index % output_steps == 0) or (step_index == total_steps)
                stepper(refl_10cm_due=output_due)
                step_seconds.append(0.01)
                clock.ticks += 1
                clock.step_count += 1
                if streaming.has_pending_checks(stepper):
                    pending_rollback = (step_index, prev_clock, prev_len)
                else:
                    pending_rollback = None

                if signal_after_step == step_index:
                    raise KeyboardInterrupt("simulated SIGINT")

                if with_strips:
                    drain_boundary()
                    _ = run.store["thp"]
                    strips_written.append(step_index)

                if step_index % health_steps == 0 or step_index == total_steps:
                    drain_boundary()
                    run.sync_compute()
                    progress_reported.append(step_index)

                if output_due:
                    drain_boundary()
                    history_written[step_index] = run.store["thp"].copy()

                if step_index in checkpoint_due:
                    drain_boundary()
                    arr = run.store["thp"].copy()
                    np.save(tmp_path / f"ckpt_step{step_index}.npy", arr)
                    checkpoints_written[step_index] = arr

            drain_boundary()
        except BaseException as err:
            if isinstance(err, KeyboardInterrupt):
                drain_boundary()
                raise
            if getattr(err, "_deferred_previous_step", False):
                rollback(err)
            elif getattr(err, "step", None) is None:
                err.step = current_step
            raise
    except BaseException as err:
        caught = err
    finally:
        run.close()

    return {
        "error": caught,
        "error_type": type(caught),
        "error_text": str(caught),
        "step": getattr(caught, "step", None),
        "failed_step": getattr(caught, "failed_step", None),
        "clock_step_count": clock.step_count,
        "stepper_steps": stepper.steps,
        "scalars_elapsed": round(float(scalars["elapsed_seconds"]), 6),
        "step_seconds_len": len(step_seconds),
        "history_steps": sorted(history_written),
        "checkpoint_steps": sorted(checkpoints_written),
        "checkpoints": checkpoints_written,
        "strips_written": strips_written,
        "progress_reported": progress_reported,
    }


@pytest.mark.parametrize("name,kwargs", [
    ("ordinary_step_stream0", dict(
        total_steps=6, fail_step=3, fail_tile=2, output_steps=6,
        checkpoint_due={2, 6}, health_steps=5)),
    ("ordinary_step_stream1", dict(
        total_steps=6, fail_step=3, fail_tile=5, output_steps=6,
        checkpoint_due={2, 6}, health_steps=5)),
    ("radiation_step_value_error", dict(
        total_steps=6, fail_step=3, fail_tile=3, fail_kind="value",
        radiation_step=3, output_steps=6, checkpoint_due={2, 6}, health_steps=5)),
    ("bad_step_directly_before_history", dict(
        total_steps=6, fail_step=3, fail_tile=0, output_steps=4,
        checkpoint_due={2, 6}, health_steps=5)),
    ("bad_step_directly_before_checkpoint", dict(
        total_steps=6, fail_step=3, fail_tile=4, output_steps=6,
        checkpoint_due={2, 4, 6}, health_steps=5)),
    ("bad_step_on_checkpoint_step", dict(
        total_steps=6, fail_step=4, fail_tile=1, output_steps=6,
        checkpoint_due={2, 4, 6}, health_steps=5)),
    ("bad_step_on_last_step", dict(
        total_steps=6, fail_step=6, fail_tile=5, output_steps=6,
        checkpoint_due={2, 6}, health_steps=5)),
    ("bad_step_on_progress_boundary", dict(
        total_steps=6, fail_step=5, fail_tile=3, output_steps=6,
        checkpoint_due={2, 6}, health_steps=5)),
    ("bad_step_before_product_strip", dict(
        total_steps=6, fail_step=3, fail_tile=1, output_steps=6,
        checkpoint_due={2, 6}, health_steps=5, with_strips=True)),
    ("bad_step_followed_by_signal_stop", dict(
        total_steps=6, fail_step=3, fail_tile=4, output_steps=6,
        checkpoint_due={2, 6}, health_steps=5, signal_after_step=3)),
])
def test_injected_refusal_scenarios_and_checkpoint_restart_parity(
        monkeypatch, tmp_path, name, kwargs):
    """Every refusal scenario ends with exact same error type, error text, and
    step number as immediate wait, writes no bad files/checkpoints, and
    restarts from the last good checkpoint to a bit-identical forecast."""
    from gpuwm.core import health_ledger

    rng = np.random.default_rng(12345)
    init = rng.standard_normal((49, 80, 144), dtype=np.float32)

    (tmp_path / "def").mkdir(parents=True, exist_ok=True)
    (tmp_path / "imm").mkdir(parents=True, exist_ok=True)
    imm = _drive_child_scenario(
        monkeypatch, tmp_path / "imm", defer=False, initial_field=init, **kwargs)
    dfd = _drive_child_scenario(
        monkeypatch, tmp_path / "def", defer=True, initial_field=init, **kwargs)

    fail_step = kwargs["fail_step"]
    assert isinstance(dfd["error"], health_ledger.DeferredHealthError), (
        f"{name}: expected DeferredHealthError, got {dfd['error']!r}")
    if kwargs.get("fail_kind") == "value":
        assert isinstance(dfd["error"], ValueError)

    # Exact parity with immediate wait: error type, text, step number, clock!
    assert dfd["error_type"] is imm["error_type"]
    assert dfd["error_text"] == imm["error_text"]
    assert dfd["step"] == imm["step"] == fail_step
    assert dfd["failed_step"] == imm["failed_step"] == fail_step
    assert dfd["clock_step_count"] == imm["clock_step_count"] == fail_step - 1
    assert dfd["stepper_steps"] == imm["stepper_steps"] == fail_step - 1
    assert dfd["scalars_elapsed"] == imm["scalars_elapsed"]
    assert dfd["step_seconds_len"] == imm["step_seconds_len"] == fail_step - 1

    # No history file, checkpoint, strip, or progress report from >= fail_step!
    assert all(s < fail_step for s in dfd["history_steps"])
    assert all(s < fail_step for s in dfd["checkpoint_steps"])
    assert all(s < fail_step for s in dfd["strips_written"])
    assert all(s < fail_step for s in dfd["progress_reported"])
    assert dfd["history_steps"] == imm["history_steps"]
    assert dfd["checkpoint_steps"] == imm["checkpoint_steps"]
    assert dfd["progress_reported"] == imm["progress_reported"]

    # Last good checkpoint (step 2) matches immediate wait bit-for-bit AND
    # continues without the fault to a bit-identical forecast at step 6!
    assert 2 in dfd["checkpoints"]
    np.testing.assert_array_equal(dfd["checkpoints"][2], imm["checkpoints"][2])

    monkeypatch.setenv("GPUWM_DEFER_SWEEP_CHECKS", "1")
    ref_run, ref_field, _s1, _c1 = _make_host_run(
        monkeypatch, initial_field=init)
    try:
        for _ in range(6):
            ref_run.sweep(1)
        ref_run.drain()
        expected_step6 = ref_field.copy()
    finally:
        ref_run.close()

    ckpt2 = np.load(tmp_path / "def" / "ckpt_step2.npy")
    res_run, res_field, _s2, _c2 = _make_host_run(
        monkeypatch, initial_field=ckpt2, initial_elapsed=2 * 1.2)
    try:
        for _ in range(4):  # steps 3..6
            res_run.sweep(1)
        res_run.drain()
        restarted_step6 = res_field.copy()
    finally:
        res_run.close()

    np.testing.assert_array_equal(restarted_step6, expected_step6)


@pytest.mark.gpu
def test_prefetch_oom_cannot_mask_previous_step_or_expose_bad_store(monkeypatch):
    from gpuwm.core import health_ledger
    from tilestream import driver, overlap

    monkeypatch.setenv("GPUWM_DEFER_SWEEP_CHECKS", "1")
    run, _, scalars, _ = _make_host_run(monkeypatch, fail_step=1, fail_tile=5)
    try:
        run.sweep(1)
        assert run.has_pending_checks
        def refuse(*args, **kwargs):
            raise MemoryError("next sweep")
        monkeypatch.setattr(overlap, "issue_parts", refuse)
        # The first input transfer can be unsplit. Force a failure at
        # the ordinary gather entry too.
        from tilestream import gather
        monkeypatch.setattr(gather, "gather_tile", refuse)
        with pytest.raises(health_ledger.DeferredHealthError) as ex:
            run.sweep(1)
        assert ex.value.failed_step == 1
        assert run.last_failed_step == 1
        assert not run.has_pending_checks
        assert scalars["elapsed_seconds"] == 0.0
        with pytest.raises(driver.TiledRunError, match="refused sweep"):
            _ = run.store
        with pytest.raises(driver.TiledRunError, match="refused sweep"):
            run.sweep(1)
    finally:
        run.close()


@pytest.mark.gpu
def test_strip_sweep_keeps_absolute_step_after_restart(monkeypatch):
    """A strip forces an immediate check without losing the child clock."""
    from gpuwm.core import health_ledger
    from gpuwm.offline_child_run import _child_sweep_policy

    run, _, _, cfg = _make_host_run(
        monkeypatch, initial_elapsed=52 * 1.2, fail_step=1, fail_tile=5)
    try:
        flags_run, may_defer = _child_sweep_policy(
            SimpleNamespace(_run=run), cfg, detached=True,
            strips=object(), boundary_upload=None)
        assert flags_run is run
        assert not may_defer
        flags_run._child_step = 53
        flags_run._defer_check = may_defer
        with pytest.raises(health_ledger.DeferredHealthError) as ex:
            run.sweep(1)
        assert not run.has_pending_checks
        assert run.last_failed_step == ex.value.failed_step == ex.value.step == 53
    finally:
        run.close()

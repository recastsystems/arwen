"""Check asynchronous tile refusals separately from the CPU schedule proof."""

import numpy as np
import pytest


def test_use_sweep_checks_respects_existing_ledger_and_numerics(monkeypatch):
    from types import SimpleNamespace

    from gpuwm import numerics
    from gpuwm.core import health_ledger, regional_speed
    from tilestream.overlap import use_sweep_checks

    cfg = SimpleNamespace(bl_pbl_physics=5, sf_surface_physics=3)
    monkeypatch.delenv("ARWEN_PLUS", raising=False)
    monkeypatch.setattr(numerics, "_mode", None)
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setenv("GPUWM_WRF_EXACT", "0")
    monkeypatch.setattr(regional_speed, "wrf_exact_requested", lambda: False)
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setattr(regional_speed, "fast_libm_enabled", lambda: True)
    assert use_sweep_checks(cfg)
    monkeypatch.setenv("GPUWM_NUMERICS", "strict")
    assert not use_sweep_checks(cfg)
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    with health_ledger.deferring(object()):
        assert not use_sweep_checks(cfg)
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "0")
    assert not use_sweep_checks(cfg)
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_WRF_EXACT", "1")
    assert not use_sweep_checks(cfg)


def test_delayed_tile_status_survives_buffer_reuse():
    import cupy as cp

    from gpuwm.core import health_ledger
    from tilestream.overlap import SweepChecks

    delay = cp.RawKernel(r"""
    extern "C" __global__ void delayed_status(unsigned *out, unsigned code) {
        unsigned long long start = clock64();
        while (clock64() - start < 8000000ull) {}
        *out = code;
    }""", "delayed_status")
    streams = [cp.cuda.Stream(non_blocking=True) for _ in range(2)]
    checks = SweepChecks(streams)

    def refuse(bits):
        raise ValueError(f"test status {bits}")

    def issue(index, code):
        # Only the first use of one stream fails. A later tile on the
        # same stream and the other stream both report healthy.
        with streams[index], health_ledger.deferring(checks.ledgers[index]):
            word = cp.empty(1, dtype=cp.uint32)
            delay((1,), (1,), (word, np.uint32(code)))
            health_ledger.read_status(word, site="test", describe=refuse)

    for failing in (1, 0):
        issue(failing, 8)
        issue(1 - failing, 0)
        issue(failing, 0)
        with pytest.raises(health_ledger.DeferredHealthError, match="test status 8"):
            checks.finish()
        issue(0, 0)
        issue(1, 0)
        checks.finish()


def test_window_census_invalidation_is_local_to_the_reused_tsk(monkeypatch):
    """Reusing a footprint can't invalidate another stream's refusal latch."""
    from types import SimpleNamespace as NS
    from gpuwm import core
    from gpuwm.core import arwen_plus, regional_speed
    from tilestream.overlap import invalidate_land_census, use_sweep_checks

    monkeypatch.setattr(arwen_plus, "on", lambda p: p == "ARWEN_PLUS_LAND")
    monkeypatch.setattr(regional_speed, "fast_defaults_active", lambda: True)
    monkeypatch.setattr(regional_speed, "fast_libm_enabled", lambda: True)
    cfg = NS(bl_pbl_physics=5, sf_surface_physics=3)
    assert not use_sweep_checks(cfg)
    assert use_sweep_checks(cfg, device_window=True)

    tsk = NS(shape=(5, 6), device=NS(id=1), data=NS(ptr=123))
    tile = NS(physics=NS(fields={"tsk": tsk, "tslb": NS(shape=(9, 5, 6))}))
    latch = object()
    def workspace():
        return NS(deferred={k: {"census": {"land": 12}, "latch": latch}
                            for k in (123, 234)})

    current, other = workspace(), workspace()
    banks = {(1, tsk.shape, 9, 7): current, (1, tsk.shape, 9, 8): other}
    monkeypatch.setattr(core, "ruc_fused", NS(_WORKSPACES=banks), raising=False)
    invalidate_land_census(tile, NS(ptr=7))
    assert current.deferred[123]["census"] is None
    assert current.deferred[123]["latch"] is latch
    assert current.deferred[234]["census"] == {"land": 12}
    assert other.deferred[123]["census"] == {"land": 12}

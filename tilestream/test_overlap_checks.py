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


def test_two_streams_under_one_domain_ledger_lose_no_flag():
    import cupy as cp

    from gpuwm.core.health_ledger import HealthLedger
    from tilestream.overlap import ledgers_under

    domain = HealthLedger(label="test")
    streams = [cp.cuda.Stream(non_blocking=True) for _ in range(2)]
    held = ledgers_under(domain, streams)
    assert ledgers_under(domain, streams, held) is held
    seen = []

    def describe(flags):
        seen.append(flags)
        raise FloatingPointError(f"flags {flags}")

    for bit, stream, own in zip((1, 2), streams, held[1]):
        with stream:
            own.record("site", cp.full(1, bit, dtype=cp.uint32), describe)
    with pytest.raises(FloatingPointError):
        domain.drain()
    assert sorted(seen) == [1, 2]
    domain.drain()


@pytest.mark.parametrize("bad, says", [(0, None), (1, "non-finite state"), (32, "Courant")])
def test_a_streamed_sweep_gives_its_stability_word_to_the_ledger(bad, says):
    from types import SimpleNamespace as NS

    import cupy as cp

    from gpuwm.core.health_ledger import HealthLedger
    from gpuwm.core.streaming import StreamedStability

    domain = HealthLedger(label="test")
    fold = StreamedStability.__new__(StreamedStability)
    fold.__dict__.update(
        _run=NS(_streams=[cp.cuda.Stream(non_blocking=True) for _ in range(2)]), _hosts=False,
        _rank_partial=None, ntiles=2, blocks_per_tile=1, sweeps_begun=0, _seen=set(),
        _partial=cp.zeros((2, 9), cp.float32))

    def refuse(bits):
        raise FloatingPointError("non-finite state" if bits & 1 else "Courant")

    first = fold._partial
    assert not fold.defer(domain, "d01", refuse)      # no window has reported
    for step in range(3):
        fold.begin_sweep()
        assert (fold._partial is first) == (step != 1)     # the rows being folded are left alone
        fold._partial[:] = 0
        fold._partial.view(cp.uint32)[1, 8] = bad if step == 1 else 0
        cp.cuda.get_current_stream().synchronize()
        fold._seen.update((0, 1))
        assert fold.defer(domain, "d01", refuse)
    if says is None:
        domain.drain()
    else:
        with pytest.raises(FloatingPointError, match=says):
            domain.drain()

"""The actual slotted child clock and asynchronous stop delivery."""
from types import SimpleNamespace

import pytest


def test_real_clock_rollback_after_restart():
    """The real child clock has slots and uses absolute step numbers."""
    from gpuwm.offline_child_run import _child_boundary_clock, _ChildSweep
    from gpuwm.offline_child_resume import seek_child_clock

    cfg = SimpleNamespace(dt=1.2, grid_id=2)
    clock = _child_boundary_clock(cfg, lbc_interval_seconds=36,
                                  steps=55, output_steps=50)
    seek_child_clock(clock, 45)
    child = SimpleNamespace(elapsed_seconds=clock.elapsed_seconds)
    stepper = SimpleNamespace(steps=0)
    samples = []
    for _ in range(2):
        owner = _ChildSweep.before(clock, child, stepper, samples)
        clock.prepare_step()
        clock.advance()
        child.elapsed_seconds = clock.elapsed_seconds
        samples.append(0.25)
        stepper.steps += 1
    # A second solve has already started preparing its clock.
    clock.prepare_step()
    error = ValueError("refusal")
    owner.reject(error)
    assert error.failed_step == error.step == 47
    assert clock.step_count == 46
    assert clock.ticks == 46 * clock.step_ticks
    assert clock.dtbc_fp32 == owner.dtbc
    assert child.elapsed_seconds == 55.2
    assert stepper.steps == len(samples) == 1


@pytest.mark.parametrize("name", ["SIGINT", "SIGTERM"])
@pytest.mark.parametrize("bad", [True, False])
def test_interrupt_during_snapshot_consumption(name, bad):
    import signal
    from tilestream.overlap import protect_flag_read

    number = getattr(signal, name)
    def stop(*args):
        raise KeyboardInterrupt("stop requested")
    previous = signal.signal(number, stop)
    try:
        with pytest.raises(ValueError if bad else KeyboardInterrupt,
                           match="older" if bad else "stop requested"):
            with protect_flag_read():
                signal.raise_signal(number)
                if bad:
                    raise ValueError("older refusal")
        assert signal.getsignal(number) is stop
    finally:
        signal.signal(number, previous)


@pytest.mark.parametrize("stream", [0, 1])
@pytest.mark.parametrize("site", ["ruc-fused", "mynn-tendency-output"])
def test_synchronous_flag_poll_preserves_child_step(monkeypatch, stream, site):
    """No pin means poll_stream can refuse the sweep before its final guard."""
    from contextlib import nullcontext
    import sys

    import numpy as np
    from gpuwm.core import health_ledger, optional_pinned
    from tilestream.driver import TiledRun, TiledRunError
    from tilestream.overlap import SweepChecks

    runtime = SimpleNamespace(getDevice=lambda: 0, deviceSynchronize=lambda: None)
    cuda = SimpleNamespace(Device=nullcontext, runtime=runtime, get_current_stream=nullcontext)
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(
        cuda=cuda, zeros=np.zeros, uint32=np.uint32, asnumpy=np.copy))
    monkeypatch.setitem(sys.modules, "gpuwm.core.dycore", SimpleNamespace(
        finish_wrf_cfl_domain_step=lambda *args, **kwargs: None))
    monkeypatch.setattr(optional_pinned, "try_pinned", lambda *args: None)
    checks = SweepChecks([nullcontext(), nullcontext()])
    ledger = checks.ledgers[stream]
    ledger._slots[0] = 1
    ledger._index[site] = 0

    def refuse(bits):
        raise ValueError("bad column")

    ledger._describe[site] = refuse
    run = object.__new__(TiledRun)
    run.cfg = SimpleNamespace(grid_id=2)
    run._device_id = 0
    run._child_step = 53
    run._duplex_on = True
    run._invalid_sweep = False
    run._sweep_checks = checks
    run._sweep = lambda *args: checks.poll_stream(stream)
    with pytest.raises(health_ledger.DeferredHealthError, match="bad column") as exc:
        run.sweep()
    assert ledger._synchronous_poll
    assert exc.value.site == site
    assert run.last_failed_step == exc.value.step == exc.value.failed_step == 53
    with pytest.raises(TiledRunError, match="refused sweep"):
        run.store

"""Verdicts that are read a little later: nothing is checked less, and nothing leaves a run behind a bad step."""
import numpy as np
import pytest

from gpuwm.core import late_verdicts
from gpuwm.core.late_verdicts import STEPS_LATE, HealthDesk, LateVerdicts, for_run


def test_health_debug_and_the_switch_read_at_once(monkeypatch):
    assert for_run(health_debug=True) is None
    monkeypatch.setenv(late_verdicts.ENV, "0")
    assert for_run() is None


def test_a_desk_without_late_verdicts_scans_at_once():
    seen = []

    class Validator:
        def require_healthy(self, *, phase):
            seen.append(phase)

    desk = HealthDesk(None, {1: Validator(), 2: Validator()}, {}, lambda: 8)
    assert not desk.healthy_at(8)
    assert desk.queue_scan(phase="live") == 8
    assert seen == ["live.d01", "live.d02"]
    assert desk.healthy_at(8) and desk.healthy_at(7) and not desk.healthy_at(9)


class _Event:
    def __init__(self, done=False):
        self.done, self.waits = done, 0

    def synchronize(self):
        self.done, self.waits = True, self.waits + 1


def _queued(late, step, verdict=lambda host: None, *, done=False, scan=True):
    """What queue() leaves behind, without a card."""
    event = _Event(done)
    if scan:
        late._scans[step] = late._scans.get(step, 0) + 1
    late._pending.append((event, np.zeros(1), verdict, None, step, "test", scan, step))
    return event


def test_a_desk_lets_go_of_the_domains_when_the_run_ends():
    """THE BREAKAGE: a finished run kept its last nest on the card, because its caller's model still knew the desk."""
    import gc
    import weakref

    class Validator:
        def require_healthy(self, *, phase):
            pass

    late, validator = LateVerdicts(), Validator()
    kept, desk = weakref.ref(validator), HealthDesk(late, {1: validator}, {}, lambda: 9)
    for step in (8, 9):
        desk._marks[step] = ()
        _queued(late, step)
    late._read_oldest()
    desk.close()
    del validator
    gc.collect()
    assert kept() is None
    assert desk.healthy_at(8) and not desk.healthy_at(9)
    with pytest.raises(RuntimeError, match="the run is over"):
        desk.queue_scan(phase="live")


def test_poll_reads_what_arrived_and_waits_only_for_an_old_one():
    late = LateVerdicts()
    late.step = 8
    first, second = _queued(late, 8), _queued(late, 9)
    late.poll()
    assert len(late) == 2 and not late.good_through(8)
    late.step = 8 + STEPS_LATE
    late.poll()
    assert first.waits == 1 and second.waits == 0 and len(late) == 1
    assert late.good_through(8) and not late.good_through(9)
    late.drain()
    assert second.waits == 1 and late.good_through(9) and not late.good_through(10)


def test_a_bad_verdict_says_when_and_nothing_behind_it_becomes_good():
    late = LateVerdicts()

    def refuse(host):
        raise FloatingPointError("the state is bad")

    late.step = 9
    _queued(late, 8, refuse, done=True)
    _queued(late, 9, done=True)
    with pytest.raises(FloatingPointError, match="outer step 8; read 1 outer step later") as caught:
        late.poll()
    assert caught.value._age == 8
    late.drain()
    assert not late.good_through(8) and not late.good_through(9)


def test_a_scan_is_not_good_while_an_older_guard_is_on_its_way():
    late = LateVerdicts()
    late.step = 8
    _queued(late, 8, scan=False)
    late._scans[8] = 1
    late._pending.append((_Event(True), np.zeros(1), lambda host: None, None, 8, "scan", True, 9))
    assert not late.good_through(8)
    late.drain()
    assert late.good_through(8)


def _cupy():
    cp = pytest.importorskip("cupy")
    try:
        cp.zeros(1)
    except Exception:
        pytest.skip("no card")
    return cp


def test_the_copy_is_ordered_with_later_writes():
    cp = _cupy()
    late, seen = LateVerdicts(), []
    value = cp.zeros(4, cp.float32)
    for number in range(12):
        value.fill(number)
        late.queue(value, lambda host, number=number: seen.append((number, float(host[0]))))
    value.fill(-1)
    late.drain()
    assert seen == [(number, float(number)) for number in range(12)]


def test_guards_of_a_radiation_call_go_through_the_run():
    cp = _cupy()
    from gpuwm.core import deferred_device_checks as checks
    late = LateVerdicts()

    def refuse(host):
        if host.any():
            raise ValueError("the radiation input was refused")

    with late_verdicts.using(late), checks.deferred():
        checks.check(cp.zeros((), cp.uint32), refuse)
        checks.check(cp.ones(3, cp.uint8), refuse)
    assert len(late) == 1
    with pytest.raises(ValueError, match="the radiation input was refused"):
        late.drain()
    with pytest.raises(ValueError, match="refused"), checks.deferred():
        checks.check(cp.ones(3, cp.uint8), refuse)

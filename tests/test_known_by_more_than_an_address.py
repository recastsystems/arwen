"""What is kept for longer than the thing it belongs to knows it by more than its address (no card).

THE BREAKAGE THIS PREVENTS: Python gives the address of an object that is gone to the next one.  Whatever was kept under
that address was then taken for the new object's.
"""
from types import SimpleNamespace


class Thing:
    pass


def _at_the_address_of_one_that_is_gone(use):
    """``use(first)``, then a second object that lies where the first lay."""
    for _ in range(200):
        first = Thing()
        use(first)
        address = id(first)
        del first
        second = Thing()
        if id(second) == address:
            return second
    raise AssertionError("no address came again: this run shows nothing")


def test_a_domain_at_an_old_address_has_its_own_number():
    from gpuwm.core.physics_graph import number_of

    numbers = []
    second = _at_the_address_of_one_that_is_gone(lambda first: numbers.append(number_of(first)))
    assert number_of(second) not in numbers
    assert number_of(second) == number_of(second)


def test_a_copy_of_a_domain_has_its_own_number():
    import copy

    from gpuwm.core.physics_graph import number_of

    first = Thing()
    number = number_of(first)
    assert number_of(copy.copy(first)) != number == number_of(first)


def test_the_tables_of_an_interval_that_is_gone_are_sent_again():
    from gpuwm.ingest.lateral_bc import holds_tables_of, note_tables_of

    resident = SimpleNamespace(active_host_interval_id=None)

    def use(first):
        note_tables_of(resident, first)
        assert holds_tables_of(resident, first)

    second = _at_the_address_of_one_that_is_gone(use)
    assert resident.active_host_interval_id == id(second)
    assert not holds_tables_of(resident, second)
    resident.active_host_interval_id = None               # how the engine asks for the tables again
    assert not holds_tables_of(resident, second)


def test_a_members_calendar_holds_its_clock(monkeypatch):
    from gpuwm.ensemble import output_counters
    from gpuwm.ensemble.runtime_context import MemberOutputCapture

    class Collector:
        def capture_rain_counters(self, **_):
            pass

        def __call__(self, **_):
            pass

    monkeypatch.setattr(output_counters.CounterDeadlineCalendar, "from_node", classmethod(lambda cls, node: Thing()))
    monkeypatch.setattr(output_counters, "capture_due_counter", lambda *a, **k: None)
    capture = MemberOutputCapture(Collector(), 1)
    clock = Thing()
    node = SimpleNamespace(cfg=SimpleNamespace(grid_id=2), clock=clock, state=None)
    try:
        capture.observe_model_counters(SimpleNamespace(walk_parent_first=lambda: [node]), start_time=None)
    except (AttributeError, TypeError):                    # what follows needs a real domain
        pass
    assert list(capture.counter_calendars) == [(2, id(clock))]
    assert capture.counter_clocks[2, id(clock)] is clock

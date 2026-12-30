"""The first window of the next step comes up beside the last one of this step, and never holds old words."""
import numpy as np
import pytest

from tilestream import overlap


def test_a_group_waits_for_both_windows_it_reads():
    # Breakage: the first window of a step waited for the whole of the last window's way down.
    log = []

    class Stream:
        def wait_event(self, event):
            log.append(("wait", event))

    class Part:
        def __init__(self, name):
            self.name = name

        def execute(self, src, dst, stream):
            log.append(("copy", self.name))

    overlap.issue_parts([Part("a"), None, Part("c")], {}, {}, Stream(), wait=["p0", "p1", "p2"], also=["q0", "q1", "q2"])
    assert log == [("wait", "p0"), ("wait", "q0"), ("copy", "a"), ("wait", "p2"), ("wait", "q2"), ("copy", "c")]


def test_the_owner_of_a_main_domain_alone_allows_it():
    import inspect
    from gpuwm import offline_child_run
    from gpuwm.core import streaming
    assert "run._may_gather_ahead = smoke_ledger is None and spotting_owner is None" in inspect.getsource(streaming.attach)

    class Run:
        _duplex_on, _may_gather_ahead, deferred_seam = True, True, True

    class Stepper:
        _run = Run()

    run, _ = offline_child_run._child_sweep_policy(Stepper(), None, detached=True, strips=None, boundary_upload=None)
    assert run is Stepper._run and run._may_gather_ahead is False


def _run(monkeypatch, ahead, *, steps=6, write_after=None, ledger=False):
    from gpuwm.core import health_ledger
    from tilestream.test_deferred_flags_join4 import _make_host_run
    run, field, scalars, cfg = _make_host_run(monkeypatch, delay_cycles=200_000)
    run._defer_check = False
    assert run._may_gather_ahead is False
    run._may_gather_ahead = ahead
    early = 0
    ledger = health_ledger.HealthLedger(label="a forecast") if ledger else None
    try:
        for step in range(steps):
            with health_ledger.deferring(ledger):
                run.sweep()
            early += run._gathered_ahead == 0
            if step == write_after:
                # A caller's own change of the domain, as the reset of a running maximum is.
                run.store["thp"][:, :20, :40] = -7
                assert run._gathered_ahead is None
        run.drain()
        return field.copy(), early
    finally:
        run.close()


@pytest.mark.gpu
@pytest.mark.parametrize("write_after", (None, 2))
@pytest.mark.parametrize("ledger", (False, True))
def test_the_words_are_the_same_with_the_window_brought_up_early(monkeypatch, write_after, ledger):
    # Breakage: `gpuwm run` steps under a health ledger, and there the window never came up early.
    plain, none = _run(monkeypatch, False, write_after=write_after, ledger=ledger)
    early, some = _run(monkeypatch, True, write_after=write_after, ledger=ledger)
    assert none == 0 and some == 6
    np.testing.assert_array_equal(plain.view(np.uint32), early.view(np.uint32))


@pytest.mark.gpu
def test_a_refused_step_leaves_no_window_behind(monkeypatch):
    from tilestream.test_deferred_flags_join4 import _make_host_run
    run, *_ = _make_host_run(monkeypatch, fail_step=2, fail_tile=5)
    run._defer_check, run._may_gather_ahead = False, True
    try:
        run.sweep()
        assert run._gathered_ahead == 0
        with pytest.raises(FloatingPointError, match="non-finite output flag"):
            run.sweep()
        assert run._gathered_ahead is None
    finally:
        run.close()


def test_a_window_hands_its_lake_cells_over_on_the_card():
    import inspect
    from tilestream import driver
    code = inspect.getsource(driver.TiledRun.__init__)
    assert code.count("_send_lakes(_lake") == 2 and "invalidate_columns(lake_cells(" not in code


def test_a_window_brought_up_by_an_ordinary_step_does_not_serve_a_radiation_step():
    # Breakage: radiation read the boundary-layer clouds of the window that was in the buffer before.
    from types import SimpleNamespace as Take
    clouds = {"fields/cldfra_bl", "fields/qc_bl", "fields/qi_bl"}
    ordinary = Take(inputs={"scratch/p"} | clouds, interior_only=frozenset({"scratch/uh"}))
    radiation = Take(inputs={"scratch/p"}, interior_only=frozenset({"scratch/uh"}))
    after_ordinary, after_radiation = overlap.left_behind(ordinary), overlap.left_behind(radiation)
    assert overlap.still_enough(after_ordinary, ordinary) and overlap.still_enough(after_radiation, ordinary)
    assert not overlap.still_enough(after_ordinary, radiation)
    everything = object()       # An inventory without lists, and a step that is given none.
    assert not overlap.still_enough(after_ordinary, everything)
    assert overlap.still_enough(overlap.left_behind(everything), ordinary)
    assert not overlap.still_enough(after_ordinary, Take(inputs=ordinary.inputs, interior_only=frozenset()))

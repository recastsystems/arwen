"""A split step-down child (`gpuwm downscale --devices N`) is bound to the slabs that hold it, so the history
writer's resets of the running maxima reach them.

THE BREAKAGE THIS PREVENTS (11 Dec 2026, gpuwm 3.0.14): a 500 m child of a kept 3 km run (276 x 276 km, HRRR
suite with uh_layers = 1) on two slabs wrote UP_HELI_MAX01/02/03 at 14Z as the maxima since 12Z, not since 13Z, in
41 per cent of the cells; every other history variable equalled the one-slab run's to the bit. The child road never
set child._streamed_domain, so uh_diag._zero_domain_slot zeroed only the child's own copy (an instrumented run
printed streamed=None at every reset). The prepared ranked routes bind node.state the same way. Fails on 3.0.14; the
GPU proof is a one-slab and two-slab step-down pair of the same child, byte-identical.
"""
import inspect

from gpuwm import offline_child_run


def test_the_ranked_child_road_binds_the_child_to_its_stepper():
    source = inspect.getsource(offline_child_run)
    road = source[source.index("    if given_back:\n"):source.index('_log("child_snapshot_released"')]
    # The whole child leaves the first card before the slabs are made on it: it stayed there beside them.
    steps = [road.index(words) for words in (
        "streaming.resident_ranked_bundle(", "child = streaming.canonical_store_state(bundle, cfg)",
        "pool.free_all_blocks()", "streaming.ranked_domain_builder(bundle, clock=clock, options=devices)",
        "child._streamed_domain = stepper")]
    assert steps == sorted(steps)


def test_the_reset_reaches_a_bound_ranked_domain():
    from gpuwm.core.uh_diag import _zero_domain_slot

    zeroed = []

    class Ranked:
        def zero_scratch(self, slot):
            zeroed.append(slot)
            return True

    class Child:
        def existing_scratch(self, slot):
            return None

    child = Child()
    child._streamed_domain = Ranked()
    _zero_domain_slot(child, "up_heli_max01")
    assert zeroed == ["up_heli_max01"]


def _asked_on(*threads):
    """What each of these threads is told, in turn; `None` stands for a plain new thread."""
    from contextvars import copy_context
    from threading import Thread

    from gpuwm.core import arwen_plus
    told = []
    for context in threads:
        def ask():
            told.append(arwen_plus._OFFLINE_CHILD.get())
        thread = Thread(target=ask if context is None else copy_context().run, args=() if context is None else (ask,))
        thread.start()
        thread.join()
    return told


def test_every_thread_of_a_nest_knows_that_it_steps_a_nest():
    """The step asks this scope for the kernels of a nest. The slabs step on threads of their own, were told
    "no nest" and took the kernels of a main domain: 392 of 1,382 arrays of a large-eddy nest differed."""
    from gpuwm.core import arwen_plus

    outer, inner = object(), object()
    with arwen_plus.offline_child_scope():
        assert _asked_on(None, "copy") == [(True, None)] * 2
        arwen_plus._OFFLINE_CHILD.set((True, outer))
        assert _asked_on(None, "copy") == [(True, outer)] * 2
        # The command opens a scope for the plan and the run opens its own in it.
        with arwen_plus.offline_child_scope():
            arwen_plus._OFFLINE_CHILD.set((True, inner))
            assert _asked_on(None, "copy") == [(True, inner)] * 2
        assert arwen_plus._OFFLINE_CHILD.get() == (True, outer) and _asked_on(None) == [(True, outer)]
    assert _asked_on(None, "copy") == [(False, None)] * 2


def test_a_thread_with_a_configuration_of_its_own_keeps_it():
    """Members of an ensemble settle side by side, each in a copied context."""
    from contextvars import copy_context

    from gpuwm.core import arwen_plus

    first, second = object(), object()
    with arwen_plus.offline_child_scope():
        members = copy_context(), copy_context()
        for member, cfg in zip(members, (first, second)):
            member.run(arwen_plus._OFFLINE_CHILD.set, (True, cfg))
        assert [member.run(arwen_plus._OFFLINE_CHILD.get)[1] for member in members] == [first, second]
        assert arwen_plus._OFFLINE_CHILD.get() == (True, None)


def test_a_frame_still_under_way_is_waited_for():
    """The slabs hand their frame over as a copy under way; the child's writer reads names and arrays."""
    class Under:
        deferred = True

        def materialize(self):
            return {"T2": 1}

    class Stepper:
        def __init__(self, frame):
            self.frame = frame

        def history_fields(self):
            return self.frame

    for frame in (Under(), {"T2": 1}):
        assert offline_child_run._store_frame(Stepper(frame)) == {"T2": 1}

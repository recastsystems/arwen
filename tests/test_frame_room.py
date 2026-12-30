"""The step loop runs with room on the interpreter's frame stack (gpuwm/core/frame_room.py)."""
import inspect
import signal
import subprocess
import sys
import threading
import traceback

import pytest

from gpuwm.core import frame_room
from gpuwm.core.frame_room import SLOTS, with_room

CALLS = 400


def _leaf(a, b):
    return a


def _faults_of_the_calls():
    """Page faults of 400 calls of a small function from here."""
    from resource import RUSAGE_THREAD, getrusage

    before = getrusage(RUSAGE_THREAD).ru_minflt
    for _ in range(CALLS):
        _leaf(1, 2)
    return getrusage(RUSAGE_THREAD).ru_minflt - before


def _from_depth(levels, call):
    return call() if levels == 0 else _from_depth(levels - 1, call)


def _worst(call):
    """The most page faults over every depth of a few pieces of the stack."""
    return max(_from_depth(levels, call) for levels in range(400))


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="counts page faults of one thread")
def test_no_call_below_the_room_meets_a_border():
    _worst(_faults_of_the_calls)                                  # the pages of the test itself are touched
    assert with_room(lambda: _worst(_faults_of_the_calls))() < CALLS // 10
    if _worst(_faults_of_the_calls) < CALLS:                      # without room some depth pays for every call
        pytest.skip("this interpreter keeps a spare piece: no call meets a border, with room or without")


def test_the_step_loop_has_room():
    execute_schedule = pytest.importorskip("gpuwm.core.clock").execute_schedule
    with pytest.raises(AttributeError) as caught:
        execute_schedule(None)                                    # its own error, from inside the wide frame
    assert SLOTS in [frame.f_code.co_stacksize for frame, _ in traceback.walk_tb(caught.value.__traceback__)]
    assert "on_step" in inspect.signature(execute_schedule).parameters
    assert (execute_schedule.__module__, execute_schedule.__qualname__) == ("gpuwm.core.clock", "execute_schedule")


def _no_memory(inside):
    raise MemoryError("no piece of the stack")


def _runs_once(monkeypatch, wide):
    """The loop's calls, results and errors with this wide frame in place of the module's own."""
    monkeypatch.setattr(frame_room, "_WIDE", wide)
    seen = []

    @with_room
    def loop(*steps, stop=None):
        for step in steps:
            if step == stop:
                raise MemoryError("the loop's own")
            seen.append(step)
        return len(seen)

    assert loop(1, 2) == 2 and seen == [1, 2]
    with pytest.raises(MemoryError, match="the loop's own") as caught:
        loop(3, 4, stop=4)
    assert seen == [1, 2, 3]                                      # an error of the loop's own does not begin it again
    assert caught.value.__context__ is None


@pytest.mark.parametrize("wide", [None, _no_memory, frame_room._WIDE], ids=["not made", "does not begin", "as it is"])
def test_the_loop_starts_as_before_where_the_frame_fails(monkeypatch, wide):
    _runs_once(monkeypatch, wide)


@pytest.mark.parametrize("slots", [-1, 2 ** 40, "many"])
def test_a_frame_the_interpreter_refuses_is_no_error(slots):
    assert frame_room._wide_call(slots) is None


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="limits the address space of a process")
def test_the_loop_runs_where_no_memory_is_left_for_the_frame():
    script = """
import resource, mmap
from gpuwm.core.frame_room import _WIDE, with_room
assert _WIDE is not None
begun = with_room(lambda n: sum(range(n)))
size = int(open("/proc/self/statm").read().split()[0]) * resource.getpagesize()
resource.setrlimit(resource.RLIMIT_AS, (size + 200_000, resource.RLIM_INFINITY))
try:
    mmap.mmap(-1, 512 * 1024)
except OSError:
    pass
else:
    raise SystemExit("the limit does not hold")
try:
    _WIDE(lambda: None)
except MemoryError:
    pass
else:
    print("this interpreter had a spare piece for the frame")
assert begun(5) == 10
"""
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr + done.stdout


def test_arguments_results_and_errors_pass_through():
    @with_room
    def share(a, *rest, over=1):
        """Its own words."""
        return a / over, rest

    assert share(6, 7, over=2) == (3.0, (7,))
    assert share.__doc__ == "Its own words."
    for _ in range(50):                                           # the piece comes and goes with every call
        with pytest.raises(ZeroDivisionError) as caught:
            share(1, over=0)
    assert [row.name for row in traceback.extract_tb(caught.value.__traceback__)][-2:] == ["inside", "share"]
    assert share(1) == (1.0, ())


@pytest.mark.skipif(threading.current_thread() is not threading.main_thread(), reason="signals reach the main thread")
def test_a_stop_from_the_keyboard_unwinds_as_before():
    closed = []

    @with_room
    def loop():
        try:
            signal.raise_signal(signal.SIGINT)
            for _ in range(10 ** 7):
                _leaf(1, 2)
        finally:
            closed.append(True)

    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with pytest.raises(KeyboardInterrupt):
            loop()
    finally:
        signal.signal(signal.SIGINT, before)
    assert closed == [True]


def test_a_generator_outlives_the_room_it_was_begun_in():
    def count():
        total = 0
        while True:
            total += (yield total) or 1

    @with_room
    def begin():
        made = count()
        return made, [next(made), made.send(2), _from_depth(300, lambda: next(made))]

    made, seen = begin()
    assert seen == [0, 2, 3]
    assert [_from_depth(300, lambda: next(made)), next(made)] == [4, 5]
    assert with_room(lambda: made.send(10))() == 15               # and goes on in another
    made.close()


def test_rooms_lie_inside_each_other_and_in_other_threads():
    inner = with_room(lambda n: _from_depth(n, lambda: n))
    outer = with_room(lambda: [inner(n) for n in (0, 300, 900)])
    answers = []
    threads = [threading.Thread(target=lambda: answers.append(outer())) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert answers == [[0, 300, 900]] * 4 and outer() == [0, 300, 900]

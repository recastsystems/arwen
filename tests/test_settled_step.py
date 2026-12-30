"""What throws a settled answer away (gpuwm.core.settled), one test for each reason, without a card."""
import gc
import os
import types
import weakref

import numpy as np
import pytest

from gpuwm.core import settled


@pytest.fixture(autouse=True)
def _own_table():
    settled.forget()
    yield
    settled.forget()


SWITCH = "GPUWM_TEST_SETTLED_SWITCH"


def _switch():
    @settled.by_switches
    def on(name):
        calls.append(name)
        return os.environ.get(name) == "1"
    calls = []
    return on, calls


def test_an_answer_is_worked_out_once():
    on, calls = _switch()
    assert [on(SWITCH) for _ in range(5)] == [False] * 5
    assert calls == [SWITCH]


def test_a_switch_set_changed_or_removed_by_any_route_is_followed(monkeypatch):
    on, calls = _switch()
    monkeypatch.delenv(SWITCH, raising=False)
    assert not on(SWITCH)
    monkeypatch.setenv(SWITCH, "1")
    assert on(SWITCH)
    monkeypatch.setenv(SWITCH, "0")
    assert not on(SWITCH)
    os.environ[SWITCH] = "1"
    assert on(SWITCH)
    del os.environ[SWITCH]
    assert not on(SWITCH)
    with monkeypatch.context() as inner:
        inner.setitem(os.environ, SWITCH, "1")
        assert on(SWITCH)
    assert not on(SWITCH)


def test_a_replaced_environment_is_followed(monkeypatch):
    on, _ = _switch()
    monkeypatch.delenv(SWITCH, raising=False)
    assert not on(SWITCH)
    monkeypatch.setattr(os, "environ", {**os.environ, SWITCH: "1"})
    assert on(SWITCH)


def test_a_refusal_is_raised_each_time():
    asked = []

    @settled.by_switches
    def refuses():
        asked.append(1)
        raise ValueError("no")
    for _ in range(3):
        with pytest.raises(ValueError):
            refuses()
    assert len(asked) == 3


@pytest.mark.parametrize("module, name", [(m, n) for m, names in settled.RULES.items() for n in names])
def test_every_rule_is_a_name_of_its_module_and_replacing_it_throws_the_table_away(monkeypatch, module, name):
    import importlib
    if module == "gpuwm.wrf_exact":
        owner = importlib.import_module(module)
    else:
        owner = pytest.importorskip(module)
    table = settled.answers()
    assert settled.answers() is table
    assert hasattr(owner, name), "a rule nobody has any more guards nothing"
    with monkeypatch.context() as inner:
        inner.setattr(owner, name, object())
        assert settled.answers() is not table


def test_the_numerics_mode_and_an_observer_are_followed(monkeypatch):
    from gpuwm.core import ad_seams, launch_observer, regional_speed
    from gpuwm import numerics
    for owner, name in ((numerics, "_mode"), (launch_observer, "OBSERVER"), (ad_seams, "HANDLER")):
        before = settled.answers()
        monkeypatch.setattr(owner, name, "strict" if name == "_mode" else (lambda *a, **k: None))
        assert settled.answers() is not before, name
        monkeypatch.undo()
    assert regional_speed.fast_libm_enabled() in (True, False)


def test_fast_libm_and_an_arwen_plus_part_follow_their_switches(monkeypatch):
    from gpuwm import numerics
    from gpuwm.core import arwen_plus, regional_speed
    monkeypatch.setattr(numerics, "_mode", "fast")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setenv("GPUWM_REGIONAL_FAST_LIBM", "1")
    first = regional_speed.fast_libm_enabled()
    monkeypatch.setenv("GPUWM_REGIONAL_FAST_LIBM", "0")
    assert first and not regional_speed.fast_libm_enabled()
    monkeypatch.setenv("ARWEN_PLUS", "1")
    on = arwen_plus.on("ARWEN_PLUS_LAND")
    monkeypatch.setenv("ARWEN_PLUS_LAND", "0")
    assert on and not arwen_plus.on("ARWEN_PLUS_LAND")


def test_the_same_window_of_the_next_nest_is_asked_again():
    """Windows of one size cut from two nests compare equal. The answer kept for one is not given for the other."""
    from gpuwm.config import RunConfig, piece_of
    from gpuwm.core import les_fast

    @settled.by_configuration(rests_on=les_fast._scope)
    def fast(cfg):
        return les_fast.within_reach(cfg)
    small, large = (RunConfig(nx=n, ny=n, nz=8, dx=300.0, dy=300.0, ztop=2.0e4, dt=1.0, run_seconds=1.0) for n in (300, 3000))
    windows = [piece_of(cfg, nx=100, ny=100) for cfg in (small, large)]
    assert windows[0] == windows[1] and [fast(cfg) for cfg in windows] == [True, False] == [fast(cfg) for cfg in windows]


def test_another_configuration_object_is_asked_about_again():
    import dataclasses

    from gpuwm.config import RunConfig
    asked = []

    @settled.by_configuration()
    def spacing(cfg):
        asked.append(cfg)
        return cfg.dx
    one = RunConfig(nx=8, ny=8, nz=8, dx=3000.0, dy=3000.0, ztop=2.0e4, dt=1.0, run_seconds=1.0)
    two = dataclasses.replace(one, dx=one.dx * 2)
    assert [spacing(one), spacing(one), spacing(two), spacing(two)] == [one.dx, one.dx, two.dx, two.dx]
    assert len(asked) == 2


def test_forgetting_the_kernels_forgets_their_handles():
    on, calls = _switch()
    on(SWITCH)
    from gpuwm.core import kernels
    kernels.get_kernel.cache_clear()
    on(SWITCH)
    assert len(calls) == 2


class _State:
    def __init__(self):
        self.u, self.v, self.cf1, self.flag, self.step = np.zeros(3), np.ones(3), np.float32(1.0), False, 0
        self._scratch = {"a": np.zeros(2)}

    def scratch(self, shape, slot, dtype=None):
        return self._scratch[slot]

    def total(self):
        return self.u + self.v


def _binder(rests_on=None):
    calls = []

    @settled.by_domain(rests_on=rests_on)
    def bind(state, cfg, *args, **kwargs):
        calls.append(args)
        getattr(state, "later", None)
        return (state.u.ctypes.data, state.scratch((2,), "a").ctypes.data, args, state.cf1, state.flag, state.v is None)
    return bind, calls


@pytest.fixture
def _a_card(monkeypatch):
    monkeypatch.setattr(settled, "card", lambda: 0)


def test_a_domains_launch_is_bound_once(_a_card):
    bind, calls = _binder()
    state, cfg = _State(), object()
    for step in range(4):
        state.step = step                       # a count is not an array: it moves on each step
        state._scratch.setdefault("later", np.zeros(1))
        bind(state, cfg, 0.5, state.v)
    assert len(calls) == 1


@pytest.mark.parametrize("change", [
    lambda s: setattr(s, "u", s.u.copy()),
    lambda s: setattr(s, "cf1", np.float32(2.0)),
    lambda s: setattr(s, "flag", True),
    lambda s: setattr(s, "v", None),
    lambda s: setattr(s, "later", np.zeros(3)),
    lambda s: s._scratch.__setitem__("a", np.zeros(2)),
], ids=["array", "constant", "flag", "gone", "new", "slot"])
def test_a_replaced_array_constant_or_slot_is_bound_again(_a_card, change):
    bind, calls = _binder()
    state, cfg = _State(), object()
    before = bind(state, cfg)
    change(state)
    after = bind(state, cfg)
    assert len(calls) == 2
    assert after[:2] == (state.u.ctypes.data, state._scratch["a"].ctypes.data)
    assert after != before or hasattr(state, "later")


def test_an_array_the_binding_did_not_read_may_change(_a_card):
    bind, calls = _binder()
    state, cfg = _State(), object()
    bind(state, cfg)
    state.other = np.zeros(1)
    bind(state, cfg)
    state.other = np.zeros(1)
    bind(state, cfg)
    assert len(calls) == 1


@pytest.mark.parametrize("read", [lambda s: s.table["a"], lambda s: s.total()], ids=["table", "method"])
def test_a_binding_that_reads_a_table_or_calls_a_method_of_the_state_is_not_kept(_a_card, read):
    calls = []

    @settled.by_domain()
    def bind(state, cfg):
        calls.append(1)
        return read(state)
    state, cfg = _State(), object()
    state.table = {"a": 1}
    bind(state, cfg), bind(state, cfg)
    assert len(calls) == 2


def test_another_configuration_number_argument_or_word_is_bound_again(_a_card, monkeypatch):
    words = [1]
    bind, calls = _binder(rests_on=lambda: tuple(words))
    state, cfg, other = _State(), object(), np.zeros(3)
    bind(state, cfg, 0.0, state.v)
    for args in ((state, object(), 0.0, state.v), (state, cfg, -0.0, state.v), (state, cfg, 0.5, state.v),
                 (state, cfg, 0.5, other), (state, cfg, 0.5, None), (state, cfg, 0.5, other, other)):
        before = len(calls)
        bind(*args)
        assert len(calls) == before + 1, args[1:]
        bind(*args)
        assert len(calls) == before + 1
    words[0] = 2
    before = len(calls)
    bind(state, cfg, 0.5, None)
    assert len(calls) == before + 1
    monkeypatch.setenv(SWITCH, "changed")
    bind(state, cfg, 0.5, None)
    assert len(calls) == before + 2


def test_two_domains_do_not_share_and_a_released_one_goes(_a_card):
    bind, calls = _binder()
    one, two, cfg = _State(), _State(), object()
    assert bind(one, cfg) != bind(two, cfg)
    assert len(calls) == 2
    gone = weakref.ref(one)
    del one
    calls.clear()
    gc.collect()
    assert gone() is None


def test_a_step_looks_at_the_switches_when_it_begins(monkeypatch):
    seen = []

    @settled.for_a_step
    def step(inside=lambda: None):
        first = settled.answers()
        inside()
        seen.append((first, settled.answers()))
        return seen[-1]
    monkeypatch.setenv(SWITCH, "a")
    one = step(lambda: monkeypatch.setenv(SWITCH, "b"))
    assert one[0] is not one[1], "the first step fixes modes on its way and looks each time"
    step(), step()
    held = step(lambda: monkeypatch.setenv(SWITCH, "c"))
    assert held[0] is held[1]
    after = step()
    assert after[0] is not held[1], "the next step sees the changed switch"
    monkeypatch.setenv(SWITCH, "d")
    assert settled.answers() is not after[0], "outside a step a switch holds at once"


def test_an_observer_attached_inside_a_step_is_seen_at_once(monkeypatch):
    from gpuwm.core import ad_seams, launch_observer

    @settled.for_a_step
    def step(inside=lambda: None):
        first = settled.answers()
        inside()
        return first, settled.answers()
    for owner, name in ((launch_observer, "OBSERVER"), (ad_seams, "HANDLER")):
        step(), step()
        with monkeypatch.context() as inner:
            first, now = step(lambda: inner.setattr(owner, name, lambda *a, **k: None))
            assert first is not now


def test_a_step_that_fails_leaves_the_next_question_free(monkeypatch):
    @settled.for_a_step
    def step(fail=False):
        if fail:
            raise RuntimeError("no")
    step(), step()
    with pytest.raises(RuntimeError):
        step(True)
    table = settled.answers()
    monkeypatch.setenv(SWITCH, "x")
    assert settled.answers() is not table


def test_members_that_step_at_the_same_time_leave_no_step_behind(monkeypatch):
    """Two ensemble members: the second begins inside the first one's step and ends after it."""
    import threading
    inside, ended = threading.Event(), threading.Event()

    @settled.for_a_step
    def step(work=lambda: None):
        work()

    def first():
        step(), step()
        step(lambda: inside.wait(20))
        ended.set()

    def second():
        step(), step()
        step(lambda: (inside.set(), ended.wait(20)))
        monkeypatch.setenv(SWITCH, "changed")
        seen.append(settled.answers() is table)
    seen, table = [], settled.answers()
    one = threading.Thread(target=first)
    one.start()
    two = threading.Thread(target=second)
    two.start()
    one.join(30), two.join(30)
    assert ended.is_set() and seen == [False], "a switch changed after both steps must be followed"
    assert settled.answers() is not table


def _array(address, nbytes=64):
    return types.SimpleNamespace(data=types.SimpleNamespace(ptr=address), nbytes=nbytes)


def test_a_stretch_is_issued_again_with_its_moving_inputs_where_they_are(monkeypatch):
    function = pytest.importorskip("cupy.cuda.function")

    class Said:
        def __init__(self, value):
            self.said = value
    monkeypatch.setattr(function, "CIntptr", Said)
    monkeypatch.setattr(settled, "_cupys", lambda kernel: True)
    seen, here, fixed = [], _array(1000), _array(5000)
    launches = settled.Launches([here])
    kernel = lambda grid, block, args: seen.append([getattr(getattr(a, "data", a), "ptr", getattr(a, "said", a))
                                                    for a in args])
    launches.launch(kernel, (1,), (1,), (here, _array(1016), fixed, 7))
    assert launches.again([here])
    assert launches.again([_array(3000)])
    assert seen[0] == [1000, 1016, 5000, 7]
    assert seen[2] == [3000, 3016, 5000, 7]
    assert not launches.again([_array(3000, nbytes=128)]) and len(seen) == 3


def test_a_kernel_wrapped_in_python_gets_its_words_as_they_are():
    """The lateral strips choose their grid by int(word); CuPy's own holder of a word has no int()."""
    pytest.importorskip("cupy.cuda.function")
    seen, args = [], (np.int32(3), _array(1000))
    wrapped = lambda grid, block, args: seen.append(int(args[0]))
    assert settled.words(wrapped, args) == args
    launches = settled.Launches()
    launches.launch(wrapped, (1,), (1,), args)
    assert seen == [3] and not launches.whole and not launches.rows


def test_a_table_on_the_card_pins_the_inputs_it_names(monkeypatch):
    pytest.importorskip("cupy.cuda.function")
    monkeypatch.setattr(settled, "_cupys", lambda kernel: True)
    seen, here, table = [], _array(1000), _array(9000)
    launches = settled.Launches([here])
    launches.launch(lambda *a: seen.append(a), (1,), (1,), (table,), keep=(table,), named=[1010])
    assert launches.again([here]) and len(seen) == 2
    assert not launches.again([_array(3000)]) and len(seen) == 2


def test_a_replaced_array_is_let_go_a_few_steps_later(_a_card):
    @settled.by_domain()
    def bind(state, cfg, dt):
        return (dt, state.u)
    class Array(np.ndarray):
        pass
    state, cfg = _State(), object()
    state.u = np.zeros(4).view(Array)
    for dt in (1.0, 2.0, 3.0):
        bind(state, cfg, dt)
    gone = weakref.ref(state.u)
    state.u = np.zeros(4).view(Array)
    for number in range(settled.IDLE + 1):
        bind(state, cfg, 4.0)
    bind(state, cfg, 5.0)
    gc.collect()
    assert gone() is None


def test_a_launch_that_kept_the_state_does_not_keep_it_alive_and_reads_it_as_it_is(_a_card):
    @settled.by_domain()
    def bind(state, cfg):
        return lambda: state.u
    state, cfg = _State(), object()
    launch = bind(state, cfg)
    state.u = np.zeros(5)
    assert launch() is state.u
    gone = weakref.ref(state)
    del state
    gc.collect()
    assert gone() is None


def test_a_binding_inside_a_binding_is_part_of_it(_a_card):
    calls = []

    @settled.by_domain()
    def inner(state, cfg):
        return state.u.ctypes.data

    @settled.by_domain()
    def outer(state, cfg):
        calls.append(1)
        return inner(state, cfg)
    state, cfg = _State(), object()
    outer(state, cfg), outer(state, cfg)
    state.u = np.zeros(5)
    assert outer(state, cfg) == state.u.ctypes.data
    assert len(calls) == 2

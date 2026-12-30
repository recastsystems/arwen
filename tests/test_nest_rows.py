"""A nest's forcing and feedback copy straight between the stores and the card, word for word as through memory."""
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.core import nest_rows
from gpuwm.core.nest_interp import copy_fcn, copy_fcni, copy_fcnm, register_nest
from gpuwm.core.nest_operands import NestWindowSource


def test_without_a_card_a_transaction_opens_no_copies(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(ndarray=np.ndarray))
    assert nest_rows.Rows.open() is None


def _rows_over(monkeypatch, *owners):
    said = []
    runtime = SimpleNamespace(memcpyAsync=lambda *_: said.append("copy"))
    rows = nest_rows.Rows.__new__(nest_rows.Rows)
    rows._runtime, rows._queue = runtime, 0
    rows.stream = SimpleNamespace(synchronize=lambda: said.append("wait"))
    rows.under_way = False
    rows._over(owners)
    return rows, said


def test_a_store_is_told_of_the_copies_under_way_once_and_again_after_it_was_taken(monkeypatch):
    class Run:
        _callers_copies = told = 0

        def copies_behind(self):
            self._callers_copies, self.told = True, self.told + 1
    first, second = Run(), Run()
    rows, said = _rows_over(monkeypatch, SimpleNamespace(tiled_run=first), None, SimpleNamespace(tiled_run=second))
    for _ in range(3):
        rows._issue(1, 2, 3, [], 0)
    rows.together()
    assert (first.told, second.told, said) == (1, 1, ["copy"] * 3)
    first._callers_copies = False                     # somebody took the store, and waited
    rows._issue(1, 2, 3, [], 0)
    assert (first.told, second.told) == (2, 1)


def test_copies_of_a_store_that_cannot_be_told_are_waited_for_group_by_group(monkeypatch):
    told = SimpleNamespace(tiled_run=SimpleNamespace(copies_behind=lambda: None, _callers_copies=True))
    rows, said = _rows_over(monkeypatch, told, SimpleNamespace(tiled_run=SimpleNamespace(ranked=True)))
    rows.together()
    rows._issue(1, 2, 3, [], 0)
    rows.together()
    rows.together()
    assert said == ["copy", "wait"]


def test_a_reader_of_the_state_itself_waits_for_the_copies_under_way():
    from gpuwm.core.streamed_state import CanonicalStoreState
    template = SimpleNamespace(qv=np.zeros((2, 3, 4), np.float32), p_top=5.0)
    store = {"state/qv": np.ones((2, 3, 4), np.float32)}
    state = CanonicalStoreState(template, SimpleNamespace(nx=4, ny=3, nz=2), store=store, geography={}, scalars={},
                                inventory={"state/qv": template.qv}, geography_inventory={})
    waited = []
    run = SimpleNamespace(landed=lambda: waited.append(1))
    state.read_behind(run)
    state.read_behind(run)
    assert state.p_top == 5.0 and not waited
    assert state.qv is store["state/qv"] and waited == [1]


def _tiled_run(**members):
    """A run of windows with its doors, and what it was asked."""
    from tilestream.driver import TiledRun
    run, said = TiledRun.__new__(TiledRun), []
    vars(run).update(dict(_home={"state/qv": np.zeros((2, 3, 4), np.float32)}, _pending=True, _domain_words=None,
                          _streams=[], _copy_in=None, _copy_out=None, _device_id=0, _pending_checks=None), **members)
    run.drain = lambda: said.append("drain")
    run._settle = lambda: said.append("settle")
    return run, said


def test_a_store_is_not_taken_in_the_queue_where_the_processor_has_work_with_it_first():
    for members in ({"_card": object()}, {"_domain_words": object()}, {"_whole_values": object()},
                    {"inventory_fn": SimpleNamespace(settle=lambda wait: None)}):
        run, said = _tiled_run(**members)
        assert run.store_in_queue(written=True) is None and not said
    run, said = _tiled_run(_pending=False)                       # nothing under way: nothing to put into the queue
    assert run.store_in_queue(written=False) is run._home and not said


def test_the_processor_waits_before_it_computes_with_a_store_taken_in_the_queue():
    run, said = _tiled_run(_pending=False)
    owner = SimpleNamespace(tiled_run=run, store={}, read_store=dict, _geography={}, template_state=SimpleNamespace())
    source = NestWindowSource(SimpleNamespace(_streamed_domain=owner), read_only=True)
    source.rows = SimpleNamespace(reaches=lambda array: False, finish=lambda: said.append("finish"))
    assert source.store is run._home and not said
    source.at_rest()
    assert said == ["drain"]
    again = source.again()                                        # the next part of the transaction waits the same way
    assert again.store is run._home
    again.at_rest()
    assert said == ["drain", "drain"]
    plain = NestWindowSource(SimpleNamespace(_streamed_domain=owner))
    assert plain.store is owner.store                             # no direct copies: the door that waits
    plain.at_rest()
    assert said == ["drain", "drain"]


def test_a_feedback_and_a_forcing_ask_nothing_of_the_state_that_waits_for_its_fields(monkeypatch):
    """Which species there are, and whether the nest runs radiation of its own, is no reason to wait for the store."""
    from gpuwm.core import cam_ozone, streaming
    from gpuwm.core.nest import NestCoupler
    from gpuwm.core.streamed_state import CanonicalStoreState
    from test_nest_coupler import _nodes

    def refuse():
        raise AssertionError("a wait for the whole step")

    parent, child = _nodes()
    template = child.state
    store = {f"state/{name}": value.copy() for name, value in vars(template).items()
             if isinstance(value, np.ndarray) and value.ndim >= 2}
    child.state = CanonicalStoreState(template, SimpleNamespace(nx=4, ny=3, nz=2), store=store, geography={}, scalars={},
                                      inventory={key: getattr(template, key[6:]) for key in store}, geography_inventory={})
    child.state.read_behind(SimpleNamespace(landed=refuse))
    child.clock.ticks = parent.clock.ticks
    coupler = NestCoupler(child, feedback=1, smooth_option=0)
    monkeypatch.setattr(coupler, "_surface_feedback_plan", lambda: ())
    out = SimpleNamespace()
    coupler.feedback_prepare(child, out)
    assert {"mu", "u", "v", "t", "w"} <= set(out.payload["kinds"])

    owner = SimpleNamespace(mode=cam_ozone.ROUTING_PARENT_INTERPOLATED)
    driver = SimpleNamespace(cam_ozone=owner, call_counts={})
    registration = object()
    monkeypatch.setattr(streaming, "domain_call_counts", lambda *_: {"cam_ozone": 1})
    monkeypatch.setattr(streaming, "domain_store", lambda _state: None)
    owner._transferred = (("produced", 1), registration, None, 0)

    class Above:
        cam_ozone = SimpleNamespace(mode="own")
        o3rad = property(lambda self: refuse())
    node = SimpleNamespace(state=SimpleNamespace(physics=driver),
                           parent=SimpleNamespace(state=SimpleNamespace(physics=Above())))
    assert cam_ozone.transfer_parent_ozone(node, registration) == 0
    assert driver.call_counts["cam_ozone"] == 2


def _pinned(value, pitched=False):
    """``value`` in page-locked memory, its rows end to end or as a store in tiles lays them."""
    from tilestream import gather, host_rows
    shape = value.shape
    if pitched and value.ndim >= 2:
        backing = gather.pinned_empty((*shape[:-1], -(-shape[-1] // 32) * 32), value.dtype)
        backing[...] = 7
        out = host_rows.logical(backing, shape)
    else:
        out = gather.pinned_empty(shape, value.dtype)
    out[...] = value
    return out


@pytest.mark.gpu
@pytest.mark.parametrize("pitched", [False, True])
def test_every_window_goes_up_and_down_as_it_is(pitched):
    import cupy as cp
    rng = np.random.default_rng(5)
    for shape in ((40, 300), (6, 40, 300), (6, 41, 301), (2, 3, 40, 300), (1, 40, 300), (6, 1, 300)):
        host = _pinned(rng.normal(size=shape).astype(np.float32), pitched)
        ny, nx = shape[-2:]
        for window in ((slice(0, ny), slice(0, nx)), (slice(0, ny), slice(0, 5)), (slice(0, ny), slice(3, nx - 3)),
                       (slice(0, 1), slice(0, nx)), (slice(ny // 2, ny), slice(nx - 7, nx))):
            rows = nest_rows.Rows.open()
            assert rows.reaches(host)
            view = host[(...,) + window]
            up = cp.empty(view.shape, np.float32)
            rows.window(up, host, window)
            rows.finish()
            np.testing.assert_array_equal(cp.asnumpy(up), view)
            before = host.copy()
            rows.copy(host[(...,) + window], up * 2)
            rows.finish()
            before[(...,) + window] *= 2
            np.testing.assert_array_equal(host, before)


@pytest.mark.gpu
def test_a_long_transaction_keeps_the_order_of_its_queue():
    """A room is written over again and again while its earlier words are still on their way down."""
    import cupy as cp
    host = _pinned(np.zeros((40, 200, 320), np.float32))
    room = nest_rows.Room(cp.empty((40 * 200 * 320,), np.float32))
    rows = nest_rows.Rows.open()
    downs = [_pinned(np.zeros((40, 200, 320), np.float32)) for _ in range(12)]
    host[...] = np.arange(host.size, dtype=np.float32).reshape(host.shape)
    for index, down in enumerate(downs):
        room.clear()
        held = room.take(host.shape, np.float32)
        rows.copy(held, host)
        held += np.float32(index)
        rows.copy(down, held)
    rows.finish()
    for index, down in enumerate(downs):
        np.testing.assert_array_equal(down, host + np.float32(index))


@pytest.mark.gpu
@pytest.mark.parametrize("ratio", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("stagger", ["", "x", "y"])
@pytest.mark.parametrize("room", ["whole", "small"])
def test_fields_restricted_together_have_the_words_of_each_alone(ratio, stagger, room):
    import cupy as cp
    reg = register_nest(nri=ratio, nrj=ratio, i_parent_start=7, j_parent_start=8, child_nx=60, child_ny=60,
                        parent_nx=80, parent_ny=80, stagger=stagger, wrapper="bdy")
    rng = np.random.default_rng(77)
    kinds = [("average", np.float32, (3,)), ("average", np.float32, ()), ("pick", np.float32, (9,)),
             ("pick", np.float32, ()), ("pick", np.int32, ()), ("pick", np.int64, (2,)), ("average", np.float32, (4,)),
             ("average", np.float64, ())]
    fields, want = [], []
    for index, (how, dtype, lead) in enumerate(kinds):
        make = lambda ny, nx: (rng.normal(size=(*lead, ny, nx)) * 1000).astype(dtype)
        target, child = make(reg.nyp, reg.nxp), make(reg.nyc, reg.nxc)
        expected = target
        if dtype != np.float64:
            kernel = copy_fcn if how == "average" else copy_fcnm if dtype == np.float32 else copy_fcni
            expected = cp.asnumpy(kernel(cp.asarray(target), cp.asarray(child), reg, spec_zone=1))
        want.append(expected)
        # One of the parents and one of the children live on the card, as a domain that is not in tiles.
        fields.append((how == "average", cp.asarray(target) if index == 1 else _pinned(target, pitched=index % 2),
                       cp.asarray(child) if index == 2 else _pinned(child, pitched=index % 2), None))
    size = 4 * 9 * 61 * 96 if room == "whole" else 4 * 9 * 96 * 2 * ratio + 256
    rows = nest_rows.Rows.open()
    left = nest_rows.restrict(rows, reg, fields, spec_zone=1, child_room=nest_rows.Room(cp.empty((size,), np.uint8)),
                              parent_room=nest_rows.Room(cp.empty((size,), np.uint8)))
    rows.finish()
    assert [field is fields[-1] for field in left] == [True]          # no kernel averages float64
    for (_, target, _, _), expected in zip(fields[:-1], want):
        np.testing.assert_array_equal(cp.asnumpy(target) if not isinstance(target, np.ndarray) else target, expected)


@pytest.mark.gpu
def test_a_field_the_card_cannot_reach_is_left_to_the_caller():
    import cupy as cp
    reg = register_nest(nri=3, nrj=3, i_parent_start=7, j_parent_start=8, child_nx=60, child_ny=60,
                        parent_nx=80, parent_ny=80, stagger="", wrapper="bdy")
    child, target = np.ones((60, 60), np.float32), np.zeros((80, 80), np.float32)
    fields = [(True, _pinned(target), child, None), (True, target, _pinned(child), None)]
    room = lambda: nest_rows.Room(cp.empty((60 * 60 * 4,), np.float32))
    left = nest_rows.restrict(nest_rows.Rows.open(), reg, fields, spec_zone=1, child_room=room(), parent_room=room())
    assert left == fields and not target.any()


def _pinned_facade(state, pitched):
    from test_nest_bounded_operands import _host_facade
    facade = _host_facade(state)
    owner = facade._streamed_domain
    for held in (owner.store, owner._geography):
        for name, value in held.items():
            held[name] = _pinned(value, pitched)
    for key, value in owner.store.items():
        setattr(facade, key.split("/", 1)[1], value)
    return facade


@pytest.mark.gpu
@pytest.mark.parametrize("pitched", [False, True])
@pytest.mark.parametrize("smooth_option", [0, 1, 2])
@pytest.mark.parametrize("parent_in_tiles, child_in_tiles", [(True, True), (True, False), (False, True)])
def test_a_forcing_and_a_feedback_by_direct_copies_are_the_resident_ones(
        monkeypatch, parent_in_tiles, child_in_tiles, smooth_option, pitched):
    import cupy as cp
    from test_nest_coupler import _DeviceState, _nodes
    from gpuwm.core.model import FeedbackScratch
    from gpuwm.core.nest import NestCoupler

    results, copies = [], []
    opened = nest_rows.Rows.open.__func__
    monkeypatch.setattr(nest_rows.Rows, "open", classmethod(
        lambda cls, *owners: copies.append(opened(cls, *owners)) or copies[-1]))
    for tiles in (False, True):
        parent, child = _nodes()
        rng = np.random.default_rng(703)
        for state in (parent.state, child.state):
            for name, value in vars(state).items():
                if isinstance(value, np.ndarray):
                    value += rng.normal(size=value.shape).astype(np.float32)
            ny, nx = state.mup.shape
            state.thb = np.broadcast_to(state.thb[:, None, None], (2, ny, nx)).copy()
            state.thb += rng.normal(size=state.thb.shape).astype(np.float32)
            from gpuwm.wrf_exact import ENABLED as wrf_exact
            if wrf_exact:
                state.thb.fill(300.)
        parent.state = (_pinned_facade(parent.state, pitched) if tiles and parent_in_tiles
                        else _DeviceState(parent.state, cp))
        child.state = (_pinned_facade(child.state, pitched) if tiles and child_in_tiles
                       else _DeviceState(child.state, cp))
        if tiles and child_in_tiles:
            slots = {}

            def scratch(shape, slot, dtype=None):
                if slot not in slots:
                    slots[slot] = cp.empty(shape, dtype=dtype or np.float32)
                return slots[slot]
            child.state.scratch = scratch
        coupler = NestCoupler(child, feedback=1, smooth_option=smooth_option)
        coupler.force(child)
        found = {f"{kind} {side} {index}": cp.asnumpy(value) for kind, sides in coupler._last_tables.items()
                 for side, pair in sides.items() for index, value in enumerate(pair)}
        child.clock.ticks = parent.clock.ticks
        coupler.feedback_prepare(child, FeedbackScratch())
        coupler.feedback_commit(child)
        cp.cuda.get_current_stream().synchronize()
        found.update({name: cp.asnumpy(getattr(parent.state, name))
                      for name in ("mup", "u", "v", "w", "thp", "php")})
        results.append(found)
    assert sum(rows.up_bytes + rows.down_bytes for rows in copies if rows is not None) > 0
    for name in results[0]:
        np.testing.assert_array_equal(results[0][name].view(np.uint32), results[1][name].view(np.uint32), err_msg=name)


@pytest.mark.gpu
def test_a_source_brings_up_and_writes_back_the_words_of_its_store():
    import cupy as cp
    rng = np.random.default_rng(3)
    names = {"qv": (5, 40, 300), "mup": (40, 300), "w": (6, 40, 300)}
    store = {f"state/{name}": _pinned(rng.normal(size=shape).astype(np.float32)) for name, shape in names.items()}
    owner = SimpleNamespace(store=store, _geography={"setup/thb": rng.normal(size=(5, 40, 300)).astype(np.float32)},
                            template_state=SimpleNamespace(c1h=np.ones(5, np.float32)))
    source = NestWindowSource(SimpleNamespace(_streamed_domain=owner))
    source.rows = nest_rows.Rows.open()
    window = (slice(2, 30), slice(4, 290))
    asked = [(name, window) for name in (*names, "thb", "c1h")]
    source.prepare(asked)
    for name, cut in asked:
        whole = source.array(name)
        np.testing.assert_array_equal(cp.asnumpy(source.device(name, cut)), whole[(...,) + cut] if whole.ndim > 1 else whole)
    source.forget()
    assert not source._batch
    before = store["state/qv"].copy()
    source.write("qv", window, source.device("qv", window) + np.float32(1))
    source.rows.finish()
    before[(...,) + window] += np.float32(1)
    np.testing.assert_array_equal(store["state/qv"], before)

"""The kernels' stack is on the card before the first step, once, as the plan counts it, and off it after the run."""
import inspect
import sys
from types import SimpleNamespace

import pytest

from gpuwm.core import kernel_stack, preflight, streaming

GIB = 1024 ** 3
CARD = preflight.DeviceLocalMemoryProfile("84 processors", 84, 1536, compile_platform=("120", "13.4.92"))


class CudaError(RuntimeError):
    def __init__(self, status):
        super().__init__(status)
        self.status = status


def _run(levels, scheme):
    from tilestream import autoplan
    return autoplan._config_for_rung(200, 160, levels, "full+mynn+noahmp", mp_physics=scheme)


@pytest.fixture
def card(monkeypatch):
    """A card that holds ``room`` bytes of stack a thread, and ``room_after`` once the pool gave its blocks back."""
    seen = SimpleNamespace(limits=[1024], freed=0, room=1 << 20, room_after=1 << 20, device=0, on=[], waited=[])

    def set_limit(which, value):
        assert which == 0
        if value > (seen.room_after if seen.freed else seen.room):
            raise CudaError(2)
        seen.limits.append(value)

    class Device:
        def __init__(self, number):
            self.number = number

        def __enter__(self):
            seen.on.append(self.number)

        def __exit__(self, *_):
            pass

    def free():
        seen.freed += 1
    runtime = SimpleNamespace(is_hip=False, CUDARuntimeError=CudaError, errorMemoryAllocation=2,
                              deviceGetLimit=lambda which: seen.limits[-1], deviceSetLimit=set_limit,
                              deviceSynchronize=lambda: seen.waited.append(seen.limits[-1]),
                              getDevice=lambda: seen.device)
    seen.runtime = runtime
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(
        cuda=SimpleNamespace(runtime=runtime, Device=Device, get_allocator=lambda: None,
                             set_allocator=lambda malloc: None),
        get_default_memory_pool=lambda: SimpleNamespace(free_all_blocks=free)))
    monkeypatch.setattr(preflight, "live_device_local_memory_profile", lambda: CARD)
    return seen


@pytest.mark.parametrize("scheme,levels", ((8, 49), (8, 100), (8, 129), (18, 100), (18, 129), (18, 300), (2, 49)))
def test_what_is_placed_is_what_the_plan_counts(monkeypatch, scheme, levels):
    from datetime import datetime
    from gpuwm.experiment import experiment_from_run_config
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    run = _run(levels, scheme)
    planned = preflight.kernel_local_memory_bytes(experiment_from_run_config(run, datetime(2000, 1, 1)), profile=CARD)
    placed = CARD.reservation_bytes(kernel_stack.widest_frame((run, run), CARD))
    assert 0 <= placed - planned < CARD.resident_thread_capacity and planned > 0
    assert kernel_stack.widest_frame((), CARD) == 0
    from dataclasses import replace
    from gpuwm.core.gfl_lanes import stack_bytes
    lanes = replace(run, cu_physics=3, cu_gf_version="gfl_873b414")
    assert kernel_stack.widest_frame((lanes,), CARD) == max(stack_bytes(CARD), kernel_stack.widest_frame((run,), CARD))


def test_the_largest_stack_is_placed_once_and_given_back(monkeypatch, card):
    monkeypatch.setattr(kernel_stack, "widest_frame", lambda cfgs, profile: max(cfgs, default=0))
    assert streaming.place_kernel_stack((9000,)) == 0 and card.limits == [1024]     # no run: nobody would take it back
    with pytest.raises(ArithmeticError), streaming.tile_pool_scope():
        assert streaming.place_kernel_stack(iter((900, 1000))) == 0 and card.limits == [1024]
        assert streaming.place_kernel_stack(iter((5000, 9000))) == 9000 == card.limits[-1]
        assert streaming.place_kernel_stack((8000,)) == 0       # smaller than what is there
        assert streaming.place_kernel_stack((9500,)) == 9500    # a larger one later in the run
        raise ArithmeticError
    assert card.limits == [1024, 9000, 9500, 9000, 1024] and not card.freed and card.on == [0, 0]
    card.on.clear()
    with streaming.tile_pool_scope():       # tiles or slabs over several cards: each card has its own, once
        streaming.settle_tile_pool(7000, cards=(2, 3, 2))
        assert card.on == [2, 3]
    tiles = inspect.getsource(streaming.make_stepper)
    assert tiles.index("settle_tile_pool(cfg, cards=") < tiles.index("streamed = build(")


def test_a_full_card_gives_its_unused_blocks_first_and_never_ends_the_run(monkeypatch, card):
    monkeypatch.setattr(kernel_stack, "widest_frame", lambda cfgs, profile: max(cfgs))
    card.room, card.room_after = 5000, 9000
    assert kernel_stack.place((4000,)) == 4000 and card.freed == 0
    assert kernel_stack.place((8000,)) == 8000 and card.freed == 1
    assert kernel_stack.place((9999,)) == 0 and card.limits[-1] == 8000
    assert kernel_stack.held_bytes() == CARD.reservation_bytes(8000) > 0
    card.runtime.deviceSetLimit = lambda *_: (_ for _ in ()).throw(CudaError(999))
    with pytest.raises(CudaError):
        kernel_stack.place((9999,))


def test_the_end_of_one_run_leaves_a_larger_stack_of_another(monkeypatch, card):
    monkeypatch.setattr(kernel_stack, "widest_frame", lambda cfgs, profile: max(cfgs))
    ends = []
    assert kernel_stack.place((5000,), at_exit=ends.append) == 5000 and kernel_stack.place((9000,), at_exit=ends.append) == 9000
    ends[0]()
    assert card.limits[-1] == 9000
    ends[1]()
    assert card.limits[-1] == 5000


def test_a_stack_the_driver_rounds_is_given_back_too(monkeypatch, card):
    """3,528 bytes a thread read 3,536, and the run left them on the card."""
    monkeypatch.setattr(kernel_stack, "widest_frame", lambda cfgs, profile: max(cfgs))
    as_told = card.runtime.deviceSetLimit
    card.runtime.deviceSetLimit = lambda which, value: as_told(which, -(-value // 16) * 16)
    with streaming.tile_pool_scope():
        assert streaming.place_kernel_stack((3528,)) == 3528 and card.limits[-1] == 3536
        assert streaming.place_kernel_stack((3528,)) == 0 and streaming.place_kernel_stack((3540,)) == 3540
    assert card.limits == [1024, 3536, 3552, 3536, 1024]


def test_the_stack_is_lent_to_the_process_that_records_a_step(monkeypatch, card):
    monkeypatch.setattr(kernel_stack, "widest_frame", lambda cfgs, profile: max(cfgs))
    with kernel_stack.lent():
        assert card.limits == [1024]            # nothing is set, nothing is lent
    with streaming.tile_pool_scope():
        streaming.place_kernel_stack((9000,))
        with pytest.raises(ArithmeticError), kernel_stack.lent():
            assert card.limits[-1] == 1024 and kernel_stack.held_bytes() == 0
            raise ArithmeticError
        assert card.limits[-1] == 9000
        with kernel_stack.lent():
            card.room = card.room_after = 5000  # somebody took the room: the launch that needs it says so
        assert card.limits[-1] == 1024
    source = inspect.getsource(streaming)
    assert source.count("step_record.make(cfg, decision.budget_bytes)") == 1
    assert "with lent():            # the recording is a process of its own, with a stack of its own\n" \
           "                    row, why = step_record.make(cfg, decision.budget_bytes)" in source


def test_every_change_waits_for_the_work_on_the_card(monkeypatch, card):
    monkeypatch.setattr(kernel_stack, "widest_frame", lambda cfgs, profile: max(cfgs))
    with streaming.tile_pool_scope():
        streaming.place_kernel_stack((9000,))
        with kernel_stack.lent():
            pass
    assert card.limits == [1024, 9000, 1024, 9000, 1024] and card.waited == card.limits[:-1]


def test_members_that_step_side_by_side_never_touch_the_stack(monkeypatch, card):
    """Each member set its own at its start and took it off at its end, under the kernels of the others."""
    from gpuwm.ensemble import member_stream
    from gpuwm.core import card_room, gfl_873b414
    heap = []
    monkeypatch.setattr(kernel_stack, "widest_frame", lambda cfgs, profile: max(cfgs))
    monkeypatch.setattr(card_room, "spill_heap_bytes", lambda cfgs: 7216 in cfgs)
    monkeypatch.setattr(gfl_873b414, "_spill_heap", lambda: heap.append(card.limits[-1]))
    with kernel_stack.for_all((0,), (1000,)):
        assert card.limits == [1024] and not heap
    with kernel_stack.for_all((0, 0), (4528, 9232, 7216)):
        assert heap == [9232]
        assert card.limits == [1024, 9232] and kernel_stack._FOR_ALL == {0: 1}
        for own in (4528, 9232, 9999):
            with streaming.tile_pool_scope():
                assert streaming.place_kernel_stack((own,)) == 0
                with kernel_stack.lent():               # a member that records a step keeps the stack of the others
                    assert card.limits == [1024, 9232]
        assert card.limits == [1024, 9232]
    assert card.limits == [1024, 9232, 1024] and not any(kernel_stack._FOR_ALL.values())

    # members of a route that sets nothing for them all: the driver grows the stack
    monkeypatch.setitem(member_stream._RUNNING, 0, [object()])
    with streaming.tile_pool_scope():
        assert streaming.place_kernel_stack((9000,)) == 0
    assert card.limits == [1024, 9232, 1024]


def test_a_run_that_ends_beside_members_leaves_them_the_stack(monkeypatch, card):
    from gpuwm.ensemble import member_stream
    monkeypatch.setattr(kernel_stack, "widest_frame", lambda cfgs, profile: max(cfgs))
    with streaming.tile_pool_scope():
        streaming.place_kernel_stack((9000,))
        monkeypatch.setitem(member_stream._RUNNING, 0, [object()])
    assert card.limits == [1024, 9000]


def test_an_ensemble_sets_the_stack_of_all_its_members_before_the_first(card):
    from gpuwm.ensemble import les_batch, production
    source = inspect.getsource(production.PreparedEnsembleSession._run_prepared)
    placed = source.index("held.enter_context(for_all(")
    assert source.index("arwen_plus.settle_members(") < placed < source.index("first_result = automatic(")
    assert placed < source.index("execute_member_packing, packing, execute")
    source = inspect.getsource(les_batch.run_batch)
    assert source.index("with for_all((device_id,)") < source.index("pool.submit(")
    with kernel_stack.for_all((), (9000,)), kernel_stack.for_all((0,), ()), kernel_stack.for_all((0,), (1,), array_module=object()):
        assert card.limits == [1024]


def test_without_a_card_nothing_is_asked(monkeypatch, card):
    card.runtime.deviceGetLimit = lambda which: (_ for _ in ()).throw(CudaError(100))
    monkeypatch.setattr(preflight, "live_device_local_memory_profile", lambda: pytest.fail("asked for a profile"))
    assert kernel_stack.place(("run",)) == 0
    card.runtime.is_hip = True
    assert kernel_stack.place(("run",)) == 0


def test_every_road_places_it_before_the_first_step(monkeypatch):
    asked = []
    monkeypatch.setattr(streaming, "place_kernel_stack", lambda cfgs, cards=(): asked.append(list(cfgs)))
    monkeypatch.setattr("gpuwm.core.storm_start.report_resident", lambda *a: None)
    from gpuwm.core.dycore import step
    assert streaming.make_stepper(None, "whole", decision=streaming.StreamingDecision(False, "whole")) is step
    assert streaming.settle_tile_pool("tiles") is None and asked == [["whole"], ["tiles"]]
    nodes = [SimpleNamespace(cfg=SimpleNamespace(run=name, tiles=None, grid_id=i)) for i, name in enumerate("ab", 1)]
    model = SimpleNamespace(walk_parent_first=lambda: iter(nodes))
    with streaming.tile_pool_scope():
        assert streaming.steppers_for_tree(model) == {}
    assert asked[2:] == [["a", "b"]]                            # all grids of a tree at once, a later start among them
    from gpuwm import offline_child_run
    from tilestream import ranks
    door = inspect.getsource(offline_child_run)       # the build that follows leaves the stack its share of the plan
    assert door.index("streaming.settle_tile_pool(cfg)") < door.index("planned - kernel_stack.held_bytes()")
    source = inspect.getsource(ranks.RankedRun.__init__)
    assert source.index("streaming.place_kernel_stack((cfg,), self.devices)") < source.index("target=self._worker")
    tree = inspect.getsource(streaming.steppers_for_tree)
    assert tree.index("decide_tree(") < tree.rindex("    place_stack()\n") < tree.index("make_stepper(")   # after the plan, before the build


def test_a_domain_loaded_straight_into_main_memory_and_the_door_that_loads_it(monkeypatch):
    """Neither passes make_stepper or steppers_for_tree: three nested domains in tiles had no stack on the card, and
    the reflectivity of the first frame found no room for its own."""
    from gpuwm import prepared_domain_tree_forecast as door
    asked = []
    monkeypatch.setattr(kernel_stack, "place", lambda cfgs, *, at_exit: asked.append(list(cfgs)) or 9216)
    monkeypatch.setattr(streaming, "store_domain_builder", lambda *a, **k: lambda *b: SimpleNamespace())
    node = SimpleNamespace(cfg=SimpleNamespace(run="nest"), clock=None)
    with streaming.tile_pool_scope():
        streaming.store_windows(node, None, None)
    assert asked == [["nest"]]
    source = inspect.getsource(door)
    place = source.index("streaming.place_kernel_stack(dc.run for dc in exp.domains if dc.grid_id not in split_ids)")
    assert source.rindex("cold_tree = decide_tiles()") < source.index("lone_tiles = streaming.admit_lone_tiles(") < place
    assert place < source.index("arena = build_shared_scratch_arena(resident_domains, exp.domains)")
    # The two roads of the door between them: one of the two always places it.
    assert "    if initialization is None or store_direct:\n" in source[place - 700:place]
    assert ("    if not store_direct and (initialization is not None or host_tiles is not None):\n"
            in source[place:source.index("streaming.steppers_for_tree(", place)])


def _radiation(monkeypatch, *, width, fits, room, unused, limit=0, explicit=None, recorded=False):
    """Calls of the wrapped adapter method, each at the width the real chooser gives, on a card with ``room`` bytes free."""
    from gpuwm.core import rrtmg_legacy
    freed, calls = [], []

    class Full(Exception):
        pass
    pool = SimpleNamespace(free_all_blocks=lambda: freed.append(len(calls)), free_bytes=lambda: unused,
                           total_bytes=lambda: 4, get_limit=lambda: limit)
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(
        get_default_memory_pool=lambda: pool,
        cuda=SimpleNamespace(memory=SimpleNamespace(OutOfMemoryError=Full), get_current_stream=lambda: SimpleNamespace(
                                 ptr=7, is_capturing=lambda: recorded),
                             runtime=SimpleNamespace(memGetInfo=lambda: (room, 99)))))
    monkeypatch.setattr(rrtmg_legacy, "_cuda_sw", lambda tables: SimpleNamespace(release_scratch=lambda: None))
    monkeypatch.setattr(rrtmg_legacy._lw, "LW_BATCH_COLUMN_CHUNK", 1024)
    real = rrtmg_legacy.RRTMGLegacyRadiation

    def method(self, *, cfg):
        chosen = real._wide_chunk(self, 40000, 129, 5000., 40000) if self.learned_width["most"] else width
        self._width = chosen or 1024
        calls.append(self._width)
        if self._width > fits(len(calls)):
            raise Full
        return cfg
    engine = type("Engine", (), dict(_width=0, _first_call_made=False, _widest_call=0, _full_width=0, _sw_tables=None, shortwave=True,
                                     column_chunk=explicit, _narrow_chunk=lambda self, *a: None,
                                     __call__=rrtmg_legacy._with_a_width_that_fits(method)))()
    return engine, calls, freed, Full


def test_the_first_calls_blocks_go_back_once_where_a_second_call_has_no_room_beside_them(monkeypatch):
    for room, unused, limit, back in ((5, 6, 0, [1]), (6, 6, 0, []), (50, 6, 9, [1]), (50, 6, 10, [])):
        engine, calls, freed, _ = _radiation(monkeypatch, width=4096, fits=lambda n: 9999, room=room, unused=unused, limit=limit)
        assert [engine(cfg=n) for n in range(3)] == [0, 1, 2] and calls == [4096] * 3 and freed == back


def test_a_call_without_room_is_made_again_in_fewer_columns(monkeypatch, capsys):
    engine, calls, freed, Full = _radiation(monkeypatch, width=4096, fits=lambda n: 4096 if n == 1 else 1024, room=50, unused=6)
    assert [engine(cfg=n) for n in range(4)] == [0, 1, 2, 3] and calls == [4096, 4096, 1024, 1024, 1024]
    said = capsys.readouterr().err.splitlines()
    assert freed == [2] and len(said) == 1 and "in 4096 columns at a time" in said[0] and "at most 1024" in said[0]
    # From one wave or a part of it down to the piece the plan counts, in one call, and the later calls keep to it.
    engine, calls, *_ = _radiation(monkeypatch, width=None, fits=lambda n: 256, room=50, unused=6)
    assert [engine(cfg=n) for n in range(2)] == [0, 1] and calls == [1024, 512, 256, 256]
    assert [line.split("at most ")[1].split(".")[0] for line in capsys.readouterr().err.splitlines()] == ["512", "256"]
    # No room for that piece either, a width somebody set, or a step being recorded, whose half-made call would be in
    # the recording: the caller hears of it.
    for width, explicit, recorded, seen in ((512, None, False, [512, 256]), (2048, 2048, False, [2048]),
                                            (4096, None, True, [4096])):
        engine, calls, freed, Full = _radiation(monkeypatch, width=width, fits=lambda n: 0, room=50, unused=6,
                                                explicit=explicit, recorded=recorded)
        with pytest.raises(Full):
            engine(cfg=0)
        assert calls == seen


def test_the_buffers_of_a_domain_in_tiles_learn_the_width_from_each_other():
    from gpuwm.core.radiation_composition import share_learned_width
    from tilestream import driver
    legacy = type("RRTMGLegacyRadiation", (), {})
    first, second, other = legacy(), legacy(), SimpleNamespace()
    share_learned_width([first, second, other, None])
    first.learned_width["most"] = 512
    assert second.learned_width == {"most": 512} and not hasattr(other, "learned_width")
    split = [SimpleNamespace(spectrum_adapters=(legacy(), other)), SimpleNamespace(spectrum_adapters=(legacy(), other))]
    share_learned_width(split)
    assert split[0].spectrum_adapters[0].learned_width is split[1].spectrum_adapters[0].learned_width
    assert split[0].spectrum_adapters[0].learned_width is not first.learned_width           # another domain's is its own
    assert "share_learned_width(" in inspect.getsource(driver.TiledRun.__init__)


@pytest.mark.gpu
def test_on_a_real_card_it_takes_what_the_plan_counts_and_no_launch_takes_more():
    cp = pytest.importorskip("cupy")
    from gpuwm.core.preflight import local_memory_profile_from_device
    runtime, profile, frame = cp.cuda.runtime, local_memory_profile_from_device(cp), 9216
    before = runtime.deviceGetLimit(0)
    out = cp.zeros(256, cp.float32)
    kernel = cp.RawKernel("""extern "C" __global__ void deep(int n, float *o) {
        volatile float a[%d]; for (int i = 0; i < n; ++i) a[i %% %d] = i; if (n > 0) o[0] = a[n %% %d]; }"""
                          % ((frame // 4 - 16,) * 3), "deep")
    free = lambda: (runtime.deviceSynchronize(), runtime.memGetInfo()[0])[1]
    margin, planned = 8 << 20, profile.reservation_bytes(frame) - profile.reservation_bytes(before)

    def once():
        start = free()
        runtime.deviceSetLimit(0, frame)
        placed = free()
        try:
            kernel((64,), (256,), (cp.int32(100), out))
            after = free()
        finally:
            runtime.deviceSetLimit(0, before)
        return start - placed - planned, after - placed, free() - start

    # The free memory is the card's, so another process that starts or ends in between is in it: once undisturbed is asked.
    for _ in range(6):
        seen = once()
        if max(map(abs, seen)) < margin:
            return
    raise AssertionError(f"off by {seen} bytes: the stack against the plan, the launch, and what was given back")


def test_a_call_made_again_first_gives_back_the_block_it_grew(monkeypatch, capsys):
    import numpy as np
    from gpuwm.core.transient_block import TransientBlock
    engine, calls, freed, _ = _radiation(monkeypatch, width=None, fits=lambda n: 512, room=50, unused=6)
    state = SimpleNamespace(_transient_block=TransientBlock(np))
    block, seen = state._transient_block, []
    real = type(engine).__call__.__wrapped__

    def method(self, *, cfg, state):
        width = min(self.learned_width["most"] or 1024, 1024)
        lease = block.lease("rrtmg_sw_window", need=width << 12)
        try:
            return real(self, cfg=cfg)
        finally:
            seen.append((width, block.capacity >> 12))
            lease.close()
    from gpuwm.core import rrtmg_legacy
    type(engine).__call__ = rrtmg_legacy._with_a_width_that_fits(method)
    assert engine(cfg=1, state=state) == 1 and seen == [(1024, 1024), (512, 512)]
    # Another buffer of the domain found no room for that width: this one's block follows before its next call.
    engine.learned_width["most"] = 256
    assert engine(cfg=2, state=state) == 2 and seen[2:] == [(256, 256)]
    capsys.readouterr()


def test_a_call_narrower_than_a_wave_keeps_nothing_of_the_block(monkeypatch):
    import numpy as np
    from gpuwm.core.transient_block import TransientBlock
    for wave, kept in ((512, 512), (4096, 0)):
        engine, *_ = _radiation(monkeypatch, width=512, fits=lambda n: 9999, room=50, unused=6)
        block = TransientBlock(np)
        real = type(engine).__call__.__wrapped__

        def method(self, *, cfg, state, real=real, wave=wave):
            block.lease("rrtmg_sw_window", need=512 << 12).close()
            self._full_width = wave
            return real(self, cfg=cfg)
        from gpuwm.core import rrtmg_legacy
        type(engine).__call__ = rrtmg_legacy._with_a_width_that_fits(method)
        assert engine(cfg=1, state=SimpleNamespace(_transient_block=block)) == 1 and block.capacity >> 12 == kept


def test_the_first_call_of_a_deep_column_leaves_no_unused_blocks(monkeypatch):
    """The step's lasting arrays were cut from them, and the next call asked the card for its memory again."""
    import numpy as np
    from gpuwm.core import rrtmg_legacy
    from gpuwm.core.transient_block import TransientBlock
    for grows, given_back in ((True, []), (False, [1])):
        engine, _, freed, _ = _radiation(monkeypatch, width=512, fits=lambda n: 9999, room=50, unused=6)
        block = TransientBlock(np)
        block.radiation_may_grow(grows)
        real = type(engine).__call__.__wrapped__
        type(engine).__call__ = rrtmg_legacy._with_a_width_that_fits(lambda self, *, cfg, state, real=real: real(self, cfg=cfg))
        for _ in range(2):
            engine(cfg=1, state=SimpleNamespace(_transient_block=block))
        assert freed == given_back


def test_every_call_of_a_deep_column_leaves_the_driver_room(monkeypatch):
    """5 MiB were free beside 3,587 unused in the pool, and the next stream, made outside it, ended the run."""
    import numpy as np
    from gpuwm.core import rrtmg_legacy
    need = rrtmg_legacy.DRIVER_ROOM_BYTES
    for levels, room, unused, recorded, back in (
            (200, 5, 6, False, [1, 2, 3]), (108, need - 1, 6, False, [1, 2, 3]), (200, need, 6, False, []),
            (200, need, need + 1, False, [1, 2, 3]), (200, 5, 6, True, []),      # a step being recorded gives nothing back
            (107, 5, 6, False, [1]), (107, 6, 6, False, [])):
        engine, _, freed, _ = _radiation(monkeypatch, width=512, fits=lambda n: 9999, room=room, unused=unused, recorded=recorded)
        real = type(engine).__call__.__wrapped__
        type(engine).__call__ = rrtmg_legacy._with_a_width_that_fits(lambda self, *, cfg, state, real=real: real(self, cfg=cfg))
        state = SimpleNamespace(p=np.empty((levels, 1, 1)))
        assert [engine(cfg=n, state=state) for n in range(3)] == [0, 1, 2] and freed == back


def test_a_call_without_room_beside_the_block_has_the_blocks_room_first(monkeypatch, capsys):
    """MYNN's 9 units and 7 of the call's own in a card of 12: the call works alone, at the width it had."""
    import numpy as np
    from gpuwm.core import rrtmg_legacy
    from gpuwm.core.transient_block import TransientBlock
    for keeps, seen, said in ((False, [(256, 9), (256, 0), (256, 0)], 0), (True, [(256, 9)], None)):
        engine, _, _, Full = _radiation(monkeypatch, width=None, fits=lambda n: 9999, room=50, unused=6)
        block, calls = TransientBlock(np), []
        block.lease("mynn_pbl", need=9 << 20).close()
        block.keeps_views = keeps

        def method(self, *, cfg, state):
            self._width = 256
            calls.append((256, block.capacity >> 20))
            if (block.capacity >> 20) + 7 > 12:
                raise Full
            block.lease("rrtmg_sw_window", need=3 << 20).close()
            return cfg
        type(engine).__call__ = rrtmg_legacy._with_a_width_that_fits(method)
        state = SimpleNamespace(_transient_block=block)
        if said is None:
            with pytest.raises(Full):
                engine(cfg=1, state=state)
        else:
            assert engine(cfg=1, state=state) == 1
            block.lease("mynn_pbl", need=9 << 20).close()
            assert block.capacity >> 20 == 9            # The boundary layer has its room again in the next step.
            assert engine(cfg=2, state=state) == 2
            block.lease("cumulus").close()
            assert block.capacity >> 20 == 9
            assert capsys.readouterr().err == ""
        assert calls == seen

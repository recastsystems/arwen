"""Members admitted to one card together: what they are charged, how they are split, and how they share the room."""
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest

from gpuwm.core.resident_admission import SharedCard, current_shared_card, shared_card
from gpuwm.ensemble.admission import EnsembleMemoryModel, MemoryComponent
from gpuwm.ensemble.execution import execute_concurrent_members, execute_member_packing
from gpuwm.ensemble.packing import CardBudget, pack_members
from gpuwm.ensemble import packing_policy as cohorts
from gpuwm.ensemble.packing_policy import (
    MemberPrice, cohort_bytes, equal_groups, pack_cohorts, plan_cohorts, width_candidates)

GB = 10 ** 9
#: The 406 x 270 x 49 ten-member recipe of 22 Dec 2026 on a 96 GB card, as gpuwm 3.0.18 prices it: seven MYNN
#: members, then two YSU ones and a Morrison one, and the envelope each was charged.
CARD = CardBudget(0, 100_850_270_208, 102_038_896_640)
WIDE, NARROW = 98_304, 54_810


def _member(itemized):
    return MemberPrice(int(itemized * GB), int(0.12 * itemized * GB), int(2.1 * GB))


def _roster(width):
    mynn = 10.49 if width == WIDE else 8.73
    return [_member(mynn)] * 7 + [_member(8.55), _member(6.77), _member(6.43)]


def _envelope_packing(members=10, cards=(CARD,), envelope=15_871_032_005, cap=None):
    model = EnsembleMemoryModel((MemoryComponent("whole", "forecast", fixed_bytes=envelope, basis="envelope",
                                                 evidence="the dearest variant"),))
    return pack_members(members, cards, model, batched=False, concurrent_ordinary=True,
                        max_ordinary_members_per_device=cap)


def test_ten_members_that_fit_together_run_in_one_wave():
    fallback = _envelope_packing()
    assert [batch.members for batch in fallback.batches] == [6, 4]
    plan = plan_cohorts(fallback, cards=(CARD,), member_prices=lambda device, width: _roster(width),
                        once_bytes={0: 86 * 10 ** 6}, widths=(NARROW,))
    assert plan.packing.waves == 1 and plan.packing.batches[0].member_indices == tuple(range(10))
    assert plan.packing.batches[0].execution_mode == "ordinary_concurrent_members"
    assert plan.packing.batches[0].required_bytes <= CARD.available_bytes
    assert plan.mynn_width == NARROW
    assert plan.receipt["envelope_waves"] == 2 and plan.receipt["waves"] == 1


def test_a_cohort_pays_the_process_and_one_margin_once():
    rows = [_member(8), _member(6)]
    assert cohort_bytes(rows, once_bytes=5, each_bytes=7) == (
        rows[0].shared_bytes + 14 * GB + rows[0].margin_bytes + 5 + 14)
    assert cohort_bytes(()) == 0


def test_a_cohort_too_big_for_the_card_is_split_evenly_before_it_starts():
    card = CardBudget(0, 60 * GB, 62 * GB)
    plan = plan_cohorts(_envelope_packing(cards=(card,)), cards=(card,),
                        member_prices=lambda device, width: _roster(width), once_bytes={0: 0}, widths=(NARROW,))
    assert [batch.members for batch in plan.packing.batches] == [5, 5]
    assert all(batch.required_bytes <= card.available_bytes for batch in plan.packing.batches)


def test_members_that_do_not_fit_one_by_one_keep_the_envelope_packing():
    card = CardBudget(0, 9 * GB, 10 * GB)
    assert pack_cohorts(3, (card,), lambda device, positions: 10 * GB * len(positions)) is None


def test_the_widest_width_that_saves_a_wave_is_taken():
    tried = []
    def prices(device, width):
        tried.append(width)
        return [_member({40_000: 12, 30_000: 9, 20_000: 8}[width])] * 6
    card = CardBudget(0, 60 * GB, 62 * GB)
    plan = plan_cohorts(_envelope_packing(6, (card,)), cards=(card,), member_prices=prices, once_bytes={0: 0},
                        widths=(40_000, 30_000, 20_000))
    assert plan.packing.waves == 1 and plan.mynn_width == 30_000 and tried == [40_000, 30_000]


def test_an_asked_cap_bounds_the_cohort_and_its_waves_are_even():
    plan = plan_cohorts(_envelope_packing(cap=3), cards=(CARD,), member_prices=lambda device, width: _roster(width),
                        once_bytes={0: 0}, cap=3, widths=(NARROW,))
    assert [batch.members for batch in plan.packing.batches] == [3, 3, 2, 2]
    assert plan.packing.max_ordinary_members_per_device == 3


def test_a_packing_that_is_already_as_good_stays():
    fallback = _envelope_packing(3)
    assert plan_cohorts(fallback, cards=(CARD,), member_prices=lambda device, width: _roster(width)[:3],
                        once_bytes={0: 0}, widths=(NARROW,)) is None


def test_every_card_fills_before_a_second_wave():
    cards = (CARD, CardBudget(1, CARD.available_bytes, CARD.total_bytes))
    plan = plan_cohorts(_envelope_packing(26, cards), cards=cards, member_prices=lambda device, width: (
        _roster(width) * 3)[:26], once_bytes={0: 0, 1: 0}, widths=(NARROW,))
    assert plan.packing.waves == 2
    assert [(batch.wave, batch.device_id, batch.members) for batch in plan.packing.batches] == [
        (0, 0, 7), (0, 1, 7), (1, 0, 6), (1, 1, 6)]
    assert [member for batch in plan.packing.batches for member in batch.member_indices] == list(range(26))


@pytest.mark.parametrize("members, groups, sizes", [(10, 1, (10,)), (10, 2, (5, 5)), (10, 3, (4, 3, 3)),
                                                    (10, 4, (3, 3, 2, 2)), (3, 3, (1, 1, 1))])
def test_groups_differ_by_at_most_one(members, groups, sizes):
    assert equal_groups(members, groups) == sizes


def test_the_first_width_makes_the_calls_the_card_width_makes():
    from gpuwm.core.mynn_pbl_scratch import mynn_column_pieces
    columns = 406 * 270
    widths = width_candidates({columns}, WIDE)
    assert widths[0] == mynn_column_pieces(columns, WIDE) == NARROW
    assert widths[1:3] == (36_540, 27_405)
    assert all(width >= cohorts.NARROWEST_COHORT_WIDTH for width in widths)
    assert list(widths) == sorted(widths, reverse=True)
    # A nest of 40,000 columns under a 109,620-column root: one width serves both, the root's.
    assert width_candidates({columns, 40_000}, WIDE)[0] == NARROW
    assert width_candidates((), WIDE) == ()


def test_the_price_parts_add_up_to_the_envelope():
    from gpuwm.core.preflight import ENVELOPE_UNMODELLED_BYTES
    estimate = SimpleNamespace(subtotal_bytes=1000, alloc_estimate_bytes=1170, envelope_intercept_bytes=300,
                               peak_envelope_bytes=1170 + 300 + ENVELOPE_UNMODELLED_BYTES + 45)
    price = cohorts.member_price(estimate)
    assert price == MemberPrice(1045, 170, 300 + ENVELOPE_UNMODELLED_BYTES)
    assert cohort_bytes([price]) == estimate.peak_envelope_bytes


def test_a_cohort_member_is_not_refused_for_the_room_its_cohort_holds():
    from gpuwm.core.streaming import admit_resident_road
    machine = SimpleNamespace(vram_bytes=1)
    with shared_card(SharedCard(10, 90, 100, 1)):
        record = admit_resident_road(object(), None, machine=machine)
    assert record["fits"] is True and record["admitted_together"] == 10
    assert current_shared_card() is None


def test_every_wave_runs_at_the_priced_width_under_its_own_admission():
    from gpuwm.core import mynn_pbl_scratch as scratch
    card = CardBudget(0, 60 * GB, 62 * GB)
    plan = plan_cohorts(_envelope_packing(cards=(card,)), cards=(card,),
                        member_prices=lambda device, width: _roster(width), once_bytes={0: 0}, widths=(NARROW,))
    seen = []
    def member(single):
        seen.append((scratch.resolve_mynn_column_chunk(49), current_shared_card().forecasts))
        return {"status": "PASS"}
    @contextmanager
    def scope(**kwargs):
        yield SimpleNamespace(receipt=lambda: kwargs)
    results = plan.run(execute_member_packing, plan.packing,
                       lambda batch: execute_concurrent_members(batch, member, member_scope=scope))
    assert [batch.members for batch, _ in results] == [5, 5]
    assert seen == [(NARROW, 5)] * 10
    assert scratch._PINNED is None and current_shared_card() is None


def test_the_width_is_given_back_when_a_member_fails():
    from gpuwm.core import mynn_pbl_scratch as scratch
    plan = plan_cohorts(_envelope_packing(), cards=(CARD,), member_prices=lambda device, width: _roster(width),
                        once_bytes={0: 0}, widths=(NARROW,))
    def failing(packing, execute, **options):
        raise RuntimeError("member 3 failed")
    with pytest.raises(RuntimeError, match="member 3"):
        plan.run(failing, plan.packing, None)
    assert scratch._PINNED is None


def test_a_member_takes_only_its_share_of_the_spare_room():
    plan = plan_cohorts(_envelope_packing(), cards=(CARD,), member_prices=lambda device, width: _roster(width),
                        once_bytes={0: 0}, widths=(NARROW,))
    batch = plan.packing.batches[0]
    share = plan.shared_card(batch)
    assert share.forecasts == 10 and share.price_bytes == batch.required_bytes
    assert share.optional_bytes == (batch.available_bytes - batch.required_bytes) // 10


class OutOfMemoryError(MemoryError):
    """CuPy's own class name; the member allocator tells it by name because the array module is injected."""


class _Card:
    def __init__(self, size):
        self.size, self.held = size, 0


class _Pool:
    """A pool that keeps freed blocks until it is told to return them, as CuPy's does."""
    def __init__(self, card):
        self.card, self.live, self.cached = card, 0, 0

    def malloc(self, size):
        if size <= self.cached:
            self.cached -= size
        else:
            if self.card.held + size > self.card.size:
                self.free_all_blocks()
            if self.card.held + size > self.card.size:
                raise OutOfMemoryError("Out of memory allocating")
            self.card.held += size
        self.live += size
        return object()

    def free(self, size):
        self.live -= size
        self.cached += size

    def free_all_blocks(self):
        self.card.held -= self.cached
        self.cached = 0

    def used_bytes(self):
        return self.live

    def total_bytes(self):
        return self.live + self.cached


@pytest.fixture
def neighbours(monkeypatch):
    from gpuwm.ensemble import member_stream
    card = _Card(100)
    module = SimpleNamespace()
    members = [member_stream.MemberCudaScope(device_id=0, member_id=member, stream=SimpleNamespace(ptr=1, priority=0),
                                             pool=_Pool(card), array_module=module) for member in range(2)]
    monkeypatch.setattr(member_stream, "_RUNNING", {0: list(members)})
    monkeypatch.setattr(member_stream, "ROOM_POLL_SECONDS", 0.001)
    return members


def test_a_full_card_gives_back_what_another_member_holds_unused(neighbours):
    first, second = neighbours
    first.malloc(60)
    first.pool.free(60)
    second.malloc(80)
    assert second.receipt()["allocations_beside_other_members"] == 1
    assert "allocations_beside_other_members" not in first.receipt()


def test_a_member_waits_for_a_call_peak_to_end(neighbours, monkeypatch):
    from gpuwm.ensemble import member_stream
    first, second = neighbours
    first.malloc(60)
    monkeypatch.setattr(member_stream.time, "sleep", lambda seconds: first.pool.free(60))
    second.malloc(80)
    assert second.pool.live == 80


def test_a_card_that_stays_full_still_fails_with_the_allocator_error(neighbours, monkeypatch):
    from gpuwm.ensemble import member_stream
    first, second = neighbours
    first.malloc(60)
    monkeypatch.setattr(member_stream, "ROOM_WAIT_SECONDS", 0.01)
    with pytest.raises(OutOfMemoryError, match="Out of memory allocating"):
        second.malloc(80)


def test_another_error_of_the_allocator_is_not_retried(neighbours, monkeypatch):
    first, _ = neighbours
    def broken(size):
        raise ValueError("bad size")
    monkeypatch.setattr(first.pool, "malloc", broken)
    with pytest.raises(ValueError, match="bad size"):
        first.malloc(1)


def _prepared(tiles=None, bl=5):
    run = SimpleNamespace(nx=406, ny=270, nz=49, bl_pbl_physics=bl)
    return SimpleNamespace(experiment=SimpleNamespace(domains=(SimpleNamespace(run=run, tiles=None),), tiles=tiles),
                           boundary_interval_seconds=3600.)


def _run_plan(monkeypatch, members, **changed):
    from gpuwm.core import preflight
    from gpuwm.ensemble import optional_routing
    asked = []
    def estimate(experiment, **options):
        asked.append(options)
        return SimpleNamespace(subtotal_bytes=int(8.7 * GB), alloc_estimate_bytes=int(9.7 * GB),
            envelope_intercept_bytes=GB, peak_envelope_bytes=int(10.7 * GB) + preflight.ENVELOPE_UNMODELLED_BYTES)
    monkeypatch.setattr(preflight, "estimate_experiment", estimate)
    monkeypatch.setattr(optional_routing, "member_settings_scope", lambda inputs, **kwargs: nullcontext())
    margin = SimpleNamespace(required_bytes=lambda rows: 0)
    parts = (MemoryComponent("maps", "products", fixed_bytes=100, evidence="x"),
             MemoryComponent("noise", "stochastic", fixed_bytes=7, evidence="x"))
    options = dict(member_order=tuple(members), hydro_settings=dict.fromkeys(members), cards=(CARD,), profiles={},
                   admissions={0: (parts, margin)}, device_scope=lambda device: nullcontext())
    options.update(changed)
    return cohorts.cohorts_for_run(_envelope_packing(len(members)), members, **options), asked


def test_a_run_prices_each_member_at_one_radiation_wave(monkeypatch):
    plan, asked = _run_plan(monkeypatch, {member: _prepared() for member in range(10)})
    assert plan.packing.waves == 1
    assert plan.receipt["once_bytes"] == {"0": 100} and plan.receipt["each_bytes"] == {"0": 7}
    assert all("card_free_bytes" not in options for options in asked)


def test_one_wave_on_one_card_is_left_as_it_is(monkeypatch):
    plan, asked = _run_plan(monkeypatch, {member: _prepared() for member in range(3)})
    assert plan is None and not asked


def test_members_that_may_stream_keep_the_envelope_packing(monkeypatch):
    from gpuwm.core.streaming import StreamingOptions
    members = {member: _prepared(StreamingOptions(mode="auto")) for member in range(10)}
    plan, asked = _run_plan(monkeypatch, members)
    assert plan is None and not asked


def test_an_operators_width_is_not_replaced(monkeypatch):
    from gpuwm.core.mynn_pbl_scratch import pin_mynn_column_chunk
    pin_mynn_column_chunk(32_768)
    try:
        plan, _ = _run_plan(monkeypatch, {member: _prepared() for member in range(10)})
        assert plan.mynn_width is None and plan.packing.waves == 1
    finally:
        pin_mynn_column_chunk(None)


def test_a_thread_started_from_a_member_does_not_keep_its_model():
    """A product thread outlives the member it was started from, and on free-threaded Python it holds its context."""
    import threading
    import weakref
    from contextvars import copy_context
    from gpuwm.ensemble.production import finished_member_release
    from gpuwm.ensemble.runtime_context import MemberOutputCapture, member_output_scope

    class Model:
        def __init__(self):
            self.itself = self

    ended, retained, kept = threading.Event(), [], []

    def initialize(**kwargs):
        retained.append(kwargs["model"])
    capture = MemberOutputCapture(lambda **kwargs: None, 0, False, initialize_callback=initialize)

    def runner():
        model = Model()
        initialize(model=model)
        thread = threading.Thread(target=copy_context().run, args=(ended.wait,), daemon=True)
        thread.start()
        kept.append(thread)
        return weakref.ref(model)
    try:
        with finished_member_release(None, retained), member_output_scope(capture):
            alive = runner()
        assert alive() is None
    finally:
        ended.set()
        kept[0].join()

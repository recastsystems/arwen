"""Per-card projections must cover the same hazards as one global ring."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from tilestream import card_ring, overlap, spec


def exchange_for(nx, ny, width, height, cards, buffers, periodic):
    specs = spec.plan_tiles(nx, ny, width, height, 19, periodic)
    shares = card_ring.shares_for(specs, cards)
    home = {key: np.broadcast_to(np.float32(0), (49, ny + dy, nx + dx))
            for key, dy, dx in (("t", 0, 0), ("u", 0, 1), ("v", 1, 0))}
    ex = card_ring.Exchange(specs, shares, buffers, home, 49)
    ordered, ahead = card_ring.ordered_specs(specs, cards, buffers)
    assert (ordered, ahead) == (ex.plan.specs, ex.plan.prefetch_depth)
    assert [i for share in shares for i in share] == list(range(len(specs)))
    return ex, [ex.worker(share) for share in shares]


@pytest.mark.parametrize("shape", [
    (1200, 960, 240, 240, 2, 2, False),
    (1200, 960, 200, 240, 2, 1, False),
    (333, 251, 84, 53, 3, 2, False),
    (500, 400, 100, 80, 2, 2, False),
    (192, 128, 64, 32, 2, 2, True),
    (127, 95, 32, 24, 3, 2, True),
    (240, 200, 120, 200, 2, 2, False),
])
def test_every_intersection_has_its_local_or_remote_event(shape):
    ex, workers = exchange_for(*shape)
    for w in workers:
        plan = w.plan
        sched = overlap.OverlapSchedule.from_plan(plan)
        overlap.assert_schedule_covers_hazards(sched, plan)
        w.bind([object() for _ in w.positions], [object() for _ in w.positions], object)
        for i, j in enumerate(w.positions):
            def union(local, foreign):
                return {w.positions[k] for k in local} | set(foreign)

            assert plan.saves[i] == ex.plan.saves[j]
            assert plan.patches[i] == ex.plan.patches[j]
            assert union(sched.patch_waits[i], w.patches[i]) == set(ex.schedule.patch_waits[j])
            assert union(sched.scatter_waits[i], w.readers[i]) == set(ex.schedule.scatter_waits[j])
            assert union(sched.gather_seam_waits[i] + sched.save_seam_waits[i], w.previous[i]) == (
                set(ex.schedule.gather_seam_waits[j]) | set(ex.schedule.save_seam_waits[j]))
    for w in workers:
        for edges in (w.patches, w.readers, w.previous):
            for row in edges:
                assert set(row) <= ex.ends.keys()
                assert set(row).isdisjoint(w.positions)


def test_cost_counts_a_short_edge_and_keeps_the_long_run_local():
    tiles = spec.plan_tiles(201, 64, 100, 64, 6, False)
    # The third gather has full extent but writes just one column.
    assert card_ring.shares_for(tiles, 2) == [(0,), (1, 2)]
    ex, workers = exchange_for(1200, 960, 240, 240, 2, 2, False)
    assert [len(w.positions) for w in workers] == [10, 10]
    assert len(ex.plan.bands) > 0
    assert max(ex.plan.plane_cells.values()) < 1200 * 960 // 4
    assert all(any(not b for b in w.boundary) for w in workers)


class Event:
    def __init__(self):
        self.recorded = None

    def record(self, stream):
        self.recorded = stream.step


class Stream:
    def __init__(self, step):
        self.step = step
        self.waits = []

    def wait_event(self, event):
        assert event.recorded is not None
        self.waits.append(event.recorded)


def test_fast_worker_cannot_replace_the_previous_sweep_event_or_wait_on_an_empty_record():
    ex, workers = exchange_for(1200, 960, 240, 240, 2, 2, False)
    for w in workers:
        w.bind([Event() for _ in w.positions], [Event() for _ in w.positions], Event)
    for step in range(4):
        ex.begin()
        # A fast worker can have re-recorded this sweep's events before
        # another worker issues a single cross-card wait for the last one.
        for w in workers:
            for i, j in enumerate(w.positions):
                if w.boundary[i]:
                    gather, save, *_ = ex.ends[j]
                    gather.record(Stream(step))
                    save.record(Stream(step))
                    w.saved(i)
                    w.scattered(i, Stream(step))
        for w in workers:
            for i in range(len(w.positions)):
                s = Stream(step)
                w.before_gather(i, s)
                assert s.waits == ([step - 1] * len(w.previous[i]) if step else [])
                s.waits.clear()
                w.before_patch(i, s)
                w.before_scatter(i, s)
                assert s.waits == [step] * (len(w.patches[i]) + len(w.readers[i]))


def test_worker_error_releases_an_unsubmitted_neighbour():
    ex, workers = exchange_for(1200, 960, 240, 240, 2, 2, False)
    for w in workers:
        w.bind([Event() for _ in w.positions], [Event() for _ in w.positions], Event)
    ex.begin()
    w, i = next((w, i) for w in workers for i, row in enumerate(w.patches) if row)
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(w.before_patch, i, Stream(0))
        ex.abort()
        with pytest.raises(card_ring.PeerFailed):
            future.result(timeout=3)


def test_ahead_load_needs_current_scatter_records_and_no_future_patches():
    ex, workers = exchange_for(1200, 960, 240, 240, 2, 2, False)
    for w in workers:
        w.bind([Event() for _ in w.positions], [Event() for _ in w.positions], Event)
    ex.begin()
    first, second = workers
    assert first.prepare_prefetch(0)
    assert second.previous[0]
    with ThreadPoolExecutor(1) as pool:
        waiting = pool.submit(second.prepare_prefetch, 0)
        assert not waiting.done()
        for i in range(len(first.positions)):
            first.scattered(i, Stream(0))
        assert waiting.result(timeout=3)
    stream = Stream(0)
    second.before_gather(0, stream, ahead=True)
    assert stream.waits == [0] * len(second.previous[0])
    ex.begin()
    assert all(not ex.published[k].is_set() for k in second.previous[0])
    ex.abort()
    with pytest.raises(card_ring.PeerFailed):
        second.prepare_prefetch(0)
    for w in workers:
        for i, row in enumerate(w.patches):
            if row:
                assert not w.prepare_prefetch(i)

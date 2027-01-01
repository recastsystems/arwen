"""Main domains that need more than 32 windows are planned by expected time like all others."""
from __future__ import annotations

import re

import pytest

from tilestream import autoplan, rings
from tilestream.spec import plan_tiles
from test_tiles_in_the_margin import EIGHT_GB, OLD, as_a_run_door, as_it_was, asked  # noqa: F401


def test_a_domain_of_more_than_32_windows_is_planned_by_time(monkeypatch):
    """600 x 600 x 129 took 117 equal tiles at 4,000 MiB, by a search that knows no times."""
    found = asked(OLD, 600, 600, 129, 4000, **EIGHT_GB)
    assert found.ntiles > autoplan.WINDOWS[1] and found.detail["predicted_ms"] > 0
    assert found.resident_bytes <= found.budget_bytes <= 4000 << 20 and found.redundancy <= autoplan.MAX_REDUNDANCY
    as_it_was(monkeypatch)
    before = asked(OLD, 600, 600, 129, 4000, **EIGHT_GB)
    assert "predicted_ms" not in before.detail and before.redundancy > 1.25 * found.redundancy


def test_a_domain_is_not_refused_where_balanced_windows_hold_it(monkeypatch):
    found = asked(OLD, 600, 600, 129, 3500, **EIGHT_GB)
    assert found.stream and found.resident_bytes <= 3500 << 20
    as_it_was(monkeypatch)
    with pytest.raises(autoplan.CannotPlan):
        asked(OLD, 600, 600, 129, 3500, **EIGHT_GB)


def test_the_least_memory_a_refusal_names_holds_the_domain():
    with pytest.raises(autoplan.CannotPlan) as refused:
        asked(OLD, 600, 600, 129, 2600, **EIGHT_GB)
    said = re.search(r"a card with at least ([\d.]+) GiB free, so it runs in tiles", str(refused.value))
    assert said, str(refused.value)
    assert 2600 / 1024 < float(said[1]) < 4.0
    found = asked(OLD, 600, 600, 129, int(float(said[1]) * 1024) + 1, **EIGHT_GB)
    assert found.stream and "the share of the card the automatic choice plans with has room for" in found.explain()


SIZES = [(300, 79, 4000), (300, 79, 6000), (600, 129, 5500), (600, 129, 6500)]


def test_where_few_windows_are_the_fastest_nothing_changes(monkeypatch):
    now = [asked(OLD, n, n, nz, free, **EIGHT_GB) for n, nz, free in SIZES]
    as_it_was(monkeypatch)
    assert now == [asked(OLD, n, n, nz, free, **EIGHT_GB) for n, nz, free in SIZES]
    assert all(plan.ntiles <= 32 for plan in now)


def test_many_windows_with_two_buffers_are_weighed_against_few_with_one(monkeypatch):
    """With 6,500 MiB 600 x 600 x 129 ran in 16 windows, and with 7,000 in 14 that take longer. 54 with two buffers take
    an eighth less time, which was only looked at where no 32 windows fit at all."""
    now = asked(OLD, 600, 600, 129, 7000, **EIGHT_GB)
    assert now.ntiles > 32 and now.nbuffers == 2 and "more_windows_needed" not in now.detail
    assert "margin_budget_bytes" not in now.detail         # few windows fit as well: what is kept for others stays kept
    as_it_was(monkeypatch)
    before = asked(OLD, 600, 600, 129, 7000, **EIGHT_GB)
    assert before.ntiles <= 32 and now.detail["predicted_ms"] < 0.9 * before.detail["predicted_ms"]


def test_halving_finds_what_asking_every_layout_finds():
    from types import SimpleNamespace
    cfg = SimpleNamespace(nx=1156, ny=924, specified=True, nested=False, spec_bdy_width=5, spec_zone=1, relax_zone=4,
                          periodic_x=False, periodic_y=False)
    shapes = list(autoplan._window_shapes(cfg, 18, 4.0, counts=autoplan.MANY_WINDOWS))
    assert len(shapes) > 300 and all(32 < s[2] * s[3] <= 1024 for s in shapes)
    asked_for = []
    for most in (6000, 14000, 30000, 1):
        def holds(buffers, shape):
            asked_for.append(shape)
            return buffers * shape[4] * shape[5] <= most
        for slowest in (9.9, 2.5):
            got = list(autoplan._fewest_rows([(b, s) for s in shapes for b in (1, 2)], holds, lambda b, s: s[7] <= slowest))
            for buffers in (1, 2):
                for columns in {s[2] for s in shapes}:
                    fits = sorted((s for s in shapes if s[2] == columns and buffers * s[4] * s[5] <= most and s[7] <= slowest),
                                  key=lambda s: s[3])
                    assert [s for b, s in got if b == buffers and s[2] == columns] == fits[:2]
    assert len(asked_for) < 4 * 2 * 2 * len(shapes) / 2


@pytest.mark.parametrize("tiling", [(600, 600, 48, 60, 18), (434, 348, 145, 174, 18), (300, 160, 100, 40, 8), (192, 192, 64, 64, 16)])
@pytest.mark.parametrize("periodic", [False, True])
def test_the_ring_of_near_tiles_is_the_ring_of_all_tiles(monkeypatch, tiling, periodic):
    """Only tiles near enough to read a rectangle are asked whether they do."""
    specs = plan_tiles(*tiling, periodic)
    near = [rings._saved_bands(specs, rings.GEOMETRY_KINDS, "exact", depth)[3:] for depth in (0, 1)]
    monkeypatch.setattr(rings, "_tiles_that_may_read", lambda reads: lambda rect: range(len(reads)))
    assert near == [rings._saved_bands(specs, rings.GEOMETRY_KINDS, "exact", depth)[3:] for depth in (0, 1)]


@pytest.mark.parametrize("nx, ny", [(1806, 1444), (600, 600), (700, 200), (154, 156)])
@pytest.mark.parametrize("aligned", [False, True])
def test_the_seams_never_count_more_than_the_ring_saves(nx, ny, aligned):
    from types import SimpleNamespace
    cfg = SimpleNamespace(nx=nx, ny=ny, specified=True, nested=False, spec_bdy_width=5, spec_zone=1, relax_zone=4,
                          periodic_x=False, periodic_y=False)
    for halo in (9, 19, 25):
        shapes = [shape for counts in (autoplan.WINDOWS, (33, 200))
                  for shape in autoplan._window_shapes(cfg, halo, 4.0, aligned, counts)]
        for shape in shapes[::max(1, len(shapes) // 6)]:
            specs = autoplan._host_tile_specs(cfg, *shape[:2], halo, aligned)
            for depth in (0, 1)[:len(specs)]:
                least = rings.seam_cells(nx, ny, *shape[:2], halo, aligned, depth)
                assert least <= rings.saved_cells(specs, depth)["mass"] <= 1.6 * least + nx + ny


def test_no_ring_is_worked_out_that_main_memory_cannot_hold(monkeypatch):
    """Where it held none of them, the exact rings of 3,389 layouts of 1806 x 1444 were worked out, 143 s for one of the
    dozens of sizes ``gpuwm domain --tiles auto`` asks for."""
    from tilestream import card_home
    worked_out = []
    real = card_home.ring_cells
    monkeypatch.setattr(card_home, "ring_cells", lambda *a: worked_out.append(a) or real(*a))
    fits = asked(OLD, 600, 600, 129, 3500, **EIGHT_GB)
    used = fits.detail["host_claim_bytes"]
    worked_out.clear()
    planner, rings_in_the_search = autoplan.balanced_root_plan, []

    def held_by_nothing(*asked_with):
        before = len(worked_out)
        assert planner(*asked_with[:5], lambda store, ring: used * 9 if ring else 0) is None
        rings_in_the_search.append(len(worked_out) - before)

    monkeypatch.setattr(autoplan, "balanced_root_plan", held_by_nothing)
    with pytest.raises(autoplan.CannotPlan):
        asked(OLD, 600, 600, 129, 3500, **EIGHT_GB)
    # Two windows with two buffers read nothing of each other: their ring is worked out and is empty.
    assert rings_in_the_search and max(rings_in_the_search) <= 4

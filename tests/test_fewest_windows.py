"""A nest in tiles, and a main domain beside nests, run in the fewest equal windows the card holds."""
from dataclasses import replace

import pytest

from gpuwm.core import regional_speed
from gpuwm.core import streaming as st
from test_auto_admission import GIB, _exp, _tree, ap, pf

MIB = 1024 ** 2


@pytest.fixture(autouse=True)
def fast_defaults(monkeypatch):
    monkeypatch.setattr(regional_speed, "fast_defaults_active", lambda: True)
    monkeypatch.setattr(regional_speed, "wrf_exact_requested", lambda: False)
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: False)


def _nest(n):
    """A nest of ``n`` x ``n`` cells beside a small parent, and the options of mode 'on'."""
    exp = _tree(root_n=240, child_n=n)
    return exp.domains[1].run, st.StreamingOptions(mode="on")


def _plans(cfg, options, vram, monkeypatch=None):
    try:
        return st.decide(cfg, options, machine=ap.Machine(int(vram), 256 * GIB))
    except ap.CannotPlan:
        return None


def test_a_nest_that_was_cut_into_four_runs_in_two():
    cfg, options = _nest(193)
    halo = st._halo_for(cfg, options)
    assert 193 // 2 + 2 * halo < 193 < 193 + 2 * halo      # equal tiles reach two halos past a cut, never the whole width
    plan = _plans(cfg, options, 24 * GIB)
    assert plan.ntiles == 2 and plan.detail["balanced_window"][0] == 193
    tiles = st.tile_specs(cfg, plan)
    assert len(tiles) == 2 and {t.cnx for t in tiles} == {193}
    owned = sum((t.i1 - t.i0) * (t.j1 - t.j0) for t in tiles)
    assert owned == 193 * 193
    # Every cut keeps the whole halo on both sides; a window ends early at an outer edge only.
    for t in tiles:
        assert t.cj0 == 0 or t.j0 - t.cj0 >= halo
        assert t.cj0 + t.cny == 193 or t.cj0 + t.cny - t.j1 >= halo


def test_the_price_is_that_of_the_windows_that_run():
    cfg, options = _nest(193)
    plan = _plans(cfg, options, 24 * GIB)
    fp = st.radiation_footprint(cfg, options)
    wx, wy = plan.detail["balanced_window"]
    assert plan.resident_bytes == pytest.approx(fp.vram_bytes(wx * wy * cfg.nz, plan.nbuffers, (wx, wy)), abs=1)
    assert plan.resident_bytes <= plan.budget_bytes


@pytest.mark.parametrize("n", [96, 193, 301])
def test_no_budget_is_refused_or_cut_finer_than_before(monkeypatch, n):
    cfg, options = _nest(n)
    budgets = [int(g * GIB) for g in (3.5, 4, 4.5, 5, 5.5, 6, 7, 8, 10, 14, 24)]
    now = [_plans(cfg, options, b) for b in budgets]
    monkeypatch.setattr(ap, "fewest_windows", lambda *a, **k: None)
    before = [_plans(cfg, options, b) for b in budgets]
    assert any(p is not None for p in before)
    for b, new, old in zip(budgets, now, before):
        assert old is None or new is not None, b / GIB
        if old is not None:
            assert new.ntiles <= old.ntiles, (b / GIB, new.ntiles, old.ntiles)


def test_more_room_never_means_more_windows():
    cfg, options = _nest(301)
    counts = [p.ntiles for p in (_plans(cfg, options, g * GIB) for g in (5, 6, 7, 8, 10, 14, 24)) if p is not None]
    assert counts and counts == sorted(counts, reverse=True) and counts[-1] == 2


@pytest.mark.parametrize("change", [dict(tile_nx=64, tile_ny=64), dict(store="device"), dict(write_mode="shadow"),
                                    dict(pipeline="naive"), dict(halo=24)])
def test_a_choice_of_the_user_is_left_alone(change):
    cfg, options = _nest(193)
    assert ap.fixed_edges_eligible(cfg, options)
    assert not ap.fixed_edges_eligible(cfg, replace(options, **change))


@pytest.mark.parametrize("name", ["wrf_exact_requested", "_adjoint_attached"])
def test_strict_and_linearized_runs_keep_their_tiles(monkeypatch, name):
    cfg, options = _nest(193)
    monkeypatch.setattr(regional_speed, name, lambda: True)
    assert not ap.fixed_edges_eligible(cfg, options)


def test_auto_runs_the_whole_nest_where_it_fits():
    cfg, options = _nest(193)
    assert not _plans(cfg, replace(options, mode="auto"), 24 * GIB).stream


def test_a_nested_run_keeps_todays_division_where_the_fewest_windows_make_more_of_them(monkeypatch):
    """The breakage: at 10 GiB two windows for the main domain left its nest ten instead of six, a quarter slower."""
    from types import SimpleNamespace
    from gpuwm.core import streaming as st

    main = SimpleNamespace(cfg=SimpleNamespace(grid_id=1, parent_time_step_ratio=1), parent=None)
    nest = SimpleNamespace(cfg=SimpleNamespace(grid_id=2, parent_time_step_ratio=3), parent=main)
    cfg = SimpleNamespace(nx=300, ny=300)

    def tree(*rows):
        return SimpleNamespace(decided=[(node, cfg, None, None, st.StreamingDecision(
            True, reason, ntiles=n, redundancy=red)) for node, (reason, n, red) in zip((main, nest), rows)])

    today = tree(("tiles", 4, 1.62), ("tiles", 6, 1.69))
    more = tree((st.FEWEST_WINDOWS, 2, 1.12), (st.FEWEST_WINDOWS, 10, 1.66))
    fewer = tree((st.FEWEST_WINDOWS, 2, 1.12), (st.FEWEST_WINDOWS, 2, 1.12))
    assert st._swept(today) == (22, 145800 + 3 * 152100) and st._swept(more)[0] == 32
    for new, wanted in ((more, today), (fewer, fewer)):
        monkeypatch.setattr(st, "_walk_tree", lambda *a, decisions=None, **k: new if st._fewest_asked.get() else today)
        assert st._decide_tree([main, nest]) is wanted
        assert wanted.decided[0][-1].detail["divisions_compared"] == {
            "fewest_windows": dict(zip(("windows", "columns"), st._swept(new))),
            "general": dict(zip(("windows", "columns"), st._swept(today)))}


def test_a_refusal_of_the_fewest_windows_does_not_refuse_the_run(monkeypatch):
    from types import SimpleNamespace
    from gpuwm.core import streaming as st

    today = SimpleNamespace(decided=[])

    def walk(*a, decisions=None, **k):
        if st._fewest_asked.get():
            raise st.StreamingRefused("no room", resource="vram")
        return today

    monkeypatch.setattr(st, "_walk_tree", walk)
    assert st._decide_tree([]) is today and st._fewest_asked.get()
    monkeypatch.setattr(st, "_walk_tree", lambda *a, **k: (_ for _ in ()).throw(st.StreamingRefused("no", resource="vram")))
    with pytest.raises(st.StreamingRefused):
        st._decide_tree([])
    assert st._fewest_asked.get()


def test_a_nested_run_keeps_todays_division_where_the_fewest_windows_make_more_of_them(monkeypatch):
    """The breakage: at 10 GiB two windows for the main domain left its nest ten instead of six, a quarter slower."""
    from types import SimpleNamespace
    from gpuwm.core import streaming as st

    main = SimpleNamespace(cfg=SimpleNamespace(grid_id=1, parent_time_step_ratio=1), parent=None)
    nest = SimpleNamespace(cfg=SimpleNamespace(grid_id=2, parent_time_step_ratio=3), parent=main)
    cfg = SimpleNamespace(nx=300, ny=300)

    def tree(*rows):
        return SimpleNamespace(decided=[(node, cfg, None, None, st.StreamingDecision(
            True, reason, ntiles=n, redundancy=red)) for node, (reason, n, red) in zip((main, nest), rows)])

    today = tree(("tiles", 4, 1.62), ("tiles", 6, 1.69))
    more = tree((st.FEWEST_WINDOWS, 2, 1.12), (st.FEWEST_WINDOWS, 10, 1.66))
    fewer = tree((st.FEWEST_WINDOWS, 2, 1.12), (st.FEWEST_WINDOWS, 2, 1.12))
    assert st._swept(today) == (22, 145800 + 3 * 152100) and st._swept(more)[0] == 32
    for new, wanted in ((more, today), (fewer, fewer)):
        monkeypatch.setattr(st, "_walk_tree", lambda *a, decisions=None, **k: new if st._fewest_asked.get() else today)
        assert st._decide_tree([main, nest]) is wanted


def test_a_refusal_of_the_fewest_windows_does_not_refuse_the_run(monkeypatch):
    from types import SimpleNamespace
    from gpuwm.core import streaming as st

    today = SimpleNamespace(decided=[])

    def walk(*a, decisions=None, **k):
        if st._fewest_asked.get():
            raise st.StreamingRefused("no room", resource="vram")
        return today

    monkeypatch.setattr(st, "_walk_tree", walk)
    assert st._decide_tree([]) is today and st._fewest_asked.get()
    monkeypatch.setattr(st, "_walk_tree", lambda *a, **k: (_ for _ in ()).throw(st.StreamingRefused("no", resource="vram")))
    with pytest.raises(st.StreamingRefused):
        st._decide_tree([])
    assert st._fewest_asked.get()

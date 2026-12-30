"""``gpuwm domain --tiles auto`` prices few windows and still finds the windows a search through all of them finds."""
from dataclasses import replace
from itertools import product
from types import SimpleNamespace

import pytest

from gpuwm.core import child_price_terms, edge_store, preflight as pf
from gpuwm.core.edge_store import DOMAIN, SENT, EdgeStore
from test_root_tile_price import GRELL_FREITAS, HRRR, NOAHMP, _model, fast  # noqa: F401
from test_balanced_root_plan import Footprint, root  # noqa: F401
from tilestream import autoplan as ap, card_home
from tilestream.rings import build_ring_plan, saved_cells
from tilestream.spec import plan_tiles

MIB = ap.MIB
CFG = SimpleNamespace(nx=160, ny=120, nz=50)
SPECS = plan_tiles(160, 120, 80, 60, 8, False)
CARRIERS = dict(shapes={f"state/{name}": (50, 120, 160) for name in "abcdefgh"}, never=(frozenset(), frozenset()),
                geography_bytes=0)
WALKS = ((None, 25.), (16_384, 9.), (32_768, 2.), (65_536, 0.))
WAYS = [EdgeStore(DOMAIN, 40 * MIB, .1), EdgeStore(SENT, 0, 12.)]


def _every_way(price_of, budget, step_ms):
    """The choice with every way scored, as the plan made it before it left any out."""
    scored = []
    found = card_home.ledger(CFG, SPECS, 2, **CARRIERS)
    moved = card_home.fit(found)
    for (width, lost), edges in product(WALKS, WAYS):
        price = price_of(edges.way, width)
        if price <= budget:
            kept = card_home.fit(found, max(0, budget - price - ap.CARD_HOME_MARGIN))
            ms = step_ms(moved.up_bytes - kept.up_bytes, moved.down_bytes - kept.down_bytes,
                         kept.up_bytes + kept.down_bytes, lost) + edges.step_ms
            scored.append((ms, price + kept.vram_bytes, edges, kept, width))
    return edge_store.pick(scored) if scored else None


@pytest.mark.parametrize("copies", [0., .01, .1, 1., 10.])
@pytest.mark.parametrize("room", [-1, 0, 60, 200, 520, 700, 1500, 4000])
def test_the_ways_left_out_could_not_have_been_taken(room, copies):
    asked = []

    def price(way, width):
        asked.append((way, width))
        return 1000 * MIB + (width or 0) * 12_800 + (40 * MIB if way == DOMAIN else 0)

    def step(up, down, on_card, lost):
        return 300. + copies * (up + down) / 1e6 + on_card / 1e9 + lost

    budget = (1000 + room) * MIB
    best = _every_way(price, budget, step)
    fill = lambda **more: ap.fill_room(CFG, SPECS, 2, price, budget, step, WAYS, carriers=CARRIERS, walks=WALKS, **more)
    asked.clear()
    assert fill() == best
    assert len(set(asked)) == len(asked) <= len(WALKS) * len(WAYS)
    if best is None:
        assert fill(limit=1.) is None
        return
    # A limit the layout keeps changes nothing, and one it cannot keep says that the windows fit.
    assert fill(limit=best[0] * 1.02) == best and fill(limit=1.) == ()


@pytest.mark.parametrize("suite, domain, grid", [(HRRR, {}, (700, 630, 3000.)), (HRRR, GRELL_FREITAS, (434, 348, 12000.)),
                                                 (NOAHMP, GRELL_FREITAS, (442, 354, 12000.))])
def test_no_way_holds_less_than_the_narrowest_walk_with_its_edge_data_sent(tmp_path, fast, suite, domain, grid):  # noqa: F811
    # The plan asks this one price of a layout first and drops the layout where it does not fit.
    model = _model(tmp_path, "RTX 5070 Ti", suite, domain, grid)
    for (wx, wy), buffers in product([(130, 118), (202, 234), (368, 333)], (1, 2)):
        price = {}
        for (width, _), (blocks, _), way in product(ap.mynn_walks(model.cfg, wx * wy, 70, buffers),
                                                    ap.gf_walks(model.cfg, model, wx * wy, 70), (DOMAIN, SENT)):
            sized = model.with_mynn_width(width) if width else model
            sized = sized.with_gf_blocks(blocks) if blocks else sized
            price[width or 0, blocks or 0, way] = replace(sized, edge_way=way).vram_bytes(wx * wy * model.nz, buffers, (wx, wy))
        assert min(price.values()) == price[min(key for key in price if key[2] == SENT)]
        # What is kept for the next width or number of blocks changes no price.
        for (width, blocks, way), kept in price.items():
            alone = replace(model, _cache={}, mynn_width=width or None, gf_blocks=blocks or None, edge_way=way)
            assert alone.vram_bytes(wx * wy * model.nz, buffers, (wx, wy)) == kept


def test_free_memory_is_read_once_for_one_question(monkeypatch):
    # Breakage: another program took memory during the search, and the last check refused the size the search had found.
    readings = iter([40 << 30, 7 << 30, 6 << 30])
    monkeypatch.setattr(pf, "_host_available_bytes", lambda: next(readings))
    with child_price_terms.one_question():
        first = pf.host_available_bytes()
        with child_price_terms.one_question():
            assert pf.host_available_bytes() == first == 40 << 30
    assert [pf.host_available_bytes(), pf.host_available_bytes()] == [7 << 30, 6 << 30]


@pytest.mark.parametrize("shape", [(192, 192, 64, 64, 16), (200, 192, 72, 50, 14), (434, 348, 145, 174, 18), (300, 160, 100, 40, 8)])
def test_the_cells_of_a_ring_are_those_of_the_ring_a_run_builds(shape):
    for depth in (0, 1):
        specs = plan_tiles(*shape, False)
        assert saved_cells(specs, depth) == build_ring_plan(specs, prefetch_depth=depth).plane_cells


def test_some_windows_fit_exactly_where_the_fastest_are_found(root):  # noqa: F811
    cfg, options = root
    answers = set()
    for gib, (nx, ny), memory in product((4.2, 5, 6, 8, 12), ((600, 480), (1200, 1000), (2000, 1600)), (24, 64)):
        size, machine = replace(cfg, nx=nx, ny=ny), ap.Machine(int(gib * (1 << 30)), memory << 30)
        fastest = ap.balanced_root_plan(size, options, machine, Footprint(), 18)
        with ap.any_fitting_windows():
            some = ap.balanced_root_plan(size, options, machine, Footprint(), 18)
        assert bool(some) == bool(fastest)
        answers.add(bool(some))
    assert answers == {False, True}

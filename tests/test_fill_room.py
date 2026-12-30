"""What the free card memory beside a layout's windows is spent on: one place for main domains and nests."""
from types import SimpleNamespace

import pytest

from gpuwm.core import edge_store
from gpuwm.core.edge_store import DOMAIN, SENT, EdgeStore
from test_child_store_choice import _child, _plan
from test_child_workspace import DEVICE, door  # noqa: F401
from test_whole_nssl_pricing import measured_mode  # noqa: F401
from tilestream import autoplan as ap
from tilestream.spec import plan_tiles

MIB, GIB = ap.MIB, ap.GIB
CFG = SimpleNamespace(nx=160, ny=120, nz=50)
SPECS = plan_tiles(160, 120, 80, 60, 8, False)
FIELDS = {f"state/{name}": (50, 120, 160) for name in "abcdefgh"}
CARRIERS = dict(shapes=FIELDS, never=(frozenset(), frozenset()), geography_bytes=0)
#: One field with its bands, and what the windows alone hold.
FIELD_BYTES, WINDOWS = 4 * 50 * 120 * 160, 1000 * MIB


def _fill(room, *, copies=1., walks=((None, 0.),), wide=300 * MIB, ways=None):
    """The choice in ``room`` bytes beside the windows; a gigabyte sent costs ``copies`` seconds."""
    kept, sent = EdgeStore(DOMAIN, 40 * MIB, .1), EdgeStore(SENT, 0, 30.)

    def price(way, width):
        return WINDOWS + (wide if width else 0) + (kept.card_bytes if way == DOMAIN else 0)

    def step(up, down, on_card, lost):
        return 1000. + copies * (up + down) / 1e6 + on_card / 1e9 + lost

    return ap.fill_room(CFG, SPECS, 2, price, WINDOWS + room, step, ways or [kept, sent], carriers=CARRIERS, walks=walks)


def test_windows_that_do_not_fit_have_no_choice():
    assert _fill(-1) is None


def test_the_room_goes_to_the_fields_where_the_link_takes_the_time():
    ms, held, edges, home, width = _fill(ap.CARD_HOME_MARGIN + 5 * FIELD_BYTES)
    # Here the fields save more than the copy of the edge data, which are sent.
    assert edges.way == SENT and width is None and 0 < len(home.names) < len(FIELDS)
    assert held == WINDOWS + home.vram_bytes
    all_home = _fill(4 * GIB)
    assert len(all_home[3].names) == len(FIELDS) and all_home[2].way == DOMAIN and all_home[0] < ms


def test_geography_the_plan_keeps_stays_where_the_store_holds_one_plane_more(monkeypatch):
    """A run of 450 x 369 brought its base state up at every window: two planes of the store were not in the plan."""
    from tilestream import card_home
    cfg = SimpleNamespace(nx=160, ny=120, nz=50)
    monkeypatch.setattr(card_home, "moves", lambda cfg: (frozenset(), frozenset()))
    decision = SimpleNamespace(tile_nx=80, tile_ny=60, halo=8, nbuffers=1, detail={})
    ground = {"setup/pb": SimpleNamespace(nbytes=FIELD_BYTES, shape=(50, 120, 160))}
    planned = card_home.fit(card_home.ledger(cfg, SPECS, 1, shapes=FIELDS, geography_bytes=FIELD_BYTES,
                                             never=(frozenset(), frozenset())))
    decision.detail = card_home.detail_of(planned)
    assert decision.detail == {"card_home_bytes": planned.vram_bytes, "card_home_geography": True}
    store = {**FIELDS, "scratch/one_plane_more": (120, 160)}
    names = card_home.names_for(store, ground, cfg, decision)
    assert card_home.GEOGRAPHY in names and set(FIELDS) <= set(names) and "scratch/one_plane_more" not in names
    # Without geography in the plan the busiest fields come first, as before.
    without = card_home.fit(card_home.ledger(cfg, SPECS, 1, shapes=FIELDS, never=(frozenset(), frozenset())))
    decision.detail = card_home.detail_of(without)
    assert decision.detail == {"card_home_bytes": without.vram_bytes}
    assert set(card_home.names_for(store, ground, cfg, decision)) == set(FIELDS)


def test_the_room_goes_to_the_wider_walk_where_solving_takes_the_time():
    walks = ((None, 200.), (16_384, 0.))
    room = ap.CARD_HOME_MARGIN + 320 * MIB
    assert _fill(room, copies=1e-3, walks=walks)[4] == 16_384
    # The same room keeps fields instead where each of them saves more than the walk.
    ms, _, _, home, width = _fill(room, copies=10., walks=walks)
    assert width is None and home.names


def test_among_equal_times_the_least_memory_is_taken():
    ms, held, edges, home, width = _fill(4 * GIB, copies=0., walks=((None, 1.), (16_384, 0.)))
    assert width is None and edges.way == DOMAIN     # sending them costs more than one percent
    way = _fill(4 * GIB, ways=[EdgeStore(DOMAIN, 40 * MIB, .1), EdgeStore(SENT, 0, .2)])[2].way
    assert way == SENT


def test_nothing_is_kept_beside_windows_that_take_the_whole_budget():
    ms, held, edges, home, width = _fill(10 * MIB)
    assert edges.way == SENT and not home.names and held == WINDOWS


@pytest.mark.parametrize("free", [8, 10, 12])
def test_a_nest_in_windows_keeps_busy_fields_within_its_budget(door, free):
    cfg = _child(18)
    d = _plan(cfg, free, "auto")            # compares the plan's bytes with the envelope the run is admitted on
    assert d.stream and d.store == "host" and d.resident_bytes <= d.budget_bytes
    if free == 12:
        assert d.detail["card_home_bytes"] > 1.5 * GIB
    assert d.detail["predicted_ms"] > 0 and d.detail["transfer_rates"]


def test_an_ordinary_step_of_a_nest_leaves_out_what_no_step_writes(door):
    from gpuwm.core import arwen_plus
    from tilestream import card_home
    cfg = _child(18)
    with arwen_plus.offline_child_scope():
        arwen_plus.settle_child(cfg)
        never_up, never_down = card_home.moves(cfg)
        carried = set(card_home.carrier_shapes(cfg))
    assert never_up and never_up < never_down
    assert "state/thp" not in never_down and "state/qv" not in never_down
    # What only a radiation step writes goes up at every step and comes down with that step.
    assert "driver/radiation_tendencies/rtheta" in never_down - never_up
    assert len(never_up & carried) > 10


def test_pinned_windows_send_their_edge_data_where_the_card_has_no_room(door):
    """One rule for the admission and for the envelope before it."""
    cfg = _child(18)
    pins = dict(tile_nx=140, tile_ny=210, nbuffers=2)
    ways = {}
    for gib in (14, 11, 10, 9.5, 9.2, 9):
        try:
            d = _plan(cfg, 15, "on", vram_budget_bytes=int(gib * GIB), **pins)
        except AssertionError:      # refused: not even the windows alone fit
            continue
        ways[gib] = d.detail["edge_data"]
        assert d.resident_bytes <= gib * GIB
    assert ways[14] == edge_store.DOMAIN
    order = [ways[gib] for gib in sorted(ways, reverse=True)]
    assert order == sorted(order, key=(edge_store.DOMAIN, edge_store.SENT).index)

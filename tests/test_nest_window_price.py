"""Windows of the listed suites are priced from what each buffer and the run itself hold, and never under a card's reading."""
import pytest

from gpuwm.core import root_tile_price as root
from test_plans_of_main_suites import _plan
from test_root_tile_price import RTE, _model, fast  # noqa: F401
from tilestream import autoplan as ap

MIB = 1 << 20
#: The severe nest, 700 x 630 x 49. Scheme, window, buffers, columns of one MYNN walk (None: the narrowest), where the
#: edge data lie: the pool held at its most over radiation, frames and a checkpoint less the fields kept on the card, and
#: what the card held beside the pool (context included; None where another program used the card), MiB.
READ = (
    (8, 148, 185, 2, None, "sent", 4028, 853), (8, 148, 234, 2, None, "sent", 4558, 1063),
    (8, 210, 185, 2, None, "sent", 5083, 808), (8, 260, 234, 2, None, "domain", 7064, 778),
    (8, 211, 194, 2, None, "domain", 5520, None), (8, 260, 234, 1, 30464, "sent", 3921, 798),
    (8, 370, 333, 1, 30848, "domain", 6401, 925),
    (18, 148, 234, 2, None, "sent", 4612, 979), (18, 370, 155, 2, None, "domain", 7628, 773),
    (18, 258, 234, 2, None, "domain", 7212, None), (18, 148, 234, 2, 17344, "domain", 5366, 931),
    (18, 370, 234, 1, 28864, "domain", 5309, 627))

#: The halo those windows were cut with.  They are priced there: four rows of windows 185 deep cover the 630 rows with
#: 18 cells, and with one more they do not, so a fifth row's strips would be in the price and not in the reading.
READ_HALO = 18


@pytest.fixture
def model(monkeypatch):
    """The price of the severe nest's windows as the planner has it."""
    def of(scheme, compiler=("120", "13.4.92")):
        seen, search = {}, ap.offline_child_windows

        def look(cfg, options, machine, fp, halo, **k):
            seen["fp"] = ap.host_snapshot_reserve(fp)
            return search(cfg, options, machine, fp, halo, **k)
        monkeypatch.setattr(ap, "offline_child_windows", look)
        _plan(monkeypatch, scheme, compiler, 12.)
        return ap.with_build_budget(seen["fp"], 0)
    return of


def _pool(price, x, y, buffers, width, way, halo=None):
    from dataclasses import replace
    price = replace(price.with_mynn_width(width), edge_way=way, _cache={} if halo is None else {"halo": halo})
    return price.terms(x * y * 49, buffers, (x, y))["pool_with_headroom_bytes"] / MIB


@pytest.fixture
def without_bands(monkeypatch):
    """The readings are of windows that handed each other nothing; tilestream/test_window_bands.py holds that price."""
    from gpuwm.core.prepared_tile_memory import PreparedTileMemory
    monkeypatch.setattr(PreparedTileMemory, "window_bands_bytes", lambda self, nx, ny, sized=True: 0)


def test_a_nest_in_windows_pays_for_what_a_window_hands_the_next(model, monkeypatch):
    # Breakage: two branches each priced their own part, and the bands stayed out of the listed suites' price.
    from dataclasses import replace
    from gpuwm.core.prepared_tile_memory import PreparedTileMemory
    price = model(18).prepared_memory
    window = (258, 234)
    cells = window[0] * window[1] * price.nz
    assert price.nest_route and root.listed(price)
    bands = price.window_bands_bytes(*window)
    dear = price.vram_bytes(cells, 2, window)
    monkeypatch.setattr(PreparedTileMemory, "window_bands_bytes", lambda self, nx, ny, sized=True: 0)
    without = replace(price, _cache={}).vram_bytes(cells, 2, window)        # a price keeps what it asked once
    assert bands > 0 and bands <= dear - without <= 1.1 * bands + 1024


@pytest.mark.parametrize("scheme", [8, 18])
def test_the_price_holds_every_reading_and_little_more(model, without_bands, scheme):
    # Breakage: the larger of MYNN's block and the radiation call was priced, and a card has both at once.
    price = model(scheme).prepared_memory
    assert price.nest_route and root.listed(price)
    rows = [(row, _pool(price, *row[1:6], halo=READ_HALO)) for row in READ if row[0] == scheme]
    assert all(row[6] <= pool <= 1.11 * row[6] for row, pool in rows), [(row[1:7], round(pool)) for row, pool in rows]


@pytest.mark.parametrize("scheme", [8, 18])
def test_the_rest_of_the_card_is_priced_over_every_reading(model, scheme):
    from dataclasses import replace
    price = model(scheme).prepared_memory
    price = replace(price, profile=replace(price.profile, name="84 processors", multiprocessor_count=84), _cache={})
    fixed = price.fixed_terms()
    rest = (fixed["cuda_context_bytes"] + price.snapshot_local_bytes + fixed["unmodelled_bytes"]) / MIB
    assert fixed["unmodelled_bytes"] == 512 * MIB
    assert rest >= max(row[7] or 0 for row in READ if row[0] == scheme), rest


def test_both_storm_schemes_have_one_margin(model):
    """The whole budget is spent, and nothing is put on top of the readings."""
    for scheme in (8, 18):
        fp = model(scheme)
        machine = ap.Machine(8 << 30, 64 << 30)
        assert fp.host_window_high_water and ap.budget_for(machine, fp) == machine.vram_bytes
        cells = 210 * 185 * 49
        assert fp.vram_bytes(cells, 2, (210, 185)) == fp.prepared_memory.vram_bytes(cells, 2, (210, 185))


def test_the_named_terms_add_up(model):
    price = model(8).prepared_memory
    x, y = 210, 185
    terms = price.terms(x * y * 49, 2, (x, y))
    parts = [v for k, v in terms.items() if k.startswith("buffer/") and k != "buffer/total_bytes"]
    assert sum(parts) == terms["buffer/total_bytes"]
    assert terms["buffers_bytes"] == 2 * terms["buffer/total_bytes"]
    outside = ("fixed/cuda_context_bytes", "fixed/local_memory_bytes", "fixed/unmodelled_bytes", "fixed/resident_snapshot_bytes")
    given = terms["buffers_bytes"] + terms["optional/forcing_bank_bytes"] + sum(
        v for k, v in terms.items() if k.startswith("fixed/") and k not in outside)
    assert terms["pool_with_headroom_bytes"] == pytest.approx((1 + root.LISTED_SPARE_SHARE) * given, abs=2)
    stepping = terms["pool_with_headroom_bytes"] + sum(terms[k] for k in outside[:3])
    assert terms["vram_bytes"] == max(stepping, terms["build/card_bytes"] if "build/card_bytes" in terms else terms["build_bytes"])


def test_what_the_run_holds_once_is_charged_once(model):
    price = model(8).prepared_memory
    one, two, three = (_pool(price, 210, 185, n, None, "sent") for n in (1, 2, 3))
    strips = (1 + root.LISTED_SPARE_SHARE) * root.neighbour_strips(price, 210, 185, 2) / MIB
    assert strips > 0 and abs((two - one - strips) - (three - two)) < .01
    assert one - (three - two) > price.fixed_terms()["physics_tables_bytes"] / MIB > 300


#: Main domains of 3 km and 49 levels in two buffers. Domain, scheme, window, halo, columns of one MYNN walk, processors of
#: the card: the pool held at its most less the fields kept on the card, and the whole card (None where it was not read
#: apart), MiB. The first four ran under a limit of 6.5 GiB, radiation included.
READ_MAIN = (
    ((480, 416), 8, (148, 226), 18, 16768, 70, 4712, None), ((480, 416), 8, (148, 226), 18, 33448, 70, 5561, None),
    ((480, 416), 8, (258, 131), 18, 16960, 70, 4679, 5937), ((480, 416), 8, (258, 163), 18, 14048, 70, 5168, 6021),
    ((450, 369), 8, (242, 145), 16, 35104, 84, 5545, 6468), ((450, 369), 18, (244, 147), 18, 17952, 84, 4776, 5650))


@pytest.mark.parametrize("row", READ_MAIN, ids=lambda row: "{}x{}, mp {}, {}x{}, {} columns".format(*row[0], row[1], *row[2], row[4]))
def test_a_main_domain_has_the_same_price(tmp_path, fast, without_bands, row):  # noqa: F811
    # Breakage: with a walk over the whole window the price was 13 % under what the pool held.
    from dataclasses import replace
    grid, scheme, window, halo, width, processors, pool, card = row
    suite = {**RTE, "mp_physics": scheme, "bl_pbl_physics": 5, "sf_sfclay_physics": 5, "sf_surface_physics": 3,
             "num_soil_layers": 9, "aer_opt": 0}
    price = _model(tmp_path, "RTX 5090", suite, {"radt": 12.0}, (*grid, 3000.0))
    price = replace(price.with_mynn_width(width), _cache={"halo": halo}, profile=replace(
        price.profile, name="the card that was read", multiprocessor_count=processors))
    assert price.root_route and root.listed(price) and price.cfg.bl_mynn_version == "wrf_461"
    terms = price.terms(window[0] * window[1] * 49, 2, window)
    assert pool <= terms["pool_with_headroom_bytes"] / MIB <= 1.14 * pool
    assert card is None or card <= terms["vram_bytes"] / MIB <= 1.15 * card


@pytest.mark.parametrize("scheme", [8, 18])
def test_the_ordinary_radiation_of_a_deep_main_domain_moves_no_nest(model, scheme):
    """A nest with a named estimate keeps the paired kernels' row, and one of 200 levels does not ask this module."""
    from dataclasses import replace
    from types import SimpleNamespace
    from gpuwm.core.child_memory import _radiation
    price = model(scheme).prepared_memory
    assert price.nest_route and price.offline_non_pool_bytes
    run, top = replace(price.cfg, nx=148, ny=185), price.experiment.vertical.p_top
    assert root._deep_radiation(price, run) is None
    assert root.radiation_peak(price, run) == int(_radiation(run, top, allow_loan=False))
    asked = lambda nz: root.applies_to_nest(SimpleNamespace(
        snapshot_released=True, offline_non_pool_bytes=price.offline_non_pool_bytes, options=price.options,
        profile=price.profile, follower_slots=price.follower_slots, cfg=replace(price.cfg, nz=nz)))
    assert [asked(nz) for nz in (49, 80, 129, 200, 300)] == [True, True, False, False, False]

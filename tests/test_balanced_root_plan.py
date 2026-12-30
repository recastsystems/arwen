"""Prepared root planning, with a synthetic per-window allocation model."""
from dataclasses import dataclass, field, replace
from types import SimpleNamespace

import pytest

from gpuwm.config import RunConfig
from gpuwm.core import streaming
from tilestream import autoplan

GIB = 1 << 30


@dataclass(frozen=True)
class Memory:
    root_route: bool = False
    snapshot_road: bool = False
    writeback_bytes: int = 0
    edge_way: str = "domain"
    _cache: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Footprint:
    host_window_high_water: bool = False
    align_writeback: bool = False
    radiation_transient_bytes: int = 0
    host_padding_bytes: int = 0
    buffer_fixed_bytes: int = 0
    prepared_memory: Memory = field(default_factory=Memory)

    def store_bytes(self, cells):
        return 280 * cells

    def vram_bytes(self, cells, buffers, shape):
        assert cells == shape[0] * shape[1] * 49
        return 4 * GIB + 945 * cells * buffers


@pytest.fixture
def root(monkeypatch):
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.delenv("GPUWM_WRF_EXACT", raising=False)
    cfg = RunConfig(nx=1200, ny=1000, nz=49, dx=3000., dy=3000., dt=15.,
                    moist=True, mp_physics=8, specified=True, time_step_sound=4,
                    nwp_diagnostics=1, km_opt=4, diff_opt=2,
                    sf_surface_physics=3, bl_pbl_physics=5, sf_sfclay_physics=5,
                    num_soil_layers=9, ztop=20000., run_seconds=600.)
    opt = streaming.StreamingOptions(
        mode="auto", store="host",
        resident_context=SimpleNamespace(experiment=SimpleNamespace(domains=(cfg,), root=SimpleNamespace(grid_id=1))))
    return cfg, opt


def test_root_prefers_lowest_estimated_time_that_fits(root, monkeypatch):
    cfg, opt = root
    monkeypatch.setattr(streaming, "radiation_footprint", lambda *a, **kw: Footprint())
    before = None
    for gib in (10., 14.54, 18.30, 31.):
        machine = autoplan.Machine(int(gib * GIB), 64 * GIB)
        decision = streaming.decide(cfg, opt, machine=machine,
                                    resident_estimate=object(), allow_resident=False)
        assert decision.stream and decision.halo == 18
        assert decision.resident_bytes <= decision.budget_bytes <= machine.vram_bytes
        assert 0 < decision.detail["host_claim_bytes"] <= machine.host_budget_bytes
        # The home of the busiest carriers is inside the price, and a larger card is never planned slower.
        window = decision.detail["balanced_window"]
        home = decision.detail.get("card_home_bytes", 0)
        assert decision.resident_bytes == home + Footprint().vram_bytes(
            window[0] * window[1] * 49, decision.nbuffers, window)
        assert ("busiest fields stay on the card" in decision.explain()) == bool(home)
        ms = decision.detail["predicted_ms"]
        assert 0 < ms and (before is None or ms <= before)
        before = ms
        specs = streaming.tile_specs(cfg, decision)
        assert len(specs) == decision.ntiles
        assert all((s.cnx, s.cny) == window for s in specs)


@pytest.mark.parametrize("gib", [10., 18.30])
def test_the_search_ends_on_the_fastest_layout_that_fits(root, monkeypatch, gib):
    # Breakage: the search ended on a bound above what two buffers take, and a faster link got the slower plan.
    cfg, opt = root
    opt = replace(opt, mode="on")
    before = None
    for link in (12., 25., 45.9):
        rates = autoplan.TransferRates(link, link, link, link, .2 * link, .2 * link, 1.1 * link)
        machine = autoplan.Machine(int(gib * GIB), 64 * GIB, transfer_rates=rates)
        ms = autoplan.balanced_root_plan(cfg, opt, machine, Footprint(), 18)["detail"]["predicted_ms"]
        assert before is None or ms <= before * 1.0001
        before = ms
        with monkeypatch.context() as whole:
            # The same search with no early end.
            whole.setattr(autoplan, "_root_solve_ms", lambda *a, solve=autoplan._root_solve_ms: _Never(solve(*a)))
            assert ms == pytest.approx(
                autoplan.balanced_root_plan(cfg, opt, machine, Footprint(), 18)["detail"]["predicted_ms"], rel=1e-9)


class _Never(float):
    """A solving time that never ends the search: every other sum with it is the number's own."""

    def __ge__(self, other):
        return False

    def __mul__(self, other):
        return _Never(float(self) * other)

    def __add__(self, other):
        return _Never(float(self) + other)


def test_a_suite_whose_kernels_wait_for_single_columns_gets_fewer_windows(root):
    # Breakage: 12 km with Grell-Freitas and the lake model at 10 GiB, planned 199 ms in ten windows, took 358.
    cfg, opt = root
    opt, machine = replace(opt, mode="on"), autoplan.Machine(int(8 * GIB), 64 * GIB)
    plain = autoplan.balanced_root_plan(cfg, opt, machine, Footprint(), 18)
    deep = autoplan.balanced_root_plan(replace(cfg, cu_physics=3, sf_lake_physics=1), opt, machine, Footprint(), 18)
    assert deep["ntiles"] <= plain["ntiles"]
    assert deep["detail"]["predicted_ms"] > plain["detail"]["predicted_ms"]
    rates = autoplan.TransferRates(38., 40., 36., 35., 7., 6., 41., device_copy=610.)
    assert autoplan._root_window_ms(replace(cfg, cu_physics=3, sf_lake_physics=1), rates) == pytest.approx(10.5)
    assert autoplan._root_window_ms(cfg, rates) == pytest.approx(2.)


@pytest.mark.parametrize("key,value", [
    ("GPUWM_WRF_EXACT", "1"), ("GPUWM_FAST_DEFAULTS", "0"),
    ("GPUWM_NUMERICS", "strict")])
def test_keep_existing_numerics_and_manual_controls(root, monkeypatch, key, value):
    cfg, opt = root
    assert autoplan.root_host_eligible(cfg, opt)
    for change in (dict(halo=20), dict(nbuffers=1), dict(write_mode="shadow"),
                   dict(pipeline="naive"), dict(resident_snapshot_bytes=1)):
        assert not autoplan.root_host_eligible(cfg, replace(opt, mode="on", **change))
    monkeypatch.setenv(key, value)
    assert not autoplan.root_host_eligible(cfg, opt)


def test_capacity_guards_and_redundancy_limit(root):
    cfg, opt = root
    machine = autoplan.Machine(16 * GIB, 64 * GIB)
    plan = autoplan.balanced_root_plan
    assert plan(cfg, replace(opt, max_redundancy=1.0), machine, Footprint(), 18) is None
    assert plan(cfg, opt, replace(machine, host_bytes=GIB), Footprint(), 18) is None
    assert plan(cfg, opt, replace(machine, vram_bytes=GIB), Footprint(), 18) is None
    assert not autoplan.root_window_footprint(Footprint()).host_window_high_water
    measured = autoplan.root_window_footprint(Footprint(prepared_memory=Memory(root_route=True)))
    assert measured.host_window_high_water
    custom = replace(machine, vram_headroom=.2)
    assert autoplan.budget_for(custom, measured) == custom.vram_budget_bytes


@pytest.mark.parametrize("suite", [
    dict(mp_physics=28, cu_physics=3), dict(mp_physics=6, bl_pbl_physics=1, sf_sfclay_physics=1, sf_surface_physics=2,
                                      num_soil_layers=4),
    dict(use_adaptive_time_step=True), dict(mp_physics=10)])
def test_every_suite_gets_clamped_windows(root, monkeypatch, suite):
    """A 12 km default domain of 434 x 348 computed 1.63 times its cells in windows that slid inwards at the edges."""
    cfg, opt = root
    cfg = replace(cfg, **suite)
    monkeypatch.setattr(streaming, "radiation_footprint", lambda *a, **kw: Footprint())
    assert autoplan.root_host_eligible(cfg, opt)
    decision = streaming.decide(cfg, opt, machine=autoplan.Machine(16 * GIB, 64 * GIB),
                                resident_estimate=object(), allow_resident=False)
    assert decision.stream and decision.detail["balanced_window"]
    assert all((s.cnx, s.cny) == decision.detail["balanced_window"] for s in streaming.tile_specs(cfg, decision))


def test_the_rates_are_read_at_the_padded_rows_the_windows_use():
    # Breakage: 434 and 700 columns were planned at 6 to 10 GB/s for whole rows, which their padded rows take at 50.
    review = type("Review", (), {})()
    for nx in (434, 598, 699, 700):
        loose, padded = (autoplan._transfer_rates(review, nx, 18, flag) for flag in (False, True))
        assert padded.h2d > 3 * loose.h2d and padded.duplex > 2 * loose.duplex
    assert autoplan._transfer_rates(review, 480, 18, True) == autoplan._transfer_rates(review, 480, 18)


def test_a_width_off_128_bytes_is_not_planned_slower_than_its_neighbour(root):
    # Breakage: the same domain with 700 columns in place of 704 went into windows cut both ways, 20 percent slower.
    cfg, opt = root
    opt, machine = replace(opt, mode="on"), autoplan.Machine(int(12 * GIB), 64 * GIB)
    odd, even = (autoplan.balanced_root_plan(replace(cfg, nx=nx), opt, machine, Footprint(), 18) for nx in (700, 704))
    assert odd["detail"]["predicted_ms"] < 1.08 * even["detail"]["predicted_ms"]


def test_two_starts_in_a_row_take_the_same_windows(root, monkeypatch, tmp_path):
    # Breakage: copy rates and free memory a few percent apart chose other windows, whose kernels compiled anew.
    import random

    from tilestream import last_layout

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    cfg, opt = root
    opt, scatter = replace(opt, mode="on"), random.Random(314)

    def start(gib, slower=1., options=opt, noise=.03, **change):
        near = lambda: scatter.uniform(1 - noise, 1 + noise)
        rates = autoplan.TransferRates(*(v / slower * near() for v in (50.3, 26., 49., 22., 20., 4.5, 44.)),
                                       device_copy=640. * near())
        monkeypatch.setattr(autoplan, "_probe_rates", lambda *a, **k: rates)
        machine = autoplan.Machine(int(gib * GIB) - scatter.randrange(60 << 20), 64 * GIB, name="RTX 5070 Ti", probe_device=0)
        plan = autoplan.balanced_root_plan(replace(cfg, **change), options, machine, Footprint(), 18)
        return (plan["nbuffers"], plan["tile_nx"], plan["tile_ny"]), plan["detail"].get("windows_of_last_start", False)

    for nx in (434, 700):
        for gib in (7.5, 12., 15.9):
            first, kept = start(gib, nx=nx)
            assert not kept
            assert [start(gib, nx=nx) for _ in range(4)] == [(first, True)] * 4
    # Each limit has its own windows, a new version none, and a limit the user names plans by itself.
    assert start(15.9, nx=700)[1] and start(7.5, nx=700)[1] and not start(9., nx=700)[1]
    monkeypatch.setattr(last_layout, "PLANNER", 99)
    assert not start(15.9, nx=700)[1]
    assert not start(15.9, nx=700, options=replace(opt, vram_budget_bytes=12 * GIB))[1]
    assert start(15.9, nx=700)[1]
    # Windows chosen on a poor reading are not kept, and the good ones come back with the good rates.
    good = start(12., nx=700)[0]
    assert start(12., 8., noise=0., nx=701) == (start(12., 8., noise=0., nx=701)[0], False)
    assert start(12., nx=700) == (good, True)
    # Three starts in a row at an eighth are the link's own rate.
    kept = [start(12., 8., noise=0., nx=702)[1] for _ in range(5)]
    assert kept == [False, False, False, True, True]


def test_an_unreadable_record_of_layouts_is_no_layout(monkeypatch, tmp_path):
    from tilestream import last_layout

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    last_layout.path().parent.mkdir(parents=True)
    for text in ("", "[]", "{\"a\": 3}", "{\"a\": [[1, 2], [1, 2, 3, \"4\"], [1, 2, 3, 0]]}"):
        last_layout.path().write_text(text)
        assert last_layout.last("a", 1000) == []
    last_layout.keep("a", 1000, (2, 128, 208))
    last_layout.keep("a", 1010, (1, 700, 100))
    last_layout.keep("a", 2000, (2, 128, 208))
    assert last_layout.last("a", 1000) == [(1, 700, 100)] and last_layout.last("a", 1990) == [(2, 128, 208)]
    monkeypatch.setattr(last_layout, "path", lambda: tmp_path / "gpuwm" / "tile-layouts.json" / "no folder")
    last_layout.keep("a", 1000, (1, 10, 10))
    assert last_layout.last("a", 1000) == []


def test_the_probe_waits_for_a_link_that_climbs():
    # Breakage: five copies of an idle link read 2.3 to 30 GB/s where the running forecast had 48, and chose the windows.
    clock = [0.]

    def link(rate):
        def measure():
            clock[0] += .002
            return [rate(clock[0])] * 7
        return lambda: autoplan.settled_rates(measure, lambda: clock[0])

    rates, readings = link(lambda t: 2.3 if t < .1 else 11. if t < .3 else 30. if t < .5 else 48.)()
    assert rates == [48.] * 7 and len(readings) == 1
    # Somebody else's copies hold the link at the end of the first reading: it is read twice and both are told.
    clock[0] = 0.
    rates, readings = link(lambda t: 48. if t < .05 or t > .5 else 12.)()
    assert rates == [48.] * 7 and len(readings) == 2
    # Never longer than twice the limit, however the readings jump.
    clock[0], count = 0., [1.]

    def worse():
        count[0] *= 1.05
        return count[0]
    link(lambda t: worse())()
    assert clock[0] < 2 * autoplan.PROBE_WARM_SECONDS + .1

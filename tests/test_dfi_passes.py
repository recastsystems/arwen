"""What a pass of the digital filter (``dfi_opt``) steps beside the dynamics, and a pass over a tree in tiles.

THE BREAKAGE THIS PREVENTS: with dfi_opt 2 or 3 a run with a fire
(``ifire``) or with observation nudging (``obs_nudge_opt``) stopped in its
first step backward with "the state has no PhysicsDriver", after its
preparation; and a run with nests was filtered whole on the card, so a tree
too large for it could not start.

No card needed; the words of whole and tiled runs are compared on one.
"""
from __future__ import annotations

import contextlib
import sys
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.config import RunConfig


def _run(**changes):
    return replace(RunConfig(nx=120, ny=100, nz=50, dx=3000., dy=3000., ztop=20000., dt=15., run_seconds=1800.,
                             moist=True, mp_physics=8, specified=True, spec_zone=1, relax_zone=4, spec_bdy_width=5),
                   **{"dfi_opt": 3, "dfi_bckstop_seconds": -600, "dfi_fwdstop_seconds": 600, **changes})


BACKWARD = SimpleNamespace(backward=True, start=0, stop=-600)
FORWARD = SimpleNamespace(backward=False, start=-300, stop=600)


# -- fire --------------------------------------------------------------------


def test_a_backward_pass_steps_no_physics_with_a_fire():
    from gpuwm.core.dfi_model import pass_configuration
    from gpuwm.core.physics_inventory import physics_enabled
    cfg = _run(ifire=2, sr_x=4, sr_y=4)
    assert physics_enabled(cfg)
    backward = pass_configuration(cfg, BACKWARD, -15., 0)
    assert backward.ifire == 0 and not physics_enabled(backward)
    assert pass_configuration(cfg, FORWARD, 15., 0).ifire == 2


def test_a_backward_pass_asks_for_no_driver_with_the_nudging_on():
    from gpuwm.core.dfi_model import pass_configuration
    from gpuwm.core.physics_inventory import physics_enabled
    backward = pass_configuration(_run(obs_nudge_opt=1), BACKWARD, -15., 0)
    assert backward.obs_nudge_opt == 1 and not physics_enabled(backward)


def test_a_fire_is_lit_as_many_seconds_into_a_pass_as_into_the_forecast():
    """WRF counts the steps of a pass from 0, and its fire takes the time from that count."""
    from gpuwm.core.dfi_model import ignitions_of_a_pass, pass_configuration
    cfg = _run(ifire=2, sr_x=4, sr_y=4, fire_ignition_start_time1=120., fire_ignition_end_time1=180.,
               fire_ignition_start_time2=300.)
    lit = pass_configuration(cfg, FORWARD, 15., 0)
    assert (lit.fire_ignition_start_time1, lit.fire_ignition_end_time1) == (-180., -120.)
    # The end at the time 0 stays a time: 0 means "not given".
    assert lit.fire_ignition_start_time2 == 0. and 0 < lit.fire_ignition_end_time2 < 1e-20
    assert ignitions_of_a_pass(cfg, 0.) == {} == ignitions_of_a_pass(_run(), -300.)


def test_shallow_convection_rests_in_the_backward_pass_and_deng_is_refused_as_in_wrf():
    from gpuwm.core.dfi_model import backward_configuration
    from gpuwm.dfi_control import validate_dfi
    for scheme in (1, 2, 3, 4, 6):
        validate_dfi(_run(shcu_physics=scheme))
        assert backward_configuration(_run(shcu_physics=scheme), dt=-15.).shcu_physics == 0
    with pytest.raises(ValueError, match="shcu_physics = 5 .*dfi_opt = 3.*dfi_opt = 1"):
        validate_dfi(_run(shcu_physics=5))
    validate_dfi(_run(shcu_physics=5, dfi_opt=1, dfi_bckstop_seconds=0))


# -- nudging toward reports ----------------------------------------------------


def _reports(monkeypatch, cfg, hours):
    from gpuwm.fddaobs import forecast
    fake = SimpleNamespace(asarray=np.asarray, zeros=np.zeros, array=np.array)
    monkeypatch.setitem(sys.modules, "cupy", fake)
    monkeypatch.setattr(forecast, "_module", lambda moist: (SimpleNamespace(get_function=lambda name: name), ""))
    count = len(hours)
    host = np.zeros(14*count, "f4")
    host[3*count:4*count], host[4*count:5*count], host[5*count:6*count] = hours, 1, 1
    return forecast.Reports(cfg, host, {"rows": count}, "id", False, 0.)


def test_every_pass_begins_with_the_reports_of_the_start(monkeypatch):
    cfg = SimpleNamespace(nz=4, ny=5, nx=6, dt=15., obs_ionf=2, obs_parent_grid_ratio=3, obs_levelidn=0,
                          fdda_start=0., fdda_end=60., obs_twindo=.5, obs_idynin=0, obs_dtramp=40., max_obs=100)
    reports = _reports(monkeypatch, cfg, [0., .25, .4, .75, 1.])
    reports.rko[...] = -1
    back = reports.again(SimpleNamespace(**{**vars(cfg), "dt": -15.}), 0.)
    assert back.before_the_start and back.clock[0] == 0 and back.published.tolist() == [0., -15.]
    assert not reports.again(cfg, 300.).before_the_start and reports.again(cfg, -300.).before_the_start
    # 10 min before the start: the reports of hour 0 (WRF's XHOUR), the time itself in the weights, and it nudges.
    frame = back._frame_before_the_start(-600., -15.).tolist()
    assert frame[:5] == (0, 4, 1, 0, 1) and frame[5] == -10. and frame[7] == -.25
    held = back._held
    back._first, back._step = False, 1
    assert back._frame_before_the_start(-615., -15.).tolist()[:5] == (*held, 1, 1, 0)
    assert back._frame_before_the_start(3615., 15.).tolist()[2] == 0       # behind fdda_end


def test_the_physics_of_a_pass_begins_the_nudging_anew():
    from gpuwm.fddaobs import forecast
    asked = []
    owner = SimpleNamespace(reports=SimpleNamespace(again=lambda cfg, start: asked.append(start) or "again"))
    state = SimpleNamespace(_fddaobs_owner=owner, _fddaobs_graph="graph")
    with forecast.started_again(state, SimpleNamespace(obs_nudge_opt=1), -300.):
        assert forecast._WITHIN.get() == ("again", forecast._WHOLE)
        assert state._fddaobs_owner is None and state._fddaobs_graph is None
    assert asked == [-300.] and forecast._WITHIN.get() is None
    # A row slab does not read them by itself: its domain says which reports.
    state = SimpleNamespace(_fddaobs_owner=owner, _fddaobs_graph="graph")
    with forecast.within("the domain", (0, 0)), forecast.started_again(state, SimpleNamespace(obs_nudge_opt=1), 0.):
        assert forecast._WITHIN.get() == ("the domain", (0, 0))
    assert asked == [-300.]
    # Without nudging, nothing.
    with forecast.started_again(SimpleNamespace(), SimpleNamespace(), 0.):
        assert forecast._WITHIN.get() is None


# -- a nest that starts later --------------------------------------------------


def _domain(gid, start=0, den=20):
    return SimpleNamespace(cfg=SimpleNamespace(grid_id=gid, run=SimpleNamespace(dfi_write_filtered_input=True)),
                           clock=SimpleNamespace(spec=SimpleNamespace(start_ticks=start * den), tick_den=den),
                           children=[], parent=None)


def test_a_nest_that_starts_later_waits():
    """WRF opens a nest when its start time has come (nests_to_open)."""
    from gpuwm.core.dfi_initialization import _waiting_nests
    assert _waiting_nests([_domain(1), _domain(2), _domain(3, 3600), _domain(4, 300)]) == {3, 4}


def test_a_pass_leaves_out_a_nest_that_waits(monkeypatch):
    """Red before: the nest dated an hour later took every step of the pass, forced by the parent of now."""
    from gpuwm.core import dfi_graph
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(cuda=SimpleNamespace(
        MemoryPool=lambda: SimpleNamespace(malloc=None), using_allocator=lambda malloc: contextlib.nullcontext())))
    monkeypatch.setattr(dfi_graph, "capture_enabled", lambda: False)
    monkeypatch.setattr(dfi_graph, "_prepare_external_clock", lambda *a: None)
    done, nothing = [], contextlib.nullcontext()
    for name, given in {"dfi_runtime": {"load": lambda: None}, "dycore": {"step": lambda state, cfg: done.append(("step", cfg))},
                        "deferred_device_checks": {"collecting": lambda checks: nothing},
                        "health_ledger": {"deferring": lambda ledger: nothing, "HealthLedger": lambda label: None}}.items():
        monkeypatch.setitem(sys.modules, "gpuwm.core." + name, SimpleNamespace(**given))

    class Clock:
        ticks, elapsed_seconds_fp32 = 0, np.float32(0.)

        def __init__(self, by):
            self.by = by

        def prepare_step(self):
            pass

        def advance(self):
            self.ticks += self.by

    def binding(gid):
        note = lambda what: lambda *a, **k: done.append((what, gid))
        return SimpleNamespace(accumulate=lambda c: None, import_filtered=note("import"), native=SimpleNamespace(
            advance=lambda: None, reset=note("reset")))

    root, early, late, within = (_domain(gid) for gid in (1, 2, 3, 4))
    root.children, late.children = [early, late], [within]
    for node, by in ((root, 3), (early, 1), (late, 1), (within, 1)):
        node.clock, node.state = Clock(by), SimpleNamespace()
        node.parent = None if node is root else root
        node.coupler = SimpleNamespace(force=lambda child: done.append(("force", child.cfg.grid_id)))
    model = SimpleNamespace(root=root, walk_parent_first=lambda: iter((root, early, late, within)))
    stream = type("Stream", (), {"synchronize": lambda self: None, "__enter__": lambda self: self,
                                 "__exit__": lambda self, *exc: False})()
    dfi_graph.capture_tree_pass(model, {1: "d01", 2: "d02"}, {1: binding(1), 2: binding(2)}, {1: None, 2: None},
                                SimpleNamespace(stop_ticks=6), stream=stream, reset=True, backward=False)
    assert done == [("step", "d01"), ("force", 2), *[("step", "d02")] * 3] * 2 + [
        ("reset", 1), ("import", 1), ("reset", 2), ("import", 2)]


def test_a_nest_that_waits_has_no_filtered_input(monkeypatch):
    from gpuwm.core.dfi_output import DfiOutput
    from gpuwm.io import wrfout
    tree = [_domain(1), _domain(2, 3600)]
    monkeypatch.setattr(wrfout, "_device_state_frame", lambda *a, **k: {})
    model = SimpleNamespace(walk_parent_first=lambda: tuple(tree),
                            _prepared_by_grid_id={1: SimpleNamespace(), 2: SimpleNamespace()})
    for node in tree:
        node.state = None
    out, written = DfiOutput(model, None, ".", waiting={2}), []
    out._initialized_prepared = lambda node, *a: written.append(node.cfg.grid_id)
    out.initialized(300)
    assert written == [1]


# -- a tree with domains in tiles --------------------------------------------------


def _leg(**given):
    from gpuwm.core.dfi_tiles import StreamedFilter
    leg = StreamedFilter(SimpleNamespace(store={}, geography={}), None, SimpleNamespace(store="host"))
    vars(leg).update(given)
    return leg


@pytest.mark.parametrize("strict", [False, True])
def test_a_nest_takes_the_sample_between_two_calls_twice(monkeypatch, strict):
    """WRF's walk samples a nest at the end of each call and at the begin of the next, at one state."""
    import gpuwm.wrf_exact
    monkeypatch.setattr(gpuwm.wrf_exact, "ENABLED", strict)
    clock = SimpleNamespace(step_count=0, elapsed_seconds_fp32=np.float32(0.))
    seen, alone = [], []
    leg = _leg(node=SimpleNamespace(clock=clock, state=SimpleNamespace()), driven=None,
               finished=SimpleNamespace(phase=SimpleNamespace(start=0), interval=SimpleNamespace(steps=6), sampled_again=[]),
               sampler=SimpleNamespace(index=None, times=None), seconds=0.)
    leg.ledger = SimpleNamespace(drain=lambda: None)
    monkeypatch.setattr("gpuwm.core.health_ledger.deferring", lambda ledger: contextlib.nullcontext())
    leg.owner = lambda *a: seen.append((leg.sampler.index, leg.sampler.times))
    leg.owner.impose_clock, leg.owner._run = lambda *a, **k: None, SimpleNamespace(cfg=None)
    leg._sample_store = alone.append
    for _ in range(2):                  # two calls of three steps
        for _ in range(3):
            leg.step()
            clock.step_count += 1
        leg.sample_again()
    twice = 1 if strict else 2          # there the forcing changes the state between the two, and the first is by itself
    assert seen == [(0, 1), (1, 1), (2, 1), (3, twice), (4, 1), (5, 1)]
    assert alone == ([3] if strict else []) and leg.finished.sampled_again == [3]       # the last one is the turn's


def test_a_slab_in_a_tree_reads_the_ground_its_nest_gave_back(monkeypatch):
    from gpuwm.core import streaming
    from tilestream import driver
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(asarray=np.asarray))
    monkeypatch.setattr(streaming, "streamed_store_inventory", lambda: lambda state, names: {})
    monkeypatch.setattr(driver, "geography_inventory", lambda state: {"setup/ht": state.ht, "setup/znu": state.znu})
    for node, ground in ((None, 0.), ("a tree", 7.)):
        leg = _leg(node=node, cfg=SimpleNamespace(ny=6), _fill=SimpleNamespace(domain_carriers=set()))
        leg.bundle.geography.update({"setup/ht": np.full((6, 4), 7.), "setup/znu": np.ones(3)})
        slab = SimpleNamespace(ht=np.zeros((2, 4)), znu=np.zeros(3))
        leg._load(slab, 2, 2)
        assert (slab.ht == ground).all() and not slab.znu.any()


def test_the_windows_of_the_forecast_are_cut_behind_the_filter(monkeypatch):
    from gpuwm.core import dfi_tiles, streaming
    done = []
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(
        get_default_memory_pool=lambda: SimpleNamespace(free_all_blocks=lambda: None)))
    monkeypatch.setattr(streaming, "publish_store", lambda state, owner: done.append(("published", state)))

    class Owner:
        def __init__(self, gid):
            self.gid, self._reconstruction_reservation = gid, "room"
            self.tiled_run = SimpleNamespace(close=lambda: done.append(("closed", gid)))

        def rebind_after_reconstruction(self, windows, *, state):
            self._reconstruction_reservation = None
            done.append((windows, state))

    nodes = [SimpleNamespace(cfg=SimpleNamespace(grid_id=gid), state=f"state {gid}") for gid in (1, 2, 3)]
    model = SimpleNamespace(walk_parent_first=lambda: iter(nodes))
    owners = {1: Owner(1), 3: Owner(3)}
    legs = {gid: SimpleNamespace(bundle=f"store {gid}") for gid in (1, 3)}
    dfi_tiles.filter_tree(model, legs, owners, lambda: done.append(("passes", sorted(model._streamed_filters))),
                          lambda node, bundle: f"windows of {bundle}")
    assert done == [("closed", 1), ("closed", 3), ("passes", [1, 3]), ("windows of store 1", "state 1"),
                    ("published", "state 1"), ("windows of store 3", "state 3"), ("published", "state 3")]
    assert not hasattr(model, "_streamed_filters") and owners[3]._reconstruction_reservation == "room"


def test_a_filtered_tree_starts_in_rows_as_one_without_a_filter(monkeypatch):
    """Red before: every domain with dfi_opt was built whole on the card, and the tree was admitted whole."""
    from gpuwm.core import tiles_runtime
    monkeypatch.setattr("gpuwm.runtime._runtime_preparation_source", lambda: None)
    domains = tuple(SimpleNamespace(grid_id=gid, run=_run(), tiles=None) for gid in (1, 2))
    decisions = {gid: SimpleNamespace(stream=gid == 2, store="host") for gid in (1, 2)}
    exp = SimpleNamespace(domains=domains, nudging=None)
    tiles = tiles_runtime.runtime_tiles(exp, decisions, outdir="out", filtered=True)
    assert tiles.starts_in_rows(domains[1]) and not tiles.whole_first and tiles.filters == {}
    # A domain in tiles that is built whole for another reason has no rows to begin a pass from: the tree is filtered whole.
    exp.domains = (domains[0], SimpleNamespace(grid_id=2, run=_run(aercu_opt=1), tiles=None))
    tiles = tiles_runtime.runtime_tiles(exp, decisions, outdir="out", filtered=True)
    assert tiles.whole_first and tiles.filters is None


def test_a_nest_in_tiles_is_forced_backward_in_time(monkeypatch):
    """Red before: a backward step of a parent was refused where the strips are built window by window."""
    from gpuwm.core import nest
    asked = []
    monkeypatch.setattr(nest, "bdy_interp1", lambda *a, allow_backward=False, **k: asked.append(allow_backward) or {
        "south": ()})
    monkeypatch.setattr(nest, "transition_handles_field", lambda *a: False)
    coupler = nest.NestCoupler.__new__(nest.NestCoupler)
    run = SimpleNamespace(spec_zone=1, relax_zone=4, spec_bdy_width=5)
    coupler.microphysics_transition = None
    coupler._force_windows = lambda kind: [("south", None, (), None, None)]
    fields = SimpleNamespace(coupled=lambda *a: None)
    for backward in (True, False):
        clock = SimpleNamespace(_dfi_backward=backward)
        coupler.child_node = SimpleNamespace(cfg=SimpleNamespace(run=run), clock=clock, parent=SimpleNamespace(
            clock=SimpleNamespace(dt_fp32=-15., step_ticks=-15)))
        coupler._force_windowed("u", {"south": (np.zeros(()),)}, fields, fields)
    assert asked == [True, False]


def test_the_filters_own_history_takes_its_rows_without_a_fire(monkeypatch):
    """A row slab has no fire: its clocks stopped the first frame of a filter with a fire in tiles."""
    from gpuwm.core.dfi_tiles import StreamedFilter
    from tilestream import physics_inventory
    given, leg = [], object.__new__(StreamedFilter)
    monkeypatch.setattr(physics_inventory, "set_carrier_scalars", lambda state, scalars: given.append(dict(scalars)))
    leg.walk = lambda visit: visit("slab", 0, 0, 4)
    leg._open = leg._load = leg._frame_rows = lambda *a, **k: None
    leg._add_fire = lambda book, scalars: book.update(fire=scalars["fire_clocks"])
    leg._add_ocean = lambda book: None
    leg._whole_gusts = lambda book: book
    assert leg.frame_of_store({"step_index": 3, "fire_clocks": "whole", "fire_header": "whole"}) == {"fire": "whole"}
    assert given == [{"step_index": 3}]


@pytest.mark.parametrize("parent, edges, dtbc", [(None, True, 300.), (None, False, 0.), ("root", True, 0.)])
def test_the_forecast_goes_on_in_its_boundary_record_behind_the_filter(parent, edges, dtbc):
    """In tiles the outermost domain began again at the start of its boundary record after dfi_opt = 1."""
    from gpuwm.core.dfi_initialization import _forecast_clock
    clock = SimpleNamespace(tick_den=4, ticks=0, step_count=40, dtbc_fp32=7.)
    clock.mark_force = lambda: setattr(clock, "dtbc_fp32", 0.)
    node = SimpleNamespace(parent=parent, clock="of the filter")
    _forecast_clock(node, clock, 300, edges_from_files=edges)
    assert node.clock is clock and (clock.ticks, clock.dfi_start_ticks, clock.step_count) == (1200, 1200, 0)
    assert clock.dtbc_fp32 == dtbc


# -- what a domain has once: a wind farm, rivers, an ocean -----------------------


class _Sea:
    def __init__(self, shape):
        self.shape = shape


def _shared(monkeypatch, *, physics, ocean=None):
    from gpuwm.core.dfi_tiles import _OneForTheDomain
    from gpuwm.ocean import windows
    monkeypatch.setattr(windows, "DomainOcean", _Sea)
    owner = SimpleNamespace(rivers="the map", farm=SimpleNamespace(anew=lambda: "the farm again"), ocean=ocean)
    return _OneForTheDomain(owner, SimpleNamespace(obs_nudge_opt=0, nx=120), -300., physics=physics)


def test_a_slab_that_starts_its_physics_is_told_what_the_domain_has_once(monkeypatch):
    """Red before: it took itself for a whole domain, and put all the turbines on its own rows."""
    from gpuwm.core import wind_windows
    from gpuwm.hydro import windows as hydro_windows
    from gpuwm.ocean import windows as ocean_windows
    shared = _shared(monkeypatch, physics=True)
    with shared.within(None, 40, 12):
        farm, place = wind_windows.bound()
        assert farm == "the farm again" and place.key == wind_windows.Place.rows(40, 12, 120).key
        rivers = hydro_windows._ROLE.get()
        assert rivers.grid == "the map" and rivers.owner is None
        assert ocean_windows.bound() == (None, place)
    assert wind_windows.bound() is None and hydro_windows._ROLE.get() is None and ocean_windows.bound() is None
    with _shared(monkeypatch, physics=False).within(None, 40, 12):      # backward: no physics starts
        assert wind_windows.bound() is None and hydro_windows._ROLE.get() is None and ocean_windows.bound() is None


def test_the_ocean_is_made_again_from_the_store_behind_the_slabs(monkeypatch):
    made = []
    came_with = _Sea((100, 120))
    came_with.remake = made.append
    shared = _shared(monkeypatch, physics=True, ocean=came_with)
    assert shared.ocean is not came_with and shared.ocean.shape == (100, 120) and not made
    shared.make_ocean()
    assert made == [shared.ocean]
    parents = SimpleNamespace()         # the sea a nest reads is its parent's
    shared = _shared(monkeypatch, physics=True, ocean=parents)
    shared.make_ocean()
    assert shared.ocean is parents


def test_a_frame_of_the_filter_takes_the_sea_from_the_whole_domain(monkeypatch):
    """Red before: a row slab was asked for the rows of an ocean that is made only when all slabs stand."""
    from gpuwm.core import severe_diagnostics, start_surface
    from gpuwm.core.dfi_tiles import StreamedFilter
    from gpuwm.io import wrfout
    from gpuwm.ocean import windows
    leg, part = object.__new__(StreamedFilter), object()
    state = SimpleNamespace(physics=SimpleNamespace(ocean=part))
    monkeypatch.setattr(severe_diagnostics, "at_start", lambda state: False)
    monkeypatch.setattr(start_surface, "fill", lambda fields, state: fields)
    monkeypatch.setattr(wrfout, "_device_state_frame", lambda state, **k: {} if state.physics.ocean is None else 1/0)
    leg._frame_rows(state, {}, 0, 4, 0, 4)
    assert state.physics.ocean is part
    sea = SimpleNamespace(frame_rows=lambda land: {"sea/HS": land + 1})
    monkeypatch.setattr(windows, "domain_of", lambda driver: sea if driver == "the driver" else None)
    leg.bundle = SimpleNamespace(template=SimpleNamespace(physics="the driver"), store={"fields/xland": np.ones((2, 3))})
    book = {}
    leg._add_ocean(book)
    assert list(book) == ["HS"] and (book["HS"] == 2).all()


@pytest.mark.parametrize("dfi_opt", [0, 3])
def test_a_farm_can_be_set_up_again_for_a_filter(monkeypatch, dfi_opt):
    """Its turbines hold the power of the last step; a new physics driver has a new farm."""
    from gpuwm.core import wind_farm, wind_windows
    asked = []
    monkeypatch.setattr(wind_farm, "attach_wind_farm", lambda cfg, shape, **k: (asked.append(k["latitude"]) or "farm", {}))
    monkeypatch.setattr(wind_windows, "DomainFarm", lambda farm: SimpleNamespace(farm=farm, anew=None))
    cfg = _run(wind_farm_scheme="fitch", wind_farm_table="turbines.json", dfi_opt=dfi_opt)
    farm = wind_windows.place_farm(cfg, None, latitude="lat", longitude="lon")
    assert (farm.anew is None) == (dfi_opt == 0)
    if dfi_opt:
        again = farm.anew()
        assert again is not farm and again.farm == "farm" and asked == ["lat", "lat"]


def test_a_backward_pass_in_tiles_leaves_ocean_rivers_and_turbines_alone(monkeypatch):
    """Red before: the windows of that pass have no physics, and the run stopped looking for the farm of one."""
    from gpuwm.core import streaming
    from gpuwm.core.dfi_model import pass_configuration
    from gpuwm.ocean import windows
    seen = []
    monkeypatch.setattr(windows, "domain_of", seen.append)
    monkeypatch.setattr(streaming, "cannot_run_in_tiles", lambda *a, **k: None)
    for phase, dt in ((BACKWARD, -15.), (FORWARD, 15.)):
        with pytest.raises(streaming.StreamingRefused, match="does not stream"):
            streaming.attach(None, pass_configuration(_run(), phase, dt, 0), SimpleNamespace(stream=False),
                             tile_state_factory=None, store={}, template=SimpleNamespace(physics="the driver"))
    assert seen == [None, "the driver"]


@pytest.mark.parametrize("change, cards", [
    ({}, (2, 5)), ({"ifire": 2, "fs_firebrand_gen_lim": 7}, (2,)), ({"obs_nudge_opt": 1}, (2,))])
def test_what_is_worked_for_the_whole_domain_is_filtered_on_the_first_card(change, cards):
    """Red before: a fire or reports with a filter over two cards stopped, though both run divided."""
    from tilestream.cards import cards_that_share
    cfg = SimpleNamespace(**{**vars(_run()), **change})
    assert cards_that_share(cfg, (2, 5)) == cards


def test_only_the_passes_before_the_split_go_to_the_first_card(monkeypatch):
    from gpuwm import prepared_single_domain_forecast as single
    asked = []
    monkeypatch.setattr(single.streaming, "decide_over_cards", lambda exp, table, cards, **k: asked.append(cards))
    monkeypatch.setattr(single, "_stream_producer_reserve", lambda head: 0)
    monkeypatch.setattr(single, "_stream_reserved_machine", lambda machine, *a, **k: machine)
    monkeypatch.setattr("tilestream.autoplan.Machine.detect", lambda **k: SimpleNamespace(vram_bytes=1))
    exp = SimpleNamespace(devices=SimpleNamespace(local_device_ids=lambda: (2, 5)))
    cfg = SimpleNamespace(**{**vars(_run()), "ifire": 2, "fs_firebrand_gen_lim": 7})
    for before in (False, True):
        single._cards_stream_decision(exp, cfg, SimpleNamespace(host_budget_bytes=None), reason="", before_the_split=before)
    assert asked == [(2, 5), (2,)]

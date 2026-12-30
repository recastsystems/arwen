"""The digital filter (``dfi_opt``) of a run in tiles.

THE BREAKAGE THIS PREVENTS: a run with ``dfi_opt`` lost its ``[tiles]`` table,
on two of three roads without a line in the log, and ``[devices]`` was refused.
A domain larger than the card could not be filtered at all.  A domain in tiles
now runs the filter's passes through the tile stepper, alone or beside the
other domains of its tree.

No card needed; the words of whole and tiled runs are compared on one.
"""
from __future__ import annotations

import ast
from dataclasses import make_dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.config import RunConfig
from gpuwm.core import dfi_memory, streaming

ROOT = Path(__file__).resolve().parents[1]


def _run(**changes):
    return replace(RunConfig(nx=120, ny=100, nz=50, dx=3000., dy=3000., ztop=20000., dt=15., run_seconds=1800.,
                             moist=True, mp_physics=8, specified=True, spec_zone=1, relax_zone=4, spec_bdy_width=5),
                   **{"dfi_opt": 3, "dfi_bckstop_seconds": -600, "dfi_fwdstop_seconds": 600, **changes})


def _experiment(domains=1, mode="on", **changes):
    Domain = make_dataclass("Domain", ["run", "grid_id", "tiles"])
    Experiment = make_dataclass("Experiment", ["tiles", "domains", "root", "devices"])
    rows = tuple(Domain(_run(**changes), number + 1, None) for number in range(domains))
    return Experiment(streaming.StreamingOptions(mode=mode), rows, rows[0], None)


@pytest.mark.parametrize("module", ["gpuwm/runtime.py", "gpuwm/prepared_domain_tree_forecast.py",
                                    "gpuwm/prepared_single_domain_forecast.py"])
def test_no_runner_takes_the_table_away(module):
    text = (ROOT / module).read_text(encoding="utf-8")
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.If) and "dfi_opt" in ast.get_source_segment(text, node.test):
            body = "".join(ast.get_source_segment(text, child) for child in node.body)
            assert "tiles=streaming.OFF" not in body.replace("_dfi_streaming", "streaming"), body


def test_a_pass_keeps_the_sea_of_the_start_and_the_forecast_gets_its_records_back():
    """THE BREAKAGE: with sst_update = 1 the filter started its physics again without the records and the run stopped
    ("sst_update=1 needs surface_analysis"); a pass also steps before the time of the first record."""
    from gpuwm.core import sea_windows
    from gpuwm.core.dfi_model import pass_configuration
    cfg = _run(sst_update=1, surface_analysis="records/manifest.json")
    for backward, dt in ((True, -10.0), (False, 10.0)):
        stepped = pass_configuration(cfg, SimpleNamespace(backward=backward, start=-600.), dt, 0)
        assert (stepped.sst_update, stepped.surface_analysis) == (0, "")
    whole = SimpleNamespace(device=(None, None))
    with sea_windows.again(whole):
        assert sea_windows.bound() == (whole, None)
    domain = sea_windows.DomainSea(shape=(6, 4))
    slab = sea_windows.SeaWindow(domain, cfg, (3, 4), "rows 3 to 6")
    with sea_windows.again(slab):
        assert sea_windows.bound() == (domain, "rows 3 to 6")
    with sea_windows.again(None):
        assert sea_windows.bound() is None


def test_a_slab_gives_the_domain_its_start_once():
    """THE BREAKAGE: the filter's last turn would give the sea its passes left, where a whole domain keeps the start's."""
    from gpuwm.core.sea_windows import DomainSea
    from gpuwm.core.wind_windows import Place
    domain = DomainSea(shape=(5, 3))
    first, last = Place.rows(0, 2, 3), Place.rows(2, 3, 3)
    assert not domain.knows(first)
    domain.give(first, None, 0.0, sst=np.full((2, 3), 290.0, np.float32))
    assert domain.knows(first) and not domain.knows(last)
    domain.give(last, None, 0.0, sst=np.full((3, 3), 291.0, np.float32))
    assert domain.knows(last) and (domain.given["sst"][:2] == 290.0).all()


def test_the_passes_stream_where_a_domain_is_split_over_cards(monkeypatch):
    """``[devices]`` gives the passes no tiles of their own: they stream over its cards."""
    from gpuwm import prepared_single_domain_forecast as single
    asked = []
    monkeypatch.setattr(single, "_cards_stream_decision",
                        lambda exp, cfg, options, **_: asked.append(options) or "streams over the cards")
    exp = _experiment(mode="off")
    assert single._filter_tiling(exp, exp.root.run, None, None) == "streams over the cards"
    assert (asked[0].mode, asked[0].store) == ("on", "host")
    own = SimpleNamespace(stream=True)
    assert single._filter_tiling(exp, exp.root.run, own, None) is own
    assert single._filter_tiling(exp, exp.root.run, own, "cards") == "cards"


def test_the_sums_are_priced_in_the_windows_and_in_main_memory():
    cells = 120*100*50
    card, host = dfi_memory.cell_bytes(_run(dfi_write_filtered_input=False))
    # u v w ph t tke and five species of mp 8 with its ice and rain numbers, in single precision, and WRF's t.
    names = dfi_memory.window_shapes(_run())
    assert {"sum/mu_2", "sum/u_2", "sum/t_2", "sum/QVAPOR", "native/t_2"} <= set(names)
    assert card*cells == 4*sum(np.prod(shape) for shape in names.values())
    assert host*cells == 4*sum(np.prod(shape) for name, shape in names.items() if name.startswith("sum/"))
    assert dfi_memory.window_shapes(_run(dfi_opt=0)) == {}
    kept = dfi_memory.cell_bytes(_run(dfi_write_filtered_input=False, dfi_savehydmeteors=1))
    assert kept[1] > 4*3 and "sum/p" in dfi_memory.window_shapes(_run(dfi_savehydmeteors=1))


def test_a_window_of_a_filtered_run_costs_more_than_one_without(monkeypatch):
    plain, filtered = (streaming.radiation_footprint(_run(dfi_opt=opt), None) for opt in (0, 3))
    card, host = dfi_memory.cell_bytes(_run())
    grown = {name: getattr(filtered, name) - getattr(plain, name) for name in vars(plain)
             if isinstance(getattr(plain, name), (int, float)) and getattr(plain, name) != getattr(filtered, name)}
    assert sorted(grown.values()) == pytest.approx(sorted((card, host)))


def test_a_slab_is_not_priced_with_what_a_step_needs():
    from gpuwm.experiment import DomainConfig
    names = {field for field in DomainConfig.__dataclass_fields__}
    domain = SimpleNamespace(run=_run(ra_lw_physics=4, ra_sw_physics=4), **{
        name: None for name in names - {"run"}} | {"history_interval_s": 600.})
    whole, slab = (dfi_memory.startup_shapes(domain, step_seconds=15., store_slab=flag) for flag in (False, True))
    assert "graph_descriptor_bound" in whole and "graph_descriptor_bound" not in slab
    assert set(slab) < set(whole) and all(slab[name] == whole[name] for name in slab)


def test_a_checkpoint_in_tiles_names_the_filtered_start():
    """A run in tiles wrote checkpoints without it, and a run carried on from one counted its steps from zero."""
    from tilestream.checkpoint import driver_restart_header, restart_scalars
    scalars = dict(call_counts={"radiation": 1}, ysu_nan_guard_fires=0, microphysics_updates=2, _dfi_physics_epoch=300.)
    header = {"elapsed_seconds": 900., "driver": driver_restart_header(scalars)}
    assert header["driver"]["dfi_physics_epoch"] == 300.
    read = restart_scalars(header)
    assert (read["_dfi_physics_epoch"], read["domain_start_offset"]) == (300., 300.)
    del scalars["_dfi_physics_epoch"]
    header["driver"] = driver_restart_header(scalars)
    assert "dfi_physics_epoch" not in header["driver"] and "_dfi_physics_epoch" not in restart_scalars(header)


def test_the_digest_of_a_store_names_the_filtered_start():
    from gpuwm.state_digest import canonical_store_digest
    clock = SimpleNamespace(dtbc_fp32=np.float32(300.))
    store = {"state/u": np.zeros((2, 3, 4), np.float32)}
    plain, filtered = (canonical_store_digest(store, {"elapsed_seconds": 300., **more}, clock)
                       for more in ({}, {"_dfi_physics_epoch": 300.}))
    assert plain != filtered


def test_the_windows_carry_the_filtered_start_as_a_clock():
    from tilestream import held_state
    assert "DomainState._dfi_physics_epoch" in held_state.PUT_BACK
    from gpuwm.io.restart import classify_state_attr
    for name in ("_dfi_sums", "_dfi_held", "_dfi_native", "_dfi_diagnostics", "_dfi_boundary_start", "_dfi_constant_tables"):
        assert classify_state_attr(name) == "infra"


def test_a_domain_that_moves_to_main_memory_leaves_the_filters_inputs():
    assert "_dfi_physics_initialization" in streaming.STAYS_WITH_THE_WHOLE_DOMAIN


def test_the_hourly_maxima_are_off_in_a_backward_pass():
    """A backward pass as long as the history interval stopped with a division by zero."""
    from gpuwm.core.dfi_model import backward_configuration
    from gpuwm.core.nwp_diagnostics import window_weight
    with pytest.raises(ZeroDivisionError):
        window_weight(-585., -15., 600., fixed_step=True)
    assert backward_configuration(_run(nwp_diagnostics=1), dt=-15.).nwp_diagnostics == 0


def test_the_history_of_a_pass_is_written_frame_by_frame():
    """Main memory holds one frame of a tiled domain; every file still names the pass's first as its start."""
    from gpuwm.core.dfi_output import DfiOutput
    cfg = SimpleNamespace(grid_id=1, run=_run(dfi_write_dfi_history=True))
    clock = SimpleNamespace(tick_den=1, spec=SimpleNamespace(history_offset_due=lambda offset: offset % 300 == 0))
    node = SimpleNamespace(cfg=cfg, clock=clock)
    from datetime import datetime
    out = DfiOutput(SimpleNamespace(walk_parent_first=lambda: (node,)), datetime(2026, 1, 1), ".")
    written = []
    out._write = lambda node, elapsed, fields, path, phase, *, start_seconds: written.append(
        (elapsed, fields, phase, start_seconds))
    backward = SimpleNamespace(backward=True, start=0, stop=-600)
    history = out.of_store(node)
    times = tuple(range(0, -600, -15))
    history.begin((*times, -600), backward)
    for elapsed in (*times, -600):
        if history.due(elapsed, backward):
            history.take(elapsed, backward, {"at": elapsed})
            assert not history.due(elapsed, backward)
    assert written == [(at, {"at": at}, "backward", -600) for at in (0, -300, -600)] and out.frames == []


def test_a_window_takes_the_whole_domains_road():
    from gpuwm.core.dfi_tiles import SameRoadAsWhole, inventory_with_sums
    marker = SameRoadAsWhole()
    assert marker.prepare_stage() is None and marker.finish_stage(None) is None
    rule = inventory_with_sums(lambda state, names: {"state/u": 1})
    assert rule(SimpleNamespace(), None) == {"state/u": 1}
    assert rule(SimpleNamespace(_dfi_sums={"dfi/u_2": 2}), None) == {"state/u": 1, "dfi/u_2": 2}
    assert rule(SimpleNamespace(_dfi_sums={"dfi/u_2": 2}), {"state/u"}) == {"state/u": 1}


def test_a_tree_restored_whole_divides_after_its_filter(monkeypatch):
    """The split grids of such a tree used to be refused by one door and built in slabs before the filter by the other."""
    from gpuwm.core import streaming, tiles_runtime
    monkeypatch.setattr("gpuwm.core.streamed_relocation.mark_reconstruction_nodes", lambda nodes, exp: None)
    monkeypatch.setattr(streaming, "attach_from_store", lambda *a, **k: pytest.fail("a split grid was given tiles"))
    divide = lambda node, bundle: SimpleNamespace(cut_from=bundle)
    tiles = tiles_runtime.runtime_tiles(None, {}, split={1: divide, 2: divide})
    assert tiles.grid_ids == {1, 2} and tiles.whole_first and tiles.filters is None
    node = SimpleNamespace(cfg=SimpleNamespace(grid_id=2))
    tiles._stores[2] = bundle = SimpleNamespace(setup_thb="base")
    tiles.attach(node)
    assert tiles.steppers[2].cut_from is bundle and tiles.steppers[2]._original_setup_thb == "base"
    assert tiles_runtime.runtime_tiles(None, {}) is None


@pytest.mark.parametrize("halo", [0, 1])
def test_a_slab_reads_the_rows_it_shares_as_the_pass_left_them(monkeypatch, halo):
    """The slab before it has written the shared face of v back by then: the last sample of that face was the filtered wind."""
    import sys
    import numpy as np
    from gpuwm.core import dfi_tiles, streaming
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(asarray=np.asarray))
    monkeypatch.setattr(streaming, "streamed_store_inventory", lambda: lambda state, names: vars(state))
    left = {"v": np.arange(7, dtype=np.float32).reshape(1, 7, 1), "t": np.arange(6, dtype=np.float32).reshape(1, 6, 1),
            "count": np.array([3.0], np.float32)}
    bundle = SimpleNamespace(store={name: value.copy() for name, value in left.items()})
    streamed = dfi_tiles.StreamedFilter(bundle, None, SimpleNamespace(store="host"))
    streamed.cfg, streamed._fill = SimpleNamespace(ny=6), SimpleNamespace(domain_carriers={"count"})
    for j0, rows in ((0, 2), (2, 2), (4, 2)):
        first = max(0, j0 - halo)
        height = min(6, j0 + rows + halo) - first
        slab = SimpleNamespace(v=np.empty((1, height + 1, 1), np.float32), t=np.empty((1, height, 1), np.float32),
                               count=np.empty(1, np.float32))
        streamed._load(slab, first, height, following=(max(0, j0 + rows - halo), j0 + rows))
        assert np.array_equal(slab.v, left["v"][:, first:first + height + 1])
        assert np.array_equal(slab.t, left["t"][:, first:first + height]) and slab.count[0] == 3
        for name, row in (("v", slice(j0, j0 + rows + 1)), ("t", slice(j0, j0 + rows))):
            bundle.store[name][:, row] = -1
        bundle.store["count"][:] = -1


def test_a_carry_on_in_tiles_counts_its_radiation_calls_from_the_filtered_start(monkeypatch):
    """Counted from zero the next call looked late, radiation ran on the first step of the carry-on, and every field left the run."""
    from gpuwm.core.streaming import StreamedDomain
    asked = []
    monkeypatch.setattr("gpuwm.io.restart.call_when_the_next_is_late",
                        lambda driver, cfg, header, *, start_offset=0.: asked.append(start_offset))
    monkeypatch.setattr("gpuwm.radiation_phase.call_on_the_first_step", lambda *a: None)
    monkeypatch.setattr("gpuwm.core.cam_ozone.forget_ozone_transfer", lambda state: None)
    monkeypatch.setattr("gpuwm.core.hail.adopt_generation", lambda *a: None)
    for held, start in ((300., 300.), (None, 0.)):
        domain = StreamedDomain.__new__(StreamedDomain)
        domain._state = SimpleNamespace(physics=object(), domain_start_offset=0.)
        domain._run = SimpleNamespace(cfg=None, reseed_clock=lambda scalars: None)
        domain.scalars = {}
        domain.apply_restart(SimpleNamespace(
            header={}, apply=lambda: domain.scalars.update({} if held is None else {"_dfi_physics_epoch": held})))
        assert asked.pop() == start == domain._state.domain_start_offset


def test_the_nodes_state_names_the_filtered_start_after_a_carry_on():
    """The windows take it from there before every step; the state of a domain in tiles did not have it."""
    from gpuwm.core.state import refresh_model_time
    from gpuwm.io.restart import _count_from_the_filtered_start
    for epoch, start in ((300., 300.), (None, 0.)):
        clock = SimpleNamespace(ticks=9600, tick_den=8, step_ticks=120, dfi_start_ticks=None,
                                spec=SimpleNamespace(start_ticks=0))
        node = SimpleNamespace(clock=clock, state=SimpleNamespace(elapsed_seconds=0.))
        _count_from_the_filtered_start(node, {"driver": {} if epoch is None else {"dfi_physics_epoch": epoch}})
        refresh_model_time(node.state, clock)
        assert (node.state.elapsed_seconds, node.state.domain_start_offset) == (1200., start)
        assert clock.dfi_start_ticks == start * 8


def test_a_filtered_nest_leaves_the_card_without_the_filters_tables(monkeypatch):
    """Its last pass left them on the state, and the windows refused a nest that brings tables of its own."""
    from gpuwm.core import streaming, tiles_runtime
    monkeypatch.setattr("gpuwm.core.uh_diag.reserve_follower_windows", lambda exp, node: None)
    brought = []
    monkeypatch.setattr(streaming, "move_domain_to_host", lambda state, run, scratch_scope=None: (
        brought.append(state.lateral_boundaries), "view"))
    monkeypatch.setattr(tiles_runtime, "_with", lambda record, **changes: record)
    tiles = tiles_runtime.RuntimeTiles(None, {}, split={1: None, 2: None})
    for grid, parent in ((1, None), (2, "root")):
        state = SimpleNamespace(lateral_boundaries="tables", _dfi_filtered=True)
        tiles.move_to_host(SimpleNamespace(cfg=SimpleNamespace(grid_id=grid, run=None), parent=parent, state=state),
                           SimpleNamespace(initial_result=None))
    assert brought == ["tables", None]


def test_the_first_frames_gusts_are_made_on_the_whole_frame(monkeypatch):
    """A row slab has no wind north of its last row, and the gust there came out lower than the whole domain's."""
    from gpuwm.core import dfi_tiles
    seen = []
    monkeypatch.setattr("gpuwm.core.severe_diagnostics.fill_start", lambda frame, cfg: (
        seen.append(frame["GUST10"].copy()), {**frame, "GUST10": np.full((4, 3), 7.)})[1])
    monkeypatch.setattr("gpuwm.core.start_surface.config", lambda driver: None)
    streamed = dfi_tiles.StreamedFilter(SimpleNamespace(template=SimpleNamespace(physics=None)), None, SimpleNamespace(store="host"))
    for first, made in ((True, 7.), (False, 5.)):
        streamed._first_frame = first
        book = streamed._whole_gusts({"GUST10": np.full((4, 3), 5.), "U10": 1})
        assert (book["GUST10"] == made).all() and book["U10"] == 1
    assert len(seen) == 1 and (seen[0] == 5.).all()
    source = (Path(dfi_tiles.__file__)).read_text(encoding="utf-8")
    assert "_device_state_frame(state, start_surface=False)" in source, "a slab made the gusts by itself again"


def test_a_nest_takes_what_its_slab_keeps_in_main_memory(monkeypatch):
    """THE BREAKAGE: the older radiation keeps its latitudes in main memory, and a nest in tiles with it stopped at the
    start of the filter ("Implicit conversion to a NumPy array is not allowed")."""
    import sys
    from gpuwm.core import dfi_tiles, streaming
    from tilestream import driver

    class OnTheCard:
        def __array__(self, *asked, **more):
            raise TypeError("Implicit conversion to a NumPy array is not allowed")

    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(asarray=lambda value: OnTheCard()))
    monkeypatch.setattr(streaming, "streamed_store_inventory", lambda: lambda state, names: {})
    monkeypatch.setattr(driver, "geography_inventory", lambda state: {"radiation/latitude_deg": state.latitude})
    whole = np.arange(12, dtype=np.float32).reshape(6, 2)
    streamed = dfi_tiles.StreamedFilter(SimpleNamespace(store={}, geography={"radiation/latitude_deg": whole}), None,
                                        SimpleNamespace(store="host"))
    streamed.cfg, streamed._fill, streamed.node = SimpleNamespace(ny=6), SimpleNamespace(domain_carriers=set()), "nest"
    slab = SimpleNamespace(latitude=np.zeros((3, 2), np.float32))
    streamed._load(slab, 2, 3)
    assert np.array_equal(slab.latitude, whole[2:5])


def test_a_fire_begins_again_whole_after_the_slabs_of_a_turn(monkeypatch):
    """Built with each slab it was one fire a slab, on the slab's own ground, and each began at the slab's edge."""
    from gpuwm.core import dfi_tiles, streaming
    from gpuwm.core.fire_rows import FIRE_COMES_LATER
    from gpuwm.ingest import prepared_store
    seen = []
    monkeypatch.setattr(prepared_store, "_store_from_prepared_cache_once",
                        lambda path, **given: seen.append((FIRE_COMES_LATER.get(), given["template"])))
    bundle = SimpleNamespace(store={}, template="the last slab", receipt={"template_rows": 3})
    for ifire in (2, 0):
        lay_fire = prepared_store.walk_prepared_slabs("cache", bundle, None, cfg=SimpleNamespace(ifire=ifire))
        assert callable(lay_fire) == (ifire == 2)
        assert seen.pop() == ([] if ifire else None, "the last slab")
    assert FIRE_COMES_LATER.get() is None

    monkeypatch.setitem(__import__("sys").modules, "cupy", SimpleNamespace(asarray=np.asarray))
    monkeypatch.setattr(streaming, "streamed_store_inventory", lambda: lambda state, names: vars(state))
    streamed = dfi_tiles.StreamedFilter(SimpleNamespace(store={"t": np.ones((1, 6, 1)), "fire/lfn": np.ones((24, 4))}),
                                        None, SimpleNamespace(store="host"))
    streamed.cfg, streamed._fill = SimpleNamespace(ny=6), SimpleNamespace(domain_carriers=set())
    slab = SimpleNamespace(**{"t": np.zeros((1, 2, 1)), "fire/lfn": np.zeros((8, 4))})
    streamed._load(slab, 2, 2)
    assert slab.t.all() and not vars(slab)["fire/lfn"].any()


def test_a_met_em_start_writes_its_filtered_input(monkeypatch, tmp_path):
    """Red before: the run stopped after its passes, because a met_em start keeps no receipt of its grid."""
    from gpuwm import native_wrf_contract, wrf_direct
    from gpuwm.core.dfi_output import DfiOutput

    class Seen(Exception):
        pass

    def fields(cache, static, geometry, valid, **_):
        assert cache.array("state/u") == "read state/u" and static is geography and geometry == {"of": "its grid"}
        raise Seen

    monkeypatch.setattr(wrf_direct, "_wrfinput_fields", fields)
    monkeypatch.setattr(native_wrf_contract, "native_geometry_contract", lambda grid, cfg: {"of": grid})
    geography = {"MAPFAC_M": np.ones((2, 2))}
    bundle = SimpleNamespace(static_fields=geography,
                             cache_reader=SimpleNamespace(read_array=lambda name: f"read {name}", arrays={}))
    out = object.__new__(DfiOutput)
    out.start_time = __import__("datetime").datetime(2026, 12, 8, 6)
    node = SimpleNamespace(cfg=SimpleNamespace(run=_run(), grid_id=1), grid="its grid",
                           state=SimpleNamespace(p_top=5000.0))
    with pytest.raises(Seen):
        out._initialized_prepared(node, 225.0, {}, tmp_path / "wrfinput", SimpleNamespace(dfi_prepared_bundle=bundle))


def _nest_under_older_radiation(monkeypatch):
    """A parent whose ozone is 5 everywhere, a nest's state, and the transfer between them without a card."""
    import sys
    from gpuwm.core import nest, nest_interp
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(zeros=np.zeros, float32=np.float32, ndarray=np.ndarray))
    monkeypatch.setattr(nest, "parent_footprint_window", lambda cfg: None)
    monkeypatch.setattr(nest_interp, "sint", lambda source, registration, out: out.__setitem__(..., source))
    monkeypatch.setattr("gpuwm.core.radiation_composition.legacy_radiation_adapter", lambda scheme: None)
    parent = SimpleNamespace(p=np.zeros((2, 3, 3)), physics=SimpleNamespace(
        o3rad=np.full((2, 3, 3), 5, np.float32), call_counts={"cam_ozone": 1}))
    child = SimpleNamespace(p=np.zeros((2, 3, 3)), physics=None)
    return SimpleNamespace(cfg=None, state=child, parent=SimpleNamespace(state=parent))


def test_a_new_physics_driver_is_given_the_parents_ozone_again(monkeypatch):
    """Red before: behind the filter a nest held whole kept the note of the last transfer, and radiated without ozone."""
    from datetime import datetime
    from gpuwm.core.cam_ozone import CamOzoneState, attach_cam_ozone, transfer_parent_ozone
    node, tables, degrees = _nest_under_older_radiation(monkeypatch), object(), np.zeros((3, 3), np.float32)
    owner = CamOzoneState(datetime(2024, 2, 3), degrees, degrees, "parent-interpolated")
    for _pass_or_forecast in range(3):      # the owner stays, the parent's calls are counted from one again
        node.state.physics = SimpleNamespace(call_counts={}, radiation_callable=None)
        attach_cam_ozone(node.state, None, owner)
        assert not node.state.physics.o3rad.any()
        transfer_parent_ozone(node, tables)
        assert (node.state.physics.o3rad == 5).all()
    node.state.physics.o3rad[:] = -1        # nothing new at the parent: only counted, as before
    assert transfer_parent_ozone(node, tables) == 0 and (node.state.physics.o3rad == -1).all()


def test_the_ozone_of_a_nest_is_made_in_one_place():
    """A filter, a move, a birth inside the run and a carry-on all come through it, and there the note is dropped."""
    made = [(path.name, line.strip()) for path in sorted((ROOT / "gpuwm").rglob("*.py"))
            for line in path.read_text(encoding="utf-8").splitlines() if ".o3rad = " in line]
    assert sorted(made) == [("cam_ozone.py", "driver.o3rad = cp.zeros(state.p.shape, dtype=cp.float32)"),
                            ("physics.py", "self.o3rad = None")]


def test_a_checkpoint_behind_the_filter_names_the_ground_as_it_was_prepared():
    """Red before: the windows are made again from the ground a nest has changed, and the carry-on was refused."""
    from gpuwm.state_serialization_contract import STATE_SETUP_ARRAYS, STATE_SETUP_SCALARS
    prepared, changed = np.full((3, 3), 100, np.float32), np.full((3, 3), 170, np.float32)
    window = SimpleNamespace(**{name: np.zeros(2, np.float32) for name in STATE_SETUP_ARRAYS},
                             **{name: False for name in STATE_SETUP_SCALARS})
    domain = streaming.StreamedDomain.__new__(streaming.StreamedDomain)
    domain._setup, domain._template, domain._boundaries = None, "the windows' template", None
    domain._geography, domain._run = {"setup/ht": changed}, SimpleNamespace(tiles=[window])
    for kept, ground in (({"ht": prepared}, prepared), (None, changed)):
        domain._setup, domain._state = None, SimpleNamespace(_setup_feedback_base=kept)
        assert np.array_equal(domain.restart_setup().arrays["ht"], ground)
    assert (changed == 170).all()


def test_the_filter_keeps_the_ground_a_nest_gave_its_outer_domain(monkeypatch):
    """Red before: HGT was the nest's and the base the outer domain's own, up to 73 m apart, for the whole forecast."""
    from gpuwm.core import dycore
    from gpuwm.core.dfi_model import DfiPhysicsInitialization
    monkeypatch.setattr(dycore, "update_diagnostics", lambda state, opt: None)
    names = ("phb", "pb", "alb", "mub2d", "thb", "dphb_resid")
    state = SimpleNamespace(physics=None, **{name: np.zeros(3) for name in names})
    factory = DfiPhysicsInitialization(state, {})
    state.phb[:] = 70
    factory.retain_base()
    state.phb[:] = 5
    factory.restore_base(SimpleNamespace(hypsometric_opt=2))
    assert (state.phb == 70).all() and not state.pb.any()


@pytest.mark.parametrize("module, name", [("dfi_initialization", "initialize_nested_tree"), ("dfi_tiles", "turn")])
def test_a_tree_filters_on_the_ground_its_domains_have_whole_and_in_tiles(module, name):
    tree = ast.parse((ROOT / "gpuwm" / "core" / f"{module}.py").read_text(encoding="utf-8"))
    body = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == name)
    assert any(isinstance(call, ast.Call) and getattr(call.func, "attr", "") == "retain_base" for call in ast.walk(body))


def test_what_a_nest_gave_of_its_land_is_noted_anew_behind_the_filter():
    """Red before: the outer domain's files kept its own LANDMASK and LU_INDEX under the nest, whole; in tiles they did not."""
    tree = ast.parse((ROOT / "gpuwm" / "core" / "dfi_initialization.py").read_text(encoding="utf-8"))
    body = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "initialize_nested_tree")
    forgotten = {target.attr for node in ast.walk(body) if isinstance(node, ast.Assign)
                 and isinstance(node.value, ast.Constant) and node.value.value is None
                 for target in node.targets if isinstance(target, ast.Attribute)}
    # The coupler's notes that compare with the driver, or with what is in its fields.
    assert {"_ground_fed", "_lakes_brought"} <= forgotten

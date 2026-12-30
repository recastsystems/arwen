"""A storm nest too big for the card is born and stepped in windows from main memory."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu
from gpuwm.core import streaming

ROOT = Path(__file__).resolve().parents[1]


def _waiting_tree(**nest_run):
    from gpuwm.core.nest_spawn import SpawnConfig
    from gpuwm.experiment import load_experiment
    tree = load_experiment(ROOT / "configs" / "gfs_wrf_hierarchy_proof.toml")
    root, nest = tree.domains
    nest = replace(nest, spawn=SpawnConfig(trigger="time", at_s=600.0),
                   tiles=streaming.StreamingOptions(mode="on"),
                   run=replace(nest.run, mp_physics=root.run.mp_physics, **nest_run))
    return replace(tree, domains=(root, nest), feedback=0)


def _planned(exp):
    from gpuwm.core.streamed_relocation import mark_reconstruction_nodes
    from tilestream.autoplan import Machine
    decisions = {}
    nodes = streaming._config_tree_nodes(exp.domains)
    mark_reconstruction_nodes(nodes, exp)
    streaming.decide_tree(nodes, exp.tiles, decisions=decisions, machine=Machine(
        vram_bytes=16 * 2**30, host_bytes=64 * 2**30))
    return decisions


def test_the_route_builds_a_waiting_nest_the_plan_puts_in_windows():
    """Before: the run stopped at the start, 'a nest born mid-run cannot run through host memory'."""
    from gpuwm import prepared_domain_tree_forecast as route

    exp = _waiting_tree()
    windows = {1: SimpleNamespace(stream=True), 2: SimpleNamespace(stream=True)}
    whole = {1: SimpleNamespace(stream=True), 2: SimpleNamespace(stream=False)}
    assert route.nests_born_in_windows(exp, windows) == {2}
    assert route.nests_born_in_windows(exp, windows, split_ids=(2,)) == set()
    assert route.nests_born_in_windows(exp, whole) == set()


def test_a_waiting_nest_in_windows_is_no_domain_that_starts_whole(monkeypatch):
    """Its start was priced whole on the card, at a moment when nothing of it is there."""
    from gpuwm.core import tiles_runtime

    exp = _waiting_tree()
    asked = []
    monkeypatch.setattr(tiles_runtime.RuntimeTiles, "starts_whole_for", lambda self, dc: "a test")
    monkeypatch.setattr(tiles_runtime, "admit_whole_starts",
                        lambda exp, starts, resident, **_: asked.append((starts, resident)))
    tiled = {gid: SimpleNamespace(stream=True, store="host") for gid in (1, 2)}
    tiles_runtime.RuntimeTiles(exp, tiled).admit_whole_starts(machine=None)
    tiles_runtime.RuntimeTiles(exp, {1: tiled[1]}).admit_whole_starts(machine=None)
    assert asked == [({1: "a test"}, set()), ({1: "a test"}, {2})]


def test_the_plan_at_the_start_holds_the_window_the_nest_is_built_in():
    """A nest in windows is built a window at a time beside its tiles, so the plan holds one window more."""
    from gpuwm.ingest.streamed_spawn import windows_device_bytes

    exp = _waiting_tree()
    here = replace(exp, domains=(exp.root, replace(exp.domains[1], spawn=None)))
    waiting, running = _planned(exp)[2], _planned(here)[2]
    assert waiting.stream and running.stream
    assert waiting.detail["reconstruction_default_allocator_bytes"] > 0
    assert "reconstruction_default_allocator_bytes" not in running.detail
    assert windows_device_bytes(waiting) >= waiting.detail["reconstruction_default_allocator_bytes"]


def test_a_nest_that_waits_and_fits_whole_is_planned_as_before():
    exp = _waiting_tree()
    nest = replace(exp.domains[1], tiles=None)
    waiting = _planned(replace(exp, domains=(exp.root, nest),
                               tiles=streaming.StreamingOptions(mode="auto")))
    running = _planned(replace(exp, domains=(exp.root, replace(nest, spawn=None)),
                               tiles=streaming.StreamingOptions(mode="auto")))
    assert not waiting[2].stream
    assert waiting == running


def test_the_plan_charges_no_whole_nest_work_arrays_to_a_nest_in_windows():
    """Before: the shared work arrays were priced at the size of the nest that never has them."""
    from gpuwm.core.preflight import estimate_experiment, shared_scratch_arena_bytes
    from gpuwm.core.streamed_relocation import mark_reconstruction_nodes

    exp = _waiting_tree()
    big = replace(exp.domains[1], run=replace(exp.domains[1].run, nx=600, ny=600))
    exp = replace(exp, domains=(exp.root, big))
    estimate = estimate_experiment(exp)

    def bound(tree, whole):
        nodes = streaming._config_tree_nodes(tree.domains)
        mark_reconstruction_nodes(nodes, tree)
        return streaming._resident_subset_envelope(estimate, nodes, whole)

    here = replace(exp, domains=(exp.root, replace(big, spawn=None)))
    spared = (shared_scratch_arena_bytes(exp.domains)
              - shared_scratch_arena_bytes((exp.root,), exp.domains))
    assert spared > 0
    # A nest that is whole holds them; one in windows does not, born during the run or there from the start.
    assert bound(exp, {1, 2}) == bound(here, {1, 2}) == estimate.peak_envelope_bytes
    assert bound(exp, {1}) == bound(here, {1}) <= estimate.peak_envelope_bytes - spared


def test_a_following_nest_in_windows_takes_no_second_copy_off_the_card():
    """Before: the plan kept room for a whole second copy of the nest, which a nest in windows never makes."""
    from gpuwm.core.nest_lifecycle import DomainFollowConfig
    from gpuwm.core.storm_tracking import FollowConfig
    from gpuwm.core.streamed_relocation import mark_reconstruction_nodes
    from tilestream.autoplan import Machine

    exp = _waiting_tree()
    big = replace(exp.domains[1], tiles=None, run=replace(exp.domains[1].run, nx=600, ny=600))

    def windows(nest, gib):
        tree = replace(exp, domains=(exp.root, nest), tiles=streaming.StreamingOptions(mode="auto"))
        nodes = streaming._config_tree_nodes(tree.domains)
        mark_reconstruction_nodes(nodes, tree)
        rows = {}
        try:
            streaming.decide_tree(nodes, tree.tiles, decisions=rows, machine=Machine(
                vram_bytes=int(gib * 2**30), host_bytes=256 * 2**30))
        except streaming.StreamingRefused:
            return None
        return (rows[2].tile_nx, rows[2].tile_ny, rows[2].nbuffers) if rows[2].stream else "whole"

    follow = DomainFollowConfig(tracker=FollowConfig(field="reflectivity", threshold=35.0, search_margin_cells=2,
                                                      min_shift_cells=1, max_shift_cells=6, cooldown_seconds=0.0), cadence_seconds=300.0)
    cards = [gib / 2 for gib in range(12, 64)]
    still = {gib: windows(big, gib) for gib in cards}
    room = [gib for gib in cards if still[gib] not in (None, "whole")]
    assert room, "no card in this list runs the nest in windows"
    for gib in room:            # the same windows, or a cut one step of the planner's grid beside it
        found = windows(replace(big, follow=follow), gib)
        assert found[2] == still[gib][2] and all(abs(a - b) <= 2 for a, b in zip(found[:2], still[gib][:2])), (gib, found)


def test_the_rain_archive_of_a_moved_nest_is_no_stray_slot_of_a_restart_in_tiles(tmp_path, monkeypatch):
    """Before: 'MP18 scratch inventory mismatch (missing [], extra [nest_accumulation...])'."""
    from gpuwm.core.nest_accumulation import META, PREFIX
    from gpuwm.io import restart
    from test_restart_preserved_forcing import _clear_out_state, _specified
    from test_streamed_restart_boundary_prefix import _store
    from tilestream import physics_inventory, restart_stream

    cfg = _specified()
    moved, fresh = _clear_out_state(cfg, monkeypatch), _clear_out_state(cfg, monkeypatch)
    archive = {META: np.array([1, 0, 0, 0], np.int64),
               PREFIX + "mp_rainnc": np.ones((cfg.ny, cfg.nx + 1), np.float32)}
    path = restart_stream.write_streamed_restart(
        tmp_path / "moved.npz", _store(moved), cfg, scalars=physics_inventory.carrier_scalars(moved),
        setup=restart_stream.capture_domain_setup(moved), template_state=moved, check_pinned=False,
        archive_state=SimpleNamespace(_scratch=dict(archive))).path
    asked = []
    monkeypatch.setattr(restart, "_validate_nssl2_stored_restart_state",
                        lambda header, stored, *_: asked.append(set(stored)))
    owner = SimpleNamespace(_scratch={})
    restart_stream.validate_streamed_restart(
        path, _store(fresh), cfg, setup=restart_stream.capture_domain_setup(fresh),
        template_state=fresh, scalars={"elapsed_seconds": 0.0}, archive_state=owner).apply()
    assert asked and not any("nest_accumulation" in key for key in asked[0])
    assert owner._scratch.keys() == archive.keys()
    for slot in archive:
        np.testing.assert_array_equal(owner._scratch[slot], archive[slot])


@pytest.mark.parametrize("radiation", [1, 4])
def test_windows_planned_at_a_birth_ask_for_no_more_than_the_room(monkeypatch, radiation):
    from gpuwm.ingest import streamed_spawn
    from tilestream.autoplan import Machine

    monkeypatch.setattr(streamed_spawn, "_map_factors", lambda *_: None)
    monkeypatch.setattr(Machine, "detect", classmethod(lambda cls, **_: cls(
        vram_bytes=16 * 2**30, host_bytes=256 * 2**30)))
    exp = _waiting_tree(ra_lw_physics=radiation, ra_sw_physics=radiation)
    nest = replace(exp.domains[1], run=replace(exp.domains[1].run, nx=600, ny=600))
    parent = SimpleNamespace(cfg=exp.root, parent=None, state=None)
    for room in (4 * 2**30, 6 * 2**30, 9 * 2**30):
        decision = streamed_spawn.plan_birth_windows(exp, nest, parent, room_bytes=room)
        assert room // 2 < streamed_spawn.windows_device_bytes(decision) <= room


@pytest.mark.parametrize("gib", (10, 11, 12))
@pytest.mark.parametrize("mode", ("on", "auto"))
def test_a_plan_of_the_whole_run_has_the_block_of_a_birth(mode, gib):
    """Before: planned like a nest that stands, and the run stopped at the birth with KeyError."""
    from gpuwm.ingest import streamed_spawn
    from test_nested_run_price import PROFILE
    from tilestream.autoplan import Machine

    exp = _waiting_tree(ra_lw_physics=4, ra_sw_physics=4)
    nest = replace(exp.domains[1], tiles=None, run=replace(exp.domains[1].run, nx=600, ny=600))
    exp = replace(exp, domains=(exp.root, nest), tiles=streaming.StreamingOptions(mode=mode))
    tree = streaming.cold_tree_streaming_decision(exp, streaming.cold_tree_admission_nodes(exp), machine=Machine(
        gib * 2**30, 256 * 2**30, device_profile=PROFILE))
    decision = tree.decided[1][-1]
    assert decision.stream and tree.configured_mixed_envelope_bytes <= gib * 2**30
    block = decision.detail["claim_bytes"] + decision.detail["corridor_claim_bytes"]
    assert streamed_spawn.windows_device_bytes(decision) == block > 0


@pytest.mark.parametrize("numerics", ["strict", "fast"])
@pytest.mark.parametrize("nest_is", ["being born", "moving", "standing"])
def test_more_memory_never_gives_a_much_slower_plan(monkeypatch, nest_is, numerics):
    """Before: a nest of 600 x 600 that moves got 30 windows on 13.5 GB and 120 on 14."""
    from gpuwm import numerics as mode
    from gpuwm.core.nested_run_price import ONE_BUFFER_MS, TWO_BUFFERS_MS
    from gpuwm.core.streamed_relocation import mark_reconstruction_nodes
    from gpuwm.ingest import streamed_spawn
    from tilestream.autoplan import CannotPlan, Machine

    monkeypatch.setattr(mode, "_mode", numerics)
    monkeypatch.setenv(mode.ENV, numerics)
    monkeypatch.setattr(streamed_spawn, "_map_factors", lambda *_: None)
    monkeypatch.setattr(Machine, "detect", classmethod(lambda cls, **_: cls(vram_bytes=32 * 10**9, host_bytes=256 * 2**30)))
    exp = _waiting_tree(ra_lw_physics=4, ra_sw_physics=4)
    nest = replace(exp.domains[1], run=replace(exp.domains[1].run, nx=600, ny=600))
    if nest_is != "being born":
        nest = replace(nest, spawn=None)
    exp = replace(exp, domains=(exp.root, nest))

    def plan(room):
        if nest_is == "being born":
            parent = SimpleNamespace(cfg=exp.root, parent=None, state=None)
            node = SimpleNamespace(cfg=nest, parent=parent)
            decision = streamed_spawn.plan_birth_windows(exp, nest, parent, room_bytes=room - 4 * 10**9)
            return SimpleNamespace(decided=[(node, nest.run, None, None, decision)])
        nodes = streaming._config_tree_nodes(exp.domains)
        mark_reconstruction_nodes(nodes, exp)
        if nest_is == "moving":
            nodes[1]._streamed_reconstruction_required = True
            nodes[1]._reconstruction_p_top = float(exp.vertical.p_top)
        return streaming.decide_tree(nodes, replace(exp.tiles, mode="on"), machine=Machine(
            vram_bytes=room, host_bytes=256 * 2**30, vram_headroom=0.0))

    def ms(tree):
        (_, _, _, _, decision), = tree.decided
        column, window = ONE_BUFFER_MS if decision.nbuffers == 1 else TWO_BUFFERS_MS
        wx, wy = decision.detail["balanced_window"]
        return decision.ntiles * (wx * wy * nest.run.nz / 49 * column + window)

    def slower_by(tree, other):
        """How many times slower than ``other``; 1 where it depends on what a window costs which of them is."""
        if nest_is == "being born" and all("balanced_window" in t.decided[0][-1].detail for t in (tree, other)):
            return ms(tree) / ms(other)
        cost = [columns + 46_000 * windows for windows, columns in map(streaming._swept, (tree, other))]
        return cost[0] / cost[1] if streaming._beats(other, tree) else 1.0

    # A birth is looked for among all its windows in fast numerics. The walk over a tree is asked for less memory in steps.
    most = 1.0 if nest_is == "being born" and numerics == "fast" else 1.6

    before = []
    for room in range(8 * 10**9, 16 * 10**9 + 1, 500 * 10**6):
        try:
            tree = plan(room)
        except (streaming.StreamingRefused, CannotPlan):
            assert not before, f"{room} bytes refused, less memory was enough"
            continue
        slower = [(less, slower_by(tree, other)) for less, other in before if slower_by(tree, other) > most + 1e-9]
        assert not slower, f"{room} bytes: {streaming._swept(tree)}; slower than on {slower}"
        before.append((room, tree))
    assert len(before) > 10


def test_the_windows_of_a_nest_planned_alone_are_counted_without_its_parent():
    """Before: KeyError on the parent's number, where the fewest equal windows were weighed for a nest being born."""
    parent = SimpleNamespace(cfg=SimpleNamespace(grid_id=1, parent_time_step_ratio=1), parent=None)
    nest = SimpleNamespace(cfg=SimpleNamespace(grid_id=2, parent_time_step_ratio=3), parent=parent)
    decision = streaming.StreamingDecision(True, streaming.FEWEST_WINDOWS, ntiles=4, redundancy=1.5)
    tree = SimpleNamespace(decided=[(nest, SimpleNamespace(nx=100, ny=80), None, None, decision)])
    assert streaming._swept(tree) == (12, 36000)


@pytest.mark.parametrize("nx, ny, tile, halo", [
    (120, 120, 40, 16), (121, 97, 30, 12), (600, 600, 250, 16), (60, 60, 60, 16)])
def test_no_birth_window_is_larger_than_a_compute_window_and_each_cell_has_one(nx, ny, tile, halo):
    from gpuwm.ingest.streamed_spawn import birth_windows

    decision = SimpleNamespace(tile_nx=tile, tile_ny=tile, halo=halo)
    owned = np.zeros((ny, nx), np.int32)
    for spec in birth_windows(SimpleNamespace(nx=nx, ny=ny), decision):
        assert max(spec.cnx, spec.cny) <= tile + 2 * halo
        owned[spec.j0:spec.j1, spec.i0:spec.i1] += 1
    assert (owned == 1).all()


def test_the_undershoot_of_a_particle_number_is_judged_by_the_whole_nest():
    """One window's own peak would keep an undershoot that the whole nest calls rounding."""
    from gpuwm.ingest.nest_init import positive_definite_clamp_tolerance
    from gpuwm.ingest.streamed_spawn import _clamp_moments, _moment_bounds

    quiet = np.full((2, 4, 4), 1.0, np.float32)
    stormy = np.full((2, 4, 4), 1.0e9, np.float32)
    quiet[0, 1, 1] = -0.5 * positive_definite_clamp_tolerance(1.0e9)
    states = [SimpleNamespace(nr=quiet), SimpleNamespace(nr=stormy)]
    bounds = _moment_bounds((lambda s=s: s) for s in states)
    assert bounds["nr"][1] == 1.0e9 and bounds["nr"][0] == quiet[0, 1, 1]
    report = {}
    for state in states:
        _clamp_moments(state, (slice(0, 4), slice(0, 4)), bounds, report)
    assert (quiet >= 0.0).all() and report["nr"]["cells"] == 1


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("scheme, ice", [(10, False), (18, False), (10, True)])
def test_a_nest_born_in_windows_holds_the_words_of_the_nest_born_whole(monkeypatch, scheme, ice):
    import cupy as cp
    from test_nest_window_gpu import _real_window_case
    from gpuwm.core.nest_spawn import SpawnConfig
    from gpuwm.experiment import VerticalConfig
    from gpuwm.ingest.nest_spawn_init import spawn_child_from_parent
    from gpuwm.ingest.streamed_spawn import BIRTH_ATTR, materialize_streamed_spawn
    from gpuwm.runtime import PreparedTreeSpawnChildPreparer
    from tilestream import test_nest_executor as executor
    from tilestream.driver import geography_inventory

    initialize, child, parent = _real_window_case(
        monkeypatch, target_mp=scheme, size=72, complete_statics=True)
    child = replace(child, spawn=SpawnConfig(trigger="time", at_s=60.0))
    exp = executor.experiment(parent.cfg.run, child.run, steps=2)
    exp = replace(exp, domains=(exp.root, child))
    fields = initialize(child, parent).static_fields
    model = SimpleNamespace(_prepared_by_grid_id={
        1: SimpleNamespace(static_fields={"LU_INDEX": np.ones(
            (parent.cfg.run.ny, parent.cfg.run.nx), np.int32)})})
    run = parent.cfg.run
    vertical = VerticalConfig(
        eta_levels=tuple(float(v) for v in cp.asnumpy(parent.state.znw)),
        p_top=float(parent.state.p_top), hybrid_opt=run.hybrid_opt, etac=run.etac)
    statics = {"static_fields": fields, "receipt": {}}
    preparer = PreparedTreeSpawnChildPreparer(exp=exp, model=model)
    if ice:
        # Sea ice in the north of the nest: some windows hold it, others do not.
        from gpuwm.ingest import nest_spawn_init
        plane = np.zeros((child.run.ny, child.run.nx), np.float32)
        plane[-12:] = 0.9
        land_of = nest_spawn_init.spawn_land_state_from_parent

        def icy(*words, window=None, **more):
            land = land_of(*words, window=window, **more)
            land["fields"]["xice"] = np.ascontiguousarray(plane if window is None else plane[window])
            return land

        monkeypatch.setattr(nest_spawn_init, "spawn_land_state_from_parent", icy)
    whole = spawn_child_from_parent(
        child, parent, static_fields=statics, vertical=vertical,
        on_child_built=preparer)["child_result"].state
    streaming.prime_lazy_carriers(whole, child.run)
    take = streaming.streamed_store_inventory()
    expected = [{k: cp.asnumpy(v) for k, v in inventory.items()}
                for inventory in (take(whole), geography_inventory(whole))]
    assert ("fields/ice_volume" in expected[0]) is ice
    del whole
    # A coupled ocean is one for the nest: every window reads the same, and it is made once, from the finished store.
    from gpuwm.ocean import windows as ocean_windows
    sea, read, prepare = SimpleNamespace(), [], PreparedTreeSpawnChildPreparer.prepare
    monkeypatch.setattr(ocean_windows, "awaited", lambda *_: sea)
    monkeypatch.setattr(ocean_windows, "made_from_store", lambda domain, *_, **__: read.append((domain, "made")))

    def reading(self, *words, **more):
        read.append(ocean_windows.bound())
        return prepare(self, *words, **more)

    monkeypatch.setattr(PreparedTreeSpawnChildPreparer, "prepare", reading)
    decision = streaming.StreamingDecision(
        True, "asked for", 20, 20, 1, 8, detail={
            "reconstruction_default_allocator_bytes": 1 << 30,
            "corridor_claim_bytes": 0, "host_claim_bytes": 4 << 30})
    born = materialize_streamed_spawn(
        child, parent, static_fields=statics, decision=decision,
        preparer=preparer, vertical=vertical)
    assert born["windows"]["built_in"] > 1
    assert all(domain is sea for domain, _place in read) and [place for _, place in read].count("made") == 1
    assert len({place.key for _, place in read[:-1]}) == born["windows"]["built_in"] + 1
    bundle = getattr(born["child_result"].state, BIRTH_ATTR)[0]
    for actual, reference in zip((bundle.store, bundle.geography), expected):
        assert set(actual) == set(reference)
        for name in reference:
            np.testing.assert_array_equal(actual[name], reference[name], err_msg=name)

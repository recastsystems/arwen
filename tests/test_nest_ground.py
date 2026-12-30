"""A nest that has moved in a two-way run carries on from its checkpoint, whatever it stood on before."""
from __future__ import annotations

import json
from dataclasses import replace
from datetime import timedelta
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.io import nest_ground
from gpuwm.io import restart as restart_io
from gpuwm.state_serialization_contract import retain_feedback_setup

from test_lifecycle_restart_identity import (  # noqa: F401  (integrator is a fixture)
    START, _case, _RestorableCoupler, _state_digest, integrator)
from test_nest_spawn_init import _live_parent

BASE = ("mub2d", "alb", "pb", "phb", "ht")


class _TwoWay(_RestorableCoupler):
    """The nest leaves its base state in its parent, once at every place, as ``NestCoupler`` does on a card."""

    def __init__(self, child, feedback=0, smooth_option=0):
        super().__init__(child, feedback=feedback, smooth_option=smooth_option)
        self.relocation_count, self._wrf_base_fed_back = 0, None

    def relocate(self):
        self.relocation_count, self._wrf_base_fed_back = self.relocation_count + 1, None
        return super().relocate()

    def feedback_commit(self, node, *, start=False):
        super().feedback_commit(node, start=start)
        self.give_ground(node)

    def give_ground(self, node):
        cfg, run, parent = node.cfg, node.cfg.run, node.parent.state
        place = [int(cfg.i_parent_start), int(cfg.j_parent_start)]
        if not self.feedback or self._wrf_base_fed_back == place:
            return
        retain_feedback_setup(parent, {name: getattr(parent, name) for name in BASE})
        r = int(cfg.parent_grid_ratio)
        i, j, nx, ny = place[0] - 1, place[1] - 1, run.nx // r, run.ny // r
        for name in BASE:
            mine = getattr(node.state, name)
            mean = mine.reshape(*mine.shape[:-2], ny, r, nx, r).mean(axis=(-3, -1), dtype=np.float64)
            # A nest is rougher than its parent: here by a wave of its own.
            wave = 1.0 + 2.0 ** -9 * np.sin(np.arange(nx) + 2.0 * np.arange(ny)[:, None])
            getattr(parent, name)[..., j:j + ny, i:i + nx] = (mean * wave).astype(np.float32)
        parent.set_base_geopotential(parent.phb)
        self._wrf_base_fed_back = place
        parent._feedback_base_children[str(int(cfg.grid_id))] = list(place)


def _on_its_own_terrain(dc, parent, **_):
    """A nest with terrain of its own, a function of the place, blended into its parent's in the outer ten rows."""
    from gpuwm.ingest.nest_spawn_init import spawn_child_from_parent

    y, x = np.mgrid[0:dc.run.ny, 0:dc.run.nx].astype(np.float64)
    y, x = y + 3 * int(dc.j_parent_start), x + 3 * int(dc.i_parent_start)
    own = 320.0 + 150.0 * np.sin(x / 5.0) * np.cos(y / 7.0)
    return spawn_child_from_parent(dc, parent, static_fields={"HGT_M": own}, array_module=np)["child_result"]


_on_its_own_terrain.donor_alignment_frame_width = 10


def _experiment(feedback=1):
    from gpuwm.experiment import RelocationConfig, ScheduledRelocationMove

    case = _case(run_seconds=480.0)
    return replace(
        case, feedback=feedback, domains=(case.domains[0], replace(case.domains[1], spawn=None)),
        relocation=RelocationConfig(
            enabled=True, grid_id=2, max_move_parent_cells=1, min_overlap_fraction=0.1, cadence_seconds=None,
            moves=(ScheduledRelocationMove(60.0, 1, 0), ScheduledRelocationMove(120.0, 0, 1),
                   ScheduledRelocationMove(180.0, 1, 0), ScheduledRelocationMove(360.0, -1, 0))))


def _tree(dexp):
    from gpuwm.core.model import publish_declared_experiment
    from gpuwm.core.relocation_runner import RelocationRunner
    from gpuwm.runtime import publish_lifecycle_runners
    from gpuwm.verify.cases.nest_ideal_common import assemble_idealized_tree

    run = dexp.root.run
    y, x = np.mgrid[0:run.ny, 0:run.nx]
    parent, grids = _live_parent(dexp, parent_terrain=300.0 + 200.0 * np.sin(x / 2.0) * np.cos(y / 3.0))
    model = assemble_idealized_tree(
        dexp, parent.state, grids=grids, child_initializer=_on_its_own_terrain,
        coupler_factory=partial(_TwoWay, feedback=dexp.feedback), domain_preparer=lambda *_a, **_k: None)
    model._activation_context = {"experiment": dexp}
    publish_declared_experiment(model, dexp)
    runner = RelocationRunner.from_experiment(
        dexp, schedule=model.schedule, on_child_built=lambda *_a, **_k: None, initializer=_on_its_own_terrain,
        static_provenance="terrain of the place (test)")
    publish_lifecycle_runners(model, relocation_runner=runner)
    model.node(2).coupler.give_ground(model.node(2))        # the start feedback
    return model, runner


def _forecast(dexp, model, runner, folder):
    from gpuwm.core.model import execute_experiment

    frames, files = {}, {}

    def restart_handler(tree, ticks):
        files[int(ticks)] = restart_io.write_tree_restart(
            folder, tree, START + timedelta(seconds=ticks / tree.schedule.clock.tick_den))

    execute_experiment(
        model, output_directory=folder, relocation_runner=runner, experiment=dexp, validate_state=False,
        history_handler=lambda tree, node, ticks: frames.__setitem__(
            (int(node.cfg.grid_id), int(ticks)), (_state_digest(node.state), node.state.ht.tobytes())),
        restart_handler=restart_handler)
    return SimpleNamespace(frames=frames, files=files)


@pytest.fixture
def unbroken(integrator, tmp_path):  # noqa: F811
    dexp = _experiment()
    model, runner = _tree(dexp)
    run = _forecast(dexp, model, runner, tmp_path / "unbroken")
    assert runner.moves_executed == 4
    second = int(model.schedule.clock.tick_den)
    return SimpleNamespace(dexp=dexp, second=second, model=model, **vars(run))


def _carry_on(dexp, path):
    from gpuwm.runtime import remark_relocation_fingerprint, restore_nest_followers

    model, runner = _tree(dexp)
    peek = restart_io.read_tree_lifecycle_header(path, model)
    restore_nest_followers(model, peek)
    remark_relocation_fingerprint(model, peek)
    restart_io.restore_tree_restart(peek.root_path, model)
    return model, runner


def _as_an_older_version(path, *, tamper=None):
    """Rewrite the checkpoint set of ``path`` as 3.1.3 wrote it: without the ground."""
    for member in restart_io.tree_restart_members(path).values():
        with np.load(member) as archive:
            arrays = {name: archive[name] for name in archive.files}
        header = json.loads(bytes(arrays[restart_io._HEADER_KEY]).decode("utf-8"))
        header.pop(nest_ground.HEADER, None)
        for name in [name for name in arrays if name.startswith(nest_ground.MEMBER)]:
            del arrays[name], header["array_manifest"][name]
        if tamper is not None:
            tamper(header)
        arrays[restart_io._HEADER_KEY] = np.frombuffer(json.dumps(header).encode("utf-8"), dtype=np.uint8)
        with open(member, "wb") as out:
            np.savez(out, **arrays)
    return path


def _header(path, gid):
    return restart_io.read_restart_header(restart_io.tree_restart_members(path)[gid])


@pytest.mark.parametrize("older", [False, True])
@pytest.mark.parametrize("at", [180, 240, 420])
def test_a_two_way_nest_that_moved_several_times_carries_on(unbroken, tmp_path, at, older, capfd):
    path = unbroken.files[at * unbroken.second]
    assert nest_ground.HEADER in _header(path, 2) and nest_ground.HEADER not in _header(path, 1)
    if older:
        _as_an_older_version(path)
    model, runner = _carry_on(unbroken.dexp, path)
    assert ("terrain only" in capfd.readouterr().err) is older
    resumed = _forecast(unbroken.dexp, model, runner, tmp_path / "resumed")
    assert resumed.frames == {key: value for key, value in unbroken.frames.items() if key[1] > at * unbroken.second}
    assert model.node(2).coupler.relocation_count == unbroken.model.node(2).coupler.relocation_count == 4
    for gid in (1, 2):
        for name in BASE + ("thb", "dphb_resid"):
            np.testing.assert_array_equal(getattr(model.node(gid).state, name),
                                          getattr(unbroken.model.node(gid).state, name), err_msg=f"d0{gid} {name}")


def test_without_the_ground_and_without_going_through_the_moves_it_is_refused(unbroken, monkeypatch):
    """What every version up to 3.1.3 did, and the sentence a user gets where the moves do not lead back."""
    path = _as_an_older_version(unbroken.files[180 * unbroken.second])
    monkeypatch.setattr(nest_ground, "moves_before", lambda *_a: [])
    with pytest.raises(restart_io.RestartMismatchError, match="different model setup.*before that nest's first move"):
        _carry_on(unbroken.dexp, path)


def test_the_ground_of_other_terrain_is_not_laid(unbroken, monkeypatch):
    """The checkpoint's ground replaces the rows a nest blends into its parent, not terrain of another preparation."""
    path = unbroken.files[180 * unbroken.second]
    model, _runner = _tree(unbroken.dexp)
    node = model.node(2)
    node._footprint_static_fields = {"HGT_M": node.state.ht}
    node.cfg = replace(node.cfg, run=replace(node.cfg.run, spec_bdy_width=1))
    before = node.state.ht.copy()
    assert nest_ground.lay({2: node}, restart_io.tree_restart_members(path), blend_width=1) == []
    np.testing.assert_array_equal(node.state.ht, before)
    node._footprint_static_fields = None
    assert nest_ground.lay({2: node}, restart_io.tree_restart_members(path)) == [2]
    assert not np.array_equal(node.state.ht, before)


def test_one_way_nests_and_nests_that_did_not_move_write_what_they_wrote(integrator, tmp_path):  # noqa: F811
    one_way = _experiment(feedback=0)
    model, runner = _tree(one_way)
    files = _forecast(one_way, model, runner, tmp_path / "one-way").files
    second = int(model.schedule.clock.tick_den)
    assert runner.moves_executed == 4
    two_way = _experiment()
    model, runner = _tree(two_way)
    still = _forecast(two_way, model, runner, tmp_path / "two-way").files[60 * second]
    for path in (*files.values(), still):
        for gid in (1, 2):
            header = _header(path, gid)
            assert nest_ground.HEADER not in header
            assert not [name for name in header["array_manifest"] if name.startswith(nest_ground.MEMBER)]


def test_a_domain_in_tiles_takes_the_ground_into_its_store():
    """The base state of such a domain lies in main memory, beside a template that must stay as it is."""
    names = nest_ground.FIELDS + (nest_ground.RESIDUAL,)
    geography = {f"setup/{name}": np.zeros((4, 5) if name in ("ht", "mub2d") else (3, 4, 5), np.float32) for name in names}
    told = []
    owner = SimpleNamespace(store={}, _geography=geography, template_state=SimpleNamespace(), _setup=1, _statics_setup=1,
                            tiled_run=SimpleNamespace(setup_changed=lambda: told.append(1)))
    state = SimpleNamespace(_streamed_domain=owner, u=np.zeros(1, np.float32))
    ground = {name: np.full_like(geography[f"setup/{name}"], 7.5) for name in names}
    from gpuwm.core.nest_operands import NestWindowSource
    source = NestWindowSource(state)
    held = {name: nest_ground._holders(state, source, name) for name in ground}
    nest_ground._lay(state, source, held, ground)
    for name in ground:
        assert (geography[f"setup/{name}"] == 7.5).all(), name
    assert owner._setup is None and owner._statics_setup is None and told == [1]
    written = nest_ground.members(state, {nest_ground.HEADER: {"fields": list(ground)}})
    assert set(written) == {nest_ground.MEMBER + name for name in ground}
    assert all(written[nest_ground.MEMBER + name] is not geography[f"setup/{name}"] for name in ground)


def _with_ice(header):
    header["array_manifest"]["fields/ice_volume"] = {"shape": [1, 1], "dtype": "float32"}


@pytest.mark.parametrize("ice", [False, True])
def test_a_moved_nest_is_built_with_the_ice_model_where_its_checkpoint_has_it(unbroken, monkeypatch, ice):
    """Up to 3.1.3 land beside a frozen lake became sea ice at a move: such a checkpoint was refused."""
    from gpuwm.ocean.seaice import CHECKPOINT_ICE
    from gpuwm.runtime import restore_nest_followers

    path = _as_an_older_version(unbroken.files[180 * unbroken.second], tamper=_with_ice if ice else None)
    model, runner = _tree(unbroken.dexp)
    adopt, seen = runner.adopt_placement, []
    monkeypatch.setattr(runner, "adopt_placement", lambda *a, **k: (seen.append(CHECKPOINT_ICE.get()), adopt(*a, **k)))
    restore_nest_followers(model, restart_io.read_tree_lifecycle_header(path, model))
    assert seen and set(seen) == {ice}
    assert CHECKPOINT_ICE.get() is None


@pytest.mark.parametrize("ice", [False, True])
def test_a_newborn_nest_is_built_with_the_ice_model_where_its_checkpoint_has_it(integrator, tmp_path, monkeypatch, ice):  # noqa: F811
    import gpuwm.ingest.nest_spawn_init as births
    from gpuwm.ocean.seaice import CHECKPOINT_ICE
    from gpuwm.runtime import publish_lifecycle_runners, restore_nest_lifecycle
    from test_lifecycle_restart_identity import LEG, _build, _run

    dexp = _case(run_seconds=240.0)
    _run(dexp, tmp_path / "run")
    path = sorted((tmp_path / "run").rglob("gpuwmrst_d01_*"))[-1]
    assert set(restart_io.tree_restart_members(path)) == {1, 2}
    _as_an_older_version(path, tamper=_with_ice if ice else None)
    model, runner, _ = _build(dexp)
    publish_lifecycle_runners(model, spawn_runner=runner, leg_seconds=LEG)
    born, seen = births.spawn_child_from_parent, []
    monkeypatch.setattr(births, "spawn_child_from_parent", lambda *a, **k: (seen.append(CHECKPOINT_ICE.get()), born(*a, **k))[1])
    restore_nest_lifecycle(model, dexp, restart_io.read_tree_lifecycle_header(path, model), spawn_runner=runner,
                           lbc_interval_s=None, coupler_factory=_RestorableCoupler)
    assert seen == [ice] and CHECKPOINT_ICE.get() is None


def test_ice_on_land_of_an_older_checkpoint_is_said_once(monkeypatch, tmp_path, capfd):
    from gpuwm.io import restart_continuation

    ice, lake, land = np.zeros((4, 5), np.float32), np.zeros((4, 5), np.float32), np.ones((4, 5), np.float32)
    ice[0, :4], lake[0, 0], land[0, 1] = 0.3, 1.0, 0.0            # a lake's, the sea's, and two on land
    monkeypatch.setattr(restart_continuation, "_strict", lambda: False)      # strict numerics takes no other version's file
    path = tmp_path / "nest.npz"
    np.savez(path, **{"fields/xice": ice, "fields/lakemask": lake})
    header = {"producer": {"version": "3.1.2"}, "array_manifest": {"fields/ice_volume": {}}}
    monkeypatch.setattr(restart_io, "read_restart_header", lambda _path: header)
    nest = SimpleNamespace(parent=object(), children=[], _footprint_static_fields={"LANDMASK": land})
    nodes = {1: SimpleNamespace(parent=None, children=[nest], _footprint_static_fields={"LANDMASK": land}), 2: nest}
    paths = {1: path, 2: path}
    nest_ground.say_ice_on_land(nodes, paths)
    said = capfd.readouterr().err
    assert said.count("sea ice on land") == 1 and " 2 cell(s) of d02" in said and "gpuwm 3.1.2" in said
    header["producer"]["version"] = restart_continuation._this_version()
    nest_ground.say_ice_on_land(nodes, paths)
    header["producer"]["version"] = "3.1.2"
    land[:] = 0
    nest_ground.say_ice_on_land(nodes, paths)
    assert capfd.readouterr().err == ""


def test_a_ground_an_older_filter_took_back_is_kept_unless_told():
    assert nest_ground.OLDER_FILTERS_GROUND == "kept"


@pytest.mark.parametrize("does", ["kept", "given"])
@pytest.mark.parametrize("filtered, taken_back", [(True, True), (True, False), (False, True)])
def test_a_ground_an_older_filter_took_back_is_named_and_given_again_when_told(
        integrator, tmp_path, capfd, monkeypatch, filtered, taken_back, does):  # noqa: F811
    """Before, nothing was said, and height and base of the outer domain stayed apart for the rest of the forecast."""
    monkeypatch.setattr(nest_ground, "OLDER_FILTERS_GROUND", does)
    named = filtered and taken_back
    again = named and does == "given"
    dexp = _experiment()
    model, runner = _tree(dexp)
    own = {name: value.copy() for name, value in model.node(1).state._setup_feedback_base.items()}
    second = int(model.schedule.clock.tick_den)
    path = _forecast(dexp, model, runner, tmp_path / "run").files[60 * second]
    member = restart_io.tree_restart_members(path)[1]
    with np.load(member) as archive:
        arrays = {name: archive[name] for name in archive.files}
    if filtered:        # these domains have no physics driver, whose part of the header says it
        given = nest_ground.given
        monkeypatch.setattr(nest_ground, "given", lambda node, header, position: given(
            node, {**header, "driver": {"dfi_physics_epoch": 0.0}}, position))
    if taken_back:
        for name in ("phb", "pb", "alb", "mub2d"):
            arrays["feedback_base/" + name] = own[name]
    with open(member, "wb") as out:
        np.savez(out, **arrays)

    def apart(state):
        return float(np.abs(state.ht - state.phb[0] / 9.81).max())

    model, runner = _carry_on(dexp, path)
    said = capfd.readouterr().err
    assert (model.node(2).coupler._wrf_base_fed_back is None) is again
    assert said.count("the ground of d01 under d02 is off by up to") == int(named)
    assert said.count("d02 sets it right with the first step") == int(again)
    assert said.count("a new start gives the right ground") == int(named and not again)
    assert (apart(model.node(1).state) > nest_ground.GROUNDS_APART) is taken_back
    model.node(2).coupler.give_ground(model.node(2))            # what the next feedback does first
    assert (apart(model.node(1).state) > nest_ground.GROUNDS_APART) is (taken_back and not again)

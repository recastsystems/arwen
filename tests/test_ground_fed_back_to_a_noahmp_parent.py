"""A Noah-MP parent under a two-way nest that is born late, has moved, or holds changing ice.

Two-way feedback writes the nest's land mask, ice, land use and soil type into the parent cells under it. The parent
lists its land columns once and refuses when one of these words changes afterwards: a nest born during the run, or a
move, stopped the parent at its next step ("Noah-MP static surface identity changed after its compacted layout was
built"). A parent in tiles with a buffer for each tile, and a parent on several cards, keep such a list in every buffer.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu
from gpuwm.core import noahmp_surface_device as device


class _Params:
    def __init__(self):
        self.static_surface_identity = True
        self.listed()

    def listed(self):
        self.__dict__[device._COMPACT_CACHE] = "the land columns"

    @property
    def has_list(self):
        return device._COMPACT_CACHE in self.__dict__


def _node(parent=None, *, noahmp=True, fields=(), **run):
    params = _Params() if noahmp else None
    state = SimpleNamespace(physics=SimpleNamespace(fields={name: None for name in fields}, noahmp_params=params), _scratch={})
    node = SimpleNamespace(parent=parent, state=state, cfg=SimpleNamespace(run=SimpleNamespace(**run), grid_id=1), coupler=None)
    if parent is not None:
        node.coupler = SimpleNamespace(registrations={"m": SimpleNamespace(i_parent_start=5, j_parent_start=7)},
                                       placement_generation=0, ground_feeds=0, ground_keeps_changing=False, _ground_fed=None)
    return node


def _feed(node):
    device.ground_fed_back(node.coupler, node)


def test_a_birth_and_a_move_list_the_land_again_and_a_nest_that_stays_does_not():
    root = _node()
    nest = _node(root)
    params = root.state.physics.noahmp_params
    _feed(nest)                                     # the first feedback of a nest: born at the start or during the run
    assert not params.has_list
    params.listed()
    _feed(nest)
    assert params.has_list, "a nest that stays where it is must not make its parent list the land at every step"
    nest.coupler.registrations["m"].i_parent_start += 3
    nest.coupler.placement_generation += 1
    _feed(nest)
    assert not params.has_list and params.static_surface_identity is True


def test_a_nest_inside_the_nest_reaches_the_outer_domain():
    root = _node()
    nest = _node(root)
    inner = _node(nest)
    for node in (inner, nest):
        _feed(node)
    outer, middle = root.state.physics.noahmp_params, nest.state.physics.noahmp_params
    outer.listed(), middle.listed()
    for node in (inner, nest):
        _feed(node)
    assert outer.has_list and middle.has_list
    inner.coupler.placement_generation += 1
    for node in (inner, nest):
        _feed(node)
    assert not middle.has_list and not outer.has_list


@pytest.mark.parametrize("nest", [dict(fields=("ice_volume",)), dict(sst_update=1), dict(sf_ocean_physics=1)])
def test_ice_that_changes_in_the_nest_keeps_the_parent_on_the_full_grid(nest):
    root = _node()
    middle = _node(root)
    inner = _node(middle, **nest)
    for node in (inner, middle):
        _feed(node)
    for node in (root, middle):
        assert node.state.physics.noahmp_params.static_surface_identity is False
        assert not device.compacts(node.state.physics.noahmp_params)


def test_a_parent_with_another_land_model_is_left_alone():
    root = _node(noahmp=False)
    nest = _node(root)
    _feed(nest)
    assert nest.state.physics.noahmp_params.has_list


class _Tiled:
    """A domain that steps on four buffers, each with Noah-MP parameters of its own."""

    def __init__(self, run):
        self.tiles = [SimpleNamespace(physics=SimpleNamespace(noahmp_params=_Params())) for _ in range(4)]
        self.ground_changed = run.ground_changed.__get__(self)

    def listed(self):
        for tile in self.tiles:
            tile.physics.noahmp_params.listed()

    @property
    def lists(self):
        return [tile.physics.noahmp_params.has_list for tile in self.tiles]


def _runs():
    from tilestream.driver import TiledRun
    from tilestream.ranks import RankedRun
    return (TiledRun, RankedRun)


@pytest.mark.parametrize("kind", [0, 1], ids=["tiles", "cards"])
def test_every_buffer_of_the_parent_lists_the_land_again_after_a_move_and_only_then(kind):
    tiled = _Tiled(_runs()[kind])
    root = _node(noahmp=False)
    root.state._streamed_domain = SimpleNamespace(tiled_run=tiled)
    nest = _node(root)
    _feed(nest)
    assert tiled.lists == [False] * 4
    tiled.listed()
    _feed(nest)
    assert tiled.lists == [True] * 4, "a nest that stays where it is must not cost its parent's buffers their lists"
    nest.coupler.placement_generation += 1
    _feed(nest)
    assert tiled.lists == [False] * 4
    assert all(device.compacts(tile.physics.noahmp_params) for tile in tiled.tiles)


@pytest.mark.parametrize("kind", [0, 1], ids=["tiles", "cards"])
def test_a_nest_with_changing_ice_keeps_every_buffer_on_the_full_grid_also_after_the_parent_moved(kind):
    root = _node(noahmp=False)
    nest = _node(root, sst_update=1)
    for _ in range(2):      # the second round: the parent moved, its buffers are new and the nest is where it was
        tiled = _Tiled(_runs()[kind])
        root.state._streamed_domain = SimpleNamespace(tiled_run=tiled)
        _feed(nest)
        assert not any(device.compacts(tile.physics.noahmp_params) for tile in tiled.tiles)


def _new_ground(ground, column):
    """Water where the parent had land and another soil beside it, across the seams of the tiles."""
    box = (slice(30, 50), slice(column, column + 12))
    ground["xland"][box] = np.float32(2.0)
    ground["ivgtyp"][box] = 17
    ground["isltyp"][box] = 14
    ground["isltyp"][30:50, column + 12:column + 20] = 3


def _whole_and_split(whole, step_whole, run, words, nest):
    """Both step, the nest feeds new ground back into both, both step on; every array of both is the same at the end."""
    names = device.IDENTITY_FIELDS
    parents = []
    for state in (whole, SimpleNamespace(physics=None, _streamed_domain=SimpleNamespace(tiled_run=run))):
        root = _node(noahmp=False)
        root.state = state
        parents.append(_node(root, **nest))
    _feed(parents[0]), _feed(parents[1])        # the nest's first feedback: at the start
    step_whole(), run.sweep(1)
    held = [device._COMPACT_CACHE in vars(tile.physics.noahmp_params) for tile in run.tiles]
    assert all(held) or bool(nest), "each buffer serves one tile and lists that tile's land"
    for column in (30, 46):
        _new_ground({name: whole.physics.fields[name] for name in names}, column)
        store = run.store
        _new_ground({name: store["fields/" + name] for name in names}, column)
        for parent in parents:
            if not nest:                        # it moved; ice and sea change without a move
                parent.coupler.placement_generation += 1
            _feed(parent)
        for _ in range(2):
            step_whole(), run.sweep(1)
    from tilestream.physics_inventory import field_digests
    want, got = field_digests(words(whole)), field_digests(run.store)
    assert sorted(name for name in want if want[name] != got[name]) == []


NESTS = pytest.mark.parametrize("nest", [{}, dict(sst_update=1)], ids=["moves", "changing-sea"])


@requires_gpu
@NESTS
def test_a_parent_with_a_buffer_for_each_tile_steps_on_as_the_whole_one(nest):
    import cupy as cp
    from tilestream import driver, gather, harness, physics_inventory
    from tilestream import test_gate as gate

    cfg = gate.geography_cfg("full+MYNN+Noah-MP")
    whole, _ = harness.make_physics_state(cfg, gate.SEED, geography=harness.make_geography(cfg))
    harness.run_steps(whole, cfg, gate.PHYS_WARMUP)
    words = physics_inventory.carrier_inventory
    store = {name: gather.pinned_copy(cp.asnumpy(value)) for name, value in words(whole).items()}
    kwargs = driver.geography_run_kwargs(cfg, whole, geography_fn=harness.neutral_geography, host=True)
    kwargs["scalars"] = physics_inventory.carrier_scalars(whole)
    run = driver.TiledRun(store, cfg, 48, 40, harness.halo_radius(cfg), 4, **kwargs)
    try:
        assert len(run.tiles) == len(run.specs) == 4
        _whole_and_split(whole, lambda: harness.run_steps(whole, cfg, 1), run, words, nest)
    finally:
        run.close()


@requires_gpu
@NESTS
def test_a_parent_split_over_cards_steps_on_as_the_whole_one(nest):
    from dataclasses import replace
    from gpuwm.core import dycore, streaming
    from gpuwm.core.devices import DeviceOptions
    from tilestream.ranks_gate import config, fixture, make_ranked

    cfg = replace(config(96, 80, 12), mp_physics=10, sf_surface_physics=4, bl_pbl_physics=5, sf_sfclay_physics=5)
    whole, bundle = fixture(cfg)
    options = DeviceOptions(count=2, ids=(0, 0))
    run = make_ranked(bundle, cfg, streaming.ranked_decision(cfg, options), options, None, "threads").tiled_run
    try:
        _whole_and_split(whole, lambda: dycore.step(whole, cfg), run, streaming.streamed_store_inventory(), nest)
    finally:
        run.close()


@requires_gpu
def test_the_parent_steps_on_after_a_nest_born_during_the_run_fed_back():
    from gpuwm.core.model import FeedbackScratch
    from gpuwm.core.physics import _prepare_atmosphere
    from test_noahmp_nested_lifecycle import _model

    _, model = _model(24., 0, dict(opt_btr=2, opt_rsf=2))
    root, nest = model.node(1), model.node(2)
    driver = root.state.physics

    def step(count):
        driver._run_noahmp(_prepare_atmosphere(root.state), root.cfg.run, count)

    def feed():
        nest.coupler.feedback_prepare(nest, FeedbackScratch())
        nest.coupler.feedback_commit(nest)
        nest.coupler.feedback_finalize(nest)

    step(1)
    before = driver.noahmp_params.__dict__[device._COMPACT_CACHE][2]
    # the nest is born now: other soil than its parent, and water where the parent has land
    ground = nest.state.physics.fields
    ground["isltyp"][...] = 3
    ground["xland"][:, 6:9] = np.float32(2.0)
    ground["ivgtyp"][:, 6:9] = 17
    ground["isltyp"][:, 6:9] = 14
    nest.coupler.feedback = 1
    feed()
    step(2)
    after = driver.noahmp_params.__dict__[device._COMPACT_CACHE][2]
    assert int(after["land_j"].size) < int(before["land_j"].size)
    feed()
    step(3)
    assert driver.noahmp_params.__dict__[device._COMPACT_CACHE][2] is after, "the list was made again though nothing moved"

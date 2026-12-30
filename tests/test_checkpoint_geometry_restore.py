"""Checkpoint reconstruction must not transplant a cold-start footprint."""
from types import SimpleNamespace
from dataclasses import replace
import numpy as np
import pytest
from test_nest_relocation_staging import (_cpu_tree, _grandchild, _ramp_state,
                                          _initializer)
from gpuwm.core.nest_relocation import relocate_child


@pytest.mark.parametrize('restore', [False, True])
def test_disjoint_descendant_uses_route_checkpoint_rebuild(monkeypatch, restore):
    from gpuwm import runtime
    from gpuwm.ingest import relocation_init
    plane, parent, child = _cpu_tree()
    grand = _grandchild(child, ratio=3, nx=6, ny=6)
    grand.clock.spec = SimpleNamespace(start_ticks=0)
    grand.clock.tick_den = 1
    grand.state.elapsed_seconds = 0.0
    exp = SimpleNamespace(domains=(parent.cfg, child.cfg, grand.cfg), vertical=None)
    nodes = (parent, child, grand)
    old_static = {'LANDMASK': np.zeros((6, 6), dtype=np.float32)}
    new_static = {'LANDMASK': np.ones((6, 6), dtype=np.float32)}
    model = SimpleNamespace(
        _prepared_by_grid_id={3: SimpleNamespace(static_fields=old_static)},
        walk_parent_first=lambda: iter(nodes))
    corridor = SimpleNamespace(cache_sha256='0'*64, provenance='synthetic corridor', base_at=None, crop_at=lambda *args: new_static)
    calls = []
    def factory(**kwargs):
        def initialize(dc, parent_node, **extra):
            calls.append('geometry')
            static = kwargs['statics_builder'](None, dc)
            return SimpleNamespace(state=_ramp_state(6, 6, offset=12345),
                                   grid='restored-grid', static_fields=static)
        return initialize
    # A LIVE move that strands the descendant (ENGINE-LIST row 42) used to
    # refuse here ("off its own old ground"); it is now a new placement of
    # the descendant, and its land state is the parent's interpolation.
    parent_land = {'tsk': np.full((6, 6), 299.0, dtype=np.float32)}
    def driver(self, initialized, dc, parent_node, moved, **kwargs):
        if restore:
            assert moved == {}, 'checkpoint state must not come from the cold footprint'
        else:
            assert moved is not None and set(moved) == {'tsk'}
            np.testing.assert_array_equal(moved['tsk'], 299.0)
        calls.append('physics')
        return 0.0
    def from_parent(self, new_dc, parent_node, static):
        assert parent_node is child and static is new_static
        calls.append('land-from-parent')
        return {'fields': dict(parent_land), 'receipt': {'source': 'parent (test)'}}
    monkeypatch.setattr(relocation_init, 'real_relocation_initializer', factory)
    monkeypatch.setattr(runtime.PreparedTreeRelocationChildPreparer, '_rebuild_driver', driver)
    monkeypatch.setattr(runtime.PreparedTreeRelocationChildPreparer, '_parent_land', from_parent)
    reground = runtime.build_prepared_tree_descendant_regrounder(
        exp, model=model, corridors={3: corridor}, moving_roots={2})
    args = dict(i_parent_start=child.cfg.i_parent_start+4,
                j_parent_start=child.cfg.j_parent_start,
                initializer=_initializer(plane), static_provenance='synthetic corridor',
                state_digest=lambda state:'digest', staging='host',
                reground_descendant=reground)
    if not restore:
        receipt = relocate_child(child, **args)
        assert calls == ['geometry', 'land-from-parent', 'physics']
        assert grand.grid == 'restored-grid'
        np.testing.assert_array_equal(model._prepared_by_grid_id[3].static_fields['LANDMASK'], 1)
        # Nothing of the stranded descendant was carried: its state is the
        # cold build from its parent, bit for bit.
        np.testing.assert_array_equal(grand.state.thp, _ramp_state(6, 6, offset=12345).thp)
        row = receipt['descendants'][0]
        assert row['new_placement'] is True
        detail = row['reground']
        assert detail['new_placement'] is True
        assert detail['donor_alignment']['pass'] is None
        assert detail['transplant']['stamped_field_count'] == 0
        assert detail['reinitialization']['ground_displacement_parent_cells'] == [
            4 * int(child.cfg.parent_grid_ratio), 0]
        # The health check finds the rim of the last step by these.
        shift = 4 * int(child.cfg.parent_grid_ratio)
        assert child._carried_rim == (shift, 0, 0)
        assert grand._carried_rim == (3 * shift, 0, 0)
        return
    receipt = relocate_child(child, restoring_checkpoint=True, **args)
    assert not hasattr(child, '_carried_rim') and not hasattr(grand, '_carried_rim')
    assert calls == ['geometry', 'physics']
    assert grand.grid == 'restored-grid'
    assert model._prepared_by_grid_id[3].static_fields is not old_static
    np.testing.assert_array_equal(model._prepared_by_grid_id[3].static_fields['LANDMASK'], 1)
    np.testing.assert_array_equal(grand.state.thp, _ramp_state(6, 6, offset=12345).thp)
    detail = receipt['descendants'][0]['reground']
    assert detail['donor_alignment']['pass'] is None
    assert detail['transplant']['checkpoint_reconstruction']


def test_a_nest_put_back_for_its_checkpoint_carried_no_rim():
    from gpuwm.core.relocation_runner import RelocationRunner
    from gpuwm.experiment import RelocationConfig
    from gpuwm.io import nest_ground
    plane, _parent, child = _cpu_tree()
    child.clock.spec, child.clock.tick_den = SimpleNamespace(start_ticks=0), 1
    # Further than one move may go: the run made it in two.
    runner = RelocationRunner(
        config=RelocationConfig(enabled=True, grid_id=2, max_move_parent_cells=1, cadence_seconds=None),
        schedule=SimpleNamespace(clock=SimpleNamespace(tick_den=1), period_ticks=1), provider=object(),
        on_child_built=lambda *args: None, initializer=_initializer(plane), static_provenance='synthetic corridor')
    place = (child.cfg.i_parent_start + 1, child.cfg.j_parent_start + 1)
    nest_ground.put_back(SimpleNamespace(nodes_by_grid_id={2: child}), runner, {2: place})
    assert (child.cfg.i_parent_start, child.cfg.j_parent_start) == place
    assert child.grid == 'new-grid' and getattr(child, '_carried_rim', None) is None


def test_checkpoint_preparer_does_not_change_live_preparer():
    from gpuwm.runtime import RealRelocationChildPreparer
    live = object.__new__(RealRelocationChildPreparer)
    live._captured = {'cold': 'state'}
    live._plan_override = object()
    restore = live.for_checkpoint_restore()
    assert restore._restoring_checkpoint
    assert restore._captured is restore._plan_override is None
    assert not live._restoring_checkpoint
    assert live._captured == {'cold': 'state'}


def test_checkpoint_windows_use_full_footprint_latitude_and_no_cold_donors():
    from gpuwm.runtime import RealRelocationChildPreparer
    live = object.__new__(RealRelocationChildPreparer)
    live._captured = None
    restore = live.for_checkpoint_restore()
    seen = []
    restore._rebuild_driver = lambda initial, dc, parent, land, **kw: seen.append((land, kw)) or 0.0
    grid = SimpleNamespace(cen_lat=25.0, latlon_mass=lambda:(np.ones((6,6))*25, None))
    footprint = SimpleNamespace(grid=grid, static_fields={})
    dc = SimpleNamespace(grid_id=3)
    prepare = restore.prepare_windows(dc, None, footprint)
    initial = SimpleNamespace(grid='slab', static_fields={}, state=SimpleNamespace())
    prepare(initial, dc, (slice(0,2), slice(0,6)))
    assert seen == [({}, {'center_lat':25.0})]
    assert prepare.precipitation_archive == {}
    assert restore._pending_refresh == (3, grid, {})


@pytest.mark.parametrize('restore', [False, True])
def test_disjoint_mover_rebuild_carries_no_state_live_or_restored(restore):
    """A mover rebuilt where it shares no cell with its old footprint.

    Before a checkpoint load that was always legal.  LIVE, it used to stop
    the forecast ("shares no cell"); it is now a new placement of the nest
    (ENGINE-LIST row 42): rebuilt from the parent, nothing carried, and
    named in the receipt.
    """
    from test_nest_relocation_staging import _footprint_statics
    plane, parent, child = _cpu_tree()
    child.cfg = replace(child.cfg, run=replace(child.cfg.run, nx=6, ny=6))
    child.state = _ramp_state(6, 6, statics=_footprint_statics(plane, child.cfg))
    args = dict(i_parent_start=child.cfg.i_parent_start+4,
                j_parent_start=child.cfg.j_parent_start,
                initializer=_initializer(plane), static_provenance='synthetic corridor',
                state_digest=lambda state:'digest', staging='host')
    if not restore:
        receipt = relocate_child(child, **args)
        assert receipt['new_placement'] is True
        assert receipt['donor_alignment']['pass'] is None
        assert receipt['parent_bitwise_unchanged']
        assert receipt['transplant']['stamped_field_count'] == 0
        np.testing.assert_array_equal(child.state.thp, _ramp_state(6, 6, offset=5e5).thp)
        return
    receipt = relocate_child(child, restoring_checkpoint=True, **args)
    assert receipt['donor_alignment']['pass'] is None
    assert receipt['parent_bitwise_unchanged']
    assert receipt['transplant']['checkpoint_reconstruction']
    np.testing.assert_array_equal(child.state.thp, _ramp_state(6, 6, offset=5e5).thp)


@pytest.mark.parametrize('road', ['host', 'device'])
def test_a_nest_inside_a_moving_nest_keeps_its_previous_moist_theta(monkeypatch, road):
    """use_theta_m = 1 converts the next step's heating with t_1, the theta of
    the step before. The mover kept it on its old ground; a nest riding on
    it had t_1 replaced with the current theta at every move.  On a card with
    room for a second copy the outgoing nest stays there until it is carried;
    it went to host memory and back at every move."""
    from gpuwm.core import nest_relocation
    from gpuwm import runtime
    from gpuwm.ingest import relocation_init
    plane, parent, child = _cpu_tree()
    grand = _grandchild(child, ratio=3, nx=60, ny=60)
    grand.clock.spec = SimpleNamespace(start_ticks=0)
    grand.clock.tick_den = 1
    grand.state.elapsed_seconds = 0.0
    for state in (child.state, grand.state):
        state.use_theta_m = 1
        state.thp0 = state.thp - np.float32(0.5)
    grand.state.pb = np.ones((60, 60), np.float32)
    before = grand.state.thp0.copy()
    nodes = (parent, child, grand)
    static = {'LANDMASK': np.ones((60, 60), dtype=np.float32)}
    model = SimpleNamespace(
        _prepared_by_grid_id={3: SimpleNamespace(static_fields=static)},
        walk_parent_first=lambda: iter(nodes))

    def cold(nx, ny):
        state = _ramp_state(nx, ny, offset=5.0e5, with_seeds=True,
                            statics=np.ones((ny, nx), np.float32))
        state.use_theta_m = 1
        state.thp0[...] = -7.0      # the initializer's own t_1
        return state
    monkeypatch.setattr(relocation_init, 'real_relocation_initializer',
                        lambda **_: lambda dc, parent_node, **extra: SimpleNamespace(
                            state=cold(60, 60), grid='new-grid', static_fields=static))
    monkeypatch.setattr(runtime.PreparedTreeRelocationChildPreparer, '_rebuild_driver',
                        lambda self, *args, **kwargs: 0.0)
    outgoing, asked = grand.state, []
    monkeypatch.setattr(nest_relocation, 'choose_staging',
                        lambda state, copies=1: (copies == 1 and asked.append(state)) or (road, {'chosen': road}))
    if road == 'device':
        monkeypatch.setattr(nest_relocation, 'snapshot_state_to_host', None)
    reground = runtime.build_prepared_tree_descendant_regrounder(
        SimpleNamespace(domains=(parent.cfg, child.cfg, grand.cfg), vertical=None), model=model,
        corridors={3: SimpleNamespace(cache_sha256='0'*64, provenance='synthetic corridor', base_at=None, crop_at=lambda *args: static)},
        moving_roots={2})
    receipt = relocate_child(
        child, i_parent_start=child.cfg.i_parent_start + 1, j_parent_start=child.cfg.j_parent_start,
        initializer=_initializer(plane), static_provenance='synthetic corridor',
        state_digest=lambda state: 'digest', staging='device', reground_descendant=reground)
    assert receipt['descendants'][0]['reground']['staging'] == {'mode': road, 'auto': {'chosen': road}}
    assert len(asked) == 1 and asked[0] is outgoing and outgoing.thp is None and grand.state is not outgoing
    shift = 3 * int(child.cfg.parent_grid_ratio)
    assert receipt['descendants'][0]['reground']['transplant']['stamped']['thp0']
    np.testing.assert_array_equal(grand.state.thp0[..., :60 - shift], before[..., shift:])
    np.testing.assert_array_equal(grand.state.thp0[..., 60 - shift:], -7.0)

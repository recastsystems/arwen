"""Canonical host stores remain authoritative after resident initialization."""
from types import SimpleNamespace
import numpy as np
import pytest

from gpuwm.core import health, streaming
from gpuwm.core.nest_relocation import relocate_child
from test_nest_relocation_staging import _cpu_tree, _initializer
from test_store_health_gate import _state, _store, NZ, NY, NX


@pytest.mark.parametrize('prepared_base', [False, True])
def test_attached_host_gate_sees_canonical_poison_and_ignores_stale_snapshot(
        monkeypatch, prepared_base):
    state, carriers = _state(NY)
    store = _store()
    state._streamed_domain = SimpleNamespace(store=store)
    cfg = SimpleNamespace(ny=NY, nx=NX)
    node = SimpleNamespace(state=state, cfg=SimpleNamespace(grid_id=1, run=cfg))
    prepared = (SimpleNamespace(initial_result=SimpleNamespace(base=SimpleNamespace(
        thb=state.thb, mub=state.mub2d, p_top=None))) if prepared_base else None)
    model = SimpleNamespace(_prepared_by_grid_id={1: prepared})
    monkeypatch.setattr(streaming, 'streamed_store_inventory', lambda:
                        lambda template, _: carriers)
    monkeypatch.setattr(health, 'StateHealthValidator', lambda *a, **k:
                        pytest.fail('stale resident validator selected'))
    gate = health.health_validator_for_domain(model, node)
    gate.require_healthy(phase='canonical-healthy')
    assert gate.coverage['not_in_store'] == ()
    state.thp[-1, -1, -1] = np.nan
    gate.require_healthy(phase='stale-resident-poison-is-not-the-forecast')
    store['state/thp'][NZ-1, NY-1, NX-1] = np.nan
    report = gate.validate(phase='canonical-poison')
    assert not report.ok
    assert report.first_bad_field == 'thp'
    assert report.first_bad_index == (NZ-1, NY-1, NX-1)
    assert report.phase == 'canonical-poison'


def test_rebuilt_store_gate_uses_new_template_store_and_full_base(monkeypatch):
    template, carriers = _state(2)
    store = _store()
    full_base = np.full((NZ, NY, NX), 300., np.float32)
    full_mass = np.full((NY, NX), 1000., np.float32)
    stream = SimpleNamespace(template=template, store=store,
        _geography={'setup/thb': full_base, 'setup/mub2d': full_mass})
    state = SimpleNamespace(_streamed_domain=stream, thb=full_base, mub2d=full_mass, p_top=None)
    node = SimpleNamespace(state=state, cfg=SimpleNamespace(grid_id=2,
        run=SimpleNamespace(ny=NY, nx=NX)))
    model = SimpleNamespace(_prepared_by_grid_id={2: SimpleNamespace(streamed_store=object())})
    def inventory(actual, _):
        assert actual is template
        return carriers
    monkeypatch.setattr(streaming, 'streamed_store_inventory', lambda: inventory)
    gate = health.health_validator_for_domain(model, node)
    assert gate.bundle.store is store
    assert gate.bundle.base.thb is full_base
    gate.require_healthy(phase='rebuilt')
    store['state/thp'][-1, -1, -1] = np.nan
    assert not gate.validate(phase='new-store-poison').ok


class _MirroredOwner:
    """A streamed owner whose host store is current only after a drain.

    ``StreamedDomain.store`` drains before it hands the mapping out: the
    deferred seam's scatter tail on one card, every slab of every rank on the
    ranked road (``tilestream.ranks.RankedRun.store``).  ``slabs`` stands for
    the device copy a sweep writes; the mirror catches up on a read.
    """

    def __init__(self, store):
        self._home = store
        self.slabs = {key: value.copy() for key, value in store.items()}
        self.drains = 0

    @property
    def store(self):
        self.drains += 1
        for key, value in self.slabs.items():
            self._home[key][...] = value
        return self._home


def test_attached_gate_drains_the_owner_at_every_validation(monkeypatch):
    """THE BREAKAGE: the gate captured ``attached.store`` once and scanned that
    mapping at every later phase with no drain.  2.8.7's
    ``StreamedDomain.impose_clock`` drained after every step (67e213588), which
    kept the mirror current by accident; the mc-clock fix removed that drain,
    and a 2-card run's periodic and --health-debug gates then scanned the host
    mirror of the last drain while a NaN sat on the slabs.
    """
    state, carriers = _state(NY)
    owner = _MirroredOwner(_store())
    state._streamed_domain = owner
    cfg = SimpleNamespace(ny=NY, nx=NX)
    node = SimpleNamespace(state=state, cfg=SimpleNamespace(grid_id=1, run=cfg))
    model = SimpleNamespace(_prepared_by_grid_id={1: None})
    monkeypatch.setattr(streaming, 'streamed_store_inventory', lambda:
                        lambda template, _: carriers)
    gate = health.health_validator_for_domain(model, node)
    gate.require_healthy(phase='attached')
    before = owner.drains
    owner.slabs['state/thp'][NZ-1, NY-1, NX-1] = np.nan     # the sweep's step
    report = gate.validate(phase='post-step')
    assert owner.drains > before, 'the gate read a store it did not drain'
    assert not report.ok
    assert report.first_bad_field == 'thp'
    assert report.first_bad_index == (NZ-1, NY-1, NX-1)


@pytest.mark.parametrize('ranked', [False, True])
def test_a_host_store_keeps_the_rim_rule_on_the_cells_a_move_carried(monkeypatch, ranked):
    """Three cells south: row 7, the old edge, lies at row 4 until the next step."""
    monkeypatch.setattr(health, 'WRF_EXACT', True)
    state, carriers = _state(NY)
    state.nr = np.zeros((NZ, NY, NX), np.float32)
    state._health_spec_zone = 1
    carriers['state/nr'] = state.nr
    store = _store(**{'state/nr': np.zeros((NZ, NY, NX), np.float32)})
    attached = SimpleNamespace(store=store)
    if ranked:
        attached.tiled_run = SimpleNamespace(
            ranked=True, closed=True, raw_store=store, read_members=lambda names: None)
    state._streamed_domain = attached
    node = SimpleNamespace(
        state=state, clock=SimpleNamespace(ticks=9), _carried_rim=(0, 3, 9),
        cfg=SimpleNamespace(grid_id=2, run=SimpleNamespace(ny=NY, nx=NX)))
    monkeypatch.setattr(streaming, 'streamed_store_inventory', lambda:
                        lambda template, _: carriers)
    gate = health.health_validator_for_domain(SimpleNamespace(_prepared_by_grid_id={}), node)
    store['state/nr'][1, 4, 1] = -1.0e-7
    gate.require_healthy(phase='post-relocation')
    store['state/nr'][1, 3, 1] = -1.0e-7
    assert gate.validate().first_bad_index == (1, 3, 1)
    store['state/nr'][1, 3, 1] = 0.0
    node.clock.ticks += 1
    assert gate.validate().first_bad_index == (1, 4, 1)


def test_exact_mode_accepts_the_nest_it_has_just_moved(monkeypatch):
    """A move, then the check the runner makes: it stopped such runs at nr = -8.23e-08."""
    monkeypatch.setattr(health, 'WRF_EXACT', True)
    plane, _parent, child = _cpu_tree()
    shape = child.state.qv.shape
    child.state.nr = np.zeros(shape, np.float32)
    child.state.nr[..., [0, -1]] = np.float32(-8.23e-8)
    build = _initializer(plane)

    def initializer(dc, parent_node, **kwargs):
        built = build(dc, parent_node, **kwargs)
        built.state.nr = np.zeros(shape, np.float32)
        return built

    relocate_child(child, i_parent_start=child.cfg.i_parent_start + 1,
                   j_parent_start=child.cfg.j_parent_start, initializer=initializer,
                   static_provenance='synthetic', state_digest=lambda s: 'digest', staging='host')
    ratio, moved = int(child.cfg.parent_grid_ratio), child.state.nr
    assert (moved[..., -1 - ratio] < 0).all() and (moved < 0).sum() == moved[..., 0].size
    child.state._health_spec_zone = 1
    child.state.thb, child.state.mub2d = np.zeros(shape, np.float32), np.zeros(shape[-2:], np.float32)
    child.state._streamed_domain = SimpleNamespace(store={'state/nr': moved})
    monkeypatch.setattr(streaming, 'streamed_store_inventory', lambda:
                        lambda template, _: {'state/nr': template.nr})
    gate = health.health_validator_for_domain(SimpleNamespace(_prepared_by_grid_id={}), child)
    gate.require_healthy(phase='post-relocation')
    moved[0, 4, 4] = np.float32(-8.23e-8)
    assert gate.validate().first_bad_index == (0, 4, 4)


@pytest.mark.parametrize('hosts', [None, ('a', 'b')])
def test_a_stopped_run_does_not_wait_for_the_other_hosts_to_name_a_cell(monkeypatch, hosts):
    """THE BREAKAGE: reading the store of a domain split over hosts is an exchange every host takes part in. A host that failed
    alone began one, and waited up to an hour for the others before it said why it stopped."""
    state, carriers = _state(NY)
    store, reads = _store(), []
    store['state/thp'][1, 4, 1] = np.nan
    state._streamed_domain = SimpleNamespace(store=store, tiled_run=SimpleNamespace(
        ranked=True, closed=False, hosts=hosts, raw_store=store, read_members=reads.append))
    node = SimpleNamespace(state=state, cfg=SimpleNamespace(grid_id=1, run=SimpleNamespace(ny=NY, nx=NX)))
    monkeypatch.setattr(streaming, 'streamed_store_inventory', lambda: lambda template, _: carriers)
    gate = health.health_validator_for_domain(SimpleNamespace(_prepared_by_grid_id={}), node)
    gate._slabs_healthy = lambda phase: None            # a card's own slab failed; the whole store names the cell
    failure = health.StepStabilityError('the gate said why', grid_id=1, step=3)
    assert health.name_first_bad_cell(failure, {1: gate}) is failure
    assert bool(reads) is (hosts is None)
    assert ('d01 thp(1, 4, 1)' in str(failure)) is (hosts is None)

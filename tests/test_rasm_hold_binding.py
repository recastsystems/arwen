"""The fast mean must retain the time-t producer while the solve advances."""
from types import SimpleNamespace
import numpy as np
import pytest
from gpuwm.core import rasm


@pytest.mark.parametrize('moist', [0, 1])
@pytest.mark.parametrize('nest_hold', [False, True])
def test_rasm_hold_is_dry_theta_less_300_and_survives_the_solve(monkeypatch, nest_hold, moist):
    """rasm_pmsl adds 300 K to this word: it held thp, theta less the run's own base (290 K at the ground of a met_em
    start) and moist under use_theta_m = 1."""
    monkeypatch.setattr(rasm, 'WRF_EXACT', False)
    theta,qv=np.float32(297.5),np.full((3,2,2),.01,np.float32)
    factor=np.float32(1)+np.float32(461.6/287.)*qv if moist else np.float32(1)
    thb=np.array([290.,295.,301.],np.float32)
    current=np.ascontiguousarray(theta*factor-thb[:,None,None]).astype(np.float32)*np.ones((3,2,2),np.float32)
    saved=current.copy();slot=np.zeros((2,2),np.float32)
    state=SimpleNamespace(thp=current,thp0=saved,thb=thb,qv=qv,use_theta_m=moist,existing_scratch=lambda _:slot)
    if nest_hold:state._wrf_th_phy_m_t0=np.full_like(current,3)
    cfg=SimpleNamespace(mean_diag=1,diurnal_diag=0,dt=12.)
    rasm.prepare(state,cfg)
    current.fill(11)
    if nest_hold:
        assert np.shares_memory(state._rasm_theta_bound,state._wrf_th_phy_m_t0)
        np.testing.assert_array_equal(state._rasm_theta_bound,3)
    else:np.testing.assert_allclose(state._rasm_theta_bound,-2.5,atol=1e-4)
    # A completed solve must checkpoint its owner without serializing the view.
    from gpuwm.io.restart import state_manifest
    carried=SimpleNamespace(thp=current,thp0=saved,
                            _rasm_theta_bound=state._rasm_theta_bound,
                            _rasm_bound_calls=(saved,current))
    manifest=state_manifest(carried)
    assert set(manifest)=={'state/thp'}
    assert manifest['state/thp'] is current


def test_fractional_diurnal_keeps_native_finish_check(monkeypatch):
    monkeypatch.setattr(rasm,'WRF_EXACT',False)
    assert not rasm._bound_clock(SimpleNamespace(diurnal_diag=1,dt=12.5))
    assert not rasm._bound_clock(SimpleNamespace(diurnal_diag=1,dt=13.))
    assert rasm._bound_clock(SimpleNamespace(diurnal_diag=1,dt=12.))


def _host_cupy(monkeypatch):
    import sys
    class Event:
        def __init__(self, **_): pass
        def record(self, stream): pass
        def synchronize(self): pass
    stub=SimpleNamespace(asarray=np.asarray,copyto=np.copyto,empty_like=np.empty_like,asnumpy=np.asarray,
                         cuda=SimpleNamespace(Event=Event))
    monkeypatch.setitem(sys.modules,'cupy',stub)


class _Stream:
    def __enter__(self): return self
    def __exit__(self, *_): return False
    def wait_event(self, event): pass


def _tiled_parent(monkeypatch, base=290.):
    """A 4 x 6 parent in two windows with one row and column of halo, stepped as TiledRun calls its hooks."""
    _host_cupy(monkeypatch)
    def spec(j0,j1,cj0,cny):
        return SimpleNamespace(j0=j0,j1=j1,i0=0,i1=6,cj0=cj0,cny=cny,ci0=0,cnx=6)
    specs=[spec(0,2,0,3),spec(2,4,1,3)]
    store=np.arange(24,dtype=np.float32).reshape(4,6)
    def tile(s):
        slot=np.zeros((s.cny,6),np.float32)
        return SimpleNamespace(thb=np.array([base],np.float32),thp=np.zeros((1,s.cny,6),np.float32),use_theta_m=0,
                               existing_scratch=lambda _:slot)
    tiles=[tile(s) for s in specs]
    run=SimpleNamespace(tiles=tiles,specs=specs,devices=[0,0],post_step_hook=None,pre_step_hook=None)
    return SimpleNamespace(tiled_run=run),store


def _sweep(run, store, change):
    """One step: every window reads the store, asks what the mean will read, moves, and writes its own rows back."""
    seen=np.empty_like(store);old=store.copy()
    for index,(tile,spec) in enumerate(zip(run.tiles,run.specs)):
        tile.thp[0]=old[spec.cj0:spec.cj0+spec.cny]
        run.pre_step_hook(tile,spec,index,_Stream())
        rasm.prepare(tile,SimpleNamespace(mean_diag=1,diurnal_diag=0,dt=12.))
        seen[spec.j0:spec.j1]=tile._rasm_theta_bound[spec.j0-spec.cj0:spec.j1-spec.cj0]
        tile.thp[0]+=np.float32(change)
        run.post_step_hook(tile,spec,index,_Stream())
        store[spec.j0:spec.j1]=tile.thp[0,spec.j0-spec.cj0:spec.j1-spec.cj0]
    return seen


def test_the_mean_of_a_parent_in_tiles_reads_the_theta_before_its_nests_feed_back(monkeypatch):
    """A nest's feedback writes the store between two steps, and the mean read it from there: PMSL_M in tiles was up
    to 0.4 Pa off the whole domain's under every nest."""
    monkeypatch.setattr(rasm,'WRF_EXACT',False)
    stepper,store=_tiled_parent(monkeypatch)
    held=rasm.hold_parent_theta(stepper)
    assert rasm.hold_parent_theta(stepper) is held
    assert held.member(4,6)=={}
    start=store.copy()
    np.testing.assert_array_equal(_sweep(stepper.tiled_run,store,1.),start-10.)
    solved=store.copy()
    store[1:3,2:4]+=5.                       # the feedback
    np.testing.assert_array_equal(held.member(4,6)[rasm.HELD_THETA],(solved-10.)[None])
    np.testing.assert_array_equal(_sweep(stepper.tiled_run,store,1.),solved-10.)


def test_the_held_theta_goes_on_over_a_restart(monkeypatch):
    """From this run's own plane, from a whole run's 50 levels, and from a checkpoint written without it."""
    monkeypatch.setattr(rasm,'WRF_EXACT',False)
    stepper,store=_tiled_parent(monkeypatch)
    held=rasm.hold_parent_theta(stepper)
    plane=np.arange(100,124,dtype=np.float32).reshape(1,4,6)
    held.restore(plane)
    np.testing.assert_array_equal(held.member(4,6)[rasm.HELD_THETA],plane)
    np.testing.assert_array_equal(_sweep(stepper.tiled_run,store,1.),plane[0])
    held.restore(np.concatenate([plane,plane+7]))
    np.testing.assert_array_equal(_sweep(stepper.tiled_run,store,1.),plane[0])
    held.restore(None)
    before=store.copy()
    np.testing.assert_array_equal(_sweep(stepper.tiled_run,store,1.),before-10.)
    # A window of a periodic domain runs past its ends.
    held.restore(plane)
    np.testing.assert_array_equal(held._window(SimpleNamespace(cj0=-1,cny=3,ci0=5,cnx=2)),
                                  plane[0][[3,0,1]][:,[5,0]])


@pytest.mark.parametrize('exact,held',[(False,-2.),(True,8.)])
def test_a_whole_parent_holds_theta_less_300_whatever_its_base(monkeypatch,exact,held):
    """It held theta less the run's own base, 290 K at the ground: PMSL_M of a domain with nests was 0.8 hPa off."""
    import sys
    from gpuwm import wrf_exact
    from gpuwm.core import nest_round_trip
    monkeypatch.setitem(sys.modules,'cupy',SimpleNamespace(empty_like=np.empty_like,float32=np.float32))
    monkeypatch.setattr(wrf_exact,'ENABLED',exact)
    thp=np.full((2,3,3),8.,np.float32)
    state=SimpleNamespace(thp=thp,use_theta_m=0,total_theta=lambda:thp+np.float32(290.))
    node=SimpleNamespace(state=state,children=[object()],cfg=SimpleNamespace(run=SimpleNamespace(mean_diag=1)))
    monkeypatch.setattr(nest_round_trip,'_keeps_th_phy_m_t0',lambda n:bool(n.children))
    nest_round_trip.th_phy_m_t0_after_step(node)
    np.testing.assert_array_equal(state._wrf_th_phy_m_t0,held)
    node.children=[]                          # its last nest is gone
    nest_round_trip.th_phy_m_t0_after_step(node)
    assert state._wrf_th_phy_m_t0 is None

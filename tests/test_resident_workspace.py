"""The physical arrays in each simultaneous group must be independent."""
from dataclasses import replace
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.core import child_memory
from gpuwm.core import resident_workspace as rw, step_scratch as ss
from gpuwm.core.transient_block import TransientBlock
from test_child_workspace import door, mapped, measured_mode, plan  # noqa: F401


def suite(mp, **kwargs):
    cfg = mapped(mp_physics=mp, nssl_ccn_on=-1,
                 bl_mynn_version='wrf_461', nwp_diagnostics=1, uh_layers=1,
                 enable_severe_diagnostics=True)
    return replace(cfg, **kwargs)


def state_for(items, cfg):
    s = SimpleNamespace(_scratch={}, _transient_block=TransientBlock(np))
    s.transient_block = lambda: s._transient_block
    for k in ('p', 'w', 'th_pp', 'w_pp', 'ph_pp', 'p_pp', 'p_pp_old', 'al_pp',
              'u_pp', 'v_pp', 'ww_pp', 'ru_t', 'rv_t', 'rw_t', 'rph_t', 'rth_t'):
        setattr(s, k, np.empty(items[k].shape, np.float32))

    def scratch(shape, key):
        assert shape == items[key].shape
        if key not in s._scratch:
            s._scratch[key] = np.empty(shape, np.float32)
        return s._scratch[key]
    s.scratch = scratch
    return s


@pytest.mark.parametrize('mp', [8])
@pytest.mark.parametrize('nx,ny', [(87, 71), (321, 81), (251, 211), (520, 459)])
def test_each_interval_writes_disjoint_destinations(monkeypatch, mp, nx, ny):
    c = suite(mp, nx=nx, ny=ny)
    e = plan(c).estimate
    assert isinstance(e, child_memory.ChildWorkspaceEstimate)
    assert e.mynn_layout is not None
    items = {v.name:v for v in e.domains[0].items}
    state = state_for(items, c)
    air = rw.bind(state, e.mynn_layout)
    assert len(air) == 10
    assert not set(state._scratch).intersection(('hail_zero', 'refl_10cm', 'diff1_theta_initial'))
    assert ('hail_column_workspace' in state._scratch) == (
        items['hail_column_workspace'].nbytes <= state.rph_t.nbytes)
    pool = {'atmosphere/'+k:v for k,v in air.items()}
    pool.update(state._scratch)
    pool.update(u_pp=state.u_pp, v_pp=state.v_pp, ww_pp=state.ww_pp)
    for patterns in [('atmosphere/', 'physics_qtot', 'mynn_pbl_out_', 'u_pp', 'v_pp'),
                     ('smag_', 'pd_scale'), ('smag_r', 'rk_', 'acoustic_'),
                     ('smag_r', 'moist_rq_t', 'pd_', 'rk_'),
                     ('mp_', 'nssl2_', 'refl_t'), ('hail_',)]:
        live = {k:v for k,v in pool.items() if k.startswith(patterns)}
        for k,a in live.items():
            assert a.flags.c_contiguous and not np.shares_memory(a,state.ww_pp), k
            assert a.shape == (items[k].shape if k in items else a.shape)
        for k,h in combinations(live,2):
            assert not np.shares_memory(live[k],live[h]), (k,h)
    assert not rw.active(state)
    with pytest.raises(ValueError,match='early exit'):
        with rw.step(state,air=air):
            assert rw.active(state) and not rw.active(object())
            assert ss.take_shin_air(state) is air
            assert ss.take_shin_air(state) is None
            raise ValueError('early exit')
    assert not rw.active(state)


@pytest.mark.parametrize('mp', [8])
def test_reach_and_exact_decision(mp):
    c = suite(mp, nx=700, ny=630)
    e = plan(c).estimate
    assert e.mynn_layout is not None
    assert e.private_rate_bytes == child_memory.private_rate_bytes(c)
    assert e.peak_envelope_bytes <= int(15.23 * 2**30) - 512*2**20
    threshold = e.peak_envelope_bytes + 512*2**20
    assert plan(c,free=threshold).mode == "resident"
    assert plan(c,free=threshold-1).mode == "streamed"
    assert e.reserve >= 3*4*c.nx*c.ny*(c.nz+1)
    assert e.solver_bytes == rw.radiation_bytes(c,6000.)


@pytest.mark.parametrize('mp', [8])
def test_no_optimistic_credit_for_other_lifetimes(mp):
    cfg = suite(mp)
    items = {i.name:i for i in plan(cfg).estimate.domains[0].items}
    bad = dict(items)
    bad.pop('ph_pp')
    assert rw.layout(cfg,bad) is None
    for kw in [dict(bldt=1.),dict(umove=5.),dict(hmix_k_diag=1),
               dict(m_opt=1),dict(zadvect_implicit=1),dict(bl_mynn_mixscalars=1)]:
        assert not rw.layout(replace(cfg,**kw),items)


@pytest.mark.parametrize("flag,value", [
    ("fast_defaults_active", False), ("_mode_now", "strict"),
    ("wrf_exact_requested", True), ("_adjoint_attached", True),
])
def test_thompson_requires_ordinary_fast_execution(monkeypatch, flag, value):
    from gpuwm.core import regional_speed
    monkeypatch.setattr(regional_speed, flag, lambda: value)
    assert getattr(plan(suite(8)).estimate, "mynn_layout", None) is None


def test_independent_rates_and_mixed_column_owners(monkeypatch):
    from gpuwm.core import physics
    c = suite(8)
    e = plan(c).estimate
    assert len(e.mynn_layout.air) == 10
    assert not e.mynn_layout.released().intersection(
        {"u_pp", "v_pp", "ww_pp", "physics_theta", "diff1_theta_initial"})
    assert e.solver_bytes < child_memory._radiation(c, 6000.)
    monkeypatch.setattr(physics, "mynn_pbl_step", lambda: None)
    assert getattr(plan(c).estimate, "mynn_layout", None) is None


def test_does_not_replace_existing_nssl_loans():
    for selector in (-1, 0):
        c = suite(18, nssl_ccn_on=selector)
        e = plan(c).estimate
        assert isinstance(e, child_memory.ChildWorkspaceEstimate)
        assert e.mynn_layout is None

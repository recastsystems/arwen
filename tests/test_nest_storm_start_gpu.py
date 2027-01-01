"""Device invariants of reconstruction, independent of any storm score."""
from types import SimpleNamespace

import pytest
from conftest import requires_gpu

pytestmark = [requires_gpu, pytest.mark.gpu]


def _column(cp):
    nz, ny, nx = 8, 36, 42
    def field(shape, x):
        return cp.full(shape, x, dtype=cp.float32)
    cfg = SimpleNamespace(nz=nz, ny=ny, nx=nx, dx=1000., dy=1000., grid_id=2,
                          spec_bdy_width=5, inflow_perturbation_seed=15, use_theta_m=0)
    z = cp.arange(nz+1, dtype=cp.float32) * 981
    dims = (nz, ny, nx)
    state = SimpleNamespace(
        thp=field(dims, 0), thb=field(nz, 300), php=field((nz+1,ny,nx), 0),
        phb=z, dphb_resid=field(nz, 0), u=field((nz,ny,nx+1), 10),
        v=field((nz,ny+1,nx), 3), w=field((nz+1,ny,nx), 0),
        c1h=field(nz, 1), c2h=field(nz, 0), alt=field(dims, 1),
        mub2d=field((ny,nx), 92000), mup=field((ny,nx), 0),
        msft=field((ny,nx), 1), msfu=field((ny,nx+1), 1), msfv=field((ny+1,nx), 1),
        qc=field(dims, .001), qv=field(dims, .012))
    return state, cfg


def test_mass_flux_curl():
    import cupy as cp
    from gpuwm.core.nest_startup import _interior, _restore_overturning
    state, cfg = _column(cp)
    state.w[1:6] = 6
    state.w[3, 18, 18] = 10
    before = state.w.copy()
    _restore_overturning(cp, state, cfg, 3, _interior(cp, cfg))
    assert state.w[3, 18, 18] > 10
    delta = state.w - before
    assert not delta[:, :, :5].any()
    assert not delta[[0, -1]].any()
    div = (cp.diff(state.u, axis=2) + cp.diff(state.v, axis=1)) / 1000 + cp.diff(delta, axis=0) / 100
    assert float(cp.abs(div).max()) < 2e-7
    assert cp.array_equal(state.qc, cp.full_like(state.qc, .001))


@pytest.mark.parametrize("moist", [0, 1])
def test_cell_perturbations_are_isobaric_and_only_in_the_mixed_layer(moist):
    import cupy as cp
    from gpuwm.core.nest_startup import _interior, _seed_layer, _thickness
    state, cfg = _column(cp)
    cfg.use_theta_m = moist
    depth = cp.full_like(state.msft, 400.)
    depth[:, 22:] = 0
    _seed_layer(cp, state, cfg, depth, _interior(cp, cfg))
    assert state.thp[:4, 8:28, 8:22].any()
    assert not state.thp[4:].any()
    assert not state.thp[:, :, 22:].any()
    assert not state.thp[:, :5].any()
    assert float(cp.abs(state.thp.mean(axis=(1, 2))).max()) < 2e-6
    relative = (state.thp + 300) / 300 / (_thickness(state) / 981)
    assert float(cp.abs(relative - 1).max()) < 4.e-7
    assert not state.php[0].any()
    again, _ = _column(cp)
    _seed_layer(cp, again, cfg, depth, _interior(cp, cfg))
    assert cp.array_equal(state.thp, again.thp)


def test_live_nest_carries_a_storm_and_leaves_its_parent_unchanged():
    import cupy as cp
    import numpy as np
    from gpuwm import wrf_exact
    from gpuwm.config import RunConfig
    from gpuwm.core.diagnostics import update_diagnostics
    from gpuwm.core.grid import make_vertical_coord
    from gpuwm.core.nest_startup import start_live
    from gpuwm.core.state import DomainState
    from gpuwm.ingest.real import _make_real_base

    if wrf_exact.ENABLED:
        pytest.skip("The live storm initializer runs in fast mode")
    def domain(gid, nx, ny):
        dx = 3000. / (1 if gid == 1 else 3)
        run = RunConfig(nx=nx, ny=ny, nz=12, dx=dx, dy=dx, ztop=14000.,
                        dt=dx / 200, run_seconds=360., output_interval_s=360.,
                        nested=gid == 2, specified=gid == 1, grid_id=gid,
                        terrain_opt=1, moist=True, mp_physics=8, hypsometric_opt=2)
        coord = make_vertical_coord(run.nz)
        base = _make_real_base(coord, np.zeros((ny, nx)), 5000., run.base_temp, 2)
        state = DomainState(run)
        state.load_base(coord, base)
        for field in (state.msft, state.msfu, state.msfv):
            field.fill(1)
        cfg = SimpleNamespace(grid_id=gid, i_parent_start=14, j_parent_start=11,
                              parent_grid_ratio=3, run=run)
        return SimpleNamespace(cfg=cfg, state=state)
    parent = domain(1, 54, 48)
    child = domain(2, 60, 54)
    child.parent = parent
    p = parent.state
    p.u.fill(8)
    p.v.fill(4)
    p.w[2:7, 16:20, 21:25] = 12
    p.qv.fill(.007)
    p.qr[1:8, 16:20, 21:25] = .001
    p.nr[1:8, 16:20, 21:25] = 2.e4
    p.thp[3:5, 16:20, 21:25] = .25
    update_diagnostics(p, 2)
    original = [f.copy() for f in (p.qr, p.nr, p.w, p.p, p.thp)]
    start_live(child, feedback=0, streamed=False)
    s = child.state
    assert cp.isfinite(s.p).all()
    assert float(s.qr.max()) > .0009 and float(s.nr.max()) > 1.e4
    assert float(s.w.max()) >= 11.9
    assert cp.array_equal(s.qr, s.qr0)
    assert cp.array_equal(s.w, s.w0)
    # Pressure at a collocated cell in the uniform core, away from slopes.
    assert float(cp.abs(s.p[:, 22, 28] - p.p[:, 17, 22]).max()) < .25
    for old, current in zip(original, (p.qr, p.nr, p.w, p.p, p.thp)):
        assert cp.array_equal(old, current)

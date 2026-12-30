"""Compare the mapped h5/v3 and h5/v5 sweeps and the MP18 fast-default launches with their unfused controls.

Keep the numerics mode the same for both arms. Trace kernel selection as well as
comparing output words, so a pair of ordinary launches cannot pass the test.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from conftest import requires_gpu

pytestmark = [pytest.mark.gpu, requires_gpu]


@pytest.fixture
def fast(monkeypatch):
    from gpuwm import numerics, wrf_exact

    if wrf_exact.ENABLED:
        pytest.skip("The exact build does not launch fast forms")
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(numerics, "_mode", "fast")


def _same_words(expected, observed):
    assert expected.keys() == observed.keys()
    for name, a in expected.items():
        b = observed[name]
        assert a.dtype == b.dtype == np.float32 and a.shape == b.shape, name
        assert np.isfinite(a).all() and np.isfinite(b).all(), name
        plain, fused = a.view(np.uint32), b.view(np.uint32)
        if not np.array_equal(plain, fused):
            idx = tuple(np.argwhere(plain != fused)[0])
            pytest.fail(f"{name}{idx} differs {plain[idx]:08x} vs {fused[idx]:08x}, "
                        f"{np.count_nonzero(plain != fused)} of {a.size} words")
    print("equal", len(expected), "arrays", sum(a.size for a in expected.values()), "words")


def _nssl_state(kind, nz, moist):
    import cupy as cp
    from gpuwm.config import RunConfig
    from gpuwm.core import constants
    from gpuwm.core.physics import initialize_physics
    from gpuwm.core.state import DomainState
    from test_nssl2_variants_gpu import _moist_column, _riming_updraft

    # Non-multiples of four and eight exercise both fallout layouts' last block.
    cfg = RunConfig(nx=13, ny=3, nz=nz, dx=300.0, dy=300.0, ztop=nz*250.,
                    dt=1.2, run_seconds=12., moist=True, use_theta_m=moist, mp_physics=18)
    make = _moist_column if kind in ("mixed", "width1") else _riming_updraft
    fields, env = make(nz, cfg.ny, cfg.nx)
    # One empty group, plus an inactive column beside a precipitating one.
    for name, value in fields.items():
        if name not in ("qv", "qnn"):
            value[:, 0, :9] = 0
    if kind == "split":
        # At the bottom of a clear cold column, primary ice can enter
        # through a positive target gradient without a cloud donor.
        fields["qv"][1, 0, 1] = np.float32(.006)
        # Increase drop size in one of each adjacent pair. With the thin
        # surface layer below, some lanes owe extra fallout iterations.
        fields["qndrop"][:, :, 1::2] = fields["qc"][:, :, 1::2] * np.float32(1.e9)
    state = DomainState(cfg)
    for name, value in fields.items():
        getattr(state, name)[...] = cp.asarray(value)
    state.thb.fill(np.float32(300))
    theta = env["theta"]
    if moist:
        theta = theta * (1 + np.float32(constants.RVOVRD) * fields["qv"])
    state.thp[...] = cp.asarray(theta - np.float32(300))
    state.phb[...] = cp.asarray(np.arange(nz+1, dtype=np.float32) * np.float32(250*constants.G))
    state.php.fill(0)
    if kind == "split":
        state.php[1, :, 1::2] = np.float32((.3 - 250.) * constants.G)
    state.p[...] = cp.asarray(env["pressure"])
    state.alt[...] = cp.asarray(np.float32(1) / env["rho"])
    state.w[...] = cp.asarray(env["w"])
    driver = initialize_physics(state, cfg)
    return state, cfg, driver


@pytest.mark.parametrize("kind,nz,moist", [("mixed", 49, 1), ("riming", 16, 0), ("mixed", 65, 0), ("split", 16, 0), ("width1", 16, 0)])
def test_sparse_nssl_matches_ordinary(fast, monkeypatch, kind, nz, moist):
    import cupy as cp
    from gpuwm.core import microphysics, nssl2_fast, nssl2_runtime, refl

    if cp.cuda.Device().compute_capability != "120":
        pytest.skip("The registry fallout and inlined ice preparation launch on SM 120")
    dispatch = nssl2_fast.kernel
    active = nssl2_fast.enabled
    assert active()
    calls = []

    def record(unit, name, *height):
        if unit == "nssl2_driver_support" and kind == "width1":
            # Exercise the single-column specialization on this card
            # as a separate source-level check. Its production dispatch
            # requires a different architecture. Keep the caller's
            # original (ncol, 6) grid and 64-thread blocks.
            from gpuwm.core.kernels import module_options
            assert name == "nssl2_sediment_all_parallel_64"
            module = cp.RawModule(code=nssl2_fast._source(unit, 1), options=module_options(unit))
            launch = module.get_function(name)
        else:
            launch = dispatch(unit, name, *height)

        def called(*args):
            calls.append(unit)
            launch(*args)
        return called

    monkeypatch.setattr(nssl2_fast, "kernel", record)
    reference = {}
    for take in (False, True):
        # Turn off this transformation alone. Preserve the ordinary form's
        # options, lookup tables, shape parameters and physics driver.
        monkeypatch.setattr(nssl2_fast, "enabled", active if take else lambda: False)
        state, cfg, driver = _nssl_state(kind, nz, moist)
        names = (*nssl2_runtime._REGISTRY_NAMES, "thp", "h_diabatic", "effc", "effi", "effs")
        start = state.qv.copy()
        for step, radar in enumerate((False, False, True)):
            if kind == "split" and step == 1:
                # Initialization removes sub-threshold condensate. Supply
                # the trace on the subsequent Registry-input path as well
                # as restoring large drops that have already fallen out.
                state.qc[0, 0, 2] = np.float32(1.e-16)
                state.qc[0, 1, 1] = np.float32(.005)
                state.qndrop[0, 1, 1] = np.float32(5.e6)
            calls.clear()
            result = microphysics.apply(state, cfg, cfg.dt, refl_10cm_due=radar)
            driver.accept_microphysics(result)
            observed = {key: cp.asnumpy(getattr(state, key)) for key in names}
            for key, _ in nssl2_runtime._PRECIPITATION_SLOTS:
                observed[key] = cp.asnumpy(getattr(result, key))
            if radar:
                observed["refl"] = cp.asnumpy(refl.consume_refl_10cm(state))
            assert driver.microphysics_updates == step + 1
            assert bool(cp.any(state.qv != start))
            if not take:
                assert not calls
                reference[step] = observed
                continue
            print(kind, nz, step, "radar", radar, "launches", calls)
            _same_words(reference[step], observed)
            expected = {"nssl2_scatter_radii" if radar else "nssl2_nucond_scatter"}
            # the solve takes the supersaturations the ice preparation has just computed, where that ran
            expected |= {"nssl2_prepare_ice", "nssl2_gs_supersaturation"} if step and not radar else {"nssl2_fused_gs"}
            expected.add("nssl2_registry_fall" if step else "nssl2_driver_support")     # each up to 128 levels
            assert set(calls) == expected


def _scalar_state(mp, nz):
    import cupy as cp
    from gpuwm.core import moist
    from gpuwm.verify.npref import random_acoustic_state

    state, cfg = random_acoustic_state(seed=718, nz=nz, ny=37, nx=65, hybrid_opt=2,
                                       hill_height=200., msf_amp=.09, f_amp=1.e-4,
                                       moist=True, mp_physics=mp)
    cfg = replace(cfg, specified=True, spec_zone=1, relax_zone=4, spec_bdy_width=5,
                  h_sca_adv_order=5, v_sca_adv_order=3, h_mom_adv_order=5, v_mom_adv_order=3,
                  use_theta_m=1, diff_opt=1, km_opt=4, moist_adv_opt=1, scalar_adv_opt=1)
    state.use_theta_m = 1
    if mp == 28:
        # The dry child of GSD MYNN and RUC with fifth-order columns and the implicit vertical split.
        cfg = replace(cfg, v_sca_adv_order=5, v_mom_adv_order=5, zadvect_implicit=1, use_theta_m=0, diff_opt=2,
                      bl_pbl_physics=5, bl_mynn_version="gsd_41", sf_sfclay_physics=5, sf_surface_physics=3,
                      ra_rrtmg_variant="rrtmg_legacy")
        state.use_theta_m = 0
    state.mup0[...] = state.mup
    state.u *= np.float32(100.)
    state.v *= np.float32(80.)
    rng = np.random.default_rng(42)
    species = moist.moist_species(state)
    assert len(species) == {8: 8, 18: 16, 28: 11}[mp]
    for i, name in enumerate(species):
        a = getattr(state, name)
        q = rng.uniform(0.01, 1., size=a.shape).astype(np.float32)
        if name == "qv":
            q *= np.float32(.012)
        else:
            # Lower-only, upper-only, empty and full vertical masks.
            # Keep a dry tile beside wet ones, including a partial east edge.
            if i % 4 == 1:
                q[12:] = 0
            if i % 4 == 2:
                q[:-7] = 0
            if i % 4 == 3:
                q.fill(0)
            q[:, :20, :36] = 0
            q *= np.float32(.001 if name in ("qc", "qi", "qr", "qs", "qg", "qh") else 25.)
        a[...] = cp.asarray(q)
        getattr(state, name+"0")[...] = a
    # A specified forecast requires the external vapor table even
    # though advance_scalars_stage itself can be called without one.
    from gpuwm.ingest import lateral_bc
    first = lateral_bc.domain_boundary_snapshot(state)
    assert "qv" in first
    later = {key: data * 1.0001 for key, data in first.items()}
    boundaries = lateral_bc.build_lateral_boundaries(
        [first, later], [0., 3600.], spec_bdy_width=cfg.spec_bdy_width,
        spec_zone=cfg.spec_zone, relax_zone=cfg.relax_zone)
    lateral_bc.attach_lateral_boundaries(state, boundaries)
    return state, cfg, species


def _several_cells(state, cfg, rw, dt):
    """The factor that takes the largest vertical Courant number of ``rw`` to 4.5 cells a step."""
    import cupy as cp

    mass = state.mub2d + state.mup
    rdnw = state.rdnw
    layer = state.c1h[1:, None, None] * mass + state.c2h[1:, None, None]
    spacing = 2. / (rdnw[1:] + rdnw[:-1])[:, None, None]
    return 4.5 / float(cp.abs(rw[1:-1] * dt / spacing / layer).max())


@pytest.mark.parametrize("mp,nz", [(8, 49), (8, 65), (18, 49), (28, 49), (28, 6)])
def test_ordered_pack_matches_single_species(fast, monkeypatch, mp, nz):
    import cupy as cp
    from gpuwm.core import arwen_plus, dycore, ieva, moist, scalar_pack

    monkeypatch.setenv("ARWEN_PLUS", "1")
    if mp == 28:
        # The ordinary order of terms is the downscale child's; a forecast of its own takes the quicker joined kernels.
        monkeypatch.setattr(arwen_plus, "_CHILD_PARTS", arwen_plus._CHILD_SETS[0][0])
    kernel = scalar_pack._kernel
    launches = []

    def trace(name, count, weno=False, order=0, ordered=False, occupied=False, *args, **form):
        call = kernel(name, count, weno, order, ordered, occupied, *args, **form)

        def logged(*args):
            launches.append((name, count, order, ordered, occupied))
            call(*args)
        return logged

    monkeypatch.setattr(scalar_pack, "_kernel", trace)
    reference = {}
    for take in (False, True):
        monkeypatch.setenv("ARWEN_PLUS_SCALARS", str(int(take)))
        state, cfg, names = _scalar_state(mp, nz)
        assert bool(scalar_pack.holds(state, cfg)) == take
        ru, rv, ww = dycore.stage_fluxes(state, cfg)
        # Retain a non-zero contribution even to a previously empty layer.
        fixed = {"qc": cp.zeros_like(state.qc)}
        fixed["qc"][-1, -2, -2] = cp.float32(.001)
        for step, dt in enumerate((cfg.dt/3, cfg.dt/2, cfg.dt)):
            split = {}
            if ieva.active_stage(cfg, step):
                explicit, implicit = ieva.split_scalar_omega(state, cfg, ww, state.mub2d + state.mup, dt)
                # Several cells a step in both directions beside faces of less than one, on every kind of face.
                explicit[1:-1, ::3, ::4] *= cp.float32(_several_cells(state, cfg, explicit, dt))
                split["implicit"] = ieva.ScalarSplit(explicit, implicit)
            launches.clear()
            moist.advance_scalars_stage(state, cfg, ru, rv, ww, dt,
                                        final=step == 2, apply_relax=step == 0,
                                        physics_tendencies=None, fixed_tendencies=fixed, **split)
            observed = {n: cp.asnumpy(getattr(state, n)) for n in names}
            assert bool(cp.any(state.qv != state.qv0))
            if not take:
                assert not launches
                reference[step] = observed
                continue
            print(mp, nz, step, "launches", launches)
            _same_words(reference[step], observed)
            entry = "scalar_pack_sweep" if step == 2 else "scalar_pack_stage"
            selected = [row for row in launches if row[0] == entry]
            assert sum(row[1] for row in selected) == len(names)
            assert all(row[2:4] == (5 if mp == 28 else 3, True) for row in selected)
            if step == 2:
                assert max(row[1] for row in selected) == (2 if mp == 18 else 3)
                if mp != 28:
                    assert all(row[4] == (mp == 8 and nz <= 64) for row in selected)

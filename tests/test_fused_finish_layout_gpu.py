"""The fused finish must preserve every face, including its alternate launch for very long domains."""
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu

pytestmark = [pytest.mark.gpu, requires_gpu]


@pytest.mark.parametrize("ny, mapped", [(13, True), (65535, False)])
def test_finish_grid_limits_match_separate_launches(monkeypatch, ny, mapped):
    import cupy as cp
    from gpuwm import numerics, wrf_exact
    from gpuwm.core import arwen_plus_rk3_slow, dycore

    if wrf_exact.ENABLED:
        pytest.skip("The exact build does not launch the fused finish")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(numerics, "_mode", "fast")
    # The 65535 rows (plus an exterior V face) exceed the transposed
    # grid's extent. Keep the other two axes short to bound test memory.
    nz, nx = 3, 7
    xy, mass = (ny, nx), (nz, ny, nx)
    cfg = SimpleNamespace(open_x=False, open_y=False, specified=mapped, nested=False)
    results = []
    for prepare in (dycore._prepare_small_step_finish_launch, arwen_plus_rk3_slow.prepare_small_step_finish_fused):
        rng = np.random.default_rng(4091)

        def field(shape, base=0., scale=1.):
            return cp.asarray((base + scale * rng.uniform(-1., 1., size=shape)).astype(np.float32))

        state = SimpleNamespace(
            p=field(mass, 5.e4), has_msf=mapped, thb=field(mass if mapped else (nz,), 300.),
            c1h=field((nz,), .5, .4), c2h=field((nz,), 4000., 1000.),
            c1f=field((nz+1,), .5, .4), c2f=field((nz+1,), 4000., 1000.),
            msft=field(xy, 1., .1), msfu=field((ny, nx+1), 1., .1), msfv=field((ny+1, nx), 1., .1),
            mub2d=field(xy, 9.e4, 2.e3), mup=field(xy), mu_pp=field(xy),
            thp=field(mass), th_pp=field(mass), h_diabatic=field(mass, 0., .001),
        )
        for name, pp, shape in (("u", "u_pp", (nz, ny, nx+1)), ("v", "v_pp", (nz, ny+1, nx)),
                                ("w", "w_pp", (nz+1, ny, nx)), ("php", "ph_pp", (nz+1, ny, nx))):
            setattr(state, name, field(shape))
            setattr(state, pp, field(shape))
        prepare(state, cfg, 1.2 if mapped else 0.)()
        results.append({name: cp.asnumpy(getattr(state, name)) for name in ("u", "v", "w", "thp", "php", "mup")})

    for name, plain in results[0].items():
        fused = results[1][name]
        assert np.isfinite(plain).all(), name
        np.testing.assert_array_equal(plain.view(np.uint32), fused.view(np.uint32), err_msg=name)
    print("finish", ny, mapped, sum(a.size for a in results[0].values()), "equal words")


@pytest.mark.parametrize("held", [False, True])
def test_dry_stage_with_or_without_physics(monkeypatch, held):
    """Without a diffusion package the fixed term is absent, or entirely from physics, including vertical forcing."""
    from dataclasses import replace
    import cupy as cp
    from gpuwm import numerics, wrf_exact
    from gpuwm.core import arwen_plus_rk3_slow as slow, dycore
    from gpuwm.core.physics import PhysicsTendencies
    from gpuwm.verify.npref import random_acoustic_state

    if wrf_exact.ENABLED:
        pytest.skip("The exact build does not launch the fused seed")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(numerics, "_mode", "fast")
    s, cfg = random_acoustic_state(seed=331, nz=8, ny=13, nx=35)
    cfg = replace(cfg, diff_opt=2, km_opt=1, khdif=0., kvdif=0., diff_6th_opt=0)
    assert not dycore._held_forward_tendencies(cfg)
    physics = None
    if held:
        physics = PhysicsTendencies.zeros(s, optional_components=("rw",))
        for n, a in enumerate((physics.ru, physics.rv, physics.rw, physics.rtheta), 1):
            a[...] = cp.arange(a.size, dtype=np.float32).reshape(a.shape) * np.float32(.125*n)
    fixed = slow.prefold_dry_fixed(s, cfg, physics)
    assert fixed[-1] is held
    names = ("ru_t", "rv_t", "rw_t", "rth_t", "rph_t", "rmu_t")
    for add in (False, True):
        def fill():
            for index, name in enumerate(names):
                getattr(s, name).fill(np.float32(index + 1))

        fill()
        if not add:
            dycore._prepare_tendency_zero(s)()
        if physics is not None:
            physics.add_to_slow(s)
        dycore.add_fixed_dry_tendencies(s, cfg)
        expected = {name: cp.asnumpy(getattr(s, name)) for name in names}
        fill()
        slow.seed_stage_tendencies(s, cfg, fixed, add=add)
        for name, plain in expected.items():
            fused = cp.asnumpy(getattr(s, name))
            np.testing.assert_array_equal(plain.view(np.uint32), fused.view(np.uint32), err_msg=name)
        print("held", held, "add", add, sum(a.size for a in expected.values()), "equal words")

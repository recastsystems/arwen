"""Thompson's scalars step with rotated buffers and without dry blocks in the words of the separate stages."""
from dataclasses import replace

import numpy as np
import pytest

from conftest import requires_gpu

pytestmark = [pytest.mark.gpu, requires_gpu]


@pytest.mark.parametrize("nz", [9, 49, 70])
@pytest.mark.parametrize("case", ("dry", "cloud", "moved", "edge", "words", "held", "new_wind", "new_mass"))
def test_thompson_keeps_its_words_without_the_dry_blocks(monkeypatch, case, nz):
    import cupy as cp
    from gpuwm import numerics
    from gpuwm.core import moist, scalar_pack as pack
    from gpuwm.verify.npref import random_acoustic_state

    if moist.WRF_EXACT or cp.cuda.runtime.is_hip:
        pytest.skip("CUDA ordered fast transport")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_DYCORE_FAST_ADVECTION", "1")
    monkeypatch.setenv("ARWEN_PLUS", "1")
    monkeypatch.setattr(numerics, "_mode", "fast")
    built = []
    original = pack._kernel

    def record(name, *args, **kw):
        built.append(name)
        return original(name, *args, **kw)

    monkeypatch.setattr(pack, "_kernel", record)

    def run(way):
        monkeypatch.setenv("GPUWM_SCALAR_ACTIVITY", "1" if way == "skip" else "0")
        built.clear()
        rng = np.random.default_rng(8)
        s, cfg = random_acoustic_state(seed=43, nz=nz, ny=75, nx=163, hybrid_opt=2, hill_height=250., msf_amp=.12,
                                       moist=True, mp_physics=8)
        cfg = replace(cfg, specified=True, spec_zone=1, relax_zone=3, spec_bdy_width=4, use_theta_m=1, diff_opt=1,
                      km_opt=4, bl_pbl_physics=5, h_mom_adv_order=5, h_sca_adv_order=5, v_mom_adv_order=3,
                      v_sca_adv_order=3, moist_adv_opt=1, scalar_adv_opt=1)
        names = tuple(moist.moist_species(s))
        assert len(names) == 8
        held = {n: cp.zeros_like(s.p) for n in names}
        for m, n in enumerate(names):
            field = np.zeros(s.p.shape, np.float32)
            if n == "qv":
                field[:] = rng.uniform(0, 2e-2, field.shape)
            elif case == "words" and n == "qg":
                field[nz // 2, 40, 60:64] = [-0., 1e-41, np.inf, np.nan]
            elif case not in ("dry", "words"):
                k, j, i = (nz // 3 + m) % (nz - 2), 12 + 5 * m, 20 + 15 * m
                field[k:k+2, j:j+5, i:i+9] = rng.uniform(0, 1e-3, (2, 5, 9))
            getattr(s, n)[...] = cp.asarray(field)
        mu0 = cp.full_like(s.mup, 65536.)
        mu = mu0.copy()
        if case == "cloud":
            mu += cp.asarray(rng.uniform(-9, 9, mu.shape).astype(np.float32))
        flux = tuple(cp.asarray(rng.uniform(-3e5, 3e5, a.shape).astype(np.float32)) for a in (s.u, s.v))
        w = rng.uniform(-300, 300, s.w.shape).astype(np.float32)
        w[0] = w[-1] = 0
        flux += (cp.asarray(w),)
        result = []
        for step in range(3):
            for a in held.values():
                a.fill(0)
            held["qv"][...] = cp.asarray(rng.uniform(-1e-3, 1e-3, s.p.shape).astype(np.float32))
            if step and case == "moved":
                for n in names:
                    a = getattr(s, n)
                    a[:, :, :-15] = a[:, :, 15:].copy()
                    a[:, :, -15:] = 0
                s.qr[nz // 2, 20:50, -12:-4] = np.float32(1.e-4)
            if step and case == "edge":
                s.qr[1:nz // 2, 10:30, :5] = np.float32(3.e-4)
            if step and case == "held":
                held["qs"][nz // 2 + step, 55, 90:97] = np.float32(.5)
            for n in names:
                getattr(s, n + "0")[...] = getattr(s, n)
            live = {n: getattr(s, n) for n in names}
            plan = held if way == "separate" else pack.rolling_sources(s, cfg, held, cfg.dt)
            if way != "separate":
                assert plan is not None and plan.noted == (way == "skip")
            for k in (1, 2, 3):
                if case == "new_mass" and k == 2:
                    mu.view(cp.uint32)[38, 74] = np.uint32(1)
                if case == "new_wind" and k == 3:
                    flux[1][3, 38, 134] = np.float32(np.inf)
                pack.advance(s, cfg, *flux, mu0, mu, cfg.dt/(4-k), first=k == 1, final=k == 3, fixed_tendencies=plan,
                             physics_tendencies=None, export=False, ordered=True)
                result += [getattr(s, n).get().view("u4") for n in names]
            assert all(getattr(s, n) is a for n, a in live.items())
        assert ("scalar_pack_banded_noted" in built) == ("scalar_pack_banded_middle" in built) == (way == "skip")
        assert ("scalar_pack_rolling_sweep" in built) == (way == "skip" and nz <= 64)
        assert ("scalar_pack_copy" in built) == (way == "separate")
        return result

    dense, skip = run("dense"), run("skip")
    pairs = [("skip", skip)]
    if case != "new_wind":
        # The separate stages sweep no dry block, whatever the wind there is. They lose the NaN of an infinite one.
        pairs.append(("separate", run("separate")))
    for way, found in pairs:
        for n, (old, new) in enumerate(zip(dense, found, strict=True)):
            np.testing.assert_array_equal(new, old, err_msg=f"{way}, array {n}")

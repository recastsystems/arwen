"""One filter record belongs to one scalar update on one state."""

from dataclasses import replace

import numpy as np
import pytest

from conftest import requires_gpu

pytestmark = [pytest.mark.gpu, requires_gpu]

CASES = ("dry", "cloud", "new_wind", "new_mass", "expired", "minus_zero")


@pytest.mark.parametrize("nz", [7, 49, 70])
@pytest.mark.parametrize("case", CASES)
def test_dry_scalar_blocks_match_the_ordinary_step(monkeypatch, case, nz):
    _compare_stages(monkeypatch, case, nz)


@pytest.mark.parametrize("middle,final,ny", [
    ((44, 13, 83, 45), (51, 20, 69, 31), 75),
    ((0, 0, 74, 36), (0, 0, 67, 29), 75),
    ((89, 39, 74, 36), (96, 46, 67, 29), 75),
    ((44, 8, 83, 178), (51, 15, 69, 164), 203),     # more than 20 blocks high: the grid of the stage is padded
], ids=["inside", "west-south", "east-north", "tall"])
@pytest.mark.parametrize("case", ["dry", "cloud", "words", "new_wind"])
def test_dry_scalar_window(monkeypatch, middle, final, ny, case):
    from gpuwm.core.nssl2_window import Window

    _compare_stages(monkeypatch, case, 49, (Window(*middle, 163, 49), Window(*final, 163, 49)), ny)


def _compare_stages(monkeypatch, case, nz, boxes=None, ny=75):
    import cupy as cp
    from gpuwm import numerics
    from gpuwm.core import coordinate_filter, moist, scalar_pack as pack
    from gpuwm.verify.npref import random_acoustic_state

    if moist.WRF_EXACT or cp.cuda.runtime.is_hip:
        pytest.skip("CUDA mapped fast transport")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_DYCORE_FAST_ADVECTION", "1")
    monkeypatch.setenv("ARWEN_PLUS", "1")
    monkeypatch.setattr(numerics, "_mode", "fast")
    if boxes:
        def columns(state, cfg, final):
            assert state._tile_buffer
            return boxes[int(final)]

        monkeypatch.setattr(pack, "_storm_stage_columns", columns)
        x, y = boxes[1].x + 34, boxes[1].y + (17 if boxes[1].y == 0 else 8)
    built = []
    original = pack._kernel

    def record(name, *args, **kw):
        built.append(name)
        if boxes:
            assert kw.get("window", False) == (name not in ("scalar_pack_stage", "scalar_pack_banded_first"))
        return original(name, *args, **kw)

    monkeypatch.setattr(pack, "_kernel", record)

    def run(sparse):
        monkeypatch.setenv("GPUWM_SCALAR_ACTIVITY", "1" if sparse else "0")
        built.clear()
        rng = np.random.default_rng(5)
        s, cfg = random_acoustic_state(seed=42, nz=nz, ny=ny, nx=163, hybrid_opt=2,
                                       hill_height=250., msf_amp=.12, moist=True, mp_physics=18)
        if boxes:
            s._tile_buffer = True
        cfg = replace(cfg, specified=True, spec_zone=1, relax_zone=3, spec_bdy_width=4,
                      use_theta_m=1, diff_opt=1, km_opt=4, bl_pbl_physics=5,
                      h_mom_adv_order=5, h_sca_adv_order=5, v_mom_adv_order=3,
                      v_sca_adv_order=3, moist_adv_opt=1, scalar_adv_opt=1)
        names = tuple(moist.moist_species(s))
        fixed = {n: cp.empty_like(s.p) for n in names}
        for m, n in enumerate(names):
            field = np.zeros(s.p.shape, np.float32)
            if n == "qv":
                field[:] = rng.uniform(0, 2e-2, field.shape)
            elif case == "words":
                if n == "qh":
                    field[nz // 2, y, x:x+4] = [-0.0, 1.e-41, np.inf, np.nan]
                elif n == "qc":
                    # Only the unused end of the interior sweep is wet.
                    field[35, 40, 139] = 1.e-4
            elif case != "dry" and case != "expired":
                k, j, i = (nz // 3 + m) % nz, 12 + 3 * m, 20 + 8 * m
                field[k:k+2, j:j+5, i:i+9] = rng.uniform(0, 1e-3, field[k:k+2, j:j+5, i:i+9].shape)
            if case == "minus_zero" and n == "qh":
                field[nz // 2, 40, 90] = -0.0
                field[nz // 2, 30, 120] = np.float32(1e-41)
            getattr(s, n)[...] = cp.asarray(field)
            getattr(s, n + "0")[...] = cp.asarray(field)
        mu0 = cp.full_like(s.mup, 65536.)
        mu = mu0.copy()
        if case == "cloud":
            mu += cp.asarray(rng.uniform(-9, 9, mu.shape).astype(np.float32))
        flux = tuple(cp.asarray(rng.uniform(-3e5, 3e5, a.shape).astype(np.float32)) for a in (s.u, s.v))
        w = rng.uniform(-300, 300, s.w.shape).astype(np.float32)
        w[0] = w[-1] = 0
        flux += (cp.asarray(w),)
        rows = [(getattr(s, n + "0"), fixed[n]) for n in names]
        with pack.collect_activity(s) as ticket:
            coordinate_filter.launch(s, cfg, rows, cp.ones_like(s.p), mu0, .12, cfg.dt/3)
        plan = pack.rolling_sources(s, cfg, fixed, cfg.dt,
                                    occupancy=ticket.entry if sparse else None)
        assert plan is not None and ticket.entry is not None
        result = []
        for k in (1, 2, 3):
            if case == "expired" and k == 2:
                with pack.collect_activity(s):
                    pass
                s.qc[3, 38, 74] = np.float32(1.e-4)
            if case == "new_mass" and k == 2:
                mu.view(cp.uint32)[38, 74] = np.uint32(1)
            if case == "new_wind" and k == 3:
                j, i = (y, x) if boxes else (38, 134)
                flux[1][3, j, i] = np.float32(np.inf)
            pack.advance(s, cfg, *flux, mu0, mu, cfg.dt/(4-k), first=k == 1, final=k == 3,
                         fixed_tendencies=plan, physics_tendencies=None, export=False,
                         ordered=True)
            region = np.s_[:, :, :]
            if boxes and k > 1:
                box = boxes[k-2]
                region = np.s_[:, box.y:box.y+box.height, box.x:box.x+box.width]
            result.extend(getattr(s, n)[region].get().view("u4") for n in names)
            if boxes and k == 2:
                result.extend(fixed[n][region].get().view("u4") for n in names)
            if case == "new_wind" and k == 3:
                assert bool(cp.isnan(s.qc[region]).any())
        assert ("scalar_pack_banded_first" in built) == sparse
        assert ("scalar_pack_banded_middle" in built) == (sparse and case != "expired")
        assert ("scalar_pack_rolling_sweep" in built) == (sparse and nz <= 64 and case != "expired")
        return result

    for old, new in zip(run(False), run(True), strict=True):
        np.testing.assert_array_equal(old, new)

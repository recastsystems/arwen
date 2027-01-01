"""Compare the packed LES scalar filter with the bounded WRF row launch."""
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu
from les_tiny import tiny_words

pytestmark = [requires_gpu, pytest.mark.gpu]


def _terrain(nz, ny, nx, spacing):
    """Base geopotential over a plain, slopes the taper weakens the filter on, and a cliff it stops the filter at."""
    x = np.arange(nx) * np.ones((ny, 1))
    y = np.arange(ny)[:, None] * np.ones(nx)
    ground = spacing * (.045 * np.maximum(x - nx // 4, 0) + .15 * np.maximum(x - 3 * nx // 4, 0) + .04 * np.maximum(y - ny // 3, 0))
    share = np.linspace(1., 0., nz + 1)[:, None, None]
    return np.ascontiguousarray(9.81 * (20000. * (1 - share) + ground * share), dtype=np.float32)


def _tapered_share(phb, spacing):
    """Shares of the x faces with no, a partial and a full taper at map factor one."""
    jump = np.abs(np.diff(phb[:-1], axis=2)) / (.1 * 9.81 * spacing)
    return (jump == 0).mean(), ((jump > 0) & (jump < 1)).mean(), (jump >= 1).mean()


@pytest.mark.parametrize("nz,ny,nx,count,km", [
    (64, 7, 7, 1, 2), (64, 15, 36, 15, 3), (64, 51, 130, 16, 2),
    (80, 15, 36, 15, 2), (80, 51, 130, 16, 2),
    (81, 7, 7, 1, 2), (96, 15, 36, 15, 2), (112, 27, 65, 8, 2),
    (128, 51, 130, 16, 2), (129, 15, 36, 15, 2), (300, 27, 65, 16, 2), (320, 15, 36, 8, 2),
])
@pytest.mark.parametrize("form", ["wrf_461", "noaa_wrf39"])
@pytest.mark.parametrize("slope", [0, 1])
def test_les_diff6_words(monkeypatch, nz, ny, nx, count, km, slope, form):
    import cupy as cp
    from gpuwm import numerics
    from gpuwm.config import RunConfig
    from gpuwm.core import dycore, les_diff6, les_fast, moist

    monkeypatch.setenv("GPUWM_LES_DIFF6_PACK", "1")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_WRF_EXACT", "0")
    monkeypatch.setenv("ARWEN_PLUS", "0")
    monkeypatch.setattr(numerics, "_mode", "fast")
    monkeypatch.setattr(dycore, "WRF_EXACT", False)
    monkeypatch.setattr(dycore, "BIGSTEP_ENABLED", False)
    cfg = RunConfig(nx=nx, ny=ny, nz=nz, dx=100., dy=100., dt=.4, ztop=20000., run_seconds=4.,
                    mp_physics=18, moist=True, use_theta_m=1, diff_opt=2, km_opt=km,
                    bl_pbl_physics=0, specified=True, spec_zone=1, diff_6th_opt=2,
                    diff_6th_slopeopt=slope, diff_6th_factor=.12,
                    diff_6th_form=form, diff_6th_factor2=.04 if form == "noaa_wrf39" else None)
    if (slope or form == "noaa_wrf39") and not les_fast.wide_filter():
        pytest.skip("the packed taper and the packed edge were not compared on this card and compiler")
    padded = {} if form == "noaa_wrf39" else None        # NOAA's form: the general launch over copies padded with the edge
    shape = (nz, ny, nx)
    rng = np.random.default_rng(747)
    slots = {}
    s = SimpleNamespace(p=SimpleNamespace(shape=shape), has_msf=True, existing_scratch=slots.get,
                        c1h=cp.asarray(np.linspace(1.15, -.003, nz, dtype=np.float32)),
                        c2h=cp.asarray(np.linspace(-14, 71400, nz, dtype=np.float32)),
                        msft=cp.asarray(rng.uniform(.62, 1.38, (ny, nx)).astype("f4")),
                        msfu=cp.asarray(rng.uniform(.62, 1.38, (ny, nx + 1)).astype("f4")),
                        msfv=cp.asarray(rng.uniform(.62, 1.38, (ny + 1, nx)).astype("f4")),
                        phb=cp.asarray(_terrain(nz, ny, nx, 100.)))
    mu = cp.asarray(rng.uniform(7.2e4, 9.5e4, (ny, nx)).astype("f4"))
    fields = rng.standard_normal((count, *shape), dtype=np.float32)
    incoming = rng.standard_normal(fields.shape, dtype=np.float32)
    edge = np.array([0., -0., 2.**-126, -2.**-126, 1.e-40, -1.e-40, 1.e-45, 2.e-42,
                     -2.e-42, 2.**-124, 1., 1.5, 2., 3., 2**20, 2**-64], dtype=np.float32)
    fields[:, :11] = np.resize(edge, fields[:, :11].shape)
    incoming[:, :11] = np.resize(edge[::-1], incoming[:, :11].shape)
    fields[:, 12:20] = 0.
    fields[:, 14:19, ny//2, nx//2] = -0.
    fields[:, 16:, ny//2, nx//2] = 1.e-38
    fields[:, 23::9, ny//2, nx//2] = np.nan
    fields[:, 25::9, ny//2, nx//2+1] = -np.inf
    src, expected, actual = cp.asarray(fields), cp.asarray(incoming), cp.asarray(incoming)
    rows = []
    for i, name in enumerate((moist.SPECIES + moist.NSSL_SPECIES)[:count]):
        field = src[i]
        setattr(s, name + "0", field)
        slot = "smag_r" + name
        slots[slot] = actual[i]
        rows.append((field, None, None, s.c1h, s.c2h, slot, ""))
        dycore.add_diff6_row(cfg, slot, field, expected[i], mu, s.c1h, s.c2h, "",
                             phb=s.phb, msfu=s.msfu, msfv=s.msfv, msft=s.msft, edge=padded)
    assert (expected[:, :, 0].get().view("u4") != incoming[:, :, 0].view("u4")).any() == (padded is not None)     # up to the edge or not
    batch = les_diff6.plan(s, cfg, rows, mu)
    assert batch is not None
    les_diff6.launch(s, cfg, mu, batch)
    np.testing.assert_array_equal(actual.get().view("u4"), expected.get().view("u4"))
    np.testing.assert_array_equal(src.get().view("u4"), fields.view("u4"))

    # Repeat with dense signed subnormals in the field and accumulated carry.
    signed = tiny_words(fields.shape, nz)
    src.set(signed.view(np.float32))
    expected.set(tiny_words(incoming.shape, nz + 1).view(np.float32))
    actual[...] = expected
    for i, row in enumerate(rows):
        dycore.add_diff6_row(cfg, row[5], row[0], expected[i], mu, s.c1h, s.c2h, "",
                             phb=s.phb, msfu=s.msfu, msfv=s.msfv, msft=s.msft, edge=padded)
    les_diff6.launch(s, cfg, mu, batch)
    np.testing.assert_array_equal(actual.get().view("u4"), expected.get().view("u4"))
    np.testing.assert_array_equal(src.get().view("u4"), signed)


@pytest.mark.parametrize("nz,ny,nx,km", [
    (64, 7, 7, 2), (64, 15, 36, 2), (64, 51, 130, 2), (80, 27, 65, 2), (128, 15, 36, 2), (320, 15, 36, 2),
    # beside a boundary-layer scheme (km_opt = 4): any depth, and no turbulence energy
    (30, 27, 65, 4), (40, 51, 130, 4), (60, 15, 36, 4), (64, 51, 130, 4)])
@pytest.mark.parametrize("form", ["wrf_461", "noaa_wrf39"])
@pytest.mark.parametrize("slope", [0, 1])
def test_joined_rows_words(monkeypatch, nz, ny, nx, km, slope, form):
    """Wind, theta and TKE in one launch leave the words of the five general launches, high faces included."""
    import cupy as cp
    from gpuwm import numerics
    from gpuwm.config import RunConfig
    from gpuwm.core import dycore, les_diff6, les_fast

    for name, value in (("GPUWM_LES_DIFF6_PACK", "1"), ("GPUWM_NUMERICS", "fast"), ("GPUWM_FAST_DEFAULTS", "1"),
                        ("GPUWM_WRF_EXACT", "0"), ("ARWEN_PLUS", "0")):
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(numerics, "_mode", "fast")
    monkeypatch.setattr(dycore, "WRF_EXACT", False)
    monkeypatch.setattr(dycore, "BIGSTEP_ENABLED", False)
    cfg = RunConfig(nx=nx, ny=ny, nz=nz, dx=100., dy=100., dt=.4, ztop=20000., run_seconds=4.,
                    mp_physics=18 if km == 2 else 8, moist=True, use_theta_m=1, diff_opt=2 if km == 2 else 1, km_opt=km,
                    bl_pbl_physics=0 if km == 2 else 11, specified=True,
                    spec_zone=1, diff_6th_opt=2, diff_6th_slopeopt=slope, diff_6th_factor=.12,
                    diff_6th_form=form, diff_6th_factor2=.04 if form == "noaa_wrf39" else None)
    if not les_fast.wide_filter():
        pytest.skip("the five rows were not compared in one launch on this card and compiler")
    monkeypatch.setattr(dycore, "DomainState", SimpleNamespace)
    padded = {} if form == "noaa_wrf39" else None
    ground = _terrain(nz, ny, nx, 100.)
    if nx >= 36:
        assert min(_tapered_share(ground, 100.)) > .05         # the plain, the slopes and the cliff all take part
    rng = np.random.default_rng(1129)
    on_card = lambda a: cp.asarray(np.ascontiguousarray(a, dtype=np.float32))
    slots = {}
    s = SimpleNamespace(p=SimpleNamespace(shape=(nz, ny, nx)), has_msf=True, existing_scratch=slots.get,
                        scratch=lambda dims, name: slots[name],
                        c1h=on_card(np.linspace(1.15, -.003, nz)), c2h=on_card(np.linspace(-14, 71400, nz)),
                        c1f=on_card(np.linspace(1.17, 0, nz + 1)), c2f=on_card(np.linspace(-20, 72000, nz + 1)),
                        msft=on_card(rng.uniform(.62, 1.38, (ny, nx))), msfu=on_card(rng.uniform(.62, 1.38, (ny, nx + 1))),
                        msfv=on_card(rng.uniform(.62, 1.38, (ny + 1, nx))), phb=on_card(ground))
    mu = on_card(rng.uniform(7.2e4, 9.5e4, (ny, nx)))
    kinds = (("smag_ru", "x", (nz, ny, nx + 1)), ("smag_rv", "y", (nz, ny + 1, nx)), ("smag_rw", "z", (nz + 1, ny, nx)),
             ("smag_rth", "", (nz, ny, nx)), ("smag_rtke", "", (nz, ny, nx)))[:5 if km == 2 else 4]
    assert les_diff6.beside_a_boundary_layer(s, cfg) is (km == 4)
    for tiny in (False, True):
        rows, expected, before = [], {}, {}
        for i, (slot, stag, dims) in enumerate(kinds):
            if tiny:
                q, t = (tiny_words(dims, nz + 2*i + n).view(np.float32) for n in (0, 1))
            else:
                q, t = rng.standard_normal(dims, dtype=np.float32), rng.standard_normal(dims, dtype=np.float32)
                q[12:20] = 0.
                q[14:19, ny//2, nx//2] = -0.
                q[23::9, ny//2, nx//2] = np.nan
                q[25::9, ny//2, nx//2 + 1] = -np.inf
            own = (s.c1f, s.c2f) if stag == "z" else (s.c1h, s.c2h)
            rows.append((on_card(q), None, None, *own, slot, stag))
            slots[slot], expected[slot], before[slot] = on_card(t), on_card(t), q.view("u4").copy()
            dycore.add_diff6_row(cfg, slot, rows[-1][0], expected[slot], mu, *own, stag,
                                 phb=s.phb, msfu=s.msfu, msfv=s.msfv, msft=s.msft, edge=padded)
        batch = les_diff6.plan_rows(s, cfg, rows, mu)
        assert batch is not None
        les_diff6.launch_rows(s, cfg, mu, batch)
        for q, _, _, c1, c2, slot, stag in rows[:0 if form == "noaa_wrf39" else 2]:
            dycore.diff6_high_face(s, cfg, slot, q, s.scratch(q.shape, slot), mu, c1, c2, stag)
        for q, *_, slot, _ in rows:
            np.testing.assert_array_equal(slots[slot].get().view("u4"), expected[slot].get().view("u4"), err_msg=slot)
            np.testing.assert_array_equal(q.get().view("u4"), before[slot], err_msg=slot)

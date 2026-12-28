"""Check the CUDA gust on the CPU against the area equations and across tile seams."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.core import severe_diagnostics as severe
from tilestream import harness
from tilestream.multigpu import plan_split
from tilestream.spec import plan_tiles
import _severe_host as host


@pytest.fixture(scope="module")
def cpu(tmp_path_factory):
    if not host.compiler():
        pytest.skip("needs a C++ compiler")
    return host.build(tmp_path_factory.mktemp("gust"))


@pytest.fixture
def run(cpu, monkeypatch):
    host.use(monkeypatch, cpu)

    def compute(fields, periodic=False, start_minutes=0):
        shape = fields["p"].shape
        cfg = host.config(shape, specified=not periodic, bl_pbl_physics=5,
                          severe_diagnostics_start_minutes=start_minutes)
        state = host.state(shape, elapsed=15)
        state.use_theta_m = 1
        vars(state).update(fields)
        state.physics.fields = fields
        severe.update(state, cfg)
        return np.stack([state._scratch["sv_gust10"], state._scratch["sv_max_gust10"]])

    return compute


def _fields():
    rng = np.random.default_rng(325)
    ny, nx, nz = 17, 23, 10
    plane = (ny, nx)
    k = np.arange(nz)[:, None, None]
    r = rng.uniform(.003, .015, (nz, ny, nx))
    theta_v = 302 + rng.uniform(-.3, .3, plane) + k * rng.uniform(.08, .8, plane) + .002 * k**4
    z = np.array([0, 30, 80, 160, 300, 500, 800, 1200, 1800, 2600, 3600])
    a = dict(u=11 + 1.6*k + rng.normal(size=(nz, ny, nx+1)), v=rng.normal(size=(nz, ny+1, nx)),
             w=rng.uniform(-7, 5, (nz+1, ny, nx)), ht=np.zeros(plane), phb=z*9.81,
             php=np.zeros((nz+1, ny, nx)), thb=np.full(nz, 300), thp=theta_v*(1+r)-300,
             p=99700 - 300*k + rng.uniform(-600, 600, plane), alt=np.ones(r.shape), qv=r,
             u10=rng.uniform(7, 12, plane), v10=rng.uniform(-3, 3, plane),
             ust=rng.uniform(.65, 1.1, plane), t2=rng.uniform(297, 303, plane),
             q2=rng.uniform(.003, .015, plane), hfx=rng.uniform(-300, 420, plane),
             qfx=rng.uniform(0, .00016, plane), qke=rng.choice([.01, 22], size=r.shape, p=[.8, .2]))
    a["ust"][::4, ::3] = .13
    a["u10"][:6, :6] = a["v10"][:6, :6] = 0
    a["u10"][2, 2] = .08
    return {name: x.astype(np.float32) for name, x in a.items()}


def _reference(fields):
    """Independent double precision calculation. Each real neighbour contributes once."""
    def mean(x):
        windows = np.lib.stride_tricks.sliding_window_view(np.pad(x, 2, constant_values=np.nan), (5, 5))
        return np.nanmean(windows, axis=(-2, -1))

    a = SimpleNamespace(**{k: v.astype(float) for k, v in fields.items()})
    g, rv = 9.81, 1.60836237
    wind = np.hypot(a.u10, a.v10)
    us = wind * np.sqrt(mean(a.ust**2) / mean(np.maximum(wind, .5)**2))
    z = (a.php + a.phb[:, None, None]) / g - a.ht
    zm = (z[1:] + z[:-1]) / 2
    ps = a.p[0] + .5 * g * (1+a.qv[0]) / a.alt[0] * (z[1]-z[0])
    vf = (1+rv*a.q2) / (1+a.q2)
    thg = a.t2 * (ps / 100000)**(-.28571429)
    rho = ps / (287*a.t2*vf)
    tg = mean(thg*vf)
    heat = mean((a.hfx*vf/1004.5 + (rv-1)*thg*a.qfx) / rho)
    lift = np.cbrt(.4 * zm * g * np.maximum(heat, 0) / tg)
    energy = np.maximum(.5*getattr(a, "qke", 0), 3.75*us**2 + lift**2)
    u, v = (a.u[:, :, 1:]+a.u[:, :, :-1])/2, (a.v[:, 1:]+a.v[:, :-1])/2
    # Match the model's float32 theta_v inputs before differencing nearly equal layers.
    moist = 1 + rv*fields["qv"]
    theta = (fields["thp"] + fields["thb"][:, None, None]) / moist
    tv = (theta * moist / (1 + fields["qv"])).astype(float)
    speed = np.hypot(u, v)
    ri = g/tv[0] * (tv-tv[0]) * (zm-zm[0]) / np.maximum((u-u[0])**2 + (v-v[0])**2 + 100*us**2, 1e-10)
    top = zm[-1].copy()
    for k in range(len(zm)-1, 0, -1):
        crosses = (ri[k-1] < .25) & (ri[k] >= .25)
        f = (.25-ri[k-1]) / np.where(crosses, ri[k]-ri[k-1], 1)
        top = np.where(crosses, zm[k-1] + f*(zm[k]-zm[k-1]), top)

    def integral(x, ground):
        previous = np.concatenate([ground[None], x[:-1]])
        return np.cumsum(.5*(previous+x)*np.diff(zm, axis=0, prepend=0), axis=0)

    buoy = integral(1/tv-1/tv[0], 1/tg-1/tv[0])
    need = g*zm*(tv*buoy + (tv/tv[0]-1)*zm)
    can = (zm <= top) & (integral(energy, energy[0]) >= need)
    carried = np.max(np.where(can, speed, wind), axis=0)
    cap = wind + 7.71*np.cbrt(us**3 + top*.4*g*np.maximum(heat, 0)/(24*tg))
    sinking = np.logical_and.accumulate(a.w[1:] < 0) & (zm <= 3000)
    down = np.minimum(-.75*(a.w[1:]+a.w[:-1])/2, (speed-wind)*(1-np.minimum(.5, zm/2000)))
    return np.maximum(np.minimum(carried, cap), wind + np.maximum(0, np.where(sinking, down, 0).max(axis=0)))


@pytest.mark.parametrize("scheme_energy", [False, True])
def test_area_gust(run, scheme_energy):
    fields = _fields()
    if not scheme_energy:
        del fields["qke"]
    gust, peak = run(fields)
    np.testing.assert_allclose(gust, _reference(fields), rtol=2e-6, atol=2e-6)
    np.testing.assert_array_equal(peak, gust)


def test_lake_and_calm_wind(run):
    a = _fields()
    for name, value in dict(u=25, v=0, w=0, hfx=0, qfx=0, t2=315, ust=.94, u10=10, v10=0).items():
        a[name].fill(value)
    a["ust"][8, 10] = .13
    a["u10"][:6, :6] = 0
    a["u10"][2, 2] = .08
    gust, peak = run(a, periodic=True, start_minutes=15)
    np.testing.assert_array_equal(peak, gust)  # Warm-up reports the gust of the moment.
    assert gust[3, 3] == 0
    assert gust[2, 2] == pytest.approx(.08 + 7.71*.94*.08/.5)
    expected = 10 + 7.71*np.sqrt((24*.94**2 + .13**2)/25)
    np.testing.assert_allclose(gust[6:11, 8:13], expected, rtol=1e-6)
    assert gust[8, 13] == pytest.approx(10 + 7.71*.94)


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("ranked", [False, True])
def test_two_cell_halo(run, periodic, ranked):
    fields = _fields()
    ny, nx = fields["ht"].shape
    if periodic:
        fields["u"][:, :, -1] = fields["u"][:, :, 0]
        fields["v"][:, -1] = fields["v"][:, 0]
    whole = run(fields, periodic)
    tiled = np.empty_like(whole)
    specs = (plan_split(nx, ny, 2, gx=2, gy=2, periodic=periodic) if ranked
             else plan_tiles(nx, ny, 8, 7, halo=2, periodic=periodic))
    for t in specs:
        tile = {}
        for name, x in fields.items():
            if x.ndim == 1:
                tile[name] = x
                continue
            jj = np.arange(t.cj0, t.cj0+t.cny+(name == "v"))
            ii = np.arange(t.ci0, t.ci0+t.cnx+(name == "u"))
            if periodic:
                jj, ii = jj % ny, ii % nx
            tile[name] = np.ascontiguousarray(x[..., jj[:, None], ii])
        tiled[:, t.j0:t.j1, t.i0:t.i1] = run(tile, periodic)[
            :, t.j0-t.cj0:t.j1-t.cj0, t.i0-t.ci0:t.i1-t.ci0]
    np.testing.assert_array_equal(tiled.view("u4"), whole.view("u4"))


def test_severe_halo_after_dynamics():
    cfg = harness.make_config(96, 96, moist_adv_opt=1)
    on = replace(cfg, enable_severe_diagnostics=True)
    for radius in (harness.halo_radius, harness.stage_halo_radius):
        assert radius(on) == radius(cfg) + 2
        assert radius(replace(on, nwp_diagnostics=1)) == radius(on)


def test_first_frame_ground_across_bands():
    a = _fields()
    fields = {k.upper(): v for k, v in a.items()}
    fields["PSFC"] = a["p"][0]
    ny, nx = fields["U10"].shape
    whole = severe._start_ground(fields, slice(0, ny), np)
    for top in range(0, ny, 3):
        part = slice(top, min(ny, top + 3))
        for band, plane in zip(severe._start_ground(fields, part, np), whole):
            np.testing.assert_array_equal(band, plane[part])

    wind = np.hypot(a["u10"].astype(float), a["v10"])
    q = a["q2"].astype(float)
    vf = (1 + 461.6/287*q)/(1 + q)
    pressure = fields["PSFC"].astype(float)
    theta = a["t2"] / (pressure/1e5)**(287/1004.5)
    rho = pressure / (287*a["t2"].astype(float)*vf)
    heat = a["hfx"]/(rho*1004.5)*vf + (461.6/287-1)*theta*a["qfx"]/rho
    for j, i in np.ndindex(ny, nx):
        box = np.s_[max(0, j-2):j+3, max(0, i-2):i+3]
        drag = np.mean(a["ust"][box].astype(float)**2) / np.mean(np.maximum(wind[box], .5)**2)
        want = wind[j, i]*np.sqrt(drag), np.mean((theta*vf)[box]), np.mean(heat[box])
        np.testing.assert_allclose([p[j, i] for p in whole], want, atol=1e-12, rtol=1e-12)

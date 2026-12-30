"""What the severe weather fields mean, checked on columns with a known answer. No card."""
import copy
import dataclasses

import numpy as np
import pytest

from gpuwm.core import severe_diagnostics as severe, uh_diag
import _severe_host as host

SHAPE = (60, 7, 9)                                    # 250 m levels to 15 km


@pytest.fixture(scope="module")
def kernel(tmp_path_factory):
    if host.compiler() is None:
        pytest.skip("needs a C++ compiler")
    return host.build(tmp_path_factory.mktemp("severe"))


@pytest.fixture
def step(kernel, monkeypatch):
    host.use(monkeypatch, kernel)

    def run(state, steps=1, **changes):
        severe_cfg = host.config(SHAPE, **changes)
        for _ in range(steps):
            severe.update(state, severe_cfg)
            state.elapsed_seconds += severe_cfg.dt
        return {name: state._scratch[slot] for slot, (name, _, _) in severe.HISTORY.items()}
    return run


def profile(function):
    faces = np.linspace(0.0, 15000.0, SHAPE[0] + 1)
    return function(0.5 * (faces[1:] + faces[:-1]))


def test_rotation_is_updraft_times_vorticity_through_the_layer(step, monkeypatch):
    monkeypatch.setattr(uh_diag, "own_hemisphere", lambda: True)
    state = host.state(SHAPE, w=10.0, top=15300.0)     # 255 m levels: 11 lie wholly in 2-5 km and in 0-3 km, 7 in 0-2 km
    vort = 0.01
    state.v[:] = (vort * 1000.0 * np.arange(SHAPE[2]))[None, None]
    out = step(state)
    assert out["UH25"][3, 4] == pytest.approx(10.0 * vort * 11 * 255.0, rel=1e-4)
    assert out["UH03_NOW"][3, 4] == pytest.approx(10.0 * vort * 11 * 255.0, rel=1e-4)
    assert not out["UH25_MIN"].any()
    state.f = np.full(SHAPE[1:], -1e-4, "f4")          # the southern hemisphere's cyclones turn the other way
    out = step(state)
    assert out["UH25_MIN"][3, 4] == pytest.approx(-10.0 * vort * 11 * 255.0, rel=1e-4)
    assert out["UH03_MIN"][3, 4] == pytest.approx(out["UH03_NOW"][3, 4], rel=1e-6) and out["UH03_MIN"][3, 4] < 0
    assert out["UH02_MIN"][3, 4] == pytest.approx(-10.0 * vort * 7 * 255.0, rel=1e-4)


def uneven(rng, **fields):
    """Storm winds over hills on a map projection, half of the cells south of the equator."""
    state = host.state(SHAPE, **fields)
    faces = np.linspace(0.0, 1.0, SHAPE[0] + 1)[:, None, None]
    state.ht[:] = rng.random(SHAPE[1:]) * 300.0
    state.php[:] = 9.81 * (state.ht[None] * (1.0 - faces) + rng.normal(0, 3, state.php.shape) * (faces > 0))
    state.u[:], state.v[:] = rng.normal(0, 15, state.u.shape), rng.normal(0, 15, state.v.shape)
    state.w[:] = 2.0 + rng.normal(0, 3, state.w.shape)
    state.msfu[:], state.msfv[:] = 1 + rng.random(state.msfu.shape) * 0.05, 1 + rng.random(state.msfv.shape) * 0.05
    state.f = np.where(np.arange(SHAPE[2]) < 4, -1e-4, 1e-4) * np.ones(SHAPE[1:], "f4")
    state.f = state.f.astype("f4")
    return state


@pytest.mark.parametrize("own", [True, False])
def test_helicity_is_wrf_s_up_heli_max_of_the_step(step, monkeypatch, own):
    """UH25 and UP_HELI_MAX of one state hold the same words, and so do the low layers and the minima."""
    monkeypatch.setattr(uh_diag, "own_hemisphere", lambda: own)
    rng = np.random.default_rng(11)
    state = uneven(rng)
    out = step(state)
    seen = 0
    for (low, high), now, least in (((2000.0, 5000.0), "UH25", "UH25_MIN"), ((0.0, 3000.0), "UH03_NOW", "UH03_MIN"),
                                    ((0.0, 2000.0), None, "UH02_MIN")):
        uh, use = uh_diag.cal_helicity_uh_columns_np(
            state.u, state.v, state.w, state.php, state.phb, state.msfu, state.msfv, state.ht, state.dn, state.dnw,
            state.fnm, state.fnp, state.cf1, state.cf2, state.cf3, 1e-3, 1e-3, bottom_m=low, top_m=high)
        most, turned = np.zeros(SHAPE[1:], "f4"), np.zeros(SHAPE[1:], "f4")
        uh_diag.apply_uh_smoother_max_np(uh, use, most, state.f)
        uh_diag.apply_uh_smoother_max_np(-uh, use, turned, state.f)
        assert not use.all() and (most > 0).any() and (turned > 0).any()
        if now:
            assert np.array_equal(np.maximum(out[now], 0.0), most), now
        assert np.array_equal(-out[least], turned), least
        seen += (most > 0).sum()
    assert seen > 20


@pytest.mark.parametrize("own", [True, False])
def test_one_launch_folds_every_layer_as_wrf_s_smoother_and_copies_do(step, monkeypatch, own):
    """Two windows of 2-5 km and the 0-1, 0-2 and 0-3 km maxima over three steps, words and boundary rows of the host's fold;
    the severe set makes the same fields from the shared columns as from its own."""
    monkeypatch.setattr(uh_diag, "own_hemisphere", lambda: own)
    rng = np.random.default_rng(12)
    layers = {"both": (2000.0, 5000.0), "01": (0.0, 1000.0), "02": (0.0, 2000.0), "03": (0.0, 3000.0)}
    ours, hosts = ({name: np.zeros(SHAPE[1:], "f4") for name in layers} for _ in range(2))
    late, rose = np.zeros(SHAPE[1:], "f4"), 0
    for number in range(3):
        state = uneven(rng, top=9000.0)            # 300 m levels: three lie wholly in 0-1 km
        cfg = host.config(SHAPE)
        columns, low = np.empty((4, *SHAPE[1:]), "f4"), np.empty(SHAPE[1:], "f4")
        severe.helicity_columns(state, cfg, columns, low)
        alone = np.empty_like(columns)
        severe.helicity_columns(state, cfg, alone)
        assert np.array_equal(columns[:3], alone[:3])
        before = {name: plane.copy() for name, plane in ours.items()}
        severe.helicity_maxima(state, cfg, columns, low, ours["both"], late if number else None, ours["01"], ours["02"], ours["03"])
        for name, (bottom, top) in layers.items():
            uh, use = uh_diag.cal_helicity_uh_columns_np(
                state.u, state.v, state.w, state.php, state.phb, state.msfu, state.msfv, state.ht, state.dn, state.dnw,
                state.fnm, state.fnp, state.cf1, state.cf2, state.cf3, 1e-3, 1e-3, bottom_m=bottom, top_m=top)
            uh_diag.apply_uh_smoother_max_np(uh, use, hosts[name], state.f)
            assert np.array_equal(ours[name], hosts[name]), (number, name)
            rose += (ours[name] > before[name]).sum()
        if not number:
            assert not late.any()
            first = ours["both"].copy()
    assert rose > 60 and (late > 0).any() and np.array_equal(np.maximum(first, late), ours["both"])
    shared, single = uneven(np.random.default_rng(13)), uneven(np.random.default_rng(13))
    severe.helicity_columns(shared, host.config(SHAPE), columns, low)
    severe.update(shared, host.config(SHAPE), columns)
    severe.update(single, host.config(SHAPE))
    for slot in severe.HISTORY:
        assert np.array_equal(shared._scratch[slot], single._scratch[slot], equal_nan=True), slot


def map_gust(z, thv, u, v, e, u10, ust, thvg, wthv):
    """rw-post's gust (group_e/gust.rs, the lower of two) for one column, in binary64."""
    top = z[-1]
    ri_prev = 0.0
    for k in range(1, len(z)):
        den = max((u[k] - u[0]) ** 2 + (v[k] - v[0]) ** 2 + 100.0 * ust ** 2, 1e-10)
        ri = 9.81 / thv[0] * (thv[k] - thv[0]) * (z[k] - z[0]) / den
        if ri >= 0.25:
            top = z[k - 1] + (0.25 - ri_prev) / (ri - ri_prev) * (z[k] - z[k - 1])
            break
        ri_prev = ri
    faces, energy, inverse = np.r_[0.0, z], np.r_[e[0], e], 1.0 / np.r_[thvg, thv]
    best = u10
    for k in range(len(z)):
        if k and z[k] > top:
            break
        mean = np.trapezoid(energy[:k + 2], faces[:k + 2]) / z[k]
        lift = 9.81 * (thv[k] * np.trapezoid(inverse[:k + 2], faces[:k + 2]) - z[k])
        if mean >= lift:
            best = max(best, np.hypot(u[k], v[k]))
    sigma = (ust ** 3 + top * 0.4 * 9.81 * max(wthv, 0.0) / (24 * thvg)) ** (1 / 3)
    return min(best, u10 + 7.71 * sigma)


def test_the_boundary_layer_gust_is_the_maps_gust(step):
    """Forty columns from calm nights to windy afternoons, with MYNN's energy and with the surface layer's."""
    rng = np.random.default_rng(8)
    seen = []
    for case in range(40):
        warm, ust, hfx, qfx, u10 = rng.normal(0, 5), 0.05 + rng.random(), rng.normal(50, 150), rng.random() * 1e-4, rng.random() * 8
        thv = profile(lambda z: 300.0 + rng.normal(0, 1) * (z < 1000) + 5e-3 * np.maximum(z - rng.random() * 2500, 0))
        u = u10 + profile(lambda z: rng.random() * 25 * np.minimum(z / 800.0, 1.0)) + rng.normal(0, 1, SHAPE[0])
        v = rng.normal(0, 2, SHAPE[0])
        qke = np.where(rng.random(SHAPE[0]) < 2, rng.random() * 6 * np.exp(-profile(lambda z: z) / 1500.0), 0)
        own = case % 2
        state = host.state(SHAPE, wind=(u, v), theta=thv, u10=u10, v10=0.0, ust=ust, t2=296.0 + warm, q2=0.0, hfx=hfx,
                           qfx=qfx, qke=qke)
        z = state.z
        ps = state.p[0, 0, 0] + 0.5 * 9.81 / state.alt[0, 0, 0] * 250.0
        thg = (296.0 + warm) * (1e5 / ps) ** 0.28571429
        rho = ps / (287.0 * (296.0 + warm))
        wthv = hfx / (rho * 1004.5) + 0.60836237 * thg * qfx / rho
        e = 0.5 * qke if own else 3.75 * ust ** 2 + np.cbrt(0.4 * z * 9.81 * max(wthv, 0.0) / thg) ** 2
        want = map_gust(z, thv, u, v, e, u10, ust, thg, wthv)
        out = step(state, bl_pbl_physics=5 if own else 1)["GUST10"][3, 4]
        assert out == pytest.approx(want, rel=2e-4), case
        seen.append(want / u10)
    assert min(seen) < 1.1 and max(seen) > 2.0         # some columns bring nothing down and some a lot


def test_a_jet_over_a_stable_night_stays_aloft(step):
    wind = profile(lambda z: np.where(z < 200.0, 3.0, 20.0))
    night = dict(wind=(wind, 0.0), theta=profile(lambda z: 300.0 + 0.02 * z), w=-0.05, qr=1e-3,
                 u10=2.0, v10=0.0, ust=0.1, t2=293.0, q2=5e-3, hfx=-20.0, qfx=0.0)
    out = step(host.state(SHAPE, **night))
    assert 2.0 <= out["GUST10"][3, 4] < 3.5


def test_a_downdraft_counts_when_it_reaches_the_ground(step):
    wind = profile(lambda z: np.where(z < 1000.0, 10.0, 40.0))
    faces = np.linspace(0.0, 15000.0, SHAPE[0] + 1)
    reaching = np.where((faces > 0) & (faces < 4000.0), -8.0, 0.0)
    aloft = np.where((faces > 1000.0) & (faces < 4000.0), -8.0, 0.0)
    base = dict(wind=(wind, 0.0), u10=10.0, v10=0.0)
    # three quarters of its speed, until the wind aloft has no more to give
    assert step(host.state(SHAPE, w=reaching, **base))["GUST10"][3, 4] == pytest.approx(10.0 + 0.75 * 8.0, rel=1e-5)
    assert step(host.state(SHAPE, w=5 * reaching, **base))["GUST10"][3, 4] == pytest.approx(10.0 + 30.0 * 0.5, abs=1.0)
    assert step(host.state(SHAPE, w=aloft, **base))["GUST10"][3, 4] == pytest.approx(10.0)


def test_a_gust_is_never_stronger_than_the_wind_it_comes_from(step):
    rng = np.random.default_rng(3)
    state = host.state(SHAPE, u10=0.0, v10=0.0, ust=0.0, t2=300.0, q2=0.0, hfx=0.0, qfx=0.0)
    state.u[:] = rng.normal(0, 15, state.u.shape)
    state.v[:] = rng.normal(0, 15, state.v.shape)
    state.w[1:] = rng.normal(-3, 3, state.w[1:].shape)
    state.physics.fields["u10"][:] = rng.normal(0, 5, SHAPE[1:])
    state.physics.fields["ust"][:] = rng.random(SHAPE[1:])
    state.physics.fields["hfx"][:] = rng.normal(100, 200, SHAPE[1:])
    out = step(state)
    speed = np.hypot(0.5 * (state.u[..., 1:] + state.u[..., :-1]), 0.5 * (state.v[:, 1:] + state.v[:, :-1]))
    ground = np.abs(state.physics.fields["u10"])
    assert (out["GUST10"] >= ground - 1e-5).all() and (out["GUST10"] > ground + 1).any()
    assert (out["GUST10"] <= np.maximum(ground, speed.max(0)) + 1e-4).all()


def test_flash_rate_follows_the_graupel_flux_and_the_ice(step):
    state = host.state(SHAPE, w=20.0, qg=4e-3, qi=1e-3)
    out = step(state)
    rho = 1.0 / state.alt[:, 0, 0]
    ice = (rho[state.z < 12500.0] * 5e-3 * 250.0).sum()
    threat = 0.95 * 51.24 * 20.0 * 4e-3 + 0.05 * 0.244 * ice
    assert out["LTG_RATE"][3, 4] == pytest.approx(threat / 5.0, rel=0.02)
    assert not step(host.state(SHAPE, w=20.0, qr=4e-3))["LTG_RATE"].any()


def test_a_shallow_winter_storm_has_a_lightning_potential(step):
    low = profile(lambda z: np.where(z < 1500.0, 1.0, 0.0))
    cold = host.state(SHAPE, w=2.0, theta=profile(lambda z: 268.0 + 4e-3 * z), qg=1e-3 * low, qs=1e-3, qi=2e-4, qc=5e-4)
    assert 253.15 < cold.temperature[0] < 273.15       # graupel and droplets between 0 and -20 C below 1.5 km
    assert step(cold)["LTG_LPI"][3, 4] > 0.0


def test_nssl_hail_from_two_moments(step):
    rows = {}
    for q, n in ((2e-3, 5.0), (2e-3, 500.0)):
        rows[n] = step(host.state(SHAPE, qh=q, qnh=n, qvolh=q / 800.0))["HAIL_DIAM_2D"][3, 4]
    assert 25.0 < rows[5.0] < 80.0 and rows[500.0] < rows[5.0]


def exponential_tail(mass, density, *, number=None, intercept=None):
    """kernels/hail.cu's size of 5e-4 stones per cubic metre, in mm."""
    if number is None:
        number = intercept / (intercept * np.pi * density / mass) ** 0.25
    return 1000.0 * np.log(number / 5e-4) / np.cbrt(np.pi * density * number / mass)


Q = 5e-4       # the mass of either category, kg/kg
@pytest.mark.parametrize("mp, fields, expected", [
    # A number of its own, with and without the volume; hail where the scheme has it.
    (900, dict(qg=Q, ng=6000.0, volg=Q / 250.0), lambda m, r: exponential_tail(m, 250.0, number=6000.0 * r)),
    (38, dict(qg=Q, ng=6000.0, qvolg=Q / 250.0), lambda m, r: exponential_tail(m, 250.0, number=6000.0 * r)),
    (10, dict(qg=Q, ng=6000.0), lambda m, r: exponential_tail(m, 400.0, number=6000.0 * r)),
    (9, dict(qg=9 * Q, ng=1.0, qh=Q, nh=50.0), lambda m, r: exponential_tail(m, 900.0, number=50.0 * r)),
    # The mass alone: the scheme's own intercept, or Thompson's from the mass.
    (6, dict(qg=Q), lambda m, r: exponential_tail(m, 500.0, intercept=4e6)),
    (24, dict(qg=9 * Q, qh=Q), lambda m, r: exponential_tail(m, 912.0, intercept=4e4)),
    *((mp, dict(qg=Q), lambda m, r: exponential_tail(m, 500.0, intercept=10.0 ** np.clip(
        3.0 + 2.0 / 7.0 * (np.log10(m) + 8.0), 2.0, 6.0))) for mp in (8, 28, 29, 900)),
])
def test_hail_is_sized_from_the_scheme_s_own_distribution(step, mp, fields, expected):
    state = host.state(SHAPE, **fields)
    rho = 1.0 / state.alt[:, 0, 0]
    size = step(state, mp_physics=mp, morr_rimed_ice=0, wsm6_hail_opt=0)["HAIL_DIAM_2D"][3, 4]
    assert size == pytest.approx(expected(Q * rho, rho)[state.z < 12500.0].max(), rel=2e-3)


def test_a_scheme_that_states_no_stones_gives_no_hail(step):
    assert not step(host.state(SHAPE, qi=2e-3), mp_physics=50)["HAIL_DIAM_2D"].any()
    assert not step(host.state(SHAPE, qg=2e-3), mp_physics=999)["HAIL_DIAM_2D"].any()


def flash(state, rate):
    """Graupel and updraft that give about ``rate`` flashes per km2 and minute, column by column."""
    state.w[:] = 20.0
    state.qg[:] = rate * 5.0 / (0.95 * 51.24 * 20.0)


def test_a_steady_storm_that_moves_shows_no_jump_and_a_growing_one_does(step):
    speed, dt = 20.0, 6.0
    x = np.arange(SHAPE[2]) * 1000.0
    storm = lambda t, grow: np.exp(-((x - 1500.0 - speed * t) / 2500.0) ** 2) * (1 + grow * max(0.0, t - 180.0) / 60.0)
    peak = {}
    for grow in (0.0, 1.0):
        state = host.state(SHAPE, wind=(speed, 0.0), qg=0.0)
        for n in range(45):
            flash(state, storm(n * dt, grow).astype("f4")[None, None])
            if n == 30:
                state._scratch["sv_ltg_jump"][:] = 0
            out = step(state)
        peak[grow] = out["LTG_JUMP"][3, 2:7].max()
    assert peak[0.0] < 2.0 < 3.0 < peak[1.0]


def test_the_maxima_begin_after_the_chosen_minutes_and_the_present_values_at_once(step):
    kick = dict(wind=(30.0, 0.0), w=20.0, qg=4e-3, qng=4e3, u10=5.0, v10=0.0)
    maxima = [name for slot, (name, _, _) in severe.HISTORY.items() if slot in severe.RESET_SLOTS and name != "MAX_GUST10"]
    early = step(host.state(SHAPE, elapsed=599.0, **kick))
    assert early["GUST10"].all() and early["LTG_RATE"].all() and early["HAIL_DIAM_2D"].all()
    assert not any(early[name].any() for name in maxima)
    assert early["MAX_GUST10"].tobytes() == early["GUST10"].tobytes()     # not a calm: the gust of the moment
    late = step(host.state(SHAPE, elapsed=600.0, **kick))
    assert late["MAX_GUST10"].tobytes() == late["GUST10"].tobytes()
    assert late["LTG_MAX"].tobytes() == late["LTG_RATE"].tobytes()
    assert late["HAIL_DIAM_MAX"].tobytes() == late["HAIL_DIAM_2D"].tobytes()
    assert step(host.state(SHAPE, elapsed=0.0, **kick), severe_diagnostics_start_minutes=0)["MAX_GUST10"].all()
    nest = host.state(SHAPE, elapsed=3600.0, **kick)
    nest.domain_start_offset = 3300.0                  # a nest started five minutes ago
    assert not step(nest)["HAIL_DIAM_MAX"].any()


def test_the_step_works_in_memory_the_dynamics_has_done_with(step):
    """No array of its own: six levels of the vertical momentum tendency, whatever they held, and nothing above them."""
    state = uneven(np.random.default_rng(2))
    state.rw_t[:] = 7.0
    step(state)
    assert (state.rw_t[severe.WORK_PLANES:] == 7.0).all() and not (state.rw_t[:severe.WORK_PLANES] == 7.0).all((1, 2)).any()
    assert set(state._scratch) == severe.PERSISTENT_SET
    state.rw_t = state.rw_t[:severe.WORK_PLANES - 1]
    with pytest.raises(ValueError, match="needs nz >= 5"):
        step(state)


def test_only_the_first_frame_gets_a_gust_of_its_own():
    state = host.state(SHAPE, elapsed=0.0)
    assert severe.at_start(state)
    state.elapsed_seconds = 6.0
    assert not severe.at_start(state)
    state.domain_start_offset = 6.0                    # a nest that starts now
    assert severe.at_start(state)
    wind = np.full(SHAPE[1:], 5.0, "f4")
    resumed = dict(U10=wind, V10=wind, GUST10=wind, MAX_GUST10=0 * wind)
    from tilestream.harness import make_config
    cfg = make_config(40, 40)
    assert severe.fill_start(resumed, cfg) is resumed and severe.fill_start({"U10": wind}, cfg) == {"U10": wind}


def test_a_split_run_carries_the_helicity_s_reach():
    from gpuwm.core.uh_diag import UH_DIAGNOSTIC_HALO_CELLS
    from tilestream.harness import halo_radius, make_config, stage_halo_radius
    plain = make_config(40, 40)
    on = dataclasses.replace(plain, enable_severe_diagnostics=True)
    assert halo_radius(on) == halo_radius(plain) + UH_DIAGNOSTIC_HALO_CELLS
    assert stage_halo_radius(on) >= 3 + on.time_step_sound + UH_DIAGNOSTIC_HALO_CELLS


def test_a_chain_of_segments_gives_the_extremes_of_the_unbroken_run(step):
    """A following child's segments each start their clock at 0; the maxima count from the chain's start."""
    dt, every, segment, total = 6.0, 5, 10, 60       # a frame every 30 s, a segment every minute, six minutes
    x = np.arange(SHAPE[2]) * 1000.0

    def weather(state, n):
        t = n * dt
        flash(state, (np.exp(-((x - 1500.0 - 15.0 * t) / 2500.0) ** 2) * (1 + max(0.0, t - 200.0) / 40.0))
              .astype("f4")[None, None])
        state.w[:] *= np.float32(1.0 + 0.3 * np.sin(n))
        state.physics.fields["u10"][:] = np.float32(6.0 + 3.0 * np.cos(0.7 * n))

    def forecast(chained):
        state, frames = None, []
        for n in range(total):
            if state is None or (chained and n % segment == 0):
                earlier = state
                state = host.state(SHAPE, wind=(15.0, 4.0), qg=0.0, qng=4e3, u10=6.0, v10=1.0, elapsed=0.0)
                before = n * dt if chained else 0.0
                if earlier is not None:              # what the warm start carries, the extremes are the frame's
                    for slot in severe.FILTER_SLOTS:
                        state.scratch(SHAPE[1:], slot)[:] = earlier._scratch[slot]
            weather(state, n)
            out = step(state, severe_diagnostics_start_minutes=2.0, ran_before=before)
            if (n + 1) % every == 0:
                frames.append({name: plane.copy() for name, plane in out.items()})
                for slot in severe.RESET_SLOTS:
                    state._scratch[slot][:] = 0
        return frames

    whole, chain = forecast(False), forecast(True)
    for index, (one, other) in enumerate(zip(whole, chain, strict=True)):
        for name in one:
            assert one[name].tobytes() == other[name].tobytes(), (index, name)
    # The start-up minutes hold nothing, MAX_GUST10 the gust of the moment, and every later frame its maxima.
    for name in ("LTG_MAX", "HAIL_DIAM_MAX"):
        assert [bool(frame[name].any()) for frame in whole] == [n >= 4 for n in range(total // every)]
    assert [frame["MAX_GUST10"].tobytes() == frame["GUST10"].tobytes() for frame in chain[:4]] == [True] * 4
    assert any(frame["MAX_GUST10"].tobytes() != frame["GUST10"].tobytes() for frame in chain[4:])
    assert max(frame["LTG_JUMP"].max() for frame in whole) > 1.0




def test_two_following_nests_of_one_process_count_from_their_own_starts():
    """THE BREAKAGE: the time a chain had run stood in the module, so the segment that began last set it for every nest of
    the process, and the first one to end set it to 0.  Asked in turn and side by side, as whole nest, window and copy."""
    import threading
    from types import SimpleNamespace
    from gpuwm.config import piece_of
    from tilestream.harness import make_config
    fresh = dataclasses.replace(make_config(60, 40), severe_diagnostics_start_minutes=15.0)
    later = dataclasses.replace(fresh, ran_before=3600.0)
    state = SimpleNamespace(elapsed_seconds=60.0)
    expected, wrong = ((fresh, False), (later, True)), []
    together = threading.Barrier(2, timeout=30)

    def ask(cfg, counts):
        for form in (cfg, dataclasses.replace(cfg, dt=1.0), piece_of(cfg, nx=30, ny=20), copy.deepcopy(cfg)):
            together.wait()
            if severe.counting(state, form) is not counts:
                wrong.append((form.ran_before, form.nx))

    threads = [threading.Thread(target=ask, args=case) for case in expected]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not wrong
    for cfg, counts in expected * 2:
        assert severe.counting(state, cfg) is counts
    assert fresh == dataclasses.replace(later, ran_before=0.0) == later      # no setting: no comparison sees it


def test_only_the_first_segment_of_a_chain_gets_a_start_gust(monkeypatch):
    """A later segment's first file is not the start of the forecast, on the whole and on the tiled route."""
    wind = np.full(SHAPE[1:], 5.0, "f4")
    frame = dict(U10=wind, V10=wind, GUST10=0 * wind, MAX_GUST10=0 * wind)
    from tilestream.harness import make_config
    first = make_config(40, 40)
    assert severe.fill_start(frame, dataclasses.replace(first, ran_before=900.0)) is frame
    monkeypatch.setitem(__import__("sys").modules, "cupy", None)
    with pytest.raises(ImportError):                   # the start itself is made on the card
        severe.fill_start(frame, first)


def test_a_split_domain_gives_the_same_words(step):
    """Two halves with the neighbours the dynamics give them, against the whole."""
    rng = np.random.default_rng(5)
    whole = host.state(SHAPE, u10=3.0, v10=1.0, qg=0.0, qc=1e-4,
                       ust=0.5, t2=300.0, q2=0.01, hfx=200.0, qfx=1e-4)
    for name in ("u", "v", "w"):
        getattr(whole, name)[:] = rng.normal(0, 10, getattr(whole, name).shape)
    whole.qg[:] = rng.random(whole.qg.shape) * 3e-3
    for slot in severe.PERSISTENT:
        whole._scratch[slot] = rng.random(SHAPE[1:]).astype("f4") * (0 if slot in severe.RESET_SLOTS else 1)
    parts = []
    for own, cut in ((slice(0, 4), slice(0, 6)), (slice(4, 9), slice(2, 9))):
        nx = cut.stop - cut.start
        part = host.state((*SHAPE[:2], nx), u10=3.0, v10=1.0, qg=0.0, qc=1e-4,
                       ust=0.5, t2=300.0, q2=0.01, hfx=200.0, qfx=1e-4)
        part.u[:] = whole.u[..., cut.start:cut.stop + 1]
        for name in ("v", "w", "qg"):
            getattr(part, name)[:] = getattr(whole, name)[..., cut]
        for slot in severe.PERSISTENT:
            part._scratch[slot] = whole._scratch[slot][:, cut].copy()
        severe.update(part, host.config((*SHAPE[:2], nx)))
        inner = slice(own.start - cut.start, own.stop - cut.start)
        parts.append({slot: part._scratch[slot][:, inner] for slot in severe.PERSISTENT})
    step(whole)
    for slot in severe.PERSISTENT:
        joined = np.concatenate([part[slot] for part in parts], axis=1)
        assert joined.tobytes() == whole._scratch[slot].tobytes(), slot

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


def sea_level_pressure(p, height, tv):
    """The maps' reduction in binary64, from full pressure, height and virtual temperature of the mass levels."""
    p, height, tv = (np.asarray(value, "f8") for value in (p, height, tv))
    far = p[0] - p >= 1e4
    above = np.where(far.any(0), far.argmax(0), len(p) - 1)[None]
    upper, lower = (lambda value: np.take_along_axis(value, above, 0)[0]), (lambda value: np.take_along_axis(value, above - 1, 0)[0])
    aim = p[0] - 1e4
    share = np.log(aim / lower(p)) / np.log(upper(p) / lower(p))
    warm = lower(tv) + share * (upper(tv) - lower(tv))
    ground = warm * (p[0] / aim) ** (0.0065 * 287.0 / 9.81)
    sea = warm + 0.0065 * (lower(height) + share * (upper(height) - lower(height)))
    sea = np.where((ground <= 290.66) & (sea >= 290.66), 290.66, 290.66 - 0.005 * (ground - 290.66) ** 2)
    return p[0] * np.exp(2.0 * 9.81 * height[0] / (287.0 * (sea + ground)))


def columns(rng, shape=SHAPE, moist=True):
    """Hydrostatic columns from below the sea to 5.5 km, polar to tropical, over levels from thin to thick."""
    nz, ny, nx = shape
    state = host.state(shape, qv=0.0)
    ground, warm = rng.uniform(-100, 5500, (ny, nx)), rng.uniform(210, 315, (ny, nx))
    steps = rng.uniform(40, 900, (ny, nx)) * rng.uniform(0.7, 1.3, (nz, ny, nx))
    faces = np.concatenate([np.zeros((1, ny, nx)), np.cumsum(steps, 0)])
    height = ground + 0.5 * (faces[1:] + faces[:-1])
    temperature = np.maximum(warm - 6e-3 * (height - ground) + rng.normal(0, 2, (nz, ny, nx)), 185.0)
    p = np.clip(1.013e5 * np.exp(-ground / 8000), 5e4, 1.08e5) * np.exp(-9.81 * (height - height[0]) / (287 * 250.0))
    state.qv[:] = rng.random((nz, ny, nx)) * 0.03 * np.exp(-(height - ground) / 2500) - 1e-5
    state.p[:] = p
    theta = temperature * (1e5 / p) ** (2 / 7)
    state.use_theta_m = int(moist)
    state.thp[:] = theta * (1 + 1.60836237 * state.qv.astype("f8") * moist) - state.thb[:, None, None]
    state.php[:] = 9.80665 * (ground + faces) - state.phb[:, None, None]
    # What the kernel is given is what binary32 holds of all this.
    theta = (state.thp.astype("f8") + state.thb[:, None, None]) / (1 + 1.60836237 * state.qv.astype("f8") * moist)
    face = (state.php.astype("f8") + state.phb[:, None, None]) / 9.80665
    p = state.p.astype("f8")
    return state, sea_level_pressure(p, 0.5 * (face[1:] + face[:-1]),
                                     theta * (p / 1e5) ** (2 / 7) * (1 + 0.608 * np.maximum(state.qv, 0)))


@pytest.mark.parametrize("moist", [True, False])
def test_sea_level_pressure_is_the_maps_reduction(step, moist):
    """Binary32 against binary64 on 1,260 columns: polar and tropical, below the sea and on high ground, thin and thick levels."""
    rng = np.random.default_rng(21)
    worst, sea = 0.0, []
    for _ in range(20):
        state, exact = columns(rng, moist=moist)
        assert (state.p[0] - state.p[-1] > 1e4).all()
        out = step(state)
        assert np.array_equal(out["MSLP_MIN"], out["MSLP_MAX"])
        worst = max(worst, np.abs(out["MSLP_MIN"] - exact).max())
        severe.reset(state)
        sea.append(exact)
    assert np.min(sea) < 9.6e4 and np.max(sea) > 1.1e5
    assert worst < 0.03, worst                          # Pa; a word at 1000 hPa is 0.008 wide


def test_a_column_without_a_level_100_hpa_up_goes_on_from_its_two_highest(step):
    """As the maps do. No real column is so low."""
    state = host.state(SHAPE, top=600.0, qv=0.01)
    assert (state.p[0] - state.p[-1] < 1e4).all()
    face = state.phb.astype("f8") / 9.80665
    p = state.p.astype("f8")
    exact = sea_level_pressure(p, np.broadcast_to(0.5 * (face[1:] + face[:-1])[:, None, None], SHAPE),
                               state.thb.astype("f8")[:, None, None] * (p / 1e5) ** (2 / 7) * (1 + 0.608 * state.qv.astype("f8")))
    assert np.abs(step(state)["MSLP_MIN"] - exact).max() < 0.05


def test_the_pressure_extremes_hold_every_step_and_no_zero(step):
    """Each cell's lowest and highest step, exactly; a cell without a counted step holds 0 and mixes it with nothing."""
    rng = np.random.default_rng(22)
    state, _ = columns(rng)
    alone, _ = columns(np.random.default_rng(22))      # the same columns, whose extremes start again at every step
    calm = state.p.copy()
    seen = []
    for number in range(6):
        state.p[:] = calm * (1 + 0.004 * np.sin(number + 10 * rng.random(SHAPE[1:])))
        alone.p[:] = state.p
        severe.reset(alone)
        seen.append(step(alone)["MSLP_MIN"].copy())
        assert (seen[-1] > 8e4).all()
        out = step(state)
        assert np.array_equal(out["MSLP_MIN"], np.min(seen, 0)) and np.array_equal(out["MSLP_MAX"], np.max(seen, 0))
    assert (np.max(seen, 0) - np.min(seen, 0) > 300).any()
    # A history write starts both again: the next step alone fills them.
    severe.reset(state)
    assert not out["MSLP_MIN"].any() and not out["MSLP_MAX"].any()
    state.p[:] = calm
    out = step(state)
    assert (out["MSLP_MIN"] == out["MSLP_MAX"]).all() and (out["MSLP_MIN"] > 8e4).all()
    # New ground of a moved nest is 0 too, beside cells that go on.
    kept = {name: out[name].copy() for name in ("MSLP_MIN", "MSLP_MAX")}
    for name in kept:
        out[name][:, 5:] = 0.0
    state.p[:] = calm * 1.001
    out = step(state)
    assert np.array_equal(out["MSLP_MIN"][:, :5], kept["MSLP_MIN"][:, :5]) and (out["MSLP_MAX"][:, :5] > kept["MSLP_MAX"][:, :5]).all()
    assert (out["MSLP_MIN"][:, 5:] == out["MSLP_MAX"][:, 5:]).all() and (out["MSLP_MIN"][:, 5:] > 8e4).all()


def test_the_pressure_extremes_wait_for_the_start_and_ignore_what_is_no_number(step):
    state, _ = columns(np.random.default_rng(23))
    state.elapsed_seconds = 60.0
    out = step(state, steps=3, severe_diagnostics_start_minutes=10.0)
    assert not out["MSLP_MIN"].any() and not out["MSLP_MAX"].any()
    state.elapsed_seconds = 600.0
    state.p[0, 2, 3] = np.nan
    out = step(state, severe_diagnostics_start_minutes=10.0)
    empty = np.zeros(SHAPE[1:], bool)
    empty[2, 3] = True
    for name in ("MSLP_MIN", "MSLP_MAX"):
        assert np.array_equal(out[name] == 0, empty) and np.isfinite(out[name]).all()


def test_a_nest_s_feedback_is_folded_only_where_a_step_has_counted(kernel, monkeypatch):
    """THE BREAKAGE THIS PREVENTS: a parent's file is written behind the feedback, and the pressure made from it lay outside
    the file's own extremes."""
    host.use(monkeypatch, kernel)
    state, _ = columns(np.random.default_rng(24))
    severe.after_feedback(state)                        # before the set has planes
    assert not state._scratch
    severe.update(state, host.config(SHAPE))
    low, high = (state._scratch[slot] for slot in severe.PRESSURE_SLOTS)
    before = low.copy(), high.copy()
    severe.after_feedback(state)                        # a state nobody has written into
    assert np.array_equal(low, before[0]) and np.array_equal(high, before[1])
    low[:, :2] = high[:, :2] = 0.0
    state.p[:, :, :6] *= np.float32(0.998)
    severe.after_feedback(state)
    assert not low[:, :2].any() and not high[:, :2].any()
    assert (low[:, 2:6] < before[0][:, 2:6]).all() and np.array_equal(high[:, 2:], before[1][:, 2:])
    assert np.array_equal(low[:, 6:], before[0][:, 6:])


def through_the_mass(state, mass):
    """What the force of a nest leaves of its parent's words (nest_round_trip.couple_round_trip): each times the mass, and back."""
    for name in ("thp", "qv", "php"):
        words = getattr(state, name)
        words *= mass
        words *= np.float32(1) / mass


@pytest.mark.parametrize("moist", [True, False])
@pytest.mark.parametrize("exact, start", [(False, False), (True, False), (True, True)])
def test_a_parent_s_file_lies_between_its_extremes_behind_a_feedback(kernel, monkeypatch, exact, start, moist):
    """The coupler's own road for a parent held whole and one in tiles, which fold the same words, and the pressure a map makes
    from the file each writes then. THE BREAKAGE THIS PREVENTS: strict numerics keeps the pressure of the parent's step and
    writes the T of that step's end (WRF's th_phy_m_t0) beside vapour and heights from behind the feedback. The fold took the
    temperature from behind the feedback as well, a mixture no file holds, and the file's pressure lay up to 8 Pa outside.
    ``start``: a nest that begins while its parent runs."""
    import sys
    from types import SimpleNamespace
    from gpuwm.core import diagnostics, nest_round_trip
    from gpuwm.core.nest import NestCoupler
    from gpuwm.core.state import adopt_wrf_theta_carrier
    from gpuwm.io import wrfout
    from test_nest_bounded_operands import _host_facade, _numpy_device
    from test_nest_coupler import _nodes
    host.use(monkeypatch, kernel)
    _numpy_device(monkeypatch)
    sys.modules["cupy"].empty_like = np.empty_like
    monkeypatch.setattr("gpuwm.wrf_exact.ENABLED", exact)
    monkeypatch.setattr(wrfout, "_WRF_EXACT", exact)
    shape = (60, 16, 16)

    def dry(state):
        theta = state.thp + state.thb[:, None, None]
        return theta / (1 + np.float32(1.60836237) * state.qv) if moist else theta

    def diagnose(state, option, *, window=None):       # any column-local pressure of the fed-back fields will do
        made = (state.p0 if hasattr(state, "p0") else state.mup[None] * state.c1h[:, None, None]) * (1 - state.thp / 5e4)
        j, i, nj, ni = window
        state.p[:, j:j+nj, i:i+ni] = made[:, j:j+nj, i:i+ni]

    monkeypatch.setattr(diagnostics, "update_diagnostics", diagnose)
    seen = []
    for tiles in (False, True):
        parent, child = _nodes()
        state, _ = columns(np.random.default_rng(27), shape, moist)
        state.mup = state.p[0].copy()                  # the pressure as a product, so that a window can make it from its own rows
        state.c1h = np.exp(-np.arange(60) / 20.0).astype("f4")
        state.p[:] = state.mup[None] * state.c1h[:, None, None]
        for name in ("al", "dphb_resid", "alb", "pb", "rdnw", "c2h", "c3h", "c4h", "c3f", "c4f", "dc3f", "dc4f", "mub2d", "p_top"):
            setattr(state, name, np.zeros(1, "f4"))
        state.al = np.zeros(shape, "f4")
        state.total_theta = lambda state=state: dry(state)
        adopt_wrf_theta_carrier(state)                 # strict numerics holds theta above 300 K
        cfg = host.config(shape, spec_zone=1, hypsometric_opt=2, mean_diag=False)
        severe.update(state, cfg)
        before = {slot: state._scratch[slot].copy() for slot in severe.PRESSURE_SLOTS}
        coupler = NestCoupler(child, feedback=1, smooth_option=0)
        parent.cfg.run, parent.state, parent.children = cfg, state, [child]
        nest_round_trip.th_phy_m_t0_after_step(parent)
        held = getattr(state, "_wrf_th_phy_m_t0", None)
        assert (held is not None) is exact
        if exact:
            state.scratch(shape[1:], "wrf_exact_muts")  # it has stepped
            through_the_mass(state, state.mup[None])
        j0, j1, i0, i1 = coupler._feedback_ground(child)
        ground = np.zeros(shape[1:], bool)
        ground[j0:j1+1, i0:i1+1] = True
        state.thp[:, ground] += np.float32(1.0)
        state.qv[:, ground] = np.maximum(state.qv[:, ground] - np.float32(1e-3), 0)
        state.php[:, ground] += np.float32(5.0)
        if tiles:
            facade = _host_facade(state)
            owner = facade._streamed_domain
            owner.steps = 7
            owner.store.update({"scratch/" + slot: state._scratch[slot] for slot in severe.PRESSURE_SLOTS})
            if exact:                                  # the tiles' own copy (streaming.refl_handoff_hook)
                owner.store["scratch/wrf_history_t"] = held.copy()
            parent.state = facade
        coupler._prepared_feedback = {}
        coupler.feedback_finalize(child, start=start)
        seen.append({slot: state._scratch[slot].copy() for slot in severe.PRESSURE_SLOTS})
        # The file: T, P + PB, QVAPOR and PH + PHB, as its writers take them.
        if tiles:
            t, p = owner.store.get("scratch/wrf_history_t"), owner.store["state/p"]
        else:
            t, p = wrfout._wrf_start_history_t(state), state.p
        theta = (dry(state) if t is None else t + np.float32(300)).astype("f8")
        face = (state.php.astype("f8") + state.phb[:, None, None]) / 9.80665
        p = p.astype("f8")
        slp = sea_level_pressure(p, 0.5 * (face[1:] + face[:-1]),
                                 theta * (p / 1e5) ** (2 / 7) * (1 + 0.608 * np.maximum(state.qv, 0)))
        low, high = (seen[-1][slot] for slot in severe.PRESSURE_SLOTS)
        old_low, old_high = (before[slot] for slot in severe.PRESSURE_SLOTS)
        outside = np.maximum(low - slp, slp - high)
        assert outside.max() < 0.03, (tiles, outside.max(), (outside[ground] > 0.03).sum(), ground.sum())
        # Each extreme is the step's or the file's own, and no third value.
        assert np.abs(low - np.minimum(old_low, slp)).max() < 0.03 and np.abs(high - np.maximum(old_high, slp)).max() < 0.03
        moved = (low < old_low - 0.03) | (high > old_high + 0.03)
        assert moved[ground].mean() > 0.9 and not moved[~ground].any() and ground.sum() < ground.size
    for slot in severe.PRESSURE_SLOTS:
        assert np.array_equal(seen[0][slot], seen[1][slot]), slot


def test_the_step_without_the_pressure_launch_is_the_step_before(step, kernel, monkeypatch):
    """The two planes have a launch of their own, and it comes only with a step that counts."""
    calls = []
    host.use(monkeypatch, {name: (lambda *a, run=run, name=name: (calls.append(name), run(*a))) for name, run in kernel.items()})
    state, _ = columns(np.random.default_rng(25))
    state.elapsed_seconds = 0.0
    severe.update(state, host.config(SHAPE))
    assert calls == ["severe_helicity_columns", "severe_diagnostics_step"]
    calls.clear()
    state.elapsed_seconds = 3600.0
    severe.update(state, host.config(SHAPE))
    assert calls == ["severe_helicity_columns", "severe_diagnostics_step", "severe_sea_level_pressure"]
    calls.clear()
    severe.update(state, host.config(SHAPE, enable_severe_diagnostics=False))
    assert not calls

"""The severe weather kernel on the card against the same text compiled as C++."""
import numpy as np
import pytest

from gpuwm.core import severe_diagnostics as severe
import _severe_host as host

cp = pytest.importorskip("cupy")
try:
    cp.cuda.Device().compute_capability
except Exception:  # noqa: BLE001 - no usable card
    pytest.skip("needs a CUDA card", allow_module_level=True)
pytestmark = [pytest.mark.gpu, pytest.mark.skipif(host.compiler() is None, reason="needs a C++ compiler")]


@pytest.mark.parametrize("pbl, mp", [(1, 18), (5, 18), (1, 900), (1, 28)])   # NSSL hail, TEMPO and Thompson graupel
def test_card_and_cpp_agree(tmp_path, monkeypatch, pbl, mp):
    shape = (50, 40, 70)
    rng = np.random.default_rng(7)

    def scene():
        state = host.state(shape, u10=0.0, v10=0.0, ust=0.0, t2=299.0, q2=0.01, hfx=0.0, qfx=1e-4, qke=2.0,
                           **{q: 0.0 for q in ("qv", "qc", "qr", "qi", "qs", "qg", "qh", "qnh", "qvolh")})
        for name, scale in (("u", 15), ("v", 15), ("w", 8)):
            getattr(state, name)[:] = rng.normal(0, scale, getattr(state, name).shape)
        for name in ("qv", "qc", "qr", "qi", "qs", "qg", "qh"):
            getattr(state, name)[:] = rng.random(shape) ** 3 * 5e-3
        state.qnh[:] = rng.random(shape) * 200
        state.qvolh[:] = state.qh / 700.0
        if mp != 18:
            state.qh = state.qnh = state.qvolh = None
        if mp == 900:
            state.ng, state.volg = (rng.random(shape) * 9000).astype("f4"), state.qg / 350.0
        for name in ("u10", "v10"):
            state.physics.fields[name][:] = rng.normal(0, 5, shape[1:])
        state.physics.fields["ust"][:] = rng.random(shape[1:])
        state.physics.fields["hfx"][:] = rng.normal(100, 150, shape[1:])
        for slot in severe.PERSISTENT:
            state._scratch[slot] = (rng.random(shape[1:]) * (slot in severe.FILTER_SLOTS)).astype("f4")
        return state

    plain = scene()
    card = host.state(shape)
    for name, value in vars(plain).items():
        if isinstance(value, np.ndarray) and name not in ("z", "temperature"):
            setattr(card, name, cp.asarray(value))
    card.physics.fields.update({name: cp.asarray(value) for name, value in plain.physics.fields.items()})
    card._scratch.update({slot: cp.asarray(value) for slot, value in plain._scratch.items()})
    severe.update(card, host.config(shape, bl_pbl_physics=pbl, mp_physics=mp))
    host.use(monkeypatch, host.build(tmp_path))
    severe.update(plain, host.config(shape, bl_pbl_physics=pbl, mp_physics=mp))
    for slot in severe.PERSISTENT:
        a, b = cp.asnumpy(card._scratch[slot]).astype("f8"), plain._scratch[slot].astype("f8")
        off = np.abs(a - b).max() / max(np.abs(b).max(), 1e-30)
        print(slot, "largest", b.max(), "off by", off)
        assert off < (5e-7 if slot in severe.PRESSURE_SLOTS else 2e-5), slot     # a twentieth of a pascal


def test_helicity_is_up_heli_max_on_the_card(monkeypatch):
    """One step's UH25 and UH03_NOW against UP_HELI_MAX and UP_HELI_MAX03 folded from the same state, word for word."""
    from test_severe_kernel import SHAPE, uneven
    from gpuwm.core import uh_diag, uh_layers
    plain = uneven(np.random.default_rng(4))
    state = host.state(SHAPE)
    for name, value in vars(plain).items():
        if isinstance(value, np.ndarray) and name not in ("z", "temperature"):
            setattr(state, name, cp.asarray(value))
    planes = {}
    state.existing_scratch = planes.get
    state.scratch = lambda dims, slot: planes.setdefault(slot, cp.zeros(dims, "f4"))
    cfg = host.config(SHAPE, uh_layers=1, gsd_diagnostics=0, nwp_diagnostics=1)
    severe.update(state, cfg)
    for slot in uh_layers.scratch_shapes(cfg):
        state.scratch(SHAPE[1:], slot)
    uh_layers.update(state, cfg)
    most = cp.zeros(SHAPE[1:], "f4")
    rdx = np.float32(1.0) / np.float32(cfg.dx)
    uh_diag.device_uh_step(state.u, state.v, state.w, state.php, state.phb, state.msfu, state.msfv, state.ht, state.dn,
                           state.dnw, state.fnm, state.fnp, state.cf1, state.cf2, state.cf3, rdx, rdx,
                           cp.zeros(SHAPE[1:], "f4"), cp.zeros(SHAPE[1:], "f4"), most, f=state.f)
    for mine, wrf in (("sv_uh25", most), ("sv_uh03", planes["up_heli_max03"])):
        assert int((wrf > 0).sum()) > 5
        assert bool((cp.maximum(planes[mine], 0.0) == wrf).all()), mine


def test_the_first_frame_has_the_maps_gust(monkeypatch):
    from gpuwm.ensemble import gust
    nz, ny, nx = shape = (30, 12, 20)
    rng = np.random.default_rng(6)
    column = lambda values: np.broadcast_to(np.asarray(values, "f4")[:, None, None], (len(values), ny, nx)).copy()
    faces = np.linspace(0.0, 6000.0, nz + 1)
    frame = dict(U=np.broadcast_to(column(np.linspace(9, 30, nz))[..., :1], (nz, ny, nx + 1)).copy(),
                 V=np.zeros((nz, ny + 1, nx), "f4"), T=column(1e-3 * faces[1:]), QVAPOR=column(np.full(nz, 5e-3)),
                 PH=np.zeros((nz + 1, ny, nx), "f4"), PHB=column(9.81 * faces), HGT=np.zeros((ny, nx), "f4"),
                 QKE=np.zeros(shape, "f4"))
    for name, value in dict(PSFC=1e5, U10=7.0, V10=1.0, T2=301.0, Q2=6e-3, UST=0.6, HFX=200.0, QFX=1e-4,
                            GUST10=0.0, MAX_GUST10=0.0, UH25=0.0).items():
        frame[name] = np.full((ny, nx), value, "f4")
    frame["UST"] *= rng.random((ny, nx)).astype("f4") + 0.5
    made = severe.fill_start(frame, None)
    work = {spec.name: cp.empty(spec.shape, dtype=spec.dtype) for spec in gust.memory_plan((ny, nx)).arrays}
    # The map still uses the column. The first severe frame supplies the effective ground instead.
    rows = {**{name: None for name in gust.OPTIONAL}, **frame, "QKE": None}
    local = cp.asnumpy(gust.diagnose(rows, workspace=work, array_module=cp))
    # Wind is uniform, so drag reduces to RMS friction velocity. All thermodynamic rows are constant.
    stress = np.pad(frame["UST"].astype(float)**2, 2, constant_values=np.nan)
    us = np.sqrt(np.nanmean(np.lib.stride_tricks.sliding_window_view(stress, (5, 5)), axis=(-2, -1)))
    q = float(frame["Q2"][0, 0])
    vf = (1 + 461.6/287*q)/(1 + q)
    rho = 1e5 / (287*301*vf)
    heat = (200*vf/1004.5 + (461.6/287-1)*301*float(frame["QFX"][0, 0]))/rho
    ground = us, np.full_like(us, 301*vf), np.full_like(us, heat)
    whole = cp.asnumpy(gust.diagnose(rows, workspace=work, array_module=cp, ground=ground))
    assert not np.array_equal(whole, local)
    assert np.array_equal(made["GUST10"], whole) and np.array_equal(made["MAX_GUST10"], whole)
    assert (whole > 1.2 * np.hypot(7.0, 1.0)).all() and not frame["GUST10"].any() and made["UH25"] is frame["UH25"]
    monkeypatch.setattr(severe, "START_COLUMNS", 5 * nx)      # in bands, from the card's own arrays
    card = severe.fill_start({name: cp.asarray(value) for name, value in frame.items()}, None)
    assert isinstance(card["GUST10"], cp.ndarray) and np.array_equal(cp.asnumpy(card["GUST10"]), whole)
    # Two positive values across the domain, one in each band. The energy choice must stay global.
    frame["QKE"][:,:5], frame["QKE"][:,5:] = 6, 10
    by_band = severe.fill_start(frame, None)
    monkeypatch.setattr(severe, "START_COLUMNS", ny * nx)
    assert np.array_equal(by_band["GUST10"], severe.fill_start(frame, None)["GUST10"])
    lacking = severe.fill_start({name: value for name, value in frame.items() if name != "PSFC"}, None)
    assert np.allclose(lacking["GUST10"], np.hypot(7.0, 1.0))

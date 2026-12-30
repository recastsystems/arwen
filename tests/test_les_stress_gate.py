"""The LES fast operator must stay outside proof modes and other suites."""
from dataclasses import replace
from types import SimpleNamespace


from gpuwm.config import RunConfig
from gpuwm.core import les_mixing, preflight, regional_speed


def test_les_selected_only_in_qualified_fast_mode(monkeypatch):
    cfg = RunConfig(nx=450, ny=450, nz=49, dt=0.4, dx=100., dy=100., grid_id=3, ztop=20000., run_seconds=60.,
                    specified=True, moist=True, use_theta_m=1, diff_opt=2, km_opt=3,
                    mix_isotropic=1, bl_pbl_physics=0, sf_sfclay_physics=5,
                    sf_surface_physics=3, mp_physics=18, ra_physics=4,
                    ra_rrtmg_variant="rte-rrtmgp", h_sca_adv_order=5, h_mom_adv_order=5)
    monkeypatch.setenv("GPUWM_LES_SCALAR_STRESS", "1")
    for key, answer in (("_mode_now", "fast"), ("_adjoint_attached", False),
                        ("wrf_exact_requested", False), ("fast_defaults_active", True)):
        monkeypatch.setattr(regional_speed, key, lambda answer=answer: answer)
    card = SimpleNamespace(backend="cuda", compile_platform=("120", "13.4.92"))
    monkeypatch.setattr(preflight, "live_device_local_memory_profile", lambda: card)
    assert les_mixing.supported(cfg)
    assert les_mixing.supported(replace(cfg, km_opt=2))
    for change in (dict(km_opt=4), dict(mp_physics=8), dict(specified=False),
                   dict(tke_budget=1), dict(diff_opt=1), dict(nested=True),
                   dict(v_sca_adv_order=5), dict(bl_pbl_physics=5)):
        assert not les_mixing.supported(replace(cfg, **change))
    for key, value in (("_mode_now", "strict"), ("wrf_exact_requested", True),
                       ("fast_defaults_active", False), ("_adjoint_attached", True)):
        with monkeypatch.context() as m:
            m.setattr(regional_speed, key, lambda: value)
            assert not les_mixing.supported(cfg)
    card.compile_platform = ("120", "different")
    assert not les_mixing.supported(cfg)


def test_les_wind_uses_disjoint_held_rows(monkeypatch):
    from gpuwm.core import les_momentum

    def state():
        slots = {}
        return SimpleNamespace(scratch=lambda shape, name: slots.setdefault(name, object()))

    st = state()
    cfg = object()
    km = SimpleNamespace(shape=(49, 126, 132))
    kmv = st.scratch(km.shape, "smag_kmv")
    names = ("smag_ru", "smag_rv", "smag_rw", "smag_rth", "smag_rqv", "smag_rqc")

    def claim():
        return les_momentum.borrow_deformation(st, cfg, specs, km)

    specs = [(km, None, coeff, None, None, slot, stag)
             for slot, coeff, stag in zip(names, (km, km, kmv, None, None, None),
                                           ("x", "y", "z", "", "", ""))]
    monkeypatch.setattr(les_mixing, "_eligible", lambda cfg: True)
    monkeypatch.delenv("GPUWM_LES_MOMENTUM", raising=False)
    assert claim() is None
    monkeypatch.setenv("GPUWM_LES_MOMENTUM", "1")
    from gpuwm.core import les_fast
    assert not les_fast.selected("MOMENTUM", cfg)
    # Exercise the loan itself on a small fixture after the real gate refused it.
    monkeypatch.setattr(les_fast, "_qualified", lambda _: {"MOMENTUM"})
    monkeypatch.setenv("GPUWM_LES_SCALAR_STRESS", "0")
    assert claim() == tuple(st.scratch(km.shape, name) for name in names[3:])
    assert not set(claim()).intersection(st.scratch(km.shape, name) for name in names[:3])
    # The domains of a nested run share an arena: the loan stands while its rows are blocks of their own.
    seen = []
    st._scratch_arena = object()
    monkeypatch.setattr(les_momentum, "_apart", lambda blocks: seen.append(list(blocks)) or True)
    assert claim() == tuple(st.scratch(km.shape, name) for name in names[3:])
    assert seen[0] == [st.scratch(km.shape, name) for name in names[3:]] + [km, kmv] + [
        st.scratch(km.shape, name) for name in names[:3]]
    monkeypatch.setattr(les_momentum, "_apart", lambda blocks: False)
    assert claim() is None
    st._scratch_arena = None
    with monkeypatch.context() as scoped:
        scoped.setattr(les_mixing, "_eligible", lambda cfg: False)
        assert claim() is None
    wrow = specs[2]
    specs[2] = (*wrow[:2], km, *wrow[3:])
    assert claim() is None
    specs[2] = wrow
    specs.pop()
    assert claim() is None


def test_blocks_of_a_loan_are_apart():
    from gpuwm.core.les_momentum import _apart

    def block(start, size):
        return SimpleNamespace(data=SimpleNamespace(ptr=start), nbytes=size)

    assert _apart([block(100, 50), block(0, 100), block(150, 1)])
    assert not _apart([block(0, 100), block(99, 10)])
    assert not _apart([block(0, 100), block(0, 40)])

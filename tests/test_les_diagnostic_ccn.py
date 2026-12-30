"""Diagnostic-CCN storm children use the same 16-row LES transport ABI."""
from dataclasses import replace
from types import SimpleNamespace

import pytest
from gpuwm import numerics
from gpuwm.core import arwen_plus as ap, les_fast, les_mixing, moist
from gpuwm.core import nssl2_contract, preflight, scalar_pack
from test_downscale_arwen_plus import les_config


def _storm(**delta):
    return replace(les_config(km_opt=2, nssl_ccn_on=0, nx=405, ny=405, nz=64,
                              dx=111.11111450195312, dy=111.11111450195312,
                              dt=5/9, radt=1., diff_6th_factor=.12, nwp_diagnostics=1,
                              uh_layers=1, enable_severe_diagnostics=True), **delta, whole_nest=None)


@pytest.fixture
def automatic(monkeypatch):
    for name in ("FAST", "MOMENTUM", "SCALAR_TILE", "SCALAR_STRESS", "ROUTES", "THERMAL"):
        monkeypatch.delenv("GPUWM_LES_" + name, raising=False)
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setenv("GPUWM_WRF_EXACT", "0")
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setattr(numerics, "_mode", None)            # an earlier test may have fixed this process strict
    device = SimpleNamespace(backend="cuda", compile_platform=("120", "13.4.92"))
    monkeypatch.setattr(preflight, "live_device_local_memory_profile", lambda: device)


def test_diagnostic_ccn_rows():
    cfg = _storm()
    mode = nssl2_contract.resolve_nssl2_mode_for_config(cfg)
    assert not mode.predicted_ccn and len(mode.transported_fields) == 15
    names = moist.SPECIES + moist.NSSL_SPECIES
    state = SimpleNamespace(**dict.fromkeys(names, True))
    rows = scalar_pack._find_species(state, cfg)
    assert len(rows) == 16 and tuple(r[0] for r in rows) == names
    assert "qnn" in names
    assert rows == scalar_pack._find_species(state, replace(cfg, nssl_ccn_on=-1))


@pytest.mark.parametrize("nx,ny,dx,dy", [(144, 460, 80., 400.), (460, 144, 400., 80.),
                                         (216, 216, 1000/3, 1000/3), (405, 405, 1000/9, 1000/9),
                                         (324, 324, 1000/27, 1000/27), (144, 460, 10., 12.35)])
@pytest.mark.parametrize("ccn", [0, -1])
def test_storm_levels_and_intervals(automatic, nx, ny, dx, dy, ccn):
    for z in (*range(49, 130), 160, 256, 300, 320):
        c = _storm(nx=nx, ny=ny, nz=z, dx=dx, dy=dy, nssl_ccn_on=ccn, dt=.05 if z % 2 else 5/3,
                   enable_severe_diagnostics=bool(z % 2), radt=0. if z % 2 else 17.,
                   uh_layers=int(z % 2), nwp_diagnostics=int(z % 2))
        assert not ap.les_child(c)
        with ap.offline_child_scope():
            assert ap.les_child(c) and les_mixing._eligible(c)
            assert all(les_fast.selected(k, c) for k in ("SCALAR_STRESS", "SCALAR_TILE", "MOMENTUM", "ROUTES", "DIFF6_PACK"))
            assert not les_fast.selected("THERMAL", c)


def test_storm_limit_is_deeper_than_the_separate_column_array(automatic):
    """The mapped launches hold no column array, so they go past the first tier of the separate W solve."""
    from gpuwm.core import acoustic

    assert acoustic.UNSPECIALIZED_WPHI_LEVEL_TIER - 1 == 128
    with ap.offline_child_scope():
        for n in (128, 129, 160, 192, 320, 321):
            cfg = _storm(nz=n)
            assert ap.les_child(cfg) == les_fast.selected("DIFF6_PACK", cfg) == (n <= 320)
            assert acoustic._fusion_enabled(n) == (n <= 128)
        assert acoustic.wphi_level_tier(129) == 193


def test_diagnostic_ccn_scope(automatic, monkeypatch):
    c = _storm()
    with ap.offline_child_scope():
        for delta in (dict(nx=47), dict(ny=les_fast.MOST_SIDE + 1), dict(nz=48), dict(nz=321), dict(dx=9.),
                      dict(dy=401.), dict(use_adaptive_time_step=True), dict(diff_opt=1),
                      dict(km_opt=4), dict(nssl_3moment=2), dict(nssl_hail_on=0),
                      dict(nssl_ccn_on=1), dict(tke_budget=1), dict(h_sca_adv_order=3)):
            assert not ap.les_child(replace(c, **delta, whole_nest=None))
        for k, v in (("GPUWM_LES_FAST", "0"), ("GPUWM_FAST_DEFAULTS", "0"),
                     ("GPUWM_WRF_EXACT", "1"), ("GPUWM_NUMERICS", "strict")):
            with monkeypatch.context() as m:
                m.setenv(k, v)
                assert not ap.les_child(c)


def test_storm_thompson_inventory(automatic):
    names = moist.SPECIES + moist.ICE_MASS_SPECIES + moist.THOMPSON_NUMBER_SPECIES
    state = SimpleNamespace(**dict.fromkeys(names, True))
    with ap.offline_child_scope():
        for nz in (*range(49, 130), 160, 256, 300, 320):
            cfg = _storm(mp_physics=8, nssl_ccn_on=-1, nz=nz)
            rows = scalar_pack._find_species(state, cfg)
            assert len(rows) == 8 and tuple(r[0] for r in rows) == names
            assert ap.les_child(cfg) and les_mixing._eligible(cfg)
            assert not ap.les_child(replace(cfg, km_opt=3))
            assert not ap.les_child(replace(cfg, mp_physics=28))

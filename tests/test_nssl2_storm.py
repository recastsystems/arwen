"""Host checks for the MP18 storm launch contract."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from gpuwm.config import RunConfig
from gpuwm.core.nssl2_contract import DEFAULT_MODE
from gpuwm.core import nssl2_storm as storm


def _cfg():
    return RunConfig(nx=699, ny=630, nz=49, dx=300., dy=300., ztop=18000.,
                     dt=1.2, run_seconds=60., specified=True, moist=True,
                     terrain_opt=1, mp_physics=18, use_theta_m=1,
                     nwp_diagnostics=1, bl_pbl_physics=11, sf_surface_physics=2,
                     h_mom_adv_order=5, h_sca_adv_order=5,
                     v_mom_adv_order=3, v_sca_adv_order=3)


@pytest.fixture
def ready(monkeypatch):
    from gpuwm import numerics, wrf_exact, fp32
    from gpuwm.core import ad_seams, launch_observer, preflight, regional_speed
    if wrf_exact.ENABLED:
        pytest.skip("Exact mode keeps the ordinary NSSL hooks")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.delenv("GPUWM_STORM_NSSL", raising=False)
    monkeypatch.delenv("GPUWM_BINARY32", raising=False)
    monkeypatch.setattr(numerics, "_mode", "fast")
    monkeypatch.setattr(fp32, "_HELD", [])
    monkeypatch.setattr(ad_seams, "HANDLER", None)
    monkeypatch.setattr(launch_observer, "OBSERVER", None)
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: False)
    device = SimpleNamespace(backend="cuda", compile_platform=("120", "13.4.92"))
    monkeypatch.setattr(preflight, "live_device_local_memory_profile", lambda: device)
    return device


def test_storm_dispatch_is_resident_fast_only(monkeypatch, ready):
    from gpuwm.core import regional_speed, launch_observer
    from gpuwm import numerics
    cfg, state = _cfg(), SimpleNamespace()
    assert storm.eligible(state, cfg, DEFAULT_MODE)
    for kw in (dict(nz=50), dict(use_theta_m=0), dict(mp_physics=28),
               dict(nwp_diagnostics=0), dict(bl_pbl_physics=5), dict(nssl_cccn=1.e8),
               dict(cu_physics=1), dict(nested=True), dict(sf_surface_physics=3)):
        assert not storm.eligible(state, replace(cfg, **kw), DEFAULT_MODE)
    assert not storm.eligible(state, cfg, replace(DEFAULT_MODE, predicted_ccn=False))
    assert not storm.eligible(SimpleNamespace(_tile_buffer=True), cfg, DEFAULT_MODE)
    for switch in ("GPUWM_FAST_DEFAULTS", "GPUWM_STORM_NSSL", "GPUWM_BINARY32"):
        with monkeypatch.context() as mp:
            mp.setenv(switch, "0")
            assert not storm.eligible(state, cfg, DEFAULT_MODE)
    with monkeypatch.context() as mp:
        mp.setattr(numerics, "_mode", "strict")
        assert not storm.eligible(state, cfg, DEFAULT_MODE)
    with monkeypatch.context() as mp:
        mp.setattr(regional_speed, "wrf_exact_requested", lambda: True)
        assert not storm.eligible(state, cfg, DEFAULT_MODE)
    with monkeypatch.context() as mp:
        mp.setattr(launch_observer, "OBSERVER", object())
        assert not storm.eligible(state, cfg, DEFAULT_MODE)
    ready.compile_platform = ("120", "other")
    assert not storm.eligible(state, cfg, DEFAULT_MODE)


@pytest.mark.parametrize("in_windows", [True, False])
def test_a_whole_nest_follows_its_windows_where_the_words_differ(monkeypatch, ready, in_windows):
    """On RTX 40 the storm radar differs from the ordinary one by rounding, so whole and windows must take the same."""
    from tilestream import physics_inventory
    monkeypatch.setattr(physics_inventory, "_mynn_severe", lambda cfg: in_windows)
    cfg = replace(_cfg(), bl_pbl_physics=5, sf_surface_physics=3, nssl_ccn_on=0)
    mode = replace(DEFAULT_MODE, predicted_ccn=False)
    whole, window = SimpleNamespace(), SimpleNamespace(_tile_buffer=True)
    assert storm.eligible(whole, cfg, mode) and storm.eligible(window, cfg, mode) == in_windows
    ready.compile_platform = ("89", "13.4.92")
    assert storm.eligible(whole, cfg, mode) == storm.eligible(window, cfg, mode) == in_windows


def test_storm_radar_precedes_both_exports(ready):
    source = storm.source()
    assert source.count("void nssl2_nucond_storm(") == 1
    assert "double" not in source
    assert "temperature_k" not in source
    assert source.count("refl_10cm[idx] =") == 2
    assert source.count("out_qvolh[idx] =") == 2
    intercept = source.index("if (qng[idx] < minimum)")
    clear = source.index("refl_10cm[idx] =")
    active = source.rindex("refl_10cm[idx] =")
    assert intercept < clear < source.index("out_qvolh[idx] =")
    assert source.index("full_theta[idx] = theta;") < active < source.rindex("out_qvolh[idx] =")


def test_storm_receipt_requires_launch_and_same_destination(monkeypatch):
    from gpuwm.core import nssl2_fast
    calls = []
    target = object()
    row = storm.RadarScatter(SimpleNamespace(field=str), (), (), target)
    assert not storm.published(row, target)
    assert not storm.published(SimpleNamespace(done=True, reflectivity=target), target)
    monkeypatch.setattr(nssl2_fast, "kernel", lambda *args: lambda g, b, params: calls.append(params))
    row.launch((1,), (32,), ())
    assert calls[0][0] is target
    assert storm.published(row, target)
    assert not storm.published(row, object())


@pytest.mark.parametrize("depth,pbl", [(49, 5), (53, 5), (64, 0), (65, 0), (80, 0),
                                       (81, 5), (97, 0), (128, 5)])
def test_radar_with_diagnosed_ccn(ready, monkeypatch, depth, pbl):
    from gpuwm.core.nssl2_contract import resolve_nssl2_mode_for_config

    cfg = replace(_cfg(), nssl_ccn_on=0, nz=depth, bl_pbl_physics=pbl,
                  sf_surface_physics=3, sf_sfclay_physics=5)
    mode = resolve_nssl2_mode_for_config(cfg)
    state = SimpleNamespace()
    assert storm.eligible(state, cfg, mode)
    for switch in ("GPUWM_NSSL2_DIAGNOSTIC_CCN", "GPUWM_STORM_NSSL",
                   "GPUWM_BINARY32", "GPUWM_FAST_DEFAULTS"):
        with monkeypatch.context() as mp:
            mp.setenv(switch, "0")
            assert not storm.eligible(state, cfg, mode)
    for kw in (dict(nz=48), dict(nz=129), dict(nssl_cccn=1.e8),
               dict(nwp_diagnostics=0), dict(gsd_diagnostics=1), dict(cu_physics=1)):
        assert not storm.eligible(state, replace(cfg, **kw), mode)
    for kw in (dict(hail=False), dict(density_moments=1), dict(sixth_moments=1)):
        assert not storm.eligible(state, cfg, replace(mode, **kw))
    assert not storm.eligible(SimpleNamespace(_tile_buffer=True), cfg, mode)


def test_diagnosed_radar_keeps_both_private_ccn_exits(ready, monkeypatch):
    from gpuwm.core import nssl2_fast
    normal = nssl2_fast._source("nssl2_storm")
    diagnostic = nssl2_fast._source("nssl2_storm", diagnostic=True)
    store = "    out_qnn[idx] = qnn[idx] / rho;\n"
    assert normal.count(store) == 2
    assert normal.replace(store, "") == diagnostic
    assert diagnostic.count("refl_10cm[idx] =") == 2
    calls = []
    monkeypatch.setattr(nssl2_fast, "kernel", lambda unit, name: lambda *a: calls.append(unit))
    for predicted in (1, 0, 1):
        row = storm.RadarScatter(SimpleNamespace(field=str), (), (), object())
        row.launch((1,), (32,), (predicted,))
    assert calls == ["nssl2_storm", "nssl2_storm_diagnostic_ccn", "nssl2_storm"]

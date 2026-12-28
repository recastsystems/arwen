"""CPU-only admission checks for the offline LES child."""
from dataclasses import replace

import pytest

from gpuwm import downscale_pricing as pricing
from gpuwm.config import RunConfig
from gpuwm.core import arwen_plus, preflight, regional_speed, rrtmg_fast, streaming
from gpuwm.core.child_memory import _up
from gpuwm.core.les_child_memory import LesChildWorkspaceEstimate, estimate_les_workspace
from gpuwm.experiment import experiment_from_run_config
from tilestream.autoplan import Machine


DEVICE = preflight.DeviceLocalMemoryProfile(
    "measured CUDA profile", 70, 1536, compile_platform=("120", "13.4.92"))


def _cfg(km=3, nz=49):
    return RunConfig(
        nx=450, ny=450, nz=nz, dx=100., dy=100., dt=.4, ztop=20000.,
        grid_id=3, specified=True, nested=False, run_seconds=180.,
        output_interval_s=60., restart_interval_s=60., moist=True, use_theta_m=1,
        mp_physics=18, bl_pbl_physics=0, sf_surface_physics=3,
        sf_sfclay_physics=5, num_soil_layers=9, icloud=1, icloud_bl=1,
        cu_physics=0, use_mp_re=1, ra_physics=4, ra_rrtmg_variant="rte-rrtmgp",
        radt_minutes=.2, spec_bdy_width=7, spec_zone=1, relax_zone=6, relax_w=True,
        diff_opt=2, km_opt=km, diff_6th_opt=2, w_damping=1, nwp_diagnostics=0,
        terrain_opt=1, map_proj=1, time_step_sound=4, h_sca_adv_order=5,
        h_mom_adv_order=5, hybrid_opt=2, hypsometric_opt=2, terrain_clock="pinned",
        emdiv=.01, mix_full_fields=False, mix_isotropic=1, relax_timescale_s=15.)


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(regional_speed, "_mode_now", lambda: "fast")
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: False)
    monkeypatch.setattr(rrtmg_fast, "enabled", lambda **kw: True)
    monkeypatch.setattr(preflight, "envelope_platform", lambda *a, **k: "linux")


def _estimate(cfg, *, profile=DEVICE, top=6000., intervals=1, restoring=False):
    exp = experiment_from_run_config(cfg, pricing.PRICING_EPOCH)
    return pricing.estimate_child(
        exp, profile=profile, forcing_intervals=intervals, parent_top_pa=top, restoring=restoring)


def _child(cfg, **kwargs):
    with arwen_plus.offline_child_scope():
        arwen_plus.settle_child(cfg)
        return _estimate(cfg, **kwargs)


@pytest.mark.parametrize("z", [49, 80])
def test_les_closure_and_restart_charges(z, monkeypatch):
    if z == 80:
        monkeypatch.delenv("GPUWM_LES_DEEP_PRICE", raising=False)
        for km in (3, 2):
            for restart in (False, True):
                assert not isinstance(_child(_cfg(km, z), restoring=restart), LesChildWorkspaceEstimate)
        monkeypatch.setenv("GPUWM_LES_DEEP_PRICE", "1")
    smag, tke = (_child(_cfg(km, z)) for km in (3, 2))
    plane, mass, u = _up(4 * 450**2), _up(4 * 450**2 * z), _up(4 * 450 * 451 * z)
    for km, e in ((3, smag), (2, tke)):
        assert isinstance(e, LesChildWorkspaceEstimate)
        assert e.shared_block_bytes == 0
        assert e.restored_zero_bytes == 0
        restored = _child(_cfg(km, z), restoring=True)
        assert restored.restored_zero_bytes == 3 * u + 8 * mass
        assert restored.backing_bytes == e.backing_bytes + restored.restored_zero_bytes
        assert e.surface_output_bytes == next(
            i.nbytes for i in e.domains[0].items if i.name == "ruc/sfctmp_outputs")
        assert e.radiation == e.backing_bytes + e.atmosphere_bytes + e.solver_bytes
        assert e.ordinary >= e.backing_bytes + e.atmosphere_bytes + e.surface_output_bytes
        assert e.history == e.backing_bytes + 3 * mass + 2 * plane
        assert e.checkpoint == e.backing_bytes
        assert e.peak_envelope_bytes == max(
            e.initialization, e.ordinary, e.radiation, e.history, e.checkpoint
        ) + e.reserve + e.non_pool_device_bytes
        if z == 80:
            assert e.non_pool_device_bytes >= DEVICE.cuda_context_bytes + DEVICE.reservation_bytes(15504)
    # TKE and tke0, held RHS, doubling work, coupled mass. Both pay for PD input.
    assert tke.backing_bytes - smag.backing_bytes == 4 * mass + plane
    assert tke.tke_work_bytes == 5 * mass + 2 * plane
    assert smag.tke_work_bytes == 0


def test_les_actual_card_threshold_and_column_layers(monkeypatch):
    monkeypatch.setenv("GPUWM_LES_DEEP_PRICE", "1")
    cfg = _cfg(2, 80)
    price = _child(cfg)
    assert _child(cfg, top=10000.).solver_bytes > price.solver_bytes

    def mode(free):
        with arwen_plus.offline_child_scope():
            arwen_plus.settle_child(cfg)
            return pricing.price_child(
                cfg, streaming.StreamingOptions(mode="auto"), profile=DEVICE,
                machine=Machine(free, 62 * 2**30, device_profile=DEVICE),
                basis=pricing.MEASURED_BASIS, parent_top_pa=6000., forcing_intervals=1).mode

    threshold = price.peak_envelope_bytes + preflight.EXTERNAL_MARGIN_BYTES
    assert threshold <= 16_369_909_760
    assert mode(threshold) == "resident"
    assert mode(threshold - 1) == "streamed"


def test_les_needs_physical_owners_and_the_declared_profile():
    cfg = _cfg()
    exp = experiment_from_run_config(cfg, pricing.PRICING_EPOCH)
    with arwen_plus.offline_child_scope():
        arwen_plus.settle_child(cfg)
        raw = preflight.estimate_experiment(exp, profile=DEVICE, forcing_intervals=1)
        assert estimate_les_workspace(exp, raw, DEVICE, top_pa=6000.) is not None
        domain = raw.domains[0]
        for key in ("smag_rqh", "ruc/sfctmp_workspace", "nssl2_driver_state"):
            short = replace(domain, items=tuple(i for i in domain.items if i.name != key))
            assert estimate_les_workspace(
                exp, replace(raw, domains=(short,)), DEVICE, top_pa=6000.) is None
        assert estimate_les_workspace(exp, raw, DEVICE, top_pa=None) is None
        for card in (replace(DEVICE, multiprocessor_count=72), replace(DEVICE, compile_platform=None)):
            assert estimate_les_workspace(exp, raw, card, top_pa=6000.) is None


def test_les_gate_keeps_unqualified_configurations_generic(monkeypatch):
    cfg = _cfg()
    assert isinstance(_estimate(cfg), LesChildWorkspaceEstimate)
    for change in (dict(nx=449), dict(nz=65), dict(tke_budget=1, km_opt=2),
                   dict(sf_sfclay_physics=1), dict(hmix_k_diag=True), dict(nssl_alphah=.5)):
        assert not isinstance(_child(replace(cfg, **change)), LesChildWorkspaceEstimate)
    with arwen_plus.offline_child_scope():
        arwen_plus.settle_child(cfg)
        for name, value in (("GPUWM_FAST_DEFAULTS", "0"), ("GPUWM_RRTMGP_COLUMN_CHUNK", "50000")):
            with monkeypatch.context() as m:
                m.setenv(name, value)
                assert not isinstance(_estimate(cfg), LesChildWorkspaceEstimate)
        for name, value in (("_mode_now", "strict"), ("wrf_exact_requested", True),
                            ("_adjoint_attached", True)):
            with monkeypatch.context() as m:
                m.setattr(regional_speed, name, lambda: value)
                assert not isinstance(_estimate(cfg), LesChildWorkspaceEstimate)


@pytest.mark.parametrize("km", [2, 3])
@pytest.mark.parametrize("severe", [False, True])
@pytest.mark.parametrize("levels", [49, 80])
def test_child_price_boundary_and_outside_shapes(km, severe, levels, monkeypatch):
    monkeypatch.setenv("GPUWM_LES_DEEP_PRICE", "1")
    cfg = replace(_cfg(km, levels), enable_severe_diagnostics=severe)
    price = _child(cfg)
    assert isinstance(price, LesChildWorkspaceEstimate)
    limit = price.peak_envelope_bytes + preflight.EXTERNAL_MARGIN_BYTES

    def choose(config, available):
        with arwen_plus.offline_child_scope():
            arwen_plus.settle_child(config)
            return pricing.price_child(
                config, streaming.StreamingOptions(mode="auto"), profile=DEVICE,
                machine=Machine(available, 62 * 2**30, device_profile=DEVICE),
                basis=pricing.MEASURED_BASIS, parent_top_pa=6000., forcing_intervals=1).mode

    assert choose(cfg, limit) == "resident"
    assert choose(cfg, limit - 1) == "streamed"
    for dims in (dict(nx=453), dict(ny=453), dict(nz=levels + 1),
                 dict(mp_physics=8), dict(nx=243, ny=243, nz=64)):
        outside = replace(cfg, **dims)
        assert not isinstance(_child(outside), LesChildWorkspaceEstimate)
        if levels == 80 and outside.nx == 243:
            continue
        if levels == 80:
            assert choose(outside, 16_369_909_760) == "streamed"


@pytest.mark.parametrize("km", [2, 3])
@pytest.mark.parametrize("levels", [49, 80])
def test_severe_memory_uses_the_generic_inventory_by_default(km, levels, monkeypatch):
    cfg = replace(_cfg(km, levels), enable_severe_diagnostics=True)
    monkeypatch.delenv("GPUWM_LES_DEEP_PRICE", raising=False)
    assert not isinstance(_child(cfg), LesChildWorkspaceEstimate)

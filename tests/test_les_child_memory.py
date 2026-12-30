"""CPU-only admission checks for the offline LES child."""
from dataclasses import replace

import pytest

from gpuwm import downscale_pricing as pricing, numerics
from gpuwm.config import RunConfig
from gpuwm.core import arwen_plus, preflight, regional_speed, rrtmg_fast, streaming
from gpuwm.core.child_memory import _up
from gpuwm.core.les_child_memory import LesChildWorkspaceEstimate, estimate_les_workspace
from gpuwm.experiment import experiment_from_run_config
from tilestream.autoplan import Machine


DEVICE = preflight.DeviceLocalMemoryProfile(
    "measured CUDA profile", 70, 1536, compile_platform=("120", "13.4.92"))


@pytest.mark.parametrize("nz,gib,host_gib", ((128, 2.2, 128), (64, 2.0, 128), (128, 6, 8)))
def test_the_card_and_the_memory_a_refusal_names_are_enough(monkeypatch, nz, gib, host_gib):
    """The figure came from equal tiles alone: 8.3 GiB for a nest that runs on 7.1."""
    import re
    from tilestream.autoplan import CannotPlan

    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    cfg = replace(_cfg(2, nz), nx=300, ny=300, whole_nest=None)

    def ask(free, host):
        with arwen_plus.offline_child_scope():
            return pricing.price_child(
                cfg, streaming.StreamingOptions(mode="auto"), basis=pricing.MEASURED_BASIS, profile=DEVICE,
                machine=Machine(int(free * 2**30), int(host * 2**30), device_profile=DEVICE)).decision
    with pytest.raises(CannotPlan) as refused:
        ask(gib, host_gib)
    ways = [way for way in str(refused.value).split("What works:")[1].split("; ") if "so it can stream" in way]
    assert ways
    for way in ways:                            # each is enough by itself
        card = re.search(r"a card with at least ([0-9.]+) GiB free", way)
        memory = re.search(r"a computer with at least ([0-9.]+) GiB of RAM", way)
        free, host = float(card[1]) if card else gib, float(memory[1]) if memory else host_gib
        assert ask(free, host).stream
        if card and not memory:
            with pytest.raises(CannotPlan):     # the search ends within 128 MiB
                ask(free - .2, host)


@pytest.mark.parametrize("nz,mib", ((178, 5200), (200, 5600), (300, 7600)))
def test_a_deep_nest_gets_the_windows_of_every_other_depth(monkeypatch, nz, mib):
    """Above the paired radiation's depth only equal tiles were tried, and nests the card holds were refused."""
    from types import SimpleNamespace

    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    cfg = replace(_cfg(2, nz), nx=200, ny=200, whole_nest=None)
    with arwen_plus.offline_child_scope():
        found = pricing.price_child(cfg, streaming.StreamingOptions(mode="auto"), basis=pricing.MEASURED_BASIS, profile=DEVICE,
                                    machine=Machine(mib * 2**20, 128 * 2**30, device_profile=DEVICE)).decision
    assert found.stream and found.detail["balanced_window"] and found.resident_bytes <= found.budget_bytes
    edges = SimpleNamespace(spec_zone=cfg.spec_zone, relax_zone=cfg.relax_zone)
    windows = streaming.tile_specs(cfg, found)
    assert len(windows) == found.ntiles
    for window in windows:
        streaming.tile_seam_sides(edges, window)        # the run's own guard for seams


@pytest.mark.parametrize("nz,gib,windows", ((128, 11, True), (129, 11, True), (129, 40, False), (300, 14, True)))
@pytest.mark.parametrize("pinned", (False, True))
def test_a_nest_above_128_levels_runs_in_windows_where_the_card_cannot_hold_it(monkeypatch, nz, gib, windows, pinned):
    """Nests above 128 levels were refused in windows until the plan held their kernels' stack."""
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    cfg = replace(_cfg(2, nz), nx=300, ny=300, whole_nest=None)
    options = streaming.StreamingOptions(mode="auto") if not pinned else streaming.StreamingOptions(
        mode="on", tile_nx=150, tile_ny=150)
    machine = Machine(gib * 2**30, 128 * 2**30, device_profile=DEVICE)
    decision = pricing.price_child(
        cfg, options, machine=machine, basis=pricing.MEASURED_BASIS, profile=DEVICE).decision
    assert decision.stream is (windows or pinned)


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
    monkeypatch.setattr(numerics, "_mode", None)            # an earlier test may have fixed this process strict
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
            # The radiation solver's stack; no step of this nest launches the fallout that keeps 256 levels there.
            outside = e.non_pool_device_bytes - DEVICE.cuda_context_bytes
            assert DEVICE.reservation_bytes(2292) <= outside < DEVICE.reservation_bytes(15504)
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
        assert not isinstance(_child(replace(cfg, **change, whole_nest=None)), LesChildWorkspaceEstimate)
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
        outside = replace(cfg, **dims, whole_nest=None)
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


@pytest.mark.parametrize("card_ms, home", [(1., "device"), (1e9, "host")])
def test_a_large_eddy_nest_in_windows_takes_the_faster_home(monkeypatch, card_ms, home):
    """Its fields lie in main memory or on the card, whichever is estimated to be faster.  With the measured price the
    first layout that fitted main memory was taken: 342 x 342 x 64 on 6 GiB moved there from 6 windows on the card."""
    from tilestream import autoplan
    monkeypatch.setattr(autoplan, "_nest_device_ms", lambda *a: card_ms)
    decision = _in_windows(monkeypatch, 342, 6 << 30)
    assert decision.stream and decision.store == home


@pytest.mark.parametrize("free, windows, held", [(5891, (4, 170, 170), 5820), (6144, (4, 170, 170), 5820),
                                                 (7168, (3, 114, 340), 6480)])
def test_a_large_eddy_nest_on_the_card_is_announced_as_it_runs(monkeypatch, free, windows, held):
    """340 x 340 x 64 held 5,820 MiB while it was built, 268 of them the program's own CUDA context, and was priced at
    5,386, the most of its windows.  The review kept more free than the run: with 5,891 MiB free it announced main
    memory, and the run kept the fields on the card."""
    from tilestream import autoplan
    rates = autoplan.TransferRates(18.1, 22.2, 18.1, 22.2, 9., 9., 22., 524.)
    for reader in (None, 0):            # the review, which was given the reading, and the run, which took it
        decision = _in_windows(monkeypatch, 340, free << 20, processors=84, transfer_rates=rates, probe_device=reader)
        assert (decision.store, decision.ntiles, decision.tile_nx, decision.tile_ny) == ("device", *windows)
        assert held <= decision.resident_bytes / 2**20 <= 1.05 * held
        assert decision.resident_bytes <= decision.budget_bytes <= free << 20


@pytest.mark.parametrize("limit, home", [(5.75, "device"), (5.6, "host")])
def test_a_limit_holds_for_the_build_of_a_large_eddy_nest(monkeypatch, limit, home):
    """What the build holds, 5,820 MiB for 340 x 340 x 64, may not pass a limit the user sets, however much is free."""
    from tilestream import autoplan
    rates = autoplan.TransferRates(18.1, 22.2, 18.1, 22.2, 9., 9., 22., 524.)
    decision = _in_windows(monkeypatch, 340, 15 << 30, processors=84, transfer_rates=rates, probe_device=0,
                           options=streaming.StreamingOptions(mode="auto", vram_budget_bytes=int(limit * 2**30)))
    assert decision.store == home
    assert decision.resident_bytes <= decision.budget_bytes <= limit * 2**30


def _in_windows(monkeypatch, n, free, processors=70, options=None, **machine):
    import gpuwm.downscale_pricing as dp
    from gpuwm.core import arwen_plus
    from tilestream import autoplan
    monkeypatch.delenv("GPUWM_NO_LOCAL_GPU", raising=False)
    card = preflight.DeviceLocalMemoryProfile(
        name="nest", multiprocessor_count=processors, max_threads_per_multiprocessor=1536, default_stack_limit_bytes=1024,
        bare_context_bytes=None, compile_platform=("120", "13.4.92"), backend="cuda")
    monkeypatch.setattr(preflight, "_LIVE_DEVICE_PROFILE", [card])
    cfg = replace(_cfg(2, 64), nx=n, ny=n, whole_nest=None, dt=.5, relax_zone=19, spec_bdy_width=20, nwp_diagnostics=1)
    machine = autoplan.Machine(vram_bytes=free, host_bytes=128 << 30, name="nest", device_profile=card,
                               vram_total_bytes=16 << 30, **machine)
    with arwen_plus.offline_child_scope():
        return dp.price_child(cfg, options, machine=machine, basis=dp.MEASURED_BASIS, vram_gib=16., profile=card,
                              choose_road=True, parent_top_pa=5000.).decision

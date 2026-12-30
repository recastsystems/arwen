"""One domain at the offline-child door, with a declared CUDA compiler."""
from dataclasses import replace

import pytest

from gpuwm import downscale_pricing as dp
from gpuwm.core import arwen_plus, preflight as pf, regional_speed
from gpuwm.core.mynn_pbl_scratch import mynn_pricing_memory
from gpuwm.experiment import experiment_from_run_config
from test_child_workspace import mapped

PROFILE = pf.DeviceLocalMemoryProfile("target", 70, 1536, compile_platform=("120", "13.3.33"))
GIB = 1 << 30


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    from gpuwm import numerics
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(numerics, "_mode", "fast")
    monkeypatch.setattr(pf, "host_platform", lambda: "linux")
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: False)


def ordinary(**changes):
    return replace(mapped(nx=240, ny=240, diff_opt=2), **changes, whole_nest=None)


def pair(cfg, profile=PROFILE, **opts):
    with arwen_plus.offline_child_scope(), mynn_pricing_memory(
            total_bytes=16_652_042_240, free_bytes=int(15.2*GIB)):
        arwen_plus.settle_child(cfg)
        exp = experiment_from_run_config(cfg, dp.PRICING_EPOCH)
        args = dict(profile=profile, forcing_intervals=1, **opts)
        return (pf.estimate_experiment(exp, **args),
                dp.estimate_child(exp, **args), exp)


@pytest.mark.parametrize("z", [49, 64, 65, 80])
@pytest.mark.parametrize("bl", [1, 5, 11])
def test_shallow_backing_is_one_maximum(z, bl):
    cfg = ordinary(nz=z, bl_pbl_physics=bl, sf_sfclay_physics=5 if bl == 5 else 1)
    old, new, exp = pair(cfg)
    frames = pf.kernel_local_frame_bytes(exp, profile=PROFILE)
    expected = max(512 if z <= 64 and k in ("nssl2", "nssl2_driver_support")
                   else v for k, v in frames.items())
    assert new.non_pool_device_bytes == old.non_pool_device_bytes == (PROFILE.cuda_context_bytes
        + PROFILE.reservation_bytes(expected) + old.column_workspace_bytes)
    assert new.headroom == old.headroom


def test_wider_unrelated_entry_wins(monkeypatch):
    raw = pf.kernel_local_frame_bytes
    monkeypatch.setattr(pf, "kernel_local_frame_bytes",
                        lambda *a, **k: {**raw(*a, **k), "unrelated": 9000})
    old, new, _ = pair(ordinary())
    assert new.non_pool_device_bytes == (PROFILE.cuda_context_bytes
        + PROFILE.reservation_bytes(9000) + old.column_workspace_bytes)


@pytest.mark.parametrize("change", [
    dict(nssl_alphah=0.5), dict(nssl_cccn=1.e8),
    dict(bl_pbl_physics=0, km_opt=2),
    dict(bl_pbl_physics=1, sf_sfclay_physics=1, ra_rrtmg_variant="rrtmg_legacy"),
])
def test_other_tiers_keep_local_reservation(change):
    old, new, _ = pair(ordinary(**change))
    assert new.non_pool_device_bytes == old.non_pool_device_bytes


@pytest.mark.parametrize("mode", ["strict", "off", "exact", "adjoint"])
def test_unoptimized_child_estimate_is_untouched(monkeypatch, mode):
    if mode == "off":
        monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "0")
    elif mode == "exact":
        monkeypatch.setenv("GPUWM_WRF_EXACT", "1")
    elif mode == "strict":
        monkeypatch.setattr(regional_speed, "_mode_now", lambda: "strict")
    else:
        monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: True)
    old, new, _ = pair(ordinary())
    assert new == old


@pytest.mark.parametrize("platform", [None, ("120", "unknown"), ("89", "13.2.51")])
def test_unknown_build_keeps_the_full_local_census(platform):
    old, new, _ = pair(ordinary(), replace(PROFILE, compile_platform=platform))
    assert new.non_pool_device_bytes == old.non_pool_device_bytes


@pytest.mark.parametrize("mp", [8, 10, 18, 28, 50])
@pytest.mark.parametrize("rad", ["rte-rrtmgp", "rrtmg_legacy"])
def test_host_frame_removes_only_direct_state_rows(mp, rad):
    from gpuwm.io.history_layout import produced_history_shapes
    from gpuwm.io.history_selection import HistorySelection
    from math import prod
    cfg = ordinary(mp_physics=mp, ra_rrtmg_variant=rad)
    old, new, _ = pair(cfg)
    shapes = produced_history_shapes(cfg)
    outputs = set(HistorySelection().select(shapes))
    # The core rows always come from state; the hydrometeors vary with MP.
    direct = {"U", "V", "W", "PH", "MU", "QVAPOR", "QCLOUD", "QRAIN"}
    assert direct <= outputs
    maximum = old.history_snapshot_bytes - sum(4*prod(shapes[k]) for k in direct)
    assert 0 < new.history_snapshot_bytes <= maximum
    for name in ("T", "P", "THM", "PB", "PHB", "REFL_10CM"):
        assert name in outputs
    assert new.history_snapshot_bytes >= sum(
        4 * prod(shapes[k]) for k in ("T", "P", "THM", "PB", "PHB", "REFL_10CM"))
    if mp == 18:
        assert new.history_snapshot_bytes <= maximum - 10 * 4 * cfg.nz * cfg.ny * cfg.nx


def test_partial_history_budget_is_never_discounted_twice():
    from gpuwm.core.child_price_terms import price_general
    old, _, exp = pair(ordinary())
    fitted = replace(old, history_snapshot_bytes=old.history_snapshot_bytes // 2)
    assert price_general(exp, fitted).history_snapshot_bytes == fitted.history_snapshot_bytes


@pytest.mark.parametrize("changes", [dict(umove=1.), dict(vmove=-1.)])
def test_moving_frame_keeps_ordinary_history(changes):
    old, new, _ = pair(ordinary(**changes))
    assert old.history_snapshot_bytes == new.history_snapshot_bytes


@pytest.mark.parametrize("mp", [8, 10, 18, 28, 50])
@pytest.mark.parametrize("width", [5, 9])
def test_repriced_child_keeps_full_boundary_interval(mp, width):
    from gpuwm.core.child_memory import child_forcing_words
    c = ordinary(mp_physics=mp, spec_bdy_width=width, relax_zone=width-1)
    original, new, _ = pair(c)
    def forcing(e):
        return next(i for i in e.domains[0].items if i.name == "lbc_forcing_tables")
    assert forcing(new).nbytes == max(forcing(original).nbytes, 4*child_forcing_words(c))
    assert new.retained_forcing_intervals == 1


@pytest.mark.parametrize("pbl", [1, 5, 11])
@pytest.mark.parametrize("nz", [49, 80])
def test_step_views_are_backed_by_the_nssl_state(pbl, nz):
    from types import SimpleNamespace
    import numpy as np
    from gpuwm.core import step_scratch as step

    cfg = ordinary(bl_pbl_physics=pbl, sf_sfclay_physics=5 if pbl == 5 else 1, nz=nz)
    old, new, _ = pair(cfg)
    before = {a.name: a for a in old.domains[0].items}
    after = {a.name: a for a in new.domains[0].items}
    rows = {**step._NSSL_TENDENCIES, **step._NSSL_PBL}
    names = set(rows) & before.keys()
    assert len(names) == (22 if pbl == 5 else 16)
    # These runs also omit the three dry advection-only face stacks.
    outputs = {name for name in before if pbl == 1 and name.startswith("ysu_output/")}
    assert before.keys() - after.keys() == names | outputs | {"adv_ru", "adv_rv", "adv_rw"}
    assert after["nssl2_driver_state"] == before["nssl2_driver_state"]

    # Replay the runtime loan on a narrow column set without
    # allocating the entire target. Each phase owns separate rows.
    shape = (nz, 4, 5)
    packed = np.empty((16, *shape), dtype="f4")
    state = SimpleNamespace(physics=SimpleNamespace(mp_physics=18),
                            _scratch={"nssl2_driver_state": packed})
    for name in names:
        view = step.borrow_step_scratch(state, name, shape, np.float32)
        assert view.shape == shape
        assert np.shares_memory(view, packed[rows[name]])


def test_missing_concentration_slab_cannot_lend():
    from gpuwm.core.child_price_terms import price_general
    cfg = ordinary()
    raw, _, exp = pair(cfg)
    d = raw.domains[0]
    fields = tuple(replace(i, shape=(15, cfg.nz, cfg.ny, cfg.nx))
                   if i.name == "nssl2_driver_state" else i for i in d.items)
    wrong = replace(raw, domains=(replace(d, items=fields),))
    checked = price_general(exp, wrong)
    assert {i.name for i in d.items} - {i.name for i in checked.domains[0].items} == {
        "adv_ru", "adv_rv", "adv_rw"}
    dry = sum(i.nbytes for i in d.items if i.name in {"adv_ru", "adv_rv", "adv_rw"})
    assert checked.domains[0].category_bytes("scratch") == d.category_bytes("scratch") - (
        cfg.nz * cfg.nx * cfg.ny * 4) - dry


@pytest.mark.parametrize("n,z", [(200, 49), (450, 64), (700, 80)])
def test_mynn_and_land_share_only_the_smaller_slab(n, z):
    from gpuwm.core import child_memory as cm, ruc_memory, transient_block
    c = ordinary(nx=n, ny=n, nz=z)
    old, new, _ = pair(c)
    items = {q.name: q for q in old.domains[0].items}
    from gpuwm.core import mynn_pbl_scratch as mynn
    width = items[mynn.SLOT_ZERO_FACE].shape[0] // (z+1)
    _, turbulent = mynn.mynn_pbl_borrowed_bytes(
        width, z, bl_mynn_version=c.bl_mynn_version)
    _, words = ruc_memory.sfctmp_scratch_layout(n*n, c.num_soil_layers)
    surface = cm._up(4*words) + items["ruc/sfctmp_outputs"].nbytes
    common = cm._up(max(turbulent, surface), transient_block.GROW_QUANTUM)
    saving = new.transient_block_credit_bytes - old.transient_block_credit_bytes
    assert 0 < saving <= turbulent + surface - common
    assert new.domains[0].category_bytes("physics") == old.domains[0].category_bytes("physics")
    assert new.transient_peak_bytes == old.transient_peak_bytes


def test_no_surface_credit_if_the_driver_cannot_borrow(monkeypatch):
    monkeypatch.setattr(regional_speed, "fast_libm_enabled", lambda *a: False)
    old, new, _ = pair(ordinary())
    assert new.transient_block_credit_bytes == old.transient_block_credit_bytes


@pytest.mark.parametrize("mp", [8, 10, 18, 28, 50])
def test_forecast_has_one_set_of_momentum_fluxes(mp):
    c = ordinary(mp_physics=mp, nx=204, ny=197, bl_pbl_physics=1,
                 sf_sfclay_physics=1, sf_surface_physics=2, num_soil_layers=4)
    old, new, _ = pair(c)
    logical = {item.name: item for item in old.domains[0].items}
    physical = {item.name: item for item in new.domains[0].items}
    assert all(k in logical and k not in physical for k in ("adv_ru", "adv_rv", "adv_rw"))
    for name in ("rk_ru", "rk_rv", "rk_ww", "ru_t", "rv_t", "rw_t"):
        assert physical[name] == logical[name]
    assert old.workspace_bytes == new.workspace_bytes
    assert old.column_workspace_bytes == new.column_workspace_bytes


@pytest.mark.parametrize("mp", [8, 10, 18, 28, 50])
def test_ysu_reuse_counts_the_output_scratch_once(mp):
    from gpuwm.core.physics import ysu_reused_output_plan
    cfg = ordinary(mp_physics=mp, bl_pbl_physics=1, sf_sfclay_physics=1)
    old, new, _ = pair(cfg)
    old_items = {i.name: i for i in old.domains[0].items}
    new_items = {i.name: i for i in new.domains[0].items}
    expected = 0
    for name, shape, _ in ysu_reused_output_plan((cfg.nz, cfg.ny, cfg.nx)):
        persistent = new_items["ysu_out_" + name]
        other = old_items["ysu_output/" + name]
        assert persistent.shape == other.shape == shape
        assert persistent.itemsize == other.itemsize == 4
        assert "ysu_output/" + name not in new_items
        expected += other.nbytes
    assert old.transient_peak_bytes - new.transient_peak_bytes == expected
    assert old.column_workspace_bytes == new.column_workspace_bytes


@pytest.mark.parametrize("cadence,reuse", [(1., True), (0., False)])
def test_ysu_retention_or_private_outputs_keep_full_charge(monkeypatch, cadence, reuse):
    monkeypatch.setattr(regional_speed, "ysu_reuse_enabled", lambda *a: reuse)
    old, new, _ = pair(ordinary(bl_pbl_physics=1, sf_sfclay_physics=1, bldt=cadence))
    assert new.transient_peak_bytes == old.transient_peak_bytes


@pytest.mark.parametrize("nz", [49, 64, 80])
def test_mapped_thompson_reuses_completed_stages(nz):
    from gpuwm.core import step_scratch as step
    cfg = mapped(nx=450, ny=450, nz=nz, mp_physics=8)
    old, new, _ = pair(cfg)
    before = {i.name: i for i in old.domains[0].items}
    after = {i.name: i for i in new.domains[0].items}
    for name in ("mp_th", "mp_pii", "mp_dz8w", "mp_thompson_temperature",
                 "smag_rqv", "smag_rqc", "smag_rqi", "pd_fxl", "pd_fyl"):
        assert name in before and name not in after
    # The analysis writes the graupel shadow before mixing. Never
    # count an offset alias into a growable transient block here.
    for name in ("mp_thompson_graupel_number_shadow", "pd_scale", "pd_divlow",
                 *step._AFTER_PHYSICS):
        if name in before:
            assert name in after


@pytest.mark.parametrize("changes", [dict(diff_opt=2), dict(use_theta_m=0),
                                     dict(mp_physics=28), dict(bldt=1.0)])
def test_no_assumed_thompson_loans_outside_mapped_steps(changes):
    cfg = replace(mapped(nx=300, ny=300, mp_physics=8), **changes, whole_nest=None)
    _, new, _ = pair(cfg)
    present = {i.name for i in new.domains[0].items}
    assert "mp_th" in present


@pytest.mark.parametrize("mp", [8, 10, 28, 50])
def test_live_and_review_share_the_audited_profile(mp, monkeypatch):
    from tilestream.autoplan import Machine

    cfg = ordinary(mp_physics=mp, nx=450, ny=450, nz=64,
                   bl_pbl_physics=1, sf_sfclay_physics=1)
    machine = Machine(int(15.2 * GIB), 91 * GIB,
                      device_profile=replace(PROFILE, compile_platform=None))
    monkeypatch.setattr(Machine, "detect", classmethod(lambda cls, **kw: machine))
    monkeypatch.setattr(pf, "read_compile_platform", lambda: PROFILE.compile_platform)
    with arwen_plus.offline_child_scope(), mynn_pricing_memory(
            total_bytes=16_652_042_240, free_bytes=machine.vram_bytes):
        arwen_plus.settle_child(cfg)
        card = dp.cold_card(None, cfg=cfg)
        assert card.profile is card.machine.device_profile
        opts = dp.streaming.StreamingOptions(mode="auto")
        def price(host):
            return dp.price_child(cfg, opts, machine=host, basis=dp.MEASURED_BASIS,
                                  forcing_intervals=1, _search_smaller=False)
        review = price(replace(machine, device_profile=PROFILE))
        live = price(card.machine)
    assert review.pricing_error is live.pricing_error is None
    assert live.peak_envelope_bytes == review.peak_envelope_bytes
    assert live.mode == review.mode


@pytest.mark.parametrize("mode", ["legacy", "strict", "off", "exact", "les", "adjoint", "unknown"])
def test_generic_probe_keeps_fallbacks(mode, monkeypatch):
    from tilestream.autoplan import Machine

    cfg = ordinary(mp_physics=10)
    machine = Machine(15 * GIB, 91 * GIB, device_profile=replace(PROFILE, compile_platform=None))
    if mode == "strict":
        monkeypatch.setattr(regional_speed, "_mode_now", lambda: "strict")
    elif mode == "off":
        monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "0")
    elif mode == "exact":
        monkeypatch.setenv("GPUWM_WRF_EXACT", "1")
    elif mode == "adjoint":
        monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: True)
    elif mode == "legacy":
        cfg = replace(cfg, ra_rrtmg_variant="rrtmg_legacy")
    elif mode == "les":
        cfg = replace(cfg, bl_pbl_physics=0, km_opt=2)
    monkeypatch.setattr(Machine, "detect", classmethod(lambda cls, **kw: machine))
    monkeypatch.setattr(pf, "read_compile_platform", lambda: (
        ("120", "unknown") if mode == "unknown" else PROFILE.compile_platform))
    card = dp.cold_card(None, cfg=cfg)
    assert card.machine.device_profile == card.profile == machine.device_profile

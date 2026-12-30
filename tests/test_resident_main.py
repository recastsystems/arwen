"""A single prepared root owns its storage through restore and history."""
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import pytest

from gpuwm import downscale_pricing as dp
from gpuwm.core import arwen_plus, preflight as pf, resident_main as main, resident_workspace as ws
from gpuwm.core.mynn_pbl_scratch import mynn_pricing_memory
from gpuwm.experiment import ProjectionConfig, experiment_from_run_config
from test_child_workspace import DEVICE, mapped


@pytest.fixture(autouse=True)
def door(monkeypatch):
    monkeypatch.setattr(main, "_ACTED", {})
    from gpuwm import wrf_exact
    from gpuwm.core import regional_speed, rrtmg_fast

    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.delenv("GPUWM_WRF_EXACT", raising=False)
    monkeypatch.delenv("GPUWM_MYNN_COLUMN_CHUNK", raising=False)
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: False)
    monkeypatch.setattr(regional_speed, "_mode_now", lambda: "fast")
    monkeypatch.setattr(wrf_exact, "ENABLED", False)
    monkeypatch.setattr(rrtmg_fast, "enabled", lambda **kw: True)
    monkeypatch.setattr(pf, "envelope_platform", lambda *a, **kw: "linux")


def root(mp, **kw):
    c = mapped(mp_physics=mp, nssl_ccn_on=0 if mp == 18 else -1,
               grid_id=1, dx=1000., dy=1000., dt=5., nx=600, ny=540,
               spec_zone=1, relax_zone=4, spec_bdy_width=5, relax_w=False,
               nwp_diagnostics=1, output_interval_s=180.)
    e = experiment_from_run_config(replace(c, **kw), dp.PRICING_EPOCH)
    return replace(e, vertical=replace(e.vertical, p_top=5000.),
                   projection=ProjectionConfig("lambert", 40., -90., 30., 60., -90.))


def quote(e, **kw):
    with mynn_pricing_memory(total_bytes=16652042240, free_bytes=int(15.23 * 2**30)):
        with arwen_plus.priced_for(e):
            return pf.estimate_experiment(e, profile=DEVICE, **kw)


@pytest.mark.parametrize("mp", [8, 18])
def test_inventory_and_alias_contract(mp):
    exp = root(mp)
    account = quote(exp)
    assert isinstance(account, main.MainEstimate)
    original = quote(replace(exp, projection=None))
    assert account.domains == original.domains
    assert account.workspace_bytes == 0 < original.workspace_bytes
    assert account.peak_envelope_bytes < original.peak_envelope_bytes
    assert account.peak_envelope_bytes == account.alloc_estimate_bytes + account.non_pool_device_bytes
    assert account.history_snapshot_bytes == 0 and account.history > 0
    for phase in (account.initialization, account.ordinary, account.radiation, account.history):
        assert account.alloc_estimate_bytes >= phase + account.reserve
    assert not {"ww_pp", "mup", "acoustic_mudf"} & account.mynn_layout.released()
    assert not isinstance(quote(exp, tile_buffer=True), main.MainEstimate)
    assert not isinstance(original, main.MainEstimate)


@pytest.mark.parametrize("mp", [8, 18])
@pytest.mark.parametrize("change", [
    {"dx": 1250., "dy": 1250., "dt": 4.}, {"ny": 327, "nx": 415},
    {"nx": 577, "ny": 523}, {"nz": 64}, {"nz": 80}])
def test_no_preset_size_test(mp, change):
    assert isinstance(quote(root(mp, **change)), main.MainEstimate)


@pytest.mark.parametrize("change", [
    {"nssl_ccn_on": -1}, {"bl_mynn_version": "gsd_41"}, {"sf_surface_mosaic": 1},
    {"diff_opt": 2}, {"use_theta_m": 0}, {"sf_lake_physics": 1}])
def test_other_schemes_keep_their_storage(change):
    assert not isinstance(quote(root(18, **change)), main.MainEstimate)


def test_levels_are_bound_after_restore_and_once(monkeypatch):
    model, state, air = SimpleNamespace(), object(), object()
    calls = []

    def bind(s, plan):
        assert s is state
        calls.append(plan)
        return air

    @contextmanager
    def step(s, **kw):
        assert s is state and kw["air"] is air
        calls.append("enter")
        try:
            yield
        finally:
            calls.append("exit")
    monkeypatch.setattr(ws, "supported", lambda cfg: True)
    monkeypatch.setattr(ws, "bind", bind)
    monkeypatch.setattr(ws, "step", step)
    advance = main.wrap(model, lambda s, cfg, **kw: calls.append(kw["tick"]),
                        SimpleNamespace(mynn_layout="views"))
    assert not calls and main.record() == {}
    advance(state, None, tick=1)
    assert main.record() == {"planned_bytes": 0, "direct_history": False}     # the report says that the plan acted
    advance(state, None, tick=2)
    assert calls == ["views", "enter", 1, "exit", "enter", 2, "exit"]
    with pytest.raises(ValueError):
        advance(object(), None, tick=3)


@pytest.mark.parametrize("mp", [8, 18])
def test_attachment_after_bare_and_automatic_admission(monkeypatch, mp):
    from gpuwm.core import dycore
    import inspect

    e = root(mp)
    plan = quote(e)
    assert not isinstance(quote(e, allow_main_workspace=False), main.MainEstimate)
    machine = SimpleNamespace(device_profile=DEVICE)
    monkeypatch.setattr(pf, "admission_estimate", lambda *args, **kw: plan)
    assert main.admitted(e, machine, None, None) is plan
    assert main.admitted(e, None, None, None) is None
    assert main.admitted(e, machine, None, object()) is None
    assert main.admitted(e, machine, None, plan) is plan
    assert main.fixed_step(dycore.step, None) is dycore.step
    assert main.scheduled_step(SimpleNamespace(), dycore.step) is dycore.step
    with pytest.raises(ValueError):
        main.fixed_step(lambda *a: None, plan)
    calls = []
    class State:
        pass

    state = State()

    def original(state, cfg, *, phase_observer=None):
        assert ws.active(state)
        calls.append(phase_observer)
        return cfg

    @contextmanager
    def enter(state, *, air):
        assert air is plan.mynn_layout
        yield

    monkeypatch.setattr(dycore, "step", original)
    monkeypatch.setattr(ws, "bind", lambda s, layout: layout)
    monkeypatch.setattr(ws, "supported", lambda c: True)
    monkeypatch.setattr(ws.slots, "shin_step", enter)
    for advance in (
            main.fixed_step(original, plan),
            main.scheduled_step(SimpleNamespace(root=SimpleNamespace(state=state), _resident_main=plan), original),
            main.scheduled_step(SimpleNamespace(
                root=SimpleNamespace(state=state), memory_ledger=SimpleNamespace(estimate=plan)), original)):
        assert inspect.signature(advance) == inspect.signature(original)
        assert advance(state, e.root.run, phase_observer=123) is e.root.run
        assert not ws.active(state)
    assert calls == [123, 123, 123]
    assert main.direct_history(state) and not vars(state)


@pytest.mark.parametrize("gate", ["strict", "exact", "off"])
def test_protected_modes_keep_the_original_ledger(monkeypatch, gate):
    from gpuwm.core import regional_speed
    if gate == "strict":
        monkeypatch.setattr(regional_speed, "_mode_now", lambda: "strict")
    elif gate == "exact":
        monkeypatch.setenv("GPUWM_WRF_EXACT", "1")
    else:
        monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "0")
    for mp in (8, 18):
        assert not isinstance(quote(root(mp)), main.MainEstimate)


def test_width_chosen_at_admission_is_applied_only_at_execution(monkeypatch):
    from gpuwm.core import mynn_pbl_scratch as my, streaming
    e = root(18)
    have = quote(e)
    candidates = my.mynn_rank_chunk_candidates(e.root.run.nz)
    minimum = min(candidates)
    assert minimum < 16384
    free = have.peak_envelope_bytes + pf.EXTERNAL_MARGIN_BYTES - 1
    pricing = dict(machine=SimpleNamespace(vram_bytes=free), source=None)
    opts = streaming.StreamingOptions(mode="auto")
    seen = []

    ordinary = quote(e, allow_main_workspace=False)

    def price(exp, *, mynn_column_chunk=None, **kw):
        assert exp is e and kw == pricing
        if mynn_column_chunk is None:       # what the domain needs without the plan
            assert main._PLAIN.get()
            return ordinary
        return replace(have, initialization=have.initialization + mynn_column_chunk - minimum - 1,
                       ordinary=have.ordinary + mynn_column_chunk - minimum - 1,
                       radiation=have.radiation + mynn_column_chunk - minimum - 1,
                       history=have.history + mynn_column_chunk - minimum - 1)
    monkeypatch.setattr(pf, "admission_estimate", price)
    monkeypatch.setattr(my, "pin_mynn_column_chunk", seen.append)
    assert main.fit_auto(e, streaming.OFF, have, pricing) is have
    chosen = main.fit_auto(e, opts, have, pricing)
    assert chosen.fit_width == minimum and seen == []
    assert chosen.peak_envelope_bytes == free - pf.EXTERNAL_MARGIN_BYTES
    pricing["machine"].vram_bytes -= 1
    assert main.fit_auto(e, opts, have, pricing) is have
    assert main.admitted(e, pricing["machine"], None, chosen) is chosen
    assert seen == [minimum]
    monkeypatch.setattr(my, "mynn_rank_chunk_candidates", lambda nz: (16384,))
    assert main.fit_auto(e, opts, have, pricing) is have
    with pytest.raises(ValueError):
        main.admitted(e, None, None, chosen)


@pytest.mark.parametrize("mp", [8,18])
def test_staging_policy_cannot_be_checkpoint_state(mp, monkeypatch, tmp_path):
    from gpuwm.io import restart
    from test_restart import _shim_state, _shim_driver_state, _cfg, _fill_setup, _fill_serialized

    cfg = _cfg(moist=True, mp_physics=mp, nssl_ccn_on=0 if mp==18 else -1)
    estimate = quote(root(mp))
    assert isinstance(estimate, main.MainEstimate)
    state = _shim_driver_state(cfg, monkeypatch)[0] if mp == 18 else _shim_state(cfg, monkeypatch)
    _fill_setup(state)
    _fill_serialized(state, 123)
    state.elapsed_seconds = 0.0
    keys = set(vars(state))
    main.attach_history(state, estimate)
    assert main.direct_history(state) and set(vars(state)) == keys
    path = restart.write_restart(tmp_path / "rst.npz", state, cfg)
    fresh = _shim_driver_state(cfg, monkeypatch)[0] if mp == 18 else _shim_state(cfg, monkeypatch)
    _fill_setup(fresh)
    restart.restore_restart(path, fresh, cfg)
    assert not main.direct_history(fresh)
    for key in restart.STATE_SERIALIZED_ATTRS:
        a = getattr(state, key, None)
        if a is not None:
            assert a.tobytes() == getattr(fresh, key).tobytes(), key
    main.attach_history(fresh, estimate)
    assert main.direct_history(fresh)


def test_bare_planning_only_binds_the_fitting_road(monkeypatch):
    from gpuwm.core import streaming
    from tilestream.autoplan import Machine

    e = root(18)
    account = quote(e)
    raw = streaming.StreamingOptions(mode="auto")
    minimum = account.peak_envelope_bytes + pf.EXTERNAL_MARGIN_BYTES
    monkeypatch.setattr(streaming, "decide", lambda cfg, options, **kw: options)
    for free in (minimum, minimum - 1):
        m = Machine(free, 62 * 2**30, device_profile=DEVICE)
        chosen = streaming.cold_single_domain_decision(
            e, machine=m, options=raw, estimate=account)
        if free == minimum:
            assert chosen.resident_context is not None
        else:
            assert chosen is raw


def admission(e, free, mode="auto", cap=None):
    """What the start of a run chooses, on a card with ``free`` bytes."""
    from gpuwm.core import streaming
    from tilestream.autoplan import Machine

    m = Machine(free, 62 * 2**30, device_profile=DEVICE)
    options = streaming.StreamingOptions(mode=mode, vram_budget_bytes=cap)
    with mynn_pricing_memory(total_bytes=16652042240, free_bytes=free), arwen_plus.priced_for(e):
        estimate = streaming.cold_single_domain_admission(e, machine=m, options=options)
        return estimate, main.admitted(e, m, None, estimate)


@pytest.mark.parametrize("mode", ["auto", "off"])
@pytest.mark.parametrize("mp", [8, 18])
def test_a_domain_with_room_runs_without_the_plan(mp, mode, capsys):
    e = root(mp, nx=450, ny=369, dx=3000., dy=3000., dt=15.)
    estimate, plan = admission(e, int(15.23 * 2**30), mode)
    assert plan is None and not isinstance(estimate, main.MainEstimate)
    assert capsys.readouterr().out.count("fits without sharing memory") == 1
    estimate, plan = admission(e, 7 * 2**30, mode)
    assert isinstance(plan, main.MainEstimate) and plan.peak_envelope_bytes < 6.5 * 2**30
    out = capsys.readouterr().out
    assert out.count("arrays share memory, needs") == 1 and "fits without" not in out
    # The question of the ordinary price leaves the plan's own price alone.
    assert not main._PLAIN.get() and isinstance(quote(e), main.MainEstimate)


@pytest.mark.parametrize("mp", [8, 18])
def test_the_ordinary_storage_decides_and_a_frame_does_not(mp):
    e = root(mp, nx=450, ny=369, dx=3000., dy=3000., dt=15.)
    whole, _ = admission(e, 40 * 2**30)
    assert whole.history_snapshot_bytes > 0
    bare = whole.peak_envelope_bytes - whole.history_snapshot_bytes
    # Room for the forecast and a part of a frame: the frame is cut, the storage stays.
    free = bare + pf.EXTERNAL_MARGIN_BYTES + (1 << 28)
    chosen, plan = admission(e, free)
    assert plan is None and chosen.history_snapshot_bytes < whole.history_snapshot_bytes
    assert chosen.peak_envelope_bytes <= free - pf.EXTERNAL_MARGIN_BYTES
    chosen, plan = admission(e, bare - (1 << 29))
    assert plan is not None and chosen is plan


def test_the_cap_of_the_user_counts_like_free_memory():
    e = root(18, nx=450, ny=369, dx=3000., dy=3000., dt=15.)
    assert admission(e, 24 * 2**30)[1] is None
    assert admission(e, 24 * 2**30, cap=8 * 2**30)[1] is not None


def test_a_domain_that_needs_the_plan_keeps_it():
    e = root(18, nx=700, ny=630, dx=3000., dy=3000., dt=15.)
    assert admission(e, int(15.23 * 2**30))[1] is not None


# What ``gpuwm domain`` writes: dry theta, full horizontal mixing, fifth order.
DRY = dict(use_theta_m=0, diff_opt=2, v_mom_adv_order=5, v_sca_adv_order=5, bl_mynn_version="gsd_41",
           mynn_sfclay_variant="gsl_wrf39", nz=49, nwp_diagnostics=1, uh_layers=1, enable_severe_diagnostics=True,
           nssl_ccn_on=-1, diff_6th_opt=2, diff_6th_slopeopt=1, diff_6th_form="noaa_wrf39")
AEROSOL = dict(DRY, thompson_version="wrf_39_noaa", scalar_pblmix=1, ra_rrtmg_variant="rrtmg_legacy",
               ra_physics=0, ra_lw_physics=4, ra_sw_physics=4,
               use_adaptive_time_step=True, zadvect_implicit=1, gwd_opt=3, sf_lake_physics=1)


def dry_root(mp, **kw):
    return root(mp, **{**(AEROSOL if mp == 28 else DRY), **kw})


@pytest.mark.parametrize("mp", [8,18,28])
@pytest.mark.parametrize("nx, ny", [(450, 369), (180, 168), (90, 80), (97, 301), (800, 700)])
def test_dry_form_gives_every_live_array_its_own_bytes(mp, nx, ny):
    """Arrays with a value at the same point of the step never share a byte, on wide, narrow and small grids."""
    import numpy as np
    from itertools import combinations
    from test_resident_workspace import state_for

    exp = dry_root(mp, nx=nx, ny=ny)
    with arwen_plus.priced_for(exp):
        assert ws.dry_form(exp.root.run) and ws.supported(exp.root.run)
    plain = quote(replace(exp, projection=None))
    items = {i.name: i for i in plain.domains[0].items}
    with arwen_plus.priced_for(exp):
        plan = ws.layout(exp.root.run, items)
    assert plan is not None and len(plan.air) == 10
    # A block with free rows gives them to the arrays that are dead during physics.
    assert bool(plan.late) == (nx * ny < 40000)
    if mp == 18:
        plan = replace(plan, mode=None, nssl_rows=())
    state = state_for(items, exp.root.run)
    air = ws.bind(state, plan)
    block = state._transient_block.buffer
    pool = {"atmosphere/" + k: v for k, v in air.items()}
    pool.update({k: v for k, v in state._scratch.items() if v.dtype == np.float32})
    faces = ("u_pp", "v_pp", "w_pp", "th_pp", "ph_pp", "al_pp", "p_pp", "p_pp_old", "ww_pp",
             "ru_t", "rv_t", "rw_t", "rth_t", "rph_t")
    pool.update({k: getattr(state, k) for k in faces})
    mixing = ("smag_", "diff6_", "arwen_plus_")
    held = ("smag_rq", "smag_rn", "arwen_plus_fix_", "ieva_")
    for live in (("atmosphere/", "physics_", "mynn_pbl_out_", "ww_pp"),
                 mixing, held + ("acoustic_", "rk_") + faces,
                 held + ("pd_", "moist_rq_t", "rk_", "arwen_plus_scalar_frame"),
                 ("mp_", "refl_t"), ("hail_",)):
        group = {k: v for k, v in pool.items() if k.startswith(live)}
        if live[0] == "atmosphere/":
            for k, v in group.items():      # the block belongs to MYNN, the land and the radiation there
                assert not np.shares_memory(v, block), k
        for a, b in combinations(group, 2):
            if {a, b} <= {"smag_rth", "rth_t"}:
                continue
            assert not np.shares_memory(group[a], group[b]), (live[0], a, b)
    assert not {"ww_pp", "hail_zero", "refl_10cm", "physics_theta"} & plan.released()


@pytest.mark.parametrize("mp", [8,18,28])
def test_dry_form_is_priced_below_the_ordinary_storage(mp):
    exp = dry_root(mp, nx=450, ny=369)
    account = quote(exp)
    assert isinstance(account, main.MainEstimate)
    token = main._PLAIN.set(True)
    try:
        ordinary = quote(exp)
    finally:
        main._PLAIN.reset(token)
    assert account.peak_envelope_bytes < 0.85 * ordinary.peak_envelope_bytes
    assert account.peak_envelope_bytes == account.alloc_estimate_bytes + account.non_pool_device_bytes


@pytest.mark.parametrize("part", ["ARWEN_PLUS_MIXING", "ARWEN_PLUS_RK3_SLOW", "ARWEN_PLUS_SCALARS", "ARWEN_PLUS_ACOUSTIC"])
def test_dry_form_needs_the_fused_launches(monkeypatch, part):
    exp = dry_root(8)
    asked = arwen_plus.on
    monkeypatch.setattr(arwen_plus, "on", lambda name, *cfg: name != part and asked(name, *cfg))
    assert not isinstance(quote(exp), main.MainEstimate)


@pytest.mark.parametrize("change", [
    {"diff_opt": 1}, {"v_sca_adv_order": 3}, {"bl_mynn_version": "wrf_461"}, {"bldt": 5.}, {"scalar_pblmix": 1},
    {"gwd_opt": 3}, {"cu_physics": 3}, {"ra_rrtmg_variant": "rrtmg_legacy"}])
def test_dry_form_refuses_what_it_does_not_cover(change):
    assert not isinstance(quote(dry_root(8, **change)), main.MainEstimate)


@pytest.mark.parametrize("mp", [8, 18, 28])
def test_what_starts_can_also_be_carried_on(mp):
    """The load of a checkpoint is in the price of every main domain, asked for or not."""
    from gpuwm.core import child_memory
    exp = dry_root(mp, nx=450, ny=369)
    plain = quote(exp, allow_main_workspace=False)
    with arwen_plus.priced_for(exp):
        start, again = (child_memory.estimate_workspace(
            exp, plain, plain.local_memory_profile, top_pa=exp.vertical.p_top, main=True, restoring=r) for r in (False, True))
    assert start.initialization == again.initialization
    assert start.peak_envelope_bytes == quote(exp).peak_envelope_bytes


def test_a_restart_puts_the_zero_rates_back_on_one_array(monkeypatch):
    """The reader gives every held rate an array of its own; the first step joins those that nothing writes."""
    import sys
    import numpy as np
    from contextlib import nullcontext

    class Arrays(SimpleNamespace):
        def __getattr__(self, name):
            return getattr(np, name)
    monkeypatch.setitem(sys.modules, "cupy", Arrays(
        get_default_memory_pool=lambda: SimpleNamespace(free_all_blocks=lambda: None)))
    monkeypatch.setattr(ws, "supported", lambda cfg: True)
    monkeypatch.setattr(ws, "bind", lambda state, layout: {})
    monkeypatch.setattr(ws, "step", lambda state, air: nullcontext())
    cfg = dry_root(8).root.run
    names = ("ru", "rv", "rtheta", "rqv", "rqc")

    def loaded():
        return SimpleNamespace(**{n: np.zeros((3, 4, 5), np.float32) for n in names})
    for word in (0.0, -0.0):
        driver = SimpleNamespace(cumulus_tendencies=loaded(), radiation_tendencies=loaded())
        driver.cumulus_tendencies.rqc[1, 2, 3] = word
        heat = driver.radiation_tendencies.rtheta
        state = SimpleNamespace(p=None, physics=driver)
        advance = main.wrap(SimpleNamespace(), lambda state, cfg, **kw: cfg, SimpleNamespace(mynn_layout=None))
        assert advance(state, cfg) is cfg
        joined = np.shares_memory(driver.cumulus_tendencies.ru, driver.radiation_tendencies.rqc)
        assert joined is (str(word) == "0.0")                  # a negative zero is a word of the forecast and stays
        assert driver.radiation_tendencies.rtheta is heat      # radiation writes this one


CUMULUS = dict(dx=12000., dy=12000., cu_physics=3, cu_gf_version="gfl_873b414", mix_full_fields=True)


@pytest.mark.parametrize("nx, ny", [(372, 298), (180, 160)])
def test_cumulus_beside_the_aerosol_scheme_takes_the_plan(nx, ny):
    exp = dry_root(28, nx=nx, ny=ny, **CUMULUS)
    account = quote(exp)
    assert isinstance(account, main.MainEstimate)
    without = quote(dry_root(28, nx=nx, ny=ny, mix_full_fields=True))
    # The outputs, the code and the heap of the scheme are charged, not its level fields.
    assert account.non_pool_device_bytes > without.non_pool_device_bytes
    assert account.peak_envelope_bytes > without.peak_envelope_bytes


@pytest.mark.parametrize("change", [
    {"cu_gf_version": "wrf_461"}, {"cu_physics": 1}, {"spp_conv": 1}, {"shcu_physics": 1}])
def test_other_cumulus_schemes_keep_their_storage(change):
    from gpuwm.core.resident_workspace import _cumulus
    cfg = SimpleNamespace(**{**dict(cu_physics=3, cu_gf_version="gfl_873b414", mp_physics=28, use_theta_m=0,
                                    spp_conv=0, shcu_physics=0), **change})
    assert not _cumulus(cfg) or cfg.shcu_physics


def test_the_block_of_a_whole_domain_holds_the_launch_and_takes_more_of_it_where_there_is_room(monkeypatch):
    from gpuwm.core import child_memory, streaming
    exp = dry_root(28, nx=434, ny=348, **CUMULUS)
    cfg, plans = exp.root.run, {}
    for blocks in (1, 2, 3):
        token = main.LAUNCH_BLOCKS.set(blocks)
        try:
            plans[blocks] = quote(exp)
            assert plans[blocks].mynn_layout.capacity >= child_memory.cumulus_block_bytes(cfg, DEVICE)
        finally:
            main.LAUNCH_BLOCKS.reset(token)
    peaks = {b: p.peak_envelope_bytes for b, p in plans.items()}
    assert peaks[1] <= peaks[2] < peaks[3]
    monkeypatch.setattr(pf, "admission_estimate", lambda e, **kw: plans[main.LAUNCH_BLOCKS.get()])
    monkeypatch.setattr(main, "needed", lambda exp, options, estimate, pricing: estimate)
    opts = streaming.StreamingOptions(mode="auto")
    for room, blocks in ((peaks[3], 3), (peaks[3] - 1, 2), (peaks[2] - 1, 1)):
        if blocks == 1 and peaks[1] == peaks[2]:
            continue
        pricing = dict(machine=SimpleNamespace(vram_bytes=room + pf.EXTERNAL_MARGIN_BYTES), source=None)
        assert main.fit_auto(exp, opts, plans[1], pricing).peak_envelope_bytes == peaks[blocks]
    assert main.LAUNCH_BLOCKS.get() == 1


@pytest.mark.parametrize("nx, ny, read", [(382, 306, 305.7), (452, 360, 326.4)])
def test_the_wide_arrays_of_a_radiation_call_are_those_a_card_showed(nx, ny, read):
    """MiB the pool took for them on 170 processors; at 452 x 360 one of the six (55.2) had found a free piece."""
    from gpuwm.core.rrtmg_legacy import legacy_wide_blocks

    blocks = legacy_wide_blocks(ncol=nx * ny, nz=49, p_top=5000., resident_threads=170 * 1536)
    assert len(blocks) == 6 and sum(blocks) / 2**20 == pytest.approx(read, abs=0.5)


def test_a_domain_with_grell_freitas_pays_for_the_arrays_its_pool_has_no_piece_for(monkeypatch):
    from gpuwm.core import rrtmg_legacy

    size = dict(nx=452, ny=360)
    steps = lambda: (quote(dry_root(28, **size, **CUMULUS)).ordinary, quote(dry_root(28, **size, mix_full_fields=True)).ordinary)
    priced, plain = steps()
    wide = rrtmg_legacy.legacy_wide_blocks(ncol=452 * 360, nz=49, p_top=5000.,
                                           resident_threads=DEVICE.resident_thread_capacity)
    monkeypatch.setattr(rrtmg_legacy, "legacy_wide_blocks", lambda **kw: ())
    before, as_before = steps()
    level, mib = 4 * (452 * 360 * 49 + 452 * 360), 2**20
    # 160 MiB are set aside in any case, 96 of them for the pieces of level fields.
    assert (priced - before) / mib == pytest.approx(sum(b for b in wide if b > level) / mib - (160 - 96), abs=2)
    assert plain == as_before

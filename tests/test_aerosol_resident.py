"""The offline MP28 plan must give each live field independent storage."""
from dataclasses import replace
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.core import aerosol_resident as ar, preflight as pf, regional_speed
from gpuwm.core.transient_block import TransientBlock
from gpuwm.io.restart import classify_scratch_slot
from test_aerosol_child_price import aerosol, numerics_choice_given_back, price  # noqa: F401
from test_child_workspace import door  # noqa: F401
from test_whole_nssl_pricing import measured_mode  # noqa: F401


def _cfg(**kw):
    return replace(aerosol(v_mom_adv_order=3, v_sca_adv_order=3,
                           zadvect_implicit=0, use_theta_m=1, diff_opt=1,
                           sf_lake_physics=0, gwd_opt=0, aer_opt=0,
                           time_step_sound=4, dt=1.5), **kw)


@pytest.mark.parametrize("restore", (False, True))
def test_exact_memory_boundary(restore):
    c = _cfg()
    decision = price(c, free=int(15.23 * 2**30), restoring=restore)
    e = decision.estimate
    assert e.aerosol_layout and not decision.decision.stream
    assert e.peak_envelope_bytes == max(e.initialization, e.ordinary, e.radiation,
                                        e.history, e.checkpoint) + e.reserve + e.non_pool_device_bytes
    edge = e.peak_envelope_bytes + pf.EXTERNAL_MARGIN_BYTES
    assert price(c, free=edge, restoring=restore).mode == "resident"
    if not restore:         # room for the ordinary steps is left there (test_opened_nest_memory.py)
        plain = price(c, free=edge - 1, restoring=restore)
        assert plain.mode == "resident" and plain.estimate.aerosol_layout and plain.peak_envelope_bytes < e.peak_envelope_bytes
        edge = plain.peak_envelope_bytes + pf.EXTERNAL_MARGIN_BYTES
    split = price(c, free=edge - 1, restoring=restore)
    assert split.decision.stream and split.decision.halo >= 16
    assert split.decision.resident_bytes <= split.budget_bytes


@pytest.mark.parametrize("changes", [
    dict(bldt=1.), dict(zadvect_implicit=1), dict(v_sca_adv_order=5),
    dict(use_theta_m=0), dict(bl_mynn_tkeadvect=True), dict(gwd_opt=3),
    dict(scalar_pblmix=0), dict(bl_mynn_version="wrf_461"),
])
def test_unsupported_configuration_no_grant(changes):
    assert not getattr(price(_cfg(nx=117, ny=113, **changes)).estimate, "aerosol_layout", None)


def test_strict_adjoint_and_opt_out(monkeypatch):
    with monkeypatch.context() as m:
        m.setenv("GPUWM_RK3_GRAPH", "1")
        assert not getattr(price(_cfg(nx=117, ny=113)).estimate, "aerosol_layout", None)
    for name, fn in (("_mode_now", lambda: "strict"),
                     ("_adjoint_attached", lambda: True),
                     ("fast_defaults_active", lambda: False)):
        with monkeypatch.context() as m:
            m.setattr(regional_speed, name, fn)
            assert not getattr(price(_cfg(nx=117, ny=113)).estimate, "aerosol_layout", None)


def _fake(estimate):
    items = {i.name: i for i in estimate.domains[0].items}
    state = SimpleNamespace(_scratch={}, _transient_block=TransientBlock(np))
    state.transient_block = lambda: state._transient_block
    for name in ("p", "p_pp", "p_pp_old", "al_pp", "ru_t", "rv_t", "rw_t", "rph_t", "rth_t"):
        setattr(state, name, np.empty(items[name].shape, dtype=np.float32))

    def scratch(shape, key):
        assert shape == items[key].shape
        if key not in state._scratch:
            state._scratch[key] = np.empty(shape, np.float32)
        return state._scratch[key]

    state.scratch = scratch
    return state


def test_binding_stages_and_unwind():
    e = price(_cfg(nx=90, ny=81)).estimate
    state = _fake(e)
    air = ar.bind(state, e)
    work = state._scratch
    assert all(classify_scratch_slot(k) == "rebuild" for k in work)
    assert not set(work).intersection(("diff1_theta_initial", "hail_zero", "refl_10cm"))
    assert len(air) == 10
    assert len(e.aerosol_layout.block) == 10
    assert "hail_column_workspace" not in work  # too wide to borrow this small grid
    stages = [
        ("mynn_pbl_out_", "physics_", "atmosphere/"),
        ("smag_", "diff6_", "pd_scale", "diff1_theta_work"),
        ("smag_r", "acoustic_", "rk_"),
        ("smag_r", "pd_", "moist_", "rk_"),
        ("mp_",), ("hail_", "refl_"),
    ]
    all_slots = {**work, **{"atmosphere/" + k: v for k, v in air.items()}}
    for prefixes in stages:
        active = {k: v for k, v in all_slots.items() if k.startswith(prefixes)}
        for k, v in active.items():
            assert v.dtype == np.float32 and v.flags.c_contiguous, k
        for left, right in combinations(active, 2):
            assert not np.shares_memory(active[left], active[right]), (left, right)
    with pytest.raises(RuntimeError, match="unwind"):
        with ar.step(state, air=air):
            assert state._aerosol_resident
            assert ar.slots.take_shin_air(state) is air
            assert ar.slots.take_shin_air(state) is None
            raise RuntimeError("unwind")
    assert "_aerosol_resident" not in vars(state)
    assert ar.slots.take_shin_air(state) is None


def test_default_and_extra_fields_use_their_own_inventory():
    c = _cfg(mosaic_lu=0, mosaic_soil=0, nwp_diagnostics=0, uh_layers=0)
    e = price(c, restoring=True).estimate
    extra = price(_cfg(), restoring=True).estimate
    assert e.backing_bytes < extra.backing_bytes
    assert e.pbl_workspace_bytes >= 16 * 4 * c.nx * c.ny * c.nz


def test_replaced_check_does_not_lose_raw_outputs(monkeypatch):
    from gpuwm.core import physics
    cfg = _cfg(nx=117, ny=113)
    assert price(cfg).estimate.aerosol_layout
    monkeypatch.setattr(physics, "validate_mynn_tendencies", lambda out: None)
    assert not getattr(price(cfg).estimate, "aerosol_layout", None)

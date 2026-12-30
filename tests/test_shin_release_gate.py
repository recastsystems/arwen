"""Only the verified MP18 layouts may reduce the price of the severe child."""
from gpuwm.core import step_scratch
from test_child_workspace import door, measured_mode, plan  # noqa: F401
from test_shin_noah_child_price import fast_child, suite  # noqa: F401


def test_verified_only_storm_owners(fast_child, monkeypatch):
    cfg = suite(hailcast_opt=1, sf_surface_mosaic=1, nwp_diagnostics=1,
                enable_severe_diagnostics=True, uh_layers=1)
    est = plan(cfg).estimate
    assert len(est.shin_epilogue) == 5
    assert est.shin_air_bytes == 4 * cfg.nx * cfg.ny * (10 * cfg.nz + 2)
    assert {slot: owner for slot, owner, _ in est.shin_nssl} == {
        "nssl2_fused_temperature": "ru_t",
        "nssl2_primary_ice_target": "rv_t",
        "nssl2_nucond_ss": "rw_t",
    }
    assert {slot: owner for slot, owner, _ in est.shin_scalars} == {
        "smag_km": "p_pp", "smag_kh": "p_pp_old",
        "moist_rq_t": "p_pp", "pd_divlow": "p_pp_old", "pd_scale": "al_pp",
    }
    assert len(est.shin_nssl) == 3 and len(est.shin_scalars) == 5
    assert not getattr(est, "aerosol_layout", None)

    # If the three additional layouts decline, retain the five original
    # owners and no credit for any of the unavailable storage.
    shared = est
    monkeypatch.setattr(step_scratch, "shin_air_bytes", lambda *_: 0)
    monkeypatch.setattr(step_scratch, "shin_nssl_layout", lambda *_: ())
    monkeypatch.setattr(step_scratch, "shin_scalar_layout", lambda *_: ())
    est = plan(cfg).estimate
    assert est.shin_epilogue == shared.shin_epilogue
    assert est.backing_bytes > shared.backing_bytes
    assert not getattr(est, "shin_air_bytes", 0)
    assert not getattr(est, "shin_nssl", ())
    assert not getattr(est, "shin_scalars", ())
    assert not getattr(est, "aerosol_layout", None)


def test_shared_hook_needs_explicit_binding():
    owner = object()
    views = {"theta": object()}
    assert step_scratch.take_shin_air(owner) is None
    with step_scratch.shin_step(owner, air=views):
        assert step_scratch.take_shin_air(object()) is None
        assert step_scratch.take_shin_air(owner) is views
        assert step_scratch.take_shin_air(owner) is None
    assert step_scratch.take_shin_air(owner) is None

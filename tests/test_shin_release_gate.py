"""The release retains only verified MP18 loans before the MP28 extension."""
from gpuwm.core import step_scratch
from test_child_workspace import door, measured_mode, plan  # noqa: F401
from test_shin_noah_child_price import fast_child, suite  # noqa: F401


def test_verified_only_storm_owners(fast_child):
    cfg = suite(hailcast_opt=1, sf_surface_mosaic=1, nwp_diagnostics=1,
                enable_severe_diagnostics=True, uh_layers=1)
    est = plan(cfg).estimate
    assert len(est.shin_epilogue) == 5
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

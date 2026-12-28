"""CPU-only dispatch and diagnostic checks for the mapped moist RK stage."""
from types import SimpleNamespace

import pytest

from gpuwm import numerics
from gpuwm.core import ad_seams, launch_observer, rk_stage_fused as stage


@pytest.fixture
def fast(monkeypatch):
    from gpuwm import wrf_exact

    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setenv("GPUWM_WRF_EXACT", "0")
    monkeypatch.setenv("GPUWM_RK_STAGE_FUSED", "wide")
    monkeypatch.setattr(numerics, "_mode", "fast")
    monkeypatch.setattr(wrf_exact, "ENABLED", False)
    monkeypatch.setattr(launch_observer, "OBSERVER", None)
    monkeypatch.setattr(ad_seams, "HANDLER", None)
    assert stage._allowed()


@pytest.mark.parametrize("mode", ["wide", "safe"])
@pytest.mark.parametrize("gate", [
    "strict", "fixed-strict", "exact", "loaded-exact",
    "defaults-off", "observer", "adjoint",
])
def test_proof_modes_skip_rk_before_accessing_fields(fast, monkeypatch, mode, gate):
    from gpuwm import wrf_exact

    monkeypatch.setenv("GPUWM_RK_STAGE_FUSED", mode)
    if gate == "strict":
        monkeypatch.setenv("GPUWM_NUMERICS", "strict")
    elif gate == "fixed-strict":
        monkeypatch.setattr(numerics, "_mode", "strict")
    elif gate == "exact":
        monkeypatch.setenv("GPUWM_WRF_EXACT", "1")
    elif gate == "loaded-exact":
        monkeypatch.setattr(wrf_exact, "ENABLED", True)
    elif gate == "defaults-off":
        monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "0")
    elif gate == "observer":
        monkeypatch.setattr(launch_observer, "OBSERVER", object())
    else:
        monkeypatch.setattr(ad_seams, "HANDLER", object())

    assert not stage._allowed()
    assert stage.prewarm((49, 369, 450), wide=mode == "wide") is None
    assert stage.prepare(None, SimpleNamespace(use_theta_m=1), None) is None


@pytest.mark.parametrize("mp", [8, 18])
def test_dry_theta_does_not_bind_a_moist_rk_stage(fast, monkeypatch, mp):
    monkeypatch.setenv("ARWEN_PLUS", "1")
    assert stage.prepare(None, SimpleNamespace(use_theta_m=0, mp_physics=mp), None) is None


def test_missing_vertical_forcing_is_reported_before_boundary_launch(monkeypatch):
    from gpuwm.ingest import lateral_bc

    cfg = SimpleNamespace(specified=True, nested=False, relax_w=True)
    state = SimpleNamespace(lateral_boundaries=object(),
                            ru_t=None, rv_t=None, rth_t=None, rph_t=None,
                            u0=None, v0=None, thp0=None, php0=None)
    monkeypatch.setattr(lateral_bc, "_relaxation_context",
                        lambda *_: (SimpleNamespace(fields={}), {}, ()))

    def unexpected(*_):
        pytest.fail("boundary launch before checking the required W table")

    with pytest.raises(RuntimeError, match="relax_w = true needs a w boundary table"):
        stage._tail(state, cfg, 1, unexpected)

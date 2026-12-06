"""The three experimental dycore switches: off by default, refused where they cannot hold.

The breakages these prevent: a value-changing kernel switched on without being
asked (a default forecast would move); a switch honoured under strict numerics
or GPUWM_WRF_EXACT=1, whose runs promise the reference arithmetic; a switch
honoured while the regional adjoint records, whose tape has no rule for the fast
kernels; and GPUWM_FWD_SPEED=1 silently widening to parts its page does not list.
"""
import pytest

from gpuwm.core import dycore_fast

SWITCHES = [(dycore_fast.ACOUSTIC_ENV, dycore_fast.acoustic_enabled),
            (dycore_fast.ADVECTION_ENV, dycore_fast.advection_enabled),
            (dycore_fast.DEFORMATION_ENV, dycore_fast.deformation_enabled)]


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for env, _ in SWITCHES:
        monkeypatch.delenv(env, raising=False)
    monkeypatch.delenv("GPUWM_FWD_SPEED", raising=False)


@pytest.mark.parametrize("env,enabled", SWITCHES)
def test_off_by_default_and_not_part_of_the_speed_group(env, enabled, monkeypatch):
    assert enabled() is False
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    assert enabled() is False
    monkeypatch.setenv(env, "0")
    assert enabled() is False


@pytest.mark.parametrize("env,enabled", SWITCHES)
def test_on_when_asked(env, enabled, monkeypatch):
    from gpuwm import numerics
    from gpuwm.core import launch_observer, regional_speed
    monkeypatch.setattr(numerics, "mode", lambda: "fast")
    monkeypatch.setattr(regional_speed, "refuse_under_wrf_exact", lambda what: None)
    monkeypatch.setattr(launch_observer, "OBSERVER", None)
    monkeypatch.setenv(env, "1")
    assert enabled() is True


@pytest.mark.parametrize("env,enabled", SWITCHES)
def test_strict_numerics_refuses_by_name(env, enabled, monkeypatch):
    from gpuwm import numerics
    from gpuwm.core import regional_speed
    monkeypatch.setattr(regional_speed, "refuse_under_wrf_exact", lambda what: None)
    monkeypatch.setattr(numerics, "mode", lambda: "strict")
    monkeypatch.setenv(env, "1")
    with pytest.raises(ValueError, match=env):
        enabled()


@pytest.mark.parametrize("env,enabled", SWITCHES)
def test_wrf_exact_refuses_by_name(env, enabled, monkeypatch):
    from gpuwm.core import regional_speed

    def refuse(what):
        raise ValueError(f"{what} is refused under GPUWM_WRF_EXACT=1")
    monkeypatch.setattr(regional_speed, "refuse_under_wrf_exact", refuse)
    monkeypatch.setenv(env, "1")
    with pytest.raises(ValueError, match=env):
        enabled()


@pytest.mark.parametrize("env,enabled", SWITCHES)
def test_the_adjoint_tape_refuses_by_name(env, enabled, monkeypatch):
    from gpuwm import numerics
    from gpuwm.core import launch_observer, regional_speed
    monkeypatch.setattr(numerics, "mode", lambda: "fast")
    monkeypatch.setattr(regional_speed, "refuse_under_wrf_exact", lambda what: None)
    monkeypatch.setattr(launch_observer, "OBSERVER", lambda *a, **k: None)
    monkeypatch.setenv(env, "1")
    with pytest.raises(ValueError, match=env):
        enabled()


def test_the_fast_units_are_composed_outside_the_shared_loader():
    """The shared loader's bytes are pinned by the strict word proofs' receipts: the switches'
    units are composed here, from the ordinary units' loader sources, and compiled with the
    ordinary route's effective options."""
    import inspect
    from gpuwm.core import kernels
    loader = inspect.getsource(kernels)
    assert "pd_advection_fast" not in loader and "smag_deform_fast" not in loader
    assert dycore_fast.FAST_UNIT_OPTIONS == ("-std=c++17", "-ftz=true")
    pd = dycore_fast.unit_source("pd_advection_fast")
    ordinary = kernels.module_source("pd_advection")
    assert pd.startswith(dycore_fast.fast_div_source(ordinary))
    assert "void pd_apply_divlow_2d(" in pd and "void pd_fluxes_fast(" in pd
    assert "__fdiv_rn((vel * (37.0f" not in pd.split("void pd_fluxes(")[0]
    smag = dycore_fast.unit_source("smag_deform_fast")
    assert smag.startswith(kernels.module_source("smag2d"))
    assert "void wrf_smag_deform_fast(" in smag
    with pytest.raises(ValueError, match="no fast dycore unit"):
        dycore_fast.unit_source("advection")


def test_the_reciprocal_rewrite_takes_both_stencil_divisors():
    text = ("a = __fdiv_rn((vel * (37.0f * x)\n - y), 60.0f);\n"
            "b = __fdiv_rn((7.0f * x - y), 12.0f);\nc = __fdiv_rn(x, 3.0f);\n")
    out = dycore_fast.fast_div_source(text)
    assert "* 0.01666666753590107f)" in out and "* 0.0833333358168602f)" in out
    assert "__fdiv_rn(x, 3.0f)" in out and out.count("__fdiv_rn") == 1


def _stage_case(**overrides):
    import numpy as np
    from types import SimpleNamespace
    nz, ny, nx = overrides.pop("shape", (10, 33, 47))
    cfg = SimpleNamespace(nested=False, h_sca_adv_order=5, v_sca_adv_order=3, dx=3000.0,
                          dy=3000.0)
    for name in ("nested", "h_sca_adv_order", "v_sca_adv_order"):
        if name in overrides:
            setattr(cfg, name, overrides.pop(name))
    state = SimpleNamespace(msft=np.ones((ny, nx), np.float32), has_msf=True,
                            scratch=lambda shape, slot: np.zeros(shape, np.float32))
    q = np.zeros((nz, ny, nx), np.float32)
    kwargs = dict(final=False, implicit=None, held=None, recompute=False, boundary=True,
                  export=False, physics_tendencies=None, fixed_tendencies=None)
    name = overrides.pop("name", "qr")
    kwargs.update(overrides)
    return state, cfg, name, q, kwargs


@pytest.mark.parametrize("overrides", [
    {"final": True}, {"implicit": object()}, {"name": "qv"}, {"held": object()},
    {"recompute": True}, {"nested": True}, {"boundary": False}, {"export": True},
    {"h_sca_adv_order": 3}, {"v_sca_adv_order": 7}, {"shape": (10, 6, 47)},
    {"shape": (10, 33, 6)},
], ids=lambda o: next(iter(o)))
def test_the_fused_stage_update_keeps_out_of_every_case_it_cannot_hold(overrides, monkeypatch):
    """moist._fast_scalar_stage runs only for a species with no lateral tendency of its own, on
    a specified-boundary domain at fifth order, outside the clamped final stage, without IEVA,
    not qv, not nested, not exporting forcing, at a vertical order the kernel has, and on a
    domain at least as wide as the fifth-order stencil.  The breakage this prevents: the fused
    update taking a stage whose tendency another reader needs, or a stencil wider than the
    domain."""
    from gpuwm.core import advection, moist
    launched = []
    monkeypatch.setattr(dycore_fast, "advection_enabled", lambda: True)
    monkeypatch.setattr(advection, "launch_flux_div_scalar_shfl",
                        lambda *a, **k: launched.append(k))
    state, cfg, name, q, kwargs = _stage_case(**dict(overrides))
    assert moist._fast_scalar_stage(state, cfg, name, q, q, None, None, None, None, None, 6.0,
                                    **kwargs) is False
    assert launched == []


def test_the_fused_stage_update_runs_where_it_holds(monkeypatch):
    from gpuwm.core import advection, moist
    launched = []
    monkeypatch.setattr(advection, "launch_flux_div_scalar_shfl",
                        lambda *a, **k: launched.append(k))
    state, cfg, name, q, kwargs = _stage_case()
    monkeypatch.setattr(dycore_fast, "advection_enabled", lambda: False)
    assert moist._fast_scalar_stage(state, cfg, name, q, q, None, None, None, None, None, 6.0,
                                    **kwargs) is False
    monkeypatch.setattr(dycore_fast, "advection_enabled", lambda: True)
    assert moist._fast_scalar_stage(state, cfg, name, q, q, None, None, None, None, None, 6.0,
                                    **kwargs) is True
    assert len(launched) == 1 and launched[0]["mode"] == 1


def test_the_page_names_every_switch():
    from pathlib import Path
    page = (Path(__file__).resolve().parents[1] / "docs" / "regional-fast.md").read_text(encoding="utf-8")
    for env, _ in SWITCHES:
        assert f"`{env}=1`" in page

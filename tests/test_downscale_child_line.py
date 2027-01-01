"""A downscale nest that keeps the ordinary dynamics says so at the start, and names the settings that do it."""
from dataclasses import replace

import pytest

from gpuwm.core import arwen_plus as ap, preflight
from test_downscale_arwen_plus import child, clean, ordinary  # noqa: F401
from test_les_child_memory import DEVICE
from test_les_diagnostic_ccn import _storm, automatic  # noqa: F401
from test_les_domain_line import storm  # noqa: F401
from test_point_child_parts import point


def settled(cfg):
    with ap.offline_child_scope():
        ap.settle_child(cfg)
        return ap.requested(), ap.default_record()


def kinds():
    return {"storm18": lambda: _storm(nx=360, ny=360, dx=1000/3, dy=1000/3, dt=5/3),
            "storm8": lambda: _storm(nx=360, ny=360, dx=1000/3, dy=1000/3, dt=5/3, mp_physics=8, nssl_ccn_on=-1),
            "mynn": child, "aerosol": point}


@pytest.mark.parametrize("kind", kinds())
def test_a_nest_with_the_fused_steps_has_nothing_to_name(storm, kind):
    cfg = kinds()[kind]()
    with ap.offline_child_scope():
        assert ap._automatic_child(cfg)
        assert ap.child_settings(cfg) == {}
    assert settled(cfg)[0]


@pytest.mark.parametrize("kind", ["mynn", "aerosol"])
def test_each_setting_the_gate_refuses_is_the_one_named(storm, kind):
    """One setting at a time, moved off its value: refused by the gate and named alone, or taken and not named."""
    cfg, seen = kinds()[kind](), 0
    with ap.offline_child_scope():
        for key, value in ap._child_kinds(cfg)[0].items():
            for other in ((not value,) if isinstance(value, bool) else (value + "x",) if isinstance(value, str)
                          else (0, 1, 2, 3, 5, 20, 700)):
                moved = replace_unchecked(cfg, key, other)
                named = ap.child_settings(moved)
                if ap._automatic_child(moved):
                    assert named == {}, (key, other)
                elif named and ap._child_kinds(moved) == ap._child_kinds(cfg):
                    seen += 1
                    taken = moved
                    for name, runs in named.items():
                        assert getattr(moved, name) != runs
                        taken = replace_unchecked(taken, name, runs)
                    assert ap._automatic_child(taken), (key, other)
                    assert len(named) == 1, (key, other, named)
    assert seen > 15


def replace_unchecked(cfg, key, value):
    from copy import copy
    moved = copy(cfg)
    object.__setattr__(moved, key, value)
    return moved


def test_the_lateral_zone_of_a_ten_to_one_nest(storm, capsys):
    """``gpuwm downscale`` gives a 10:1 nest twenty relaxation rows; a gate that refuses them says so once."""
    cfg = replace(storm, relax_zone=20, spec_bdy_width=21, grid_id=2)
    on, record = settled(cfg)
    with ap.offline_child_scope():
        if ap._automatic_child(cfg):        # a gate that takes twenty rows has no line to give
            assert on and "ordinary steps" not in capsys.readouterr().err
            return
    assert not on
    # Said once, by the line of the large-eddy gate.
    assert not capsys.readouterr().err and len(record["why"]) == 1
    from gpuwm.core import les_gate
    with ap.offline_child_scope():
        ap.settle_child(cfg)
        assert les_gate.stopped_by(cfg) == ["relax_zone = 20 (at most 7)"]


def test_a_nest_with_a_boundary_layer_scheme_names_the_setting(storm, capsys):
    settled(child(use_theta_m=0, obs_nudge_opt=1))
    assert [line for line in capsys.readouterr().err.splitlines() if "ordinary steps" in line] == [
        "note: d01 (3 km) runs the ordinary steps, not the fast ones, because of: obs_nudge_opt = 1. The forecast "
        "is the same to rounding; only the step takes longer. (docs/arwen-plus.md)"]


def test_one_line_a_nest(storm, capsys):
    cfg = child(use_theta_m=0, bl_pbl_physics=1, obs_nudge_opt=1)
    settled(cfg), settled(cfg), settled(replace(cfg, grid_id=3))
    said = [line for line in capsys.readouterr().err.splitlines() if "ordinary steps" in line]
    assert len(said) == 2 and "d01" in said[0] and "d03" in said[1]


@pytest.mark.parametrize("theta", [0, 1])
def test_every_setting_that_does_it_is_named(clean, theta):
    cfg = child(use_theta_m=theta)
    held = dict(obs_nudge_opt=1, dfi_opt=1, chem_sets="smoke")
    for name, value in held.items():
        cfg = replace_unchecked(cfg, name, value)
    with ap.offline_child_scope():
        assert set(ap.child_settings(cfg)) == set(held)
        assert ap.child_line(cfg).split("because of: ")[1].count(" = ") == 3


@pytest.mark.parametrize("setting", [("ARWEN_PLUS", "0"), ("GPUWM_NUMERICS", "strict"), ("GPUWM_FAST_DEFAULTS", "0")])
def test_a_run_that_asked_for_the_ordinary_steps_hears_nothing(clean, monkeypatch, capsys, setting):
    from gpuwm import numerics
    monkeypatch.setenv(*setting)
    if setting[1] == "strict":
        monkeypatch.setattr(numerics, "_mode", "strict")
    settled(child(use_theta_m=0, obs_nudge_opt=1))
    assert "ordinary steps" not in capsys.readouterr().err


def test_no_setting_helps_where_nothing_is_checked(storm, monkeypatch):
    """No choice of these settings opens the gate: the line proposes none."""
    monkeypatch.setattr(ap, "_automatic_child", lambda cfg: False)
    with ap.offline_child_scope():
        assert "because of: no fast form of them is checked for this nest. The" in ap.child_line(child())

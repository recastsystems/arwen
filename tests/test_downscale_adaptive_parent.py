"""A child of a parent that ran the adaptive clock takes a fixed step of its own.

The parent's checkpoint echoes the step its adaptive clock was on when the set
was written; divided by the ratio that made the child's step a property of the
checkpoint instant (a 3 km West Coast parent's 30-minute set carried 11.25 s,
so the 1 km child took 3.75 s) and, on a calm hour, a step no 900 s history
interval is a whole number of, which the child's clock contract refuses with no
way out on the --point route.  These pin the replacement: the engine's clock
convention at the child's spacing, down to the largest step every clock the
child keeps is a whole number of, and a child config that says it runs fixed.
"""

from fractions import Fraction
from pathlib import Path

import pytest

from conftest import requires_netcdf_bridge
from gpuwm.config import RunConfig
from gpuwm.downscale import _derive_child_run_config, adaptive_parent_child_step
from gpuwm.offline_child_run import child_cadence

_ADAPTIVE_PARENT = {
    "nx": 360, "ny": 640, "nz": 4, "dx": 3000.0, "dy": 3000.0,
    "ztop": 9000.0, "dt": 11.25, "run_seconds": 172800.0,
    "output_interval_s": 900.0, "restart_interval_s": 86400.0,
    "hybrid_opt": 2, "etac": 0.2, "hypsometric_opt": 2, "moist": True,
    "mp_physics": 8, "specified": True, "nested": False, "terrain_opt": 1,
    "map_proj": 1, "grid_id": 1, "time_step_sound": 4, "spec_bdy_width": 5,
    "spec_zone": 1, "relax_zone": 4, "use_adaptive_time_step": True,
}
_GEOMETRY = {"nx": 360, "ny": 640, "dx": 3000.0, "dy": 3000.0}


def _child(parent_config, *, ratio=3, run_seconds=172800.0,
           output_interval_s=900.0, health=60.0):
    return _derive_child_run_config(
        parent_config, parent=dict(_GEOMETRY), ratio=ratio, child_nx=180,
        child_ny=150, run_seconds=run_seconds,
        output_interval_s=output_interval_s,
        clock_seconds=(health,))


def test_the_child_step_does_not_depend_on_the_parents_live_step():
    steps = {_child(dict(_ADAPTIVE_PARENT, dt=live))["dt"]
             for live in (11.25, 13.5, 27.0, 37.21)}
    assert steps == {5.0}


def test_the_childs_acoustic_substeps_do_not_depend_on_the_parents_live_step():
    # The checkpoint of a 1 km parent on an 8.31 s step says 6; the child's own step at 5 s per km takes 4.
    counts = {_child(dict(_ADAPTIVE_PARENT, dt=live, time_step_sound=sound))["time_step_sound"]
              for live, sound in ((11.25, 4), (27.0, 6), (37.21, 8))}
    assert counts == {4}
    # A floor that steep ground set on the parent stays, and a fixed parent hands on what it was given.
    assert _child(dict(_ADAPTIVE_PARENT, min_time_step_sound=6))["time_step_sound"] == 6
    assert _child(dict(_ADAPTIVE_PARENT, dt=15.0, use_adaptive_time_step=False,
                       time_step_sound=6))["time_step_sound"] == 6


@requires_netcdf_bridge
def test_a_count_the_user_writes_for_the_nest_wins(tmp_path, capsys):
    # Through the command, on the checkpoint of an adaptive parent whose clock stood at 6.  --point works the count out;
    # --child-config runs the file of the user, whatever the parent or the rule says.
    import json
    import re

    from gpuwm.cli import main
    from test_downscale_cli import _SURFACE_PARENT_CONFIG, _point_args, _restart_evidence

    given = _point_args(tmp_path)
    _restart_evidence(tmp_path / "gpuwmrst_d01_1974-04-03_12_00_00.npz", dict(
        _SURFACE_PARENT_CONFIG, nx=20, ny=18, nz=2, grid_id=1, dt=8.31, run_seconds=7200.0, nested=False,
        specified=False, use_adaptive_time_step=True, time_step_sound=6))

    def plan(arguments):
        assert main([*arguments, "--dry-run"]) == 0
        text = capsys.readouterr().out
        document = json.loads(text[text.index("{\n"):])
        return document, document["acoustic_substeps"]["domains"][0]

    worked_out, row = plan(given)
    assert (row["configured_time_step_sound"], row["time_step_sound"]) == (4, 4)
    derived = Path(worked_out["child_config"]).read_text(encoding="utf-8")
    assert re.search(r"(?m)^time_step_sound = 4$", derived)
    place = worked_out["placement"]
    for count in (4, 6, 8):
        mine = tmp_path / f"mine-{count}.toml"
        mine.write_text(re.sub(r"(?m)^time_step_sound = 4$", f"time_step_sound = {count}", derived), encoding="utf-8")
        cut = [word for word in given]
        for option in ("--point", "--physics-profile", "--child-size", "--child-levels", "--hours",
                       "--output-interval-seconds"):
            at = cut.index(option)
            del cut[at:at + 2]
        cut[cut.index("--out") + 1] = str(tmp_path / f"run-{count}")
        _, row = plan([*cut, "--child-config", str(mine), "--i-parent-start", str(place["i_parent_start"]),
                       "--j-parent-start", str(place["j_parent_start"])])
        assert (row["configured_time_step_sound"], row["time_step_sound"]) == (count, count)


def test_a_live_step_the_clock_contract_refused_now_runs():
    # 37.21 / 3 = 12.403 s: 900 s is not a whole number of it.  The derived
    # child must pass the same cadence check the runner integrates on.
    merged = _child(dict(_ADAPTIVE_PARENT, dt=37.21))
    clock = child_cadence(RunConfig(**merged), health_interval_seconds=60.0)
    assert clock.output_steps == 180
    assert clock.restart_steps == 17280
    assert merged["use_adaptive_time_step"] is False


def test_a_fixed_parent_keeps_its_step_over_the_ratio():
    merged = _child(dict(_ADAPTIVE_PARENT, dt=15.0, use_adaptive_time_step=False))
    assert merged["dt"] == 5.0
    merged = _child(dict(_ADAPTIVE_PARENT, dt=18.0, use_adaptive_time_step=False))
    assert merged["dt"] == 6.0


@pytest.mark.parametrize("output", [900.0, 600.0, 280.0, 77.0])
def test_every_clock_the_child_keeps_is_a_whole_number_of_steps(output):
    merged = _child(dict(_ADAPTIVE_PARENT), output_interval_s=output,
                    run_seconds=output * 8)
    dt = Fraction(merged["dt"]).limit_denominator(10 ** 6)
    assert dt <= 5
    for clock in (output, output * 8, 86400.0, 60.0):
        assert (Fraction(clock) / dt).denominator == 1
    child_cadence(RunConfig(**merged), health_interval_seconds=60.0)


def test_a_third_of_a_kilometre_lands_on_five_thirds_of_a_second():
    step = adaptive_parent_child_step(child_dx=1000.0 / 3, child_dy=1000.0 / 3,
                                      clocks=(3600.0, 900.0, 0.0, 60.0))
    assert Fraction(step).limit_denominator(1000) == Fraction(5, 3)
    cfg = RunConfig(**dict(_child(dict(_ADAPTIVE_PARENT)),
                           dx=1000.0 / 3, dy=1000.0 / 3, dt=step,
                           run_seconds=3600.0))
    child_cadence(cfg, health_interval_seconds=60.0)


def test_a_child_near_the_equator_takes_the_same_step():
    import numpy as np

    geometry = dict(_GEOMETRY, xlat=np.full((4, 4), 5.0))
    merged = _derive_child_run_config(
        dict(_ADAPTIVE_PARENT), parent=geometry, ratio=3, child_nx=180,
        child_ny=150, run_seconds=172800.0, output_interval_s=900.0)
    assert merged["dt"] == 5.0


def test_a_parent_that_ran_storm_nests_hands_on_a_child_that_validates():
    # A ladder run with --storm-nests runs the adaptive clock with adaptive_nest_lattice = true; the child runs a
    # fixed clock with no nests, so it must not inherit the lattice (its config was refused before it started).
    merged = _child(dict(_ADAPTIVE_PARENT, adaptive_nest_lattice=True))
    assert merged["use_adaptive_time_step"] is False
    assert merged["adaptive_nest_lattice"] is False
    child_cadence(RunConfig(**merged), health_interval_seconds=60.0)


def test_a_parent_that_followed_its_forcings_sea_hands_the_setting_on_without_its_series():
    # The parent's series lies on the parent's grid; the child makes one of its own from the parent's frames
    # (tests/test_offline_child_keeps.py).
    from gpuwm.offline_child_keeps import follows_parent_sea

    for source in ("", "/data/surface/manifest.json"):
        merged = _child(dict(_ADAPTIVE_PARENT, sst_update=1, surface_analysis=source))
        assert (merged["sst_update"], merged["surface_analysis"]) == (1, "")
        assert follows_parent_sea(RunConfig(**merged))
    assert not follows_parent_sea(RunConfig(**_child(dict(_ADAPTIVE_PARENT))))

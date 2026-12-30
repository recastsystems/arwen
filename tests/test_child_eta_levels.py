"""``gpuwm downscale --child-eta-levels``: a child on exactly the ladder it is given."""

import argparse
from dataclasses import replace

import pytest

from gpuwm.downscale import (
    _derive_child_run_config,
    _explicit_ladder_spec,
    _parse_child_levels,
    _render_child_toml,
    build_child_eta_levels,
    register_cli,
)
from gpuwm.offline_child import OfflineChildContractError, resolve_child_run_config
from test_downscale_child_levels import _downscale_plan, _parent_config
from test_downscale_carry_on import chain  # noqa: F401  (a fixture)


def _list(nz, stretch=1.75):
    return ",".join(repr(value) for value in build_child_eta_levels(nz, stretch=stretch))


def _spec(nz, stretch=1.75):
    return _explicit_ladder_spec(_list(nz, stretch))


def _parser():
    parser = argparse.ArgumentParser()
    register_cli(parser.add_subparsers(dest="command"))
    return parser


def _arguments(*more):
    return ["downscale", "parent.nc", "--parent-restart", "r.npz", "--out", "o", *more]


def test_the_list_is_the_ladder_value_for_value():
    given = _parser().parse_args(_arguments("--child-eta-levels", "1, 0.9979276877,0.5,0"))
    assert _parse_child_levels(given.child_levels) == (1.0, 0.9979276877, 0.5, 0.0)


def test_without_the_option_the_arguments_are_the_old_ones():
    assert _parser().parse_args(_arguments()).child_levels is None
    assert _parser().parse_args(_arguments("--child-levels", "80,1.75")).child_levels == "80,1.75"
    assert "child_eta_levels" not in vars(_parser().parse_args(_arguments()))


def test_one_ladder_at_a_time(capsys):
    with pytest.raises(SystemExit):
        _parser().parse_args(_arguments("--child-levels", "80,1.75", "--child-eta-levels", "1,0.5,0"))
    assert "not allowed with argument" in capsys.readouterr().err


@pytest.mark.parametrize("text, words", [
    ("1,0.5,0.5,0", "value 3 is 0.5 after 0.5"),
    ("1,0.4,0.6,0", "value 3 is 0.6 after 0.4"),
    ("1,nan,0", "value 2 is nan after 1"),
    ("0,0.5,1", "starts at 0 and ends at 1"),
    ("0.99,0.5,0", "starts at 0.99"),
    ("1,0.5,0.01", "ends at 0.01"),
    ("80,1.75", "starts at 80"),
    ("1,0.5,,0", "numbers separated by commas"),
    ("ladder.txt", "numbers separated by commas"),
])
def test_a_list_that_is_no_ladder_is_refused_in_one_line(text, words):
    with pytest.raises(OfflineChildContractError) as refused:
        _parse_child_levels(_explicit_ladder_spec(text))
    assert words in str(refused.value) and "--child-eta-levels" in str(refused.value)
    assert "\n" not in str(refused.value)


def _child_file(folder, name="child.toml", **changes):
    """A child as a file holds it: 300 m, 3-D closure, NSSL with one graupel and one hail class."""
    from gpuwm.config import load_config

    merged = _derive_child_run_config(
        _parent_config(), parent={"dx": 1000.0, "dy": 1000.0}, ratio=3, child_nx=240, child_ny=240,
        run_seconds=900.0, output_interval_s=300.0)
    merged.update(mp_physics=18, nssl_ccn_on=0, km_opt=2, diff_opt=2, bl_pbl_physics=0, cu_physics=0,
                  sf_sfclay_physics=1, use_theta_m=1, diff_6th_opt=2, diff_6th_slopeopt=0)
    merged.update(changes)
    path = folder / name
    path.write_text(_render_child_toml(merged), encoding="utf-8", newline="\n")
    return path, load_config(path, accept_epssm_auto=True, child_static=True)


def _scheme_holds(nz):
    """The nest of these tests runs mp_physics = 18: no deeper than that scheme goes."""
    from gpuwm.physics_vertical_contract import NSSL2_VERTICAL_LEVEL_BOUNDS
    if nz > NSSL2_VERTICAL_LEVEL_BOUNDS[1]:
        pytest.skip(f"NSSL holds {NSSL2_VERTICAL_LEVEL_BOUNDS[1]} levels here")


@pytest.mark.parametrize("nz", [64, 80, 81, 96, 128, 129, 256, 300, 320])
def test_the_list_of_a_stretched_ladder_is_the_same_child(tmp_path, nz):
    """The whole resolved child, every field: what is priced, prepared, integrated and bound to a restart."""
    _scheme_holds(nz)
    from gpuwm.core import les_fast

    path, _ = _child_file(tmp_path)
    listed = resolve_child_run_config(path, child_levels=_spec(nz))
    assert listed == resolve_child_run_config(path, child_levels=f"{nz},1.75")
    assert listed.nz == nz and les_fast._storm_nest(listed)


def test_a_list_deeper_than_the_fast_parts_runs_and_says_so(tmp_path, capsys):
    from gpuwm import offline_child

    _scheme_holds(330)
    offline_child.reset_resolution_notices()
    path, _ = _child_file(tmp_path)
    assert resolve_child_run_config(path, child_levels=_spec(330)).nz == 330
    said = capsys.readouterr().err
    assert "has 330 levels" in said and "hold at most 320" in said and "runs without them" in said
    # N,STRETCH and a file with the same ladder are the same child: the line is said once.
    assert resolve_child_run_config(path, child_levels="330,1.75").nz == 330
    file, _ = _child_file(tmp_path, "own.toml", nz=330, eta_levels=build_child_eta_levels(330, stretch=1.75))
    assert resolve_child_run_config(file).nz == 330 and "fast parts" not in capsys.readouterr().err
    # A child the fast parts never take, and one they hold, get no line.
    other, _ = _child_file(tmp_path, "other.toml", mp_physics=8, km_opt=4, bl_pbl_physics=5, sf_sfclay_physics=5,
                           diff_opt=1, nssl_ccn_on=-1)
    assert resolve_child_run_config(other, child_levels=_spec(100)).nz == 100
    assert resolve_child_run_config(path, child_levels=_spec(320)).nz == 320
    assert "fast parts" not in capsys.readouterr().err


def test_the_bound_is_the_fast_parts_own(tmp_path, monkeypatch, capsys):
    from gpuwm.core import les_fast

    own = les_fast._storm_nest
    monkeypatch.setattr(les_fast, "_storm_nest", lambda cfg: own(replace(cfg, nz=80)) and 49 <= cfg.nz <= 96)
    path, _ = _child_file(tmp_path)
    assert resolve_child_run_config(path, child_levels=_spec(95)).nz == 95
    assert "fast parts" not in capsys.readouterr().err
    assert resolve_child_run_config(path, child_levels=_spec(100)).nz == 100
    assert "has 100 levels" in (said := capsys.readouterr().err) and "hold at most 96" in said


def test_a_file_can_hold_the_same_list(tmp_path):
    """``eta_levels`` in a --child-config TOML: the same child, and the same faults refused."""
    ladder = build_child_eta_levels(80, stretch=1.75)
    path, _ = _child_file(tmp_path)
    file, loaded = _child_file(tmp_path, "own.toml", nz=80, eta_levels=ladder)
    assert loaded == resolve_child_run_config(path, child_levels=_spec(80))
    for bad in (ladder[:5] + ladder[4:-1], ladder[:-1] + (0.001,), (0.99,) + ladder[1:]):
        with pytest.raises(ValueError, match="eta_levels must decrease strictly from 1.0"):
            _child_file(tmp_path, "bad.toml", nz=80, eta_levels=bad)


def test_a_replaced_ladder_is_named_without_its_values(tmp_path, capsys):
    path, _ = _child_file(tmp_path, nz=64, eta_levels=build_child_eta_levels(64, stretch=1.75))
    resolve_child_run_config(path, child_levels=_spec(80))
    said = capsys.readouterr().err
    assert "--child-eta-levels (80 levels) replaces the 64-level" in said and "0.99" not in said


def test_a_nest_in_the_nest_keeps_the_ladder():
    ladder = _parse_child_levels(_spec(80))
    child = _derive_child_run_config(
        _parent_config(), parent={"dx": 3000.0, "dy": 3000.0}, ratio=3, child_nx=120, child_ny=120,
        run_seconds=1800.0, output_interval_s=300.0, child_eta_levels=ladder)
    inner = _derive_child_run_config(
        dict(child), parent={"dx": 1000.0, "dy": 1000.0}, ratio=3, child_nx=90, child_ny=90,
        run_seconds=900.0, output_interval_s=300.0)
    assert inner["eta_levels"] == child["eta_levels"] == ladder and inner["nz"] == 80


def test_the_plan_holds_the_list_and_its_price(tmp_path, capsys):
    """The review of a list is the review of the same ladder built from N,STRETCH, apart from the option's own words."""
    from gpuwm.cli import main as cli_main
    from test_offline_child_tiles import _child_toml, _parent_archive

    namelist = _parent_archive(tmp_path)
    plain = _child_toml(tmp_path / "plain")

    def plan(*more):
        assert cli_main([
            "downscale", str(tmp_path), "--parent-domain", "3", "--parent-namelist", str(namelist), "--ratio", "1",
            "--i-parent-start", "4", "--j-parent-start", "4", "--accept-parent-cadence", "--child-config", str(plain),
            "--out", str(tmp_path / "child-run"), "--dry-run", *more]) == 0
        return _downscale_plan(capsys)

    listed, built, none = (plan("--child-eta-levels", _list(80)), plan("--child-levels", "80,1.75"), plan())
    assert listed["effective_eta_levels"] == list(build_child_eta_levels(80, stretch=1.75))
    assert listed.pop("child_levels_override") == _spec(80) and built.pop("child_levels_override") == "80,1.75"
    listed.pop("created_at", None), built.pop("created_at", None)
    assert _still(listed) == _still(built)
    assert none["child_levels_override"] is None and none["effective_nz"] != 80


def _still(value):
    """A plan without the readings that differ between any two calls (free memory and disk, times)."""
    if isinstance(value, dict):
        return {key: _still(item) for key, item in value.items()
                if not any(word in key for word in ("free", "available", "seconds_spent", "_at"))}
    return [_still(item) for item in value] if isinstance(value, list) else value


def test_a_following_child_carries_the_list_in_its_first_segments_file(tmp_path, monkeypatch):
    from test_follow_own_configuration import _follow

    spec = _spec(80)
    asked = _follow(tmp_path, monkeypatch, [(40, 40), (44, 40)], child_config=None, child_size="60", ratio=3,
                    child_levels=spec, i_parent_start=None, j_parent_start=None)[0]
    assert [args.child_levels for args in asked] == [spec, None]
    assert asked[0].child_config is None and asked[1].child_config is not None


def test_carry_on_refuses_another_list_by_name(chain, tmp_path):  # noqa: F811
    out = chain.stopped(tmp_path / "a", 2, 1)
    chain.refused(out, "--child-levels", "--carry-on", "--child-eta-levels", _list(80))
